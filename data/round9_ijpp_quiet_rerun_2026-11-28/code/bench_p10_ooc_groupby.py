# -*- coding: utf-8 -*-
"""
P10 [ALGO-CUDA] -- out-of-core GROUP BY+SUM, round 4 (2026-11-11).

A genuinely new (for this file) mechanism: GROUP BY+SUM over a fact table whose TOTAL
size (440,000,000 rows x 16 bytes/row = 7.04 GB) exceeds this GPU's 6 GB VRAM (and its
~5.5 GB free VRAM) -- it CANNOT be processed in one shot the way every other GPU
benchmark in this file (P02/P07/P08/P11, all via cupy.bincount/cupy.searchsorted/
cupy.RawKernel) processes its (much smaller, <1GB) datasets.

Implementation deliberately avoids CuPy's memory pool and launch API entirely (per the
round-4 task brief's definition of "khong qua CuPy"):
  - Device kernel compiled via NVRTC through direct ctypes calls (nvrtc_compile.py),
    not cupy.RawKernel. (A real standalone nvcc.exe is NOT available on this machine
    without a system-level CUDA Toolkit install -- see toolchain_check.py; NVRTC is
    the closest achievable "not through CuPy's wrapper" compilation path, confirmed
    working end to end with zero CuPy objects involved.)
  - ALL memory management (chunked device buffers, pinned host staging buffers) and
    ALL kernel launches go through the raw CUDA Driver API via ctypes
    (cuda_driver.py: cuMemAlloc, cuMemHostAlloc, cuMemcpyHtoDAsync, cuStreamCreate,
    cuLaunchKernel, ...) -- no cupy.ndarray, no cupy memory pool, no cupy stream object
    anywhere in this script.

Two engine variants are implemented and compared, to make the streaming-overlap
contribution measurable rather than assumed:
  (a) run_naive_sequential: chunks processed one at a time, synchronously (H2D copy,
      wait, kernel launch, wait, next chunk) -- out-of-core via chunking ALONE, no
      overlap.
  (b) run_overlapped: double-buffered pinned host staging + 2 device input buffers +
      2 CUDA streams, so chunk i+1's H2D transfer is issued while chunk i's kernel is
      still running on the GPU -- true PCIe-transfer/compute overlap.

Both write into the SAME persistent, device-resident output accumulator (one buffer,
allocated once, never reallocated, atomically added-into by every chunk) so partial
sums correctly accumulate across all 22 chunks; the output is D2H-copied back to the
host exactly ONCE, after all chunks are processed.

Correctness is checked against DuckDB's own GROUP BY SUM result on the identical full
440M-row dataset (DuckDB handles this entirely in its own memory/execution engine,
independent of how the GPU side chunked it).
"""
import ctypes
import gc
import json
import sys
import time

import duckdb
import numpy as np

import cuda_driver as cd
import nvrtc_compile

N_TOTAL = 440_000_000       # 440M rows x 16 bytes/row = 7.04 GB -- exceeds 6GB VRAM
N_GROUPS = 50_000           # same cardinality convention as the main sweep (P02c/P07)
DUCKDB_REPS = 3
CHUNK_ROWS = 20_000_000     # 20M rows x 16 bytes = 320MB/chunk -- well under VRAM
N_CHUNKS = N_TOTAL // CHUNK_ROWS
assert N_CHUNKS * CHUNK_ROWS == N_TOTAL, "this script assumes an exact chunk division"

KERNEL_SRC = r"""
extern "C" __global__
void groupby_sum_chunk(const long long* keys, const double* values, int n, double* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long k = keys[i];
    atomicAdd(&sums[k], values[i]);
}
"""


def gen_data(seed=42):
    print(f"Generating {N_TOTAL:,} rows ({N_TOTAL * 16 / 1e9:.2f} GB in host RAM)...", file=sys.stderr)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    keys = rng.integers(0, N_GROUPS, size=N_TOTAL, dtype=np.int64)
    values = rng.random(size=N_TOTAL, dtype=np.float64)
    t1 = time.perf_counter()
    print(f"  generation took {t1-t0:.1f}s", file=sys.stderr)
    return keys, values


def duckdb_oracle(keys, values):
    print("Computing DuckDB oracle (GROUP BY SUM on the full 440M-row dataset)...", file=sys.stderr)
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    con.sql("PRAGMA disable_progress_bar")
    con.register("fact", {"k": keys, "v": values})
    # round-8 change (F10): one untimed warm-up, then DUCKDB_REPS timed runs (was a single timed run)
    con.sql("SELECT k, SUM(v) AS total FROM fact GROUP BY k").fetchnumpy()
    times, result = [], None
    for rep in range(DUCKDB_REPS):
        t0 = time.perf_counter()
        cols = con.sql("SELECT k, SUM(v) AS total FROM fact GROUP BY k").fetchnumpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        r = np.zeros(N_GROUPS, dtype=np.float64)
        r[np.asarray(cols["k"])] = np.asarray(cols["total"])
        if result is None:
            result = r
        print(f"  DuckDB rep={rep} took {t1-t0:.3f}s", file=sys.stderr)
    con.close()
    return result, times


def make_pinned_view(pinned_ptr, nbytes, dtype):
    """Wrap a cuMemHostAlloc'd buffer as a numpy array for easy host-side memcpy."""
    buf_type = ctypes.c_byte * nbytes
    buf = buf_type.from_address(pinned_ptr.value)
    return np.frombuffer(buf, dtype=dtype)


def run_naive_sequential(keys, values, func, sums_dev, threads=256):
    """Out-of-core via chunking ALONE: one stream, fully synchronous per chunk."""
    stream = cd.stream_create()
    chunk_bytes_k = CHUNK_ROWS * 8
    chunk_bytes_v = CHUNK_ROWS * 8
    d_keys = cd.mem_alloc(chunk_bytes_k)
    d_values = cd.mem_alloc(chunk_bytes_v)
    pinned_k = cd.mem_alloc_host(chunk_bytes_k)
    pinned_v = cd.mem_alloc_host(chunk_bytes_v)
    host_k_view = make_pinned_view(pinned_k, chunk_bytes_k, np.int64)
    host_v_view = make_pinned_view(pinned_v, chunk_bytes_v, np.float64)

    blocks = (CHUNK_ROWS + threads - 1) // threads

    t0 = time.perf_counter()
    for c in range(N_CHUNKS):
        lo = c * CHUNK_ROWS
        hi = lo + CHUNK_ROWS
        host_k_view[:] = keys[lo:hi]
        host_v_view[:] = values[lo:hi]
        cd.memcpy_htod_async(d_keys, pinned_k, chunk_bytes_k, stream)
        cd.memcpy_htod_async(d_values, pinned_v, chunk_bytes_v, stream)
        cd.launch_kernel(
            func, (blocks, 1, 1), (threads, 1, 1),
            [ctypes.c_void_p(d_keys.value), ctypes.c_void_p(d_values.value),
             ctypes.c_int(CHUNK_ROWS), ctypes.c_void_p(sums_dev.value)],
            stream=stream,
        )
        cd.stream_synchronize(stream)  # fully synchronous -- no overlap
    t1 = time.perf_counter()

    cd.mem_free(d_keys)
    cd.mem_free(d_values)
    cd.mem_free_host(pinned_k)
    cd.mem_free_host(pinned_v)
    cd.stream_destroy(stream)
    return t1 - t0


def run_overlapped(keys, values, func, sums_dev, threads=256):
    """Double-buffered: 2 pinned staging buffers, 2 device input buffers, 2 streams --
    chunk i+1's H2D transfer is issued on its own stream while chunk i's kernel is
    still executing on the other stream."""
    streams = [cd.stream_create(), cd.stream_create()]
    chunk_bytes_k = CHUNK_ROWS * 8
    chunk_bytes_v = CHUNK_ROWS * 8
    d_keys = [cd.mem_alloc(chunk_bytes_k), cd.mem_alloc(chunk_bytes_k)]
    d_values = [cd.mem_alloc(chunk_bytes_v), cd.mem_alloc(chunk_bytes_v)]
    pinned_k = [cd.mem_alloc_host(chunk_bytes_k), cd.mem_alloc_host(chunk_bytes_k)]
    pinned_v = [cd.mem_alloc_host(chunk_bytes_v), cd.mem_alloc_host(chunk_bytes_v)]
    host_k_views = [make_pinned_view(pinned_k[0], chunk_bytes_k, np.int64),
                    make_pinned_view(pinned_k[1], chunk_bytes_k, np.int64)]
    host_v_views = [make_pinned_view(pinned_v[0], chunk_bytes_v, np.float64),
                    make_pinned_view(pinned_v[1], chunk_bytes_v, np.float64)]

    blocks = (CHUNK_ROWS + threads - 1) // threads

    t0 = time.perf_counter()
    for c in range(N_CHUNKS):
        slot = c % 2
        lo = c * CHUNK_ROWS
        hi = lo + CHUNK_ROWS
        if c >= 2:
            # MUST wait for the PREVIOUS use of this slot's pinned buffer (2
            # iterations ago, same slot) to finish being read by the H2D copy
            # BEFORE overwriting it now -- doing this check AFTER the fill (an
            # earlier, buggy version of this function did exactly that) would be a
            # real race: the host could overwrite memory the DMA engine is still
            # reading from. In practice this sync returns almost immediately,
            # because the other slot's stream has had a full iteration's worth of
            # host-side work to finish in; that gap is precisely what produces the
            # overlap between slot 0 and slot 1's GPU work.
            cd.stream_synchronize(streams[slot])
        host_k_views[slot][:] = keys[lo:hi]
        host_v_views[slot][:] = values[lo:hi]
        cd.memcpy_htod_async(d_keys[slot], pinned_k[slot], chunk_bytes_k, streams[slot])
        cd.memcpy_htod_async(d_values[slot], pinned_v[slot], chunk_bytes_v, streams[slot])
        cd.launch_kernel(
            func, (blocks, 1, 1), (threads, 1, 1),
            [ctypes.c_void_p(d_keys[slot].value), ctypes.c_void_p(d_values[slot].value),
             ctypes.c_int(CHUNK_ROWS), ctypes.c_void_p(sums_dev.value)],
            stream=streams[slot],
        )
    # drain both streams at the end
    cd.stream_synchronize(streams[0])
    cd.stream_synchronize(streams[1])
    t1 = time.perf_counter()

    for s in streams:
        cd.stream_destroy(s)
    for p in d_keys + d_values:
        cd.mem_free(p)
    for p in pinned_k + pinned_v:
        cd.mem_free_host(p)
    return t1 - t0


def main():
    cd.init()
    device = cd.device_get(0)
    ctx = cd.ctx_create(device)

    ptx, log = nvrtc_compile.compile_to_ptx(KERNEL_SRC, "groupby_sum_chunk.cu")
    print(f"NVRTC compile log: {log!r}", file=sys.stderr)
    module = cd.module_load_data(ptx)
    func = cd.module_get_function(module, b"groupby_sum_chunk")

    # Untimed warm-up: one trivial launch to absorb first-launch/lazy-init driver
    # overhead, same discipline as every other GPU benchmark in this file (separate
    # warm-up, never counted in the timed measurement).
    warm_stream = cd.stream_create()
    warm_keys = cd.mem_alloc(8)
    warm_vals = cd.mem_alloc(8)
    warm_sums = cd.mem_alloc(N_GROUPS * 8)
    cd.memset_d8(warm_sums, 0, N_GROUPS * 8)
    cd.launch_kernel(func, (1, 1, 1), (1, 1, 1),
                      [ctypes.c_void_p(warm_keys.value), ctypes.c_void_p(warm_vals.value),
                       ctypes.c_int(0), ctypes.c_void_p(warm_sums.value)],
                      stream=warm_stream)
    cd.stream_synchronize(warm_stream)
    cd.mem_free(warm_keys)
    cd.mem_free(warm_vals)
    cd.mem_free(warm_sums)
    cd.stream_destroy(warm_stream)
    print("Warm-up launch done (untimed).", file=sys.stderr)

    keys, values = gen_data()
    oracle, oracle_times = duckdb_oracle(keys, values)
    oracle_time_s = float(np.mean(oracle_times))

    N_REPS = 3  # n>=3, same convention as the rest of this file; the full 440M-row
    # pipeline is expensive enough (~1-2s/rep for the GPU side, but data generation
    # and the DuckDB oracle are each computed ONCE and reused across reps, not
    # regenerated per rep -- regenerating a fresh 7GB dataset per rep would not change
    # what is being measured, since the GPU timing never includes generation anyway)
    results = {}
    for label, runner in [("naive_sequential", run_naive_sequential), ("overlapped", run_overlapped)]:
        elapsed_list = []
        max_abs_diff_list = []
        for rep in range(N_REPS):
            sums_dev = cd.mem_alloc(N_GROUPS * 8)
            cd.memset_d8(sums_dev, 0, N_GROUPS * 8)
            cd.ctx_synchronize()

            elapsed = runner(keys, values, func, sums_dev)

            host_sums = np.zeros(N_GROUPS, dtype=np.float64)
            cd.memcpy_dtoh(host_sums.ctypes.data_as(ctypes.c_void_p), sums_dev, N_GROUPS * 8)
            cd.mem_free(sums_dev)

            max_abs_diff = float(np.max(np.abs(host_sums - oracle)))
            elapsed_list.append(elapsed)
            max_abs_diff_list.append(max_abs_diff)
            print(f"[{label}] rep={rep} elapsed={elapsed:.4f}s throughput={N_TOTAL/elapsed:.3e} rows/s "
                  f"max_abs_diff={max_abs_diff:.3e}", file=sys.stderr)
            gc.collect()

        mean_elapsed = float(np.mean(elapsed_list))
        results[label] = {
            "elapsed_s_list": elapsed_list,
            "mean_elapsed_s": mean_elapsed,
            "std_elapsed_s": float(np.std(elapsed_list)),
            "throughput_rows_per_s": N_TOTAL / mean_elapsed,
            "max_abs_diff_list": max_abs_diff_list,
            "max_abs_diff": max(max_abs_diff_list),
        }

    cd.ctx_destroy(ctx)

    overlap_speedup = results["naive_sequential"]["mean_elapsed_s"] / results["overlapped"]["mean_elapsed_s"]
    duckdb_vs_overlapped = oracle_time_s / results["overlapped"]["mean_elapsed_s"]

    output = {
        "n_total_rows": N_TOTAL,
        "n_groups": N_GROUPS,
        "chunk_rows": CHUNK_ROWS,
        "n_chunks": N_CHUNKS,
        "total_dataset_bytes": N_TOTAL * 16,
        "total_dataset_gb": N_TOTAL * 16 / 1e9,
        "gpu_vram_total_mib": 6144,
        "duckdb_times_s": oracle_times,
        "duckdb_mean_s": oracle_time_s,
        "duckdb_std_s": float(np.std(oracle_times)),
        "results": results,
        "overlap_speedup_x": overlap_speedup,
        "speedup_vs_duckdb_overlapped_x": duckdb_vs_overlapped,
        "speedup_vs_duckdb_overlapped_x_per_duckdb_rep": [t / results["overlapped"]["mean_elapsed_s"] for t in oracle_times],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
