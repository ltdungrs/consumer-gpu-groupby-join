# -*- coding: utf-8 -*-
"""
P10b [OOC-JOIN] -- out-of-core hash-JOIN, round 5 (2026-11-11).

Extends P10a's "not through CuPy" infrastructure (NVRTC via ctypes + raw CUDA Driver
API via ctypes, zero CuPy objects anywhere) to a genuine out-of-core JOIN:
  - Dimension table (50,000 sparse unique keys from KEY_SPACE=500,000 -- SAME sparse-
    key convention as P08/P03b) is hashed into an open-addressing table ONCE via the
    build_hash_table kernel; that table is small (~2MB) and stays GPU-resident for the
    WHOLE run -- it is not part of the out-of-core problem.
  - Fact table (900,000,000 rows, keys only, 8 bytes/row = 7.2 GB) is the part that
    does NOT fit in this GPU's 6GB VRAM (5.5GB free, measured) -- it is streamed
    through the probe_hash_table kernel in 45 chunks of 20,000,000 rows (160MB/chunk),
    exactly mirroring P10a's chunk-sizing convention.
  - Two variants, same isolation-of-contribution design as P10a: naive_sequential (one
    stream, fully synchronous: H2D fact chunk -> probe -> D2H result chunk, wait, next
    chunk) vs overlapped (double-buffered pinned host staging for BOTH the fact-key
    INPUT and the result OUTPUT, 2 device buffer sets, 2 CUDA streams -- chunk i+1's
    H2D can start while chunk i's probe+D2H are still in flight on the other stream).

Correctness: each chunk's GPU result is checked IMMEDIATELON arrival against an
INDEPENDENT oracle -- a dense lookup array (key_to_attr_dense[key] = attr or -1),
built directly from the dimension table via plain numpy indexing, with NO relation to
either the hash-table algorithm or the GPU kernels under test. Results are compared
per chunk and discarded (not accumulated into a second 7.2GB host array) to keep host
RAM usage modest. A SEPARATE small sparse-key correctness test (50,000 keys drawn from
the full KEY_SPACE, mostly NOT in the dimension table -- same convention as P08b)
exercises the identical build+probe kernels directly, to verify not-matched handling
(sentinel -1) exactly as already established.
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

KEY_SPACE = 500_000
DIM_SIZE = 50_000
N_TOTAL = 900_000_000       # fact keys only, 8 bytes/row = 7.2 GB -- exceeds 6GB VRAM
CHUNK_ROWS = 20_000_000     # 20M rows x 8 bytes = 160MB/chunk -- well under VRAM
N_CHUNKS = N_TOTAL // CHUNK_ROWS
assert N_CHUNKS * CHUNK_ROWS == N_TOTAL

import pathlib
_KERNEL_PATH = pathlib.Path(__file__).parent / "hashjoin_build_probe.cu"
with open(_KERNEL_PATH, "r", encoding="utf-8") as f:
    KERNEL_SRC = f.read()


def next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


TABLE_SIZE = next_pow2(int(DIM_SIZE / 0.5))  # load factor 50%, same as P08


def gen_dim_table(seed=42):
    rng = np.random.default_rng(seed)
    dim_keys = np.sort(rng.choice(KEY_SPACE, size=DIM_SIZE, replace=False)).astype(np.int64)
    dim_attr = rng.integers(0, 100, size=DIM_SIZE, dtype=np.int64)
    return dim_keys, dim_attr


def gen_fact_keys_matching(dim_keys, n_rows, seed=43):
    """Fact keys sampled FROM dim_keys -- 100% match rate, same convention as the
    TIMED P08/P03b sweep (not the separate sparse-random correctness check below)."""
    rng = np.random.default_rng(seed)
    return rng.choice(dim_keys, size=n_rows, replace=True).astype(np.int64)


def build_dense_oracle(dim_keys, dim_attr):
    oracle = np.full(KEY_SPACE, -1, dtype=np.int64)
    oracle[dim_keys] = dim_attr
    return oracle


def make_pinned_view(pinned_ptr, nbytes, dtype):
    buf_type = ctypes.c_byte * nbytes
    buf = buf_type.from_address(pinned_ptr.value)
    return np.frombuffer(buf, dtype=dtype)


def build_hash_table_once(build_func, dim_keys, dim_attr):
    d_dim_keys = cd.mem_alloc(DIM_SIZE * 8)
    d_dim_attr = cd.mem_alloc(DIM_SIZE * 8)
    cd.memcpy_htod_async(d_dim_keys, dim_keys.ctypes.data_as(ctypes.c_void_p), DIM_SIZE * 8, None)
    cd.memcpy_htod_async(d_dim_attr, dim_attr.ctypes.data_as(ctypes.c_void_p), DIM_SIZE * 8, None)
    cd.ctx_synchronize()

    table_keys = cd.mem_alloc(TABLE_SIZE * 8)
    table_vals = cd.mem_alloc(TABLE_SIZE * 8)
    cd.memset_d8(table_keys, 0xFF, TABLE_SIZE * 8)  # all-1 bits = EMPTY sentinel (uint64 max)

    threads = 256
    blocks = (DIM_SIZE + threads - 1) // threads
    cd.launch_kernel(
        build_func, (blocks, 1, 1), (threads, 1, 1),
        [ctypes.c_void_p(d_dim_keys.value), ctypes.c_void_p(d_dim_attr.value),
         ctypes.c_int(DIM_SIZE), ctypes.c_void_p(table_keys.value),
         ctypes.c_void_p(table_vals.value), ctypes.c_int(TABLE_SIZE)],
        stream=None,
    )
    cd.ctx_synchronize()
    cd.mem_free(d_dim_keys)
    cd.mem_free(d_dim_attr)
    return table_keys, table_vals


def run_naive_sequential(fact_keys, probe_func, table_keys, table_vals, oracle, threads=256):
    stream = cd.stream_create()
    chunk_bytes = CHUNK_ROWS * 8
    d_fact = cd.mem_alloc(chunk_bytes)
    d_out = cd.mem_alloc(chunk_bytes)
    pinned_in = cd.mem_alloc_host(chunk_bytes)
    pinned_out = cd.mem_alloc_host(chunk_bytes)
    host_in_view = make_pinned_view(pinned_in, chunk_bytes, np.int64)
    host_out_view = make_pinned_view(pinned_out, chunk_bytes, np.int64)

    blocks = (CHUNK_ROWS + threads - 1) // threads
    total_mismatches = 0

    t0 = time.perf_counter()
    for c in range(N_CHUNKS):
        lo = c * CHUNK_ROWS
        hi = lo + CHUNK_ROWS
        host_in_view[:] = fact_keys[lo:hi]
        cd.memcpy_htod_async(d_fact, pinned_in, chunk_bytes, stream)
        cd.launch_kernel(
            probe_func, (blocks, 1, 1), (threads, 1, 1),
            [ctypes.c_void_p(d_fact.value), ctypes.c_int(CHUNK_ROWS),
             ctypes.c_void_p(table_keys.value), ctypes.c_void_p(table_vals.value),
             ctypes.c_int(TABLE_SIZE), ctypes.c_void_p(d_out.value)],
            stream=stream,
        )
        cd.memcpy_dtoh_async(pinned_out, d_out, chunk_bytes, stream)
        cd.stream_synchronize(stream)  # fully synchronous -- no overlap
        chunk_oracle = oracle[fact_keys[lo:hi]]
        total_mismatches += int(np.sum(host_out_view != chunk_oracle))
    t1 = time.perf_counter()

    cd.mem_free(d_fact)
    cd.mem_free(d_out)
    cd.mem_free_host(pinned_in)
    cd.mem_free_host(pinned_out)
    cd.stream_destroy(stream)
    return t1 - t0, total_mismatches


def run_overlapped(fact_keys, probe_func, table_keys, table_vals, oracle, threads=256):
    streams = [cd.stream_create(), cd.stream_create()]
    chunk_bytes = CHUNK_ROWS * 8
    d_fact = [cd.mem_alloc(chunk_bytes), cd.mem_alloc(chunk_bytes)]
    d_out = [cd.mem_alloc(chunk_bytes), cd.mem_alloc(chunk_bytes)]
    pinned_in = [cd.mem_alloc_host(chunk_bytes), cd.mem_alloc_host(chunk_bytes)]
    pinned_out = [cd.mem_alloc_host(chunk_bytes), cd.mem_alloc_host(chunk_bytes)]
    host_in_views = [make_pinned_view(pinned_in[0], chunk_bytes, np.int64),
                     make_pinned_view(pinned_in[1], chunk_bytes, np.int64)]
    host_out_views = [make_pinned_view(pinned_out[0], chunk_bytes, np.int64),
                      make_pinned_view(pinned_out[1], chunk_bytes, np.int64)]

    blocks = (CHUNK_ROWS + threads - 1) // threads
    total_mismatches = 0

    t0 = time.perf_counter()
    for c in range(N_CHUNKS):
        slot = c % 2
        lo = c * CHUNK_ROWS
        hi = lo + CHUNK_ROWS
        if c >= 2:
            # MUST finish the PREVIOUS use of this slot (both the H2D read of
            # pinned_in[slot] and the D2H write of pinned_out[slot]) before reusing
            # either buffer now -- same race-condition lesson as P10a, applied to
            # BOTH the input AND output pinned buffers this time (P10a only had an
            # input buffer to worry about; JOIN also streams output back per chunk).
            cd.stream_synchronize(streams[slot])
            chunk_oracle_prev = oracle[fact_keys[(c - 2) * CHUNK_ROWS:(c - 2) * CHUNK_ROWS + CHUNK_ROWS]]
            total_mismatches += int(np.sum(host_out_views[slot] != chunk_oracle_prev))
        host_in_views[slot][:] = fact_keys[lo:hi]
        cd.memcpy_htod_async(d_fact[slot], pinned_in[slot], chunk_bytes, streams[slot])
        cd.launch_kernel(
            probe_func, (blocks, 1, 1), (threads, 1, 1),
            [ctypes.c_void_p(d_fact[slot].value), ctypes.c_int(CHUNK_ROWS),
             ctypes.c_void_p(table_keys.value), ctypes.c_void_p(table_vals.value),
             ctypes.c_int(TABLE_SIZE), ctypes.c_void_p(d_out[slot].value)],
            stream=streams[slot],
        )
        cd.memcpy_dtoh_async(pinned_out[slot], d_out[slot], chunk_bytes, streams[slot])
    # drain both streams and verify the last 2 chunks (not yet checked in the loop)
    for slot in (0, 1):
        cd.stream_synchronize(streams[slot])
    for c in range(max(0, N_CHUNKS - 2), N_CHUNKS):
        slot = c % 2
        lo = c * CHUNK_ROWS
        hi = lo + CHUNK_ROWS
        chunk_oracle = oracle[fact_keys[lo:hi]]
        total_mismatches += int(np.sum(host_out_views[slot] != chunk_oracle))
    t1 = time.perf_counter()

    for s in streams:
        cd.stream_destroy(s)
    for p in d_fact + d_out:
        cd.mem_free(p)
    for p in pinned_in + pinned_out:
        cd.mem_free_host(p)
    return t1 - t0, total_mismatches


def duckdb_join_time(dim_keys, dim_attr, fact_keys, n_reps=3):
    """Returns (row_level_times_list, aggregate_only_times_list), each of length n_reps.

    ROUND 6 FIX (research-producer's round-5 addendum finding): round 5 called this
    function exactly ONCE (n=1) for the "fair" headline number -- breaking the n>=3
    convention every OTHER DuckDB comparison in this file follows. The producer's own
    independent single-shot re-run got a near-tie (1.002x) where round 5 reported a
    clear win (1.161x), purely from ordinary run-to-run system variance landing close
    to the 1.0x boundary -- exactly where under-replication is most likely to mislead.
    Fixed by repeating BOTH queries n_reps times (default 3, same convention as every
    other comparison in this file) within one connection, with one untimed warm-up
    rep first (same warm-up discipline as the rest of this file).

    row_level: "CREATE TEMP TABLE ... AS SELECT" materializes the FULL per-row join
    result (one row per fact row, same semantic task the GPU pipeline performs and
    transfers back to host) -- but INSIDE DuckDB's own storage/buffer manager, not
    fetched into a Python/numpy array, so it does not ALSO need a 6.7GB extra
    Python-side array on top of the 7.2GB fact_keys array already resident (a plain
    ".fetchnumpy()" SELECT, as used in the smaller P08/round-2/3 JOIN sweeps, is fine
    at those scales but OOM'd here at 900M rows -- see round-5 MANIFEST.md "What was
    tried and discarded"). This is the FAIR, apples-to-apples number: same per-row
    output as the GPU side.
    aggregate_only: a count+sum query that still forces the full join computation but
    materializes only one output row -- NOT a fair comparison to the GPU pipeline
    (which must write and transfer back a full per-row result), kept only as a cheap
    secondary reference, clearly labeled as such.
    """
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    con.sql("PRAGMA disable_progress_bar")
    con.register("fact_df", {"fk": fact_keys})
    con.register("dim_df", {"dk": dim_keys, "attr": dim_attr})

    def one_row_level():
        t0 = time.perf_counter()
        con.sql(
            "CREATE TEMP TABLE result AS SELECT dim_df.attr AS attr FROM fact_df "
            "LEFT JOIN dim_df ON fact_df.fk = dim_df.dk"
        )
        t1 = time.perf_counter()
        row_count = con.sql("SELECT count(*) FROM result").fetchall()[0][0]
        assert row_count == len(fact_keys), "DuckDB row-level materialization row count mismatch"
        con.sql("DROP TABLE result")
        return t1 - t0

    def one_aggregate_only():
        t0 = time.perf_counter()
        con.sql("SELECT count(*), sum(dim_df.attr) FROM fact_df LEFT JOIN dim_df ON fact_df.fk=dim_df.dk").fetchall()
        t1 = time.perf_counter()
        return t1 - t0

    # untimed warm-up (one of each, not counted) -- same discipline as the rest of
    # this file's warm-up-before-measuring convention
    one_row_level()
    one_aggregate_only()

    row_level_times = []
    aggregate_only_times = []
    for rep in range(n_reps):
        rl = one_row_level()
        row_level_times.append(rl)
        ag = one_aggregate_only()
        aggregate_only_times.append(ag)
        print(f"[duckdb] rep={rep} row_level={rl:.4f}s aggregate_only={ag:.4f}s", file=sys.stderr)

    con.close()
    return row_level_times, aggregate_only_times


def sparse_key_correctness_check(probe_func, table_keys, table_vals, oracle, n_check=50_000, seed=44):
    """Same convention as P08b: keys from the FULL KEY_SPACE, mostly NOT in dim_keys."""
    rng = np.random.default_rng(seed)
    sparse_keys = rng.integers(0, KEY_SPACE, size=n_check, dtype=np.int64)
    d_fact = cd.mem_alloc(n_check * 8)
    d_out = cd.mem_alloc(n_check * 8)
    cd.memcpy_htod_async(d_fact, sparse_keys.ctypes.data_as(ctypes.c_void_p), n_check * 8, None)
    threads = 256
    blocks = (n_check + threads - 1) // threads
    cd.launch_kernel(
        probe_func, (blocks, 1, 1), (threads, 1, 1),
        [ctypes.c_void_p(d_fact.value), ctypes.c_int(n_check),
         ctypes.c_void_p(table_keys.value), ctypes.c_void_p(table_vals.value),
         ctypes.c_int(TABLE_SIZE), ctypes.c_void_p(d_out.value)],
        stream=None,
    )
    cd.ctx_synchronize()
    host_out = np.zeros(n_check, dtype=np.int64)
    cd.memcpy_dtoh(host_out.ctypes.data_as(ctypes.c_void_p), d_out, n_check * 8)
    cd.mem_free(d_fact)
    cd.mem_free(d_out)

    chunk_oracle = oracle[sparse_keys]
    n_unmatched_oracle = int(np.sum(chunk_oracle == -1))
    mismatches = int(np.sum(host_out != chunk_oracle))
    return {
        "n_check": n_check,
        "n_unmatched_oracle": n_unmatched_oracle,
        "n_matched_oracle": n_check - n_unmatched_oracle,
        "mismatches": mismatches,
    }


def main():
    cd.init()
    device = cd.device_get(0)
    ctx = cd.ctx_create(device)

    build_ptx, build_log = nvrtc_compile.compile_to_ptx(KERNEL_SRC, "hashjoin_build_probe.cu")
    print(f"NVRTC compile log: {build_log!r}", file=sys.stderr)
    module = cd.module_load_data(build_ptx)
    build_func = cd.module_get_function(module, b"build_hash_table")
    probe_func = cd.module_get_function(module, b"probe_hash_table")

    dim_keys, dim_attr = gen_dim_table()
    oracle = build_dense_oracle(dim_keys, dim_attr)

    table_keys, table_vals = build_hash_table_once(build_func, dim_keys, dim_attr)
    cd.ctx_synchronize()
    print("Hash table built once (dimension table, GPU-resident for the whole run).", file=sys.stderr)

    sparse_result = sparse_key_correctness_check(probe_func, table_keys, table_vals, oracle)
    print(f"Sparse-key correctness check: {sparse_result}", file=sys.stderr)

    # Untimed warm-up of the probe kernel at chunk scale (absorb first-launch overhead)
    warm_fact = cd.mem_alloc(8)
    warm_out = cd.mem_alloc(8)
    warm_stream = cd.stream_create()
    cd.launch_kernel(probe_func, (1, 1, 1), (1, 1, 1),
                      [ctypes.c_void_p(warm_fact.value), ctypes.c_int(0),
                       ctypes.c_void_p(table_keys.value), ctypes.c_void_p(table_vals.value),
                       ctypes.c_int(TABLE_SIZE), ctypes.c_void_p(warm_out.value)],
                      stream=warm_stream)
    cd.stream_synchronize(warm_stream)
    cd.mem_free(warm_fact)
    cd.mem_free(warm_out)
    cd.stream_destroy(warm_stream)
    print("Warm-up probe launch done (untimed).", file=sys.stderr)

    print(f"Generating {N_TOTAL:,} fact keys ({N_TOTAL * 8 / 1e9:.2f} GB in host RAM)...", file=sys.stderr)
    t0 = time.perf_counter()
    fact_keys = gen_fact_keys_matching(dim_keys, N_TOTAL)
    print(f"  generation took {time.perf_counter()-t0:.1f}s", file=sys.stderr)

    N_REPS = 3
    duckdb_row_level_list, duckdb_aggregate_only_list = duckdb_join_time(
        dim_keys, dim_attr, fact_keys, n_reps=N_REPS)
    duckdb_row_level_mean = float(np.mean(duckdb_row_level_list))
    duckdb_row_level_std = float(np.std(duckdb_row_level_list))
    duckdb_aggregate_only_mean = float(np.mean(duckdb_aggregate_only_list))
    duckdb_aggregate_only_std = float(np.std(duckdb_aggregate_only_list))
    print(f"DuckDB JOIN time (full {N_TOTAL:,}-row fact table, n={N_REPS}): "
          f"row_level mean={duckdb_row_level_mean:.4f}s std={duckdb_row_level_std:.4f}s (fair comparison) "
          f"aggregate_only mean={duckdb_aggregate_only_mean:.4f}s std={duckdb_aggregate_only_std:.4f}s "
          f"(NOT fair, secondary reference)", file=sys.stderr)

    results = {}
    for label, runner in [("naive_sequential", run_naive_sequential), ("overlapped", run_overlapped)]:
        elapsed_list = []
        mismatch_list = []
        for rep in range(N_REPS):
            elapsed, mismatches = runner(fact_keys, probe_func, table_keys, table_vals, oracle)
            elapsed_list.append(elapsed)
            mismatch_list.append(mismatches)
            print(f"[{label}] rep={rep} elapsed={elapsed:.4f}s throughput={N_TOTAL/elapsed:.3e} rows/s "
                  f"mismatches={mismatches}", file=sys.stderr)
            gc.collect()
        results[label] = {
            "elapsed_s_list": elapsed_list,
            "mean_elapsed_s": float(np.mean(elapsed_list)),
            "std_elapsed_s": float(np.std(elapsed_list)),
            "throughput_rows_per_s": N_TOTAL / float(np.mean(elapsed_list)),
            "mismatch_list": mismatch_list,
            "total_mismatches": sum(mismatch_list),
        }

    cd.mem_free(table_keys)
    cd.mem_free(table_vals)
    cd.ctx_destroy(ctx)

    overlap_speedup = results["naive_sequential"]["mean_elapsed_s"] / results["overlapped"]["mean_elapsed_s"]
    duckdb_rowlevel_vs_overlapped = duckdb_row_level_mean / results["overlapped"]["mean_elapsed_s"]
    duckdb_aggonly_vs_overlapped = duckdb_aggregate_only_mean / results["overlapped"]["mean_elapsed_s"]

    output = {
        "key_space": KEY_SPACE,
        "dim_size": DIM_SIZE,
        "table_size": TABLE_SIZE,
        "n_total_rows": N_TOTAL,
        "chunk_rows": CHUNK_ROWS,
        "n_chunks": N_CHUNKS,
        "total_fact_keys_bytes": N_TOTAL * 8,
        "total_fact_keys_gb": N_TOTAL * 8 / 1e9,
        "gpu_vram_total_mib": 6144,
        "sparse_key_correctness_check": sparse_result,
        "duckdb_row_level_join_time_s_list": duckdb_row_level_list,
        "duckdb_row_level_join_time_s_mean": duckdb_row_level_mean,
        "duckdb_row_level_join_time_s_std": duckdb_row_level_std,
        "duckdb_aggregate_only_time_s_list": duckdb_aggregate_only_list,
        "duckdb_aggregate_only_time_s_mean": duckdb_aggregate_only_mean,
        "duckdb_aggregate_only_time_s_std": duckdb_aggregate_only_std,
        "results": results,
        "overlap_speedup_x": overlap_speedup,
        "speedup_vs_duckdb_rowlevel_overlapped_x": duckdb_rowlevel_vs_overlapped,
        "speedup_vs_duckdb_aggregate_only_overlapped_x_NOT_FAIR": duckdb_aggonly_vs_overlapped,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
