# -*- coding: utf-8 -*-
"""
Round 3 fix 2 investigation (2026-11-11) -- research-producer's round-2 review found an
unexplained hash-join-vs-DuckDB anomaly at 20,000,000 rows in
round2's results/P08_join_hashjoin_v2_noOrderBy.json: compute-only times
[0.0168, 0.0664, 0.0882, 0.0878, 0.0887]s -- repetition 0 fast, repetitions 1-4 each
3.9-5.3x SLOWER. This investigates with the SAME rigor P08c (round 1) applied to the
100M-row sort-merge noise: more repetitions, per-rep clock sampling.

Part A: hash-join ALONE, back-to-back, no DuckDB/sort-merge interleaved -- tests
whether 20M rows is intrinsically unstable for hash-join by itself.
Part B: hash-join interleaved with a DuckDB call every repetition (mimicking the real
join_point_worker.py loop order: duckdb -> hashjoin -> sortmerge) -- tests whether the
anomaly needs the interleaving to appear, consistent with the already-established
clock-recovery mechanism (DINH CHINH from P08c's 100M sort-merge investigation).
"""
import json
import subprocess
import sys
import time

import cupy as cp
import duckdb
import numpy as np
import pandas as pd

KEY_SPACE = 500_000
DIM_SIZE = 50_000
N_ROWS = 20_000_000
N_REPS = 15

BUILD_KERNEL_SRC = r"""
extern "C" __global__
void build_hash_table(const long long* dim_keys, const long long* dim_vals, int n_dim,
                       unsigned long long* table_keys, long long* table_vals, int table_size) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_dim) return;
    unsigned long long key = (unsigned long long)dim_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    while (true) {
        unsigned long long old = atomicCAS(&table_keys[slot], EMPTY, key);
        if (old == EMPTY || old == key) {
            table_vals[slot] = dim_vals[i];
            return;
        }
        slot = (slot + 1) & mask;
    }
}
"""
PROBE_KERNEL_SRC = r"""
extern "C" __global__
void probe_hash_table(const long long* fact_keys, int n_fact,
                       const unsigned long long* table_keys, const long long* table_vals,
                       int table_size, long long* out_vals, int* out_matched) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_fact) return;
    unsigned long long key = (unsigned long long)fact_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    for (int steps = 0; steps < table_size; steps++) {
        unsigned long long cur = table_keys[slot];
        if (cur == EMPTY) { out_vals[i] = -1; out_matched[i] = 0; return; }
        if (cur == key) { out_vals[i] = table_vals[slot]; out_matched[i] = 1; return; }
        slot = (slot + 1) & mask;
    }
    out_vals[i] = -1; out_matched[i] = 0;
}
"""
_build_kernel = cp.RawKernel(BUILD_KERNEL_SRC, "build_hash_table")
_probe_kernel = cp.RawKernel(PROBE_KERNEL_SRC, "probe_hash_table")


def next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


def clk():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,memory.used",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    parts = out.stdout.strip().split(",")
    return {
        "sm_mhz": int(parts[0].strip().split()[0]),
        "mem_mhz": int(parts[1].strip().split()[0]),
        "temp_c": int(parts[2].strip()),
        "power_w": float(parts[3].strip().split()[0]),
        "mem_used_mib": int(parts[4].strip().split()[0]),
    }


def gpu_build_table(dim_keys_gpu, dim_attr_gpu, load_factor=0.5):
    table_size = next_pow2(int(DIM_SIZE / load_factor))
    table_keys = cp.full(table_size, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
    table_vals = cp.full(table_size, -1, dtype=cp.int64)
    threads = 256
    blocks = (DIM_SIZE + threads - 1) // threads
    _build_kernel(
        (blocks,), (threads,),
        (dim_keys_gpu, dim_attr_gpu, np.int32(DIM_SIZE), table_keys, table_vals, np.int32(table_size)),
    )
    cp.cuda.Stream.null.synchronize()
    return table_keys, table_vals, table_size


def gpu_probe_table(fact_keys_gpu, table_keys, table_vals, table_size):
    n_fact = fact_keys_gpu.shape[0]
    out_vals = cp.empty(n_fact, dtype=cp.int64)
    out_matched = cp.empty(n_fact, dtype=cp.int32)
    threads = 256
    blocks = (n_fact + threads - 1) // threads
    _probe_kernel(
        (blocks,), (threads,),
        (fact_keys_gpu, np.int32(n_fact), table_keys, table_vals, np.int32(table_size), out_vals, out_matched),
    )
    cp.cuda.Stream.null.synchronize()
    return out_vals, out_matched


def part_a_isolated(fact_keys_gpu, dim_keys_gpu, dim_attr_gpu):
    """Hash-join compute-only, back-to-back, no CPU work interleaved."""
    def run_once():
        tk, tv, ts = gpu_build_table(dim_keys_gpu, dim_attr_gpu)
        ov, om = gpu_probe_table(fact_keys_gpu, tk, tv, ts)
        cp.cuda.Stream.null.synchronize()
        return tk, tv, ov, om

    run_once()  # untimed warm-up
    records = []
    for i in range(N_REPS):
        c0 = clk()
        t0 = time.perf_counter()
        run_once()
        t1 = time.perf_counter()
        c1 = clk()
        records.append({"rep": i, "elapsed_s": t1 - t0, "clk_before_sm": c0["sm_mhz"], "clk_after_sm": c1["sm_mhz"]})
        print(f"[PartA] rep={i} elapsed={t1-t0:.5f}s clk_before={c0['sm_mhz']}MHz clk_after={c1['sm_mhz']}MHz",
              file=sys.stderr)
    return records


def duckdb_join_for_interleave(fact_keys, dim_keys, dim_attr):
    fact_df = pd.DataFrame({"rid": np.arange(len(fact_keys)), "fk": fact_keys})
    dim_df = pd.DataFrame({"dk": dim_keys, "attr": dim_attr})
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    con.sql("PRAGMA disable_progress_bar")
    t0 = time.perf_counter()
    con.sql("SELECT fact_df.rid, dim_df.attr FROM fact_df LEFT JOIN dim_df ON fact_df.fk=dim_df.dk").fetchnumpy()
    t1 = time.perf_counter()
    con.close()
    return t1 - t0


def part_b_interleaved(fact_keys, dim_keys, dim_attr, fact_keys_gpu, dim_keys_gpu, dim_attr_gpu):
    """Hash-join compute-only, with one DuckDB JOIN call before each rep (mimics the
    real join_point_worker.py loop order: duckdb -> hashjoin -> sortmerge)."""
    def run_once():
        tk, tv, ts = gpu_build_table(dim_keys_gpu, dim_attr_gpu)
        ov, om = gpu_probe_table(fact_keys_gpu, tk, tv, ts)
        cp.cuda.Stream.null.synchronize()
        return tk, tv, ov, om

    run_once()  # untimed warm-up
    records = []
    for i in range(N_REPS):
        db_t = duckdb_join_for_interleave(fact_keys, dim_keys, dim_attr)
        c0 = clk()
        t0 = time.perf_counter()
        run_once()
        t1 = time.perf_counter()
        c1 = clk()
        records.append({
            "rep": i, "duckdb_s": db_t, "elapsed_s": t1 - t0,
            "clk_before_sm": c0["sm_mhz"], "clk_after_sm": c1["sm_mhz"],
        })
        print(f"[PartB] rep={i} duckdb={db_t:.4f}s elapsed={t1-t0:.5f}s "
              f"clk_before={c0['sm_mhz']}MHz clk_after={c1['sm_mhz']}MHz", file=sys.stderr)
    return records


def main():
    rng = np.random.default_rng(42)
    dim_keys = np.sort(rng.choice(KEY_SPACE, size=DIM_SIZE, replace=False)).astype(np.int64)
    dim_attr = rng.integers(0, 100, size=DIM_SIZE, dtype=np.int64)
    fact_keys = rng.choice(dim_keys, size=N_ROWS, replace=True).astype(np.int64)

    dim_keys_gpu = cp.asarray(dim_keys)
    dim_attr_gpu = cp.asarray(dim_attr)
    fact_keys_gpu = cp.asarray(fact_keys)

    print("=== Part A: isolated back-to-back hash-join at 20M rows ===", file=sys.stderr)
    part_a = part_a_isolated(fact_keys_gpu, dim_keys_gpu, dim_attr_gpu)

    print("=== Part B: hash-join interleaved with DuckDB JOIN calls at 20M rows ===", file=sys.stderr)
    part_b = part_b_interleaved(fact_keys, dim_keys, dim_attr, fact_keys_gpu, dim_keys_gpu, dim_attr_gpu)

    a_elapsed = [r["elapsed_s"] for r in part_a]
    b_elapsed = [r["elapsed_s"] for r in part_b]
    print(json.dumps({
        "n_rows": N_ROWS,
        "n_reps": N_REPS,
        "part_a_isolated": {
            "records": part_a,
            "elapsed_s_list": a_elapsed,
            "mean_s": float(np.mean(a_elapsed)),
            "std_s": float(np.std(a_elapsed)),
            "min_s": float(np.min(a_elapsed)),
            "max_s": float(np.max(a_elapsed)),
        },
        "part_b_interleaved": {
            "records": part_b,
            "elapsed_s_list": b_elapsed,
            "mean_s": float(np.mean(b_elapsed)),
            "std_s": float(np.std(b_elapsed)),
            "min_s": float(np.min(b_elapsed)),
            "max_s": float(np.max(b_elapsed)),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
