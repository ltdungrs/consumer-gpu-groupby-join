# -*- coding: utf-8 -*-
"""
P07 [VERIFY-CARDINALITY] — feature_044, round 1 (2026-11-11).

P07a: GROUP BY+SUM at EXACTLY 10,000 groups, at the fact-table scales already used in
      the main sweep (1/5/20/50/100 million rows), baseline DuckDB 12 threads.
P07b: cardinality sweep at 1,000 / 10,000 / 50,000 / 500,000 groups, fixed fact-table
      scale = 20,000,000 rows (same scale as the original DOT 8 run, representative
      middle point of the main sweep), baseline DuckDB 12 threads.

Methodology (must match PHAN A DOT 11 convention exactly):
  - keys ~ Uniform[0, n_groups) int64, values ~ Uniform float64, numpy.random.default_rng(42)
  - one untimed warm-up call per engine (GPU bincount JIT + DuckDB first-query) BEFORE
    any timed repetition; warm-up time reported separately, never averaged into n>=3 reps
  - two GPU timings: "has-transfer" (H2D copy of keys+values, D2H copy of result) and
    "compute-only" (cupy.bincount call alone, data already resident on GPU, cupy.cuda.
    Stream.null.synchronize() before/after to avoid measuring async dispatch instead of
    real kernel completion)
  - absolute-correctness check EVERY run (not just visually): GPU bincount result array,
    vs. DuckDB's own "SELECT k, SUM(v) FROM df GROUP BY k" result realigned by key (missing
    keys filled 0) -> max_abs_diff
  - n>=3 timed repetitions per (scale, cardinality) point
  - nvidia-smi VRAM snapshot before and after each point to confirm clean GPU state
  - no large file ever written to disk; data lives only in RAM/VRAM for the duration of
    one point and is dropped (del + gc.collect()) before moving to the next point
"""
import gc
import json
import subprocess
import sys
import time

import cupy as cp
import duckdb
import numpy as np
import pandas as pd


def vram_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    return float(out.stdout.strip().splitlines()[0])


def gen_data(n_rows, n_groups, seed=42):
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, n_groups, size=n_rows, dtype=np.int64)
    values = rng.random(size=n_rows, dtype=np.float64)
    return keys, values


def duckdb_groupby_sum(keys, values, n_groups, warmup=False):
    df = pd.DataFrame({"k": keys, "v": values})
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    t0 = time.perf_counter()
    rel = con.sql("SELECT k, SUM(v) AS total FROM df GROUP BY k")
    rows = rel.fetchall()
    t1 = time.perf_counter()
    con.close()
    if warmup:
        return t1 - t0, None
    result = np.zeros(n_groups, dtype=np.float64)
    for k, total in rows:
        result[k] = total
    return t1 - t0, result


def gpu_groupby_sum(keys, values, n_groups, warmup=False):
    # has-transfer timing: include H2D copy + D2H copy of the result
    t0 = time.perf_counter()
    keys_gpu = cp.asarray(keys)
    values_gpu = cp.asarray(values)
    result_gpu = cp.bincount(keys_gpu, weights=values_gpu, minlength=n_groups)
    cp.cuda.Stream.null.synchronize()
    result_host = cp.asnumpy(result_gpu)
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0

    # compute-only timing: data already resident on GPU
    t2 = time.perf_counter()
    result_gpu2 = cp.bincount(keys_gpu, weights=values_gpu, minlength=n_groups)
    cp.cuda.Stream.null.synchronize()
    t3 = time.perf_counter()
    time_compute_only = t3 - t2

    del keys_gpu, values_gpu, result_gpu, result_gpu2
    cp.get_default_memory_pool().free_all_blocks()

    if warmup:
        return time_with_transfer, time_compute_only, None
    return time_with_transfer, time_compute_only, result_host


def run_point(n_rows, n_groups, reps=3, label=""):
    print(f"[{label}] n_rows={n_rows:,} n_groups={n_groups:,}", file=sys.stderr)
    vram_before = vram_used_mib()
    keys, values = gen_data(n_rows, n_groups)

    # --- untimed warm-up (JIT / mempool growth), separate per engine ---
    warmup_gpu_transfer, warmup_gpu_compute, _ = gpu_groupby_sum(keys, values, n_groups, warmup=True)
    warmup_duckdb_t, _ = duckdb_groupby_sum(keys[: min(1000, n_rows)], values[: min(1000, n_rows)], n_groups, warmup=True)

    duckdb_times = []
    gpu_transfer_times = []
    gpu_compute_times = []
    max_abs_diffs = []
    duckdb_result_ref = None
    gpu_result_ref = None

    for i in range(reps):
        dt, dres = duckdb_groupby_sum(keys, values, n_groups)
        duckdb_times.append(dt)
        gt, gc_t, gres = gpu_groupby_sum(keys, values, n_groups)
        gpu_transfer_times.append(gt)
        gpu_compute_times.append(gc_t)
        diff = float(np.max(np.abs(dres - gres)))
        max_abs_diffs.append(diff)
        if i == 0:
            duckdb_result_ref = dres
            gpu_result_ref = gres

    vram_after = vram_used_mib()

    del keys, values, duckdb_result_ref, gpu_result_ref
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    duckdb_mean = float(np.mean(duckdb_times))
    gpu_transfer_mean = float(np.mean(gpu_transfer_times))
    gpu_compute_mean = float(np.mean(gpu_compute_times))

    return {
        "label": label,
        "n_rows": n_rows,
        "n_groups": n_groups,
        "reps": reps,
        "warmup_gpu_transfer_s": warmup_gpu_transfer,
        "warmup_gpu_compute_s": warmup_gpu_compute,
        "warmup_duckdb_s": warmup_duckdb_t,
        "duckdb_times_s": duckdb_times,
        "duckdb_mean_s": duckdb_mean,
        "gpu_transfer_times_s": gpu_transfer_times,
        "gpu_transfer_mean_s": gpu_transfer_mean,
        "gpu_compute_times_s": gpu_compute_times,
        "gpu_compute_mean_s": gpu_compute_mean,
        "speedup_transfer_x": duckdb_mean / gpu_transfer_mean,
        "speedup_compute_x": duckdb_mean / gpu_compute_mean,
        "max_abs_diff_list": max_abs_diffs,
        "max_abs_diff": max(max_abs_diffs),
        "duckdb_std_s": float(np.std(duckdb_times)),
        "gpu_compute_std_s": float(np.std(gpu_compute_times)),
        "throughput_compute_rows_per_s": n_rows / gpu_compute_mean,
        "vram_mib_before": vram_before,
        "vram_mib_after": vram_after,
    }


def main():
    results = {"P07a": [], "P07b": []}

    # P07a: EXACT 10,000 groups, at the main-sweep scales
    scales = [1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000]
    for n_rows in scales:
        r = run_point(n_rows, 10_000, reps=5, label="P07a")
        results["P07a"].append(r)
        print(json.dumps(r, indent=None), file=sys.stderr)

    # P07b: cardinality sweep at fixed scale 20,000,000 rows
    cardinalities = [1_000, 10_000, 50_000, 500_000]
    for n_groups in cardinalities:
        r = run_point(20_000_000, n_groups, reps=5, label="P07b")
        results["P07b"].append(r)
        print(json.dumps(r, indent=None), file=sys.stderr)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
