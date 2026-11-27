# -*- coding: utf-8 -*-
"""
Single-point worker for the GROUP BY+SUM cardinality benchmark (P07). Run as an
independent subprocess per (n_rows, n_groups) point so that GPU clock-boost state /
CuPy memory-pool fragmentation from earlier points in a long-lived process cannot leak
into later points (see round-1 finding: measuring the SAME point inside a long sequential
process gave ~6.4x slower gpu_compute_mean than measuring it in a fresh process).

Usage: python groupby_point_worker.py <n_rows> <n_groups> <reps> <label>
Prints one JSON object to stdout.
"""
import gc
import json
import sys
import time

import cupy as cp
import duckdb
import numpy as np


def gen_data(n_rows, n_groups, seed=42):
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, n_groups, size=n_rows, dtype=np.int64)
    values = rng.random(size=n_rows, dtype=np.float64)
    return keys, values


def duckdb_groupby_sum(keys, values, n_groups, warmup=False):
    # round-1 fix (same rationale as join_point_worker.py): .fetchnumpy() returns
    # columnar numpy arrays instead of a Python-tuple-per-row list -- measurably
    # faster to materialize at high cardinality (500,000-group result), and the fair
    # way to compare against a GPU result that is also a plain numpy array.
    import pandas as pd
    df = pd.DataFrame({"k": keys, "v": values})
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    t0 = time.perf_counter()
    rel = con.sql("SELECT k, SUM(v) AS total FROM df GROUP BY k")
    cols = rel.fetchnumpy()
    t1 = time.perf_counter()
    con.close()
    if warmup:
        return t1 - t0, None
    result = np.zeros(n_groups, dtype=np.float64)
    k_arr = np.asarray(cols["k"])
    total_arr = np.asarray(cols["total"])
    result[k_arr] = total_arr
    return t1 - t0, result


def gpu_groupby_sum(keys, values, n_groups, warmup=False):
    t0 = time.perf_counter()
    keys_gpu = cp.asarray(keys)
    values_gpu = cp.asarray(values)
    result_gpu = cp.bincount(keys_gpu, weights=values_gpu, minlength=n_groups)
    cp.cuda.Stream.null.synchronize()
    result_host = cp.asnumpy(result_gpu)
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0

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


def main():
    n_rows = int(sys.argv[1])
    n_groups = int(sys.argv[2])
    reps = int(sys.argv[3])
    label = sys.argv[4]

    keys, values = gen_data(n_rows, n_groups)

    warmup_gpu_transfer, warmup_gpu_compute, _ = gpu_groupby_sum(keys, values, n_groups, warmup=True)
    warmup_duckdb_t, _ = duckdb_groupby_sum(
        keys[: min(1000, n_rows)], values[: min(1000, n_rows)], n_groups, warmup=True
    )

    duckdb_times, gpu_transfer_times, gpu_compute_times, max_abs_diffs = [], [], [], []
    for i in range(reps):
        dt, dres = duckdb_groupby_sum(keys, values, n_groups)
        duckdb_times.append(dt)
        gt, gct, gres = gpu_groupby_sum(keys, values, n_groups)
        gpu_transfer_times.append(gt)
        gpu_compute_times.append(gct)
        max_abs_diffs.append(float(np.max(np.abs(dres - gres))))

    del keys, values
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    duckdb_mean = float(np.mean(duckdb_times))
    gpu_transfer_mean = float(np.mean(gpu_transfer_times))
    gpu_compute_mean = float(np.mean(gpu_compute_times))

    result = {
        "label": label,
        "n_rows": n_rows,
        "n_groups": n_groups,
        "reps": reps,
        "warmup_gpu_transfer_s": warmup_gpu_transfer,
        "warmup_gpu_compute_s": warmup_gpu_compute,
        "warmup_duckdb_s": warmup_duckdb_t,
        "duckdb_times_s": duckdb_times,
        "duckdb_mean_s": duckdb_mean,
        "duckdb_std_s": float(np.std(duckdb_times)),
        "gpu_transfer_times_s": gpu_transfer_times,
        "gpu_transfer_mean_s": gpu_transfer_mean,
        "gpu_compute_times_s": gpu_compute_times,
        "gpu_compute_mean_s": gpu_compute_mean,
        "gpu_compute_std_s": float(np.std(gpu_compute_times)),
        "speedup_transfer_x": duckdb_mean / gpu_transfer_mean,
        "speedup_compute_x": duckdb_mean / gpu_compute_mean,
        "max_abs_diff_list": max_abs_diffs,
        "max_abs_diff": max(max_abs_diffs),
        "throughput_compute_rows_per_s": n_rows / gpu_compute_mean,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
