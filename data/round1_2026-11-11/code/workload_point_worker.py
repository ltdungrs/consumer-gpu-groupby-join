# -*- coding: utf-8 -*-
"""
P11 [WORKLOAD] single-point worker -- feature_044, round 1 (2026-11-11).

Two realistic-workload dimensions beyond the single-key/uniform-key synthetic benchmark
of DOT 8/10/11:
  (a) MULTI-KEY GROUP BY -- group by two integer columns (k1 in [0,G1), k2 in [0,G2)),
      SUM(v). GPU side: combine into one composite key (k1*G2+k2) then reuse
      cupy.bincount exactly as the single-key case -- this is the standard GPU technique
      for fixed low-cardinality multi-key group-by (no new primitive required, but it is
      a genuinely different WORKLOAD shape, not a relabeling of the single-key case).
      Composite cardinality = G1*G2 = 50,000 (same order as the main sweep's 50,000
      single-key groups, for a fair comparison of multi-key overhead vs. single-key).
  (b) SKEWED (Zipfian) key distribution for the SINGLE-key GROUP BY -- instead of
      Uniform[0, n_groups), keys are drawn from an explicit truncated Zipf PMF over
      n_groups bins (s=1.2), via numpy.random.Generator.choice(..., p=probs). This
      stresses GPU scatter-add atomics very differently from uniform: a handful of
      "hot" bins receive a large fraction of all writes, causing heavy atomic
      contention in cupy.bincount's underlying scatter-add -- the opposite skew
      profile from P07's cardinality sweep.

Usage: python workload_point_worker.py <mode:multikey|skew> <n_rows> <reps> <label>
Prints one JSON object to stdout.
"""
import gc
import json
import sys
import time

import cupy as cp
import duckdb
import numpy as np
import pandas as pd

G1 = 1000
G2 = 50
SKEW_N_GROUPS = 50_000
SKEW_S = 1.2


def gen_multikey_data(n_rows, seed=42):
    rng = np.random.default_rng(seed)
    k1 = rng.integers(0, G1, size=n_rows, dtype=np.int64)
    k2 = rng.integers(0, G2, size=n_rows, dtype=np.int64)
    values = rng.random(size=n_rows, dtype=np.float64)
    return k1, k2, values


def zipf_probs(n_groups, s):
    ranks = np.arange(1, n_groups + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, s)
    return weights / weights.sum()


def gen_skew_data(n_rows, seed=42):
    rng = np.random.default_rng(seed)
    probs = zipf_probs(SKEW_N_GROUPS, SKEW_S)
    keys = rng.choice(SKEW_N_GROUPS, size=n_rows, p=probs).astype(np.int64)
    values = rng.random(size=n_rows, dtype=np.float64)
    return keys, values, probs


def duckdb_groupby_multikey(k1, k2, values, warmup=False):
    # fetchnumpy(), not fetchall() -- see round-1 fix note in groupby_point_worker.py
    df = pd.DataFrame({"k1": k1, "k2": k2, "v": values})
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    t0 = time.perf_counter()
    rel = con.sql("SELECT k1, k2, SUM(v) AS total FROM df GROUP BY k1, k2")
    cols = rel.fetchnumpy()
    t1 = time.perf_counter()
    con.close()
    if warmup:
        return t1 - t0, None
    result = np.zeros(G1 * G2, dtype=np.float64)
    k1_arr = np.asarray(cols["k1"])
    k2_arr = np.asarray(cols["k2"])
    total_arr = np.asarray(cols["total"])
    result[k1_arr * G2 + k2_arr] = total_arr
    return t1 - t0, result


def duckdb_groupby_single(keys, values, n_groups, warmup=False):
    # fetchnumpy(), not fetchall() -- see round-1 fix note in groupby_point_worker.py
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


def gpu_groupby(keys, values, n_groups, warmup=False):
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


def run_multikey(n_rows, reps, label):
    k1, k2, values = gen_multikey_data(n_rows)
    composite_keys = k1 * G2 + k2
    n_groups = G1 * G2

    warm_t, warm_c, _ = gpu_groupby(composite_keys, values, n_groups, warmup=True)
    warm_db, _ = duckdb_groupby_multikey(k1[:1000], k2[:1000], values[:1000], warmup=True)

    duckdb_times, gpu_t_times, gpu_c_times, diffs = [], [], [], []
    for i in range(reps):
        dt, dres = duckdb_groupby_multikey(k1, k2, values)
        duckdb_times.append(dt)
        gt, gct, gres = gpu_groupby(composite_keys, values, n_groups)
        gpu_t_times.append(gt)
        gpu_c_times.append(gct)
        diffs.append(float(np.max(np.abs(dres - gres))))

    del k1, k2, values, composite_keys
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    duckdb_mean = float(np.mean(duckdb_times))
    gpu_t_mean = float(np.mean(gpu_t_times))
    gpu_c_mean = float(np.mean(gpu_c_times))
    return {
        "mode": "multikey", "label": label, "n_rows": n_rows, "n_groups": n_groups,
        "g1": G1, "g2": G2, "reps": reps,
        "warmup_gpu_transfer_s": warm_t, "warmup_gpu_compute_s": warm_c, "warmup_duckdb_s": warm_db,
        "duckdb_times_s": duckdb_times, "duckdb_mean_s": duckdb_mean, "duckdb_std_s": float(np.std(duckdb_times)),
        "gpu_transfer_times_s": gpu_t_times, "gpu_transfer_mean_s": gpu_t_mean,
        "gpu_compute_times_s": gpu_c_times, "gpu_compute_mean_s": gpu_c_mean,
        "gpu_compute_std_s": float(np.std(gpu_c_times)),
        "speedup_transfer_x": duckdb_mean / gpu_t_mean, "speedup_compute_x": duckdb_mean / gpu_c_mean,
        "max_abs_diff_list": diffs, "max_abs_diff": max(diffs),
        "throughput_compute_rows_per_s": n_rows / gpu_c_mean,
    }


def run_skew(n_rows, reps, label):
    keys, values, probs = gen_skew_data(n_rows)
    n_groups = SKEW_N_GROUPS
    top5_share = float(np.sort(probs)[::-1][:5].sum())

    warm_t, warm_c, _ = gpu_groupby(keys, values, n_groups, warmup=True)
    warm_db, _ = duckdb_groupby_single(keys[:1000], values[:1000], n_groups, warmup=True)

    duckdb_times, gpu_t_times, gpu_c_times, diffs = [], [], [], []
    for i in range(reps):
        dt, dres = duckdb_groupby_single(keys, values, n_groups)
        duckdb_times.append(dt)
        gt, gct, gres = gpu_groupby(keys, values, n_groups)
        gpu_t_times.append(gt)
        gpu_c_times.append(gct)
        diffs.append(float(np.max(np.abs(dres - gres))))

    del keys, values
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    duckdb_mean = float(np.mean(duckdb_times))
    gpu_t_mean = float(np.mean(gpu_t_times))
    gpu_c_mean = float(np.mean(gpu_c_times))
    return {
        "mode": "skew", "label": label, "n_rows": n_rows, "n_groups": n_groups,
        "zipf_s": SKEW_S, "top5_bins_share_of_rows": top5_share, "reps": reps,
        "warmup_gpu_transfer_s": warm_t, "warmup_gpu_compute_s": warm_c, "warmup_duckdb_s": warm_db,
        "duckdb_times_s": duckdb_times, "duckdb_mean_s": duckdb_mean, "duckdb_std_s": float(np.std(duckdb_times)),
        "gpu_transfer_times_s": gpu_t_times, "gpu_transfer_mean_s": gpu_t_mean,
        "gpu_compute_times_s": gpu_c_times, "gpu_compute_mean_s": gpu_c_mean,
        "gpu_compute_std_s": float(np.std(gpu_c_times)),
        "speedup_transfer_x": duckdb_mean / gpu_t_mean, "speedup_compute_x": duckdb_mean / gpu_c_mean,
        "max_abs_diff_list": diffs, "max_abs_diff": max(diffs),
        "throughput_compute_rows_per_s": n_rows / gpu_c_mean,
    }


def main():
    mode = sys.argv[1]
    n_rows = int(sys.argv[2])
    reps = int(sys.argv[3])
    label = sys.argv[4]
    if mode == "multikey":
        result = run_multikey(n_rows, reps, label)
    elif mode == "skew":
        result = run_skew(n_rows, reps, label)
    else:
        raise ValueError(f"unknown mode {mode}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
