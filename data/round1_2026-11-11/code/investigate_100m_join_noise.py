# -*- coding: utf-8 -*-
"""
P08 noisy-repetition investigation -- feature_044, round 1 (2026-11-11).

The ĐỢT 11 record (prior round, PHAN A) flagged ONE noisy repetition out of 3 at the
100M-row JOIN sort-merge point (0.0887s / 0.2960s / 0.0738s), tentatively attributed to
GPU clock-boost ramping, NEVER properly investigated. This round's own P08 sweep (see
results/P08_join_hashjoin.json) reproduced elevated std at 100M for sort-merge (std
0.02536s on a 0.25316s mean) and also saw isolated outlier reps for hash-join at 20M/50M.

This script runs the GPU sort-merge join compute-only kernel at EXACTLY 100,000,000 rows
for N=15 repetitions in one process, querying `nvidia-smi --query-gpu=clocks.current.sm,
clocks.current.memory,temperature.gpu,power.draw` IMMEDIATELY before and after EACH
repetition (not just once at the start/end of the whole run), so a timing spike can be
correlated (or not) with an observed SM-clock transition at the same rep index.
"""
import json
import subprocess
import sys
import time

import cupy as cp
import numpy as np

KEY_SPACE = 500_000
DIM_SIZE = 50_000
N_ROWS = 100_000_000
N_REPS = 15


def clk():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    parts = out.stdout.strip().split(",")
    return {
        "sm_mhz": int(parts[0].strip().split()[0]),
        "mem_mhz": int(parts[1].strip().split()[0]),
        "temp_c": int(parts[2].strip()),
        "power_w": float(parts[3].strip().split()[0]),
    }


def main():
    rng = np.random.default_rng(42)
    dim_keys = np.sort(rng.choice(KEY_SPACE, size=DIM_SIZE, replace=False)).astype(np.int64)
    dim_attr = rng.integers(0, 100, size=DIM_SIZE, dtype=np.int64)
    fact_keys = rng.choice(dim_keys, size=N_ROWS, replace=True).astype(np.int64)

    dim_keys_gpu = cp.asarray(dim_keys)
    dim_attr_gpu = cp.asarray(dim_attr)
    fact_keys_gpu = cp.asarray(fact_keys)

    def run_once():
        pos = cp.searchsorted(dim_keys_gpu, fact_keys_gpu, side="left")
        pos_c = cp.clip(pos, 0, dim_keys_gpu.shape[0] - 1)
        matched = dim_keys_gpu[pos_c] == fact_keys_gpu
        out = cp.where(matched, dim_attr_gpu[pos_c], cp.int64(-1))
        cp.cuda.Stream.null.synchronize()
        return out

    # untimed warm-up
    run_once()

    records = []
    for i in range(N_REPS):
        c_before = clk()
        t0 = time.perf_counter()
        run_once()
        t1 = time.perf_counter()
        c_after = clk()
        rec = {
            "rep": i,
            "elapsed_s": t1 - t0,
            "clock_before": c_before,
            "clock_after": c_after,
        }
        records.append(rec)
        print(f"rep={i} elapsed={t1-t0:.5f}s clk_before_sm={c_before['sm_mhz']}MHz "
              f"clk_after_sm={c_after['sm_mhz']}MHz temp_before={c_before['temp_c']}C "
              f"temp_after={c_after['temp_c']}C power_before={c_before['power_w']}W "
              f"power_after={c_after['power_w']}W", file=sys.stderr)

    elapsed = [r["elapsed_s"] for r in records]
    print(json.dumps({
        "n_reps": N_REPS,
        "elapsed_s_list": elapsed,
        "mean_s": float(np.mean(elapsed)),
        "std_s": float(np.std(elapsed)),
        "min_s": float(np.min(elapsed)),
        "max_s": float(np.max(elapsed)),
        "median_s": float(np.median(elapsed)),
        "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
