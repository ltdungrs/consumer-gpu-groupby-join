# -*- coding: utf-8 -*-
"""
P08 noisy-repetition investigation, part 2 -- feature_044, round 1 (2026-11-11).

Part 1 (investigate_100m_join_noise.py) found that 15 BACK-TO-BACK sort-merge-join
repetitions (no CPU-bound work in between) at 100M rows are extremely STABLE
(~0.0866-0.0880s, SM clock pinned at 1455MHz throughout) -- i.e. NOT noisy by
themselves. This contradicts a pure "GPU clock boost ramping happens randomly"
explanation and points at a DIFFERENT, more specific mechanism: in the real benchmark
loop (join_point_worker.py), every GPU rep is preceded by a ~6.6-SECOND CPU-ONLY DuckDB
call, during which the GPU sits idle.

This script tests that specific hypothesis directly: run the SAME sort-merge kernel,
but insert a long CPU-only sleep (mimicking the idle time of one DuckDB call at 100M
rows) BEFORE each timed repetition, and record the SM clock immediately before/after
each sleep and immediately before/after the kernel call.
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
N_REPS = 8
IDLE_SLEEP_S = 6.6  # mimics one DuckDB call's wall-clock time at 100M rows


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

    run_once()  # untimed warm-up

    records = []
    for i in range(N_REPS):
        clk_before_sleep = clk()
        time.sleep(IDLE_SLEEP_S)
        clk_after_sleep = clk()

        t0 = time.perf_counter()
        run_once()
        t1 = time.perf_counter()
        clk_after_kernel = clk()

        rec = {
            "rep": i,
            "elapsed_s": t1 - t0,
            "clk_before_sleep_sm_mhz": clk_before_sleep["sm_mhz"],
            "clk_after_sleep_sm_mhz": clk_after_sleep["sm_mhz"],
            "clk_after_kernel_sm_mhz": clk_after_kernel["sm_mhz"],
        }
        records.append(rec)
        print(
            f"rep={i} elapsed={t1-t0:.5f}s "
            f"clk_before_sleep={clk_before_sleep['sm_mhz']}MHz "
            f"clk_after_sleep={clk_after_sleep['sm_mhz']}MHz "
            f"clk_after_kernel={clk_after_kernel['sm_mhz']}MHz",
            file=sys.stderr,
        )

    elapsed = [r["elapsed_s"] for r in records]
    print(json.dumps({
        "hypothesis": "idle_sleep_before_kernel_mimics_duckdb_call",
        "idle_sleep_s": IDLE_SLEEP_S,
        "n_reps": N_REPS,
        "elapsed_s_list": elapsed,
        "mean_s": float(np.mean(elapsed)),
        "std_s": float(np.std(elapsed)),
        "min_s": float(np.min(elapsed)),
        "max_s": float(np.max(elapsed)),
        "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
