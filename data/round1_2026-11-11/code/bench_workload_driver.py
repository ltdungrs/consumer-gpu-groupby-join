# -*- coding: utf-8 -*-
"""
P11 [WORKLOAD] driver -- feature_044, round 1 (2026-11-11).

Multi-key GROUP BY and skewed (Zipfian) key distribution, each at three scales
(1M/20M/100M rows, a representative subset of the main 1-5-20-50-100M sweep), n=5 reps,
each point an independent fresh subprocess (same clock-isolation rationale as P07/P08).
"""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

WORKER = str(Path(__file__).parent / "workload_point_worker.py")
REPS = 5
SCALES = [1_000_000, 20_000_000, 100_000_000]


def run_point_subprocess(mode, n_rows, label):
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, WORKER, mode, str(n_rows), str(REPS), label],
        capture_output=True, text=True, timeout=600,
    )
    t1 = time.time()
    if proc.returncode != 0:
        print(f"WORKER FAILED mode={mode} n_rows={n_rows}\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(f"worker failed: {proc.stderr[-3000:]}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["wall_clock_subprocess_s"] = t1 - t0
    print(
        f"[{mode}] n_rows={n_rows:,} done in {t1-t0:.1f}s "
        f"gpu_c={result['gpu_compute_mean_s']:.5f}s duckdb={result['duckdb_mean_s']:.4f}s "
        f"spd_c={result['speedup_compute_x']:.2f}x maxdiff={result['max_abs_diff']:.3e}",
        file=sys.stderr,
    )
    return result


def main():
    meta_rng = random.Random(9012)
    points = [("multikey", n, "P11-multikey") for n in SCALES] + \
             [("skew", n, "P11-skew") for n in SCALES]
    order = list(range(len(points)))
    meta_rng.shuffle(order)
    print(f"Randomized execution order: {order}", file=sys.stderr)

    results = {"multikey": [], "skew": []}
    for idx in order:
        mode, n_rows, label = points[idx]
        r = run_point_subprocess(mode, n_rows, label)
        results[mode].append(r)

    results["multikey"].sort(key=lambda r: r["n_rows"])
    results["skew"].sort(key=lambda r: r["n_rows"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
