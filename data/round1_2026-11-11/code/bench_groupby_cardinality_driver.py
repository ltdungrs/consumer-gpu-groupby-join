# -*- coding: utf-8 -*-
"""
P07 [VERIFY-CARDINALITY] driver — feature_044, round 1 (2026-11-11).

Runs each (n_rows, n_groups) point as an INDEPENDENT fresh subprocess (see
groupby_point_worker.py) to avoid cross-point GPU clock-boost / mempool-fragmentation
leakage discovered during this round (the SAME point measured inside one long-lived
process vs. in isolation differed by ~6.4x on gpu_compute_mean -- see
logs/P07_clock_investigation_note.txt). Order of points within each sub-sweep is
RANDOMIZED (fixed meta-seed so the run is itself reproducible) to avoid any residual
thermal/cache ordering confound; results are re-sorted by (n_rows, n_groups) for
presentation afterwards.

P07a: EXACTLY 10,000 groups, at the main-sweep scales (1/5/20/50/100 million rows).
P07b: cardinality sweep 1,000 / 10,000 / 50,000 / 500,000 groups, fixed 20,000,000 rows.
"""
import json
import random
import subprocess
import sys
import time

WORKER = str((__import__("pathlib").Path(__file__).parent / "groupby_point_worker.py"))
REPS = 5


def clock_snapshot():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,memory.used",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    return out.stdout.strip()


def run_point_subprocess(n_rows, n_groups, label):
    clk_before = clock_snapshot()
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, WORKER, str(n_rows), str(n_groups), str(REPS), label],
        capture_output=True, text=True, timeout=600,
    )
    t1 = time.time()
    clk_after = clock_snapshot()
    if proc.returncode != 0:
        print(f"WORKER FAILED n_rows={n_rows} n_groups={n_groups}\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(f"worker failed: {proc.stderr[-2000:]}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["wall_clock_subprocess_s"] = t1 - t0
    result["clock_before"] = clk_before
    result["clock_after"] = clk_after
    print(f"[{label}] n_rows={n_rows:,} n_groups={n_groups:,} done in {t1-t0:.1f}s "
          f"gpu_c={result['gpu_compute_mean_s']:.5f}s duckdb={result['duckdb_mean_s']:.4f}s "
          f"clk_before=[{clk_before}] clk_after=[{clk_after}]", file=sys.stderr)
    return result


def main():
    meta_rng = random.Random(1234)

    p07a_points = [(n, 10_000, "P07a") for n in
                   [1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000]]
    p07b_points = [(20_000_000, g, "P07b") for g in [1_000, 10_000, 50_000, 500_000]]

    all_points = p07a_points + p07b_points
    order = list(range(len(all_points)))
    meta_rng.shuffle(order)
    print(f"Randomized execution order (indices into all_points): {order}", file=sys.stderr)

    results_by_label = {"P07a": [], "P07b": []}
    for idx in order:
        n_rows, n_groups, label = all_points[idx]
        r = run_point_subprocess(n_rows, n_groups, label)
        results_by_label[label].append(r)

    results_by_label["P07a"].sort(key=lambda r: r["n_rows"])
    results_by_label["P07b"].sort(key=lambda r: r["n_groups"])

    print(json.dumps(results_by_label, indent=2))


if __name__ == "__main__":
    main()
