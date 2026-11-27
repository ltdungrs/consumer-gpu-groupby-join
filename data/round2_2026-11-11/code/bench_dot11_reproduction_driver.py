# -*- coding: utf-8 -*-
"""
Fix 4 (round 2, 2026-11-11) -- re-run the DOT 11 headline GROUP BY (P02c) and JOIN (P03b)
sweeps with the round-1 FIXED harness (subprocess isolation per point, randomized order,
.fetchnumpy() instead of .fetchall()), because no script/raw-data artifact for the
original DOT 11 runs survives anywhere in the repo, and round 1 found two real timing
bugs in sibling harnesses for this exact codebase family.

GROUP BY: n_groups=50,000 (DOT 11's P02c cardinality), 5 scales (1/5/20/50/100M rows),
          via groupby_point_worker.py (same worker used for round-1 P07, different
          n_groups argument).
JOIN: KEY_SPACE=500,000 / dim_size=50,000 (DOT 11's P03b convention, already hardcoded
      in join_point_worker.py), 5 scales, via join_point_worker.py (same worker used for
      round-1 P08 -- this driver reruns it independently for round-2 reporting even
      though round-1's P08 data already used the identical config).
"""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

GROUPBY_WORKER = str(Path(__file__).parent / "groupby_point_worker.py")
JOIN_WORKER = str(Path(__file__).parent / "join_point_worker.py")
REPS = 5
SCALES = [1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000]
GROUPBY_N_GROUPS = 50_000  # DOT 11 P02c cardinality


def clock_snapshot():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,memory.used",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    return out.stdout.strip()


def run_groupby_point(n_rows, label):
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, GROUPBY_WORKER, str(n_rows), str(GROUPBY_N_GROUPS), str(REPS), label],
        capture_output=True, text=True, timeout=600,
    )
    t1 = time.time()
    if proc.returncode != 0:
        print(f"GROUPBY WORKER FAILED n_rows={n_rows}\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(proc.stderr[-3000:])
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["wall_clock_subprocess_s"] = t1 - t0
    print(f"[GROUPBY-DOT11-REPRO] n_rows={n_rows:,} n_groups={GROUPBY_N_GROUPS:,} done in {t1-t0:.1f}s "
          f"gpu_c={result['gpu_compute_mean_s']:.5f}s duckdb={result['duckdb_mean_s']:.4f}s "
          f"spd_t={result['speedup_transfer_x']:.2f}x spd_c={result['speedup_compute_x']:.2f}x "
          f"maxdiff={result['max_abs_diff']:.3e}", file=sys.stderr)
    return result


def run_join_point(n_rows, label):
    clk_before = clock_snapshot()
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, JOIN_WORKER, str(n_rows), str(REPS), label],
        capture_output=True, text=True, timeout=900,
    )
    t1 = time.time()
    clk_after = clock_snapshot()
    if proc.returncode != 0:
        print(f"JOIN WORKER FAILED n_rows={n_rows}\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(proc.stderr[-3000:])
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["wall_clock_subprocess_s"] = t1 - t0
    result["clock_before"] = clk_before
    result["clock_after"] = clk_after
    print(f"[JOIN-DOT11-REPRO] n_rows={n_rows:,} done in {t1-t0:.1f}s "
          f"sm_c={result['sortmerge_compute_mean_s']:.5f}s hj_c={result['hashjoin_compute_mean_s']:.5f}s "
          f"duckdb={result['duckdb_mean_s']:.4f}s "
          f"spd_t(sortmerge)={result['speedup_sortmerge_transfer_x']:.2f}x "
          f"spd_c(sortmerge)={result['speedup_sortmerge_compute_x']:.2f}x", file=sys.stderr)
    return result


def main():
    meta_rng = random.Random(13579)
    points = [("groupby", n) for n in SCALES] + [("join", n) for n in SCALES]
    order = list(range(len(points)))
    meta_rng.shuffle(order)
    print(f"Randomized execution order: {order}", file=sys.stderr)

    results = {"groupby_dot11_repro": [], "join_dot11_repro": []}
    for idx in order:
        kind, n_rows = points[idx]
        if kind == "groupby":
            r = run_groupby_point(n_rows, "GROUPBY-DOT11-REPRO")
            results["groupby_dot11_repro"].append(r)
        else:
            r = run_join_point(n_rows, "JOIN-DOT11-REPRO")
            results["join_dot11_repro"].append(r)

    results["groupby_dot11_repro"].sort(key=lambda r: r["n_rows"])
    results["join_dot11_repro"].sort(key=lambda r: r["n_rows"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
