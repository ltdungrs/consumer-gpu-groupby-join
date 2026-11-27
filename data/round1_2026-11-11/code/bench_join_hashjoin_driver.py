# -*- coding: utf-8 -*-
"""
P08 [ALGO-HASHJOIN] driver — feature_044, round 1 (2026-11-11).

Runs each n_rows point of the JOIN sweep (DuckDB vs. GPU hash-join vs. GPU sort-merge, all
three on the identical dataset) as an independent fresh subprocess (same clock/mempool
isolation rationale as the P07 driver), order randomized with a fixed meta-seed.
"""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

WORKER = str(Path(__file__).parent / "join_point_worker.py")
REPS = 5
SCALES = [1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000]


def clock_snapshot():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,memory.used",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    return out.stdout.strip()


def run_point_subprocess(n_rows, label):
    clk_before = clock_snapshot()
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, WORKER, str(n_rows), str(REPS), label],
        capture_output=True, text=True, timeout=900,
    )
    t1 = time.time()
    clk_after = clock_snapshot()
    if proc.returncode != 0:
        print(f"WORKER FAILED n_rows={n_rows}\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(f"worker failed: {proc.stderr[-3000:]}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["wall_clock_subprocess_s"] = t1 - t0
    result["clock_before"] = clk_before
    result["clock_after"] = clk_after
    print(
        f"[{label}] n_rows={n_rows:,} done in {t1-t0:.1f}s "
        f"hj_c={result['hashjoin_compute_mean_s']:.5f}s sm_c={result['sortmerge_compute_mean_s']:.5f}s "
        f"duckdb={result['duckdb_mean_s']:.4f}s clk_before=[{clk_before}] clk_after=[{clk_after}]",
        file=sys.stderr,
    )
    return result


def main():
    meta_rng = random.Random(5678)
    order = list(range(len(SCALES)))
    meta_rng.shuffle(order)
    print(f"Randomized execution order (indices into SCALES): {order}", file=sys.stderr)

    results = []
    for idx in order:
        n_rows = SCALES[idx]
        r = run_point_subprocess(n_rows, "P08")
        results.append(r)

    results.sort(key=lambda r: r["n_rows"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
