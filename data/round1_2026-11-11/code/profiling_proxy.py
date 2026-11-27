# -*- coding: utf-8 -*-
"""
P12 [PROFILING] -- feature_044, round 1 (2026-11-11).

Nsight Compute (ncu) / Nsight Systems (nsys) feasibility check result (documented, not
re-run here): neither binary is on PATH on this machine; no pip wheel
("nvidia-nsight-compute"/similar) exists on PyPI; no CUDA Toolkit / Nsight folder exists
under "Program Files". NVIDIA only distributes Nsight Compute as a standalone Windows
installer (.exe/.msi) from the developer portal, which installs a kernel-mode component
(a driver-level permission counter) and, per NVIDIA's own documented security model,
elevated/admin rights are required to grant the "NVIDIA GPU performance counters" access
that ncu needs to profile ANY kernel from an unelevated process in the first place -- this
is a system-wide permission change, not a user-local install, and requesting UAC elevation
is explicitly out of scope for this task (CLAUDE.md "no system-wide installs without
asking", "do not request admin elevation yourself"). CONCLUSION: real Nsight Compute
profiling is BLOCKED on this machine within the stated constraints. This is reported
honestly as a limitation, not worked around by fabricating numbers.

FALLBACK (clearly NOT equivalent to Nsight Compute, labeled as such throughout): sample
`nvidia-smi dmon` (SM utilization %, memory-controller utilization %) at its native
~1-second resolution (no sub-second sampling mode exists for dmon) while running each
kernel in a tight loop for ~10 seconds. This gives only a coarse utilization proxy:
  - "sm %" approximates how often SOME warp was resident/active on an SM -- it is NOT
    occupancy (active warps / max warps) and is NOT FLOP or instruction throughput.
  - "mem %" approximates how busy the memory controller was -- it is NOT the DRAM
    bandwidth SATURATION percentage (bytes/sec actually moved vs. the GPU's peak
    theoretical bytes/sec) that Nsight Compute's "dram__throughput.avg.pct_of_peak_
    sustained_elapsed" metric reports. nvidia-smi has no equivalent counter.
  - Neither metric says anything about PCIe-transfer/compute overlap via CUDA streams --
    nvidia-smi exposes no per-stream or per-engine-queue timeline at all; that requires
    nsys, which is equally blocked here.
This proxy can only tell us "was the GPU doing SOMETHING on its SM/memory path during this
kernel", not "how close to the hardware's peak bandwidth/occupancy was it" -- so it cannot
answer the 52%-85%-of-A100 question with the rigor Nsight would provide. Reported as a
partial/best-effort substitute, not a replacement.
"""
import json
import subprocess
import sys
import threading
import time

import cupy as cp
import numpy as np

DMON_COLUMNS = ["gpu_idx", "sm_pct", "mem_pct", "enc_pct", "dec_pct", "jpg_pct", "ofa_pct"]


def sample_dmon(duration_s, interval_ms=1000, stop_event=None):
    # NOTE: nvidia-smi dmon's "-d" delay argument is in whole SECONDS (no sub-second
    # mode exists) -- correcting an earlier docstring claim of "~100ms resolution",
    # which was wrong. Real resolution here is ~1 sample/second.
    proc = subprocess.Popen(
        ["nvidia-smi", "dmon", "-s", "u", "-d", "1"],
        stdout=subprocess.PIPE, text=True, bufsize=1,
    )
    samples = []
    t_start = time.time()
    try:
        for line in proc.stdout:
            if time.time() - t_start > duration_s or (stop_event and stop_event.is_set()):
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                vals = [int(parts[0])] + [int(x) for x in parts[1:7]]
                samples.append(dict(zip(DMON_COLUMNS, vals)))
            except ValueError:
                continue
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return samples


def profile_kernel(kernel_fn, duration_s=3.0, warmup_calls=3):
    for _ in range(warmup_calls):
        kernel_fn()
    stop_event = threading.Event()
    samples_holder = {}

    def sampler():
        samples_holder["samples"] = sample_dmon(duration_s, stop_event=stop_event)

    t = threading.Thread(target=sampler)
    t.start()
    t_end = time.time() + duration_s
    n_calls = 0
    while time.time() < t_end:
        kernel_fn()
        n_calls += 1
    stop_event.set()
    t.join(timeout=5)
    samples = samples_holder.get("samples", [])
    sm_vals = [s["sm_pct"] for s in samples]
    mem_vals = [s["mem_pct"] for s in samples]
    return {
        "n_kernel_calls_in_window": n_calls,
        "n_dmon_samples": len(samples),
        "sm_pct_mean": float(np.mean(sm_vals)) if sm_vals else None,
        "sm_pct_max": float(np.max(sm_vals)) if sm_vals else None,
        "mem_pct_mean": float(np.mean(mem_vals)) if mem_vals else None,
        "mem_pct_max": float(np.max(mem_vals)) if mem_vals else None,
        "raw_samples": samples,
    }


def make_groupby_kernel(n_rows, n_groups, seed=42):
    rng = np.random.default_rng(seed)
    keys = cp.asarray(rng.integers(0, n_groups, size=n_rows, dtype=np.int64))
    values = cp.asarray(rng.random(size=n_rows, dtype=np.float64))

    def run():
        r = cp.bincount(keys, weights=values, minlength=n_groups)
        cp.cuda.Stream.null.synchronize()
        return r

    return run


def make_sortmerge_kernel(n_rows, key_space=500_000, dim_size=50_000, seed=42):
    rng = np.random.default_rng(seed)
    dim_keys = cp.asarray(np.sort(rng.choice(key_space, size=dim_size, replace=False)).astype(np.int64))
    dim_attr = cp.asarray(rng.integers(0, 100, size=dim_size, dtype=np.int64))
    fact_keys = cp.asarray(rng.choice(cp.asnumpy(dim_keys), size=n_rows, replace=True).astype(np.int64))

    def run():
        pos = cp.searchsorted(dim_keys, fact_keys, side="left")
        pos_c = cp.clip(pos, 0, dim_keys.shape[0] - 1)
        matched = dim_keys[pos_c] == fact_keys
        out = cp.where(matched, dim_attr[pos_c], cp.int64(-1))
        cp.cuda.Stream.null.synchronize()
        return out

    return run


def main():
    print("=== P12 PROXY PROFILING (nvidia-smi dmon, NOT Nsight Compute) ===", file=sys.stderr)
    results = {}

    print("Sampling IDLE baseline (no kernel running)...", file=sys.stderr)
    idle_samples = sample_dmon(5.0)
    idle_sm = [s["sm_pct"] for s in idle_samples]
    idle_mem = [s["mem_pct"] for s in idle_samples]
    results["idle_baseline"] = {
        "n_dmon_samples": len(idle_samples),
        "sm_pct_mean": float(np.mean(idle_sm)) if idle_sm else None,
        "mem_pct_mean": float(np.mean(idle_mem)) if idle_mem else None,
        "raw_samples": idle_samples,
    }

    print("Profiling GROUP BY+SUM kernel (100M rows, 10,000 groups)...", file=sys.stderr)
    groupby_kernel = make_groupby_kernel(100_000_000, 10_000)
    results["groupby_100M_10k"] = profile_kernel(groupby_kernel, duration_s=10.0)
    del groupby_kernel
    cp.get_default_memory_pool().free_all_blocks()

    print("Profiling JOIN sort-merge kernel (100M rows)...", file=sys.stderr)
    sortmerge_kernel = make_sortmerge_kernel(100_000_000)
    results["sortmerge_100M"] = profile_kernel(sortmerge_kernel, duration_s=10.0)
    del sortmerge_kernel
    cp.get_default_memory_pool().free_all_blocks()

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
