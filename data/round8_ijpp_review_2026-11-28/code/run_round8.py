# -*- coding: utf-8 -*-
"""Round 8 (2026-11-28, IJPP review fixes): under the shared GPU_LOCK, run
 (1) the out-of-core GROUP BY+SUM benchmark with the DuckDB baseline at n=3 (F10), and
 (2) the fused TPC-H Q1 benchmark with a kernel-only time on resident inputs, SF 1 and SF 10.
Background CPU/GPU load is sampled once per second during every run and written to results/load_metadata.json."""
import datetime, json, os, subprocess, sys, threading, time
import psutil

HERE = os.path.dirname(os.path.abspath(__file__)); RD = os.path.dirname(HERE)
RUNS = [("bench_p10_ooc_groupby.json", ["bench_p10_ooc_groupby.py"]),
        ("P11c_tpch_q1_fused_v2_sf1.json", ["bench_tpch_q1_fused.py", "1", "5"]),
        ("P11c_tpch_q1_fused_v2_sf10.json", ["bench_tpch_q1_fused.py", "10", "5"])]


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def gpu():
    r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    return [float(x) for x in r]


def sampler(stop, out, me):
    while not stop.is_set():
        tot = psutil.cpu_percent(interval=1.0)
        mine = 0.0
        try:
            p = psutil.Process(me); mine = p.cpu_percent(None) + sum(c.cpu_percent(None) for c in p.children(recursive=True))
        except psutil.Error:
            pass
        wsl = 0.0
        for q in psutil.process_iter(["name"]):
            if (q.info["name"] or "").lower().startswith("vmmem"):
                try:
                    wsl += q.cpu_percent(None)
                except psutil.Error:
                    pass
        out.append({"t": time.time(), "cpu_total_pct": tot, "cpu_wsl_vmmem_pct_of_one_core": wsl, "gpu": gpu()})


def summ(xs):
    return {"n": len(xs), "mean": sum(xs) / len(xs), "max": max(xs), "min": min(xs)} if xs else None


def main():
    meta = {"started": now(), "logical_cpus": psutil.cpu_count(), "runs": {}}
    idle = []
    stop = threading.Event(); th = threading.Thread(target=sampler, args=(stop, idle, os.getpid())); th.start(); time.sleep(10); stop.set(); th.join()
    meta["pre_run_10s"] = {"cpu_total_pct": summ([s["cpu_total_pct"] for s in idle]),
                           "cpu_wsl_vmmem_pct_of_one_core": summ([s["cpu_wsl_vmmem_pct_of_one_core"] for s in idle]),
                           "gpu_util_pct": summ([s["gpu"][0] for s in idle])}
    for out, args in RUNS:
        samples = []; stop = threading.Event()
        th = threading.Thread(target=sampler, args=(stop, samples, os.getpid())); th.start()
        t0 = now()
        with open(os.path.join(RD, "results", out), "w", encoding="utf-8") as fo, \
                open(os.path.join(RD, "logs", out.replace(".json", ".stderr.log")), "w", encoding="utf-8") as fe:
            rc = subprocess.run([sys.executable] + args, cwd=HERE, stdout=fo, stderr=fe).returncode
        stop.set(); th.join()
        meta["runs"][out] = {"cmd": "python " + " ".join(args), "start": t0, "end": now(), "returncode": rc,
                             "cpu_total_pct": summ([s["cpu_total_pct"] for s in samples]),
                             "cpu_wsl_vmmem_pct_of_one_core": summ([s["cpu_wsl_vmmem_pct_of_one_core"] for s in samples]),
                             "gpu_util_pct": summ([s["gpu"][0] for s in samples]),
                             "gpu_sm_clock_mhz": summ([s["gpu"][2] for s in samples])}
        print(out, "rc", rc, flush=True)
        if rc:
            break
    meta["ended"] = now()
    meta["note"] = ("cpu_total_pct includes this benchmark; cpu_wsl_vmmem is the WSL VM (P10/H30 CPU work running concurrently), "
                    "in percent of one logical CPU (psutil convention).")
    json.dump(meta, open(os.path.join(RD, "results", "load_metadata.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
