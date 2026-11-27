# -*- coding: utf-8 -*-
"""Capture environment inventory for feature_044 round-1 experiments (P07/P08/P11/P12).
Writes a plain-text snapshot: python/cupy/duckdb versions, cpu count, nvidia-smi driver
snapshot (idle VRAM before any benchmark runs).
"""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone

import cupy
import duckdb
import numpy as np


def nvidia_smi_query():
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,clocks.current.sm,clocks.max.sm,power.draw",
                "--format=csv",
            ],
            capture_output=True, text=True, timeout=15,
        )
        return out.stdout.strip()
    except Exception as e:
        return f"ERROR: {e}"


def main():
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "cupy_version": cupy.__version__,
        "duckdb_version": duckdb.__version__,
        "numpy_version": np.__version__,
        "cpu_logical_count": __import__("os").cpu_count(),
        "cupy_device_count": cupy.cuda.runtime.getDeviceCount(),
        "cupy_device_name": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
            if hasattr(cupy.cuda.runtime.getDeviceProperties(0)["name"], "decode")
            else cupy.cuda.runtime.getDeviceProperties(0)["name"],
        "nvidia_smi_snapshot": nvidia_smi_query(),
        "duckdb_threads_setting": duckdb.sql("SELECT current_setting('threads') AS t").fetchall()[0][0],
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
