# -*- coding: utf-8 -*-
"""
DINH CHINH THU MUOI investigation (round 2, 2026-11-11) -- quantify the cost of the
"ORDER BY fact_df.rid" clause that round-1's join_point_worker.py added to the TIMED
DuckDB JOIN query (needed, in round 1's design, to align DuckDB's output row-for-row
with the GPU result for a correctness check). The GPU side never pays an equivalent
cost (an elementwise join is inherently aligned to input order), so this made the
DuckDB baseline look slower than it needs to be, inflating every round-1 JOIN-vs-DuckDB
speedup number. This script measures the gap directly at 100,000,000 rows and checks
whether the un-ordered query's result happens to already be in rid order.
"""
import time

import duckdb
import numpy as np
import pandas as pd

n = 100_000_000
rng = np.random.default_rng(42)
dim_keys = np.sort(rng.choice(500_000, size=50_000, replace=False)).astype(np.int64)
dim_attr = rng.integers(0, 100, 50_000).astype(np.int64)
fact_keys = rng.choice(dim_keys, size=n, replace=True).astype(np.int64)
fact_df = pd.DataFrame({"rid": np.arange(n), "fk": fact_keys})
dim_df = pd.DataFrame({"dk": dim_keys, "attr": dim_attr})
con = duckdb.connect()
con.sql("PRAGMA threads=12")
con.sql("PRAGMA disable_progress_bar")

con.sql("SELECT fact_df.rid, dim_df.attr FROM fact_df LEFT JOIN dim_df ON fact_df.fk=dim_df.dk").fetchnumpy()

for label, query in [
    ("WITH ORDER BY (round-1 query)",
     "SELECT fact_df.rid, dim_df.attr FROM fact_df LEFT JOIN dim_df ON fact_df.fk=dim_df.dk ORDER BY fact_df.rid"),
    ("WITHOUT ORDER BY (round-2 fixed query)",
     "SELECT fact_df.rid, dim_df.attr FROM fact_df LEFT JOIN dim_df ON fact_df.fk=dim_df.dk"),
]:
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        cols = con.sql(query).fetchnumpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    print(f"{label}: mean={np.mean(times):.4f}s times={times}")
    rid = np.asarray(cols["rid"])
    print(f"  output already sorted by rid (0..n-1 in order): {np.array_equal(rid, np.arange(n))}")

con.close()
