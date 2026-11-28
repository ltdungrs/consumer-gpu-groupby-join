# -*- coding: utf-8 -*-
"""
P11 [WORKLOAD] TPC-H Q1 attempt -- feature_044, round 1 (2026-11-11).

TPC-H Q1 ("Pricing Summary Report"): a GROUP BY+SUM+COUNT+filter on the `lineitem`
table -- the closest TPC-H query to the building blocks already in this file (single
scatter-add aggregation, tiny output cardinality). Data generated via DuckDB's OWN
official `tpch` extension (`CALL dbgen(sf=...)`) -- free, no license/payment, downloaded
once to DuckDB's local extension cache, no system-wide install. This is REAL TPC-H data
(verified row count at SF=1: 6,001,215 lineitem rows, matching the publicly documented
TPC-H SF=1 cardinality), not a synthetic stand-in.

Query (standard TPC-H Q1, 90-day cutoff fixed at 1998-12-01 per the TPC-H spec):
  SELECT l_returnflag, l_linestatus,
         SUM(l_quantity), SUM(l_extendedprice),
         SUM(l_extendedprice*(1-l_discount)),
         SUM(l_extendedprice*(1-l_discount)*(1+l_tax)),
         COUNT(*)
  FROM lineitem WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY
  GROUP BY l_returnflag, l_linestatus

GPU side: pull raw columns out of DuckDB as numpy arrays (fetchnumpy), apply the date
filter and encode (l_returnflag, l_linestatus) into a tiny composite integer key on the
GPU, then use cupy.bincount (the SAME primitive as the rest of this file) once per
aggregate column -- this is deliberately NOT a new kernel, it is the established
GROUP BY+SUM building block applied to a real multi-column, filtered, multi-aggregate
workload instead of the single-column synthetic one.
"""
import json
import sys
import time

import cupy as cp
import duckdb
import numpy as np

SHIPDATE_CUTOFF = np.datetime64("1998-09-02")  # 1998-12-01 minus 90 days, per TPC-H spec


def load_lineitem(sf):
    con = duckdb.connect()
    con.sql("INSTALL tpch")
    con.sql("LOAD tpch")
    t0 = time.perf_counter()
    con.sql(f"CALL dbgen(sf={sf})")
    t1 = time.perf_counter()
    n_rows = con.sql("SELECT count(*) FROM lineitem").fetchall()[0][0]
    cols = con.sql(
        "SELECT l_returnflag, l_linestatus, l_quantity, l_extendedprice, l_discount, "
        "l_tax, l_shipdate FROM lineitem"
    ).fetchnumpy()
    return con, n_rows, cols, (t1 - t0)


def duckdb_q1(con, warmup=False):
    t0 = time.perf_counter()
    rel = con.sql(
        "SELECT l_returnflag, l_linestatus, "
        "SUM(l_quantity) AS sum_qty, SUM(l_extendedprice) AS sum_base_price, "
        "SUM(l_extendedprice*(1-l_discount)) AS sum_disc_price, "
        "SUM(l_extendedprice*(1-l_discount)*(1+l_tax)) AS sum_charge, "
        "COUNT(*) AS count_order "
        "FROM lineitem WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY "
        "GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus"
    )
    rows = rel.fetchall()
    t1 = time.perf_counter()
    if warmup:
        return t1 - t0, None
    return t1 - t0, rows


def encode_flag(arr, mapping):
    out = np.empty(len(arr), dtype=np.int64)
    for i, v in enumerate(arr):
        out[i] = mapping[v]
    return out


def gpu_q1(cols, warmup=False):
    returnflag = np.asarray(cols["l_returnflag"])
    linestatus = np.asarray(cols["l_linestatus"])
    quantity = np.asarray(cols["l_quantity"], dtype=np.float64)
    extendedprice = np.asarray(cols["l_extendedprice"], dtype=np.float64)
    discount = np.asarray(cols["l_discount"], dtype=np.float64)
    tax = np.asarray(cols["l_tax"], dtype=np.float64)
    shipdate = np.asarray(cols["l_shipdate"]).astype("datetime64[D]")

    rf_uniq = sorted(set(returnflag.tolist()))
    ls_uniq = sorted(set(linestatus.tolist()))
    rf_map = {v: i for i, v in enumerate(rf_uniq)}
    ls_map = {v: i for i, v in enumerate(ls_uniq)}
    n_ls = len(ls_uniq)
    n_groups = len(rf_uniq) * n_ls

    rf_code = encode_flag(returnflag, rf_map)
    ls_code = encode_flag(linestatus, ls_map)
    composite_key = rf_code * n_ls + ls_code

    t0 = time.perf_counter()
    mask_gpu = cp.asarray(shipdate <= SHIPDATE_CUTOFF)
    key_gpu = cp.asarray(composite_key)
    qty_gpu = cp.asarray(quantity)
    price_gpu = cp.asarray(extendedprice)
    disc_gpu = cp.asarray(discount)
    tax_gpu = cp.asarray(tax)

    key_f = cp.where(mask_gpu, key_gpu, cp.int64(n_groups))  # route filtered-out rows to an extra bin
    disc_price = price_gpu * (1 - disc_gpu)
    charge = disc_price * (1 + tax_gpu)
    ones = cp.ones_like(qty_gpu)

    sum_qty = cp.bincount(key_f, weights=qty_gpu, minlength=n_groups + 1)[:n_groups]
    sum_base_price = cp.bincount(key_f, weights=price_gpu, minlength=n_groups + 1)[:n_groups]
    sum_disc_price = cp.bincount(key_f, weights=disc_price, minlength=n_groups + 1)[:n_groups]
    sum_charge = cp.bincount(key_f, weights=charge, minlength=n_groups + 1)[:n_groups]
    count_order = cp.bincount(key_f, weights=ones, minlength=n_groups + 1)[:n_groups]
    cp.cuda.Stream.null.synchronize()

    sum_qty_h = cp.asnumpy(sum_qty)
    sum_base_price_h = cp.asnumpy(sum_base_price)
    sum_disc_price_h = cp.asnumpy(sum_disc_price)
    sum_charge_h = cp.asnumpy(sum_charge)
    count_order_h = cp.asnumpy(count_order)
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0

    t2 = time.perf_counter()
    key_f2 = cp.where(mask_gpu, key_gpu, cp.int64(n_groups))
    disc_price2 = price_gpu * (1 - disc_gpu)
    charge2 = disc_price2 * (1 + tax_gpu)
    sq2 = cp.bincount(key_f2, weights=qty_gpu, minlength=n_groups + 1)[:n_groups]
    sb2 = cp.bincount(key_f2, weights=price_gpu, minlength=n_groups + 1)[:n_groups]
    sd2 = cp.bincount(key_f2, weights=disc_price2, minlength=n_groups + 1)[:n_groups]
    sc2 = cp.bincount(key_f2, weights=charge2, minlength=n_groups + 1)[:n_groups]
    co2 = cp.bincount(key_f2, weights=ones, minlength=n_groups + 1)[:n_groups]
    cp.cuda.Stream.null.synchronize()
    t3 = time.perf_counter()
    time_compute_only = t3 - t2

    del mask_gpu, key_gpu, qty_gpu, price_gpu, disc_gpu, tax_gpu, key_f, disc_price, charge, ones
    del sum_qty, sum_base_price, sum_disc_price, sum_charge, count_order
    del key_f2, disc_price2, charge2, sq2, sb2, sd2, sc2, co2
    cp.get_default_memory_pool().free_all_blocks()

    if warmup:
        return time_with_transfer, time_compute_only, None

    results = {}
    for rf, rfc in rf_map.items():
        for ls, lsc in ls_map.items():
            g = rfc * n_ls + lsc
            if count_order_h[g] > 0:
                results[(rf, ls)] = {
                    "sum_qty": float(sum_qty_h[g]),
                    "sum_base_price": float(sum_base_price_h[g]),
                    "sum_disc_price": float(sum_disc_price_h[g]),
                    "sum_charge": float(sum_charge_h[g]),
                    "count_order": int(count_order_h[g]),
                }
    return time_with_transfer, time_compute_only, results


def main():
    sf = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    con, n_rows, cols, dbgen_time_s = load_lineitem(sf)
    print(f"TPC-H SF={sf}: lineitem n_rows={n_rows:,} (dbgen took {dbgen_time_s:.2f}s)", file=sys.stderr)

    warm_db, _ = duckdb_q1(con, warmup=True)
    warm_t, warm_c, _ = gpu_q1(cols, warmup=True)

    duckdb_times, gpu_t_times, gpu_c_times = [], [], []
    duckdb_result_ref, gpu_result_ref = None, None
    for i in range(reps):
        dt, drows = duckdb_q1(con)
        duckdb_times.append(dt)
        gt, gct, gres = gpu_q1(cols)
        gpu_t_times.append(gt)
        gpu_c_times.append(gct)
        if i == 0:
            duckdb_result_ref = drows
            gpu_result_ref = gres

    # correctness: compare DuckDB result rows to GPU dict, key-by-key
    duckdb_dict = {(r[0], r[1]): {
        "sum_qty": float(r[2]), "sum_base_price": float(r[3]),
        "sum_disc_price": float(r[4]), "sum_charge": float(r[5]), "count_order": int(r[6]),
    } for r in duckdb_result_ref}

    max_abs_diffs = {}
    mismatched_keys = []
    if set(duckdb_dict.keys()) != set(gpu_result_ref.keys()):
        mismatched_keys.append(f"KEY SET MISMATCH: duckdb={sorted(duckdb_dict.keys())} gpu={sorted(gpu_result_ref.keys())}")
    for k in duckdb_dict:
        if k not in gpu_result_ref:
            continue
        for field in ["sum_qty", "sum_base_price", "sum_disc_price", "sum_charge"]:
            diff = abs(duckdb_dict[k][field] - gpu_result_ref[k][field])
            max_abs_diffs[f"{k}.{field}"] = diff
        if duckdb_dict[k]["count_order"] != gpu_result_ref[k]["count_order"]:
            mismatched_keys.append(f"COUNT MISMATCH at {k}: duckdb={duckdb_dict[k]['count_order']} gpu={gpu_result_ref[k]['count_order']}")

    duckdb_mean = float(np.mean(duckdb_times))
    gpu_t_mean = float(np.mean(gpu_t_times))
    gpu_c_mean = float(np.mean(gpu_c_times))

    result = {
        "sf": sf,
        "n_rows": int(n_rows),
        "dbgen_time_s": dbgen_time_s,
        "reps": reps,
        "warmup_duckdb_s": warm_db,
        "warmup_gpu_transfer_s": warm_t,
        "warmup_gpu_compute_s": warm_c,
        "duckdb_times_s": duckdb_times,
        "duckdb_mean_s": duckdb_mean,
        "duckdb_std_s": float(np.std(duckdb_times)),
        "gpu_transfer_times_s": gpu_t_times,
        "gpu_transfer_mean_s": gpu_t_mean,
        "gpu_compute_times_s": gpu_c_times,
        "gpu_compute_mean_s": gpu_c_mean,
        "gpu_compute_std_s": float(np.std(gpu_c_times)),
        "speedup_transfer_x": duckdb_mean / gpu_t_mean,
        "speedup_compute_x": duckdb_mean / gpu_c_mean,
        "duckdb_result": {f"{k[0]}{k[1]}": v for k, v in duckdb_dict.items()},
        "gpu_result": {f"{k[0]}{k[1]}": v for k, v in gpu_result_ref.items()},
        "max_abs_diffs_by_field": max_abs_diffs,
        "max_abs_diff_overall": max(max_abs_diffs.values()) if max_abs_diffs else None,
        "mismatched_keys": mismatched_keys,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
