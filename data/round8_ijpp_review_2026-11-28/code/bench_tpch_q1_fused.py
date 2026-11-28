# -*- coding: utf-8 -*-
"""
Fix 5b (round 2, 2026-11-11) -- fused multi-aggregate GPU kernel for TPC-H Q1, the open
direction the spec already proposed for round 1's TPC-H loss (P11c: GPU lost to DuckDB,
0.88x at SF=1 degrading to 0.56x at SF=10, because the round-1 approach called
cupy.bincount FIVE separate times -- once per aggregate -- each a separate pass over the
data, plus separate elementwise-multiply kernels for disc_price/charge).

This version writes ONE cupy.RawKernel that, per row, in a SINGLE pass: applies the
shipdate filter, computes disc_price/charge inline, and does FIVE atomicAdd (float64,
natively supported on Turing/CC 7.5+) accumulations into five tiny (n_groups-sized)
output arrays -- one kernel launch, one read of each input column, instead of 5
bincount calls (5 reads) + 2 extra elementwise kernels.

Re-measures against the SAME DuckDB Q1 query and the SAME correctness oracle as
bench_tpch_q1.py, at SF=1 and SF=10, to convert round 1's unexplained loss into either a
validated, mechanism-backed negative result or a new positive one.
"""
import json
import sys
import time

import cupy as cp
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from bench_tpch_q1 import load_lineitem, duckdb_q1, SHIPDATE_CUTOFF  # noqa: E402

FUSED_KERNEL_SRC = r"""
extern "C" __global__
void fused_tpch_q1(const long long* key, const unsigned char* mask,
                    const double* qty, const double* price,
                    const double* disc, const double* tax,
                    int n, int n_groups,
                    double* sum_qty, double* sum_price,
                    double* sum_discprice, double* sum_charge, double* count_order) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (!mask[i]) return;
    long long k = key[i];
    double p = price[i];
    double dp_frac = 1.0 - disc[i];
    double disc_price = p * dp_frac;
    double charge = disc_price * (1.0 + tax[i]);
    atomicAdd(&sum_qty[k], qty[i]);
    atomicAdd(&sum_price[k], p);
    atomicAdd(&sum_discprice[k], disc_price);
    atomicAdd(&sum_charge[k], charge);
    atomicAdd(&count_order[k], 1.0);
}
"""
_fused_kernel = cp.RawKernel(FUSED_KERNEL_SRC, "fused_tpch_q1")


def encode_flag(arr, mapping):
    out = np.empty(len(arr), dtype=np.int64)
    for i, v in enumerate(arr):
        out[i] = mapping[v]
    return out


def gpu_q1_fused(cols, warmup=False):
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
    n = len(quantity)

    rf_code = encode_flag(returnflag, rf_map)
    ls_code = encode_flag(linestatus, ls_map)
    composite_key = rf_code * n_ls + ls_code
    mask_host = (shipdate <= SHIPDATE_CUTOFF).astype(np.uint8)

    threads = 256
    blocks = (n + threads - 1) // threads

    def one_pass():
        key_gpu = cp.asarray(composite_key)
        mask_gpu = cp.asarray(mask_host)
        qty_gpu = cp.asarray(quantity)
        price_gpu = cp.asarray(extendedprice)
        disc_gpu = cp.asarray(discount)
        tax_gpu = cp.asarray(tax)
        sum_qty = cp.zeros(n_groups, dtype=cp.float64)
        sum_price = cp.zeros(n_groups, dtype=cp.float64)
        sum_discprice = cp.zeros(n_groups, dtype=cp.float64)
        sum_charge = cp.zeros(n_groups, dtype=cp.float64)
        count_order = cp.zeros(n_groups, dtype=cp.float64)
        _fused_kernel(
            (blocks,), (threads,),
            (key_gpu, mask_gpu, qty_gpu, price_gpu, disc_gpu, tax_gpu,
             np.int32(n), np.int32(n_groups),
             sum_qty, sum_price, sum_discprice, sum_charge, count_order),
        )
        cp.cuda.Stream.null.synchronize()
        return (key_gpu, mask_gpu, qty_gpu, price_gpu, disc_gpu, tax_gpu,
                sum_qty, sum_price, sum_discprice, sum_charge, count_order)

    t0 = time.perf_counter()
    arrs = one_pass()
    sum_qty_h = cp.asnumpy(arrs[6])
    sum_price_h = cp.asnumpy(arrs[7])
    sum_discprice_h = cp.asnumpy(arrs[8])
    sum_charge_h = cp.asnumpy(arrs[9])
    count_order_h = cp.asnumpy(arrs[10])
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0
    for a in arrs:
        del a
    cp.get_default_memory_pool().free_all_blocks()

    # round-8 fix: the round-2 version timed one_pass() again here, which re-uploaded every
    # input column, so its "compute-only" time still contained the host-to-device copies.
    # Now the inputs are uploaded before t2 and only the output zeroing, the kernel and the
    # synchronisation are timed (same definition as the other kernel-only measurements).
    res = [cp.asarray(composite_key), cp.asarray(mask_host), cp.asarray(quantity),
           cp.asarray(extendedprice), cp.asarray(discount), cp.asarray(tax)]
    cp.cuda.Stream.null.synchronize()
    t2 = time.perf_counter()
    outs = [cp.zeros(n_groups, dtype=cp.float64) for _ in range(5)]
    _fused_kernel((blocks,), (threads,), (*res, np.int32(n), np.int32(n_groups), *outs))
    cp.cuda.Stream.null.synchronize()
    t3 = time.perf_counter()
    time_compute_only = t3 - t2
    del res, outs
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
                    "sum_base_price": float(sum_price_h[g]),
                    "sum_disc_price": float(sum_discprice_h[g]),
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
    warm_t, warm_c, _ = gpu_q1_fused(cols, warmup=True)

    duckdb_times, gpu_t_times, gpu_c_times = [], [], []
    duckdb_result_ref, gpu_result_ref = None, None
    for i in range(reps):
        dt, drows = duckdb_q1(con)
        duckdb_times.append(dt)
        gt, gct, gres = gpu_q1_fused(cols)
        gpu_t_times.append(gt)
        gpu_c_times.append(gct)
        if i == 0:
            duckdb_result_ref = drows
            gpu_result_ref = gres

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
        "variant": "fused_single_pass_rawkernel_v2_resident_kernel_only",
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
        "max_abs_diffs_by_field": max_abs_diffs,
        "max_abs_diff_overall": max(max_abs_diffs.values()) if max_abs_diffs else None,
        "mismatched_keys": mismatched_keys,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
