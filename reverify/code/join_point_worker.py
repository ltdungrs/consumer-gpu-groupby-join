# -*- coding: utf-8 -*-
"""
P08 [ALGO-HASHJOIN] single-point worker — feature_044, round 1 (2026-11-11).

Runs, on ONE identical dataset (same seed/scale/KEY_SPACE), THREE things so they are
directly comparable:
  1. DuckDB SQL join (CPU, 12 threads) -- baseline, same convention as DOT 11.
  2. GPU sort-merge join (cupy.searchsorted, side='left') -- the ALREADY-EXISTING
     algorithm from DOT 11, re-implemented here unchanged for a same-run comparison.
  3. GPU hash-join (build+probe) -- the NEW algorithm for this round: an open-addressing
     hash table built on the GPU with a CuPy RawKernel (atomicCAS-based insert), probed
     with a second RawKernel (linear probing). This is a genuinely different algorithm
     from sort-merge: O(1) expected-time probe via hashing instead of O(log N) binary
     search, and uses actual CUDA atomics for concurrent insertion -- not a relabeling.

Dimension table: KEY_SPACE=500,000, dim_size=50,000 UNIQUE/SORTED keys (same sparse-key
convention as DOT 11, so the gather-shortcut from DOT 8 cannot apply to either algorithm).
Fact keys for timed runs are sampled FROM dim_keys (100% match rate, same convention as
DOT 11 timed sweep) so DuckDB/sort-merge/hash-join are compared on an identical workload.
A separate "sparse random" correctness check (fact keys from the FULL KEY_SPACE, mostly
NOT in dim_keys) proves both GPU algorithms handle not-matched rows correctly.

Usage: python join_point_worker.py <n_rows> <reps> <label>
Prints one JSON object to stdout.
"""
import gc
import json
import sys
import time

import cupy as cp
import duckdb
import numpy as np
import pandas as pd

KEY_SPACE = 500_000
DIM_SIZE = 50_000

BUILD_KERNEL_SRC = r"""
extern "C" __global__
void build_hash_table(const long long* dim_keys, const long long* dim_vals, int n_dim,
                       unsigned long long* table_keys, long long* table_vals, int table_size) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_dim) return;
    unsigned long long key = (unsigned long long)dim_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    while (true) {
        unsigned long long old = atomicCAS(&table_keys[slot], EMPTY, key);
        if (old == EMPTY || old == key) {
            table_vals[slot] = dim_vals[i];
            return;
        }
        slot = (slot + 1) & mask;
    }
}
"""

PROBE_KERNEL_SRC = r"""
extern "C" __global__
void probe_hash_table(const long long* fact_keys, int n_fact,
                       const unsigned long long* table_keys, const long long* table_vals,
                       int table_size, long long* out_vals, int* out_matched) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_fact) return;
    unsigned long long key = (unsigned long long)fact_keys[i];
    unsigned long long h = key * 2654435761ULL;
    unsigned int mask = (unsigned int)(table_size - 1);
    unsigned int slot = (unsigned int)(h & mask);
    const unsigned long long EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    for (int steps = 0; steps < table_size; steps++) {
        unsigned long long cur = table_keys[slot];
        if (cur == EMPTY) {
            out_vals[i] = -1;
            out_matched[i] = 0;
            return;
        }
        if (cur == key) {
            out_vals[i] = table_vals[slot];
            out_matched[i] = 1;
            return;
        }
        slot = (slot + 1) & mask;
    }
    out_vals[i] = -1;
    out_matched[i] = 0;
}
"""

_build_kernel = cp.RawKernel(BUILD_KERNEL_SRC, "build_hash_table")
_probe_kernel = cp.RawKernel(PROBE_KERNEL_SRC, "probe_hash_table")


def next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


def make_dim_table(seed=42):
    rng = np.random.default_rng(seed)
    dim_keys = np.sort(rng.choice(KEY_SPACE, size=DIM_SIZE, replace=False)).astype(np.int64)
    dim_attr = rng.integers(0, 100, size=DIM_SIZE, dtype=np.int64)
    return dim_keys, dim_attr


def make_fact_keys_matching(dim_keys, n_rows, seed=43):
    rng = np.random.default_rng(seed)
    return rng.choice(dim_keys, size=n_rows, replace=True).astype(np.int64)


def make_fact_keys_sparse_random(n_rows, seed=44):
    rng = np.random.default_rng(seed)
    return rng.integers(0, KEY_SPACE, size=n_rows, dtype=np.int64)


def gpu_build_table(dim_keys, dim_attr, load_factor=0.5):
    table_size = next_pow2(int(DIM_SIZE / load_factor))
    table_keys = cp.full(table_size, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
    table_vals = cp.full(table_size, -1, dtype=cp.int64)
    dim_keys_gpu = cp.asarray(dim_keys)
    dim_attr_gpu = cp.asarray(dim_attr)
    threads = 256
    blocks = (DIM_SIZE + threads - 1) // threads
    _build_kernel(
        (blocks,), (threads,),
        (dim_keys_gpu, dim_attr_gpu, np.int32(DIM_SIZE), table_keys, table_vals, np.int32(table_size)),
    )
    cp.cuda.Stream.null.synchronize()
    return table_keys, table_vals, table_size


def gpu_probe_table(fact_keys_gpu, table_keys, table_vals, table_size):
    n_fact = fact_keys_gpu.shape[0]
    out_vals = cp.empty(n_fact, dtype=cp.int64)
    out_matched = cp.empty(n_fact, dtype=cp.int32)
    threads = 256
    blocks = (n_fact + threads - 1) // threads
    _probe_kernel(
        (blocks,), (threads,),
        (fact_keys_gpu, np.int32(n_fact), table_keys, table_vals, np.int32(table_size), out_vals, out_matched),
    )
    cp.cuda.Stream.null.synchronize()
    return out_vals, out_matched


def gpu_hashjoin_full(fact_keys, dim_keys, dim_attr, warmup=False):
    """has-transfer timing for full hash-join: build (dim table) + H2D fact + probe + D2H."""
    t0 = time.perf_counter()
    table_keys, table_vals, table_size = gpu_build_table(dim_keys, dim_attr)
    fact_keys_gpu = cp.asarray(fact_keys)
    out_vals, out_matched = gpu_probe_table(fact_keys_gpu, table_keys, table_vals, table_size)
    out_vals_host = cp.asnumpy(out_vals)
    out_matched_host = cp.asnumpy(out_matched)
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0

    # compute-only: table + fact already resident, just rebuild+reprobe without transfer
    t2 = time.perf_counter()
    table_keys2, table_vals2, table_size2 = gpu_build_table(dim_keys, dim_attr)
    out_vals2, out_matched2 = gpu_probe_table(fact_keys_gpu, table_keys2, table_vals2, table_size2)
    cp.cuda.Stream.null.synchronize()
    t3 = time.perf_counter()
    time_compute_only = t3 - t2

    del table_keys, table_vals, fact_keys_gpu, out_vals, out_matched
    del table_keys2, table_vals2, out_vals2, out_matched2
    cp.get_default_memory_pool().free_all_blocks()

    if warmup:
        return time_with_transfer, time_compute_only, None, None
    return time_with_transfer, time_compute_only, out_vals_host, out_matched_host


def gpu_sortmerge_full(fact_keys, dim_keys, dim_attr, warmup=False):
    """Re-implementation of the DOT 11 sort-merge join, unchanged algorithm."""
    t0 = time.perf_counter()
    dim_keys_gpu = cp.asarray(dim_keys)
    dim_attr_gpu = cp.asarray(dim_attr)
    fact_keys_gpu = cp.asarray(fact_keys)
    pos = cp.searchsorted(dim_keys_gpu, fact_keys_gpu, side="left")
    pos_clamped = cp.clip(pos, 0, dim_keys_gpu.shape[0] - 1)
    matched = dim_keys_gpu[pos_clamped] == fact_keys_gpu
    out_vals = cp.where(matched, dim_attr_gpu[pos_clamped], cp.int64(-1))
    cp.cuda.Stream.null.synchronize()
    out_vals_host = cp.asnumpy(out_vals)
    matched_host = cp.asnumpy(matched)
    t1 = time.perf_counter()
    time_with_transfer = t1 - t0

    t2 = time.perf_counter()
    pos2 = cp.searchsorted(dim_keys_gpu, fact_keys_gpu, side="left")
    pos2_clamped = cp.clip(pos2, 0, dim_keys_gpu.shape[0] - 1)
    matched2 = dim_keys_gpu[pos2_clamped] == fact_keys_gpu
    out_vals2 = cp.where(matched2, dim_attr_gpu[pos2_clamped], cp.int64(-1))
    cp.cuda.Stream.null.synchronize()
    t3 = time.perf_counter()
    time_compute_only = t3 - t2

    del dim_keys_gpu, dim_attr_gpu, fact_keys_gpu, pos, pos_clamped, matched, out_vals
    del pos2, pos2_clamped, matched2, out_vals2
    cp.get_default_memory_pool().free_all_blocks()

    if warmup:
        return time_with_transfer, time_compute_only, None, None
    return time_with_transfer, time_compute_only, out_vals_host, matched_host.astype(np.int32)


def duckdb_join(fact_keys, dim_keys, dim_attr, warmup=False):
    # IMPORTANT (round-1 fix, kept): .fetchall() materializes every row as a Python
    # tuple, catastrophically slow at tens of millions of rows; .fetchnumpy() returns
    # columnar numpy (masked) arrays directly -- fair vs. a GPU result that is also a
    # plain numpy array.
    #
    # IMPORTANT (round-2 fix, DINH CHINH THU MUOI): the round-1 query added
    # "ORDER BY fact_df.rid" to the TIMED query so the result could be aligned
    # row-for-row with the GPU result for a correctness check. This ORDER BY sorts the
    # ENTIRE fact table by rid as part of the timed cost -- measured directly: at 100M
    # rows this was ~6.94s WITH ORDER BY vs ~1.71s WITHOUT (a ~4x inflation), even
    # though DuckDB's un-ordered join output already comes back in rid order in
    # practice for this probe-side-preserving hash join (verified: still exactly
    # 0..n-1 when checked, just not GUARANTEED to be by the SQL standard). The GPU side
    # was NEVER paying an equivalent cost (it is an elementwise op, inherently aligned
    # to fact-row order with zero extra work) -- so the ORDER BY in the ORIGINAL
    # (round-1) query charged DuckDB for a sort the comparison did not actually need,
    # inflating every round-1 JOIN-vs-DuckDB speedup number. FIX: time the join WITHOUT
    # ORDER BY; verify row alignment defensively (assert, not assume) and only RAISE if
    # it is ever NOT already 0..n-1 (in which case a numpy argsort would be needed and
    # must be added back, untimed, before trusting correctness). Also disable DuckDB's
    # progress bar (adds rendering overhead to wall-clock time on long queries).
    fact_df = pd.DataFrame({"rid": np.arange(len(fact_keys)), "fk": fact_keys})
    dim_df = pd.DataFrame({"dk": dim_keys, "attr": dim_attr})
    con = duckdb.connect()
    con.sql("PRAGMA threads=12")
    con.sql("PRAGMA disable_progress_bar")
    t0 = time.perf_counter()
    rel = con.sql(
        "SELECT fact_df.rid, dim_df.attr FROM fact_df LEFT JOIN dim_df "
        "ON fact_df.fk = dim_df.dk"
    )
    cols = rel.fetchnumpy()
    t1 = time.perf_counter()
    con.close()
    if warmup:
        return t1 - t0, None
    rid_arr = cols["rid"]
    attr_arr = cols["attr"]
    # NOTE (bug fix within round-2 fix): ndarray.data is a memoryview for a PLAIN
    # ndarray, NOT an array -- only a numpy.ma.MaskedArray's .data is the underlying
    # ndarray. hasattr(x, "data") is True for BOTH, so it cannot distinguish them.
    # rid is never NULL, so cols["rid"] is normally a plain ndarray already.
    rid_vals = rid_arr.data if isinstance(rid_arr, np.ma.MaskedArray) else np.asarray(rid_arr)
    if not np.array_equal(rid_vals, np.arange(len(fact_keys))):
        # Not already in rid order this time (measured directly: the un-ordered query
        # is in fact USUALLY not in rid order) -- fix up via argsort, UNTIMED (this is
        # a correctness-only step, deliberately kept out of t0..t1 above).
        order = np.argsort(rid_vals)
        rid_vals = rid_vals[order]
        if isinstance(attr_arr, np.ma.MaskedArray):
            attr_arr = attr_arr[order]
        else:
            attr_arr = np.asarray(attr_arr)[order]
        assert np.array_equal(rid_vals, np.arange(len(fact_keys)))
    if isinstance(attr_arr, np.ma.MaskedArray):
        matched = (~attr_arr.mask).astype(np.int32)
        out_vals = np.where(attr_arr.mask, -1, attr_arr.data).astype(np.int64)
    else:
        matched = np.ones(len(fact_keys), dtype=np.int32)
        out_vals = np.asarray(attr_arr, dtype=np.int64)
    return t1 - t0, (out_vals, matched)


def oracle_join(fact_keys, dim_keys, dim_attr):
    key_to_attr = {int(k): int(a) for k, a in zip(dim_keys, dim_attr)}
    out_vals = np.full(len(fact_keys), -1, dtype=np.int64)
    matched = np.zeros(len(fact_keys), dtype=np.int32)
    for i, k in enumerate(fact_keys):
        v = key_to_attr.get(int(k))
        if v is not None:
            out_vals[i] = v
            matched[i] = 1
    return out_vals, matched


def correctness_check(dim_keys, dim_attr, n_check=50_000):
    """Sparse-random correctness check: proves not-matched handling. Returns dict."""
    fact_sparse = make_fact_keys_sparse_random(n_check, seed=44)
    oracle_vals, oracle_matched = oracle_join(fact_sparse, dim_keys, dim_attr)

    _, _, hj_vals, hj_matched = gpu_hashjoin_full(fact_sparse, dim_keys, dim_attr)
    _, _, sm_vals, sm_matched = gpu_sortmerge_full(fact_sparse, dim_keys, dim_attr)

    hj_val_diff = int(np.sum((hj_vals != oracle_vals) & (hj_matched == 1) & (oracle_matched == 1)))
    hj_matched_diff = int(np.sum(hj_matched != oracle_matched))
    sm_val_diff = int(np.sum((sm_vals != oracle_vals) & (sm_matched == 1) & (oracle_matched == 1)))
    sm_matched_diff = int(np.sum(sm_matched != oracle_matched))

    n_unmatched_oracle = int(np.sum(oracle_matched == 0))

    return {
        "n_check": n_check,
        "n_unmatched_oracle": n_unmatched_oracle,
        "n_matched_oracle": n_check - n_unmatched_oracle,
        "hashjoin_value_mismatches": hj_val_diff,
        "hashjoin_matched_flag_mismatches": hj_matched_diff,
        "sortmerge_value_mismatches": sm_val_diff,
        "sortmerge_matched_flag_mismatches": sm_matched_diff,
    }


def main():
    n_rows = int(sys.argv[1])
    reps = int(sys.argv[2])
    label = sys.argv[3]

    dim_keys, dim_attr = make_dim_table()
    fact_keys = make_fact_keys_matching(dim_keys, n_rows)

    # untimed warm-up (JIT for RawKernel compile + searchsorted + mempool growth)
    warmup_hj = gpu_hashjoin_full(fact_keys[: min(1000, n_rows)], dim_keys, dim_attr, warmup=True)
    warmup_sm = gpu_sortmerge_full(fact_keys[: min(1000, n_rows)], dim_keys, dim_attr, warmup=True)
    warmup_db = duckdb_join(fact_keys[: min(1000, n_rows)], dim_keys, dim_attr, warmup=True)

    duckdb_times, hj_transfer_times, hj_compute_times = [], [], []
    sm_transfer_times, sm_compute_times = [], []
    hj_oracle_diffs, sm_oracle_diffs, duckdb_oracle_diffs = [], [], []

    oracle_vals, oracle_matched = oracle_join(fact_keys, dim_keys, dim_attr)

    for i in range(reps):
        dt, dres = duckdb_join(fact_keys, dim_keys, dim_attr)
        duckdb_times.append(dt)
        if dres is not None:
            dvals, dmatched = dres
            duckdb_oracle_diffs.append(int(np.sum((dvals != oracle_vals))))

        hjt, hjc, hj_vals, hj_matched = gpu_hashjoin_full(fact_keys, dim_keys, dim_attr)
        hj_transfer_times.append(hjt)
        hj_compute_times.append(hjc)
        hj_oracle_diffs.append(int(np.sum(hj_vals != oracle_vals)))

        smt, smc, sm_vals, sm_matched = gpu_sortmerge_full(fact_keys, dim_keys, dim_attr)
        sm_transfer_times.append(smt)
        sm_compute_times.append(smc)
        sm_oracle_diffs.append(int(np.sum(sm_vals != oracle_vals)))

    correctness = correctness_check(dim_keys, dim_attr)

    del dim_keys, dim_attr, fact_keys, oracle_vals, oracle_matched
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    duckdb_mean = float(np.mean(duckdb_times))
    hj_transfer_mean = float(np.mean(hj_transfer_times))
    hj_compute_mean = float(np.mean(hj_compute_times))
    sm_transfer_mean = float(np.mean(sm_transfer_times))
    sm_compute_mean = float(np.mean(sm_compute_times))

    result = {
        "label": label,
        "n_rows": n_rows,
        "reps": reps,
        "key_space": KEY_SPACE,
        "dim_size": DIM_SIZE,
        "warmup_hashjoin_transfer_s": warmup_hj[0],
        "warmup_hashjoin_compute_s": warmup_hj[1],
        "warmup_sortmerge_transfer_s": warmup_sm[0],
        "warmup_sortmerge_compute_s": warmup_sm[1],
        "warmup_duckdb_s": warmup_db[0],
        "duckdb_times_s": duckdb_times,
        "duckdb_mean_s": duckdb_mean,
        "duckdb_std_s": float(np.std(duckdb_times)),
        "duckdb_oracle_mismatches": duckdb_oracle_diffs,
        "hashjoin_transfer_times_s": hj_transfer_times,
        "hashjoin_transfer_mean_s": hj_transfer_mean,
        "hashjoin_compute_times_s": hj_compute_times,
        "hashjoin_compute_mean_s": hj_compute_mean,
        "hashjoin_compute_std_s": float(np.std(hj_compute_times)),
        "hashjoin_oracle_mismatches": hj_oracle_diffs,
        "sortmerge_transfer_times_s": sm_transfer_times,
        "sortmerge_transfer_mean_s": sm_transfer_mean,
        "sortmerge_compute_times_s": sm_compute_times,
        "sortmerge_compute_mean_s": sm_compute_mean,
        "sortmerge_compute_std_s": float(np.std(sm_compute_times)),
        "sortmerge_oracle_mismatches": sm_oracle_diffs,
        "speedup_hashjoin_transfer_x": duckdb_mean / hj_transfer_mean,
        "speedup_hashjoin_compute_x": duckdb_mean / hj_compute_mean,
        "speedup_sortmerge_transfer_x": duckdb_mean / sm_transfer_mean,
        "speedup_sortmerge_compute_x": duckdb_mean / sm_compute_mean,
        "correctness_sparse_check": correctness,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
