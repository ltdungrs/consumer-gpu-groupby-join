"""Derive every number quoted in the manuscript from the committed run outputs.
Data root: env P09_DATA, else ../../../experiment_data/feature_044_gpu_analytical_operators (repo layout),
else ../../data (release layout). Round 8 (2026-11-28, heavier background load) and round 9 (2026-11-28, lighter load, the one reported) hold the review re-runs. Re-verification outputs: env P09_REVERIFY, else ../../evidence/ijpp_reverify_2026-11-28
(repo) or ../../reverify (release). Writes generated/numbers.json (id -> printed string) and generated/raw.json."""
import json, os, re, statistics as st

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first(*c):
    for p in c:
        if p and os.path.isdir(p):
            return p
    raise SystemExit("data folder not found: " + repr(c))


DATA = first(os.environ.get("P09_DATA"), os.path.join(MS, "..", "..", "experiment_data", "feature_044_gpu_analytical_operators"),
             os.path.join(MS, "..", "data"))
REV = first(os.environ.get("P09_REVERIFY"), os.path.join(MS, "..", "evidence", "ijpp_reverify_2026-11-28"),
            os.path.join(MS, "..", "reverify"))
EXT = os.path.join(MS, "external")


def L(*p):
    return json.load(open(os.path.join(DATA, *p), encoding="utf-8"))


N, RAW = {}, {}


def put(k, v, fmt):
    RAW[k] = v
    N[k] = fmt(v) if callable(fmt) else format(v, fmt)


def x2(v):
    return f"{v:.2f}"


def x1(v):
    return f"{v:.1f}"


def ms(v):
    return f"{v * 1000:.2f}"


def gtp(v):  # rows/s -> billions rows/s
    return f"{v / 1e9:.2f}"


def mrows(n):
    return f"{n / 1e6:g}"


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


env = L("round1_2026-11-11", "logs", "env_inventory.json")
m = re.search(r"GTX 1660 Ti, ([0-9.]+), [0-9]+ MiB, ([0-9]+) MiB", env["nvidia_smi_snapshot"])
for k, v in [("drv", m.group(1)), ("vram", m.group(2)), ("cupy", env["cupy_version"]), ("duckdb", env["duckdb_version"]),
             ("numpy", env["numpy_version"]), ("python", env["python_version"].split()[0]), ("threads", str(env["duckdb_threads_setting"])),
             ("cpulogical", str(env["cpu_logical_count"]))]:
    put("env_" + k, v, str)
pcie = open(os.path.join(REV, "nvidia_smi_pcie.csv"), encoding="utf-8").read().splitlines()[1].split(", ")
put("env_pciegen", pcie[2], str); put("env_pciewidth", pcie[4], str)

# GROUP BY, 50,000 groups (round 2 reproduction of the sweep with the fixed harness)
gb = L("round2_2026-11-11", "results", "dot11_reproduction.json")["groupby_dot11_repro"]
RAW["tab_gb50"] = gb
for tag, key in [("tr", "speedup_transfer_x"), ("co", "speedup_compute_x")]:
    vals = [r[key] for r in gb]
    put(f"gb50_{tag}_min", min(vals), x1); put(f"gb50_{tag}_max", max(vals), x1)
put("gb50_tp_max", max(r["throughput_compute_rows_per_s"] for r in gb), gtp)
put("gb50_mad_max", max(r["max_abs_diff"] for r in gb), sci)
put("gb50_reps", gb[0]["reps"], "d")
gb100 = [r for r in gb if r["n_rows"] == 100_000_000][0]
gb20 = [r for r in gb if r["n_rows"] == 20_000_000][0]
put("gb50_20_co", gb20["speedup_compute_x"], x1); put("gb50_20_tr", gb20["speedup_transfer_x"], x1)
put("gb50_100_duck", gb100["duckdb_mean_s"], ms); put("gb50_100_gputr", gb100["gpu_transfer_mean_s"], ms)
put("gb50_100_gpuco", gb100["gpu_compute_mean_s"], ms)

# GROUP BY, 10,000 groups, and cardinality sweep at 20M rows (round 1, P07)
p7 = L("round1_2026-11-11", "results", "P07_groupby_cardinality.json")
RAW["tab_gb10"] = p7["P07a"]; RAW["fig_card"] = p7["P07b"]
for tag, key in [("tr", "speedup_transfer_x"), ("co", "speedup_compute_x")]:
    vals = [r[key] for r in p7["P07a"]]
    put(f"gb10_{tag}_min", min(vals), x1); put(f"gb10_{tag}_max", max(vals), x1)
g10 = [r for r in p7["P07a"] if r["n_rows"] == 100_000_000][0]
put("gb10_100_tp", g10["throughput_compute_rows_per_s"], gtp); put("gb10_100_co", g10["gpu_compute_mean_s"], ms)
put("gb10_100_tr", g10["gpu_transfer_mean_s"], ms); put("gb10_100_duck", g10["duckdb_mean_s"], ms)
put("gb10_mad_max", max(r["max_abs_diff"] for r in p7["P07a"] + p7["P07b"]), lambda v: "0" if v == 0 else sci(v))
for r in p7["P07b"]:
    g = r["n_groups"]
    put(f"card_{g}_co", r["speedup_compute_x"], x1); put(f"card_{g}_tr", r["speedup_transfer_x"], x1)
    put(f"card_{g}_duck", r["duckdb_mean_s"], ms); put(f"card_{g}_gpu", r["gpu_compute_mean_s"], ms)

kab = json.load(open(os.path.join(EXT, "kabic2025_table2.json"), encoding="utf-8"))
put("kab_q2_a100", kab["compute_ms"]["Q2"]["A100"], "d"); put("kab_q2_3090", kab["compute_ms"]["Q2"]["RTX3090"], "d")
put("kab_q2_c4total", kab["total_ms"]["Q2"]["C4_PCIe4_RTX3090"], "d")
put("kab_q2_tp", kab["rows"] / (kab["compute_ms"]["Q2"]["A100"] / 1000), gtp)
put("kab_ratio", g10["throughput_compute_rows_per_s"] / RAW["kab_q2_tp"], x2)

# Multi-key and skew (round 1, P11)
w = L("round1_2026-11-11", "results", "P11_workload.json")
RAW["tab_work"] = w
mk = [r["speedup_compute_x"] for r in w["multikey"]]; sk = [r["speedup_compute_x"] for r in w["skew"]]
put("mk_co_min", min(mk), x1); put("mk_co_max", max(mk), x1); put("sk_co_min", min(sk), x1); put("sk_co_max", max(sk), x1)
put("sk_top5", w["skew"][0]["top5_bins_share_of_rows"] * 100, x1); put("sk_s", w["skew"][0]["zipf_s"], "g")
skt = [r["speedup_transfer_x"] for r in w["skew"]]
put("sk_tr_min", min(skt), x1); put("sk_tr_max", max(skt), x1)

# TPC-H Q1 (round 1 = five bincount calls; round 2 = fused kernel)
for sf in (1, 10):
    u = L("round1_2026-11-11", "results", f"P11_tpch_q1_sf{sf}.json")
    f = L("round9_ijpp_quiet_rerun_2026-11-28", "results", f"P11c_tpch_q1_fused_v2_sf{sf}.json")
    f8 = L("round8_ijpp_review_2026-11-28", "results", f"P11c_tpch_q1_fused_v2_sf{sf}.json")
    put(f"q1_sf{sf}_fus8_tr", f8["speedup_transfer_x"], x2); put(f"q1_sf{sf}_fus8_co", f8["speedup_compute_x"], x2)
    f0 = L("round2_2026-11-11", "results", f"P11c_tpch_q1_fused_sf{sf}.json")
    put(f"q1_sf{sf}_fus0_tr", f0["speedup_transfer_x"], x2); put(f"q1_sf{sf}_fus0_co", f0["speedup_compute_x"], x2)
    RAW[f"q1_sf{sf}_unf"] = u; RAW[f"q1_sf{sf}_fus"] = f
    put(f"q1_sf{sf}_rows", f["n_rows"], lambda v: f"{v:,}")
    put(f"q1_sf{sf}_unf_co", u["speedup_compute_x"], x2); put(f"q1_sf{sf}_unf_tr", u["speedup_transfer_x"], x2)
    put(f"q1_sf{sf}_fus_co", f["speedup_compute_x"], x2); put(f"q1_sf{sf}_fus_tr", f["speedup_transfer_x"], x2)
    put(f"q1_sf{sf}_duck", f["duckdb_mean_s"], ms); put(f"q1_sf{sf}_unf_duck", u["duckdb_mean_s"], ms); put(f"q1_sf{sf}_fus_duck", f["duckdb_mean_s"], ms); put(f"q1_sf{sf}_fus_gpu", f["gpu_compute_mean_s"], ms)
    put(f"q1_sf{sf}_unf_gpu", u["gpu_compute_mean_s"], ms)
    RAW[f"q1_sf{sf}_fus_relerr"] = max(abs(d) for d in f["max_abs_diffs_by_field"].values())

# JOIN (round 2, timed DuckDB query without ORDER BY)
j = L("round2_2026-11-11", "results", "P08_join_hashjoin_v2_noOrderBy.json")
RAW["tab_join"] = j
for tag, key in [("htr", "speedup_hashjoin_transfer_x"), ("hco", "speedup_hashjoin_compute_x"),
                 ("str", "speedup_sortmerge_transfer_x"), ("sco", "speedup_sortmerge_compute_x")]:
    vals = [r[key] for r in j]
    put(f"jn_{tag}_min", min(vals), x1); put(f"jn_{tag}_max", max(vals), x1)
put("jn_mism", sum(sum(r["hashjoin_oracle_mismatches"]) + sum(r["sortmerge_oracle_mismatches"]) for r in j), "d")
sc = j[0]["correctness_sparse_check"]
put("jn_chk_n", sc["n_check"], lambda v: f"{v:,}"); put("jn_chk_unm", sc["n_unmatched_oracle"], lambda v: f"{v:,}")
j100 = [r for r in j if r["n_rows"] == 100_000_000][0]
j20 = [r for r in j if r["n_rows"] == 20_000_000][0]
put("jn100_hash", j100["hashjoin_compute_mean_s"], ms); put("jn100_sort", j100["sortmerge_compute_mean_s"], ms)
put("jn100_sort_sd", j100["sortmerge_compute_std_s"], ms)
put("jn100_ratio", j100["sortmerge_compute_mean_s"] / j100["hashjoin_compute_mean_s"], x1)
put("jn20_hash", j20["hashjoin_compute_mean_s"], ms); put("jn20_hash_sd", j20["hashjoin_compute_std_s"], ms)
put("jn100_duck", j100["duckdb_mean_s"], x2)
for nr, tg in ((1_000_000, "jn1"), (50_000_000, "jn50")):
    rr = [r for r in j if r["n_rows"] == nr][0]
    put(tg + "_hash", rr["hashjoin_compute_mean_s"], ms); put(tg + "_sort", rr["sortmerge_compute_mean_s"], ms)
ob = open(os.path.join(DATA, "round2_2026-11-11", "logs", "investigate_orderby_overhead.stdout.log"), encoding="utf-8").read()
wo = float(re.search(r"WITH ORDER BY.*?mean=([0-9.]+)s", ob).group(1)); wn = float(re.search(r"WITHOUT ORDER BY.*?mean=([0-9.]+)s", ob).group(1))
put("ob_with", wo, x2); put("ob_without", wn, x2); put("ob_ratio", wo / wn, x1)

# Clock-state effect (round 1 P08c, round 3, and the 2026-11-28 re-verification)
iso = L("round1_2026-11-11", "results", "P08_100M_noise_investigation.json")
slp = L("round1_2026-11-11", "results", "P08_100M_noise_investigation_v2.json")
put("clk_iso_mean", iso["mean_s"], ms); put("clk_iso_n", iso["n_reps"], "d")
put("clk_iso_cv", iso["std_s"] / iso["mean_s"] * 100, x1)
put("clk_slp_mean", slp["mean_s"], ms); put("clk_slp_s", slp["idle_sleep_s"], "g"); put("clk_slp_n", slp["n_reps"], "d")
put("clk_ratio", slp["mean_s"] / iso["mean_s"], x1)
put("clk_slp_min_mhz", min(r["clk_after_sleep_sm_mhz"] for r in slp["records"]), "d")
put("clk_slp_max_mhz", max(r["clk_after_sleep_sm_mhz"] for r in slp["records"]), "d")
put("clk_after_kernel_mhz", max(r["clk_after_kernel_sm_mhz"] for r in slp["records"]), "d")
put("clk_boost_mhz", iso["records"][0]["clock_before"]["sm_mhz"], "d")
a20 = L("round3_2026-11-11", "results", "investigate_20m_hashjoin_anomaly.json")
pa = [r["elapsed_s"] for r in a20["part_a_isolated"]["records"]]; pb = a20["part_b_interleaved"]["records"]
put("a20_iso_min", min(pa), ms); put("a20_iso_max", max(pa), ms)
put("a20_first_slow_rep", min(r["rep"] for r in pb if r["clk_before_sm"] < 1455), "d")
put("a20_slow_min", min(r["elapsed_s"] for r in pb if r["clk_before_sm"] < 1455), ms)
put("a20_slow_max", max(r["elapsed_s"] for r in pb if r["clk_before_sm"] < 1455), ms)
rv = json.load(open(os.path.join(REV, "groupby_20M_50k.json"), encoding="utf-8"))
orig = [r for r in p7["P07b"] if r["n_groups"] == 50000][0]["gpu_compute_mean_s"]
fast = rv["gpu_compute_times_s"][:3]; slow = rv["gpu_compute_times_s"][3:]
put("rv_gb_fast_mean", st.mean(fast), ms); put("rv_gb_orig", orig, ms)
put("rv_gb_fast_dev", abs(st.mean(fast) - orig) / orig * 100, x1)
put("rv_gb_slow_min", min(slow), ms); put("rv_gb_slow_max", max(slow), ms)
put("rv_gb_co", rv["speedup_compute_x"], x1); put("rv_gb_tr", rv["speedup_transfer_x"], x1)
put("rv_gb_co_fast", rv["duckdb_mean_s"] / st.mean(fast), x1)
put("rv_gb_mad", rv["max_abs_diff"], sci)
rj = json.load(open(os.path.join(REV, "join_50M.json"), encoding="utf-8"))
j50 = [r for r in j if r["n_rows"] == 50_000_000][0]
put("rv_jn_sco", rj["speedup_sortmerge_compute_x"], x1); put("rv_jn_sco_orig", j50["speedup_sortmerge_compute_x"], x1)
put("rv_jn_str", rj["speedup_sortmerge_transfer_x"], x1); put("rv_jn_str_orig", j50["speedup_sortmerge_transfer_x"], x1)
put("rv_jn_mism", sum(rj["hashjoin_oracle_mismatches"]) + sum(rj["sortmerge_oracle_mismatches"]), "d")

# Out-of-core GROUP BY (round 8 = n=3 on both sides; round 4 had a single DuckDB run) and hash JOIN (round 6 = n=3 on both sides)
o4 = L("round4_2026-11-11", "results", "bench_p10_ooc_groupby.json")
put("oog4_duck", o4["duckdb_oracle_time_s"], x2); put("oog4_vsduck", o4["speedup_vs_duckdb_overlapped_x"], x2)
put("oog4_ov", o4["results"]["overlapped"]["mean_elapsed_s"], x2); put("oog4_nv", o4["results"]["naive_sequential"]["mean_elapsed_s"], x2)
put("oog4_ovl", o4["overlap_speedup_x"], x2)
o8 = L("round8_ijpp_review_2026-11-28", "results", "bench_p10_ooc_groupby.json")
put("oog8_vsduck", o8["speedup_vs_duckdb_overlapped_x"], x2)
ld8 = L("round8_ijpp_review_2026-11-28", "results", "load_metadata.json")["runs"]["bench_p10_ooc_groupby.json"]
put("oog8_bg_wsl", ld8["cpu_wsl_vmmem_pct_of_one_core"]["mean"] / 100, x1)
o = L("round9_ijpp_quiet_rerun_2026-11-28", "results", "bench_p10_ooc_groupby.json")
RAW["ooc_gb"] = o
pr8 = [d / g for d, g in zip(o["duckdb_times_s"], o["results"]["overlapped"]["elapsed_s_list"])]
put("oog_vsduck_pmean", st.mean(pr8), x2); put("oog_vsduck_psd", st.pstdev(pr8), x2)
put("oog_duck_sd", o["duckdb_std_s"], ".3f"); put("oog_duck_n", len(o["duckdb_times_s"]), "d")
ld = L("round9_ijpp_quiet_rerun_2026-11-28", "results", "load_metadata.json")["runs"]["bench_p10_ooc_groupby.json"]
ldq = L("round9_ijpp_quiet_rerun_2026-11-28", "results", "load_metadata.json")["runs"]
for t in ("co", "tr"):
    v = [RAW[f"q1_sf{sf}_fus"][f"speedup_{'compute' if t == 'co' else 'transfer'}_x"] for sf in (1, 10)]
    put(f"q1_fus_{t}_min", min(v), x2); put(f"q1_fus_{t}_max", max(v), x2)
put("q1_sf10_fus_cv", st.pstdev(RAW["q1_sf10_fus"]["gpu_compute_times_s"]) / st.mean(RAW["q1_sf10_fus"]["gpu_compute_times_s"]) * 100, x1)
put("q1_bg_cpu_min", min(ldq[k]["cpu_total_pct"]["mean"] for k in ldq if "tpch" in k), ".0f")
put("q1_bg_cpu_max", max(ldq[k]["cpu_total_pct"]["mean"] for k in ldq if "tpch" in k), ".0f")
put("oog_bg_cpu", ld["cpu_total_pct"]["mean"], ".0f"); put("oog_bg_wsl", ld["cpu_wsl_vmmem_pct_of_one_core"]["mean"] / 100, x1)
put("oog_ov_slow4", o["results"]["overlapped"]["mean_elapsed_s"] / o4["results"]["overlapped"]["mean_elapsed_s"], x1)
put("oog_duck_slow4", o["duckdb_mean_s"] / o4["duckdb_oracle_time_s"], x2)
put("oog_rows", o["n_total_rows"] / 1e6, "g"); put("oog_gb", o["total_dataset_gb"], "g"); put("oog_chunks", o["n_chunks"], "d")
put("oog_chunk_rows", o["chunk_rows"] / 1e6, "g")
for v in ("naive_sequential", "overlapped"):
    r = o["results"][v]; t = "nv" if v[0] == "n" else "ov"
    put(f"oog_{t}", r["mean_elapsed_s"], x2); put(f"oog_{t}_sd", r["std_elapsed_s"], ".3f"); put(f"oog_{t}_n", len(r["elapsed_s_list"]), "d")
put("oog_ovl", o["overlap_speedup_x"], x2); put("oog_duck", o["duckdb_mean_s"], x2); put("oog_vsduck", o["speedup_vs_duckdb_overlapped_x"], x2)
put("oog_mad", o["results"]["overlapped"]["max_abs_diff"], sci)
put("oog_tp", o["results"]["overlapped"]["throughput_rows_per_s"] / 1e6, ".0f")
b = L("round6_2026-11-11", "results", "bench_p10b_ooc_join.json")
RAW["ooc_jn"] = b
put("ooj_rows", b["n_total_rows"] / 1e6, "g"); put("ooj_gb", b["total_fact_keys_gb"], "g"); put("ooj_chunks", b["n_chunks"], "d")
for v in ("naive_sequential", "overlapped"):
    r = b["results"][v]; t = "nv" if v[0] == "n" else "ov"
    put(f"ooj_{t}", r["mean_elapsed_s"], x2); put(f"ooj_{t}_sd", r["std_elapsed_s"], ".3f")
put("ooj_ovl", b["overlap_speedup_x"], x2)
put("ooj_duck", b["duckdb_row_level_join_time_s_mean"], x2); put("ooj_duck_sd", b["duckdb_row_level_join_time_s_std"], ".3f")
put("ooj_vsduck", b["speedup_vs_duckdb_rowlevel_overlapped_x"], x2)
put("ooj_agg", b["duckdb_aggregate_only_time_s_mean"], x2); put("ooj_vsagg", b["speedup_vs_duckdb_aggregate_only_overlapped_x_NOT_FAIR"], x2)
put("ooj_gpu_slowest", max(b["results"]["overlapped"]["elapsed_s_list"]), x2)
put("ooj_duck_fastest", min(b["duckdb_row_level_join_time_s_list"]), x2)
put("ooj_mism", b["results"]["overlapped"]["total_mismatches"] + b["results"]["naive_sequential"]["total_mismatches"]
    + b["sparse_key_correctness_check"]["mismatches"], "d")
put("ooj_tableslots", b["table_size"], lambda v: f"{v:,}")

# nvidia-smi dmon proxy (round 1, P12)
pr = L("round1_2026-11-11", "results", "P12_profiling_proxy.json")
put("dm_idle_sm", pr["idle_baseline"]["sm_pct_mean"], x1)
put("dm_gb_sm", pr["groupby_100M_10k"]["sm_pct_mean"], x1); put("dm_gb_mem", pr["groupby_100M_10k"]["mem_pct_mean"], x1)
put("dm_jn_sm", pr["sortmerge_100M"]["sm_pct_mean"], x1); put("dm_jn_mem", pr["sortmerge_100M"]["mem_pct_mean"], x1)

os.makedirs(os.path.join(MS, "generated"), exist_ok=True)
json.dump(N, open(os.path.join(MS, "generated", "numbers.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)
json.dump(RAW, open(os.path.join(MS, "generated", "raw.json"), "w", encoding="utf-8"), indent=1, default=str)
print(f"numbers={len(N)}")
for k in sorted(N):
    print(k, "=", N[k])
