"""Tables from generated/raw.json and generated/numbers.json. Writes tables/<name>.tex (booktabs) and tables/<name>.md."""
import json, os, statistics as st

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(MS, "generated", "raw.json"), encoding="utf-8"))
N = json.load(open(os.path.join(MS, "generated", "numbers.json"), encoding="utf-8"))
OUT = os.path.join(MS, "tables"); os.makedirs(OUT, exist_ok=True)


def ms(v):
    return f"{v * 1000:.2f}"


def write(name, head, rows, align, pre=None):
    tex = ["\\begin{tabular}{" + align + "}", "\\toprule"] + ([pre] if pre else []) + [" & ".join(head) + " \\\\", "\\midrule"]
    tex += [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(tex) + "\n")
    strip = lambda s: s.replace("$", "").replace("\\times", "x").replace("{", "").replace("}", "").replace("\\,", " ").replace("\\", "")
    md = ["| " + " | ".join(strip(h) for h in head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(strip(c) for c in r) + " |" for r in rows]
    open(os.path.join(OUT, name + ".md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")


def msd(times):
    """mean (population sd) in ms, computed from the per-repetition times"""
    return f"{st.mean(times) * 1000:.2f} ({st.pstdev(times) * 1000:.2f})"


def mad(v):
    if v == 0:
        return "0"
    m, e = f"{v:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


write("tab_setup", ["Component", "Value"], [
    ["GPU", f"NVIDIA GeForce GTX 1660 Ti (Turing), {N['env_vram']} MiB GDDR6, driver {N['env_drv']}"],
    ["Host link", f"PCIe {N['env_pciegen']}.0 x{N['env_pciewidth']}"],
    ["CPU / RAM", "Intel Core i7-9750H, 6 cores / 12 threads; 32 GB DDR4"],
    ["OS", "Windows 11 (native, no WSL or container)"],
    ["Software", f"Python {N['env_python']}, CuPy {N['env_cupy']}, NumPy {N['env_numpy']}, DuckDB {N['env_duckdb']} ({N['env_threads']} threads)"],
    ["Out-of-core path", "NVRTC (ctypes) + CUDA Driver API (nvcuda.dll), no CuPy objects"],
], "ll")

rows = []
for a, b in zip(R["tab_gb50"], R["tab_gb10"]):
    rows.append([f"{a['n_rows'] // 1_000_000}", msd(a["duckdb_times_s"]), msd(a["gpu_transfer_times_s"]), msd(a["gpu_compute_times_s"]),
                 f"{a['speedup_transfer_x']:.1f}", f"{a['speedup_compute_x']:.1f}",
                 f"{b['speedup_transfer_x']:.1f}", f"{b['speedup_compute_x']:.1f}"])
write("tab_groupby", ["Rows (M)", "DuckDB", "GPU e2e", "GPU kernel", "e2e", "kernel", "e2e", "kernel"], rows, "rrrrrrrr",
      r" & \multicolumn{3}{c}{Time, 50,000 groups, ms (sd)} & \multicolumn{2}{c}{Speedup, 50,000} & \multicolumn{2}{c}{Speedup, 10,000} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}")

rows = []
for r in R["tab_join"]:
    rows.append([f"{r['n_rows'] // 1_000_000}", msd(r["duckdb_times_s"]),
                 f"{ms(r['hashjoin_compute_mean_s'])} ({ms(r['hashjoin_compute_std_s'])})",
                 f"{ms(r['sortmerge_compute_mean_s'])} ({ms(r['sortmerge_compute_std_s'])})",
                 f"{r['speedup_hashjoin_transfer_x']:.1f}", f"{r['speedup_sortmerge_transfer_x']:.1f}",
                 f"{r['speedup_hashjoin_compute_x']:.1f}", f"{r['speedup_sortmerge_compute_x']:.1f}"])
write("tab_join", ["Rows (M)", "ms", "Hash", "SM", "Hash", "SM", "Hash", "SM"], rows, "rrrrrrrr",
      r" & DuckDB (sd) & \multicolumn{2}{c}{GPU kernel time (sd)} & \multicolumn{2}{c}{Speedup e2e} & \multicolumn{2}{c}{Speedup kernel} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}")

rows = []
for r in R["tab_work"]["multikey"]:
    rows.append(["Two keys, 50,000 groups", f"{r['n_rows'] // 1_000_000}", msd(r["duckdb_times_s"]), msd(r["gpu_compute_times_s"]),
                 f"{r['speedup_transfer_x']:.1f}", f"{r['speedup_compute_x']:.1f}"])
for r in R["tab_work"]["skew"]:
    rows.append([f"Zipf $s={r['zipf_s']:g}$, 50,000 groups", f"{r['n_rows'] // 1_000_000}", msd(r["duckdb_times_s"]), msd(r["gpu_compute_times_s"]),
                 f"{r['speedup_transfer_x']:.1f}", f"{r['speedup_compute_x']:.1f}"])
for sf in (1, 10):
    for tag, lab in (("unf", "five bincount calls"), ("fus", "fused kernel")):
        q = R[f"q1_sf{sf}_{tag}"]
        rows.append([f"Q1 SF{sf}, {lab}", f"{q['n_rows'] / 1e6:.1f}",
                     msd(q["duckdb_times_s"]), msd(q["gpu_compute_times_s"]), N[f"q1_sf{sf}_{tag}_tr"], N[f"q1_sf{sf}_{tag}_co"]])
write("tab_workload", ["Workload", "Rows (M)", "DuckDB", "GPU kernel", "e2e", "kernel"], rows, "lrrrrr",
      r" & & \multicolumn{2}{c}{Time, ms (sd)} & \multicolumn{2}{c}{Speedup} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}")

og, oj = R["ooc_gb"], R["ooc_jn"]
rows = [
    ["GROUP BY+SUM", f"{og['n_total_rows'] / 1e6:g}M, {og['total_dataset_gb']:g} GB",
     f"{og['duckdb_mean_s']:.2f} ({og['duckdb_std_s']:.3f})",
     f"{og['results']['naive_sequential']['mean_elapsed_s']:.2f} ({og['results']['naive_sequential']['std_elapsed_s']:.3f})",
     f"{og['results']['overlapped']['mean_elapsed_s']:.2f} ({og['results']['overlapped']['std_elapsed_s']:.3f})",
     f"{og['overlap_speedup_x']:.2f}", f"{og['speedup_vs_duckdb_overlapped_x']:.2f}"],
    ["Hash JOIN", f"{oj['n_total_rows'] / 1e6:g}M, {oj['total_fact_keys_gb']:g} GB",
     f"{oj['duckdb_row_level_join_time_s_mean']:.2f} ({oj['duckdb_row_level_join_time_s_std']:.3f})",
     f"{oj['results']['naive_sequential']['mean_elapsed_s']:.2f} ({oj['results']['naive_sequential']['std_elapsed_s']:.3f})",
     f"{oj['results']['overlapped']['mean_elapsed_s']:.2f} ({oj['results']['overlapped']['std_elapsed_s']:.3f})",
     f"{oj['overlap_speedup_x']:.2f}", f"{oj['speedup_vs_duckdb_rowlevel_overlapped_x']:.2f}"],
]
write("tab_ooc", ["Operator", "Input", "DuckDB", "1 stream", "2 streams", "Overlap", "vs DuckDB"], rows, "llrrrrr",
      r" & & \multicolumn{3}{c}{Time in s (sd)} & \multicolumn{2}{c}{Gain (x)} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-7}")
print("tables:", sorted(os.listdir(OUT)))
