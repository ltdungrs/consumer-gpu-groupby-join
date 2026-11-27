"""Figures from generated/raw.json (written by derive_numbers.py). Output: figures/*.pdf and *.png (print figures, no hover layer).
Palette slots fixed per entity (validated with the dataviz validator, light mode): DuckDB blue, GPU end-to-end orange,
GPU compute-only aqua, second GPU algorithm violet. Every series also has its own marker and a legend entry."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(MS, "generated", "raw.json"), encoding="utf-8"))
OUT = os.path.join(MS, "figures"); os.makedirs(OUT, exist_ok=True)
C = {"duck": "#257de0", "e2e": "#f47230", "co": "#00b894", "alt": "#6a4ce2"}
TXT, GRID = "#191919", "#d9d9d9"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#666666", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5})


def axfmt(ax, xlabel, ylabel):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def series(ax, xs, ys, key, label, marker):
    ax.plot(xs, ys, color=C[key], marker=marker, label=label)


# Fig 1: GROUP BY time vs rows, 50,000 and 10,000 groups
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, tab, title in [(axs[0], R["tab_gb50"], "50,000 groups"), (axs[1], R["tab_gb10"], "10,000 groups")]:
    xs = [r["n_rows"] / 1e6 for r in tab]
    series(ax, xs, [r["duckdb_mean_s"] * 1e3 for r in tab], "duck", "DuckDB (12 threads)", "o")
    series(ax, xs, [r["gpu_transfer_mean_s"] * 1e3 for r in tab], "e2e", "GPU end-to-end", "s")
    series(ax, xs, [r["gpu_compute_mean_s"] * 1e3 for r in tab], "co", "GPU kernel-only", "^")
    axfmt(ax, "rows (millions)", "time (ms)"); ax.set_title(title, fontsize=9, color=TXT)
axs[1].set_ylabel(""); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "fig_groupby_scale.pdf")); fig.savefig(os.path.join(OUT, "fig_groupby_scale.png"), dpi=200); plt.close(fig)

# Fig 2: cardinality at 20M rows
tab = R["fig_card"]; xs = [r["n_groups"] for r in tab]
fig, ax = plt.subplots(figsize=(3.3, 2.6))
series(ax, xs, [r["duckdb_mean_s"] * 1e3 for r in tab], "duck", "DuckDB", "o")
series(ax, xs, [r["gpu_transfer_mean_s"] * 1e3 for r in tab], "e2e", "GPU end-to-end", "s")
series(ax, xs, [r["gpu_compute_mean_s"] * 1e3 for r in tab], "co", "GPU kernel-only", "^")
axfmt(ax, "distinct groups", "time (ms)")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7)
fig.set_size_inches(3.3, 3.0); fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(os.path.join(OUT, "fig_cardinality.pdf")); fig.savefig(os.path.join(OUT, "fig_cardinality.png"), dpi=200); plt.close(fig)

# Fig 3: JOIN time vs rows
tab = R["tab_join"]; xs = [r["n_rows"] / 1e6 for r in tab]
fig, ax = plt.subplots(figsize=(3.3, 2.6))
series(ax, xs, [r["duckdb_mean_s"] * 1e3 for r in tab], "duck", "DuckDB", "o")
series(ax, xs, [r["sortmerge_transfer_mean_s"] * 1e3 for r in tab], "e2e", "GPU sort-merge, end-to-end", "s")
series(ax, xs, [r["sortmerge_compute_mean_s"] * 1e3 for r in tab], "co", "GPU sort-merge, kernel", "^")
series(ax, xs, [r["hashjoin_compute_mean_s"] * 1e3 for r in tab], "alt", "GPU hash join, kernel", "D")
axfmt(ax, "fact rows (millions)", "time (ms)")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6.5)
fig.set_size_inches(3.4, 3.1); fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(os.path.join(OUT, "fig_join_scale.pdf")); fig.savefig(os.path.join(OUT, "fig_join_scale.png"), dpi=200); plt.close(fig)

# Fig 4: out-of-core, two operators, one shared axis in seconds (bars anchored at zero)
og, oj = R["ooc_gb"], R["ooc_jn"]
groups = ["GROUP BY+SUM\n(440M rows, 7.04 GB)", "hash JOIN\n(900M keys, 7.2 GB)"]
vals = {"duck": [og["duckdb_oracle_time_s"], oj["duckdb_row_level_join_time_s_mean"]],
        "alt": [og["results"]["naive_sequential"]["mean_elapsed_s"], oj["results"]["naive_sequential"]["mean_elapsed_s"]],
        "co": [og["results"]["overlapped"]["mean_elapsed_s"], oj["results"]["overlapped"]["mean_elapsed_s"]]}
labels = {"duck": "DuckDB", "alt": "GPU, one stream", "co": "GPU, double-buffered (2 streams)"}
fig, ax = plt.subplots(figsize=(5.0, 2.6)); w = 0.26
for i, k in enumerate(["duck", "alt", "co"]):
    xs = [g + (i - 1) * (w + 0.02) for g in range(2)]
    bars = ax.bar(xs, vals[k], width=w, color=C[k], label=labels[k], edgecolor="white", linewidth=1.5)
    for b, v in zip(bars, vals[k]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TXT)
ax.set_xticks(range(2)); ax.set_xticklabels(groups); ax.set_ylabel("time (s)")
ax.grid(True, axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True); ax.legend(loc="upper left", fontsize=7.5)
ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.25)
save(fig, "fig_ooc")
print("figures written:", sorted(os.listdir(OUT)))
