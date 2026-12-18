"""Aggregate benchmark runs and plot GFLOP/s vs. matrix size.

Usage (Colab or locally):
    python plot_results.py results_final.csv results_final2.csv results_final3.csv

Writes results_median.csv and gflops_vs_size.png, and prints a Markdown table.
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

files = sys.argv[1:] or ["results.csv"]
runs = pd.concat([pd.read_csv(f) for f in files])
cols = ["naive_gflops", "tiled_gflops", "regtile_gflops", "cublas_gflops"]
med = runs.groupby("N")[cols].median().reset_index()
med.to_csv("results_median.csv", index=False)

# Markdown table for the README
print(f"Median of {len(files)} runs (GFLOP/s)\n")
print("| N | naive | tiled | register-tiled | cuBLAS | regtile / naive | regtile % of cuBLAS |")
print("|---|---|---|---|---|---|---|")
for _, r in med.iterrows():
    print(f"| {int(r.N)} | {r.naive_gflops:.0f} | {r.tiled_gflops:.0f} | {r.regtile_gflops:.0f} | "
          f"{r.cublas_gflops:.0f} | {r.regtile_gflops / r.naive_gflops:.2f}x | "
          f"{100 * r.regtile_gflops / r.cublas_gflops:.0f}% |")

# Plot
series = [  # (column, label, color, marker): fixed categorical order
    ("cublas_gflops",  "cuBLAS",                  "#257de0", "o"),
    ("regtile_gflops", "Register-tiled (8 out/thread)", "#f47230", "s"),
    ("tiled_gflops",   "Shared-mem tiled (32x32)", "#00b894", "^"),
    ("naive_gflops",   "Naive",                   "#f2a600", "D"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
for col, label, color, marker in series:
    ax.plot(med.N, med[col], color=color, lw=2, marker=marker, ms=7,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    y = med[col].iloc[-1]
    ax.annotate(f"{label}  {y:,.0f}", (med.N.iloc[-1], y), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(med.N)
ax.set_xticklabels([str(n) for n in med.N])
ax.set_yticks([250, 500, 1000, 2000, 4000, 8000])
ax.set_yticklabels(["250", "500", "1,000", "2,000", "4,000", "8,000"])
ax.minorticks_off()
ax.set_ylim(250, 8000)
ax.set_xlim(med.N.min() / 1.2, med.N.max() * 1.15)

ax.set_xlabel("Matrix size N (N x N x N SGEMM)", color=TEXT2)
ax.set_ylabel("Throughput (GFLOP/s, log scale)", color=TEXT2)
ax.set_title("FP32 SGEMM on Tesla T4: custom kernels vs. cuBLAS", color=TEXT,
             loc="left", fontsize=12, pad=12)
ax.grid(True, color=GRID, lw=0.8, zorder=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=TEXT2, labelsize=9)
fig.text(0.01, 0.01, f"Median of {len(files)} runs. T4 nominal FP32 peak ~8.1 TFLOP/s; 70 W power cap.",
         fontsize=8, color=TEXT2)

fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("gflops_vs_size.png", bbox_inches="tight")
print("\nWrote results_median.csv and gflops_vs_size.png")
