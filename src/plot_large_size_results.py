"""
plot_large_size_results.py

One three-panel figure for the extended dataset-size experiment:
    (a) runtime vs. n for all four methods (log-log)
    (b) peak extra memory vs. n (log-log), measured per fit
    (c) K-Means runtime vs. n with the default thread pool and with one
        thread, up to 50,000,000 points, and the fixed cost estimated from a
        30-point dataset

Reads   results/tables/dataset_size_results.csv
        results/tables/dataset_size_memory.csv
        results/tables/kmeans_overhead.csv
Writes  results/figures/size_scaling_extended.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

# Colour-blind-checked categorical slots (light mode); every series also has
# its own marker and a direct label.
STYLE = {
    "K-Means": ("#257de0", "o"),
    "Hierarchical (Ward)": ("#f47230", "s"),
    "Hierarchical (Average)": ("#00b894", "^"),
    "Hierarchical (Single)": ("#f2a600", "D"),
}
SHORT = {
    "K-Means": "K-Means",
    "Hierarchical (Ward)": "Ward",
    "Hierarchical (Average)": "Average",
    "Hierarchical (Single)": "Single",
}
INK = "#333333"
MUTED = "#767676"


def style_axes(ax, xlabel, ylabel, title):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    ax.grid(True, which="major", linestyle="-", color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def line_panel(ax, data, value_col, label_offsets):
    for name, (color, marker) in STYLE.items():
        g = data[data["algorithm"] == name].sort_values("n_samples")
        if g.empty:
            continue
        ax.plot(g["n_samples"], g[value_col], color=color, marker=marker,
                markersize=5, linewidth=1.8, markeredgecolor="white",
                markeredgewidth=0.8, label=SHORT[name])
        dx, dy = label_offsets[name]
        ax.annotate(SHORT[name],
                    (g["n_samples"].iloc[-1], g[value_col].iloc[-1]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, color=INK, va="center")


def main():
    runtime = pd.read_csv(TABLES / "dataset_size_results.csv")
    memory = pd.read_csv(TABLES / "dataset_size_memory.csv")
    overhead = pd.read_csv(TABLES / "kmeans_overhead.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))

    # (a) runtime
    ax = axes[0]
    line_panel(ax, runtime, "runtime_seconds",
               {"K-Means": (5, 0), "Hierarchical (Ward)": (5, 5),
                "Hierarchical (Average)": (5, -6),
                "Hierarchical (Single)": (5, 0)})
    style_axes(ax, "Number of points n", "Runtime (s)", "(a) Runtime")
    ax.set_xlim(right=runtime["n_samples"].max() * 3.5)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    # (b) memory
    ax = axes[1]
    mem = memory.copy()
    mem["peak_extra_mb"] = mem["peak_extra_mb"].clip(lower=0.5)
    line_panel(ax, mem, "peak_extra_mb",
               {"K-Means": (5, 4), "Hierarchical (Ward)": (5, 5),
                "Hierarchical (Average)": (5, -6),
                "Hierarchical (Single)": (5, -4)})
    style_axes(ax, "Number of points n", "Extra peak memory (MB)",
               "(b) Memory of the fit")
    ax.set_xlim(right=mem["n_samples"].max() * 3.5)

    # (c) K-Means overhead
    ax = axes[2]
    o = overhead[overhead["n_samples"] >= 500].sort_values("n_samples")
    floor = overhead.loc[overhead["n_samples"] == overhead["n_samples"].min(),
                         "runtime_default_threads"].iloc[0]
    ax.plot(o["n_samples"], o["runtime_default_threads"], color="#257de0",
            marker="o", markersize=5, linewidth=1.8, markeredgecolor="white",
            markeredgewidth=0.8, label="default thread pool")
    ax.plot(o["n_samples"], o["runtime_one_thread"], color="#f47230",
            marker="s", markersize=5, linewidth=1.8, markeredgecolor="white",
            markeredgewidth=0.8, label="1 thread")
    ax.axhline(floor, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(600, floor * 0.55, f"n = 30: {floor * 1000:.0f} ms",
            fontsize=8, color=MUTED, va="top")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    style_axes(ax, "Number of points n", "Runtime (s)",
               "(c) K-Means to 50,000,000 points")

    fig.tight_layout()
    out = FIGURES_DIR / "size_scaling_extended.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    main()
