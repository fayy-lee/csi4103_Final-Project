"""
plot_single_linkage_5000.py

Generates a figure showing how long Single-linkage hierarchical clustering
takes on 5,000 points, with the other algorithms at the same size for context.

Reads results/tables/dataset_size_results.csv (median of SIZE_REPEATS runs).
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = PROJECT_ROOT / "results" / "tables" / "dataset_size_results.csv"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

N_SAMPLES = 5000
HIGHLIGHT = "Hierarchical (Single)"

HIGHLIGHT_COLOR = "#1f77b4"
OTHER_COLOR = "#b8b8b8"


def plot_single_linkage_runtime(results):

    data = (
        results[results["n_samples"] == N_SAMPLES]
        .sort_values("runtime_seconds", ascending=False)
        .reset_index(drop=True)
    )

    if HIGHLIGHT not in data["algorithm"].values:
        raise ValueError(f"No {HIGHLIGHT} result found for n={N_SAMPLES}")

    colors = [
        HIGHLIGHT_COLOR if a == HIGHLIGHT else OTHER_COLOR
        for a in data["algorithm"]
    ]

    fig, ax = plt.subplots(figsize=(8, 3.8))

    bars = ax.barh(
        data["algorithm"],
        data["runtime_seconds"],
        color=colors,
        height=0.6
    )

    # Label every bar with its runtime; emphasize the single-linkage one
    for bar, algorithm, runtime in zip(
        bars, data["algorithm"], data["runtime_seconds"]
    ):
        is_highlight = algorithm == HIGHLIGHT
        ax.text(
            runtime + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{runtime:.2f} s",
            va="center",
            fontsize=12 if is_highlight else 10,
            fontweight="bold" if is_highlight else "normal"
        )

    ax.set_xlim(0, data["runtime_seconds"].max() * 1.18)
    ax.set_xlabel("Runtime (seconds)")
    ax.set_title(
        f"Single-linkage hierarchical clustering on {N_SAMPLES:,} points",
        loc="left"
    )

    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.text(
        0.01, 0.01,
        "Gaussian blobs, median of 5 runs.",
        fontsize=8, color="#666666"
    )

    fig.tight_layout(rect=(0, 0.03, 1, 1))

    output_path = FIGURES_DIR / "single_linkage_5000.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_path}")


if __name__ == "__main__":

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_single_linkage_runtime(pd.read_csv(RESULTS_FILE))
