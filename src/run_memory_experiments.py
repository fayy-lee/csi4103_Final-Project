"""
run_memory_experiments.py

Measures the peak memory used by each clustering method as the dataset grows,
and writes results/tables/dataset_size_memory.csv.

Each (method, n) pair runs once in a fresh Python subprocess so the peak
working set of that process belongs to that fit alone. We report the peak
working set minus the working set just before the fit (after the data have
been generated and a tiny warm-up fit has run), i.e. the extra memory the
fit needed.

Run:  python run_memory_experiments.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from run_experiments import SIZE_VALUES, HIERARCHICAL_MAX_N

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "results" / "tables" / "dataset_size_memory.csv"

ALGORITHMS = {
    "K-Means": "kmeans",
    "Hierarchical (Ward)": "ward",
    "Hierarchical (Average)": "average",
    "Hierarchical (Single)": "single",
}

MB = 1024 ** 2


def worker(algorithm_key, n):
    """Fit one model and print the extra peak memory (MB) as JSON."""
    import psutil

    from generate_data import generate_gaussian_blobs
    from hierarchical import fit_hierarchical
    from kmeans import fit_kmeans

    def fit(X):
        # Fit only: the Silhouette evaluation would add its own ~60 MB.
        if algorithm_key == "kmeans":
            return fit_kmeans(X, n_clusters=3)
        return fit_hierarchical(X, n_clusters=3, linkage=algorithm_key)

    # Warm-up on a tiny dataset so one-off costs (lazy imports, thread-pool
    # start-up) are part of the baseline and not charged to the fit.
    fit(generate_gaussian_blobs(n_samples=200)[0])

    X, _ = generate_gaussian_blobs(n_samples=n, random_state=42)
    process = psutil.Process()
    before = process.memory_info().wset
    fit(X)
    peak = process.memory_info().peak_wset
    print(json.dumps({"extra_mb": max(peak - before, 0) / MB}))


def run_all():
    rows = []
    for n in SIZE_VALUES:
        for name, key in ALGORITHMS.items():
            if key != "kmeans" and n > HIERARCHICAL_MAX_N:
                continue
            out = subprocess.run(
                [sys.executable, __file__, "--worker", key, str(n)],
                capture_output=True, text=True, check=True,
                cwd=Path(__file__).resolve().parent,
            )
            extra = json.loads(out.stdout.strip().splitlines()[-1])["extra_mb"]
            rows.append({"algorithm": name, "n_samples": n,
                         "peak_extra_mb": extra})
            print(f"{name:25} n={n:>6} | extra peak memory: {extra:9.1f} MB")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        results = run_all()
        results.to_csv(OUTPUT_FILE, index=False)
        print(f"\nSaved: {OUTPUT_FILE}")
