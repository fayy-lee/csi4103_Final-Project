"""
run_kmeans_overhead_experiment.py

Explains why K-Means runtime looks flat in the dataset-size experiment.

For each n (30 to 50,000,000) we time the same K-Means configuration used in
the main experiments (k-means++, n_init=10, Lloyd) in two ways:
    - default: scikit-learn's OpenMP thread pool (all logical cores)
    - 1 thread: the pool restricted to a single thread
and record the number of Lloyd iterations each restart needs. A tiny dataset
(n=30) is also timed, to estimate the fixed cost that does not depend on n.

Writes results/tables/kmeans_overhead.csv. Sizes already present in the CSV
are skipped, so the file can be extended with larger n without re-running (and
changing) earlier measurements. Delete the CSV to start from scratch.
"""

from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from generate_data import generate_gaussian_blobs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "results" / "tables" / "kmeans_overhead.csv"

SIZES = [30, 500, 1000, 2500, 5000, 10000, 20000, 40000,
         100000, 200000, 500000, 1000000,
         2000000, 5000000, 10000000, 20000000, 50000000]
RANDOM_STATE = 42


def repeats_for(n):
    """(timed repeats, warm-up fits) -- fewer for sizes where one fit takes
    tens of seconds. The warm-up only matters for thread-pool start-up."""
    if n <= 2_000_000:
        return 7, 1
    if n <= 5_000_000:
        return 5, 1
    return 3, 0


def make_model(n_init=10):
    return KMeans(n_clusters=3, init="k-means++", n_init=n_init, max_iter=300,
                  random_state=RANDOM_STATE, algorithm="lloyd")


def time_fit(X):
    start = perf_counter()
    make_model().fit(X)
    return perf_counter() - start


def run():
    rows = []
    done = set()
    if OUTPUT_FILE.exists():
        previous = pd.read_csv(OUTPUT_FILE)
        rows = previous.to_dict("records")
        done = set(previous["n_samples"])

    for n in SIZES:
        if n in done:
            continue
        X, _ = generate_gaussian_blobs(n_samples=n, random_state=RANDOM_STATE)

        # Lloyd iterations needed by each of 10 independent restarts.
        iterations = [
            KMeans(n_clusters=3, init="k-means++", n_init=1,
                   random_state=seed, algorithm="lloyd").fit(X).n_iter_
            for seed in range(10)
        ]

        repeats, warmups = repeats_for(n)
        for _ in range(warmups):
            time_fit(X)  # warm-up (not recorded)
        default = median(time_fit(X) for _ in range(repeats))
        with threadpool_limits(limits=1):
            for _ in range(warmups):
                time_fit(X)
            single = median(time_fit(X) for _ in range(repeats))

        rows.append({
            "n_samples": n,
            "runtime_default_threads": default,
            "runtime_one_thread": single,
            "mean_lloyd_iterations": float(np.mean(iterations)),
            "max_lloyd_iterations": int(max(iterations)),
        })
        print(f"n={n:>8} | default {default:.4f}s | 1 thread {single:.4f}s"
              f" | Lloyd iterations/restart: {np.mean(iterations):.1f}",
              flush=True)
        # Save after every size so a long run is never lost half-way.
        pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)
    return pd.DataFrame(rows).sort_values("n_samples")


if __name__ == "__main__":
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results = run()
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved: {OUTPUT_FILE}")
