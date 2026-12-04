"""
run_kmeans_overhead_experiment.py

Explains why K-Means runtime looks flat in the dataset-size experiment.

For each n (500 to 1,000,000) we time the same K-Means configuration used in
the main experiments (k-means++, n_init=10, Lloyd) in two ways:
    - default: scikit-learn's OpenMP thread pool (all logical cores)
    - 1 thread: the pool restricted to a single thread
and record the number of Lloyd iterations each restart needs. A tiny dataset
(n=30) is also timed, to estimate the fixed cost that does not depend on n.

Writes results/tables/kmeans_overhead.csv.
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
         100000, 200000, 500000, 1000000]
REPEATS = 7
RANDOM_STATE = 42


def make_model(n_init=10):
    return KMeans(n_clusters=3, init="k-means++", n_init=n_init, max_iter=300,
                  random_state=RANDOM_STATE, algorithm="lloyd")


def time_fit(X):
    start = perf_counter()
    make_model().fit(X)
    return perf_counter() - start


def run():
    rows = []
    for n in SIZES:
        X, _ = generate_gaussian_blobs(n_samples=n, random_state=RANDOM_STATE)

        # Lloyd iterations needed by each of 10 independent restarts.
        iterations = [
            KMeans(n_clusters=3, init="k-means++", n_init=1,
                   random_state=seed, algorithm="lloyd").fit(X).n_iter_
            for seed in range(10)
        ]

        time_fit(X)  # warm-up (not recorded)
        default = median(time_fit(X) for _ in range(REPEATS))
        with threadpool_limits(limits=1):
            time_fit(X)
            single = median(time_fit(X) for _ in range(REPEATS))

        rows.append({
            "n_samples": n,
            "runtime_default_threads": default,
            "runtime_one_thread": single,
            "mean_lloyd_iterations": float(np.mean(iterations)),
            "max_lloyd_iterations": int(max(iterations)),
        })
        print(f"n={n:>8} | default {default:.4f}s | 1 thread {single:.4f}s"
              f" | Lloyd iterations/restart: {np.mean(iterations):.1f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results = run()
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved: {OUTPUT_FILE}")
