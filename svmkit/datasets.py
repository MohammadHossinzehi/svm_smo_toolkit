"""Small seeded toy datasets and k-fold model selection helpers."""
from __future__ import annotations

from itertools import product

import numpy as np


def two_moons(n=200, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    m = n // 2
    t1 = rng.uniform(0, np.pi, m)
    t2 = rng.uniform(0, np.pi, n - m)
    X = np.r_[np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]]
    X += rng.normal(scale=noise, size=X.shape)
    return X, np.r_[np.zeros(m, int), np.ones(n - m, int)]


def blobs(n=150, centers=3, spread=0.6, seed=0):
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(centers) / centers
    mu = 3.0 * np.c_[np.cos(angles), np.sin(angles)]
    y = np.arange(n) % centers
    return mu[y] + rng.normal(scale=spread, size=(n, 2)), y


def noisy_sine(n=120, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 2 * np.pi, n))
    return x[:, None], np.sin(x) + rng.normal(scale=noise, size=n)


def kfold(n, k=5, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    for f in range(k):
        test = perm[f::k]
        yield np.setdiff1d(perm, test), test


def cross_val_score(make, X, y, k=5, seed=0):
    X, y = np.asarray(X), np.asarray(y)
    return np.array([make().fit(X[tr], y[tr]).score(X[te], y[te])
                     for tr, te in kfold(len(y), k, seed)])


def grid_search(make, grid: dict, X, y, k=5, seed=0):
    """Exhaustive search; ``make(**params)`` builds an estimator.
    Returns (best_params, best_mean_score, all_results)."""
    keys = list(grid)
    results = []
    for values in product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values))
        scores = cross_val_score(lambda: make(**params), X, y, k, seed)
        results.append((params, float(scores.mean())))
    best = max(results, key=lambda r: r[1])
    return best[0], best[1], results
