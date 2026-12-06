"""Kernel functions and a lazily evaluated, LRU cached Q matrix.

The SMO solver never needs the whole l x l matrix at once: each iteration
touches exactly two rows. ``QMatrix`` computes rows on demand and keeps the
most recently used ones in a bounded cache, which is the same trade off
libsvm makes and is what lets kernel SVMs scale past a few thousand points.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Kernel:
    """A Mercer kernel. ``kind`` is linear, rbf, poly or sigmoid."""

    kind: str = "rbf"
    gamma: float = 1.0
    degree: int = 3
    coef0: float = 0.0

    def __post_init__(self):
        if self.kind not in ("linear", "rbf", "poly", "sigmoid"):
            raise ValueError(f"unknown kernel {self.kind!r}")
        if self.gamma <= 0 and self.kind != "linear":
            raise ValueError("gamma must be positive")

    def __call__(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Gram block K[i, j] = k(A[i], B[j])."""
        A = np.atleast_2d(np.asarray(A, dtype=float))
        B = np.atleast_2d(np.asarray(B, dtype=float))
        dot = A @ B.T
        if self.kind == "linear":
            return dot
        if self.kind == "poly":
            return (self.gamma * dot + self.coef0) ** self.degree
        if self.kind == "sigmoid":
            return np.tanh(self.gamma * dot + self.coef0)
        sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * dot
        return np.exp(-self.gamma * np.maximum(sq, 0.0))

    def diag(self, A: np.ndarray) -> np.ndarray:
        A = np.atleast_2d(np.asarray(A, dtype=float))
        if self.kind == "rbf":
            return np.ones(len(A))
        sq = (A * A).sum(1)
        if self.kind == "linear":
            return sq
        if self.kind == "poly":
            return (self.gamma * sq + self.coef0) ** self.degree
        return np.tanh(self.gamma * sq + self.coef0)


class QMatrix:
    """Rows of Q[s, t] = y[s] * y[t] * K(x[s mod l], x[t mod l]).

    ``X`` holds the l distinct training points; ``index`` maps each of the n
    optimisation variables to a point (n = 2l for SVR, where every point owns
    an alpha and an alpha*). ``cache_rows`` bounds memory.
    """

    def __init__(self, kernel: Kernel, X: np.ndarray, y: np.ndarray,
                 index: np.ndarray | None = None, cache_rows: int = 256):
        self.kernel = kernel
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.index = np.arange(len(self.X)) if index is None else np.asarray(index)
        if len(self.index) != len(self.y):
            raise ValueError("y and index must have the same length")
        self.cache_rows = max(2, int(cache_rows))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.diag = kernel.diag(self.X)[self.index]  # y_s^2 = 1

    def __len__(self) -> int:
        return len(self.y)

    def row(self, s: int) -> np.ndarray:
        r = self._cache.get(s)
        if r is not None:
            self.hits += 1
            self._cache.move_to_end(s)
            return r
        self.misses += 1
        k = self.kernel(self.X[self.index[s]][None, :], self.X)[0][self.index]
        r = self.y[s] * self.y * k
        self._cache[s] = r
        if len(self._cache) > self.cache_rows:
            self._cache.popitem(last=False)
        return r

    def dense(self) -> np.ndarray:
        """Full matrix, for tests and oracles only."""
        K = self.kernel(self.X, self.X)[np.ix_(self.index, self.index)]
        return self.y[:, None] * self.y[None, :] * K
