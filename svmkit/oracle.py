"""An independent dense QP solver used to check SMO.

It shares no code with ``smo.py``: accelerated projected gradient (FISTA)
on the full matrix, where each projection onto
{ l <= a <= u, y^T a = delta } is computed exactly by bisection on the
equality multiplier. Slow (O(n^2) per step) but simple enough to trust.
"""
from __future__ import annotations

import numpy as np


def project(v, y, C, delta, iters: int = 80):
    """Euclidean projection onto the box intersected with y^T a = delta."""
    def a_of(lam):
        return np.clip(v - lam * y, 0.0, C)

    lo, hi = -1.0, 1.0
    while y @ a_of(lo) < delta:      # y^T a(lam) is nonincreasing in lam
        lo *= 2.0
    while y @ a_of(hi) > delta:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if y @ a_of(mid) > delta:
            lo = mid
        else:
            hi = mid
    return a_of(0.5 * (lo + hi))


def solve_dense(Q, p, y, C, delta=0.0, iters: int = 20000, tol: float = 1e-12):
    Q = np.asarray(Q, dtype=float)
    n = len(p)
    C = np.broadcast_to(np.asarray(C, dtype=float), (n,))
    L = max(np.linalg.eigvalsh(Q)[-1], 1e-12)
    a = project(np.zeros(n), y, C, delta)
    z, t = a.copy(), 1.0
    f = lambda x: 0.5 * x @ Q @ x + p @ x
    for _ in range(iters):
        a_new = project(z - (Q @ z + p) / L, y, C, delta)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = a_new + ((t - 1) / t_new) * (a_new - a)
        if np.linalg.norm(a_new - a) < tol:
            a = a_new
            break
        a, t = a_new, t_new
    return a, f(a)
