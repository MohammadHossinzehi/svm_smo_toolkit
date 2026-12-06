"""Sequential Minimal Optimization for the generic SVM dual.

Every SVM in this package reduces to one quadratic programme:

    minimise    f(a) = 1/2 a^T Q a + p^T a
    subject to  y^T a = delta,   0 <= a_t <= C_t,   y_t in {+1, -1}

SMO solves it by repeatedly optimising two variables analytically while the
others stay fixed (two is the smallest set that can move without breaking
the equality constraint). The pair is chosen with the second order working
set selection (WSS2) of Fan, Chen and Lin (JMLR 2005): i is the maximal
violator, j is the partner that maximises the guaranteed decrease of f.
The analytic two variable update and the bias rule follow libsvm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kernels import QMatrix

TAU = 1e-12


@dataclass
class SMOResult:
    alpha: np.ndarray
    rho: float
    objective: float
    iterations: int
    gap: float
    converged: bool
    gradient: np.ndarray = field(repr=False)


def _up(a, y, C):
    return ((y > 0) & (a < C)) | ((y < 0) & (a > 0))


def _low(a, y, C):
    return ((y > 0) & (a > 0)) | ((y < 0) & (a < C))


def select_working_set(Q: QMatrix, G, a, y, C):
    """WSS2. Returns (i, j, gap); i == -1 when no violating pair is left."""
    up = _up(a, y, C)
    low = _low(a, y, C)
    yG = y * G
    if not up.any() or not low.any():
        return -1, -1, 0.0
    score_up = np.where(up, -yG, -np.inf)
    i = int(np.argmax(score_up))
    gmax = score_up[i]
    gmax2 = np.max(np.where(low, yG, -np.inf))
    gap = gmax + gmax2
    Qi = Q.row(i)
    b = gmax + yG                                   # > 0 means (i, t) violates
    quad = Q.diag[i] + Q.diag - 2.0 * y[i] * y * Qi
    quad = np.where(quad > 0, quad, TAU)
    cand = low & (b > 0)
    if not cand.any():
        return -1, -1, gap
    gain = np.where(cand, -(b * b) / quad, np.inf)
    j = int(np.argmin(gain))
    return i, j, gap


def two_variable_update(a, i, j, y, C, G, Qi, Qj, Qii, Qjj):
    """Analytic minimiser of f along the feasible segment for (a_i, a_j)."""
    Ci, Cj = C[i], C[j]
    ai, aj = a[i], a[j]
    if y[i] != y[j]:
        quad = Qii + Qjj + 2.0 * Qi[j]
        quad = quad if quad > 0 else TAU
        delta = (-G[i] - G[j]) / quad
        diff = ai - aj
        ai += delta
        aj += delta
        if diff > 0:
            if aj < 0:
                aj, ai = 0.0, diff
        elif ai < 0:
            ai, aj = 0.0, -diff
        if diff > Ci - Cj:
            if ai > Ci:
                ai, aj = Ci, Ci - diff
        elif aj > Cj:
            aj, ai = Cj, Cj + diff
    else:
        quad = Qii + Qjj - 2.0 * Qi[j]
        quad = quad if quad > 0 else TAU
        delta = (G[i] - G[j]) / quad
        total = ai + aj
        ai -= delta
        aj += delta
        if total > Ci:
            if ai > Ci:
                ai, aj = Ci, total - Ci
        elif aj < 0:
            aj, ai = 0.0, total
        if total > Cj:
            if aj > Cj:
                aj, ai = Cj, total - Cj
        elif ai < 0:
            ai, aj = 0.0, total
    return ai, aj


def compute_rho(G, a, y, C):
    """Bias from KKT: average y_t G_t over free variables, else interval midpoint."""
    yG = y * G
    at_upper = a >= C
    at_lower = a <= 0
    free = ~at_upper & ~at_lower
    if free.any():
        return float(yG[free].mean())
    ub_mask = (at_upper & (y < 0)) | (at_lower & (y > 0))
    lb_mask = (at_upper & (y > 0)) | (at_lower & (y < 0))
    ub = yG[ub_mask].min() if ub_mask.any() else np.inf
    lb = yG[lb_mask].max() if lb_mask.any() else -np.inf
    if np.isinf(ub) or np.isinf(lb):
        return float(ub if np.isfinite(ub) else lb if np.isfinite(lb) else 0.0)
    return float((ub + lb) / 2.0)


def solve(Q: QMatrix, p, y, C, alpha0=None, eps: float = 1e-3,
          max_iter: int | None = None) -> SMOResult:
    """Run SMO until the maximal KKT violation drops below ``eps``.

    ``alpha0`` must be feasible; it fixes delta = y^T alpha0.
    """
    n = len(Q)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    C = np.broadcast_to(np.asarray(C, dtype=float), (n,)).copy()
    a = np.zeros(n) if alpha0 is None else np.asarray(alpha0, dtype=float).copy()
    if np.any(a < -1e-12) or np.any(a > C + 1e-12):
        raise ValueError("initial alpha is not inside the box")
    if max_iter is None:
        max_iter = max(10_000_000 // max(n, 1), 100 * n, 1000)

    G = p.copy()
    for t in np.flatnonzero(a):
        G += a[t] * Q.row(t)

    it, gap, converged = 0, np.inf, False
    while it < max_iter:
        i, j, gap = select_working_set(Q, G, a, y, C)
        if i < 0 or gap < eps:
            converged = True
            break
        Qi, Qj = Q.row(i), Q.row(j)
        old_i, old_j = a[i], a[j]
        a[i], a[j] = two_variable_update(a, i, j, y, C, G, Qi, Qj, Q.diag[i], Q.diag[j])
        G += Qi * (a[i] - old_i) + Qj * (a[j] - old_j)
        it += 1

    obj = float(0.5 * a @ (G - p) + p @ a)   # since G - p = Q a
    return SMOResult(a, compute_rho(G, a, y, C), obj, it, float(gap), converged, G)
