"""Turning SVM margins into calibrated probabilities.

* ``platt_fit`` fits P(y=1|f) = 1 / (1 + exp(A f + B)) by the numerically
  safe Newton method with backtracking of Lin, Lin and Weng (2007), using
  Platt's smoothed targets so a separable training set does not drive A to
  infinity.
* ``pairwise_coupling`` combines the k(k-1)/2 pairwise probabilities of a
  one-vs-one model into a single distribution (Wu, Lin and Weng 2004,
  method 2): minimise p^T Q p subject to sum(p) = 1.
"""
from __future__ import annotations

import numpy as np


def _nll(A, B, f, t):
    z = A * f + B
    # NLL = log(1 + e^z) - (1 - t) z, written stably for either sign of z
    za = np.abs(z)
    return float(np.sum(np.where(z >= 0, t * z, (t - 1) * z) + np.log1p(np.exp(-za))))


def platt_targets(labels):
    labels = np.asarray(labels)
    n_pos = int(np.sum(labels > 0))
    n_neg = len(labels) - n_pos
    hi = (n_pos + 1.0) / (n_pos + 2.0)
    lo = 1.0 / (n_neg + 2.0)
    return np.where(labels > 0, hi, lo)


def platt_fit(decision, labels, max_iter: int = 100, min_step: float = 1e-10,
              sigma: float = 1e-12, eps: float = 1e-5):
    """Return (A, B). ``labels`` are +1 / -1."""
    f = np.asarray(decision, dtype=float)
    labels = np.asarray(labels)
    t = platt_targets(labels)
    n_pos = int(np.sum(labels > 0))
    n_neg = len(labels) - n_pos
    A, B = 0.0, np.log((n_neg + 1.0) / (n_pos + 1.0))
    fval = _nll(A, B, f, t)
    for _ in range(max_iter):
        z = A * f + B
        p = np.exp(-np.logaddexp(0.0, z))      # 1 / (1 + e^z), overflow free
        q = 1.0 - p
        d2 = p * q
        h11 = sigma + np.sum(f * f * d2)
        h22 = sigma + np.sum(d2)
        h21 = np.sum(f * d2)
        d1 = t - p
        g1 = np.sum(f * d1)
        g2 = np.sum(d1)
        if abs(g1) < eps and abs(g2) < eps:
            break
        det = h11 * h22 - h21 * h21
        dA = -(h22 * g1 - h21 * g2) / det
        dB = -(-h21 * g1 + h11 * g2) / det
        gd = g1 * dA + g2 * dB
        step = 1.0
        while step >= min_step:
            nA, nB = A + step * dA, B + step * dB
            nf = _nll(nA, nB, f, t)
            if nf < fval + 1e-4 * step * gd:
                A, B, fval = nA, nB, nf
                break
            step /= 2.0
        else:
            break  # line search failed; current point is as good as it gets
    return A, B


def platt_predict(decision, A, B):
    z = A * np.asarray(decision, dtype=float) + B
    return np.exp(-np.logaddexp(0.0, z))


def pairwise_coupling(r, max_iter: int | None = None):
    """r[i, j] = P(class i | class i or j). Returns the coupled distribution."""
    r = np.clip(np.asarray(r, dtype=float), 1e-7, 1 - 1e-7)
    k = len(r)
    Q = -r.T * r
    np.fill_diagonal(Q, 0.0)
    off = r.T ** 2
    np.fill_diagonal(off, 0.0)
    np.fill_diagonal(Q, off.sum(axis=1))   # Q[t,t] = sum_{j != t} r[j,t]^2
    p = np.full(k, 1.0 / k)
    eps = 0.005 / k
    for _ in range(max_iter or max(100, k)):
        Qp = Q @ p
        pQp = p @ Qp
        if np.max(np.abs(Qp - pQp)) < eps:
            break
        for t in range(k):
            diff = (-Qp[t] + pQp) / Q[t, t]
            p[t] += diff
            pQp = (pQp + diff * (diff * Q[t, t] + 2 * Qp[t])) / (1 + diff) ** 2
            Qp = (Qp + diff * Q[t]) / (1 + diff)
            p /= 1 + diff
    return p
