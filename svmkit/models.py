"""User facing estimators: C-SVC (binary and one-vs-one), epsilon-SVR and
one-class nu-SVM. All three are thin reductions onto ``smo.solve``."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .kernels import Kernel, QMatrix
from .probability import pairwise_coupling, platt_fit, platt_predict
from .smo import solve


def _kernel(kernel, gamma, degree, coef0, n_features):
    if isinstance(kernel, Kernel):
        return kernel
    g = (1.0 / n_features) if gamma == "auto" or gamma is None else float(gamma)
    return Kernel(kernel, g, degree, coef0)


class _BinarySVC:
    """One C-SVC between labels +1 and -1, stored as support vectors only."""

    def __init__(self, kernel: Kernel, C_pos, C_neg, eps, cache_rows):
        self.kernel, self.C_pos, self.C_neg = kernel, C_pos, C_neg
        self.eps, self.cache_rows = eps, cache_rows

    def fit(self, X, y):
        y = np.where(np.asarray(y) > 0, 1.0, -1.0)
        Q = QMatrix(self.kernel, X, y, cache_rows=self.cache_rows)
        C = np.where(y > 0, self.C_pos, self.C_neg)
        res = solve(Q, -np.ones(len(y)), y, C, eps=self.eps)
        sv = res.alpha > 0
        self.result = res
        self.support_ = np.flatnonzero(sv)
        self.sv_ = np.asarray(X, dtype=float)[sv]
        self.dual_coef_ = (res.alpha * y)[sv]
        self.rho_ = res.rho
        self.cache_stats_ = (Q.hits, Q.misses)
        return self

    def decision_function(self, X):
        if len(self.sv_) == 0:
            return np.full(len(X), -self.rho_)
        return self.kernel(X, self.sv_) @ self.dual_coef_ - self.rho_


class SVC:
    """C-support vector classification.

    Multiclass problems are split one-vs-one (k(k-1)/2 binary machines, each
    trained only on its two classes) and predicted by majority vote, as in
    libsvm. ``probability=True`` additionally fits a Platt sigmoid per pair
    on cross validated decision values and couples them into class
    probabilities.
    """

    def __init__(self, C=1.0, kernel="rbf", gamma="auto", degree=3, coef0=0.0,
                 class_weight=None, probability=False, eps=1e-3, cache_rows=256,
                 prob_folds=5, random_state=0):
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.degree, self.coef0 = degree, coef0
        self.class_weight = class_weight or {}
        self.probability, self.eps, self.cache_rows = probability, eps, cache_rows
        self.prob_folds, self.random_state = prob_folds, random_state

    def _machine(self, a, b):
        wa = self.class_weight.get(a, 1.0)
        wb = self.class_weight.get(b, 1.0)
        return _BinarySVC(self.kernel_, self.C * wa, self.C * wb, self.eps, self.cache_rows)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes")
        self.kernel_ = _kernel(self.kernel, self.gamma, self.degree, self.coef0, X.shape[1])
        rng = np.random.default_rng(self.random_state)
        self.machines_, self.platt_ = {}, {}
        for a, b in combinations(range(len(self.classes_)), 2):
            ca, cb = self.classes_[a], self.classes_[b]
            mask = (y == ca) | (y == cb)
            Xp, yp = X[mask], np.where(y[mask] == ca, 1, -1)
            self.machines_[a, b] = self._machine(ca, cb).fit(Xp, yp)
            if self.probability:
                dec = self._cv_decision(Xp, yp, ca, cb, rng)
                self.platt_[a, b] = platt_fit(dec, yp)
        return self

    def _cv_decision(self, X, y, ca, cb, rng):
        """Out of fold decision values, so the sigmoid is not fit on margins
        the machine already saw (which would be overconfident)."""
        n = len(y)
        folds = min(self.prob_folds, n)
        perm = rng.permutation(n)
        dec = np.empty(n)
        for f in range(folds):
            test = perm[f::folds]
            train = np.setdiff1d(perm, test)
            if len(np.unique(y[train])) < 2:
                dec[test] = 1.0 if y[train][0] > 0 else -1.0
                continue
            m = self._machine(ca, cb).fit(X[train], y[train])
            dec[test] = m.decision_function(X[test])
        return dec

    def decision_function(self, X):
        """Pairwise decision values, shape (n, k(k-1)/2); 1-D for binary."""
        X = np.asarray(X, dtype=float)
        cols = [m.decision_function(X) for m in self.machines_.values()]
        D = np.column_stack(cols)
        return D[:, 0] if len(self.classes_) == 2 else D

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        k = len(self.classes_)
        votes = np.zeros((len(X), k), dtype=int)
        for (a, b), m in self.machines_.items():
            d = m.decision_function(X)
            votes[d > 0, a] += 1
            votes[d <= 0, b] += 1
        return self.classes_[np.argmax(votes, axis=1)]  # ties -> lower index, like libsvm

    def predict_proba(self, X):
        if not self.probability:
            raise RuntimeError("fit with probability=True first")
        X = np.asarray(X, dtype=float)
        k = len(self.classes_)
        out = np.empty((len(X), k))
        pair = {}
        for (a, b), m in self.machines_.items():
            A, B = self.platt_[a, b]
            pair[a, b] = platt_predict(m.decision_function(X), A, B)
        for n in range(len(X)):
            r = np.zeros((k, k))
            for (a, b), pr in pair.items():
                r[a, b] = pr[n]
                r[b, a] = 1.0 - pr[n]
            out[n] = pairwise_coupling(r) if k > 2 else [r[0, 1], r[1, 0]]
        return out

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    @property
    def n_support_(self):
        return sum(len(m.support_) for m in self.machines_.values())


class SVR:
    """epsilon-support vector regression.

    The dual has 2l variables (alpha_i, alpha*_i) that share one kernel row
    per point; ``QMatrix``'s index map lets both halves reuse the same cache.
    """

    def __init__(self, C=1.0, epsilon=0.1, kernel="rbf", gamma="auto", degree=3,
                 coef0=0.0, eps=1e-3, cache_rows=256):
        self.C, self.epsilon, self.kernel, self.gamma = C, epsilon, kernel, gamma
        self.degree, self.coef0, self.eps, self.cache_rows = degree, coef0, eps, cache_rows

    def fit(self, X, z):
        X = np.asarray(X, dtype=float)
        z = np.asarray(z, dtype=float)
        n = len(z)
        self.kernel_ = _kernel(self.kernel, self.gamma, self.degree, self.coef0, X.shape[1])
        y2 = np.r_[np.ones(n), -np.ones(n)]
        index = np.r_[np.arange(n), np.arange(n)]
        Q = QMatrix(self.kernel_, X, y2, index=index, cache_rows=self.cache_rows)
        p = np.r_[self.epsilon - z, self.epsilon + z]
        res = solve(Q, p, y2, self.C, eps=self.eps)
        coef = res.alpha[:n] - res.alpha[n:]
        sv = np.abs(coef) > 0
        self.result = res
        self.support_ = np.flatnonzero(sv)
        self.sv_, self.dual_coef_, self.rho_ = X[sv], coef[sv], res.rho
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if len(self.sv_) == 0:
            return np.full(len(X), -self.rho_)
        return self.kernel_(X, self.sv_) @ self.dual_coef_ - self.rho_

    def score(self, X, z):
        """Coefficient of determination R^2."""
        z = np.asarray(z, dtype=float)
        resid = z - self.predict(X)
        return float(1 - resid @ resid / np.sum((z - z.mean()) ** 2))


class OneClassSVM:
    """Schoelkopf's nu one-class SVM for novelty detection.

    nu upper bounds the fraction of training outliers and lower bounds the
    fraction of support vectors (the nu property, checked in the tests).
    """

    def __init__(self, nu=0.1, kernel="rbf", gamma="auto", degree=3, coef0=0.0,
                 eps=1e-3, cache_rows=256):
        if not 0 < nu <= 1:
            raise ValueError("nu must be in (0, 1]")
        self.nu, self.kernel, self.gamma = nu, kernel, gamma
        self.degree, self.coef0, self.eps, self.cache_rows = degree, coef0, eps, cache_rows

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        self.kernel_ = _kernel(self.kernel, self.gamma, self.degree, self.coef0, X.shape[1])
        y = np.ones(n)
        Q = QMatrix(self.kernel_, X, y, cache_rows=self.cache_rows)
        total = self.nu * n
        a0 = np.zeros(n)
        full = int(total)
        a0[:full] = 1.0
        if full < n:
            a0[full] = total - full     # feasible start: sum(a) = nu * n
        res = solve(Q, np.zeros(n), y, 1.0, alpha0=a0, eps=self.eps)
        sv = res.alpha > 0
        self.result = res
        self.support_ = np.flatnonzero(sv)
        self.sv_, self.dual_coef_, self.rho_ = X[sv], res.alpha[sv], res.rho
        return self

    def decision_function(self, X):
        return self.kernel_(np.asarray(X, dtype=float), self.sv_) @ self.dual_coef_ - self.rho_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
