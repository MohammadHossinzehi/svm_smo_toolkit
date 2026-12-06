import numpy as np
import pytest

from svmkit import SVC, SVR, Kernel, OneClassSVM, QMatrix, solve
from svmkit.datasets import blobs, cross_val_score, grid_search, noisy_sine, two_moons
from svmkit.oracle import project, solve_dense
from svmkit.probability import _nll, pairwise_coupling, platt_fit, platt_predict
from svmkit.smo import compute_rho


def random_problem(rng, n, kind="rbf"):
    X = rng.normal(size=(n, 3))
    y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    y[0], y[1] = 1.0, -1.0
    return X, y, Kernel(kind, gamma=float(rng.uniform(0.2, 2.0)), degree=2, coef0=1.0)


def kkt_violation(G, a, y, C):
    up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))
    low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))
    return np.max(-y[up] * G[up]) + np.max(y[low] * G[low])


# ---------------------------------------------------------------- kernels

@pytest.mark.parametrize("kind", ["linear", "rbf", "poly", "sigmoid"])
def test_kernel_diag_matches_gram(kind):
    X = np.random.default_rng(1).normal(size=(7, 4))
    k = Kernel(kind, gamma=0.3, degree=3, coef0=0.5)
    np.testing.assert_allclose(np.diag(k(X, X)), k.diag(X), atol=1e-12)


def test_rbf_gram_is_positive_semidefinite():
    X = np.random.default_rng(2).normal(size=(30, 3))
    assert np.linalg.eigvalsh(Kernel("rbf", 0.7)(X, X)).min() > -1e-10


def test_qmatrix_rows_and_lru_cache():
    rng = np.random.default_rng(3)
    X, y, k = random_problem(rng, 12)
    Q = QMatrix(k, X, y, cache_rows=3)
    D = Q.dense()
    for s in [0, 1, 2, 0, 5, 1, 7, 7]:
        np.testing.assert_allclose(Q.row(s), D[s], atol=1e-12)
    assert len(Q._cache) == 3
    assert Q.hits == 2 and Q.misses == 6   # 0 hit after 1,2 ; 7 hit once
    np.testing.assert_allclose(Q.diag, np.diag(D), atol=1e-12)


def test_qmatrix_index_map_for_svr_layout():
    X = np.random.default_rng(4).normal(size=(5, 2))
    k = Kernel("rbf", 1.0)
    y2 = np.r_[np.ones(5), -np.ones(5)]
    Q = QMatrix(k, X, y2, index=np.r_[np.arange(5), np.arange(5)])
    K = k(X, X)
    np.testing.assert_allclose(Q.dense(), np.block([[K, -K], [-K, K]]), atol=1e-12)


# ---------------------------------------------------------------- oracle

def test_projection_is_feasible_and_optimal():
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = 8
        v = rng.normal(scale=3, size=n)
        y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        C = 2.0
        a = project(v, y, C, 0.0)
        assert np.all(a >= -1e-12) and np.all(a <= C + 1e-12)
        assert abs(y @ a) < 1e-9
        # projection optimality: no random feasible point is closer to v
        for _ in range(50):
            b = project(rng.normal(scale=3, size=n), y, C, 0.0)
            assert np.linalg.norm(v - a) <= np.linalg.norm(v - b) + 1e-9


# ---------------------------------------------------------------- SMO core

@pytest.mark.parametrize("kind", ["linear", "rbf", "poly"])
@pytest.mark.parametrize("C", [0.05, 1.0, 20.0])
def test_smo_matches_independent_qp_oracle(kind, C):
    rng = np.random.default_rng([len(kind), int(C * 100)])
    for _ in range(6):
        n = int(rng.integers(5, 22))
        X, y, k = random_problem(rng, n, kind)
        Q = QMatrix(k, X, y)
        res = solve(Q, -np.ones(n), y, C, eps=1e-9)
        assert res.converged
        _, f_or = solve_dense(Q.dense(), -np.ones(n), y, C)
        assert res.objective == pytest.approx(f_or, rel=1e-7, abs=1e-9)
        # feasibility and KKT
        assert abs(y @ res.alpha) < 1e-9
        assert np.all(res.alpha >= 0) and np.all(res.alpha <= C)
        assert kkt_violation(res.gradient, res.alpha, y, C) < 1e-8


def test_gradient_is_maintained_incrementally():
    rng = np.random.default_rng(6)
    X, y, k = random_problem(rng, 25)
    Q = QMatrix(k, X, y, cache_rows=4)        # tiny cache forces recomputation
    res = solve(Q, -np.ones(25), y, 3.0, eps=1e-6)
    np.testing.assert_allclose(res.gradient, Q.dense() @ res.alpha - 1, atol=1e-9)


def test_unequal_upper_bounds_match_oracle():
    rng = np.random.default_rng(7)
    X, y, k = random_problem(rng, 15)
    C = np.where(y > 0, 5.0, 0.5)
    Q = QMatrix(k, X, y)
    res = solve(Q, -np.ones(15), y, C, eps=1e-9)
    _, f_or = solve_dense(Q.dense(), -np.ones(15), y, C)
    assert res.objective == pytest.approx(f_or, rel=1e-7)


def test_two_point_hard_margin_closed_form():
    # Two points, linear kernel, large C: w = 2 (x+ - x-) / ||x+ - x-||^2
    x_pos, x_neg = np.array([2.0, 1.0]), np.array([-1.0, -3.0])
    model = SVC(C=1e6, kernel="linear").fit(np.array([x_pos, x_neg]), np.array([0, 1]))  # class 0 -> +1
    m = model.machines_[0, 1]
    w = m.dual_coef_ @ m.sv_
    d = x_pos - x_neg
    np.testing.assert_allclose(w, 2 * d / (d @ d), atol=1e-9)
    np.testing.assert_allclose(m.decision_function(np.array([x_pos, x_neg])), [1, -1], atol=1e-9)


def test_rho_midpoint_when_no_free_variables():
    G = np.array([-1.0, -3.0, 2.0, 0.5])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    a = np.array([0.0, 1.0, 0.0, 1.0])
    # lower bound y=+1 -> ub; upper y=+1 -> lb; lower y=-1 -> lb; upper y=-1 -> ub
    ub = min(-1.0, -0.5)
    lb = max(-3.0, -2.0)
    assert compute_rho(G, a, y, 1.0) == pytest.approx((ub + lb) / 2)


def test_rejects_infeasible_start():
    X, y, k = random_problem(np.random.default_rng(8), 4)
    with pytest.raises(ValueError):
        solve(QMatrix(k, X, y), -np.ones(4), y, 1.0, alpha0=np.full(4, 2.0))


# ---------------------------------------------------------------- SVC

def test_linear_separable_margin_and_support_vectors():
    rng = np.random.default_rng(9)
    X = np.r_[rng.normal(size=(30, 2)) + [3, 3], rng.normal(size=(30, 2)) - [3, 3]]
    y = np.r_[np.ones(30, int), np.zeros(30, int)]
    model = SVC(C=1e4, kernel="linear", eps=1e-6).fit(X, y)
    m = model.machines_[0, 1]
    margins = (np.where(y == 0, 1, -1)) * m.decision_function(X)
    assert margins.min() == pytest.approx(1.0, abs=1e-4)          # functional margin
    assert np.all(np.abs(margins[m.support_] - 1) < 1e-4)         # SVs sit on the margin
    assert model.score(X, y) == 1.0


def test_rbf_two_moons_generalises():
    X, y = two_moons(300, noise=0.15, seed=1)
    Xt, yt = two_moons(300, noise=0.15, seed=2)
    model = SVC(C=10, gamma=2.0).fit(X, y)
    assert model.score(Xt, yt) > 0.95
    assert model.n_support_ < 100        # sparse solution


def test_class_weight_shifts_boundary():
    rng = np.random.default_rng(10)
    X = np.r_[rng.normal(size=(40, 1)) - 0.7, rng.normal(size=(40, 1)) + 0.7]
    y = np.r_[np.zeros(40, int), np.ones(40, int)]
    plain = SVC(C=1, kernel="linear").fit(X, y)
    heavy = SVC(C=1, kernel="linear", class_weight={1: 20.0}).fit(X, y)
    recall = lambda m: np.mean(m.predict(X[y == 1]) == 1)
    assert recall(heavy) > recall(plain)


def test_multiclass_one_vs_one():
    X, y = blobs(150, centers=4, seed=3)
    model = SVC(C=1, gamma=0.5).fit(X, y)
    assert len(model.machines_) == 6
    assert model.score(X, y) > 0.95
    assert model.decision_function(X).shape == (150, 6)


def test_string_labels_round_trip():
    X, y = blobs(60, centers=3, seed=4)
    names = np.array(["cat", "dog", "emu"])[y]
    model = SVC(C=1, gamma=0.5).fit(X, names)
    assert set(model.predict(X)) <= {"cat", "dog", "emu"}
    assert model.score(X, names) > 0.9


def test_single_class_rejected():
    with pytest.raises(ValueError):
        SVC().fit(np.zeros((3, 2)), [1, 1, 1])


# ---------------------------------------------------------------- probabilities

def test_platt_fit_is_a_minimum():
    rng = np.random.default_rng(11)
    f = np.r_[rng.normal(1, 1, 80), rng.normal(-1, 1, 80)]
    lab = np.r_[np.ones(80), -np.ones(80)]
    A, B = platt_fit(f, lab)
    from svmkit.probability import platt_targets
    t = platt_targets(lab)
    best = _nll(A, B, f, t)
    for dA in np.linspace(-0.3, 0.3, 13):
        for dB in np.linspace(-0.3, 0.3, 13):
            assert best <= _nll(A + dA, B + dB, f, t) + 1e-9
    assert A < 0          # larger margins -> more likely positive
    p = platt_predict(np.array([3.0, -3.0]), A, B)
    assert p[0] > 0.9 and p[1] < 0.1


def test_platt_handles_separable_data_without_blowing_up():
    f = np.r_[np.linspace(1, 5, 20), np.linspace(-5, -1, 20)]
    lab = np.r_[np.ones(20), -np.ones(20)]
    A, B = platt_fit(f, lab)
    assert np.isfinite(A) and np.isfinite(B) and abs(A) < 50


def test_pairwise_coupling_matches_kkt_linear_system():
    rng = np.random.default_rng(12)
    for k in (3, 4, 6):
        r = rng.uniform(0.05, 0.95, (k, k))
        r = np.triu(r, 1)
        r = r + (1 - r.T) * np.tril(np.ones((k, k)), -1)
        np.fill_diagonal(r, 0)
        p = pairwise_coupling(r, max_iter=10_000)
        # oracle: min p^T Q p s.t. e^T p = 1 via the KKT system
        Q = -r.T * r
        np.fill_diagonal(Q, 0)
        off = r.T ** 2
        np.fill_diagonal(off, 0)
        np.fill_diagonal(Q, off.sum(1))
        M = np.block([[Q, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
        exact = np.linalg.solve(M, np.r_[np.zeros(k), 1.0])[:k]
        np.testing.assert_allclose(p, exact, atol=5e-3)
        assert p.sum() == pytest.approx(1.0)


def test_pairwise_coupling_recovers_consistent_probabilities():
    true = np.array([0.5, 0.3, 0.2])
    r = true[:, None] / (true[:, None] + true[None, :])
    np.fill_diagonal(r, 0)
    np.testing.assert_allclose(pairwise_coupling(r), true, atol=1e-3)


def test_predict_proba_multiclass():
    X, y = blobs(120, centers=3, seed=5)
    model = SVC(C=1, gamma=0.5, probability=True).fit(X, y)
    P = model.predict_proba(X)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-9)
    assert np.mean(model.classes_[P.argmax(1)] == y) > 0.9


def test_predict_proba_binary():
    X, y = two_moons(120, noise=0.2, seed=6)
    model = SVC(C=5, gamma=2, probability=True).fit(X, y)
    P = model.predict_proba(X)
    assert np.all((P >= 0) & (P <= 1))
    np.testing.assert_allclose(P.sum(1), 1.0)
    assert np.mean(P.argmax(1) == y) > 0.9


# ---------------------------------------------------------------- SVR

def test_svr_dual_matches_oracle():
    rng = np.random.default_rng(13)
    n = 10
    X = rng.normal(size=(n, 2))
    z = rng.normal(size=n)
    model = SVR(C=2.0, epsilon=0.2, gamma=0.8, eps=1e-9).fit(X, z)
    y2 = np.r_[np.ones(n), -np.ones(n)]
    Q = QMatrix(Kernel("rbf", 0.8), X, y2, index=np.r_[np.arange(n), np.arange(n)])
    p = np.r_[0.2 - z, 0.2 + z]
    _, f_or = solve_dense(Q.dense(), p, y2, 2.0)
    assert model.result.objective == pytest.approx(f_or, rel=1e-7)


def test_svr_epsilon_tube():
    X, z = noisy_sine(150, noise=0.05, seed=14)
    model = SVR(C=10, epsilon=0.1, gamma=1.0, eps=1e-6).fit(X, z)
    resid = z - model.predict(X)
    coef = np.zeros(len(z))
    coef[model.support_] = model.dual_coef_
    inside = np.abs(resid) < 0.1 - 1e-4
    assert np.all(coef[inside] == 0)               # strictly inside tube -> not an SV
    assert model.score(X, z) > 0.97


def test_svr_linear_recovers_slope():
    x = np.linspace(-2, 2, 40)[:, None]
    z = 3.0 * x[:, 0] - 1.0
    model = SVR(C=100, epsilon=0.01, kernel="linear", eps=1e-8).fit(x, z)
    w = model.dual_coef_ @ model.sv_
    assert w[0] == pytest.approx(3.0, abs=0.02)
    assert -model.rho_ == pytest.approx(-1.0, abs=0.02)


# ---------------------------------------------------------------- one-class

@pytest.mark.parametrize("nu", [0.05, 0.2, 0.5])
def test_one_class_nu_property(nu):
    X = np.random.default_rng(15).normal(size=(200, 2))
    model = OneClassSVM(nu=nu, gamma=0.5, eps=1e-6).fit(X)
    outliers = np.mean(model.decision_function(X) < -1e-6)
    sv_frac = len(model.support_) / len(X)
    assert outliers <= nu + 1e-9 <= sv_frac + 2e-9
    assert model.dual_coef_.sum() == pytest.approx(nu * len(X))


def test_one_class_flags_far_points():
    X = np.random.default_rng(16).normal(size=(150, 2))
    model = OneClassSVM(nu=0.1, gamma=0.5).fit(X)
    assert model.predict(np.array([[0.0, 0.0]]))[0] == 1
    assert model.predict(np.array([[6.0, 6.0]]))[0] == -1


def test_one_class_matches_oracle():
    X = np.random.default_rng(17).normal(size=(12, 2))
    model = OneClassSVM(nu=0.3, gamma=0.7, eps=1e-9).fit(X)
    Q = QMatrix(Kernel("rbf", 0.7), X, np.ones(12)).dense()
    _, f_or = solve_dense(Q, np.zeros(12), np.ones(12), 1.0, delta=0.3 * 12)
    assert model.result.objective == pytest.approx(f_or, rel=1e-7, abs=1e-10)


# ---------------------------------------------------------------- selection + CLI

def test_grid_search_prefers_nonlinear_gamma_on_moons():
    X, y = two_moons(160, noise=0.15, seed=18)
    best, score, results = grid_search(lambda C, gamma: SVC(C=C, gamma=gamma),
                                       {"C": [1, 10], "gamma": [0.01, 2.0]}, X, y, k=4)
    assert best["gamma"] == 2.0 and score > 0.9 and len(results) == 4


def test_cross_val_score_shape():
    X, y = blobs(60, seed=19)
    s = cross_val_score(lambda: SVC(C=1, gamma=0.5), X, y, k=3)
    assert s.shape == (3,) and np.all(s > 0.8)


def test_cli_verify_and_train(tmp_path, capsys):
    from svmkit.cli import main
    assert main(["verify", "--trials", "3"]) == 0
    X, y = blobs(60, seed=20)
    path = tmp_path / "d.csv"
    path.write_text("a,b,label\n" + "\n".join(f"{a},{b},c{c}" for (a, b), c in zip(X, y)))
    assert main(["train", str(path), "--C", "1", "--gamma", "0.5", "--cv", "3"]) == 0
    out = capsys.readouterr().out
    assert "3-fold accuracy" in out and "3 machines" in out
