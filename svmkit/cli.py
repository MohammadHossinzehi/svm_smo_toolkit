"""Command line interface.

    python -m svmkit demo                      # ASCII decision boundary on two moons
    python -m svmkit train data.csv --C 10 --gamma 2 --cv 5
    python -m svmkit grid  data.csv --C 0.1 1 10 --gamma 0.1 1 10
    python -m svmkit verify                    # SMO vs independent QP oracle

CSV files: numeric feature columns, label in the last column, optional header.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .datasets import cross_val_score, grid_search, two_moons
from .kernels import QMatrix, Kernel
from .models import SVC
from .oracle import solve_dense
from .smo import solve


def load_csv(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = [c.strip() for c in line.strip().split(",")]
            if not line.strip():
                continue
            try:
                rows.append([float(c) for c in parts[:-1]] + [parts[-1]])
            except ValueError:
                if rows:
                    raise
    X = np.array([r[:-1] for r in rows], dtype=float)
    labels = np.array([r[-1] for r in rows])
    return X, labels


def ascii_boundary(model, X, y, width=64, height=24):
    lo, hi = X.min(0) - 0.3, X.max(0) + 0.3
    xs = np.linspace(lo[0], hi[0], width)
    ys = np.linspace(hi[1], lo[1], height)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.c_[gx.ravel(), gy.ravel()]
    pred = model.predict(grid).reshape(height, width)
    canvas = np.where(pred == model.classes_[0], ".", " ").astype("<U1")
    sv_cells = set()
    for m in model.machines_.values():
        for p in m.sv_:
            sv_cells.add((int(round((hi[1] - p[1]) / (hi[1] - lo[1]) * (height - 1))),
                          int(round((p[0] - lo[0]) / (hi[0] - lo[0]) * (width - 1)))))
    for p, label in zip(X, y):
        r = int(round((hi[1] - p[1]) / (hi[1] - lo[1]) * (height - 1)))
        c = int(round((p[0] - lo[0]) / (hi[0] - lo[0]) * (width - 1)))
        mark = "o" if label == model.classes_[0] else "x"
        canvas[r, c] = mark.upper() if (r, c) in sv_cells else mark
    return "\n".join("".join(row) for row in canvas)


def cmd_demo(args):
    X, y = two_moons(160, noise=0.15, seed=args.seed)
    t = time.perf_counter()
    model = SVC(C=args.C, gamma=args.gamma).fit(X, y)
    dt = time.perf_counter() - t
    print(ascii_boundary(model, X, y))
    m = next(iter(model.machines_.values()))
    print(f"\nRBF C-SVC on two moons: train acc {model.score(X, y):.3f}, "
          f"{model.n_support_} support vectors (capitals), "
          f"{m.result.iterations} SMO steps, {dt * 1000:.0f} ms")
    print("'.' = region predicted as class 0, blank = class 1")


def cmd_train(args):
    X, y = load_csv(args.csv)
    make = lambda: SVC(C=args.C, kernel=args.kernel, gamma=args.gamma, degree=args.degree)
    scores = cross_val_score(make, X, y, k=args.cv, seed=args.seed)
    print(f"{args.cv}-fold accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
    model = make().fit(X, y)
    print(f"full fit: {len(model.classes_)} classes, {len(model.machines_)} machines, "
          f"{model.n_support_} support vectors, train acc {model.score(X, y):.4f}")


def cmd_grid(args):
    X, y = load_csv(args.csv)
    best, score, results = grid_search(
        lambda C, gamma: SVC(C=C, gamma=gamma, kernel=args.kernel),
        {"C": args.C, "gamma": args.gamma}, X, y, k=args.cv, seed=args.seed)
    for params, s in results:
        flag = "  <- best" if params == best else ""
        print(f"C={params['C']:<8g} gamma={params['gamma']:<8g} acc={s:.4f}{flag}")


def cmd_verify(args):
    rng = np.random.default_rng(args.seed)
    worst = 0.0
    for trial in range(args.trials):
        n = int(rng.integers(6, 25))
        X = rng.normal(size=(n, 2))
        y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        y[0], y[1] = 1.0, -1.0
        C = float(rng.choice([0.1, 1.0, 10.0]))
        Q = QMatrix(Kernel("rbf", float(rng.uniform(0.2, 3))), X, y)
        smo = solve(Q, -np.ones(n), y, C, eps=1e-8)
        _, f_or = solve_dense(Q.dense(), -np.ones(n), y, C)
        rel = abs(smo.objective - f_or) / max(1.0, abs(f_or))
        worst = max(worst, rel)
        print(f"trial {trial:2d}: n={n:2d} C={C:<5g} smo={smo.objective:+.8f} "
              f"oracle={f_or:+.8f} rel.diff={rel:.1e}")
    print(f"worst relative objective gap: {worst:.2e}")
    return 0 if worst < 1e-6 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="svmkit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--C", type=float, default=10.0)
    d.add_argument("--gamma", type=float, default=2.0)
    d.add_argument("--seed", type=int, default=0)
    for name in ("train", "grid"):
        s = sub.add_parser(name)
        s.add_argument("csv")
        s.add_argument("--kernel", default="rbf")
        s.add_argument("--cv", type=int, default=5)
        s.add_argument("--seed", type=int, default=0)
        if name == "train":
            s.add_argument("--C", type=float, default=1.0)
            s.add_argument("--gamma", type=float, default=1.0)
            s.add_argument("--degree", type=int, default=3)
        else:
            s.add_argument("--C", type=float, nargs="+", default=[0.1, 1, 10, 100])
            s.add_argument("--gamma", type=float, nargs="+", default=[0.01, 0.1, 1, 10])
    v = sub.add_parser("verify")
    v.add_argument("--trials", type=int, default=10)
    v.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    return {"demo": cmd_demo, "train": cmd_train, "grid": cmd_grid,
            "verify": cmd_verify}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
