# svm_smo_toolkit

Support vector machines built from first principles in NumPy: one SMO solver with second order working set selection, reduced onto three different SVMs (C SVC, epsilon SVR and the nu one class SVM), plus Platt calibration and pairwise coupling for probabilities. Every solution is checked against an independent quadratic programming oracle that shares no code with the solver.

No scikit-learn, no libsvm bindings, no SciPy. Only NumPy.

## Why this exists

Most people who use SVMs have only ever called `SVC().fit()`. The interesting part is underneath: a box and equality constrained QP with millions of potential variables that is solved two variables at a time, with a closed form step, a clever choice of which two, and a kernel matrix that is never fully materialised. This repo implements that machinery the way libsvm does, keeps it readable, and proves it correct with tests rather than by eyeballing accuracy numbers.

## What is inside

| Module | What it does |
| --- | --- |
| `svmkit/smo.py` | Generic SMO for `min 1/2 aᵀQa + pᵀa  s.t.  yᵀa = Δ, 0 ≤ a ≤ C`. WSS2 pair selection (Fan, Chen and Lin 2005), the analytic two variable update with all four box clipping cases, incremental gradient maintenance and the KKT based bias rule. Supports per variable upper bounds. |
| `svmkit/kernels.py` | Linear, RBF, polynomial and sigmoid kernels, plus `QMatrix`: rows of `Q` computed on demand with an LRU row cache and an index map so SVR's 2l variables share l kernel rows. |
| `svmkit/models.py` | `SVC` (binary and one vs one multiclass with voting, class weights, arbitrary label types), `SVR` (epsilon insensitive regression), `OneClassSVM` (novelty detection). All three are about twenty lines of reduction each onto the same solver. |
| `svmkit/probability.py` | Platt scaling with the numerically stable Newton method plus backtracking of Lin, Lin and Weng (2007), fit on out of fold decision values; Wu, Lin and Weng (2004) pairwise coupling to turn k(k minus 1)/2 pairwise probabilities into one distribution. |
| `svmkit/oracle.py` | Independent dense solver: FISTA accelerated projected gradient, with the projection onto the box intersected with the hyperplane computed exactly by bisection on its multiplier. |
| `svmkit/datasets.py` | Seeded toy data (two moons, blobs, noisy sine), k fold cross validation and grid search. |
| `svmkit/cli.py` | `demo`, `train`, `grid` and `verify` commands. |

## Running it

Requires Python 3.9+ and NumPy.

```bash
pip install numpy pytest
python -m svmkit demo          # RBF SVC on two moons, drawn in the terminal
python -m svmkit verify        # SMO vs the independent oracle on random problems
python -m pytest               # 45 tests, about 30 seconds
```

The demo prints the decision regions; capital letters are support vectors:

```
..................oo...... X..O...oo.....o.......     X
.........ooo..oo.o...oO.   X   ...o......oo.....
..............o.o......   x  x  ......oo........   Xxx xx  X
.........oo......oo...    xx x   ..o..oooo.....   xx  x
....O......oo........      x x  X .....oo.....       xxxx

RBF C-SVC on two moons: train acc 0.994, 16 support vectors (capitals), 51 SMO steps, 8 ms
```

Train on your own CSV (numeric features, label in the last column, header optional):

```bash
python -m svmkit train data.csv --C 10 --gamma 0.5 --cv 5
python -m svmkit grid  data.csv --C 0.1 1 10 100 --gamma 0.01 0.1 1
```

As a library:

```python
from svmkit import SVC, SVR, OneClassSVM

clf = SVC(C=10, gamma=2.0, probability=True).fit(X, y)
clf.predict(X_new); clf.predict_proba(X_new)

reg = SVR(C=10, epsilon=0.1, gamma=1.0).fit(X, z)
det = OneClassSVM(nu=0.05, gamma=0.5).fit(X_normal)
det.predict(X_new)        # +1 inlier, minus 1 outlier
```

## How the solver works

1. **Pick i**: the variable that most violates the KKT conditions in the "up" direction, `argmax −yᵢ∇fᵢ` over variables that can still move up.
2. **Pick j with second order information**: among variables that can move down and form a violating pair with i, choose the one maximising `bᵢⱼ² / aᵢⱼ`, the exact decrease the analytic step would achieve. This picks far better pairs than the classic "maximal violating pair" and typically cuts iterations several fold.
3. **Analytic step**: along the line that keeps `yᵀa` fixed the objective is a 1D parabola, so the unconstrained minimiser is closed form; it is then clipped back into the box. Equal and opposite label cases differ, and the clipping has four corner cases when the two upper bounds differ (class weights, SVR).
4. **Update the gradient** with two kernel rows only: `∇f += Qᵢ Δaᵢ + Qⱼ Δaⱼ`. Rows come from an LRU cache, so memory stays bounded.
5. **Stop** when the maximal violation `m(a) − M(a)` is below `eps`, then recover the bias as the mean of `yₜ∇fₜ` over free variables (or the midpoint of the feasible interval when none are free).

The three models only differ in `Q`, `p`, `y`, `C` and the starting point:

| Model | variables | Q | p | constraint |
| --- | --- | --- | --- | --- |
| C SVC | l | yᵢyⱼK | −1 | yᵀa = 0, 0 ≤ a ≤ C (per class) |
| epsilon SVR | 2l (α, α*) | [[K, −K], [−K, K]] | ε − z, ε + z | Σα = Σα*, 0 ≤ a ≤ C |
| one class | l | K | 0 | Σa = νl, 0 ≤ a ≤ 1 |

## Testing strategy

Accuracy on a toy dataset says almost nothing about whether an optimiser is right, so the tests check the mathematics directly:

* **Oracle agreement**: on random problems for linear, RBF and polynomial kernels across three orders of magnitude of C, the SMO objective matches the independent FISTA solver to a relative 1e-7. The same oracle checks SVR's 2l variable dual, the one class dual (nonzero Δ), and unequal per variable bounds.
* **KKT and feasibility** at every returned solution, and the incrementally maintained gradient equals `Qa + p` recomputed from scratch, even with a two row cache forcing constant evictions.
* **Closed forms**: two point hard margin SVM gives `w = 2(x₊ − x₋)/‖x₊ − x₋‖²`; on separable data every support vector sits exactly on the functional margin; linear SVR recovers slope and intercept.
* **Theory properties**: the ν property of the one class SVM (fraction of outliers ≤ ν ≤ fraction of support vectors); points strictly inside the SVR tube have zero dual coefficients.
* **Probabilities**: the Platt fit is a local minimum of the NLL on a grid around it and stays finite on separable data; pairwise coupling matches the exact solution of its KKT linear system and recovers consistent probabilities exactly.
* **Projection oracle self test**: the bisection projection is feasible and no random feasible point is closer.

## Design decisions

* **One solver, three reductions.** Writing a separate optimiser per model is how bugs hide. Here SVR and one class SVM get correctness essentially for free once the generic solver passes the oracle tests.
* **Rows, not matrices.** `QMatrix` never builds `l × l` unless a test asks for `dense()`. With 5000 points and a 4096 row cache, training takes about 0.16 s and touches about 500 distinct rows.
* **Out of fold Platt scaling.** Fitting the sigmoid on training margins produces overconfident probabilities because support vectors were placed to sit at margin ±1. Like libsvm, `probability=True` fits it on k fold decision values.
* **Not implemented (deliberately):** shrinking heuristics and sparse inputs. Both are performance work that would double the solver's size without changing what it computes.

## References

* R. E. Fan, P. H. Chen, C. J. Lin. Working set selection using second order information for training SVM. JMLR 2005.
* C. C. Chang, C. J. Lin. LIBSVM: A library for support vector machines. ACM TIST 2011.
* H. T. Lin, C. J. Lin, R. C. Weng. A note on Platt's probabilistic outputs for support vector machines. Machine Learning 2007.
* T. F. Wu, C. J. Lin, R. C. Weng. Probability estimates for multi class classification by pairwise coupling. JMLR 2004.
* B. Schölkopf et al. Estimating the support of a high dimensional distribution. Neural Computation 2001.

## License

MIT
