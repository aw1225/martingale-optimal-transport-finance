# Initial validated experiment — synthetic martingale benchmark

**Run:** `python experiments/01_toy_bounds.py` using Python >=3.10, NumPy, SciPy, Matplotlib.

## Construction

At T1: x=[0.8, 1.0, 1.2], mu=[0.25, 0.50, 0.25].

For each x_i the stock steps to x_i-0.2, x_i, x_i+0.2 with conditional probabilities [0.25, 0.50, 0.25]. Thus E[Y|X=x_i]=x_i by construction. Marginal Y distribution on [0.6,0.8,1.0,1.2,1.4] has nu=[0.0625,0.25,0.375,0.25,0.0625].

The contract is a **forward-start-style** call Phi(X,Y)=(Y-X)^+ in normalized, zero-rate units.

## Exact discrete MOT price range

Lower LP bound: **0.02500000**.
Upper LP bound: **0.05000000**.
Known feasible trinomial coupling price: **0.05000000**.

The range is a genuine uncertainty interval induced by unknown dependence; both marginals are known and fixed. A plain terminal call (Y-K)^+ would instead have the same price under every admissible coupling.

## Entropic results (numerical)

| epsilon | Lower entropic expected payoff | Upper entropic expected payoff |
|--:|--:|--:|
| 0.0600 | 0.03877701 | 0.04969140 |
| 0.0300 | 0.03157004 | 0.04998811 |
| 0.0150 | 0.02741534 | 0.04999998 |
| 0.0075 | 0.02555748 | 0.05000000 |
| 0.0030 | 0.02500398 | 0.05000000 |

At epsilon=0.003, lower pricing bias relative to the discrete LP bound is roughly 4.0e-6. The upper bound is numerically indistinguishable from the LP optimum at displayed precision; minuscule sign violations at machine tolerance are not economically meaningful.

The constraint residuals in this toy experiment were generally <1e-8, and at the smallest epsilon in both directions were <1e-9 (conditional martingale and column marginals).

The LP solver also supplies **subhedging and superhedging dual certificates** with zero observed primal-dual gaps to numerical precision (checked by the test suite).

## Interpretation and limitations

- The plot and experiment validate the initial numerical implementation; they **do not** demonstrate a new convergence theorem or superiority to published algorithms.
- This finite toy is not a market-calibrated model. The next step is multiple resolutions with consistent martingale marginals and a specialised Newton solver.
- This first benchmark does not separately measure grid error, because both input marginals are *exactly* discrete; grid studies require a principled continuous reference.
- At this stage the code is a research **starter**, not a finished portfolio-quality research paper.
