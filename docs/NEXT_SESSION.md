# Next research session — after completed Week 2

**Current version:** v0.2.0, 11 November 2026. Newton, Hessian tests, two-case benchmark and small-case numerical duality-gap checks completed. No input from the researcher is needed to reproduce these results.

## Reproduction

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python experiments/01_toy_bounds.py
python experiments/02_newton_vs_lbfgs.py
```

Read:

1. `docs/WEEK2_DUAL_NEWTON_DERIVATION.md` — the full mathematical derivation and the difference between stationary Gibbs plans and feasible primal certificates.
2. `docs/WEEK2_RESULTS.md` — actual results and precision limitations.
3. `results/week2_solver_benchmark.csv` — every measured configuration.

## Next independent derivation

Derive the covariance-form Hessian from the conditional exponential family and explain why `g0=h0=0` removes exactly two gauge invariances. Explain why nearly deterministic rows create *approximate* Hessian null directions and why Hessian regularisation must be accompanied by a line search.

## Next coding experiments (Week 3)

1. Build a family of larger finite-support distributions with **strictly positive, martingale-consistent witness couplings** while keeping a fixed underlying continuous-time model and maturity separation.
2. Study condition number / minimum Hessian eigenvalue as epsilon decreases; compare different diagonal damping rules.
3. Compare methods at *matched achieved gradient tolerance*, not only each optimiser's own success flag. Record objective and Hessian-vector evaluation counts.
4. Consider a Hessian-vector product or sparse/block-Hessian solver so dense factorisation does not dominate scaling.
5. Keep regularisation bias separate from numerical solver and grid errors.

## Researcher interventions (only for later stages)

- **No intervention required for the current synthetic numerical research.**
- For publishing code publicly, the researcher chooses whether to create/use a personal GitHub repository, appropriate license and identity details. No remote publication was done.
- For historical real option-chain calibration, the researcher may need access to an academic options dataset or buy market-data products; **this is optional** and not part of the core milestone.
- For turning a research note into a joint paper, do not promise a publication or coauthor relationship without genuine collaboration and academic/supervisor review.


## After Week 3 (v0.3.0)

- The verified matrix-free Hessian-vector action is in `RowNormalisedMartingaleDual.hessian_vector_product`.
- `newton_cg` accepts `column_tol` and `conditional_tol` (only this method enforces these additional physical tolerances as stopping criteria).
- Run `PYTHONPATH=src python experiments/03_scaling_matrixfree.py`; the full benchmark produces four CSVs, three plots, and console logs.
- Read `docs/WEEK3_MATRIX_FREE_DERIVATION.md` and `docs/WEEK3_NUMERICAL_RESULTS.md` before claiming solver superiority: 72/96 configurations met independent targets (matrix-free 36/36, dense Newton 24/24, L-BFGS 12/36), and dense Newton is faster in some small cases.
- Next priority: joint epsilon/grid study and validated regularised primal correction on medium grids; do not jump directly to a production-market-data claim.
