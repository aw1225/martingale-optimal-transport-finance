# Week 10 computational results (12 November 2026)

## Computational purpose

This stage tests whether removal of redundant lifted-LP variables and equations improves cost at *matched pricing and feasibility tolerances*. A separate exact-arithmetic benchmark verifies financial LP certificates. Do not conflate the two.

## Exact mathematical certificates

| Problem | Exact signed lower | Exact signed upper | Parent/reference price | Numerical role |
|---|---:|---:|---:|---|
| Two-marginal finite MOT, payoff `(Y-X-1/4)+` | `7/96` | `1/8` | n/a | Independent rational primal/dual optimality |
| Parent model `Y=X`, projected into 4-to-2 bins, payoff `(Y-X-1/2)+` | `0` | `3/16` | `0` | Relaxed LP remains feasible when exact projected MOT fails |

In the second example the *continuum/parent* outer enclosure obtained by appending the sharp call projection allowance `1/4` is `[-1/4,7/16]` in exact rational arithmetic. This is intentionally conservative. `week10_exact_rational_certificates.json` contains the rational coupling, dual hedge, and LP multiplier witnesses. Verifier checks are always enabled, including under `python -O`.

## Structural equivalence benchmark

- Reference model: independent equiprobable lognormal barycentric marginal grids, `S0=1`, `sigma=0.23`, maturities 0.5 and 1, cash increment payoff `(Y-X-0.04)+`.
- Formulations: original full LP, duplicate-equality reduction, terminal-residual variable elimination.
- Tangents: 1-cut mass-adapted for grids 8,16,24,32; 3-cut mass-adapted for grids 8,16,24.
- Two independent repetitions per configuration, with each repetition assembling the matrix once and solving lower and upper problems with that same sparse matrix.
- Scientific Python: NumPy 2.3.5, SciPy 1.17.0, Python 3.13.5, `OPENBLAS_NUM_THREADS=1`.
- Total 42 timed configuration rows (21 size/cut/variant combinations × 2 repeats), each of which performs **two** LP solves.

Selected median assembly-plus-solve times (seconds):

| Grid / cuts | Full | Drop equations | Eliminate residuals |
|---|---:|---:|---:|
| 8 × 8 / 1 | 0.00956 | 0.00689 | 0.00816 |
| 16 × 16 / 1 | 0.03865 | 0.03499 | 0.04017 |
| 24 × 24 / 1 | 0.13989 | 0.13999 | 0.14810 |
| 32 × 32 / 1 | **0.48404** | 0.48082 | 0.50345 |
| 24 × 24 / 3 | 0.30079 | **0.26135** | 0.28157 |

These numbers are for a particular runtime and problem family; two repeats are insufficient for robust performance inference. Relative rankings may change with solver version, hardware, sparsity pattern or tuning.

At 32 × 32 (one cut), the full formulation has 2,080 variables and 6,240 nonzeros in its inequality matrix. The reduced one has 2,048 variables, **but 10,144 inequality nonzeros** (about 62.6% more). This confirms the theoretical warning that elimination of `e_{last,j}` creates fill-in.

## Numerical accuracy audit

- All 42 configurations produced the same lower and upper price enclosures to within `1e-8` (largest observed full-vs-variant width change about `5.2e-15`).
- Largest reconstructed original equality residual: `2.56e-15`.
- Largest original inequality violation: `9.37e-17`.
- Largest *floating-point corrected* signed primal–dual gap across the comparison: `9.82e-15`.
- All intervals include the independent continuous-model Black–Scholes price. This is a financial cross-check, not proof of the exact real-valued bound computed with floating-point coefficients.

## Conclusion

**No general LP acceleration was found.** Removing two implied equalities sometimes reduces wall time, but the improvement is small/inconsistent. Eliminating `m` residual variables is algebraically valid and reduces the number of decision variables, yet adds enough inequality fill-in that it can be slower.

This is useful progress because it prevents misdirecting the next research phase toward a superficially smaller but more expensive formulation. The strongest immediate research value of Week 10 is **exact rational primal/dual certificate infrastructure**, honest wall-time/structure comparisons, and a clearer path to truly outward-rounded continuous price enclosures.

## Reproducibility

```
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python experiments/10_exact_certificates_and_structural_lp.py
```

The experiment writes two CSVs, two figures, a machine-readable rational certificate and an environment summary. All earlier experiment scripts remain unchanged.
