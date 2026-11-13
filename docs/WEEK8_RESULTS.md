# Week 8 — Numerical results and limitations

## Purpose

Test whether retaining **terminal-bin signed quantisation error** as lifted LP variables tightens continuum MOT outer price bounds, under a fixed discretisation and the same payoff transport allowance as Week 7. This isolates the gain due to the new relaxation.

## Benchmark definition

- `S0=1`, `σ=0.23`, `T1=0.5`, `T2=1`, zero discount/carry;
- Two payoffs: `(Y−X−0.04)+` and `(Y−X)+`;
- Quantile grids `n∈{4,8,16,24,32,48}`;
- Week 7 global L1 drift relaxation;
- Lifted relaxation using `1,3,5` nested tangent anchors per terminal bin and cell;
- Sparse `scipy.optimize.linprog(method='highs')` for both pricing directions;
- Float dual audit using exact-arithmetic finite-LP weak-duality inequality (not interval arithmetic).

## Summary at the largest grid

| Payoff | Week 7 width | Lifted five-cut width | Width reduction | Measured time ratio (lifted/global) |
|---|---:|---:|---:|---:|
| Cash-increment call | 0.0819288652 | 0.0778160292 | 5.02% | 70.6x |
| Proportional forward-start call | 0.0860386568 | 0.0819619035 | 4.74% | 49.4x |

All 48 baseline/lifted scenarios (6 grids × 2 payoffs × 4 formulations) completed with the requested feasibility tolerances and contained their own continuous Black–Scholes model price. The greatest **numerical** LP duality gap magnitude was approximately `1.02e−13`, max equality residual `5.66e−16`, and max inequality violation `2.26e−17` for the recorded solutions.

The Week 8 envelopes are *strictly tighter* in all tested comparisons; in particular, the 5-cut envelope dominates the 3-cut envelope, which dominates 1-cut, which dominates Week 7. This is an exact theoretical monotonicity property of nested feasible sets, also seen in these numerical results.

### Example: cash-increment outer interval widths

| Grid | Global | 1 cut | 3 cuts | 5 cuts | Quantisation payoff allowance |
|---|---:|---:|---:|---:|---:|
| 8 | 0.19307 | 0.19174 | 0.18385 | 0.17613 | 0.06204 |
| 16 | 0.13107 | 0.13055 | 0.12693 | 0.11948 | 0.03429 |
| 32 | 0.09521 | 0.09500 | 0.09344 | 0.08893 | 0.01871 |
| 48 | 0.08193 | 0.08180 | 0.08068 | 0.07782 | 0.01306 |

The outer width includes **twice** the payoff transport allowance. The lifted constraints tighten the *finite relaxed optimisation*, not the fixed analytic transport-error term. This produces a useful limitation: at coarse grids, a significant part of the outer interval cannot be removed merely by adding LP constraints.

## Independent exact-known stress case

Set the *continuous* process to `X=Y` with the same lognormal distribution, but quantise source with 16 bins and terminal with 4. The true robust price of `(Y−X)+` is `0`. The discrete exact martingale problem may be infeasible because of incompatible convex order.

- Global outer interval: `[-0.03727992, 0.12686745]`.
- Lifted outer interval: `[-0.03727992, 0.11526491]`.
- Both contain the exact continuous price `0`.

An independent, **analytically integrated** projected witness of the `X=Y` process satisfies every lifted equality/inequality to numerical tolerance (test `test_known_continuous_martingale_projection_feasible`). This is stronger than testing only that an LP optimizer reports success.

## Adaptive cutting planes: exploration, not an acceleration claim

We implemented a prototype that starts from one tangent and separates extra valid cellwise tangents at the LP solution. All intermediate relaxations remain mathematically safe. With a small fixed number of rounds, it sometimes improved the price relative to static cuts and sometimes did not. It was **not consistently faster** in the tested range, and several final solutions still violated the *nonlinear* exact cell capacity envelope (while remaining valid as outer LP relaxations).

Do not interpret `adaptive_converged=False` as a failure of outer-price validity. It merely means that a chosen finite set of tangents has not exhausted the nonlinear capacity. The branch is a foundation for future active-set/cut-management research, not a demonstrated speed-up.

## What this establishes, and what it does not

**Established in exact arithmetic:** every original continuous martingale coupling produces feasible lifted LP variables; the resulting relaxed LP extrema plus/minus the existing quantisation payoff allowance enclose the true continuous MOT extrema. Adding nested tangents cannot loosen the exact LP interval.

**Numerically supported:** the lifted LP is solvable on the tested grids; it tightens intervals by a few percent on the finest grid; solver dual and primal consistency checks are strong; model-specific prices remain enclosed.

**Not established:** a new convergence rate, a universally better runtime, a complete market-calibrated scheme, strict interval arithmetic certification, or novelty relative to all related extended formulations.

## Next research stage

1. Improve the **discretisation error allowance** itself, which now limits the benefit from additional LP constraints.
2. Introduce active-set and warm-start mechanisms so the lifted LP does not incur a 50–70× time premium on larger test grids.
3. Investigate rigorous `mpmath.iv` or MPFI/MPFR interval enclosures for the lognormal CDF/PPF coefficient computations, and verified LP dual evaluation under coefficient uncertainty.
4. Reconcile independent-quantisation outer bounds with the earlier **martingale-preserving coupled discretisation** and matrix-free entropic solver as complementary (not interchangeable) numerical objects.
5. Audit mathematical and algorithmic novelty against the numerical MOT and moment-relaxation literature before making any research-paper originality claim.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
py -m pip install -e ".[dev]"
py -m pytest -q
py experiments/08_lifted_outer_bounds.py
```

Data: `results/week8_lifted_comparison.csv` and `results/WEEK8_SUMMARY.json`.
Figures: `results/week8_enclosure_widths.png`, `results/week8_cost_accuracy.png` and `results/week8_cash_enclosure_comparison.png`.
