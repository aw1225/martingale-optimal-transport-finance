# Week 2 — Newton / L-BFGS numerical results

**Run date:** 11 November 2026  
**Software:** `martingale-ot-finance` v0.2.0; NumPy/SciPy, Python 3.13 in the test environment.  
**Command:** `python experiments/02_newton_vs_lbfgs.py`  
**Raw output:** `results/week2_solver_benchmark.csv` (40 benchmark records)  
**Plots:** `results/week2_solver_iterations.png`, `results/week2_gradient_residuals.png`.

## Findings

**All 30 automated tests passed.** The suite independently checks the analytic dual gradient/Hessian using central differences, symmetric/PSD Hessian structure, martingale feasibility, agreement with exact LP bounds, and numerical feasible-coupling corrections.

Two independently constructed examples were used:

1. `trinomial_3x5`: three source and five target states, with a sparse but known feasible one-step martingale coupling.
2. `interior_5x7`: five source and seven target states, constructed by exponential tilting such that the witness coupling is *strictly positive* and satisfies all martingale constraints to numerical precision.

Both price directions (lower/upper) and five values of the entropic coefficient were tested: `0.06`, `0.03`, `0.015`, `0.0075`, `0.003`.

Across the **10 method/cost configurations for each benchmark**, median iterations and time measured in this environment were:

| Benchmark | Solver | Median iterations | Median solve wall time (s) | Met reduced-gradient 1e-10 target |
|---|---|---:|---:|---:|
| Trinomial 3x5 | L-BFGS | 38 | ~0.0180 | 0 / 10 |
| Trinomial 3x5 | Newton | 14 | ~0.0098 | 10 / 10 |
| Interior 5x7 | L-BFGS | 44.5 | ~0.0170 | 0 / 10 |
| Interior 5x7 | Newton | 11 | ~0.0085 | 10 / 10 |

Each wall-time value is a median of per-case medians of five measured in-process runs, after one warmup. Timing excludes LP and feasible-correction certification. **Do not extrapolate these tiny timings to asymptotic complexity or production-scale performance.** Also, the iteration counts are not at *exactly identical achieved tolerances*: SciPy L-BFGS terminates successfully via objective-change tolerance before reaching our independently checked gradient target. Newton explicitly stops only when the gradient target is met.

For the interior 5x7 benchmark, selected rows are:

| ε | Bound | L-BFGS iterations | Newton iterations | Newton gradient infinity norm |
|---:|---|---:|---:|---:|
| 0.060 | Lower | 31 | 7 | ~3e-17 |
| 0.060 | Upper | 37 | 10 | ~1e-16 |
| 0.015 | Lower | 43 | 11 | ~8e-14 |
| 0.015 | Upper | 46 | 11 | ~4e-16 |
| 0.003 | Lower | 73 | 15 | ~1e-15 |
| 0.003 | Upper | 71 | 29 | ~1e-15 |

The Newton method's damping and step cap are essential: at small ε, the Hessian can be effectively singular even after removing gauge invariances. We detected a large unstable Newton step during initial implementation and corrected the safeguard before producing these results.

## Primal–dual certificate interpretation

The algorithm returns an entropic Gibbs plan with **exact row marginal** and column/martingale constraints controlled by the reduced gradient. That plan is not automatically a primal-feasible point of the full optimisation problem. The metric `raw_stationarity_identity_gap` is therefore **not an optimisation certificate**; it can vanish for infeasible plans.

For small benchmarks the script separately computes a corrected, nonnegative, approximately feasible plan and calculates:

```text
signed feasible entropic primal value - entropic dual lower bound.
```

That value is theoretically nonnegative. Reported values around `-1e-13` are within the solver/feasible-correction rounding level. This is a **numerical duality-gap diagnostic**, not an interval-verified certificate.

The independent unregularised LP bounds remain the source of exact-grid model-independent exotic prices. Neither the entropic regularised objective nor the Gibbs plan's expected payoff should be substituted for exact robust bounds.

## Limitations and next experiment

This Week 2 result validates code at **small matrix dimensions only**. A dense Hessian with eigenvalue checks costs more than sparse/iterative approaches when the number of maturities/states increases; small-problem speedups are not evidence of scalable superiority.

The next meaningful test is a sequence of larger **martingale-consistent** grids. Compare dense Newton, L-BFGS and a Hessian-vector or sparse Newton variant at **matched gradient/marginal/martingale tolerances**. Study Hessian condition numbers and the combined regularisation+grid error budget. Those are future research tasks, not results claimed here.
