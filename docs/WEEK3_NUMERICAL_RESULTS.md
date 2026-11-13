# Week 3 — Scaling, continuation and grid refinement: reproducible results

**Date:** 11 November 2026  
**Implementation:** `martingale-ot-finance` v0.3.0  
**Command:** `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/03_scaling_matrixfree.py` (from project root)

## Summary

Week 3 changes the numerical algorithm in a substantive way. The new solver uses **exact matrix-free Hessian–vector products**, **Jacobi-preconditioned damped Newton–CG**, and **independent checks of all physical martingale/marginal constraints**. The data generator creates consistent marginals from a fixed conditional exponential-tilt martingale law on refined quadrature grids. The experiments are fully synthetic.

- **54 automated tests passed** after Week 3 implementation.
- **96 scaling records:** 36 matrix-free Newton–CG, 24 dense Newton, 36 L-BFGS runs across two bound sides and three entropy coefficients.
- **Physical success (not just library `success=True`):** matrix-free Newton–CG **36/36**, dense Newton **24/24**, L-BFGS **12/36**.
- **Tolerance criteria:** reduced gradient `<=1e-8`, **all** column-marginal residuals `<=1e-8`, and worst-case conditional martingale deviation `<=5e-6`.
- **Grid sizes:** 5×7, 9×13, 17×25, 33×49, 65×97 and 129×193, with ε = 0.03, 0.0075 and 0.003.
- **Timing:** median over three *cold-start* in-process solves following an unmeasured warmup, excluding LP and other feasibility-correction postprocessing. All numbers are machine-dependent.

## Scaling: a representative case

At ε=0.0075, lower robust-pricing direction, the recorded median runtimes were:

| Grid | Matrix-free Newton–CG | Dense Newton | L-BFGS | Interpretation |
|---|---:|---:|---:|---|
| 5×7 | 0.0217 s | 0.0093 s | 0.0196 s | All pass; dense is faster |
| 9×13 | 0.0275 s | 0.0156 s | 0.0308 s | L-BFGS fails the independent target |
| 17×25 | 0.0256 s | 0.0217 s | 0.0462 s | L-BFGS fails independent target |
| 33×49 | 0.0289 s | 0.0416 s | 0.0777 s | L-BFGS fails independent target |
| 65×97 | 0.0509 s | not run | 0.1348 s | L-BFGS fails independent target |
| 129×193 | 0.0987 s | not run | 0.2516 s | L-BFGS fails independent target |

**Important:** A failed tolerance does not mean L-BFGS's returned portfolio is worthless; it means the three methods cannot be fairly called equally accurate at those entries. These are reproducible reference timings, not proof of a universal asymptotic advantage. Dense Newton was omitted by experimental design beyond 33×49, not because those matrices would be impossible to allocate.

On the finest 129×193 grid at ε=0.003, both Newton–CG runs passed the physical criteria. Lower-side median was ~0.217 s and upper-side median ~0.481 s; L-BFGS also met the criteria there (lower ~0.421 s, upper ~0.354 s), showing that there are configurations where L-BFGS is faster. We deliberately retain this negative evidence.

## Epsilon continuation

For the 65×97 grid, the solver was warm-started with the previous larger-ε solution. At ε=0.003:

| Pricing direction | Cold outer iterations | Continuation outer iterations | Cold time | Continuation time |
|---|---:|---:|---:|---:|
| Lower | 27 | **8** | ~0.082 s | ~0.039 s |
| Upper | 45 | **8** | ~0.139 s | ~0.022 s |

Both final solutions passed the independent target. This is a useful result at the chosen grid and ε schedule. It is not an amortised accounting of *all prior continuation solves*; the warm-start step timings do **not** include the time spent solving the earlier epsilon levels. Compare end-to-end cumulative cost before claiming that a continuation sweep is globally cheaper than a one-shot solve.

## Condition numbers

The Hessian spectrum is measured only on grids up to 33×49 (`d<=80`) because eigenvalue calculations would defeat the point of a matrix-free method on larger problems.

At the 33×49 grid, for the lower-side solution:

- ε=0.03: spectral condition number approximately **7.08×10³**.
- ε=0.0075: approximately **9.28×10³**.
- ε=0.003: approximately **1.48×10⁴**.

These are condition numbers of the *gauge-fixed dual Hessian at the computed solution*, not of the original martingale constraint matrix. They illustrate conditioning deterioration on this benchmark as ε decreases. The smaller grid family does not follow a universal monotonic pattern, so no general monotonicity theorem is claimed.

## Grid-refinement experiment

The payoff is `Phi(x,y)=max(y-x,0)` and the synthetic conditional law is the same continuous tilted-family model across all grids. Exact finite-grid bounds from HiGHS are:

| Source×target | Exact-grid lower LP | Exact-grid upper LP |
|---|---:|---:|
| 5×7 | 0.052593 | 0.085172 |
| 9×13 | 0.052371 | 0.087738 |
| 17×25 | 0.051240 | 0.088522 |
| 33×49 | 0.050603 | 0.088623 |
| 65×97 | 0.050317 | 0.088656 |

At **fixed ε=0.0075**, the entropy-selected lower expectation tends toward approximately 0.05507 on the finest tested LP grid, rather than tracking the exact-grid lower bound (~0.05032). This is an expected and scientifically important distinction: **grid refinement alone cannot eliminate fixed entropy regularisation bias.** We must run a joint `(N, ε)` study in Week 4.

These are finite-grid LP reference prices; the table does not prove exact continuous-marginal limits or an observed grid-convergence rate. We have no exact continuous robust benchmark yet.

## Failure modes discovered and fixed

1. A tiny reduced dual gradient did not guarantee small conditional martingale errors at low-mass states. We added optional `column_tol` and `conditional_tol` to Newton–CG's stopping criteria and used them in the main scaling experiment.
2. Checking that a CG direction's dot product was smaller than a fixed absolute threshold could incorrectly reject legitimate small-gradient descent steps. We changed the criterion to a scale-relative descent-angle test.
3. Near full floating-point accuracy, dual function values could become indistinguishable even as the true gradient improved. A tightly gated near-roundoff gradient-improvement safeguard was added. This does **not** constitute an interval-arithmetic accuracy claim.
4. L-BFGS-B's own convergence flag often reflects function-change convergence rather than our physical target. Our benchmark reports both statuses explicitly.
5. The continuation benchmark was capped and made auditable; failed intermediate stages are not silently propagated as valid warm starts.

## Data products

- `results/week3_scaling.csv`: 96 rows and diagnostic columns.
- `results/week3_hessian_conditioning.csv`: 24 finite-grid spectral condition-number records.
- `results/week3_grid_refinement.csv`: five exact-grid LP intervals and one larger entropic-only grid.
- `results/week3_epsilon_continuation.csv`: 20 cold/continued solver runs.
- `results/week3_solver_scaling.png`: runtime versus coupling size, **x** markers for missed tolerance.
- `results/week3_grid_refinement.png`: exact LP envelopes versus entropic expected payoffs.
- `results/week3_hessian_conditioning.png`: resolved dual Hessian conditioning.
- `results/week3_runlog.txt`: complete captured console log.

## What is still not demonstrated

- A general solver complexity bound, GPU performance or an advantage at every grid.
- Real-market calibration, continuous-grid price certification, or observed trading profits.
- A rigorous interval-arithmetic certified regularised primal–dual gap at the large grids.
- A new algorithm in the publication sense: the matrix-free implementation is an independently constructed baseline informed by existing Newton/entropic-MOT research.

## Week 4 priorities

1. Pair `ε(N)` with refinement levels and separate numerical solver error, regularisation bias and discretisation error using reliable exact LP references.
2. Introduce a *second payoff*, for example `(Y-kX)^+` with `k != 1`, to ensure observations are not payoff-specific.
3. Study scaling of martingale residuals in both absolute mass and conditional units; consider preconditioners that address low-mass states.
4. Derive a validated feasible-coupling correction on medium grids to estimate genuinely meaningful regularised primal–dual gaps.
5. Begin a model-based risk-neutral example (e.g. Heston-generated martingale laws), but do not sacrifice numerical verification to rush real option-chain calibration.
