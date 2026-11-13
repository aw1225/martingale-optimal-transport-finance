# Week 4 numerical results — joint grid/epsilon refinement and payoff certificates

**Research prototype:** v0.4.0 | **Date:** 12 November 2026  
**Reproduction:** `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/04_joint_refinement_certificates.py`

## Experimental design

- **Synthetic martingale-consistent quadrature family**, with source grids `5,9,17,33,65` and target grids `7,13,25,49,97`.
- Positive joint witness at every grid (the target marginal is **induced from the joint witness**, not independently estimated). Convex order therefore holds by construction.
- Four payoffs:
  1. `increment_call`: `(Y-X)+`;
  2. `leveraged_forward_call`: `(Y-1.10 X)+`;
  3. `upside_squared`: `((Y-X)+)^2`;
  4. `quadratic_variation`: `(Y-X)^2`, for which the martingale formula is exact.
- Two sides: lower and upper MOT pricing.
- Four epsilon policies: fixed 0.0075; `0.24 h`; `0.12 h`; and **entropy-budget** `0.12 h/min(H(mu),H(nu))`, where `h=0.4/(nx-1)`.
- **Total: 5×4×2×4 = 160** entropic Newton–CG runs, each with an independently calculated finite LP price, semi-static hedge and residuals.
- Physical stopping gate: `gradient_inf <= 1e-8`, `column_inf <= 1e-8`, `conditional martingale_inf <= 5e-6`. All 160 meet these *numerical* criteria.
- **80** finite-grid outer pricing intervals, obtained by combining lower and upper admissible dual hedges.
- **36** additional corrected-coupling regularised primal–dual comparisons for 3 smaller grids, 2 payoffs, 2 sides, 3 epsilons.

## Main numerical result: fixed epsilon vs shrinking epsilon

For the increment call `(Y-X)+`:

| Grid | Lower LP | Fixed ε=0.0075 lower payoff gap | ε=0.12h lower gap | Entropy-budget lower gap |
|---|---:|---:|---:|---:|
| 5×7 | 0.052593 | 0.000728 | 0.002207 | 0.001000 |
| 17×25 | 0.051240 | 0.003800 | 0.001193 | 0.000219 |
| 65×97 | 0.050317 | 0.004755 | 0.000346 | **0.000045** |

For the upper bound:

| Grid | Upper LP | Fixed ε=0.0075 upper payoff gap | ε=0.12h upper gap | Entropy-budget upper gap |
|---|---:|---:|---:|---:|
| 5×7 | 0.085172 | 0.000388 | 0.001637 | 0.000634 |
| 17×25 | 0.088522 | 0.003365 | 0.001292 | 0.000371 |
| 65×97 | 0.088656 | 0.003513 | 0.000357 | **0.000078** |

**Interpretation:** fixed ε yields a non-vanishing payoff bias as these finite-grid problems are refined. Coupling ε to the grid reduces this bias, particularly under the entropy-budget policy. However, the small-grid fixed-ε bias can be less than the coarse-grid variable-ε bias: *no policy dominates every configuration.* These are observed finite-grid comparisons, not fitted convergence orders for the continuous problem.

At 65×97, the entropy-budget ε is about **1.821×10^-4**, compared with 0.0075 for the fixed policy. The corresponding outer Newton iteration counts for the increment payoff are **157 (lower) and 249 (upper)**, versus **18 and 26** for fixed ε. Thus accuracy improvement requires more computation.

## The finite-grid entropy-budget guarantee

The bound `eps * min(H(mu),H(nu))` is an upper bound on *exact entropic expected-payoff bias* relative to the exact finite-grid LP optimum. By construction, the entropy-budget rule makes that upper bound exactly `0.12h`.

At the finest grid, `h=0.00625`, so the bound is **0.00075**. Observed signed payoff gaps were approximately `4.52e-5` (lower) and `7.78e-5` (upper) for the increment call—comfortably below the theoretical envelope, subject to the independently reported residuals of the approximate Gibbs plans.

The envelope does **not** certify the error to an unknown continuous price.

## Price-side semi-static hedge certificates

For the 65×97 increment-call benchmark, the exact discrete interval from LP is

`[0.0503167475, 0.0886561564]`.

Entropic potentials produce **pathwise feasible** finite-grid sub/superhedges, independently of whether the Gibbs plan has converged to exact constraints:

| Epsilon strategy | Hedge lower | Hedge upper | Extra width beyond exact LP interval |
|---|---:|---:|---:|
| Fixed 0.0075 | 0.04558940 | 0.08994877 | 0.00601996 |
| 0.24h | 0.04924263 | 0.08884330 | 0.00126127 |
| 0.12h | 0.04984859 | 0.08874552 | 0.00055752 |
| Entropy-budget | **0.05024678** | **0.08868158** | **0.00009539** |

All **80** paired hedging intervals contain their own exact **finite-grid** LP intervals. We check pathwise slack explicitly for all relevant source–target state pairs.

**Distinction:** these statements are mathematically justified for exact arithmetic *at the discrete nodes*. The numerical prices are not verified outward-rounded interval bounds, and do not bound continuous-state exotic prices.

## A stringent analytic sanity check

For `quadratic_variation = (Y-X)^2`, the forward martingale identity gives a known analytical price **at every grid**:

`P = E[Y²]-E[X²]`.

All exact-grid LP lower and upper prices agree with this value; the largest numerical error over tested grids was **4.86×10^-16**. This is stronger than checking code against another optimiser alone: it validates the financial martingale constraint independently.

The entropy-derived dual hedge may still be loose at finite ε despite this exact price identity. This is a useful negative finding: tightness of a generated hedge is not equivalent to correctness of the original pricing constraint.

## Feasible correction and regularised duality checks

36 small-grid configurations additionally repair the raw Gibbs coupling to meet the finite MOT constraints numerically, before computing an actual regularised primal objective. The largest numerical primal-minus-dual difference was about **7.34×10^-12**; the smallest was **-1.35×10^-12** (floating-point cancellation, not negative mathematical duality gap). Maximum projected marginal errors were ~`2.3e-12` and worst projected conditional martingale residual was ~`7.0e-11`.

On the full 160-run sweep, the largest raw Gibbs column error was ~`9.24e-9`, and the largest conditional martingale error was ~`3.61e-6`. These pass the stipulated thresholds, but the Gibbs couplings are not mathematically **exactly** feasible. Our references remain independent LP values and feasible dual hedges.

## Grid discretisation: what we cannot yet claim

The quadrature grids represent the same *underlying conditional exponential-tilt martingale family*, but each level induces slightly different finite marginals. `P_65x97` is the **finest discrete LP comparator**, not the unknown continuous MOT value. No rigorous continuous-discretisation rate has been established here, and empirical differences may involve cancellation with regularisation bias.

To advance beyond this stage we need a known-continuous model reference or a theorem controlling convergence of the discrete transport polytope, plus real option marginals only after a no-arbitrage reconstruction pipeline. See Guo & Obłój (2019) for rigorous discretisation frameworks.

## Reproducible output files

- `results/week4_joint_refinement.csv` — **160** experiment records with exact LP prices, payoff bias, independent dual price hedge, entropy bounds, residuals and iterations.
- `results/week4_pricing_envelopes.csv` — **80** outer finite-grid intervals from separate lower/upper dual hedges.
- `results/week4_primal_dual_checks.csv` — **36** small-grid feasible corrections and numerical entropy primal–dual comparisons.
- `results/week4_quadratic_identity.csv` — **5** independent analytical quadratic-increment checks.
- `results/week4_joint_refinement.png` — fixed vs varying ε policies (four views).
- `results/week4_payoff_intervals.png` — exact LP lower/upper comparisons for all four payoffs.
- `results/week4_pricing_envelopes.png` — dual hedge envelopes and exact LP bounds.
- `results/week4_hedging_certificates.png` — independent price-side dual-hedge gaps vs ε.

## Next research steps

1. Build one analytical benchmark where **continuous** robust MOT bounds are independently known or rigorously controlled, and design a convex-order-preserving discretisation around it.
2. Examine primal feasibility correction scalability rather than treating generic LP projection as production-ready.
3. Compare the newton_cg method to a genuinely distinct specialised row-wise martingale Bregman / Newton method at **matched error targets**, before claiming algorithmic novelty.
4. Move to Heston-generated marginals and option price/hedge interpretation. Do *not* market these numerical tests as live-market arbitrage opportunities.
