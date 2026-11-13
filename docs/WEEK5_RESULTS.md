# Week 5 — Model-specific derivative pricing vs finite-grid martingale-OT bounds

**Date:** 2026-11-12. **Code:** `experiments/05_model_pricing.py` and `src/mot_finance/week5.py`.

## Highlights

1. We built a **CRR discrete martingale witness** consistent with a Black–Scholes approximation, and independently evaluated the continuous-time forward-start Black–Scholes call formula. The CRR price is inside the *CRR marginal* LP bounds at every grid.
2. We built a **two-step martingale-corrected Heston-inspired scenario tree**. Its finite-scenario price is inside its own model's exact discrete MOT bounds for five stock/variance shock correlations. It is not an exact Heston calibration.
3. The existing matrix-free Newton–CG entropy solver passed all **44** standalone Week 5 entropy comparisons against independent physical tolerances (gradient 1e-8, column 1e-8, conditional-martingale 5e-6).
4. LP lower/upper *hedge slack integrals* agree with model-price gaps up to floating point accuracy. This is a direct financial test of the dual variables.
5. The entropy-selected conditional variance is different from the selected model's conditional variance. This is expected; model-independent one-maturity marginal information does not identify conditional volatility.

## Black–Scholes / CRR

Parameters: `S0=1`, `r=q=0`, `sigma=0.23`, `T1=0.5`, `T2=1.0`, `k=1.0`.
Continuous Black–Scholes **model** forward-start call: `0.0648103678236`.

| Steps in each interval | CRR model-specific price | Exact CRR lower MOT | Exact CRR upper MOT |
|---:|---:|---:|---:|
| 2 | 0.05743671 | 0.02872081 | 0.05743671 |
| 4 | 0.06092082 | 0.02970668 | 0.07804003 |
| 6 | 0.06217705 | 0.02955728 | 0.07768449 |
| 8 | 0.06282139 | 0.02951807 | 0.07701237 |
| 12 | 0.06347564 | 0.02942485 | 0.07806909 |
| 16 | 0.06380623 | 0.02937814 | 0.07990146 |

The continuous-time BS analytic price is **not** guaranteed to lie inside these finite-grid intervals. With only 2 steps per maturity it is `0.06481037`, above the discrete upper bound `0.05743671`. This is **not arbitrage** or a failure of the MOT theorem: different marginals give different admissible sets. The CRR model price trends towards BS under grid refinement, but this finite sample is not a proved rate of convergence.

## Finite Heston-inspired scenario tree

Parameters: `S0=1`, `v0=0.04`, `theta=0.04`, `kappa=1.5`, `volvol=0.35`, `dt=0.25`, `T1=0.25`, `T2=0.50`, `k=1.0`. The stock increment uses a four-branch correlated ±1 construction, with **per-node exponential-moment correction** so conditional stock returns have expectation one under the discrete measure.

| Stock/variance correlation ρ | Scenario-model price | Exact finite-grid MOT lower | Exact finite-grid MOT upper |
|---:|---:|---:|---:|
| -0.6 | 0.03313527 | 0.02456692 | 0.04314637 |
| -0.3 | 0.04017885 | 0.02882086 | 0.04472008 |
| 0.0 | 0.04285545 | 0.03760077 | 0.04285545 |
| +0.3 | 0.04162099 | 0.03068291 | 0.04560330 |
| +0.6 | 0.03555731 | 0.02730529 | 0.04565111 |

These changes are **scenario-model comparisons**, with both the pricing law and its marginals changing as ρ changes. They should not be read as an isolated empirical estimate of Heston correlation effects or a continuous Heston calibration.

## Numerical quality and limitations

- Entropic runs: `24` CRR configurations and `20` stochastic-variance scenarios, all satisfying the independent tolerances. These are not LP-solver certificates for the Gibbs coupling unless separately projected to the feasible polytope.
- LP for rare CRR bins: HiGHS feasibility tolerances tightened to `1e-10`. We independently check primal mass/martingale feasibility, hedge slack and primal/dual prices. All results are floating-point computations.
- The maximal CRR tested here has `17 × 33` coupling entries. We do **not** claim continuous-space robust pricing convergence or a production Heston solver.
- Conditional variance differences are a **non-identifiability demonstration**, not evidence that the entropy coupling has learned physical local volatility.
- The model-specific payoff `Phi_k(x,y)=(y-kx)^+` differs from a standard European call; full validation uses same-marginal robust bounds.

## Figures

- `results/week5_black_scholes_bounds.png`: CRR model price versus analytic BS target, and CRR prices bracketed by their own exact MOT interval.
- `results/week5_entropy_conditional_variance.png`: epsilon gap and conditional variance compared across feasible/approximately feasible couplings.
- `results/week5_heston_scenario_bounds.png`: five correlations under a martingale-corrected finite scenario approximation.

## Next objective

Move toward a genuinely useful **model-to-market** study. Preferably produce an arbitrage-consistent term structure of risk-neutral option-implied marginals (initially synthetic continuous Black–Scholes/Heston with rigorously controlled convex-order-preserving quadrature; then market data where available). Investigate whether a joint ε/grid schedule gives converging robust bounds. This is separate from simply increasing the number of CRR steps and requires additional analysis of the marginal discretisation error.
