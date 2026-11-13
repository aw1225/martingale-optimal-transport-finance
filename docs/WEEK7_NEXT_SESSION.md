# Week 8 — Research carry-forward after continuous-pricing enclosures

## Current state (v0.7)

- Exact marginal quantile barycentres for lognormal laws, plus exact first-absolute-error formulas.
- Independent quantisation of the *two marginals* (not a particular witness coupling).
- Martingale relaxation with *total mass residual* budget δ=e_Y; two sparse LPs per payoff.
- Continuum outer price inequalities, dual finite-grid numerical hedges, and special-case convergence proof in `WEEK7_CONTINUUM_STABILITY_THEORY.md`.
- 14 nondegenerate continuous-price enclosures (2 payoffs × 7 grids), seven tests with a known exact continuous robust price, adversarial convex-order stress case, all previous source/tests retained.
- Diagnostics at 96×96: forward-start continuum outer interval [0.0219869,0.0927002] against Black–Scholes *model-specific* price 0.0648104. These are not exact continuum MOT extrema.
- Quantization error budget also evaluated up to n=4096 without solving an n² LP.

## Priority A: isolate and reduce conservatism

Study width = relaxed LP price span + 2×payoff transport allowance (up to numerical dual corrections). At n=96 and a unit forward-start payoff, the finite relaxed span is about 0.0566653 and total outer width about 0.0707133. The allowance thus contributes about 0.0140480, while the remaining spread includes genuine model-independent uncertainty **plus** relaxation slack.

Research directions:

1. Derive sharper row-specific martingale mass error budgets using target-bin error conditional on source-bin information, but **without assuming a particular continuous joint law**.
2. Compare total L1 drift constraints with alternative martingale relaxations (bounded-Lipschitz/test-function control) while retaining universal projection validity.
3. Solve a family of selected dual-test constraints, examine numerical convergence in the value rather than only relaxed feasibility.
4. Measure variation with volatility, maturity gap, strike ratio, skew, and nonuniform marginal partitions.

## Priority B: formal machine certificates

- Replace heuristic floating dual slacks with outward-rounded numerical bounds on marginal barycentres, errors, LP multipliers, and objectives.
- Enforce feasibility of all dual inequalities with a conservative *rational or interval-certified* correction.
- State an end-to-end computer-assisted enclosure with a transparent rounding error budget.

## Priority C: connect to specialised matrix-free entropic solver

- Our original matrix-free Newton solver solves *exact* finite MOT; Week 7 adds a *relaxed* LP only as a theorem-connected reference layer.
- Explore an entropy-smoothed relaxation with a dual penalty for the total L1 martingale defect, then prove what smoothing error contributes to the continuum outer inequality.
- Benchmark this against the HiGHS LP baseline at matched certified error and resolution.

## Priority D: publication-level framing

Reconcile with Guo–Obłój 2019 and the 2022 stability literature. Do not claim that martingale relaxation or its convergence is new. The candidate contribution is an **auditable financial end-to-end numerical pipeline**, quantitative cost-vs-certificate studies, and (only if actually achieved) a practically tighter or faster dual numerical method with rigorous error bounds.

## Immediate next experiment

Take the 32×32 and 96×96 independent quantile grids, use the *same* payoff and exact marginals, and decompose the continuum enclosure into three parts: relaxed-model spread, marginal-error allowance, and floating point dual corrections. Then design one theoretically valid improvement and test it side by side.
