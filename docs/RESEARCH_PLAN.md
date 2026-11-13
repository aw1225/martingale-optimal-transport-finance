# Research plan — Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing

## 1. Research objectives

**Primary:** Measure systematic regularisation bias and numerical cost of entropic two-marginal MOT, while preserving exact marginal/martingale constraints to numerical tolerance.

**Secondary:** Analyze effects of discretisation, convex-order-preserving grid choice, solver conditioning, and reference measure. If time permits, extend to multi-marginal path-dependent payoffs.

**Not claimed:** originality of entropy MOT or Sinkhorn; exact market calibration; publication or investment performance.

## 2. Mathematical assumptions

- Times 0<T1<T2, one tradable state variable expressed as a **risk-neutral discounted martingale**.
- Finite state supports {x_i} and {y_j}, strictly positive masses and equal means.
- Convex order mu <=_cx nu so M(mu,nu) is nonempty (in 1D).
- Reference R_ij > 0, typically independent R=mu_i nu_j, and finite payoff Phi_ij.
- Initially synthetic 1D distributions constructed by forward martingale transitions; later Heston marginals requiring careful numerical projection onto convex order.

## 3. Core mathematics to write up

1. No-arbitrage, discounted martingale representation, connection between call prices and marginal distributions.
2. Necessity of convex order by conditional Jensen; finite 1D sufficiency via Strassen.
3. Finite-dimensional primal LP and its super-/sub-hedging dual including state-dependent dynamic holdings h(x_i).
4. Entropy-regularised primal, Gibbs/exponential potentials, row-normalised dual and gradient/Hessian.
5. Relationship between regularised expected payoff and exact LP bounds; reference-measure dependence and epsilon limits.
6. Convex-order-preserving discretisation and independent verification via LP.

## 4. Essential numerical experiments

- E0: 3x5 exact-trinomial toy; witness, convex-order test, exact LP lower/upper and entropic dual.
- E1: larger 1D grids from **constructive martingale Markov kernels**; observe changes in cost/errors as grid is refined while preserving feasibility.
- E2: sweep epsilon and grid independently. Record pricing bias to the *discrete* LP value and actual solver residuals.
- E3: custom martingale-aware Newton/coordinate algorithm vs L-BFGS; stop at matched numerical feasibility; profile iterations, wall time, and memory.
- E4: compare reference measures R and entropic regularisation sensitivity; document that different R select different couplings when epsilon is finite.
- E5: at least one model-generated path-dependent benchmark. Choose forward-start call in two maturities; optional Asian/lookback requires more than two monitored times.
- E6 optional: Heston-generated marginals, then multi-maturity or real SPX data with calendar-arbitrage repair.

## 5. Acceptance criteria

- LP primal residuals <= 1e-9 (toy), entropic conditional martingale and column residuals <= 1e-7 at every reported point; tighter where feasible.
- Enforce and report exact mean consistency, convex-order checks and witness feasibility.
- The known feasible coupling's price lies within exact LP bounds.
- Every reported regularised solution has payoff expectation inside the discrete LP interval within numerical error.
- Bias plots explicitly distinguish epsilon bias from discretisation bias.
- No future information/data leakage: option quotes and settlement conventions aligned for real-data experiments.
- Reproduction command and pinned requirements documented for final report.

## 6. Proposed six-week core schedule (part-time; extend as needed)

**Week 1**: financial prerequisites, formalise convex order, finite primal/dual, tiny LP test, versioned repository.

**Week 2 [COMPLETED, 11 Nov 2026]**: derived entropy dual, log-domain stable solver, analytic gradient and conditional-covariance Hessian; implemented damped Newton, gauge analysis, two-case benchmarks, feasible-correction diagnostics, 30 tests. See `WEEK2_RESULTS.md`.

**Week 3 [NEXT]**: extend to larger martingale-consistent grids; Hessian-vector/sparse approaches, condition-number diagnostics, and matched-tolerance solver comparisons.

**Week 4**: constructive higher-resolution marginals; independent grid/epsilon sweeps; residual and runtime plots.

**Week 5**: Heston or local-vol synthetic marginal generation and model-price containment; optional extra payoff or third maturity.

**Week 6**: technical paper, complete reproductions, CI/pytest, annotated figures, short CV entry and portfolio README.

**Stretch (2–4 weeks):** multimarginal structured algorithm or real option-chain calibration; neither required for core completion.

## 7. Publication-style output

Title: *Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing: A Numerical Investigation*

Sections: (1) Introduction and finance motivation; (2) Convex order, martingale couplings, primal/dual; (3) Entropic solver derivation; (4) Convex-order-preserving discretisation; (5) Numerical benchmarks; (6) Pricing experiments; (7) Failure modes and limitations; (8) Conclusion.

Minimum figures: (F1) coupling heatmaps LP vs entropy; (F2) bias vs epsilon; (F3) marginal/martingale residual vs epsilon; (F4) runtime scaling; (F5) grid refinement; (F6) optional conditional variance by x.

Minimum tables: (T1) benchmark problem and exact bounds; (T2) solver comparison/constraint residuals; (T3) two-way epsilon x grid error/cost table; (T4) optional model-specific vs robust interval.

**Final claim discipline:** evaluate originality after experiments, not before. A clean negative result is valid if the methodology is well tested.
