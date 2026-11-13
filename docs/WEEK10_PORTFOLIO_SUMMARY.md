# Portfolio research brief — Martingale Optimal Transport (working result)

**Working title:** Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing

**Field:** computational financial mathematics, robust derivatives pricing, convex optimisation, numerical linear algebra.

**Research question:** How can discrete martingale-transport and entropically regularised algorithms be combined with mathematically justified continuous-marginal approximations while keeping numerical error and computational cost auditable?

**Current results (v0.10):**

- Implemented finite-state MOT primal/dual linear programmes, entropy-regularised dual methods (L-BFGS, damped Newton, Newton–CG), martingale-preserving GBM discretisations, relaxed and lifted continuous-price outer approximations.
- Derived and tested a mean-preserving call-payoff projection allowance and added binwise moment constraints to tighten the relaxed finite LP.
- Built independent *exact rational* primal–dual certificates for a nontrivial finite MOT derivative: lower price 7/96 and upper price 1/8.
- Independently certified (using fractions) a projected martingale example where asymmetric quantisation breaks convex order but a relaxed LP remains feasible.
- Compared full, redundant-equality-reduced and residual-eliminated lifted LPs over 42 repeated timing configurations; variable elimination preserves prices but does not consistently improve wall time because it increases inequality matrix fill-in.
- Maintained 241 automated passing tests, a five-page working paper, reproducible data files and plots.

**Important limitations:** continuous lognormal price decimals are not outward-rounded formal certificates. All results so far are based on synthetic/model-generated marginals; no real option quotes or novel-theorem claims. The working note has not been peer-reviewed.

**Suggested CV description (only after independent reproduction):**

*Independent Computational Financial Mathematics Research — Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing.* Developed entropic Newton–Krylov and linear-programming methods for robust exotic-option pricing; derived finite-marginal projection error bounds and verified exact rational primal–dual hedge certificates; benchmarked sparse LP formulations and numerical stability across discretisation scales.
