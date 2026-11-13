# Portfolio summary — Mathematical Finance / Financial Engineering

**Project:** Martingale Optimal Transport for Robust Derivative Pricing: Entropic Algorithms and Verified Continuous Bounds

**Status:** Independent research portfolio, v0.16 working report. Not a journal publication, sponsored engagement, or original-theorem claim.

**Short CV description (use only if representing completed work):**

> Developed a computational martingale optimal-transport framework for model-independent derivative pricing, implementing entropic dual solvers, alternating Sinkhorn–Newton and sparse Newton methods, and rationally verified continuous-price outer bounds for lognormal and Bachelier marginals. Benchmarked solver convergence, conditioning, martingale-feasibility residuals and discretisation/regularisation error; packaged 335 regression tests and independent dual-certificate verification.

**Two-bullet version:**

- Derived and implemented finite-state martingale optimal transport, dual semi-static hedging, entropy regularisation and matched-objective Newton/Sinkhorn numerical methods; independently checked exact gradients, Hessians and constraint residuals.
- Constructed and verified conservative derivative-price intervals under Black–Scholes and Bachelier marginals using rational Gaussian enclosures, lifted cellwise moment constraints and exact-arithmetic LP dual certificates; documented accuracy–runtime trade-offs.

**Why it is financially relevant:** without a uniquely specified dependence law between maturities, vanilla-option-implied marginals do not determine an exotic payoff price. MOT gives model-independent lower/upper prices. The computational methods estimate or enclose those prices and make the modelling and numerical uncertainty visible.

**What this does not claim:** profitable strategy, real-market calibration, production-grade derivatives library, publication, or previously undiscovered MOT algorithm.

**Research affiliation wording:** independent personal project, drawing on literature from mathematical finance including Beiglböck–Henry-Labordère–Penkner, Guo–Obłój, De March, Tang et al., and subsequent entropic MOT work. It has no formal institutional affiliation.
