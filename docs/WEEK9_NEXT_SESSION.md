# Week 10 priorities

1. **Reduce actual LP compute cost**: prototype reduced variable elimination (terminal signed-residual column sum), a reusable LP matrix structure, solver basis/warm starts if supported, and a fair time-to-precision comparison. Do not claim speed-ups from a single benchmark.
2. **Discretisation improvements beyond the factor-two inequality**: examine quantile-grid allocation / adaptive refinement near exercise boundaries and numerical stability at low-probability tail bins. Preserve guaranteed outer containment.
3. **Formal certification gap**: construct a toy rational-data MOT LP whose dual can be checked exactly, then port its methodology to outward-rounded lognormal CDF and inverse-CDF coefficients using verified interval arithmetic. Until coefficient uncertainty is bounded, do not call floats certified.
4. **Reconcile with entropic solver**: compare inner model prices from martingale-preserving quantisation with continuous outer bounds from independent quantisation; make the two approximations visually distinct.
5. **Publication planning**: tighten the working manuscript, audit novelty against computational martingale OT, and consider reaching out to a mathematical-finance researcher only after mathematical notes and representative runs are polished.
