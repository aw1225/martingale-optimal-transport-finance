# Week 6 carry-forward: toward continuous-marginal MOT bounds

## Current reliable baseline

- Code and reports version v0.6 (12 Nov 2026).
- 146 tests pass; Week 1–5 tests remain unchanged.
- `src/mot_finance/week6.py` produces exact conditional-Gaussian-bin martingale couplings with explicit continuous GBM L² approximation bounds.
- `experiments/06_continuous_marginals.py` runs 42 finite-grid LP extrema, 40 entropic Newton–CG scenarios, 30 high-resolution continuous-model diagnostics and six figures.

## Mathematical distinction to preserve

The analysis proves the chosen *model-specific projected GBM* payoff converges to the continuous GBM price. The finite LP interval formed from projected model-induced marginals is **not yet** certified to converge to the true robust interval over all couplings of the continuous marginals. Neither an observed bound trend nor decreasing W₂ marginal error suffices alone for a rigorous claim without MOT stability assumptions.

## Week 7 plan

1. Read Guo & Obłój (2019), Annals of Applied Probability 29(6), and identify the exact applicable martingale-preserving discretisation theorem and support/tail conditions.
2. Implement a second independently justified discretisation, or relaxed martingale feasibility LP with certified ε(n) linked to marginal Wasserstein errors.
3. Compare the exact-witness quantizer (Week 6) against the literature-theoretic convergent scheme on lognormal marginals and at least one non-GBM martingale family.
4. Establish a **continuous-target reference** using a high-resolution discretisation with error bounds or a known analytical extremal case; do not pretend a numerical plateau is a theorem.
5. Extend semi-static hedge diagnostics to interpret dual prices under marginal perturbations, and maintain an explicit decomposition of discretization/regularization/solver error.
6. Preserve the 146-test suite and create new negative tests for independent marginal quantisation violating convex order.

## Input from user

No input needed for theory and synthetic experiments. Real options chains, publishing to GitHub or connecting to academic databases would require a choice or source access later.
