# From Week 4 to Week 5: the next mathematically meaningful steps

Week 4 establishes a reproducible finite-grid benchmark with multiple exotics, dual hedging inequalities, an entropy bias envelope, 160 tolerance-checked solves and analytically known martingale control pricing. It does **not** prove a continuous-grid convergence theorem or an algorithmic novelty claim.

## Suggested primary Week 5 objective

A **financial calibration benchmark** with marginals induced by a known risk-neutral stochastic model. Start with a lognormal martingale model on a bounded grid and verify convex order and truncation error, then use correlated stochastic volatility (Heston) only once the baseline passes. Compare the price of the path-dependent forward-start option under the generating joint law with exact finite MOT bounds computed from the same induced marginals.

## Concrete tests

- Derive and implement a discounted martingale transition, with documented rate/dividend assumptions.
- For each pair of maturities, construct target marginals by **the actual martingale joint law**; do not use independent numerical smoothing that destroys convex order.
- Price three nontrivial path-dependent payoffs under the generating model and by MOT upper/lower LP.
- Separate option-model-specific joint-law pricing error, finite-grid robust MOT error and entropy regularisation/solver error.
- Reconstruct a semi-static hedge from the MOT dual and check the pathwise inequality under every finite state pair.
- Investigate conditional variance `Var(Y|X=x)` for entropy-selected versus model-generated couplings, without implying this variance is unique across all martingale couplings.

## Optional mathematical extension

Multimarginal martingale MOT for Asian/lookback options, following structured algorithms in Engström–Källblad–Karlsson (2025). This would require another order of numerical complexity and should follow—not precede—the two-marginal financial benchmark.

## Inputs from user

None are needed for synthetic/data-free mathematical experiments. Prior to spending effort on real historical option chains, decide which market, access rights and data budget are available. Publishing to the user's own GitHub requires an explicit request and account connection; the code is currently supplied as a downloadable archive.
