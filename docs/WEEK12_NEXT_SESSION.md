# Week 13 plan — moving beyond one certified relaxation

1. Replace the universal per-cell bound `|w_ij| <= global E|Y-q(Y)|` with **exactly certified binwise bounds** from truncated lognormal moments, and remeasure residual-correction losses.
2. Benchmark two/three rational tangent anchors with fully audited coefficients against the one-anchor baseline. Different certificate quality must be compared at matched wall time, not simply solver iterations.
3. Investigate interval LP support using a second independent arithmetic backend or exact LP verification library, ideally also validating all rational Gaussian enclosure routines.
4. Widen the financial testbed to a non-lognormal convex-order pair and forward-start strike families while retaining an exact/rigorous inclusion oracle.
5. Review existing research in robust pricing with uncertain vanilla bid/ask quotes, as a future practical extension; this is outside v0.12.
6. Upgrade the manuscript's empirical section and conduct an external literature audit before making a submission claim.
