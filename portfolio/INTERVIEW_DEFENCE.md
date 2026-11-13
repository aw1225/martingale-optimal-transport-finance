# Technical interview defence — preparation list

A strong candidate should be able to derive and defend each item without merely quoting the report.

1. Prove convex order is necessary by conditional Jensen; explain why independently quantised marginals may fail it.
2. Derive the discrete MOT primal/dual Lagrangian and interpret $h_i$ as a dynamic hedge.
3. Derive the Gibbs-form entropy optimiser and explain how rowwise martingale restrictions alter Sinkhorn.
4. Distinguish the exact-martingale entropy problem from Tang's relaxed slack-entropy formulation; identify each regularisation parameter.
5. Derive the covariance Hessian and a Hessian–vector product, and explain the memory/scaling benefit.
6. Explain why a small dual gradient can hide a significant conditional martingale residual.
7. Prove the fixed-finite-grid KL regularisation-bias bound, and state clearly what it excludes.
8. Derive the half-Lipschitz projection allowance for $(Y-kX-K)^+$, including the mean-preservation assumption.
9. Show how projected continuous martingales satisfy relaxed finite drift constraints; handle rationally rounded barycentres.
10. Explain why terminal-bin capacity tangents and columnwise $L^1$ budgets are valid outer constraints.
11. Reproduce the exact weak-dual certificate logic and explain why an optimiser's 'success' flag is insufficient.
12. Explain the difference between a generating-model price, a continuous robust extremum, and a conservative outer interval.
13. Justify one negative result quantitatively: sparse fill-in, excessive tangent cuts or aggressive Hessian sparsification.
14. Explain the authorship/prior-art boundary: Guo–Obłój, De March, Tang et al., and how this project differs.

**Practical exercise:** rerun one benchmark locally, locate its CSV record, explain every column, and check the corresponding rational certificate independently.
