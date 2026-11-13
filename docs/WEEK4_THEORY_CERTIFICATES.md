# Week 4 mathematical note: finite-grid price certificates, entropy bias and joint refinement

**Scope.** All statements here concern two *finite* marginals of a **discounted martingale price process**, with strictly positive probabilities. The experiments use synthetic, martingale-consistent marginals. Floating-point numerical results are not validated interval-arithmetic proofs.

## 1. The finite MOT problem and its two pricing directions

Let `x_i` and `y_j` be source and target state supports with probability masses `mu_i`, `nu_j`. Let `delta_ij=y_j-x_i`. The feasible couplings form

`M(mu,nu) = {pi >= 0 : sum_j pi_ij = mu_i, sum_i pi_ij = nu_j, sum_j delta_ij*pi_ij = 0 for all i}`.

For payoff `Phi_ij`, write `s=+1` for lower pricing and `s=-1` for upper pricing, and `c_ij=s*Phi_ij`. The two problems both take the form

`v_0(s) = min_{pi in M} sum_ij c_ij*pi_ij`.

The physical prices are `P_lower=v_0(+1)` and `P_upper=-v_0(-1)`.

The discounted martingale interpretation requires consistent treatment of deterministic rates/dividends before calibrating to quoted vanilla option prices.

## 2. A feasible LP-dual hedge directly from any entropic potentials

Choose **arbitrary finite** arrays `g_j` and `h_i`. In the existing gauge-fixed entropic dual we set `g_0=h_0=0`. Define

`a_i = min_j { c_ij - g_j - h_i*(y_j-x_i) }`.

Then, *pointwise on every node*,

`a_i + g_j + h_i*(y_j-x_i) <= c_ij`.

Multiply by any `pi in M(mu,nu)` and sum. The martingale term vanishes:

`sum_ij h_i*(y_j-x_i)*pi_ij = 0`.

Thus

`mu·a + nu·g <= sum_ij c_ij*pi_ij`, for **every** feasible martingale coupling.

This provides a **valid finite-grid dual lower bound for the signed cost** without requiring the Gibbs plan returned by our solver to be exactly feasible.

- For `s=+1` this is a static/dynamic **subhedge** of `Phi`, providing a lower bound on its robust lower price.
- For `s=-1`, changing the sign of all hedging coefficients gives a **superhedge** of `Phi`, providing an upper bound on the robust upper price.

Therefore two independent entropic solves (one in each pricing direction) produce a complete outer pricing interval

`[hedge_lower, hedge_upper]` containing the exact **finite-grid** MOT interval `[LP_lower, LP_upper]`.

The implementation in `mot_finance.week4.dual_hedge_from_potentials` computes and checks the minimum pathwise slack. This hedge construction is a general LP-duality fact; it is **not** a newly proved numerical theorem.

**Numerical caveat:** floating-point min/slack checks and HiGHS are numerically reliable diagnostics, not mathematically certified interval enclosures. For formal certification, use outward rounding and verified LP/interval methods.

## 3. Entropic optimisation and a finite-grid bias inequality

Fix the strictly positive product reference `R_ij=mu_i*nu_j` and positive `eps`. Define

`v_eps(s)=min_{pi in M}{ sum c*pi + eps*KL(pi||R) }`.

Let `pi_0` minimise the unregularised signed cost and let `pi_eps` minimise the entropy-regularised signed objective **exactly**, both on the same finite polytope. Because `pi_eps` is feasible,

`sum c*pi_eps >= sum c*pi_0`.

Optimality of `pi_eps` in the regularised problem gives

`sum c*pi_eps + eps*KL(pi_eps||R) <= sum c*pi_0 + eps*KL(pi_0||R)`.

Combining,

`0 <= sum c*(pi_eps-pi_0) <= eps*(KL(pi_0||R)-KL(pi_eps||R)) <= eps*KL(pi_0||R)`.

For the product reference and finite discrete marginals, `KL(pi||mu⊗nu)=I_pi(X;Y)`, the mutual information. Since `I(X;Y)<=min(H(mu),H(nu))`,

**Theoretical bound for the exactly feasible, exactly optimal entropic plan:**

`0 <= signed_payoff_bias <= eps*KL(pi_0||mu⊗nu) <= eps*min(H(mu),H(nu))`.

Both the *LP-specific* bound and the *universal* bound are recorded. The LP-specific one requires knowing a finite-grid LP optimiser; the universal one needs only the marginals.

### What this theorem does NOT imply

The raw Gibbs coupling from an iterative solver has exact row masses but may retain nonzero column/martingale residuals. Its payoff can lie slightly outside the true MOT interval. The inequality above is NOT automatically a numerical-error guarantee for this infeasible output. Our benchmark checks its residuals separately, and the small-grid experiments project the Gibbs plan back onto the feasible polytope to compare a true feasible entropy-primal value against the entropic dual lower value.

## 4. Deriving a resolution-dependent epsilon budget

Let `h=Delta x`. A mathematically motivated policy is

`eps(h) = theta*h / min(H(mu_h), H(nu_h))`, `theta=0.12` in the reported experiments.

The preceding bound immediately gives

`0 <= signed payoff bias <= theta*h`

for the **exact entropic minimiser at that discrete resolution**.

This is a finite-grid regularisation-bias budget, **not a proof** that the discrete MOT prices converge to the unknown continuous pricing bounds at order `h`. That second statement would require a separate approximation theorem and assumptions on the payoff and marginal discretisation. In particular, the independently induced target marginals change as grids change.

We compare the entropy-budget policy with fixed `eps=.0075` and two simpler policies `eps=0.24h` and `eps=0.12h`.

## 5. Three different error mechanisms

Denote the exact finite-grid price by `P_N` and the (unknown) continuous price by `P_*`. For a numerically estimated payoff `P_(N,eps,num)`, the triangle inequality yields

`|P_(N,eps,num) - P_*| <= |P_(N,eps,num) - P_N| + |P_N-P_*|`.

When the numerical entropic plan is (approximately) feasible, the first difference contains entropy-selection bias and solver error. The second is the **continuous discretisation error**, which we have **not certified**. We use a finest-grid LP price only as an *empirical comparison*, never as an exact continuous value.

For truly rigorous decomposition of numerical error, one must derive certified near-feasibility corrections and perturbation bounds, or work with verified primal and dual enclosures. Our project currently offers numerical rather than formal interval certificates.

## 6. Exactly priced martingale payoff: quadratic increments

For any martingale coupling,

`E[(Y-X)^2]=E[Y^2]-2E[XY]+E[X^2]`.

But `E[XY]=E[X E(Y|X)]=E[X^2]`, therefore

`E[(Y-X)^2]=E[Y^2]-E[X^2]`.

Consequently the lower and upper exact MOT prices **coincide**. This is a useful independent test: the price follows entirely from the marginals, irrespective of the coupling. Our LP solvers match the analytical value to machine precision across tested grids.

**Surprising observation:** generic entropy-derived superhedges/subhedges need not become *immediately tight* even when the true MOT interval has zero width. Correct pricing and tightness of a particular dual certificate are different concepts.

## 7. Small-grid entropy primal–dual diagnostic

The row-normalised dual computes a lower bound `d_eps` on the *signed regularised* primal. A separately **feasible** projected coupling `q` has objective

`p_eps(q)=s*<Phi,q> + eps*KL(q||mu⊗nu)`.

Then `p_eps(q)-d_eps>=0` in exact arithmetic. For 5×7, 9×13 and 17×25 cases we compute these numerically and record every projected equality residual. The observed tiny *negative* gaps (order 1e-12) are explicitly treated as finite-precision error, **not** an impossible negative mathematical gap nor a formal enclosure.

## 8. Source context

- Guo & Obłój, *Computational methods for martingale optimal transport problems*, Annals of Applied Probability 29(6), 2019: https://doi.org/10.1214/19-AAP1481 . Particularly relevant for convex-order-preserving discretisation and convergence assumptions.
- Tang, Shavlovsky, Rahmanian, Xiao & Ying, *An efficient algorithm for entropic optimal transport under martingale-type constraints*, Research in the Mathematical Sciences, July 2026: https://doi.org/10.1007/s40687-026-00637-8 . Relevant state-of-the-art comparison, not claimed novelty.
