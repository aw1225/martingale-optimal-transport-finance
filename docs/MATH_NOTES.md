# Derivations — Discrete Entropic Martingale Optimal Transport

## 1. Financial framework

Let X and Y be the value of a *discounted, tradable, dividend-adjusted* asset at 0<T1<T2 under a risk-neutral measure Q. Then E_Q[Y|X] = X (the martingale condition). In the first experiments we use **zero interest and no dividends**, so we can directly take X and Y as synthetic underlying prices. When moving to market options, use the correct tradable discounted process / forward adjustment before applying this condition.

Known vanilla prices at each maturity constrain the marginal distributions mu=Law(X), nu=Law(Y). The dependence is not determined by the marginals. A path-dependent payoff Phi(X,Y) can therefore have different expectations under different valid martingale couplings.

**Critical sanity check:** A payoff depending only on Y has a price fixed by nu. It therefore cannot generate non-trivial MOT bounds. The toy test uses Phi(X,Y)=max(Y-X,0).

## 2. Convex order and existence

For any convex function phi, conditional Jensen's inequality yields:

E[phi(Y)] >= E[phi(E[Y|X])] = E[phi(X)].

Thus mu <=cx nu (convex order). In 1D with finite first moments, Strassen's theorem says this condition is also sufficient for a martingale coupling to exist. Finite probability measures are in convex order exactly when their means agree and E[(X-K)+] <= E[(Y-K)+] for every strike K. It suffices to check all union-support knots for finite distributions (because the difference of the call functions is piecewise linear).

**Discretisation risk:** Independently interpolating marginals onto grids may destroy convex order. The first dataset uses a constructive martingale transition, so feasibility is known *a priori*.

## 3. Primal and semi-static hedge dual

Let x_i, i=1..m, and y_j, j=1..n, have probabilities mu_i and nu_j. Define d_ij=y_j-x_i. A martingale coupling is a nonnegative matrix pi satisfying

sum_j pi_ij=mu_i,   sum_i pi_ij=nu_j,    sum_j d_ij pi_ij=0 for every i.

The **lower** and **upper** price bounds are

L=min_pi sum_ij pi_ij Phi_ij ;  U=max_pi sum_ij pi_ij Phi_ij.

The lower LP dual is

max_(a_i,b_j,h_i) sum_i mu_i a_i + sum_j nu_j b_j,
subject to a_i + b_j + h_i(y_j-x_i) <= Phi_ij for all i,j.

The upper LP dual is the same with `min` and inequality `>=`.

Interpretation: a_i and b_j are portfolios of maturity-specific static claims and h_i is the number of discounted-asset shares held between T1 and T2, contingent on X=x_i. Thus the dual inequalities are **pathwise sub-/super-hedges**. At finite dimension, feasible primal/dual LPs obey strong duality; the HiGHS solution provides a computational certificate for these inequalities.

## 4. Entropic primal, row-normalised dual and gradient

Set positive reference R_ij=mu_i*nu_j, and signed cost c_ij=s*Phi_ij with s=+1 (lower) or s=-1 (upper).

Minimize over the same martingale couplings:

J_eps(pi)=sum_ij c_ij*pi_ij + eps*sum_ij pi_ij*log(pi_ij / R_ij).

Introduce column multipliers g_j, row-wise martingale multipliers h_i, and eliminate row constraints analytically. The optimum has exponential form:

pi_ij = mu_i * exp(a_ij - logsumexp_k(a_ik)),

a_ij=log(nu_j)+(g_j+h_i*(y_j-x_i)-c_ij)/eps.

The smooth convex dual to **minimise** is

F(g,h)=eps*sum_i mu_i*log(sum_j nu_j*exp((g_j+h_i*d_ij-c_ij)/eps)) - sum_j nu_j*g_j.

The gradient is:

dF/dg_j = sum_i pi_ij - nu_j,

dF/dh_i = sum_j pi_ij*(y_j-x_i).

Therefore dual stationarity enforces exactly the missing columns and conditional moment constraints. In implementation use stable logsumexp and fix both additive/affine gauges g_0=h_0=0; the missing first row's martingale equation is implied by the other rows and matching both marginal means.

The **regularised objective** J_eps(pi_eps) is NOT the same as the economically relevant expected payoff E_pi_eps[Phi]. Neither generally equals the exact LP bound. For the upper bound we minimise `-Phi+eps KL` and report `+E_pi_eps[Phi]`.

## 5. A rigorous finite-grid bias envelope

For a positive probability reference R, KL(pi||R) >= 0. Let pi_0 be an optimiser of the unregularised signed-cost LP, and pi_eps minimise signed cost + eps KL over the same feasible set. By optimality,

E_pi_eps[c]+eps KL(pi_eps||R) <= E_pi_0[c]+eps KL(pi_0||R).

As KL(pi_eps||R)>=0 and pi_0 minimises E[c],

0 <= E_pi_eps[c] - E_pi_0[c] <= eps KL(pi_0||R).

For the upper problem, c=-Phi, so this means

0 <= U - E_pi_eps[Phi] <= eps KL(pi_0^upper || R).

For the lower problem:

0 <= E_pi_eps[Phi] - L <= eps KL(pi_0^lower || R).

These are finite-grid theoretical *upper envelopes* for entropic pricing bias, assuming exact feasibility and exact solver convergence. Report numerical constraint tolerances and numerical optimization errors separately. This bound generally does not determine the observed asymptotic rate; it is just a rigorous worst-case bound.

## 6. Pricing experiment interpretation

- The LP bounds apply to the chosen *discretized* marginal distributions, not automatically the underlying continuous-market marginals.
- E_pi_eps[Phi] approaches the relevant LP optimum as eps tends to zero, but the reference R changes the regularised coupling at finite eps.
- If the numerical solver produces a payoff a few 1e-11 outside an LP interval, this can be rounding/constraint error; do not treat it as an economic arbitrage.
- Conditional variance Var(Y|X=x_i) captures uncertainty under an admissible martingale coupling; it is not automatically a uniquely identified local-volatility function, since different martingale couplings share the same marginals.

## 7. Next derivations

- Work out the dual Hessian as the row-weighted conditional covariance of the exponential-family sufficient statistics, divided by eps.
- Implement safeguarded Newton / quasi-Newton with gauge handling and damping.
- Establish how to construct sequences of martingale-consistent grid refinements, keeping epsilon and h errors conceptually separate.
- Extend to dynamic multi-marginal constraints before attempting continuous path-space Schrödinger bridges.
