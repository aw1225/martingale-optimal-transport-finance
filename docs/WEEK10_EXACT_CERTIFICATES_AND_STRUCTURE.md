# Week 10 mathematical verification — exact rational certificates and LP structure

**Status:** independently checked *finite rational* linear-programming certificates, plus algebraically equivalent reduced formulations and **floating-point** lognormal benchmarks. This document does not certify transcendental lognormal prices by outward rounding.

## 1. Exact one-period MOT benchmark

Set

- Source states `x=(1/2, 1, 3/2)` with `mu=(1/4, 1/2, 1/4)`.
- Terminal states `y=(0, 1/2, 1, 3/2, 2)` with `nu=(1/8, 1/4, 1/4, 1/4, 1/8)`.
- Exotic payoff `phi(x,y)=(y-x-1/4)^+`.

A feasible martingale law is

```
        0   1/2   1   3/2   2
x=1/2  1/8   0   1/8   0     0
x=1     0   1/4   0    1/4   0
x=3/2   0    0   1/8   0     1/8
```

Let `s=+1` for lower pricing, `s=-1` for upper pricing. The signed primal LP minimises `sum_ij s*phi_ij*pi_ij` over `pi>=0`, exact marginals, and rowwise martingale constraints. Its dual maximises

`sum_i mu_i a_i + sum_j nu_j b_j`

subject to `a_i+b_j+h_i(y_j-x_i) <= s*phi_ij` for all `(i,j)`.

A floating-point solver proposes a vertex and dual multipliers. The verification stage converts candidates to exact rational numbers and *independently rechecks* every nonnegativity, equality, inequality and primal-versus-dual objective. This conversion is **not itself** an exact solver; the proof is the subsequent fraction-based verification.

The exact results are

- Lower price: `7/96 = 0.072916666...`.
- Upper price: `1/8 = 0.125`.

Both endpoints have independently checked optimal primal matrices and feasible semi-static dual hedges with exactly zero duality gaps. JSON contains all certificate entries, not just the final prices.

## 2. A rational counterexample to independent quantisation

Consider the parent martingale `X=Y` with uniform masses on `{0,1,2,3}`. Keep all four source states but quantise the terminal distribution into two barycentric bins with states `1/2` and `5/2`, each probability `1/2`.

The exact model is a martingale, but the projected marginals cannot support an *exact* martingale coupling. At strike `K=1/2`, the projected source has call price `9/8` while the projected terminal has call price `1`; this reverses the convex-order inequality.

The projected martingale residuals in source rows are exactly `(+1/8,-1/8,+1/8,-1/8)` and their total absolute mass is `delta=1/2`; the terminal barycentric quantisation has `e_Y=1/2`, whereas `e_X=0`.

For payoff `(Y-X-1/2)^+`, the true *parent* price is 0. The relaxed finite LP with `sum_i |m_i| <= 1/2` has exact rational extrema `0` and `3/16`. The refined call-projection allowance is `e_Y/2=1/4`, yielding the exact-arithmetic outer enclosure `[-1/4,7/16]`, which contains 0. The deliberately loose interval is useful for verification, not as an attractive price quote.

The signed relaxed LP dual has equality multipliers `a_i,b_j`, nonpositive upper-inequality multipliers `(eta_i^+,eta_i^-,eta_B)`, the payoff inequalities

`a_i+b_j+(eta_i^+-eta_i^-)(y_j-x_i) <= s*phi_ij`, 

and slack-variable inequalities

`-eta_i^+-eta_i^-+eta_B <= 0`. 

For each direction, exact rational primal and dual feasibility and objective equality are checked in `week10.py`.

## 3. Eliminating lifted terminal-residual variables

The Week 8 lifted LP uses joint masses `pi_ij`, signed latent residuals `e_ij`, and nonnegative total-drift slacks `z_i`, with

`sum_i e_ij=0` for every terminal bin `j` and

`sum_j e_ij = sum_j (y_j-x_i) pi_ij` for every source row `i`.

The terminal identity allows elimination of one source-indexed residual per terminal bin:

`e_{n,j} = -sum_{i=1}^{n-1} e_{i,j}`.

When the marginal means match, `sum_i m_i=E[Y_n]-E[X_n]=0`, so the *last* source residual identity follows from all earlier source identities and the terminal-bin sums. One terminal mass equation also follows from the other marginal equations. These omissions are exact in rational arithmetic provided both marginals have identical means.

**Crucial caveat:** all bounds and tangent inequalities on the eliminated `e_{n,j}` still need to be enforced after substitution. Those constraints become dense sums across source states. Variable reduction does not guarantee sparsity or lower wall time.

We implemented and compared:

1. `full`: original Week 8 formulation.
2. `drop_equalities`: remove two implied equality rows, retaining all variables.
3. `reduced`: eliminate `m` terminal-residual variables and replace their bounds with explicit linear inequalities.

All variants use the same call projection allowance and objective, and reconstruct full variables to verify *the original full matrix constraints* independently.

## 4. Numerical weak-duality corrections (not interval certificates)

To evaluate a signed lower bound from approximate dual multipliers, define a reduced-cost vector

`r = c - Aeq.T lambda - Aub.T eta`, with `eta<=0`.

Using `pi>=0`, `sum pi=1`, `|e_ij|<=E[|Y-y_j|1_Bj]/2`, `z>=0`, and `sum z <= e_Y`, we have the algebraic bound

`c.T v >= beq.T lambda + bub.T eta + min(0,min r_pi) - sum |r_eij|*box_j + min(0,min r_z)*e_Y`.

For the reduced coordinates, the bound uses only the explicitly retained `e_ij`. The eliminated final-row error box is represented by new LP inequalities.

**Floating-point warning:** the inequality is exact for *exact matrix coefficients and exact arithmetic*; finite precision in `Phi`, quantiles, CDFs, LP matrices, multipliers and corrections remains unbounded in the current lognormal implementation. Treat resulting decimals as numerical estimates of an exact-arithmetic enclosure, **not formal machine-verified enclosures**.

## 5. What a true continuous-price certificate would require

- Interval bounds on `Phi(z)`, inverse normal CDF quantiles, lognormal truncated moments and L1 errors.
- Directed-outward rounding of all primal constraints, objective and dual inequalities.
- An interval-safe (or exact rational) dual evaluator that accounts for coefficient uncertainty in every term.
- A feasibility/duality proof at the mathematical layer linking discretisation to continuous MOT.
- Independent reproduction under a rounding-aware environment, for example MPFR-based arithmetic or an exact-rational LP solver coupled to rigorous interval coefficient evaluation.

SoPlex provides exact rational LP capability, but exact rational LP solutions for rounded *approximations* to transcendental coefficients are insufficient until coefficient uncertainty is also enclosed. The v0.10 rational certificates are therefore a useful first validation level, not the final pricing certificate.
