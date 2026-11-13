# Week 12 — Exact-rational verification of a lifted continuous-MOT relaxation

**Scope:** One discounted asset, two maturities, Black–Scholes *marginal distributions* (not a prescribed joint model), payoff `(Y − X − 1/25)^+`, equiprobability lognormal quantile cells. We prove valid **outer** price inequalities under exact mathematical inputs; our implementation reconstructs input bounds and weak LP duals in rational arithmetic. This is a computational verification result, not an assertion of new MOT theory or a formal proof-assistant proof.

## 1. Why Week 8's equations cannot be copied verbatim

Write the exact barycentric node of source bin `A_i` as `a_i=E[X|A_i]` and the exact terminal node of bin `B_j` as `b_j=E[Y|B_j]`. In Week 11, these irrational values are replaced with rational `x_i,y_j` satisfying certified errors `|x_i-a_i|<=d_i^X`, `|y_j-b_j|<=d_j^Y`. The marginal masses are exactly `mu_i=1/n`, `nu_j=1/m`.

For any admissible **continuous** martingale `(X,Y)`, define projected cell mass and signed terminal residual

```
pi_ij = P(X in A_i, Y in B_j),
w_ij  = E[(y_j-Y) 1_{X in A_i,Y in B_j}].
```

Then, **without any numerical approximation**,

```
sum_i w_ij = nu_j (y_j-b_j),
sum_j w_ij - sum_j (y_j-x_i) pi_ij = mu_i(x_i-a_i).
```

Hence the correct rounded-node relaxation is

```
|sum_i w_ij| <= nu_j d_j^Y,
|sum_j w_ij - sum_j (y_j-x_i) pi_ij| <= mu_i d_i^X.
```

Using exact equalities here (as in the original float-node Week 8 formulation) would wrongly exclude some true continuous martingales and invalidate a continuum certificate.

The older global bound remains valid:

```
drift_i := sum_j(y_j-x_i) pi_ij,
sum_i |drift_i| <= E|Y-q_Y(Y)| + sum_i mu_i d_i^X = Delta.
```

The proof uses the martingale identity `E[(Y-X)1_{A_i}]=0`, followed by the triangle inequality. Our Week 11 `first_abs_upper` already bounds `E|Y-q_Y(Y)|` **including rational rounding of terminal nodes**.

## 2. Certified terminal-bin capacity functions

For terminal quantile function `Q(u)=exp(v Phi^{-1}(u)-v^2/2)`, bin `j` has `l=j/m`, `r=(j+1)/m`, and rational nominal node `y_j`. For an amount `a` of mass assigned to a source cell, monotone rearrangement gives sharp extrema of the signed residual:

```
U_j(a) = y_j a - integral_l^{l+a} Q(u) du,
L_j(a) = y_j a - integral_{r-a}^r Q(u) du.
```

They are respectively concave and convex and obey

```
U'_j(a) = y_j - Q(l+a),
L'_j(a) = y_j - Q(r-a).
```

For lognormal `Y`, the truncated first moment has the closed form

```
M(p) = integral_0^p Q(u)du = Phi(Phi^{-1}(p)-v),
M(0)=0, M(1)=1.
```

Our Week 11 rational Gaussian evaluator supplies rigorous enclosures for `M(p)` and `Q(p)` by bisection, Taylor bounds and directed integer rounding. Consequently at anchor `a0=f/m`, with exact capacity value `V(a0)` and slope `s(a0)`, we enclose

```
V_lower <= V(a0) <= V_upper,
s_lower <= s(a0) <= s_upper.
```

Choose rational slope `s0` and set `rho=max(|s0-s_lower|,|s0-s_upper|)`, `R=max(a0,1/m-a0)`. Conservative tangent intercepts are

```
B_upper = ceil_rational(V_upper - s0 a0 + rho R),
B_lower = floor_rational(V_lower - s0 a0 - rho R).
```

For all `a` in `[0,1/m]`, the exact concavity/convexity tangents imply

```
w_ij <= s0 pi_ij + B_upper,
w_ij >= s0 pi_ij + B_lower.
```

Every coefficient and intercept of the **assembled finite LP** is rational. The extra `rho R` term protects the bound even though the slope was rationally approximated. The certificate does not trust SciPy evaluations of the normal CDF/PPF.

## 3. Full lifted LP and known box bounds

The variable vector consists of

```
v=(pi_ij, w_ij, s_i),
pi_ij >=0,  |w_ij| <= e_Y,  s_i>=0.
```

The LP imposes exact row and terminal masses, two-sided rounded source and terminal residual inequalities, global `|drift_i|<=s_i`, `sum s_i<=Delta`, and the rational capacity tangents. The global `e_Y` bounds every `|w_ij|` because every cell contributes to the total terminal absolute quantisation error:

```
|w_ij| <= E[ |y_j-Y| 1_{A_i,B_j} ] <= E[|Y-q_Y(Y)|] <= e_Y.
```

This box bound is deliberately conservative; a sharper **certified per-bin** box could be a future extension.

For the cash-increment call we inherit the Week 11 rigorously justified payoff projection allowance

```
A = (e_Y + e_X + |mean mismatch|)/2.
```

Thus a relaxed lower/upper exact LP yields a continuous-price outer enclosure after subtracting/adding `A`.

## 4. Rational weak-dual audit with multiplier correction

Write the signed LP as

```
min c^T v  subject to  Ev=b,  Av<=d,  pi>=0, |w_ij|<=e_Y,
                               s>=0, sum_i s_i<=Delta, sum_ij pi_ij=1.
```

Given **arbitrary rational** equality multipliers `lambda`, and **nonpositive rational** inequality multipliers `eta`, define

```
r = c - E^T lambda - A^T eta.
```

For any feasible `v`, weak duality and the variable bounds give the exact inequality

```
c^T v >= lambda^T b + eta^T d
         + min(0, min_{ij} r_pi,ij)
         - e_Y sum_{ij} |r_w,ij|
         + Delta min(0, min_i r_s,i).
```

The important point is that no exact dual feasibility of the reduced costs is required. A poor proposed multiplier merely produces a weaker bound. We use floating-point HiGHS **only to propose** the multipliers, rationalise them, and recompute every coefficient and every correction in `fractions.Fraction`. This produces rigorous rational lower bounds for the signed LP objective, conditional on the stated input Gaussian inequalities. Apply the Week 11 projection allowance to obtain continuous financial outer bounds.

**Verifier independence.** `python -S scripts/verify_week12_certificates.py` uses the Python standard library alone. It reconstructs rational Gaussian bounds and the whole LP, checks signed multiplier restrictions, recomputes the weak-dual correction and outward-rounded endpoints, and rejects altered manifests or a changed exact-arithmetic source digest. This is an *auditable computational proof chain*, not a proof assistant or a guarantee that the human mathematical derivation is free of mistakes.

## 5. What can and cannot be inferred

- Any exact continuous martingale with the stated lognormal marginals projects to a feasible point of our rational lifted LP by construction; its true cash-increment price lies within the reported rational envelope.
- The lifted LP retains the valid **global relaxation** plus extra conservative conditions, so in exact arithmetic its *optimised* price interval cannot be wider than the global LP's. Our **computed** weak-dual envelopes are conservative and do not have to maintain nesting for every choice of approximate multipliers; nesting happens in the tested cases and is independently checked.
- Increasing the grid resolution can tighten the observed outer interval, but neither the experiment nor its fractions checker proves an asymptotic rate of convergence of the *individual continuous extremal MOT values*.
- Exact rational coefficient verification does not establish that the particular lifted relaxation is mathematically new; it is an independently implemented synthesis of earlier marginal approximation and martingale transport theory.
- Proved outward-rounded decimals are numerical consequences of the model assumptions and source code; they are not market quotes, implied volatilities or precision claims about observed markets.

## References (verified bibliographic leads)

- Guo and Obłój, *Computational Methods for Martingale Optimal Transport Problems*, Annals of Applied Probability 29(6), 2019, DOI 10.1214/19-AAP1481. https://doi.org/10.1214/19-AAP1481
- Eckstein, Guo, Lim and Obłój, *Robust Pricing and Hedging of Options on Multiple Assets and Its Numerics*, SIAM J Financial Mathematics 12(1), 2021. https://doi.org/10.1137/19M1286256
- Beiglböck and Juillet, *Shadow couplings*, Transactions AMS 374, 2021. https://doi.org/10.1090/tran/8380
