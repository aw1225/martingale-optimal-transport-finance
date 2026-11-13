# Week 8 — Lifted cellwise martingale relaxation for continuous price bounds

**Scope.** Two-time, one-dimensional, discounted, nonnegative martingales with prescribed marginal laws. We derive a rigorous *exact-arithmetic* outer approximation using extra information from the terminal quantisation cells. The code uses IEEE floats and HiGHS, so its numerical outputs are **not formal directed-rounding certificates**.

## 1. Base problem and established result

Let the marginal laws of integrable `X` and `Y` be `μ,ν`, with `μ ⪯cx ν`. For a coordinatewise Lipschitz payoff `Φ`, write

\[
L=\inf_{\pi\in\mathcal M(\mu,\nu)}\mathbb E_\pi[\Phi(X,Y)],\qquad
U=\sup_{\pi\in\mathcal M(\mu,\nu)}\mathbb E_\pi[\Phi(X,Y)].
\]

Independently barycentrically quantise `X` on cells `A_i` and `Y` on cells `B_j`:

\[
x_i=\mathbb E[X\mid A_i],\quad y_j=\mathbb E[Y\mid B_j],\qquad
\mu_i=\mathbb P(A_i),\quad \nu_j=\mathbb P(B_j).
\]

For any *original* continuous martingale coupling, its projection has masses
`γ_ij = P(A_i ∩ B_j)`. Week 7 derived the universal relaxation

\[
\sum_i\left|\sum_j(y_j-x_i)\gamma_{ij}\right|
\leq e_Y := \mathbb E_\nu|Y-q_Y(Y)|.
\]

The payoff projection error satisfies

\[
\big|\mathbb E\Phi(X,Y)-\mathbb E\Phi(q_X(X),q_Y(Y))\big|
\leq E_{\rm tr}:=L_X e_X+L_Ye_Y.
\]

Guo–Obłój (2019), *Annals of Applied Probability* 29(6), DOI: https://doi.org/10.1214/19-AAP1481, is the principal literature reference for discretisation with martingale relaxation and convergence. Our work is a specialisation, not a claim to replace the established theory.

## 2. Lifting: retain the terminal-cell signed quantisation residual

Define for each projected source–terminal cell

\[
\boxed{z_{ij}=\mathbb E[(y_j-Y)\mathbf 1_{A_i\cap B_j}]}.\tag{1}
\]

The following **exact identities** hold for *every* original continuous martingale coupling:

\[
\sum_i z_{ij}=\mathbb E[(y_j-Y)\mathbf 1_{B_j}]=0,\tag{2}
\]

\[
\sum_j z_{ij}=\mathbb E[(q_Y(Y)-Y)\mathbf 1_{A_i}]
=\sum_j(y_j-x_i)\gamma_{ij}.\tag{3}
\]

The last equality uses `E[Y−X | X]=0` and the barycentric identity
`E[(X−x_i)1_{A_i}]=0`. Both (2) and (3) are linear constraints on the
**augmented variables** `(γ,z)`.

To avoid confusion with the Week 7 global absolute-residual slacks, the
implementation calls the cell residuals `errors=e_ij` and retains
`slacks=z_i` for the global L1 budget.

## 3. Sharp capacity of one lognormal terminal bin

For an equiprobable terminal bin `B_j` of mass `ν_j=1/m`, the terminal quantile map is `Q_ν(u)` and the bin spans `u∈[j/m,(j+1)/m]`. Its barycentre is `y_j`. Let `a∈[0,ν_j]` be a hypothetical amount of projected mass assigned from one source state to terminal bin `j`.

Because `y_j−Q_ν(u)` decreases within the bin, the rearrangement inequality gives the **sharp** maximum signed error over all subsets of mass `a`:

\[
\boxed{U_j(a)=a y_j-\int_{j/m}^{j/m+a}Q_\nu(u)\,du}.\tag{4}
\]

The minimum is

\[
\boxed{L_j(a)=-U_j(\nu_j-a)}.\tag{5}
\]

Thus the continuous projection obeys

\[
\boxed{L_j(\gamma_{ij})\leq z_{ij}\leq U_j(\gamma_{ij})}.\tag{6}
\]

As `Q` is nondecreasing,

\[
U_j'(a)=y_j-Q_\nu(j/m+a),\qquad U_j''(a)=-Q_\nu'(j/m+a)\leq0
\]

at interior differentiability points. Therefore `U_j` is concave, `L_j` is convex. For *any* interior anchor `a₀`, their tangents provide globally valid linear outer constraints:

\[
z_{ij}\leq U_j(a_0)+U_j'(a_0)(\gamma_{ij}-a_0),\tag{7}
\]

\[
z_{ij}\geq L_j(a_0)+L_j'(a_0)(\gamma_{ij}-a_0).\tag{8}
\]

This direction matters: concave functions lie **below** their tangents, while convex functions lie **above** theirs. Adding multiple tangent inequalities tightens the polyhedral approximation while never eliminating a genuinely projected continuous martingale.

### Exact lognormal formulas (no numerical quadrature)

For `Y=s₀ exp(vZ−v²/2)`, `v=σ√T`, `Z~N(0,1)`, and `F=Φ_standard`:

\[
\int_{u_0}^{u_1}Q_\nu(u)\,du
=s_0\left[F(F^{-1}(u_1)-v)-F(F^{-1}(u_0)-v)\right].\tag{9}
\]

Hence (4) and its derivative are computed directly from normal CDF and inverse CDF functions, without sampling a particular joint law.

The signed subset residual also obeys

\[
|z_{ij}|\leq b_j:=\int_{B_j}(y_j-Y)^+\,d\nu
=\tfrac12\int_{B_j}|y_j-Y|\,d\nu.\tag{10}
\]

The factor 1/2 uses `E[(y_j−Y)1_Bj]=0`.

## 4. The lifted linear program

Let `\mathcal R^{\rm lifted}` consist of `(γ,z,s)` such that:

1. `γ≥0` has the discrete source and terminal marginals;
2. `Σ_i z_ij=0` for each terminal bin;
3. `Σ_j z_ij=Σ_j(y_j−x_i)γ_ij` for each source bin;
4. the global Week 7 mass-weighted L1 drift budget holds using `s_i≥0`;
5. box bounds `|z_ij|≤b_j` and tangent inequalities (7),(8) hold.

Every continuous martingale projection provides one feasible element (take
`γ=P(A_i∩B_j)` and `z` from (1)), so with exact LP extrema
`L_n^lift,U_n^lift`:

\[
\boxed{L_n^{\rm lift}-E_{\rm tr}\ \leq L\ \leq U\ \leq U_n^{\rm lift}+E_{\rm tr}}.\tag{11}
\]

Moreover, for identical marginal grids and any fixed payoff,

\[
L_n^{\rm global}\leq L_n^{\rm lift},\qquad
U_n^{\rm lift}\leq U_n^{\rm global}.\tag{12}
\]

For nested sets of tangent anchors, each additional cut can only strengthen the exact lifted relaxation.

### Convergence implication (conditional on established baseline hypotheses)

If the established global relaxed-LP scheme converges under a given set of marginal/moment/cost assumptions and the quantisation errors vanish, then the lifted extrema converge to the same continuous extrema. Indeed, for the lower problem

\[
L_n^{\rm global}\leq L_n^{\rm lift}\leq L+E_{\rm tr,n},
\]

and analogously

\[
U-E_{\rm tr,n}\leq U_n^{\rm lift}\leq U_n^{\rm global}.
\]

This is a **squeeze argument**, not a new general convergence rate. It does not assert a continuous-market numerical error rate from the measured plots.

## 5. Numerical dual protection, and what it is NOT

The lifted LP minimises `cᵀv` subject to `A_eq v=b`, `A_ub v≤d` and mixed bounds:
`γ≥0` (with `Σγ=1`), `|z_ij|≤b_j`, `s≥0` (with `Σs≤eY`). For any equality multipliers λ and nonpositive inequality multipliers η, set reduced costs

\[
r=c-A_{eq}^\top\lambda-A_{ub}^\top\eta.
\]

For any **feasible** `v`, weak duality plus variable bounds gives the exact-arithmetic inequality

\[
\boxed{c^\top v\geq
\lambda^\top b+\eta^\top d
+\min(0,\min r_\gamma)
-\sum_{ij}|r_{z,ij}|b_j
+e_Y\min(0,\min r_s).}\tag{13}
\]

The implementation uses (13) as a conservative numerical lower-bound audit, even if reported dual multipliers have small residuals. We test it against deliberately perturbed LP multipliers.

**Crucial limitation:** computing (4), (9), LP coefficients, reduced costs and final corrections in IEEE double precision is not mathematically equivalent to outward rounding or verified interval arithmetic. The program does *not* establish machine-certified continuous price intervals. A next-stage version would need validated interval enclosures for normal CDF/PPF and all LP coefficient/data errors, as well as interval-safe dual evaluation.

## 6. Empirical scope and evidence standards

- Payoffs: `(Y−X−0.04)+` and `(Y−X)+`.
- Marginals: lognormal Black–Scholes at `T₁=0.5`, `T₂=1`, `σ=0.23`, `S₀=1`.
- Grids: 4, 8, 16, 24, 32, 48 equiprobable bins at both maturities.
- Static cuts: 1, 3, 5 tangent anchors per cell; nested anchor sets.
- Baseline: Week 7 global mass-weighted martingale relaxation.
- Independent exact-known case: `X=Y` continuously, independently quantised at incompatible sizes 16 and 4.
- Results include outer interval width, LP constraint residual, numerical dual correction/gap, runtime and extra LP variable/inequality counts.

The lifted construction is an original *implementation and synthesis within this project*. We **make no claim of method novelty** without a dedicated review of closely related lifted/extended LP formulations.

## 7. Literature provenance

- Gaoyue Guo and Jan Obłój, *Computational methods for martingale optimal transport problems*, Annals of Applied Probability 29(6), 2019, DOI: 10.1214/19-AAP1481.
- Mathias Beiglböck and Nicolas Juillet, *On a problem of optimal transport under marginal martingale constraints*, Annals of Probability 44(1), 2016, DOI: 10.1214/14-AOP966.
- Stéphane Eckstein, Gaoyue Guo, Tongseok Lim and Jan Obłój, *Robust Pricing and Hedging of Options on Multiple Assets and Its Numerics*, SIAM Journal on Financial Mathematics, DOI: 10.1137/19M1286256.
