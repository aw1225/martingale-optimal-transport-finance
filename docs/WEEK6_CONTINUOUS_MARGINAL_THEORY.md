# Week 6 — Martingale-Preserving Quantisation of Continuous Black–Scholes Marginals

**Status:** independently implemented and numerically tested on 12 November 2026.  
**Scope:** zero-carry/zero-rate discounted GBM, two maturities, synthetic reference model, finite-grid MOT.  
**Do not interpret any discrete LP bound as a certified continuous-marginal bound.**

## 1. Continuous model and the numerical problem

Under the risk-neutral measure, work with the discounted price process

\[
S_t=S_0\exp(\sigma W_t-\tfrac12\sigma^2t), \quad S_0>0,\quad \sigma>0.
\]

For \(0<T_1<T_2\) put \(X=S_{T_1}\), \(Y=S_{T_2}\) and \(\tau=T_2-T_1\). The two random variables have lognormal marginal distributions with common mean \(S_0\), and \(\mathbb E[Y\mid X]=X\). An arbitrary independent discretisation of the two marginal distributions need not preserve convex order and may make the exact finite MOT linear program infeasible.

Here we instead quantise the *joint generating Brownian increments*, and then **induce** both discrete marginals from the joint model. This is a computational construction, not a new theorem about martingale transport.

## 2. Exact Gaussian-bin conditional expectations

Let \(Z\sim N(0,1)\), and set

\[
L_v(Z)=\exp(vZ-\tfrac12 v^2),\qquad v>0.
\]

Define equal-probability quantile boundaries \(z_i=\Phi^{-1}(i/n)\) for \(i=0,\dots,n\) (including \(-\infty,+\infty\)). Let \(B_i=(z_{i-1},z_i]\). The bin probability is \(p_i=1/n\), and the **exact conditional bin mean** is

\[
\boxed{a_i(v,n)=\mathbb E[L_v(Z)\mid Z\in B_i]
  =n\left[\Phi(z_i-v)-\Phi(z_{i-1}-v)\right].}
\]

To derive this, complete the square:

\[
 e^{vz-v^2/2}\phi(z)=\phi(z-v),
\]

which gives \(\mathbb E[L_v 1_{B_i}]=\Phi(z_i-v)-\Phi(z_{i-1}-v)\). Summing over the bins telescopes:

\[
\sum_i p_i a_i(v,n)=1.
\]

Unlike bin midpoints, conditional expectations therefore preserve the first moment of the lognormal factor exactly in real arithmetic.

## 3. Joint construction and exact martingale property

Write the two independent factors as

\[
X=S_0L_{\sigma\sqrt{T_1}}(Z_1),\quad
Y=XL_{\sigma\sqrt{\tau}}(Z_2),\quad Z_1\perp Z_2.
\]

For quantile-bin indices \(I=\mathrm{bin}(Z_1)\), \(J=\mathrm{bin}(Z_2)\), define

\[
X_n=S_0a_I(\sigma\sqrt{T_1},n),\qquad
M_m=a_J(\sigma\sqrt{\tau},m),\qquad
Y_{n,m}=X_nM_m.
\]

Then \(\mathcal G_1=\sigma(I)\subset\mathcal G_2=\sigma(I,J)\), and independence gives

\[
X_n=\mathbb E[X\mid\mathcal G_1],\qquad
Y_{n,m}=\mathbb E[Y\mid\mathcal G_2].
\]

Consequently

\[
\mathbb E[Y_{n,m}\mid\mathcal G_1]
=\mathbb E[Y\mid\mathcal G_1]
=\mathbb E[X\mid\mathcal G_1]=X_n.
\]

Since \(X_n\) is \(\mathcal G_1\)-measurable, also \(\mathbb E[Y_{n,m}\mid X_n]=X_n\). The witness coupling is initially supported on the \(nm\) states \(y_{ij}=x_i m_j\) with mass \(\pi_{i,(i,j)}=1/(nm)\). Coincident terminal locations are merged by summing mass, producing one common terminal-state support for the LP. The finite-state probability law satisfies

\[
\sum_j\pi_{ij}=\mu_i,\quad
\sum_i\pi_{ij}=\nu_j,\quad
\sum_j (y_j-x_i)\pi_{ij}=0,
\]

up to floating-point roundoff. By conditional Jensen, the induced discrete marginals obey \(\mu_n\preceq_{\mathrm{cx}}\nu_{n,m}\).

**Important nuance:** The terminal atoms \(y_{ij}\) originate from product increments, not from separately quantising the terminal lognormal marginal. This is *why* feasibility is preserved.

## 4. Analytical L² discretisation and Wasserstein controls

Since conditional expectation is an orthogonal projection in \(L^2\),

\[
\mathbb E[(X-X_n)^2]=\mathbb E[X^2]-\mathbb E[X_n^2],\quad
\mathbb E[(Y-Y_{n,m})^2]=\mathbb E[Y^2]-\mathbb E[Y_{n,m}^2].
\]

For GBM,

\[
\mathbb E[X^2]=S_0^2e^{\sigma^2T_1},\quad
\mathbb E[Y^2]=S_0^2e^{\sigma^2T_2}.
\]

Therefore the **explicit coupling** from \((X,Y)\) to \((X_n,Y_{n,m})\) gives

\[
\boxed{W_2(\mu,\mu_n)\leq\delta_X
=\sqrt{S_0^2e^{\sigma^2T_1}-\sum_i\mu_i x_i^2}},
\]

\[
\boxed{W_2(\nu,\nu_{n,m})\leq\delta_Y
=\sqrt{S_0^2e^{\sigma^2T_2}-\sum_j\nu_j y_j^2}}.
\]

The right sides are **upper bounds on Wasserstein distances**, not claims that the optimal transport distances equal these values.

For \(\Psi_k(x,y)=(y-kx)^+\), use the fact that \(z\mapsto z^+\) is 1-Lipschitz:

\[
|\Psi_k(X,Y)-\Psi_k(X_n,Y_{n,m})|
\leq |Y-Y_{n,m}|+k|X-X_n|.
\]

Thus

\[
\boxed{|\mathbb E\Psi_k(X,Y)-\mathbb E\Psi_k(X_n,Y_{n,m})|
\leq\delta_Y+k\delta_X.}
\]

In fact the error is **nonnegative** because \(\Psi_k\) is jointly convex and \((X_n,Y_{n,m})\) is the conditional expectation of \((X,Y)\) onto \(\mathcal G_2\):

\[
0\leq\mathbb E\Psi_k(X,Y)-\mathbb E\Psi_k(X_n,Y_{n,m}).
\]

If \(n=m=2^r\), the quantile partitions are nested. Applying conditional Jensen between successive levels shows the projected-model prices are nondecreasing with refinement and converge to the continuous GBM value. This **does not show** that finite-grid *MOT extremal bounds* are monotonic or have any particular convergence rate.

## 5. Financial reference prices and two payoff classes

### (a) Proportional forward-start call

The payoff is \(\Psi_k=(Y-kX)^+\). With independent future multiplier \(M\),

\[
\mathbb E[(Y-kX)^+]=S_0\mathbb E[(M-k)^+]
=S_0\left[\Phi(d_1)-k\Phi(d_2)\right],
\]

where \(v=\sigma\sqrt{\tau}\), \(d_1=[-\log k+v^2/2]/v\), and \(d_2=d_1-v\).

**Structural trap:** Since the payoff is homogeneous and \(X_n\perp M_m\), the projected-model price also factorises as \(S_0\sum_j q_j(m_j-k)^+\). Therefore its convergence depends directly on the **increment** partition and does not by itself test the quality of the first-date marginal. We explicitly record this rather than mistaking easy model-price convergence for complete joint-discretisation convergence.

### (b) Absolute-strike increment call

We therefore also test \(\Psi_K(x,y)=(y-x-K)^+\) for \(K=0.04\). This is *not* homogeneous and responds to both discretisation grids. Conditional on \(X=x\), the option is a standard call with forward \(x\) and strike \(x+K\):

\[
C_K(x)=x\Phi(d_1(x))-(x+K)\Phi(d_2(x)),
\]

\[
d_2(x)=\frac{\log(x/(x+K))-v^2/2}{v},\quad d_1(x)=d_2(x)+v.
\]

An independent high-precision one-dimensional normal integral provides the continuous price:

\[
\mathbb E[C_K(X)]
=\int_{\mathbb R}C_K\!\left(S_0e^{\sigma\sqrt{T_1}z-\sigma^2T_1/2}\right)\phi(z)\,dz.
\]

The implementation truncates integration to \([-12,12]\) Gaussian standard deviations (negligible tail at the tested parameters) and checks adaptive-quadrature error. The discrete price is independently computed as

\[
\sum_{i,j}\frac1{nm}\left(x_i(m_j-1)-K\right)^+.
\]

These two independent calculations give a more demanding verification of the financial numerical model.

## 6. Model-specific prices vs model-independent finite-grid MOT bounds

Let \(\mu_n\), \(\nu_{n,m}\) be the two induced marginals, and \(\pi^\mathrm{BS}_{n,m}\) the projected-GBM witness coupling. We compute via LP:

\[
P^-_{n,m}=\inf_{\pi\in\mathcal M(\mu_n,\nu_{n,m})}\langle\Psi,\pi\rangle,
\quad
P^+_{n,m}=\sup_{\pi\in\mathcal M(\mu_n,\nu_{n,m})}\langle\Psi,\pi\rangle.
\]

Because the known joint law is feasible,

\[
\boxed{P^-_{n,m}\leq\langle\Psi,\pi^\mathrm{BS}_{n,m}\rangle\leq P^+_{n,m}.}
\]

The continuous Black–Scholes price uses **different marginals**. It need *not* lie in any particular finite-grid LP interval, even if it happens to do so numerically.

If \(H^-\leq\Psi\leq H^+\) are finite-grid semi-static LP hedges, the model-specific **hedging slack identities** are

\[
C^{\mathrm{model}}_{n,m}-P^-_{n,m}=\mathbb E_{\pi^\mathrm{BS}_{n,m}}[\Psi-H^-],
\]

\[
P^+_{n,m}-C^{\mathrm{model}}_{n,m}=\mathbb E_{\pi^\mathrm{BS}_{n,m}}[H^+-\Psi].
\]

Both are tested at every grid level. These are numerical equalities up to LP and floating-point tolerances, not interval-arithmetic-certified market hedges.

## 7. Entropic bias on each finite grid

For signed cost \(c=\pm\Psi\), fix discrete feasible marginals and choose \(R=\mu_n\otimes\nu_{n,m}\). The entropy-regularised optimal coupling solves

\[
\min_{\pi\in\mathcal M}\langle c,\pi\rangle+\varepsilon D_{\mathrm{KL}}(\pi\Vert R).
\]

If \(\pi_0\) minimises unregularised signed cost and \(\pi_\varepsilon\) is the *exact feasible* entropic optimum, comparison of objectives gives

\[
0\leq \langle c,\pi_\varepsilon\rangle-\langle c,\pi_0\rangle
\leq\varepsilon D_{\mathrm{KL}}(\pi_0\Vert R)
\leq\varepsilon\min\{H(\mu_n),H(\nu_{n,m})\}.
\]

We test two policies: a fixed \(\varepsilon=0.015\) and a constant theoretical entropy-bias ceiling \(\eta=0.003\), choosing

\[
\boxed{\varepsilon_n=\frac{\eta}{\min(H(\mu_n),H(\nu_{n,m}))}}.
\]

With equal bin weights \(\mu_i=1/n\), \(H(\mu)=\log n\), and in the tested grids \(H(\nu)\ge H(\mu)\), so \(\varepsilon_n=0.003/\log n\). This is a statement about **regularisation error against the exact finite-grid LP**, NOT a total error guarantee against continuous-marginal model-independent prices. Numerically approximate Gibbs couplings need independent feasibility diagnostics.

## 8. Conditional variance

For the projected generating model,

\[
\operatorname{Var}(Y_{n,m}\mid X_n=x_i)
=x_i^2\operatorname{Var}(M_m).
\]

Since \(\mathbb E[M_m]=1\), the normalized conditional variance equals \(\sum_j q_jm_j^2-1\), tending to the continuous GBM conditional variance factor

\[
\frac{\operatorname{Var}(Y\mid X=x)}{x^2}=e^{\sigma^2\tau}-1.
\]

Nevertheless the same finite marginals also admit other couplings, including entropy-selected near-extremisers, with different state-dependent conditional variances. Therefore **marginal vanilla prices do not uniquely identify conditional dynamics**.

## 9. Claims we *cannot* make yet

1. The small quantized-model pricing error is not a bound on error of the *extremal MOT intervals* against continuous lognormal marginals.
2. A paired conditional quantisation of the *Black–Scholes witness* is not automatically a quantisation of every admissible continuous-marginal coupling. Convergence of the MOT infimum/supremum needs an appropriate stability/construction argument.
3. A primal/dual LP solution to floating-point tolerances is a numerical benchmark, not formally certified interval arithmetic.
4. The model is zero-rate, zero-dividend Black–Scholes and does not infer risk-neutral laws from real options; there are no market-data calibration claims.
5. We have not shown a universal asymptotic rate for the coupled quantization or for the entropic Newton–CG solver.

## 10. Next theorem/experiment worth tackling

For the **continuous-marginal MOT extrema**, investigate a convergent discretisation scheme justified by results such as Guo & Obłój (2019), including their martingale relaxation or convex-order-preserving constructions. Our present finite-state witnesses remain an excellent controlled benchmark, but more is needed for a complete continuous-bound theorem. A separate strand is adapting stationary/dual quantization to preserve the *sets* of admissible couplings (not just one GBM witness).

## Foundational literature

- Guo, G. and Obłój, J. (2019), *Computational methods for martingale optimal transport problems*, Annals of Applied Probability 29(6), 3311–3347. https://doi.org/10.1214/19-AAP1481
- Baker, D. M. (2016), *Quantizations of probability measures and preservation of the convex order*, Statistics & Probability Letters. https://doi.org/10.1016/j.spl.2015.09.001
- Jourdain, B. and Pagès, G. (2022), *Quantization and martingale couplings*; relevant conditional-quantization and adapted-Wasserstein results. See https://researchportal.ip-paris.fr/en/publications/quantization-and-martingale-couplings/
