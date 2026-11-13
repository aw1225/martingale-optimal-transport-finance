# Week 7 — Relaxed discretisation, certified outer price inequalities and convergence

**Status:** independently implemented and numerically tested specialisation of an established martingale-OT relaxation framework. This is **not** a claim of discovering a new convergence theorem. All numerical enclosures are floating-point realisations of exact-arithmetic inequalities, **not verified interval-arithmetic certificates**.

## 1. Financial setting and the gap in Week 6

Let \(\mu,\nu\in\mathcal P_1(\mathbb R_+)\) have equal mean and satisfy \(\mu\preceq_{cx}\nu\). Write

\[
\mathcal M(\mu,\nu)=\{\pi\in\Pi(\mu,\nu):\mathbb E_\pi[Y\mid X]=X\}.
\]

For a continuous payoff \(\Phi(x,y)\), define

\[
L=\inf_{\pi\in\mathcal M(\mu,\nu)} \mathbb E_\pi[\Phi],\qquad
U=\sup_{\pi\in\mathcal M(\mu,\nu)} \mathbb E_\pi[\Phi].
\]

The Week 6 paired-GBM quantisation constructs one particular **feasible** martingale law on discrete grids; it does not by itself show that the discretised optimisation can approximate **all** continuous admissible couplings. Independently quantised marginals can even violate convex order, making exact finite-state MOT infeasible. The construction below is designed specifically to address these issues.

### Relation to previous results

Guo and Obłój, *Computational methods for martingale optimal transport problems*, **Annals of Applied Probability 29(6), 2019**, develop discretised LP approximations with martingale relaxation and convergence results, including one-dimensional rates under additional hypotheses. Our project is an explicit two-time, lognormal, quantile-barycentric specialisation with an independently coded LP, a quantisation error calculation, and a numerical dual outer bound. See https://doi.org/10.1214/19-AAP1481. More general stability tools appear in Backhoff-Veraguas and Pammer, *Annals of Applied Probability 32(1), 2022*, https://doi.org/10.1214/21-AAP1694, and Beiglböck et al., *Probability Theory and Related Fields* (2022), https://doi.org/10.1007/s00440-021-01103-y.

## 2. Independent barycentric marginal discretisation

Partition the law of \(X\sim\mu\) into \(n\) cells \(A_i\), each with positive probability. Set

\[
 x_i=\mathbb E[X\mid X\in A_i],\qquad \mu_i=\mathbb P(X\in A_i).
\]

Independently partition the law \(Y\sim\nu\) into \(m\) cells \(B_j\), and define

\[
 y_j=\mathbb E[Y\mid Y\in B_j],\quad \nu_j=\mathbb P(Y\in B_j).
\]

Write \(q(X)=x_i\) on \(A_i\), \(r(Y)=y_j\) on \(B_j\). The discrete marginal laws of \(q(X)\) and \(r(Y)\) do **not depend on which coupling \(\pi\)** of \(\mu,\nu\) generated the pair. Define exact L1 quantisation errors

\[
 e_X=\mathbb E_\mu|X-q(X)|,\quad e_Y=\mathbb E_\nu|Y-r(Y)|.
\]

The barycentric condition gives \(\mathbb E[(X-q(X))1_{A_i}]=0\) for every \(i\).

## 3. Universal projected martingale defect bound

Take **an arbitrary** \(\pi\in\mathcal M(\mu,\nu)\) and push it to the discrete coupling
\(\gamma=(q,r)_\#\pi\). For its row-wise *unconditional martingale mass residual*,

\[
R_i=\sum_j(y_j-x_i)\gamma_{ij}
=\mathbb E_\pi[(r(Y)-q(X))1_{A_i}].
\]

By adding and subtracting \(Y,X\),

\[
R_i=\underbrace{\mathbb E[(r(Y)-Y)1_{A_i}]}_{\text{target quantisation}}
+\underbrace{\mathbb E[(Y-X)1_{A_i}]}_{0}
+\underbrace{\mathbb E[(X-q(X))1_{A_i}]}_{0}.
\]

Hence

\[
\boxed{\sum_i|R_i|\leq\mathbb E|r(Y)-Y|=e_Y.}
\]

This bound is universal over **all continuous martingale couplings** with these marginals. It is not a bound on the *maximum conditional* drift \(|R_i|/\mu_i\): tiny source masses could have larger conditional errors even with small total mass residual. The relevant LP therefore uses an **L1 mass-weighted relaxation**, not a uniform conditional-error tolerance.

## 4. Finite relaxed LP

Given \(\delta=e_Y\), define

\[
\mathcal R_{n,m}(\delta)=\left\{\gamma\geq0:
\sum_j\gamma_{ij}=\mu_i,\ \sum_i\gamma_{ij}=\nu_j,
\ \sum_i\left|\sum_j(y_j-x_i)\gamma_{ij}\right|\leq\delta\right\}.
\]

The program introduces \(z_i\geq0\) with

\[
-z_i\leq\sum_j(y_j-x_i)\gamma_{ij}\leq z_i,
\quad\sum_i z_i\leq\delta.
\]

All constraints are **linear**. We solve both minimisation and maximisation using sparse SciPy/HiGHS LP matrices. A discrete source/target pair need not satisfy convex order for \(\mathcal R_{n,m}(\delta)\) to be nonempty.

## 5. Finite-resolution outer inequality for *continuous* pricing

Suppose

\[
|\Phi(x,y)-\Phi(x',y')|\leq L_X|x-x'|+L_Y|y-y'|.
\]

For any coupling, the payoff error under projection is at most

\[
E_{\rm tr}=L_Xe_X+L_Ye_Y.
\]

Every continuous martingale law projects into \(\mathcal R_{n,m}(e_Y)\). Therefore, with the exact relaxed finite LP extrema \(L^\delta_{n,m},U^\delta_{n,m}\),

\[
\boxed{L_{n,m}^\delta-E_{\rm tr}\leq L\leq U\leq U_{n,m}^\delta+E_{\rm tr}.}
\]

These are *outer* bounds: the left endpoint cannot exceed the true lowest price, and the right endpoint cannot be below the true highest price.

For \((y-x-K)^+\), \(L_X=L_Y=1\). For \((y-kx)^+\), \(L_X=k\), \(L_Y=1\). The inequality requires no Black–Scholes joint dynamics, only the **two marginal laws** and the martingale condition. Black–Scholes is used below as a source of known marginals and independent model-price checks.

### Floating-point LP dual protection

Write the minimisation constraints as \(A_{eq}v=b\), \(A_{ub}v\leq d\), \(v\geq0\), where \(v=(\gamma,z)\). A feasible dual pair \((\lambda,\eta)\) satisfies

\[
\eta\leq0,\qquad A_{eq}^T\lambda+A_{ub}^T\eta\leq c,
\]

and yields \(b^T\lambda+d^T\eta\leq\min c^Tv\). After HiGHS returns numerical multipliers, our implementation adjusts (i) the relaxation-budget multiplier to satisfy every z-column inequality and (ii) a source intercept to satisfy every transport-entry inequality. The adjusted dual objective is a conservative *numerical approximation* to a dual lower bound in floating-point arithmetic. With \(c=-\Phi\), negate that dual value to obtain a finite relaxed upper-price certificate.

**Caution:** Rounding each arithmetic operation outward (e.g. MPFI/interval arithmetic) is still required for a *formal machine-certified* bound. A primal solver exit flag or small gradient alone is never treated as certification.

## 6. Stability theorem for the relaxed approximations

**Claim (standard relaxation convergence, specialised to this setting).** Suppose \(\mu\preceq_{cx}\nu\), with finite first moments. Suppose discrete barycentric laws \(\mu_n,\nu_n\) satisfy \(W_1(\mu_n,\mu)\to0\), \(W_1(\nu_n,\nu)\to0\) and \(\delta_n=e_{Y,n}\to0\). Then for any continuous, globally Lipschitz payoff \(\Phi\), the relaxed optimal values satisfy

\[
L_n^{\delta_n}\to L,\qquad U_n^{\delta_n}\to U,
\]

and the outer endpoints from §5 converge to \(L,U\), respectively.

**Proof sketch.**

1. **One direction (limsup for minima; liminf for maxima):** Fix an arbitrary continuous admissible martingale coupling \(\pi\). The projected law \(\gamma_n=(q_n,r_n)_\#\pi\) lies in the relaxed LP feasible set by §3. Moreover its payoff differs from that of \(\pi\) by at most \(E_{{\rm tr},n}\to0\). Thus \(\limsup L_n^{\delta_n}\leq L\) and \(\liminf U_n^{\delta_n}\geq U\).
2. **Opposite direction (compactness):** Select optimising relaxed discrete plans \(\gamma_n\). Marginal \(W_1\) convergence implies tightness and uniform integrability of \(|X|+|Y|\). Extract a weakly convergent subsequence \(\gamma_{n_k}\Rightarrow\gamma\) with marginals \(\mu,\nu\).
3. **Martingale condition survives:** For every bounded continuous \(f\), the relaxed constraint gives
   \[|\mathbb E_{\gamma_n}[(Y-X)f(X)]|\leq\|f\|_\infty\delta_n\to0.\]
   Uniform integrability allows passage to the weak limit in this linear-growth integrand, yielding \(\mathbb E_\gamma[(Y-X)f(X)]=0\) for all bounded continuous \(f\). Hence \(\gamma\) is a martingale coupling.
4. **Payoff stability:** Lipschitz continuity and marginal uniform integrability ensure \(\mathbb E_{\gamma_{n_k}}\Phi\to\mathbb E_{\gamma}\Phi\). Every limit value is inside the continuous admissible range, giving \(\liminf L_n^{\delta_n}\geq L\) and \(\limsup U_n^{\delta_n}\leq U\).
5. Combine both directions to obtain the result. The outer correction \(E_{{\rm tr},n}\to0\) does not change the limit.

This proof specifically leverages the **relaxed** martingale constraints. It does not claim convergence of exact finite-grid MOT when the independent marginal grids fail convex order, nor a universal rate for \(L_n\to L\). For the lognormal quantile discretisation, the L1 approximation errors tend to zero by standard conditional-expectation approximation arguments and uniform integrability.

## 7. Closed-form quantile-bin discretisation of lognormal marginals

Write \(S_T=s_0e^{-v^2/2+vZ}\) with \(v=\sigma\sqrt T\), \(Z\sim N(0,1)\). Let \(a_i=\Phi^{-1}(i/n)\), with infinite endpoint conventions. Each bin has mass \(1/n\), and its barycentre is

\[
 m_i=ns_0\big[\Phi(a_{i+1}-v)-\Phi(a_i-v)\big].
\]

Define \(z_i=(\log(m_i/s_0)+v^2/2)/v\). Since the mean lies within the bin, the exact first absolute error per bin is

\[
 e_i=2\left\{s_0[\Phi(a_{i+1}-v)-\Phi(z_i-v)]
-m_i[\Phi(a_{i+1})-\Phi(z_i)]\right\}.
\]

Then \(e_T=\sum_ie_i\). No tail truncation or numerical quadrature is needed. We separately check this formula against adaptive Gaussian quadrature in automated tests.

## 8. Two crucial distinctions for the research paper

1. Convergence of **continuous-model prices** is not convergence of **robust extremes**. Week 6 principally addressed the former. Week 7's relaxation addresses the latter.
2. The continuous model-independent lower and upper prices are generally **different**, so their interval width need not go to zero. What converges is each approximate endpoint to its corresponding continuous extremum, not the width to zero.

## 9. Present limitations

- These are standard-theory-based numerical enclosures, not newly discovered MOT stability theory.
- The bounds are intentionally conservative at coarse resolutions. For non-degenerate marginals, there is generally no closed-form continuous MOT extremum with which to plot a true endpoint error.
- The numerical code uses double precision and HiGHS, not exact arithmetic or interval verification.
- Only **two-maturity**, **one-dimensional**, **Lipschitz** payoffs are covered by this derivation. Multi-maturity/Asian/lookback and locally non-Lipschitz/fast-growing payoffs require additional arguments.
- Timings and the feasible grid sizes depend strongly on the LP formulation; moving beyond ~96×96 in this environment requires more efficient LP techniques or principled relaxation/extrapolation.

## 10. Reading

- Guo & Obłój, *Computational methods for martingale optimal transport problems*, Ann. Appl. Probab. **29** (2019), 3311–3347, https://doi.org/10.1214/19-AAP1481.
- Backhoff-Veraguas & Pammer, *Stability of martingale optimal transport and weak optimal transport*, Ann. Appl. Probab. **32** (2022), 721–752, https://doi.org/10.1214/21-AAP1694.
- Beiglböck, Jourdain, Margheriti & Pammer, *Approximation of martingale couplings on the line in the adapted weak topology*, Probab. Theory Relat. Fields **183** (2022), 359–413, https://doi.org/10.1007/s00440-021-01103-y.
- Liang, Nutz, Sheng & Tissot-Daguette, *Bid–Ask Martingale Optimal Transport* (2026 preprint): https://www.math.columbia.edu/~mnutz/docs/BAMOT.pdf — a potential future extension to quote uncertainty. This source has not been used to formulate the Week 7 algorithm.
