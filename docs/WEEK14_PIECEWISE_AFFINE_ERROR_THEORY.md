# Week 14 — Certified normal marginals and affine-control payoff errors

## A. Financial set-up and limits

Work under a zero-carry, risk-neutral Bachelier model with forward-martingale prices

\[S_t=S_0+\sigma W_t,\quad S_0=1.\]

For maturities \(T_1<T_2\), let \(X\sim N(1,v_1^2)\) and \(Y\sim N(1,v_2^2)\), where \(v_k=\sigma\sqrt{T_k}\) and \(v_2\geq v_1\). Brownian increments provide a martingale coupling, so the marginal pair is in convex order. Here we use the exact parameters \(v_1=1/8,\ v_2=1/4\). Under Bachelier, negative asset levels are possible: this is natural for normal-rate-style contracts but requires care if interpreted as a literal nonnegative stock price.

The finite problem is an **outer relaxation of all continuous martingale couplings**. A model-specific Brownian coupling produces one price within the continuous MOT interval; it is not the extremal coupling in general.

## B. Certified barycentric normal quantisation

Partition the standard normal quantiles into bins \(I_j=(z_j,z_{j+1}]\), with \(\Phi(z_j)=j/n\). For \(S=1+v Z\), the exact conditional bin mean is

\[
\bar s_j=1+nv\{\varphi(z_j)-\varphi(z_{j+1})\},
\]

with \(\varphi(\pm\infty)=0\). The stored node \(s_j\in\mathbb Q\) is accompanied by an exact rational radius \(d_j\) guaranteed to contain \(\bar s_j\). All Gaussian quantile, CDF and PDF arithmetic is enclosed rationally with proved Taylor/series remainder bounds using the Week 11 engine.

With \(z_*=(s_j-1)/v\) lying inside the bin, the exact \(L^1\) quantisation error has the closed form

\[
E[|S-s_j|\mathbf1_{I_j}]
=(s_j-1)\left[2\Phi(z_*)-\frac{2j+1}{n}\right]
+v\left[2\varphi(z_*)-\varphi(z_j)-\varphi(z_{j+1})\right].
\]

This is obtained by splitting the absolute-value integral at its unique zero \(z_*\), integrating each side with \(E[Z\mathbf1_{Z\le t}]=-\varphi(t)\). We compute rigorous **upper** enclosures of this expression and sum them over bins. The code supports grids with 2–32 equal-mass bins and positive rational \(v\) for which the Gaussian domain checks succeed.

Let \(e_X\geq E|X-q_X(X)|\) and \(e_Y\geq E|Y-q_Y(Y)|\). For any coupling (martingale or otherwise), \(E|[Y-kX]-[q_Y(Y)-kq_X(X)]|\le e_Y+k e_X\) whenever \(k\ge0\).

## C. Proposition: affine-control error reduction for hinge portfolios

For rational strikes \(K_1\le\cdots\le K_m\) and weights \(w_j\), consider a continuous piecewise-linear payoff

\[
f(z)=a+b_0 z+\sum_{j=1}^m w_j(z-K_j)^+.
\]

Its slopes on the successive knot intervals are \(s_0=b_0\) and \(s_j=b_0+\sum_{r\le j} w_r\). Define

\[
b_*=(s_{\max}+s_{\min})/2,\qquad L_*=(s_{\max}-s_{\min})/2.
\]

**Proposition.** For any continuous joint law of \((X,Y)\) and deterministic quantisers \(q_X,q_Y\), with \(k\ge0\), set

\[
 Z=Y-kX,\quad Z_n=q_Y(Y)-kq_X(X),\quad
 \Delta=E[Z-Z_n].
\]

Then

\[
\boxed{|E f(Z)-E f(Z_n)|\le L_*(e_Y+k e_X)+|b_*\Delta|.}
\]

**Proof.** Write \(f(z)=b_*z+g(z)\), where every segment slope of \(g\) lies in \([-L_*,L_*]\), so \(g\) is globally \(L_*\)-Lipschitz. Thus

\[
|E f(Z)-E f(Z_n)|\le |b_*\Delta|+L_*E|Z-Z_n|
\le |b_*\Delta|+L_*(e_Y+k e_X).
\]

The mean discrepancy \(\Delta\) is **exactly computable from the stored rational equal-mass nodes and the known marginal means**, hence does not depend on the unknown martingale coupling. The proof does not depend on martingality; it applies to every coupling of the prescribed marginals. QED.

This is the elementary best constant among controls obtained by subtracting a **single affine slope** when global piecewise-linear slopes are known. It is **not** claimed as a previously unpublished result, and it does **not** replace the finite LP martingale relaxation or the independent rational dual check.

### Test cases

1. Single call \(f(z)=(z-K)^+\): slopes \(0,1\), \(b_*=1/2\), \(L_*=1/2\). For mean-preserving quantisation (\(\Delta=0\)), this yields the earlier factor-two improvement over naive full-Lipschitz control.
2. Symmetric butterfly \(f(z)=z^+-2(z-.04)^++(z-.08)^+\): slopes \(0,1,-1,0\), \(b_*=0\), \(L_*=1\). A separate sum of per-call allowances uses \((1+2+1)(e_X+e_Y)/2=2(e_X+e_Y)\); the joint control uses \(e_X+e_Y\), **half as large**.
3. Affine payoff \(f(z)=.03+2z\): \(L_*=0\). When marginal means are preserved exactly, the projection budget is zero; any remaining error is in the LP relaxation/solver, not payoff quantisation.

The portfolio may have positive and negative hinge weights. A pointwise nonnegative butterfly payoff is used in the benchmark, but for arbitrary signed payoffs **one must not clip a negative robust lower bound to zero**.

## D. Financial integration and exact certificate

For each rational quantisation, we use the existing Week 11 global relaxed LP. Its conservative row-drift budget and payoff allowance guarantee that the finite LP's minima and maxima bound *the corresponding continuous robust* prices. A SciPy solve proposes dual multipliers; the separate `verify_week14_certificates.py` recomputes all Gaussian coefficient enclosures, rational nodes, row-drift budget and payoff allowance, then checks the exact rational weak-dual correction. The proof does not rely on floating termination criteria.

The model-specific Bachelier prices provide independent *numeric* smoke tests only. For \(D=Y-X\sim N(0,s^2)\) with \(s^2=v_2^2-v_1^2\),

\[
 E(D-K)^+=s\varphi(K/s)-K\Phi(-K/s).
\]

The butterfly price is the corresponding weighted sum. These model-specific prices must lie inside the outer MOT price intervals but do not identify the true MOT extrema.

## E. Mathematical caveats

- Our new proof gives a **projection bound**, not convergence rates for numerical MOT extremal values. For kinked call portfolios, Guo–Obłój (2019) Theorem 2.5's bounded-second-derivative rate does not apply.
- Independently quantised marginals can fail convex order; we therefore retain a relaxed martingale constraint and explicitly bounded errors.
- The Bachelier experiment currently uses a **global** LP, not the tighter Week 13 cellwise lifted LP. The latter would be an additional research implementation.
- The certificate proves enclosure *subject to correct implementation of exact Gaussian rational bounds and the mathematical projection lemma*. It is not a theorem prover or a journal-level external check.
- We explicitly acknowledge the 2018 entropic-Newton algorithm of De March, the 2019 Guo–Obłój convergence work, and prior robust forward-start pricing; neither the idea of entropic MOT nor of robust forward-start pricing is new here.

See `docs/WEEK14_PAPER_BY_PAPER_AUDIT.md` for 22 publication/document-level readings and access limitations.
