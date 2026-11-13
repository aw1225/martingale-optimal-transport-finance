---
title: "Week 15 — Technical Audit of Tang et al. and Research Roadmap"
subtitle: "Entropic Martingale Optimal Transport for Verified Derivative Pricing"
author: "Independent computational finance research project"
date: "13 November 2026"
geometry: margin=0.83in
fontsize: 10pt
colorlinks: true
---

# Purpose and scope

The goal is a substantial, mathematically defensible **portfolio research project**; journal publication is optional and not assumed. This audit examines the uploaded **25-page arXiv version v1, 25 August 2025**, of Tang, Shavlovsky, Rahmanian, Xiao and Ying, *An efficient algorithm for entropic optimal transport under martingale-type constraints* (arXiv:2508.17641). The work was published in *Research in Mathematical Sciences* **13**, article 59, 2 July 2026 (DOI: 10.1007/s40687-026-00637-8). We audited the uploaded v1 technical text, not a line-by-line diff against the published version. Source-specific page references below are **PDF page numbers** (starting from title page 1).

The objectives are to:

1. establish precisely what Tang et al. prove, implement and measure;
2. distinguish their finite-grid *relaxed* martingale LP from our finite-grid *exact* entropic MOT and our subsequent continuous-price outer certificates;
3. independently test the shared finite-dimensional linear-programming and dual algebra;
4. avoid invalid novelty, convergence, numerical-scaling and certification claims;
5. define the next executable research milestone with reproducible acceptance tests.

## Summary of conclusions

- Tang et al.'s mathematical model is not identical to our Weeks 2–3 exactly martingale-feasible KL-regularised problem **unless the martingale-relaxation allowance is zero** and one accounts for a fixed-marginal entropy constant.
- Their numerical acceleration uses **a two-stage Sinkhorn-type method plus a sparse approximate Newton solve on the full dual**. Our existing solver uses **row-normalised KL dual plus exact Hessian-vector products and Newton–CG**. They should not be described as interchangeable methods.
- Their Theorem 1 is a **finite-LP entropic bias/concentration bound in inverse entropy strength**, **not** a global iteration-complexity proof for Sinkhorn-Newton-Sparse, and not a convergence rate for continuous market-marginal discretisation.
- Their reported rapid/SNS convergence is experimental. Their conclusion explicitly identifies an algorithmic-convergence proof as future work (PDF p.18).
- Their paper does not provide outward-rounded continuous price enclosures using rational Gaussian inputs and exact-rational checking of lifted LP duals. Our Weeks 11–14 remain a separate *verified numerical pricing* strand, subject to independent proof/code audit.
- **Novelty claims remain unnecessary** for the portfolio goal. Prior art includes Guo & Obloj (relaxed-MOT discretisation, 2019) and De March (entropic Newton MOT, 2018); citing both is mandatory.

# 1. Detailed section-by-section reading

## Section 1 and Section 2 (PDF pp.2–6): exact constrained MOT

On a finite source grid $x_i\in\mathbb R^d$ and terminal grid $y_j\in\mathbb R^d$, let $r_i$ and $c_j$ denote probability masses and $P_{ij}$ their coupling. For $P\geq0$, the marginal constraints are

$$
P\mathbf1=r,\qquad P^\top\mathbf1=c.
$$

The discrete martingale equalities are

$$
\sum_jP_{ij}y_j=r_ix_i,\qquad i=1,\ldots,n.
$$

Using matrices $V$ whose rows are the $y_j$, and $W$ whose rows are $r_ix_i$, this is $PV=W$. Tang et al. write this exact discrete MOT as their Eq. (1); the supermartingale inequality $PV\geq W$ is Eq. (2). The financial application is robust option bounds over every admissible martingale coupling with specified risk-neutral marginals (pp.2,5).

**Audited assumptions.** Our current finance experiments use *discounted* (or forward-normalised) prices. To identify price with an undiscounted martingale expectation we must explicitly remove rates and dividends, or write the correct numeraire/forward measure. The paper's discrete LP itself does not repair an incorrectly discounted financial model.

## Section 3 (PDF pp.6–9): the relaxed LP and entropy

The central difference starts in Eq. (4). The authors allow rowwise martingale defects $m_i=\sum_jP_{ij}y_j-r_ix_i$ satisfying

$$
\sum_i\|m_i\|_1\leq\delta.
$$

They represent this through $E\geq0$ with $-E\leq PV-W\leq E$ and $\mathbf1^\top E\mathbf1\leq\delta$ (their Eq. (5)). This is our renamed parameter: the paper calls it $\varepsilon$, while our original entropic numerical code calls its KL coefficient `epsilon`. **Do not put the two in the same column without changing symbols.**

They then introduce nonnegative slacks $S,T,q$:

$$
S=W-PV+E,\qquad T=PV-W+E,\qquad \mathbf1^\top E\mathbf1+q=\delta.
$$

They minimise $\langle C,P\rangle+\eta^{-1} H(P,S,T,E,q)$, where $H$ is the sum of $z\log z$ over *all* nonnegative coordinates (the convention is $0\log0=0$). This is Eq. (6). **The slacks also receive entropy**, unlike our original exactly feasible coupling-only KL objective.

When $\delta=0$, the slacks $E,S,T,q$ must vanish and the entropic penalty reduces to $\eta^{-1}\sum_{ij}P_{ij}\log P_{ij}$. Since the marginals are fixed,

$$
D_{KL}(P\|r\otimes c)
=\sum_{ij}P_{ij}\log P_{ij}-\sum_i r_i\log r_i-\sum_jc_j\log c_j.
$$

The two entropy objectives differ by a constant and share the same minimisers for $\tau=1/\eta$. This **does not imply** that the paper's unconstrained dual with strictly positive slack exponentials behaves well at the literal boundary $\delta=0$; equivalence is a primal mathematical statement.

### Theorem 1: what it actually establishes

In the notation of the uploaded preprint, assume the relaxed LP (5) has a **unique optimal coupling** $P^*$ and let $\Delta$ be its positive vertex-objective gap. For sufficiently large $\eta$, they state a bound of the form

$$
\|P_\eta^*-P^*\|_1
\leq 6n^2(1+3\delta)
\exp\left(\frac{-\eta\Delta+3\delta\log(3nd+1)}{1+3\delta}\right).
$$

This relies on the entropy-radius estimates and a general entropic-LP result of **Jonathan Weed (2018)**, cited as reference [26]; see PDF pp.7–9. The theorem's gap $\Delta$ depends on the finite LP and may shrink as grids are refined. We cannot infer a **uniform-in-grid** convergence rate. The uniqueness assumption matters; it cannot be silently omitted when multiple couplings attain the same robust price.

**What is NOT proved here:** a super-exponential rate in the *number of Sinkhorn/SNS iterations*; uniform complexity for arbitrarily small $\delta$; convergence of exact-martingale entropy solvers to continuous option-price extrema with a quantitative kinked-payoff rate; or verified decimal price bounds.

**Proof review point for any external reviewer.** The proof applies a polyhedral entropy-penalty theorem on a lifted feasible set $Q$ with extra variables $(S,T,E,q)$. An optimal coupling $P^*$ need not uniquely determine these slacks. The manuscript bounds distance to an optimal lifted point; the precise selection/projection argument should be checked against Weed's formulation and optimal *face* results. This is a question to audit carefully, **not** an assertion that the published theorem is false.

## Section 4 (PDF pp.9–13): unconstrained dual and fast algorithms

For dimension one, write $W_i=r_ix_i$ and use dual coordinates $(a_i,b_j,A_i,B_i,u)$. Denote the (entropic) reconstructed primal quantities by

$$
\begin{aligned}
P_{ij}&=\exp\{\eta[-C_{ij}+a_i+b_j+(A_i+B_i)y_j]-1\},\\
S_i&=\exp(\eta A_i-1),\\
T_i&=\exp(-\eta B_i-1),\\
E_i&=\exp[\eta(u-A_i+B_i)-1],\\
q&=\exp(\eta u-1).
\end{aligned}
$$

These follow directly by minimising $z\log z/\eta-dz$ over $z\geq0$ (Appendix B, PDF pp.23–25). The concave dual objective is

$$
\begin{aligned}
f(a,b,A,B,u)
={}&a^\top r+b^\top c+(A+B)^\top W+\delta u\\
&-\eta^{-1}\big(\mathbf1^\top P\mathbf1+\sum_i(S_i+T_i+E_i)+q\big).
\end{aligned}
$$

Its gradient is exactly the primal feasibility residual, up to sign:

$$
\begin{aligned}
\partial_{a_i}f &= r_i-\sum_jP_{ij},&
\partial_{b_j}f &=c_j-\sum_iP_{ij},\\
\partial_{A_i}f &=W_i-\sum_jP_{ij}y_j-S_i+E_i,&
\partial_{B_i}f &=W_i-\sum_jP_{ij}y_j+T_i-E_i,\\
\partial_u f&=\delta-\sum_iE_i-q.
\end{aligned}
$$

All exponentials are nonnegative, so the Hessian is negative semidefinite. More explicitly, for the linear feature vector $\ell_k$ of each exponential term,

$$
\boxed{\nabla^2 f=-\eta\sum_k M_k\ell_k\ell_k^\top\preceq0.}
$$

**Our independent code** implements the objective, gradient and exact Hessian-vector action; finite differences validate all of them on a tiny test case. It does not yet implement their full SNS procedure.

### Algorithm 1: Sinkhorn-type coordinate maximisation

The authors separate column potentials $b$ from all remaining potentials $g=(a,A,B,u)$. First adjust $b$ by the closed-form column scaling step

$$
b_j\leftarrow b_j+\eta^{-1}\left(\log c_j-\log\sum_iP_{ij}\right).
$$

Then update $g$ with a few Newton steps and line search. The Hessian *block* in $g$ has row-local sparse structure (for fixed dimension $d$), so structured linear algebra can accelerate this step. Their complexity discussion assumes $d=O(1)$ and practical sparse solves: it should not be taken as an unconditional worst-case theorem for arbitrary ill-conditioned systems.

### Algorithm 2: Sinkhorn-Newton-Sparse (SNS)

After warm-up with Algorithm 1, the authors form a sparsified full Hessian, keeping roughly the largest $\rho n^2$ entries of the transport matrix in cross-blocks, then solve an approximate Newton system followed by line search (pp.11–13). The rationale is that an extreme LP transport plan is sparse, so for large $\eta$ the entropically selected plan can be **approximately** sparse. This argument depends on closeness to an LP optimiser, uniqueness/nondegeneracy assumptions, and the continuation regime.

**Our method:** exact Hessian *action* without assembling a dense matrix, followed by preconditioned CG and damping. Tang: sparsify Hessian cross-blocks explicitly in a different dual, and apply sparse Newton after Sinkhorn-type warm-up. The two numerical methods have a common Newton family but very different representations and cost models.

### Section 5: supermartingale extension

The paper changes $PV=W$ to $PV\geq W$, introduces one-sided slacks and derives a related Sinkhorn/Newton dual. This is relevant methodological breadth but **outside our present no-arbitrage martingale pricing objective**, so it is not an implementation requirement for our portfolio.

### Section 6: numerical experiments

The paper's showcased cases use $n=800$, inverse entropy strength $\eta=1200$, and a homotopy warm-start from $\eta_0=12.5$ with successive doubling. It benchmarks SNS against a Sinkhorn-type method and APDAGD on three synthetic tasks: option pricing (uniform first marginal plus Gaussian noise), balance-constrained assignment, and ranking/diversity. The option-pricing case uses $C_{ij}=|y_j-x_i|$ and a martingale relaxation $\delta=2/n=0.0025$ (PDF pp.15–17).

**Important limits:** these figures report convergence to a high-accuracy regularised reference by *iterations and wall time* on those examples. There are no experimental comparisons with our certified continuous-lognormal/Bachelier outer intervals. Their phrase *super-exponential convergence* is an **empirical description** for SNS, whereas Theorem 1 controls entropic approximation as $\eta$ increases, not SNS iteration count. Section 7 explicitly calls for future proof of the iterative algorithm's convergence.

\newpage

# 2. Direct comparison with the v0.14 project

| Dimension | Tang et al. | Our research baseline v0.14 | What follows |
|:--|:--|:--|:--|
| Object | Discretised coupling $P$ with rowwise drift allowance $\delta$ | Exact finite MOT; separately continuous outer LP and lifted LP | Match constraints before timings |
| Entropy | $(1/\eta)H(P,S,T,E,q)$, slacks included | $\tau D_{KL}(P\|r\otimes c)$, exact martingale primal | Equivalent at $\delta=0$ only at primal level, up to constant |
| Main numerical method | Sinkhorn-type block updates + SNS sparsified Hessian | L-BFGS, dense Newton, matrix-free Newton–CG | Two legitimately different designs |
| Existing benchmark size | $n=800$ in experimental sections | Up to 129x193 for matrix-free tested; up to 32x32 rational continuous certificates | Not comparable workload |
| Financial validation | Finite synthetic option-pricing transport | Same-marginal CRR, lognormal/Bachelier, payoff controls | Ours has more direct price-interpretation work |
| Continuum guarantee | Discusses relaxed discretisation using Guo–Obloj | Explicit projection allowances and finite LP outer enclosures | Need independent review of our proofs |
| Numerical verification | Numerical reference and distance; not rational interval proof | Exact rational dual checks and outward-rounded Gaussian inputs | Separate verification contribution, not necessarily a new theorem |
| Scientific output | Published numerical algorithm research | Defensible graduate-level research portfolio / working report | Publication not required |

**Prior-art corrections:** De March (2018) already developed entropy + Newton for martingale OT. Guo–Obloj (2019) developed relaxed-MOT discretisation/convergence. The current project should describe its Newton work as an independent implementation and its lifted verified-pricing work as an experimentally studied specialisation, unless an external novelty review establishes more.

# 3. New independent numerical and algebraic checks (Week 15)

The new `src/mot_finance/tang_reference.py` independently constructs the finite relaxed LP and evaluates Tang et al.'s unconstrained entropic dual, including every slack entropy. It has deliberately **not** been named an implementation of SNS.

The included reproducible experiment `experiments/15_tang_overlap_and_relaxation.py`:

- solves fixed finite-state lower/upper LPs for $\delta\in\{0,.005,.01,.025,.05,.10\}$ on a 3x5 martingale tree and strictly feasible 5x7 problem;
- checks agreement with the **separately assembled** Week 7 LP;
- confirms exact/relaxed finite pricing equivalence at $\delta=0$;
- independently finite-difference checks the entropic dual gradient and Hessian action;
- optimises a tiny 3x5 instance with L-BFGS solely as an algebraic check of Eq. (8), at $\eta\in\{5,10,20,40,80\}$; this is not a valid SNS timing benchmark.

The exact finite-state payoff intervals for the two example models are:

$$
\text{3x5 toy: } [0.025000,\;0.050000],
\qquad\text{5x7 interior: }[0.050660478,\;0.090924794].
$$

For the 3x5 lower problem with $\delta=.04$, the entropic dual-selected payoff approaches the lower relaxed LP value $0.025$ as $\eta$ increases, with measured values approximately $0.058409,0.049875,0.034619,0.025361,0.025000$ at the five $\eta$ levels. Do **not** use these numbers as a convergence-rate theorem or a timing comparison; the optimizer is L-BFGS and the observed couplings have small nonzero marginal residuals.

The new finite-state overlap is a useful *sanity check*. Reproducing the authors' algorithm itself remains future work.

# 4. Three key proof checks before wider claims

## 4.1 Entropic primal-dual calculation

For scalar $z\geq0$, minimising $z\log z/\eta-dz$ gives

$$
\partial_z\left(\frac{z\log z}{\eta}-dz\right)
=\frac{\log z+1}{\eta}-d=0,
$$

and hence $z^*=\exp(\eta d-1)$ and optimum $-\exp(\eta d-1)/\eta$. Applying this separately to $P,S,T,E,q$ yields the dual and all the derivative formulas above. The Lagrangian is **convex in its nonnegative primal variables** (not concave); the uploaded v1 Appendix B includes a sentence describing it as concave in the primal variables, which appears to be a wording error. This does not by itself invalidate the algebra, but the strong-duality/minimax justification requires the appropriate convexity and qualification hypotheses and should be stated correctly in *our* report.

## 4.2 Entropy gap versus iteration convergence

There are at least four different convergence questions:

1. $\eta\rightarrow\infty$ for a **fixed** relaxed LP (regularisation error).
2. Number of iterations $k\rightarrow\infty$ for **fixed** $\eta$ (optimisation error).
3. Marginal grid resolution $n\rightarrow\infty$ with $\delta_n\rightarrow0$ (continuous MOT approximation).
4. Floating-point/certification precision $p\rightarrow\infty$ (numerical enclosure reliability).

Tang et al. Theorem 1 addresses (1) under assumptions; Section 6 studies (2) empirically. Guo–Obloj is our main starting point for (3); Weeks 11–14 address (4). A plot in one dimension does not prove a claim in another.

## 4.3 Prices, couplings and certified intervals

For each finite/grid problem, report separate quantities:

$$
\text{payoff expectation} \quad\neq\quad \text{entropic objective}
\quad\neq\quad\text{unregularised robust bound}
$$

except in special limits or when specifically proved equal. A candidate dual stationary point must be checked for all primal feasibility residuals, especially tiny-mass conditional moments. A floating LP dual bound is not an exact certificate unless all coefficients and dual inequalities are enclosed/checked rigorously. Finally, a **continuous outer price interval** encloses the two continuous MOT extrema; it need not collapse to a point as the grid improves.

# 5. The next practical research milestone: rigorous portfolio standard

## Required deliverables (not dependent on journal novelty)

**Mathematics:** a coherent 25–40 page technical report covering risk-neutral MOT, convex order, two-date pricing–hedging duality, exact versus relaxed martingale constraints, entropy/dual derivations, discretisation stability, and the proof assumptions of every numerical enclosure. Provide counterexamples when hypotheses fail.

**Scientific computing:** a cleaned package with tested LP, exact-martingale entropic Newton–CG, and continuous lifted rational certificate checker. Include a small exact-arithmetic oracle; multiple payoffs; data/model provenance; fixed seeds; reproducibility commands; hardware/BLAS/solver versions; scaling and conditioning plots.

**Financial interpretation:** model-specific Black–Scholes/CRR and Bachelier reference prices, finite versus continuous bounds, semi-static sub-/superhedging examples, and an explicit discussion of what cannot be inferred about conditional volatility from vanilla marginals.

**Portfolio communication:** an executive README (what problem, why it matters, what is mathematically proved, what is computationally measured), a methods PDF, 3–5 principal figures, concise CV line, and clear limitations. A working paper / preprint is optional. Never label a manuscript published until it is.

## Next implementation plan (ranked)

**A. Finish exact benchmark parity, before performance claims.** Verify matched constraints/entropy objectives at $\delta=0$ and positive $\delta$, and verify the analytic gradient/Hessian action by independent finite differences. This stage has begun in the new code. Next: add a small, validated implementation of Tang Algorithm 1 (alternating dual scaling and Newton block), followed by SNS sparsification only if useful for the portfolio question.

**B. Establish a fair algorithm comparison.** On the *same* finite distributions and target optimality tolerance compare Tang Algorithm 1/SNS, our row-normalised Newton–CG (when the exact model matches), and L-BFGS. Track wall-clock time, objective gap, both marginal residuals, **mass-weighted martingale L1 drift**, maximum conditional drift for low-mass rows, total Newton/CG iterations, and memory. When $\delta>0$, our exact solver is a *different problem* and should be reported separately, not ranked head-to-head.

**C. Transfer verification to a new family.** Extend the Week 13 cellwise lifted certificate to Week 14 Bachelier marginals, including exact rational normal-bin capacity coefficients and an independent comparator using higher-precision Gaussian quadrature. This shows our continuous-enclosure programme is modular.

**D. Audit mathematical limits and performance claims.** Have a technically competent reviewer scrutinise the projection theorem, lifted cell capacities, tail-bin rounding inequalities, and the external-paper correspondence. Reconstruct the proofs independently, not by trusting successful tests.

**E. Consolidate rather than endlessly expand.** Prefer a focused, reproducible research report with a deep mathematical derivation and honest negative results over adding more unrelated payoffs, solvers or model variants. A research supervisor's feedback is welcome but formal publication is not necessary.

## Go/no-go acceptance criteria for next benchmark stage

- All pre-existing tests still pass, and all new tests pass on clean extraction.
- At $\delta=0$, independent relaxed and exact LPs agree to stated float tolerances; for $\delta>0$, price bounds are monotonic in the correct direction.
- The Tang dual gradient and Hessian-vector action agree with independent finite differences on more than one grid size.
- No figure labelled "Tang SNS performance" unless Algorithm 2 from the source is actually implemented, with its warm-start and sparsification policy.
- No speed comparison across **different objective functions or feasibility tolerances**.
- Continuous price endpoints identified as *outer enclosures*, not the exact extrema; rational certification distinguished from formal proof assistant verification.
- Manuscript cites De March, Guo–Obloj, Tang et al., Weed, and the earlier financial-pricing duality literature correctly and with explicit theorem assumptions.

# References and verification status

- **Tang, Shavlovsky, Rahmanian, Xiao, Ying** (uploaded arXiv v1, 25 Aug 2025), *An efficient algorithm for entropic optimal transport under martingale-type constraints*, arXiv:2508.17641. **Full uploaded 25-page v1 inspected.** Published version: *Research in Mathematical Sciences* 13, 59 (2026), DOI <https://doi.org/10.1007/s40687-026-00637-8>. Published version metadata verified; no line-by-line textual diff performed.
- **De March** (2018), *Entropic approximation for multi-dimensional martingale optimal transport*, <https://arxiv.org/abs/1812.11104>. Relevant prior work on entropy + Newton.
- **Guo and Obloj** (2019), *Computational methods for martingale optimal transport problems*, <https://doi.org/10.1214/19-AAP1481>. Relaxed martingale approximation and convergence. Their stronger smooth-payoff rate assumptions do not directly cover our kinked call payoffs.
- **Weed** (2018), *An explicit analysis of the entropic penalty in linear programming*, <https://proceedings.mlr.press/v75/weed18a.html>. Finite-LP entropic approximation and exponential concentration.
- **Beiglboeck, Henry-Labordere and Penkner** (2013), *Model-independent bounds for option prices—a mass transport approach*, <https://doi.org/10.1007/s00780-013-0205-8>. Financial pricing–hedging duality.
- **Tang et al.** (ICLR 2024), *Accelerating Sinkhorn Algorithm with Sparse Newton Iterations*, <https://arxiv.org/abs/2401.12253>. Prior SNS basis.

**Literature caution:** the uploaded version predates publication by about eleven months. All page/equation-specific observations herein refer to uploaded v1. Treat potential differences with the published text as unresolved until a source diff is performed.
