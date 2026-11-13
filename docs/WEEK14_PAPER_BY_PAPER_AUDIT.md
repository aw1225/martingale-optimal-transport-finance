# Week 14 — Paper-by-paper literature and theorem-dependency audit

**Audit date:** 12 November 2026. **Scope:** citations appearing in the v0.13 manuscript, `READING_LIST.md`, and technical notes from Weeks 1–13, plus a critical earlier Newton-MOT paper omitted from the project bibliography. **Purpose:** establish which *specific* claims our work may derive from each source, what hypotheses apply, and what remains independent mathematical work.

## Evidence standard

- **F (full text inspected):** a full author manuscript, arXiv HTML, or an open-access full article was available; relevant statements and methods inspected. This is a technical reading/reconciliation, not formal independent reproduction of every proof.
- **A (abstract/preview):** title, author metadata, abstract, or select excerpt verified, but full article proof not checked; **do not assert proof-level equivalence**.
- **D (documentation):** technical software documentation, not a primary mathematical theorem.
- **O (outside current method):** accurate and potentially relevant, but not evidence for one of our existing Week 7–14 proofs.

The audit avoids representing paywalled abstract-level checks as complete reads.

## Fundamental robust pricing and its numerical discretisation

### 1. Beiglböck, Henry-Labordère & Penkner (2013) — **F**
**Title:** *Model-independent bounds for option prices—a mass transport approach*. *Finance and Stochastics* **17**, 477–501. DOI [10.1007/s00780-013-0205-8](https://doi.org/10.1007/s00780-013-0205-8). Author manuscript: [University of Vienna](https://www.mat.univie.ac.at/~mathias/BeHePe11.pdf).

**What it establishes:** the model-independent pricing problem under specified option-implied marginals; an infinite-dimensional transport formulation; a super/subhedging dual in terms of static single-maturity claims and dynamic holdings; a no-duality-gap result under its paper-specific regularity assumptions. This is the primary financial interpretation of our *finite* primal/dual LP. The Société Générale institutional affiliation of Henry-Labordère is explicit in the original author manuscript. **What it does not establish:** our per-bin signed-error capacities, numerical rounding certificate, or generic no-gap results for every imaginable continuous discontinuous payoff.

**Implementation correspondence:** Week 1 and Week 10 rational sub/superhedges are exact *finite-dimensional* analogues. Finite LP strong duality is separately justified by finite-dimensional LP theory, not by invoking the article beyond its hypotheses.

### 2. Guo & Obłój (2019) — **F; most important convergence reference**
**Title:** *Computational methods for martingale optimal transport problems*. *Annals of Applied Probability* **29**(6), 3311–3347. DOI [10.1214/19-AAP1481](https://doi.org/10.1214/19-AAP1481); [Oxford record / author copy](https://ora.ox.ac.uk/objects/uuid:573544ae-f387-4066-bf6e-f64c306ead05); [preprint](https://arxiv.org/abs/1710.07911).

**Precise relevant statement:** published **Theorem 2.2** assumes marginals converging in a sum of Wasserstein-1 distances, a Lipschitz payoff, a martingale-feasible target tuple, and relaxation tolerances `epsilon_n` satisfying `epsilon_n >= r_n`, where `r_n` is that marginal approximation distance. It gives convergence of relaxed MOT values and tightness/limit properties for optimizers. **Theorem 2.5** gives a one-dimensional *quantitative rate* with extra conditions, including bounded second derivative in the terminal variable and a finite second moment. **Our call/hinge payoffs are nonsmooth at their strikes, so Theorem 2.5 does NOT directly supply their rate.**

**Important distinction:** our Week 7 projected-row drift allowance `delta <= e_Y + node_rounding_X` is derived directly for the chosen barycentric quantizers; this is not literally the `epsilon_n >= r_n` hypothesis of Theorem 2.2. The Week 7–13 outer enclosure therefore rests on the project's explicit projection and payoff inequalities. Our convergence discussion must separately justify recovery of extremal values; do not cite Theorem 2.2 as a black-box rate for this smaller, specialized allowance. The published paper mentions entropic Bregman projection as a computational possibility, but its primary theorem is about relaxed LP values, not our Hessian solver or verified Gaussian arithmetic.

### 3. Beiglböck & Juillet (2016) — **F; structural, not a convergence algorithm**
*On a problem of optimal transport under marginal martingale constraints*. *Annals of Probability* **44**(1), 42–106. DOI [10.1214/14-AOP966](https://doi.org/10.1214/14-AOP966); [author manuscript](https://irma.math.unistra.fr/~juillet/papers/AOP_BJ.pdf).

**Result:** a martingale variational principle, left-monotone/monotone-type transports for certain one-dimensional costs. Important for interpretation of conditional couplings, **not** a source for the numerical guarantees of our generic payoff LP. Do not imply that our entropy-selected coupling automatically converges to a particular left-curtain coupling without the corresponding cost/uniqueness hypotheses.

### 4. Backhoff-Veraguas & Pammer (2022) — **F; stability**
*Stability of martingale optimal transport and weak optimal transport*. *Annals of Applied Probability* **32**(1), 721–752. DOI [10.1214/21-AAP1694](https://doi.org/10.1214/21-AAP1694).

**Result:** stability theory for weak/MOT under specified regularity and marginal convergence assumptions; it is not a general unconditional Lipschitz rate for arbitrarily discretised martingale bounds. **Use:** theoretical background for why limiting couplings can be controlled, not a substitute for proof of our concrete LP numerical certificate.

### 5. Beiglböck, Jourdain, Margheriti & Pammer (2022) — **F; adapted approximation**
*Approximation of martingale couplings on the line in the adapted weak topology*. *Probability Theory and Related Fields* **183**, 359–413. DOI [10.1007/s00440-021-01103-y](https://doi.org/10.1007/s00440-021-01103-y).

**Precise Theorem 2.6:** in **one dimension**, if both approximating marginal pairs lie in convex order and converge in Wasserstein-r, then for an original martingale coupling one can find approximating martingale couplings converging in adapted Wasserstein distance. **Use:** supports analysis of convex-order-preserving discretisation. **Not directly applicable** to independently quantised marginals that fail convex order (our exact Week 7 counterexample). For those we retain a relaxed-martingale formulation.

### 6. David M. Baker (2016) — **A**
*Quantizations of probability measures and preservation of the convex order*. *Statistics & Probability Letters*, DOI [10.1016/j.spl.2015.09.001](https://doi.org/10.1016/j.spl.2015.09.001).

**Verified abstract-level claim:** ordinary L2 quantisation need not preserve convex order; an alternative quantisation scheme is proposed that does. **Use:** historical/related quantisation idea. Its specific construction/theorems have **not** been proof-audited from full text, so we should not present our conditional-barycentre construction as an implementation of Baker's scheme.

### 7. Beiglböck & Juillet (2021) — **A/O**
*Shadow couplings*. *Transactions of the AMS* **374**. DOI [10.1090/tran/8380](https://doi.org/10.1090/tran/8380).

**Use:** structural terminology and the geometry of martingale transport. The full theorem statements have not been reproduced or used in our code. Do not imply that our lifted capacities follow from shadow-coupling theory without a dedicated proof-to-proof comparison.

## Entropy and numerical solution methods

### 8. Henry-Labordère (2019) — **F; financial inspiration**
*From (Martingale) Schrödinger Bridges to a New Class of Stochastic Volatility Models*. [arXiv:1904.04554](https://arxiv.org/abs/1904.04554).

**Result:** continuous-time/path-space relative-entropy calibration relative to a reference stochastic-volatility process, with a dynamic Sinkhorn-style method and calibration to vanilla/variance/VIX instruments. **Critical distinction:** our two-date finite-state KL-regularised coupling is mathematically related but **not** a reproduction of that path-space stochastic-volatility calibration. Its calibration claims cannot be transferred to our code.

### 9. Hadrien De March (2018) — **F; previously missing critical prior art**
*Entropic approximation for multi-dimensional martingale optimal transport*. [arXiv:1812.11104](https://arxiv.org/abs/1812.11104).

**Result:** entropy regularisation **plus Newton methods** for multidimensional martingale OT; numerical and theoretical convergence/bias analysis; addresses loss of convex order. **Required correction:** a previous project narrative could sound as if entropy + Newton was a new numerical design. It was already studied in 2018. Our Weeks 2–3 must be described as an independently implemented finite-dimensional benchmark, and a new performance/complexity claim would require direct experimental comparison with this and the newer Tang algorithm.

### 10. Doldi & Frittelli (2023) — **F; general nonlinear duality**
*Entropy martingale optimal transport and nonlinear pricing–hedging duality*. *Finance and Stochastics* **27**, 255–304. DOI [10.1007/s00780-023-00498-x](https://doi.org/10.1007/s00780-023-00498-x).

**Result:** a general entropy-penalised MOT and nonlinear pricing/hedging duality via convex conjugacy, with Wasserstein-induced penalty variations. **Important limitation:** its general nonlinear duality does not identify the exact numerical LP dual of our Week 12–13 *polyhedral* relaxation; that dual is derived directly from our finite matrix and rational arithmetic.

### 11. Doldi, Frittelli & Rosazza Gianin (2024) — **F; separate paper**
*On entropy martingale optimal transport theory*. *Decisions in Economics and Finance* **47**, 1–42. DOI [10.1007/s10203-023-00432-y](https://doi.org/10.1007/s10203-023-00432-y).

**Result:** overview plus alternative compactness-based argument for nonlinear pricing-hedging duality under stronger hypotheses. It **must not be conflated with** the 2023 two-author Finance and Stochastics paper. This is a corrected bibliography separation.

### 12. Chen, Conforti, Ren & Wang (2024) — **F**
*Convergence of Sinkhorn's Algorithm for Entropic Martingale Optimal Transport Problem*. [arXiv:2407.14186](https://arxiv.org/abs/2407.14186).

**Result:** one-dimensional entropy-based MOT duality and exponential convergence of their **Sinkhorn potential-coordinate algorithm** under support/regularity/nondegeneracy hypotheses. Their Assumption 2.1 explicitly requires compact support and equal marginal means; Assumption 2.2 imposes regularity/boundedness on the cost potential, with further assumptions for some statements. **Not a proof** that our Newton–Krylov iteration converges exponentially or that the theorem applies directly to unbounded lognormal marginals.

### 13. Tang, Shavlovsky, Rahmanian, Xiao & Ying (2026) — **A, proof access limited**
*An efficient algorithm for entropic optimal transport under martingale-type constraints*. *Research in Mathematical Sciences* **13**, article 59. DOI [10.1007/s40687-026-00637-8](https://doi.org/10.1007/s40687-026-00637-8).

**Verified:** 2 July 2026 publication, sparse-Newton-accelerated Sinkhorn-type algorithm, rowwise martingale-type constraints, synthetic tests, and discussion of controllable constraint-violation thresholds. **Not verified:** full Hessian approximation, preconditioner, convergence hypotheses, or numerical experiments beyond the accessible article preview. **Action:** obtain the full paper through institutional access before claiming a head-to-head numerical baseline or algorithmic novelty.

### 14. Engström, Källblad & Karlsson (2025) — **F (public author-preprint HTML)**
*Computation of Robust Option Prices via Structured Multimarginal Martingale Optimal Transport*. *SIAM Journal on Financial Mathematics* **16**, 988–1027. DOI [10.1137/24M1670573](https://doi.org/10.1137/24M1670573); [arXiv:2406.09959v2](https://arxiv.org/html/2406.09959v2).

**Result:** state-space augmentation yields a sequential structure for particular multimarginal, path-dependent payoffs; exploit it with entropic regularisation. Numerical applications include Asian and lookback options. **No direct equivalence** to our two-time lifted residual LP. The paper explicitly acknowledges De March's 2018 entropy + Newton work (additional confirmation that citation is important). It is the correct benchmark should we extend the project to 3+ maturities.

### 15. Chen, Xu & Zhang (5 November 2026) — **F, very recent unreviewed preprint**
*Entropic Martingale Optimal Transport with Wasserstein Relaxed Marginal Constraints*. [arXiv:2611.08743](https://arxiv.org/abs/2611.08743).

**Result:** relaxes the **second marginal in Wasserstein-2 with a penalty**, while retaining an exact martingale coupling to that *variable* second marginal, plus entropy regularisation; derives duality/stability/convergence under stated hypotheses. An important example notes that when identical atomless marginals force a diagonal martingale coupling, exact fixed-marginal KL can be infinite, so entropy alone need not converge in the continuous setting. **Not the same method** as our row-drift relaxation with fixed discrete marginal masses. Do not transplant the preprint's convergence rate into our theorem.

### 16. Peyré & Cuturi (2019) — **F as textbook/reference**
*Computational Optimal Transport*. [Free monograph](https://optimaltransport.github.io/pdf/ComputationalOT.pdf).

**Use:** general entropy/dual scaling, stabilisation, Bregman projections, and OT computation. **Not** a source of the additional martingale row constraints or our verified finance price bounds.

## Financial payoffs and independent benchmark models

### 17. Hobson & Neuberger (2012) — **F (accepted author manuscript)**
*Robust bounds for forward start options*. *Mathematical Finance* **22**(1), 31–56. DOI [10.1111/j.1467-9965.2010.00473.x](https://doi.org/10.1111/j.1467-9965.2010.00473.x); [open accepted version](https://openaccess.city.ac.uk/id/eprint/15211/).

**Result:** tight model-free **upper** price for a forward-start *straddle* `|Y-X|`, with semi-static superhedge. **Use:** an external benchmark family, not a claimed new exotic payoff. This is not automatically the solution for our cash-increment call `(Y-X-K)^+` when `K != 0`.

### 18. Hobson & Klimmek (2015) — **A/F (author-copy record, abstract-level theorem checked)**
*Robust price bounds for the forward starting straddle*. *Finance and Stochastics* **19**, 189–214. DOI [10.1007/s00780-014-0249-4](https://doi.org/10.1007/s00780-014-0249-4).

**Result:** robust **lower** bound for forward-start straddle under specified support hypotheses; coupling and semi-static subhedge. Different optimization direction from Hobson–Neuberger; relevant when adding an analytical benchmark. A full reproduction of the support assumptions for our lognormal marginal family has not been carried out.

### 19. Badikov, Jacquier, Liu & Roome (2017) — **F (Imperial-hosted author manuscript)**
*No-arbitrage bounds for the forward smile given marginals*. *Quantitative Finance* **17**, 1243–1256. DOI [10.1080/14697688.2016.1267392](https://doi.org/10.1080/14697688.2016.1267392); [author copy](https://www.ma.imperial.ac.uk/~ajacquie/index_files/BJLR%20-%20OTNumerics.pdf).

**Result:** finite-dimensional primal/dual LP approximations for forward-start straddles, with numerics comparing Black–Scholes and Heston marginal models. **Important prior art:** Black–Scholes/Heston + robust LP experiments are established already; our contribution must instead focus on new reproducible **numerical verification and error budgets**, if there is a novel part. Institutionally relevant to the Imperial mathematical-finance research context.

### 20. Andersen (2008) — **A/O**
*Simple and efficient simulation of the Heston stochastic volatility model*. *Journal of Computational Finance*. [Author PDF](https://www.maths.univ-evry.fr/pages_perso/crepey/Finance/andersen%20vol%20sto.pdf).

**Result:** quadratically approximated (QE) variance simulation to address biases/problems in Heston simulation. **Not used by current code**: Week 5's Heston-*inspired* scenario discretisation is not Andersen QE and is not full Heston calibration. If we build true Heston marginals, audit and implement separately, with convergence checks.

## Software and verified numerics (not MOT mathematical theorems)

### 21. Johansson (2017) — **D (author/software citation verified)**
*Arb: efficient arbitrary-precision midpoint-radius interval arithmetic*. *IEEE Trans. Computers* **66**, 1281–1292. DOI [10.1109/TC.2017.2690633](https://doi.org/10.1109/TC.2017.2690633). [Arb official citation](https://arblib.org/credits.html).

**Relevance:** mature directed-rounding/ball-arithmetic software. **Not used** by our exact-rational verifier; do not claim that it certifies our current outputs.

### 22. SoPlex — **D**
[Exact rational LP solving guide](https://soplex.zib.de/doc-3.0.1/html/EXACT.php), Zuse Institute Berlin.

**Relevance:** can compute exact LP optima with correct GMP build/settings. **Not used** in this project. Our weaker but sufficient numerical outer-price certificates use exact rational **weak dual inequalities**, not exact primal optimality of the large lognormal LP.

## Consolidated dependencies and corrections

| Project statement | Evidence/derivation | Allowed claim | Prohibited overreach |
|---|---|---|---|
| Finite MOT primal/dual | Beiglböck et al. (2013); finite LP theory | Our exactly checked finite rational witnesses imply finite-grid optima | Infinite-dimensional duality for arbitrary nonsmooth claims without hypotheses |
| Relaxed marginals / outer approximation | Guo–Obłój (2019) + *our explicit push-forward proof* | A projected continuous martingale is feasible in the chosen relaxed LP | Directly applying Theorem 2.2 with a different/smaller relaxation budget |
| One-dimensional convergence rates | Guo–Obłój Theorem 2.5 | A smooth-payoff benchmark could use it after checking the hypotheses | Claiming that theorem's rate for call kinks |
| Entropic Newton research | De March (2018); Tang et al. (2026) | Our implementation independently reproduces a dense/matrix-free baseline | Claiming Newton-accelerated entropic MOT was invented here |
| Sinkhorn convergence | Chen et al. (2024) | Specific theoretical context for coordinate-potential methods | Transferring exponential rate to our Newton-CG or unbounded lognormal data |
| Nonlinear entropy duality | Doldi–Frittelli (2023/2024) | General financial/theoretical context | Treating it as our exact polyhedral LP dual theorem |
| Exact continuous numerical intervals | Our rational Gaussian/truncated-moment evaluator + rational dual inequalities | Outward numerical intervals valid conditional on proof/implementation correctness | Formal proof assistant verification, exact true continuous MOT extrema |
| Cited 2026 WEMOT / BAMOT | Chen–Xu–Zhang; Liang et al. | Related approaches for different market/marginal uncertainty | Claiming our current LP solves their formulations |
| Week 14 piecewise-linear payoff bounds | Elementary minimax affine-slope argument in Week 14 note | Certified projection budget for call portfolios / butterfly | A new theorem without prior-art comparison |

## External review needed before publication

1. Independent verification of the **projection-to-relaxed-LP** theorem and of the cellwise/tangent coefficient inequalities, including tail bins and rational rounding.
2. Confirm whether the binwise capacity inequalities and affine-slope projection bound are already explicit in martingale-transport or quantisation literature.
3. Check numerical reproducibility on another architecture and with an independent high-precision Gaussian library (e.g., Arb/MPFI); verify correct optimization signs and dual slack penalisation.
4. Obtain the full Tang et al. (2026) paper and run a *matched-tolerance* numerical comparison if an algorithmic speed claim is planned.
5. Decide whether the final output is a polished numerical-methods **portfolio research report** or whether a genuinely new, theorem-backed method exists that merits journal submission.

**Audit conclusion:** the existing mathematical direction remains coherent, but several originally informal descriptions must be narrowed. In particular, our financial/numerical contribution is a carefully checked **implementation and outer-certification pipeline**, not the invention of entropic MOT or an unqualified continuous-grid convergence theorem. This audit **does not constitute external peer review**.
