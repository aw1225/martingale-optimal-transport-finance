# Week 10 literature and novelty audit (12 November 2026)

This repository is a **working computational research study**. As of v0.10 there is **no established claim of a novel MOT theorem or numerical algorithm**.

| Research strand | Verified earlier work | Implication for this project |
|---|---|---|
| Relaxed martingale constraints + discretisation convergence | Guo and Obłój, *Annals of Applied Probability* **29** (2019), 3311–3347, DOI 10.1214/19-AAP1481, https://arxiv.org/abs/1710.07911 | Week 7's relaxed projection is a specialisation/implementation; do not present relaxation or stability as new. |
| Entropic martingale transport and nonlinear hedging duality | Doldi and Frittelli, *Finance and Stochastics* **27** (2023), 255–304, DOI 10.1007/s00780-023-00498-x | Entropy-based MOT duality and hedging interpretations are established. |
| Sequential/multimarginal entropic robust pricing | Engström, Källblad, Karlsson, *SIAM J. Financial Mathematics* **16** (2025), 988–1027, DOI 10.1137/24M1670573 | Important baseline if moving to path-dependent, multimarginal claims. |
| Sparse-Newton entropic martingale constraint algorithms | Tang, Shavlovsky, Rahmanian, Xiao, Ying, *Research in Mathematical Sciences* **13** (2026), article 59, DOI 10.1007/s40687-026-00637-8 | Newton acceleration and approximate martingale feasibility have existing algorithms. |
| Bid–ask robust calibration | Liang, Nutz, Sheng, Tissot-Daguette, *Bid–Ask Martingale Optimal Transport*, arXiv:2603.24605 (2026) | A practical future comparison, not implemented in v0.10. |
| Exact rational LP certificates | SoPlex exact LP interface, https://soplex.zib.de/doc-3.0.1/html/EXACT.php | Exact rational primal–dual verification is a standard technique. Its use here strengthens reproducibility; it is not a new concept. |

## What the current study actually contributes

1. A reproducible comparison of exact finite-state MOT, entropy-selected couplings, and continuous-pricing outer relaxations for explicit synthetic risk-neutral marginals.
2. An easily audited exact-rational finite-state MOT benchmark **and** a relaxed-projection counterexample with exact rational primal/dual witnesses.
3. A side-by-side implementation of full, redundant-equality-reduced, and lifted-residual-eliminated LP structures. The negative speed result is worth reporting honestly.
4. A specialised elementary mean-preserving call-payoff error inequality, plus binwise lifted outer constraints and cut-placement comparisons. **Novelty not established** for either inequality or cut placement.
5. Explicit separation of algebraically justified outer inequalities in exact arithmetic from the computed floating-point decimals, which are not interval-certified.

## Immediate publication positioning

Label the project **independent computational financial mathematics research** or **research report in preparation**. Do not claim publication, institutional sponsorship, novel theorem, formal interval certification, or reconstruction of any named institution's internal system.

Before considering preprint submission: perform wider bibliographic searches for lifted-moment outer approximations, verified numerical LP bounds, nonuniform marginal quantisation, and finite-grid robust hedge extraction; seek an external mathematical-finance review of the exact statement and assumptions; test a continuous model not chosen primarily for tractability; and reproduce all charts on another numerical environment.
