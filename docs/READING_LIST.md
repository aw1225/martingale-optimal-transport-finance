# Reading list (initial verified bibliography, 11 November 2026)

Start with the first three; subsequent works provide computational benchmarks and extensions.

1. Beiglböck, M., Henry-Labordère, P., & Penkner, F. (2013). *Model-independent bounds for option prices—a mass transport approach*. Finance and Stochastics 17, 477–501. DOI: https://doi.org/10.1007/s00780-013-0205-8 . Role: primal–dual and semi-static hedge interpretation.
2. Guo, G. & Obłój, J. (2019/2020). *Computational methods for martingale optimal transport problems*. Annals of Applied Probability. Accessible: https://ora.ox.ac.uk/objects/uuid:573544ae-f387-4066-bf6e-f64c306ead05 . Role: discretisation and convergence.
3. Henry-Labordère, P. (2019). *From (Martingale) Schrödinger Bridges to a New Class of Stochastic Volatility Models*. https://arxiv.org/abs/1904.04554 . Role: financial motivation and continuum/path-space extension, not identical to our two-time discrete formulation.
4. Chen, F., Conforti, G., Ren, Z., & Wang, X. (2024). *Convergence of Sinkhorn's Algorithm for Entropic Martingale Optimal Transport Problem*. https://arxiv.org/abs/2407.14186 . Role: theory and convergence.
5. Engström, L., Källblad, S., & Karlsson, J. (2025). *Computation of Robust Option Prices via Structured Multimarginal Martingale Optimal Transport*. SIAM J. Financial Mathematics 16(3), 988–1027. https://doi.org/10.1137/24M1670573 . Role: multi-maturity Asian/lookback computational comparison.
6. Tang, X., Shavlovsky, M., Rahmanian, H., Xiao, T., & Ying, L. (2026). *An efficient algorithm for entropic optimal transport under martingale-type constraints*. Research in Mathematical Sciences 13, 59. https://doi.org/10.1007/s40687-026-00637-8 . Role: sparse-Newton numerical acceleration and residual control.
7. Doldi, A., Frittelli, M., & Rosazza Gianin, E. (2024). *On entropy martingale optimal transport theory*. Decisions in Economics and Finance 47, 1–42. https://doi.org/10.1007/s10203-023-00432-y . Role: rigorous entropy and pricing-hedging duality.
8. Peyré, G. & Cuturi, M. (2019). *Computational Optimal Transport*. https://optimaltransport.github.io/pdf/ComputationalOT.pdf . Role: regularisation and numerical scaling.

## Week 14 source-verification addendum (12 Nov 2026)

**Read `WEEK14_PAPER_BY_PAPER_AUDIT.md` before citing any result from the earlier weeks.** It identifies the exact theorem assumptions and whether each source was inspected in full or only via abstract. The earlier list is not a substitute for this audit.

- Missing essential prior art now added: **Hadrien De March (2018), *Entropic approximation for multi-dimensional martingale optimal transport*, arXiv:1812.11104** (entropy + Newton).
- **Guo and Obloj (2019), Thm 2.2 vs Thm 2.5**: relaxed-MOT convergence for Lipschitz payoff is not the same as the smooth-payoff rate with bounded second derivatives. Calls/hinges fail the latter regularity condition.
- **Chen et al. (2024; revised 2026)** proves Sinkhorn convergence in its own EMOT regime, not automatically for our Newton-CG.
- **Chen, Xu and Zhang (2026)** is a W2-relaxed **second-marginal** method, not a proof of our rowwise martingale relaxation.
- **Tang et al. (2026)** was abstract/preview-level because the complete article was inaccessible in this run; get full text before a matched method comparison.
- Distinguish **Doldi & Frittelli (2023)** from **Doldi, Frittelli & Rosazza Gianin (2024)**; do not combine them into a single theorem or bibliography record.
