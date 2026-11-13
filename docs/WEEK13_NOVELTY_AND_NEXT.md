# Research positioning and Week 14 priorities

**Current position.** Week 13's certified binwise capacities and compact column-`L1` polyhedral formulation make the synthetic continuous-MOT outer price intervals modestly tighter, across three call-type payoffs. We have not proved a new convergence rate, a new complexity estimate, or a new financial theorem.

## Literature and novelty

- Guo & Obłój (2019) established martingale-relaxed LP approximations and their convergence; that is existing theory we specialize and verify, not a discovery of our project.
- Recent structured multimarginal MOT work (Engström et al., 2025) establishes the broader numerical context, and recent entropic Wasserstein-relaxed MOT work (Chen, Xu & Zhang, November 2026) overlaps with aspects of our marginal-uncertainty motivation.
- The March 2026 bid--ask MOT paper by Liang, Nutz, Sheng & Tissot-Daguette provides a particularly relevant bridge to *real trading* conditions, but it requires different marginal constraints and is not solved by the current code.
- An **external academic novelty review** remains mandatory before making any claim of publishable innovation. We can prepare a two-page technical overview for a mathematical finance researcher rather than presuming approval.

## Strongest Week 14 tasks (ordered)

1. **Reduce the payoff-projection allowance rather than only the martingale relaxation.** This term still dominates much of the conservative width. Explore provable cell-dependent payoff bounds/duality that retain exact rational verifiability, particularly for the kink in the call payoff.
2. **Use additional synthetic marginal families.** An exactly audited normal/Bachelier pair or a model-generated convex-order pair could show that the method is not specific to lognormal inputs. Do not claim model-independent method validation from just the Black–Scholes marginal family.
3. **Improve solver scaling.** Benchmark decomposition or support-based column cuts with reusable LP structure; report matched-accuracy wall time, not just fewer iterations or variables.
4. **Independent audit.** Seek feedback on the mathematical projection/capacity theorem, rational Gaussian evaluations and novelty from a finance-OT researcher. A synthetic example and a fully reproducible certificate should accompany the note.
5. **Manuscript consolidation.** Replace the accumulating week-by-week narrative with a tightly focused numerical-methods paper: theory, verified computation, experimental comparisons, error decomposition, limitations and references. Keep the full historical development in appendices or the GitHub repository.
