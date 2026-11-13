# Next research stage — verified lifted LP and efficiency

**Preserve v0.11 as a proof-carrying baseline.** The proof checker is independent of the LP solver and produces certified rational outer prices for continuous lognormal marginals.

1. Extend the **rational certificate** to Week 8/9's *lifted* cell-capacity constraints, including rigorous normal truncated quantile-integral interval bounds at arbitrary mass fractions. If a new constraint's interval-coefficient direction cannot be proved, do not add it.
2. Use **exact rational dual repair** for the lifted LP, treating all nonnegative and signed auxiliary variables carefully. Add adversarial signs, grid asymmetry and degenerate-market controls.
3. Compare Week 11 exact global-relaxation intervals against the provably lifted intervals at **identical** GBM parameters and identical rational budgets. Attribute tightening to distinct sources (payoff allowance, martingale relaxation, additional cuts).
4. Measure timings separately: Gaussian enclosure cost, LP candidate solve, exact certificate checking. Evaluate scaled n<=64, or report bottlenecks honestly.
5. Explore making the proof checker independently reviewed or formalised (Lean/Coq); external software proof review remains a dependency for highest-assurance claims.
6. Reconcile v0.10 and v0.11 working notes into one clear scholarly report; only claim the methods are original after completing thorough literature comparison.
