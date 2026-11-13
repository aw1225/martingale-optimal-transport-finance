# Week 11 carry-forward — verification before more novelty claims

1. **Auditable interval arithmetic:** investigate a genuinely directed-rounding implementation (MPFR or equivalent) for normal CDF/inverse CDF and truncated lognormal moments; derive interval residual/dual corrections. Do not promote floating-point objective gaps to formal outer price intervals.
2. **Computational efficiency:** because terminal-error elimination increases sparse fill and did not improve benchmark runtime, test block decomposition of the terminal tangent constraints, basis re-use with a native HiGHS API if available, or primal/dual decomposition. Report solver version, matrix nonzeros, tolerances and multiple timings.
3. **Financial robustness:** add a second payoff family outside simple call positive parts, reporting its own properly proved transport allowance rather than reusing the factor-two rule.
4. **Sensitivity:** test nonuniform terminal grid allocation and exercise-boundary-focused adaptive refinement with conservative error budgets.
5. **External validation:** independently inspect the proof assumptions for the lifted signed-error capacities and compare with Guo–Obłój and modern verified LP implementations.
6. **Manuscript revision:** extend the current v0.10 working note, replace benchmark sample sizes with replicated trials, and include code/figure provenance in every results table.
