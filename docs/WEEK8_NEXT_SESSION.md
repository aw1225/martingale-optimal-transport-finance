# Week 9 — Research carry-forward

## Aim

Improve the dominant *continuous-marginal projection error*, reduce the computational overhead of lifted constraints, and evaluate the possibility of **validated** (directed-rounded) numerical certificates.

## Short priority list

1. **Sharper payoff projection allowance:** examine conditional payoff structure and Lipschitz improvements (not merely crude `Lx eX+Ly eY`); maintain validity *for every martingale coupling*.
2. **Constraint separation and active-set optimisation:** sparse per-cell cuts, dual-informed selection, LP basis/warm starts when supported, and a strict comparison against global and static-cut formulations.
3. **Verified numerics:** interval enclosures for normal quantiles, truncation integrals, LP coefficients and dual correction; ensure no claim of certification absent complete directed rounding.
4. **Reconcile two discrete approaches:** coupled quantisation (martingale-preserving feasible inner financial models) versus independent marginal quantisation (robust outer prices); design a mathematically correct comparison plot.
5. **Extend to finite bid/ask quote intervals:** carefully research the option-implied-marginal ambiguity framework before introducing market data.

## Questions

- What is the minimal extra LP formulation that retains all essential terminal-cell moment information?
- How much of the current outer interval is genuine MOT uncertainty versus numerical quantisation allowance?
- Can finite-dimensional numerical dual feasibility be checked with interval arithmetic without expensive general-purpose exact LP solvers?

## Scope/credibility rules

- A numerical improvement is **not** a theorem of rate or novelty.
- Discrete exact MOT and continuous MOT remain distinct.
- Informal IEEE floating-point dual audits must not be labelled formally verified intervals.
