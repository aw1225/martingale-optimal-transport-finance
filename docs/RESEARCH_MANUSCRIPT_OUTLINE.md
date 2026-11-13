# Working research manuscript blueprint (Weeks 1–9)

**Working title:** *Numerical Enclosures for Model-Independent Call Prices via Entropic and Lifted Martingale Transport*

**Truthful scope:** a reproducible computational study, **not yet a novel-theorem manuscript** and not an externally reviewed paper. Aim to show how rigorous mathematical formulations lead to effective, auditable numerical algorithms. In particular, note that the basic call-projection inequality is elementary and its novelty has not been established.

## 1. Motivation and no-arbitrage model

Risk-neutral marginals from vanilla prices; robust prices of two-time exotic calls; Strassen convex order; finite versus continuous martingale feasibility.

## 2. Discrete entropic MOT

Primal, semi-static dual, entropy penalty and Gibbs conditional distributions; L-BFGS, damped Newton, Newton–CG; gauge invariance, residuals, objective and dual gap.

## 3. Continuous-to-discrete bridges

Coupled conditional-expectation quantisation (feasible inner model), independent barycentric quantisation (outer LP), and why they should not be conflated; first-moment projection controls.

## 4. Lifted moment outer constraints

Signed terminal residuals, binwise residual capacity, concave envelope tangents, global L1 martingale budget, LP weak-duality audit.

## 5. New Week 9 specialised error analysis

Exact-mean call identity and factor-two payoff allowance; static mass-informed tangent placement; partial adaptive cutting planes and their limitations.

## 6. Computational experiments

Synthetic exact MOT witness, Black–Scholes/CRR price, independent cash-increment integration, regularisation sweeps, Hessian conditioning, grid refinement and continuous outer intervals; report exact *tested ranges* rather than over-generalising.

## 7. Financial interpretation

Robust bounds versus a model-specific price; semi-static sub/superhedges; relationship between uncertainty in inter-maturity coupling and vanilla calibration.

## 8. Discussion, limitations and reproducibility

Distinguish analytical bounds and finite LP numerical solutions from formal interval arithmetic. Clearly label Heston scenario approximation versus true Heston. Explicitly state payoff restrictions, model normalization, computational limits, and possible bid/ask extension.

## 9. Future research (not yet implemented)

Fast block-structured LP/dual warm starts; nonuniform adaptive quantisation; MPFR-directed-rounded validation; bid/ask input uncertainty; 3-marginal Asian/lookback claims.

## Core artefacts to present with portfolio

- Independent 12–18-page technical report, with relevant proofs in appendix.
- One reproducible repository with frozen code, versioned experiments, tests, environment and seed information.
- A 2-page research summary including a limitations paragraph.
- A 3-minute walkthrough: *financial question → mathematical constraint → numerical method → numerical error/accuracy result*.
