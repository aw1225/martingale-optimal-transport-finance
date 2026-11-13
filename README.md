# Martingale Optimal Transport for Robust Derivative Pricing

**Independent research portfolio | Computational Financial Mathematics | v1.0 (November 2026)**

This project studies model-independent pricing of two-date exotic derivatives using martingale optimal transport (MOT). It connects pricing–hedging duality, entropy-regularised algorithms, numerical discretisation and verified continuous-market outer price bounds.

> **Research scope:** Synthetic risk-neutral marginals; conservative outer enclosures rather than claimed exact continuous optimal endpoints. This is an independent implementation and comparative verification of established MOT methods, not a claim to a new pricing theorem.

## Research question

Given risk-neutral asset-price marginals μ and ν at two maturities, what price bounds can we establish for an exotic payoff when the joint law is unknown, subject to the martingale condition ℰ[Y|X]=X?

The finite-state formulation minimises (or maximises) Σᵢⱼ Φ(xᵢ,yⱼ)πᵢⱼ subject to prescribed marginals, nonnegativity and rowwise martingale constraints.

## Highlights

- Exact finite-state pricing–hedging LPs, convex-order checks and entropy-regularised Newton solvers.
- Matrix-free Newton–CG, alternating Sinkhorn–Newton and experimental sparse-Newton methods, with matched numerical benchmarks.
- Lognormal (Black–Scholes) and normal (Bachelier) model tests, including continuous marginal quantisation.
- Rational-arithmetic verification of conservative continuous robust-price enclosures and adversarial certificate tests.
- Explicit decomposition of regularisation, discretisation, optimisation and rounding errors.
- Negative findings on LP variable elimination, aggressive sparsification and cost/accuracy trade-offs.

**Selected checks:** exact finite-state rational price interval [7/96, 1/8] for a specified payoff; verified lognormal outer enclosure [0.030885530, 0.098626158] for a separate model/payoff and 32x32 discretisation; 335 numerical tests passed in the v1.0 baseline.

## Repository contents

- `paper/`: consolidated technical report
- `portfolio/`: two-page research summary, CV entry and interview preparation
- `src/mot_finance/`: solvers, financial models and rational verification
- `tests/`, `experiments/`, `results/`: reproducibility and benchmarks
- `REPRODUCE.md`: exact commands and verification instructions

The full v1.0 source-and-artifact upload is being staged from the tested local release archive; README links to its PDF and source files will become active after that upload.

## Attribution and limitations

The project builds on established work including Beiglböck–Henry-Labordère–Penkner (2013), Guo–Obłój (2019), De March (2018) and Tang et al. (2026). The project has not undergone independent mathematical peer review. The floating-point solver is not itself a formal numerical certificate, and the outer bounds do not claim to identify continuous MOT extrema.

**Visibility:** private pending owner review. No open-source licence has been selected.
