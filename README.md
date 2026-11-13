# Martingale Optimal Transport for Robust Derivative Pricing

**Independent computational financial mathematics research · portfolio release candidate v1.0 (13 November 2026)**

[Technical report (PDF)](paper/portfolio_research_report_v1_0.pdf) · [Two-page research brief](portfolio/portfolio_research_brief_v1_0.pdf) · [Reproduction guide](REPRODUCE.md) · [Release audit](RELEASE_AUDIT.md)

> **Scope:** synthetic, two-date risk-neutral models; mathematical verification of **outer** robust-price enclosures, not claims of exact continuous optimal endpoints, live market calibration, trading profitability, or newly invented MOT methods.

## Research question

Given discounted asset-price marginals at two maturities, the joint distribution is unknown but constrained by the martingale condition. How tightly and reliably can we bound an exotic payoff across all admissible joint distributions, while accounting separately for numerical optimisation, entropy regularisation, marginal discretisation and arithmetic rounding?

The finite-state primal is

\[
\inf_{\pi\ge 0}\sum_{i,j}\Phi(x_i,y_j)\pi_{ij}
\quad\text{s.t.}\quad
\pi\mathbf{1}=\mu,\quad\pi^\top\mathbf{1}=\nu,\quad
\sum_j(y_j-x_i)\pi_{ij}=0.
\]

The research implements the corresponding finite LP and semi-static dual, entropy-regularised Newton solvers, relaxed-martingale methods, and conservative continuous-price outer bounds for normal and lognormal marginals.

## Key numerical results

| Verification target | Verified outcome | What it **does not** mean |
|---|---|---|
| Exact rational finite MOT, payoff `(Y-X-1/4)^+` | Lower `7/96`, upper `1/8`; matching rational primal–dual witnesses | Not continuous-market prices |
| Continuous lognormal model, `(Y-X-0.04)^+`, 32×32 bins | Rationally checked conservative outer interval `[0.030885530, 0.098626158]` | Endpoints are not known continuous MOT extrema |
| Continuous Bachelier model, `(Y-X-0.04)^+`, 16×16 bins | Outer interval approximately `[0.021596, 0.105272]` | Not a live option quotation |
| Tang et al. relaxed entropy formulation | Independent Algorithm 1 implementation and exploratory sparse full-Newton comparison | Not an author-code reproduction or 800-state performance replication |
| Regression suite | 335 tests passed in the v0.16 baseline; v1.0 repeats them | Passing code tests does not replace an external proof review |

The underlying exact rational certificate files, experimental CSVs and figures are retained in `results/`.

## Methodological contribution

This is an **independent reproduction, verification and comparative implementation** of established financial-mathematics methods. The principal value is integrating: (i) finite pricing–hedging duality; (ii) matrix-free and alternating Sinkhorn–Newton numerical methods; (iii) relaxations that preserve projections of every admissible continuous martingale; and (iv) a standalone rational-arithmetic certificate checker that does not trust floating optimisation termination.

The project also documents important negative findings: aggressive Hessian sparsification can stall, eliminating lifted variables may increase sparse matrix fill-in, and tighter LP relaxations often increase runtime while yielding only modest price-interval improvements.

## Quick start

**Requirements:** Python 3.11 or newer recommended, with NumPy, SciPy, Matplotlib and pytest. The package currently declares support for Python 3.10+; the v1.0 machine-tested environment is recorded in `ENVIRONMENT_TESTED.json`. This repository includes precomputed results, so figures can be inspected without rerunning the expensive experiments.

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m pytest -q
python -O -S scripts/verify_week16_certificates.py
```

For fair local performance comparisons use one BLAS thread (`OPENBLAS_NUM_THREADS=1` on Linux/macOS, `$env:OPENBLAS_NUM_THREADS='1'` in PowerShell) **before** running Python. Full reproducibility and time-consuming rational checks are documented in [REPRODUCE.md](REPRODUCE.md).

## Repository map

| Path | Contents |
|---|---|
| `paper/portfolio_research_report_v1_0.pdf` | 28-page consolidated mathematical and computational report |
| `portfolio/` | Two-page brief, CV entry, interview prompts and presentation notes |
| `src/mot_finance/` | Solvers, pricing models, relaxed LPs and exact-arithmetic modules |
| `tests/` | Original unit, numerical and adversarial certificate tests |
| `scripts/verify_week*_certificates.py` | Independent exact-fraction certificate verifiers, standard-library-only under `python -O -S` |
| `experiments/` | Reproduction of research figures and benchmark datasets |
| `results/` | Retained certificate manifests, CSV results and figures |
| `docs/HISTORICAL_RELEASE_LOG.md` | Full development log, preserved for provenance but not needed for a first reading |

## Scientific boundaries and attribution

The foundational martingale duality, relaxed MOT convergence, entropic Newton methods and sparse Sinkhorn–Newton algorithms are established in the literature; see Beiglböck–Henry-Labordère–Penkner (2013), Guo–Obłój (2019), De March (2018), and Tang et al. (2026). The complete bibliography and distinctions among the mathematical formulations appear in the report.

All experiments are synthetic. Exact-rational checks substantiate the stated finite-dimensional dual inequalities, **conditional on the mathematical derivations and verifier correctness**; they are not formally verified by an independent proof assistant and have not undergone external review. No claim is made to reproduce the authors' 800-state Tang benchmark. The project has not been peer reviewed or submitted for publication.

**Publishing note:** No open-source licence has been selected by the project owner. The repository should remain private until the author approves the name/attribution details, licensing terms, and any disclosure requirements for AI-assisted development or coursework use. Do not interpret the absence of a licence as permission to redistribute.
