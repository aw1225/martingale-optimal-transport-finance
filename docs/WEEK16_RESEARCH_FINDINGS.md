# Research consolidation v0.16 — algorithm reproduction and normal-model certificates

**Scope:** an independent, reproducible portfolio-level computational financial mathematics project. Publication/novelty is **not** required. Experimental models are synthetic; results are not market quotes.

## A. What was actually implemented

1. **Tang et al. Algorithm 1**, August 2025 arXiv v1: relaxed finite MOT with total rowwise drift-violation budget `delta` and entropy on transport *and auxiliary slacks*, alternating exact target-column scaling and fixed-target-potential Newton steps. The Newton direction uses the exact 3x3-per-source + one scalar arrowhead Hessian via Schur complement; no dense Hessian assembly is required for this block.
2. An **experimental SNS-style sparse full-Newton stage** implementing the paper's top-transport-mass sparsification of cross Hessian blocks, with line-search and damping. Not source-equivalent to the authors' implementation; no O(n²) wall-time claim is made.
3. A **Bachelier lifted/cellwise outer relaxation** using rigorously rational normal truncated first moments, capacity tangents, terminal-bin L¹ budgets, and existing exact-rational weak-dual certification. No historical proof modules were modified.
4. An independent standard-library certificate verifier operating under `python -O -S`, as well as matched-objective finite-state benchmarks and a consolidated financial-mathematics report.

## B. Distinguish the three martingale problems

- Exact finite MOT: row and column marginals + zero rowwise drift.
- Tang relaxed finite MOT: row and column marginals + summed absolute drift ≤ δ > 0. Entropy is applied to additional slack variables; regularisation strength is 1/η.
- Continuous-market outer MOT: exact *continuous* martingale law is projected through approximate rational quantiles and yields a finite global/lifted/cellwise **outer** admissible set. A rigorously controlled payoff projection allowance maps its finite extrema to continuous robust bounds.

These are not interchangeable; a small numerical gradient in a relaxed entropy solver is not an exact continuous-price certificate.

## C. Analytical identities checked for Algorithm 1

The dual is

    F = r·x + c·y + W·(a+b) + δu − (sum P+sum S+sum T+sum E+q)/η,

with

    P_ij = exp(η(−C_ij + x_i + y_j+(a_i+b_i)*v_j)−1),
    S_i=exp(ηa_i−1), T_i=exp(−ηb_i−1),
    E_i=exp(η(u−a_i+b_i)−1), q=exp(ηu−1).

Gradient blocks are `r-P1`, `c-Pᵀ1`, `W-Pv-S+E`, `W-Pv+T−E`, and `δ−sum(E)−q`.

For fixed target potential `y`, the negative Hessian divided by η has local blocks

    [ p0,    p1,        p1     ]
    [ p1,    p2+S+E,    p2−E   ]
    [ p1,    p2−E,      p2+T+E ]

and scalar coupling to `u` via `(0,−E,+E)`; `p_k=sum_j P_ij v_j^k`. Schur elimination yields the exact damped Newton step. The implementation has independent tests against dense Hessian inversion and finite differences. Setting sparse retention `rho=1` reproduces the analytic full Hessian-vector product on the tested configurations.

**Numerical caveat:** the printed `uncertified_objective_difference` subtracts the entropy objective at the current (possibly infeasible) exponential plan from the dual value. It is not a certified primal-dual gap, and may have either sign.

## D. Matched 5×7, lower-price benchmark (synthetic)

At δ=0.07, single BLAS thread; iteration counts are not directly comparable because alternating sweeps and sparse Newton iterations are different operations. SNS elapsed times include the warm-up, while SNS iteration counts exclude warm-up.

| η | Algorithm | Final ∥∇F∥∞ | Iterations | Status |
|---:|---|---:|---:|---|
| 5 | Alternating | 1.32e−7 | 24 | converged |
| 5 | sparse rho=1 | 4.76e−12 | 2 + warm-up | converged |
| 15 | Alternating | 1.81e−7 | 32 | converged |
| 15 | sparse rho=1 | 1.49e−7 | 2 + warm-up | converged |
| 35 | Alternating | 1.70e−7 | 67 | converged |
| 35 | sparse rho=0.15 | 1.53e−6 | 45 + warm-up | iteration limit |
| 35 | sparse rho=0.5 | 8.10e−8 | 13 + warm-up | converged |
| 35 | sparse rho=1 | 4.25e−9 | 4 + warm-up | converged |

No experimental proof of super-exponential convergence is claimed. The paper's η→∞ LP-approximation statement is distinct from convergence of Newton iterates.

## E. Verified Bachelier continuous-price comparisons

Early discounted marginal: `N(1,(1/8)^2)`; late: `N(1,(1/4)^2)`. The exact normal truncated-moment formula is

    I_v(p)=integral_0^p Q(u)du = p−v*phi(Phi^{-1}(p)).

The rigorous tangent/capacity construction is in `src/mot_finance/week16_bachelier.py`. For the increment call `max(Y−X−0.04,0)`, the normal model-specific reference is approximately `0.067843467`. The model-specific price must lie inside **every** robust outer interval; it is not the unknown MOT extremum.

| Bins | Lifted verified outer bounds | Cellwise verified outer bounds | Width reduction from lifted |
|---:|---|---|---:|
| 4 | [0,0.146135] | [0,0.144495] | 1.12% |
| 8 | [0.009001,0.121573] | [0.010325,0.119928] | 2.64% |
| 12 | [0.015918,0.111626] | [0.016179,0.110355] | 1.60% |
| 16 | [0.021297,0.106330] | [0.021596,0.105272] | 1.59% |

The butterfly control payoff `Z⁺−2(Z−0.04)⁺+(Z−0.08)⁺`, `Z=Y−X`, has model-specific price ≈ `0.002890391`. The full dataset records its eight certified comparisons; the incremental gain from columnwise budgets is only about 0.01–0.16% on the tested grids. This is a valuable negative result.

The *raw* LP solve uses floating-point HiGHS; the exact rational weak-dual check and analytical projection argument justify the **outer** enclosure conditional on the derivations and checker. No claim is made that either endpoint is the continuous optimal endpoint.

## F. Reproducibility and acceptance criteria

```bash
# from the extracted martingale-ot-finance root
python -m pip install -e ".[dev]"
OPENBLAS_NUM_THREADS=1 python experiments/16_tang_and_bachelier.py
python -O -S scripts/verify_week16_certificates.py
OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

All 335 automated regression tests passed in a full run. The historical standard-library rational certificate verifiers from Weeks 11, 12, 13 and 14 were also rerun successfully, and the eight new v0.16 rational certificates passed the independent checker.

The 20-page research portfolio manuscript is `paper/portfolio_research_report_v0_16.pdf`; LaTeX source accompanies it. Numerical outputs are in `results/week16_*.csv` and `results/week16_*.png`.

**Remaining limitations:** non-peer-reviewed mathematical derivations; no author-provided Tang source benchmark; no published-version line-by-line comparison; synthetic marginals only; small matched finite grids rather than 800-state scaling; sensitive Hessian sparsification; exact arithmetic checks depend on correct code and mathematical inequality derivations rather than an independent proof assistant.
