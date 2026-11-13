# Week 13 — Numerical results, interpretation and limitations

**Recorded on 12 November 2026.** Model marginal parameters: positive discounted lognormal with `v1=1/8`, `v2=1/4`, both forward means `E[X]=E[Y]=1`, independent of the particular admissible martingale dependence. All printed endpoints are conservative outer intervals, not the exact continuous MOT extrema.

## Core 4%-strike cash increment call

Payoff `Phi=(Y-X-0.04)^+`.

| Equal-probability bins | Previous v0.12 width | Certified column-L1 width | Improvement |
|---:|---:|---:|---:|
| 4 | 0.147886508 | 0.146361530 | 1.03% |
| 8 | 0.113289330 | 0.109982399 | 2.92% |
| 12 | 0.095313121 | 0.093537866 | 1.86% |
| 16 | 0.084146940 | 0.082915334 | 1.46% |
| 24 | 0.074106624 | 0.073247061 | 1.16% |
| 32 | 0.068326219 | 0.067740627 | 0.86% |

On the 32-bin grid, the conservatively outward-rounded new interval is **[0.030885530, 0.098626158]**. The independent Black–Scholes price of about `0.069383594` lies inside. (The analytic single-model price is not the continuous robust bound.)

## Two additional payoffs

We tested both `Phi=(Y-X-0.10)^+` and `Phi=(Y-1.10X)^+`, using the same certified marginal distributions. At 24 bins their width reductions relative to the v0.12 lifted relaxation are respectively **1.02%** and **1.12%**. At 16 bins, they are **1.88%** and **2.45%**. The model-specific continuous Black–Scholes sanity-check prices, computed by independent one-dimensional numerical quadrature, are approximately `0.049218163` and `0.049105281`; these lie inside their calculated outer enclosures.

This checks the implementation's stated linear-strike-payoff scope, not all exotic payoffs. Digital options and non-Lipschitz/unbounded-growth claims require different approximation-error arguments.

## Cost and accuracy

For the original 4%-strike payoff, the previous LP and the compact column-L1 LP had the following single-process elapsed solve-plus-candidate-certification times:

| Grid | Previous (s) | Compact (s) |
|---:|---:|---:|
| 8 | 0.0178 | 0.0240 |
| 16 | 0.0558 | 0.0951 |
| 24 | 0.1528 | 0.2917 |
| 32 | 0.3969 | 0.8784 |

The extra validity constraints cost computation. The numbers are **single machine-specific runs**, not robust performance estimates or scale-complexity laws. The 32-bin compact LP has 3,104 variables and 4,321 inequality rows versus 2,080 variables and 2,241 inequalities in the base formulation (including the same tangent anchors). Variable elimination and the original sparse-cut method remain interesting but are not uniformly faster.

The sparse signed-cut approach was compared on 8- and 16-bin cases; with three cut rounds it gave slightly wider price intervals than the compact formulation. Because its last candidates still violated unused `L1` constraints, it is a valid but less tight relaxation. It should not be described as a fully converged cutting-plane method.

## How to interpret the improvement

Tighter outer bounds reduce the overstatement of model risk introduced by the **discretisation relaxation**. This does **not** directly measure improvement in actual hedging P&L, real-world implied volatility fit, or optimality gap to the unknown true continuous extrema. Most of the interval's width remains genuine model uncertainty and conservative payoff quantisation allowances.

## Verification results

- 12 complete independent exact-rational input/dual/endpoints rechecks passed with `python -O -S`.
- 295 project-wide pytest tests passed, including 13 tests for the new stage.
- The Gaussian per-bin error formulas were checked against independent numerical quadrature split at the exact sign-change point; ordinary quadrature crossing the absolute-value kink was observed to produce misleading error estimates.
- Adversarial manifest tests reject altered signed objective values, invalid inequality-multiplier signs, and altered exact-module hashes.
- The verification uses exact rational fractions but depends on the correctness of the asserted analytical Gaussian remainder bounds and the code; a formal proof assistant or independently certified arithmetic backend would strengthen the chain further.

## Reproduction commands

```powershell
py -m pip install -e ".[dev]"
$env:OPENBLAS_NUM_THREADS = "1"
py experiments/13_cellwise_certificates.py
py -O -S scripts/verify_week13_certificates.py
py -m pytest -q
```

For a fresh release audit, extract the ZIP into a new directory and run the verifier and test suite independently; avoid using cached files from earlier builds.
