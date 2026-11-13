# Martingale Optimal Transport for Robust Derivative Pricing — v0.16

**Independent, research-level portfolio project. Publication is optional.**

This release consolidates a tested research codebase for two-marginal martingale optimal transport, entropy-regularised pricing, numerical algorithms, and exact-rational *continuous outer* price certificates. It is neither a trading strategy nor an institutional collaboration.

## Start here

- **Consolidated 20-page mathematical finance report:** [`paper/portfolio_research_report_v0_16.pdf`](paper/portfolio_research_report_v0_16.pdf)
- **Detailed technical results and acceptance criteria:** [`docs/WEEK16_RESEARCH_FINDINGS.md`](docs/WEEK16_RESEARCH_FINDINGS.md)
- **Resume/portfolio description:** [`docs/RESEARCH_PORTFOLIO_SUMMARY_V16.md`](docs/RESEARCH_PORTFOLIO_SUMMARY_V16.md)
- **Next steps and remaining limitations:** [`docs/NEXT_RESEARCH_DECISIONS.md`](docs/NEXT_RESEARCH_DECISIONS.md)

## Install and reproduce

```bash
python -m pip install -e ".[dev]"
OPENBLAS_NUM_THREADS=1 python experiments/16_tang_and_bachelier.py
python -O -S scripts/verify_week16_certificates.py
OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

On Windows PowerShell use `$env:OPENBLAS_NUM_THREADS = "1"` and replace `python` with `py` where appropriate. For a no-install source run, set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH = "src"`). The independent `python -O -S` verifier imports no NumPy or SciPy.

**Verification status:** full 335-test suite passed; eight v0.16 rational normal-model certificates verified; historical Week 11–14 rational certificate checkers rerun successfully. Float solver candidates and their stopping flags are *not* themselves exact financial price certificates.

## New v0.16 components

- `src/mot_finance/tang_algorithms.py`: alternating Sinkhorn–Newton and experimental sparse Newton methods for Tang et al.'s *relaxed* entropy dual; independent gradient/Hessian and matched-optimiser tests.
- `src/mot_finance/week16_bachelier.py`: standard-library rational capacity tangents, bin-error upper bounds, and normal-model lifted/cellwise LPs.
- `experiments/16_tang_and_bachelier.py`: CSVs and figures for matched synthetic tests and continuous Bachelier price enclosures.
- `scripts/verify_week16_certificates.py`: independent rational certificate checker that rejects corrupted source hashes and multipliers.
- `paper/portfolio_research_report_v0_16.tex` and `.pdf`: coherent derivations, results, financial interpretation, prior art, and limitations.

## Historical release notes

The sections below preserve the chronological development as an audit trail. Where earlier claims differ from the v0.16 summary, use the current report and verified test outputs.

---

> **Week 15 literature and methods audit (13 November 2026):** We completed a technical review of Tang et al. (uploaded arXiv v1; published 2026), independently assembled their finite relaxed-MOT LP, checked their unconstrained entropy dual gradient/Hessian action, and compared it with our v0.14 formulation. This is a **portfolio research implementation**, not a reproduction of their SNS algorithm or a claimed novel theorem. See [Week 15 technical audit](docs/WEEK15_TANG_DEEP_TECHNICAL_AUDIT.pdf) and [next-stage roadmap](docs/WEEK15_NEXT_RESEARCH_PLAN.md). Reproduce with `python experiments/15_tang_overlap_and_relaxation.py`, and run `python -m pytest -q`.

# Entropic Martingale Optimal Transport — research repository v0.14

## Week 14: source-by-source literature audit and payoff-aware normal-model certificates

**Critical reading:** `docs/WEEK14_PAPER_BY_PAPER_AUDIT.md` checks 22 cited or related publications/documents individually. It distinguishes full-text technical reading from abstract-only evidence and records precise theorem assumptions. A major prior-art correction is Hadrien De March (2018): entropy + Newton for MOT was already established. The smooth-payoff rate in Guo–Obłój (2019, Thm 2.5) cannot directly be invoked for kinked call options.

**New computational result:** `src/mot_finance/week14_exact.py` implements rationally certified barycentric **Bachelier/normal** marginals, and a derivative **call-portfolio/hinge** projection error controlled by minimax subtraction of an affine function. The error bound improves over a per-call triangle bound for a butterfly, but is an elementary Lipschitz observation, not asserted as a novel theorem. Independent Bachelier model prices check the global continuous robust enclosures for 4, 8, 12 and 16 bins; an affine payoff is a zero-projection-error control case.

**Week 14 files:**
- `docs/WEEK14_PAPER_BY_PAPER_AUDIT.md`: paper-by-paper evidence audit, caveats, and novelty correction.
- `docs/WEEK14_PIECEWISE_AFFINE_ERROR_THEORY.md`: full mathematical derivations.
- `docs/WEEK14_RESULTS_AND_LIMITS.md`: pricing tables, computational timings, verification status.
- `experiments/14_bachelier_payoff_family.py`: floating optimizer candidates + exact-rational market inputs, CSVs and plots.
- `scripts/verify_week14_certificates.py`: independent, standard-library-only exact rational rechecker.
- `results/week14_bachelier_rational_certificates.json`: twelve input and dual certificates.
- `paper/working_note_v0_14.pdf`: revised working paper with the literature corrections.

Run from repository root:

```bash
python -m pip install -e ".[dev]"
OPENBLAS_NUM_THREADS=1 python experiments/14_bachelier_payoff_family.py
python -O -S scripts/verify_week14_certificates.py
OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

**Scope:** certificates are mathematically justified outer enclosures conditional on the audited quantisation and weak-duality proofs, not exact continuous MOT optima, independent formal proof-assistant certificates, or proof of a new published theorem. Normal/Bachelier prices may be negative, so this is a natural model for normal-rate-style payoffs rather than unrestricted equity stock prices.

---

# Entropic Martingale Optimal Transport — research repository v0.13

## Week 13: certified terminal-bin residual bounds and columnwise L1 relaxation

This stage strengthens the Week 12 verified lifted continuous-MOT outer price
bounds with rigorously evaluated **per-terminal-bin absolute quantisation
errors**. For signed residuals `w_ij`, any projected continuous martingale obeys
`sum_i |w_ij| <= e_j`, where `e_j` is the certified deviation in terminal bin
`j`. We implement an exact columnwise-L1 extended LP, a sparse cutting-plane
alternative, and a separate **Python standard-library-only rational checker**.

Main 32×32 result, payoff `(Y-X-0.04)^+`, discounted lognormal marginals:
- Verified v0.12 outer interval: `[0.030765802, 0.099092022]`.
- **Verified v0.13 outer interval: `[0.030885530, 0.098626158]`**.
- Interval width reduced by **0.86%** at that grid; by **1.03–2.92%** across
  the 4–16-bin grids. Extra constraints increase solve time at larger grids.
- Independent strike/ratio cases `(Y-X-0.10)^+` and `(Y-1.10X)^+` were checked.
- **295 regression tests pass**. All **12** candidate certificates independently
  reverified under `python -O -S` with no NumPy/SciPy imports.

**This is a conservative enclosure of the continuous *model-independent*
pricing interval, not a computation of the true extremal endpoints.** It is
not yet an original theorem, a production-speed optimizer, a market-data
calibration, or an externally peer-reviewed publication.

### Reproduction

```bash
python -m pip install -e ".[dev]"
OPENBLAS_NUM_THREADS=1 python experiments/13_cellwise_certificates.py
python -O -S scripts/verify_week13_certificates.py
python -m pytest -q
```

PowerShell: set `$env:OPENBLAS_NUM_THREADS = "1"` and use `py` in place of `python`.

### Week 13 research files

- `docs/WEEK13_CERTIFIED_CELLWISE_THEORY.md` — complete inequality and weak-dual proof.
- `docs/WEEK13_NUMERICAL_RESULTS.md` — three payoff families and scaling caveats.
- `docs/WEEK13_NOVELTY_AND_NEXT.md` — literature and Week 14 priorities.
- `src/mot_finance/week13_exact.py` — standard-library-only rational capacities/LP/dual checker.
- `src/mot_finance/week13.py` — SciPy candidate solver and cutting-plane comparison.
- `results/week13_rational_certificates.json` — 12 independently checked certificates.
- `results/week13_method_comparison.csv` — recorded intervals and runtime comparisons.
- `paper/working_note_v0_13.pdf` and `.tex` — updated 12-page working note.

---

# Entropic Martingale Optimal Transport — research repository v0.12

## Week 12: rationally verified lifted continuous-MOT price enclosures

This release extends the **Week 11 exact-rational lognormal certificate pipeline** to the stronger terminal-bin **lifted LP** developed in Weeks 8–9. Critical correction: rationally rounded bin barycentres introduce certified **row and column residual allowances**; Week 8 equalities must not be reused unchanged. Every Gaussian truncated-moment/capacity tangent, finite LP coefficient, and weak dual bound is rebuilt with exact `fractions.Fraction` in a standard-library verifier.

For discounted lognormal marginals `S0=1, v1=1/8, v2=1/4` and payoff `(Y-X-1/25)^+`, the **32×32** continuous-price outer interval improves from Week 11's `[0.029382856,0.104329547]` to **`[0.030765802,0.099092022]`** (outward nine-decimal numbers). This is an **8.83% narrower outer interval**, not a known continuous optimal price interval and not a real-market quote. Six resolutions 4–32 were independently reverified.

- Derivation: `docs/WEEK12_VERIFIED_LIFTED_THEORY.md`
- Results: `docs/WEEK12_CERTIFIED_LIFTED_RESULTS.md`
- Literature/novelty audit: `docs/WEEK12_NOVELTY_REVIEW.md`
- Exact source: `src/mot_finance/week12_exact.py`
- Floating-point LP *candidate* generator: `src/mot_finance/week12.py`
- Proof manifest: `results/week12_verified_lifted_certificates.json`
- Independent no-SciPy/no-NumPy verifier: `scripts/verify_week12_certificates.py`
- Working paper in `paper/working_note_v0_12.pdf` and `.tex`.

```bash
python -m pip install -e ".[dev]"
OPENBLAS_NUM_THREADS=1 python experiments/12_certified_lifted_bounds.py
python -S scripts/verify_week12_certificates.py
python -m pytest -q
```

This is a mathematically justified numerical verification pipeline conditional on the displayed derivation and checker correctness, **not** a proof-assistant verified theorem, a novelty claim, or exact endpoints of the continuous MOT problem.

---

# Entropic Martingale Optimal Transport — research repository v0.10

## Week 11 — Auditable rational verification for continuous lognormal prices (v0.11)

The new output is a machine-checkable **continuous-marginal price enclosure**, not just a floating-point solver gap. For discounted Black–Scholes marginals (`S0=1`, `σ=1/4`, `T1=1/4`, `T2=1`) and payoff `(Y-X-1/25)^+`, we use rational Taylor remainders to enclose the normal CDF/quantiles, barycentric bin means and absolute quantisation errors; the finite LP dual is checked in exact fractions, independent of SciPy.

At 32×32, the **outward-rounded nine-decimal** interval is `[0.029382856, 0.104329547]`. This is an outer enclosure of the unknown robust interval, not its exact endpoints. The model-specific Black–Scholes price (approximately `0.069383594`, numerical quadrature) lies inside.

**Separate generator and proof checker:**

```bash
python experiments/11_verified_lognormal_outer_bounds.py
python -S scripts/verify_week11_certificates.py
```

The `-S` verifier uses only the Python standard library, reconstructs the lognormal input bounds, and checks every rational dual inequality. Full theory: `docs/WEEK11_CERTIFIED_LOGNORMAL_THEORY.md`; results: `docs/WEEK11_RESULTS.md`; manifest: `results/week11_verified_rational_certificates.json`. This baseline certifies the **global relaxed LP**, not yet the tighter Week 8–9 lifted capacities. No interval-based lognormal claim is made without running the checker.


**Week 10 research status (12 Nov 2026):** exact *rational-arithmetic* finite MOT and relaxed-projection primal/dual certificates, reusable sparse lifted-LP matrices, an algebraically equivalent terminal-error-eliminated formulation, and a controlled accuracy/runtime benchmark. **241 automated tests passed.** The lognormal continuous-market price decimals remain **numerical approximations**, not outward-rounded formal interval certificates. A five-page working manuscript PDF and its LaTeX source are included in `paper/`.

**Quick start:** `python -m pip install -e ".[dev]"`; `python -m pytest -q`; `OPENBLAS_NUM_THREADS=1 python experiments/10_exact_certificates_and_structural_lp.py` (PowerShell: set `$env:OPENBLAS_NUM_THREADS = "1"` first). Rebuilding the paper: `cd paper && pdflatex working_note_v0_10.tex` (twice for references).

**Read first:** [`docs/WEEK10_EXACT_CERTIFICATES_AND_STRUCTURE.md`](docs/WEEK10_EXACT_CERTIFICATES_AND_STRUCTURE.md), [`docs/WEEK10_NUMERICAL_RESULTS.md`](docs/WEEK10_NUMERICAL_RESULTS.md), [`docs/WEEK10_NOVELTY_AND_LITERATURE_AUDIT.md`](docs/WEEK10_NOVELTY_AND_LITERATURE_AUDIT.md). Full exact rational certificate data: `results/week10_exact_rational_certificates.json`.

---

# Entropic Martingale Optimal Transport — research repository v0.9

**Week 9:** A theorem-backed factor-two reduction in the analytic projection buffer for call-type payoffs, mass-adapted terminal-bin tangent anchors, and finite-budget adaptive cutting-plane comparisons. **225+ regression tests** and detailed numerical audit documents. The computed financial price intervals are floating-point approximations of exact-arithmetic outer inequalities, **not** formally interval-certified quotes.

Read `docs/WEEK9_SHARP_PROJECTION_THEORY.md`, `docs/WEEK9_NUMERICAL_RESULTS.md`, and `docs/RESEARCH_MANUSCRIPT_OUTLINE.md` first.

**Reproduce Week 9:** `python -m pytest -q`; `python experiments/09_projection_and_cut_placement.py`; `python experiments/09_adaptive_constraints.py` (set `OPENBLAS_NUM_THREADS=1` for reproducible performance comparisons). Every prior week is preserved below for provenance.

---

# Current release: v0.9 — sharper call-price projection bounds and mass-adapted lifted LP constraints

# Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing

**Current release v0.6 (Week 6):** continuous-lognormal marginal approximation using martingale-preserving conditional-expectation quantization, explicit Wasserstein coupling bounds and two independent financial pricing benchmarks. Weeks 1–5 remain included.


## Week 8 — Lifted terminal-cell martingale relaxations (v0.8)

We extend the Week 7 continuous-price outer LP with hidden terminal-bin signed-error variables. Conditional moment identities and tangent outer cuts to exact lognormal residual-capacity functions tighten the outer bounds while preserving the universal inclusion of all projected continuous martingale couplings.

- Derivation: [`docs/WEEK8_LIFTED_RELAXATION_THEORY.md`](docs/WEEK8_LIFTED_RELAXATION_THEORY.md)
- Numerical results: [`docs/WEEK8_RESULTS.md`](docs/WEEK8_RESULTS.md)
- Main solver: `src/mot_finance/week8.py`
- Reproduction: `python experiments/08_lifted_outer_bounds.py`
- Results: `results/week8_lifted_comparison.csv`, `results/week8_enclosure_widths.png` and `results/week8_cost_accuracy.png`
- Tests: `tests/test_week8_lifted.py`

**Key limitation:** A stronger bound requires more variables and constraints. Week 8 is not a runtime win and is not interval-arithmetic certified.


## Run Week 6 — continuous Black–Scholes to finite MOT

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python experiments/06_continuous_marginals.py
```

On PowerShell set `$env:OPENBLAS_NUM_THREADS = "1"` and run `py experiments/06_continuous_marginals.py`.

**Week 6 validated:** 146 tests; 21 finite-grid pricing configurations (lower and upper LPs), 40 entropy-regularized Newton–CG configurations, 30 high-resolution model-convergence diagnostics. New datasets and six plots are in `results/`.

The important **mathematical distinction** is that quantizing a continuous GBM model via conditional expectations gives a provably convergent *model-specific* payoff approximation and a feasible martingale witness, but **does not by itself prove convergence of the entire continuous-marginal MOT robust interval**. Read [`docs/WEEK6_CONTINUOUS_MARGINAL_THEORY.md`](docs/WEEK6_CONTINUOUS_MARGINAL_THEORY.md) and [`docs/WEEK6_RESULTS.md`](docs/WEEK6_RESULTS.md).

---

## Run the previous Week 5 experiment

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python experiments/05_model_pricing.py
```

On Windows PowerShell use `$env:OPENBLAS_NUM_THREADS = "1"` before running.

The script creates 4 CSV files and 3 figures in `results/`. Full methods and interpretations are in `docs/WEEK5_FINANCIAL_MODEL_DERIVATION.md` and `docs/WEEK5_RESULTS.md`.

**Important:** continuous Black–Scholes and discrete CRR distributions are different at finite resolution; don't claim a continuous Black–Scholes price must belong to the finite CRR MOT interval. The Heston extension is an explicitly simplified, discretised **Heston-inspired** scenario model, not a full Heston simulation or real option-chain calibration. See mathematical report for all limitations.

---

# Entropic Martingale Optimal Transport for Model-Independent Derivative Pricing

**Status:** research prototype **v0.4 (Week 4 joint grid–epsilon studies, 12 November 2026)**; synthetic benchmarks only. No market-data calibration or empirical alpha claim.

A mathematically transparent, reproducible Python project for **two-marginal martingale optimal transport (MOT)** and entropy-regularised robust pricing.

## The research question

How do entropic regularisation, discretisation, and solver accuracy interact when approximating **model-independent bounds** for path-dependent derivatives?

## First benchmark

- Underlying discounted asset at T1: x=(0.8,1.0,1.2), probabilities mu=(0.25,0.5,0.25).
- Underlying at T2: y=(0.6,0.8,1.0,1.2,1.4), probabilities nu=(0.0625,0.25,0.375,0.25,0.0625).
- Marginals were **constructed from a genuine trinomial martingale transition**, preserving convex order exactly.
- Payoff: Phi(x,y) = max(y-x,0), a forward-start-style option on the price increment.
- Robust lower/upper bounds: solve LP over all nonnegative joint probability matrices with exact marginals and conditional martingale constraints.
- Entropic models: for each side minimise signed payoff + epsilon * KL(pi || mu tensor nu) on the **same feasible set**; a custom stable softmax-dual L-BFGS implementation solves this.

**Note:** E_pi[Phi] under the regularised optimizer is **an interior approximation, not an exact robust bound**. The exact discrete bounds come from LP.

## Mathematical formulation

M(mu,nu) = {pi>=0: pi 1=mu, pi^T 1=nu, sum_j pi_ij (y_j-x_i)=0 for each i}.

P_lower = min_{pi in M} <Phi, pi> ; P_upper = max_{pi in M} <Phi, pi>.

For epsilon>0, solve min_{pi in M} sign*<Phi,pi> + epsilon KL(pi || mu tensor nu), sign=+1 for lower and -1 for upper.

To eliminate row marginals, parameterise

pi_ij = mu_i * softmax_j(log nu_j + (g_j + h_i(y_j-x_i)-sign*Phi_ij)/epsilon).

Optimise a smooth convex dual in g,h, with gauges fixed by g_0=h_0=0. The dual gradient gives marginal and martingale residuals.

## Week 2 — new in v0.2

- Analytic dual **Hessian** as a row-weighted conditional covariance; independently verified against central finite differences.
- A **gauge-fixed damped Newton solver** with curvature-aware regularisation, bounded steps and Armijo line search; direct L-BFGS comparator.
- Exact distinction between the signed regularised *dual lower bound* and a Gibbs coupling that has not yet satisfied all equality constraints.
- Small-case **feasible projection** to construct a numerical regularised primal–dual gap. See `docs/WEEK2_DUAL_NEWTON_DERIVATION.md` for the important certificate limitations.
- Additional **5x7 strictly feasible** exponential-tilt martingale benchmark; repeatable method comparisons and timings in `results/week2_solver_benchmark.csv`.
- 30 passing automated tests, including gradient and Hessian finite-difference checks.

**Week 2 research note:** `docs/WEEK2_DUAL_NEWTON_DERIVATION.md`

## Week 3 — new in v0.3

- Exact **Hessian–vector products** and Jacobi-preconditioned **damped Newton–CG**; no dense Hessian needed for a Newton–Krylov solve.
- Independent physical stopping conditions on **all column marginals** and **conditional martingale errors** (important at low-probability states).
- Martingale-consistent **fixed-model quadrature refinement**, 5×7 through **129×193** grids.
- Six grid levels, three ε values, two pricing directions, and 96 recorded scaling comparisons against dense Newton and L-BFGS.
- ε-continuation, condition-number and grid-refinement experiments; all three diagnostic plots and source CSVs included.
- **54 passing tests** in the current source tree.

Read [`docs/WEEK3_MATRIX_FREE_DERIVATION.md`](docs/WEEK3_MATRIX_FREE_DERIVATION.md) and [`docs/WEEK3_NUMERICAL_RESULTS.md`](docs/WEEK3_NUMERICAL_RESULTS.md).

**What we can claim:** numerical feasibility and reproducibility on tested synthetic grids, not a new martingale-OT algorithm, continuous-market pricing certificate, or universal speedup. Although `newton_cg` met every independent tolerance in the Week 3 matrix-free suite, L-BFGS also outperformed it in some configurations that met the target.

## Week 4 — new in v0.4

- Four independently priced payoffs, including a martingale quadratic-increment identity whose exact expectation follows from marginal moments.
- **160 joint grid–epsilon Newton–CG runs**, with **160 meeting the reported physical error thresholds**; original 54 Week 3 tests retained.
- Entropy-derived **pathwise feasible LP dual hedges** in both directions, combined into **80 finite-grid outer robust-price intervals**.
- A simple **finite-discrete entropy-bias bound** using mutual information; a resolution-dependent epsilon policy `eps=0.12h/min(H(mu),H(nu))` with an explicit `0.12h` theoretical finite-grid bias ceiling for *exact* entropic solutions.
- **36** small-grid projected feasible primal/regularised dual comparisons, with all residuals and tiny numerical signed gaps reported rather than hidden.
- **80 automated tests passed** (including new Week 4 tests) and multiple new CSVs and plots.
- Scientific limitation: numerical finite-grid benchmarks; *no* verified interval-arithmetic prices, continuous-MOT convergence guarantee or real-market calibration.

Documentation: [`WEEK4_THEORY_CERTIFICATES.md`](docs/WEEK4_THEORY_CERTIFICATES.md), [`WEEK4_NUMERICAL_RESULTS.md`](docs/WEEK4_NUMERICAL_RESULTS.md) and [`WEEK4_NEXT_SESSION.md`](docs/WEEK4_NEXT_SESSION.md).

## Quick start

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python experiments/01_toy_bounds.py
python experiments/02_newton_vs_lbfgs.py
python experiments/03_scaling_matrixfree.py
python experiments/04_joint_refinement_certificates.py
```

Results in `results/`:

- `toy_epsilon_sweep.csv`: exact LP bounds and regularised expected payoffs, with feasibility metrics
- `toy_regularization_bias.png`: pricing gaps versus epsilon
- `toy_martingale_residual.png`: martingale residual versus epsilon
- `week2_solver_benchmark.csv`: exact LP/dual comparison, iteration counts, gradient and martingale residuals, feasible correction and five-run median timings
- `week2_solver_iterations.png`: iterations versus epsilon for both methods and bound sides on the 5x7 benchmark
- `week2_gradient_residuals.png`: gradient accuracy and stopping tolerance on the same benchmark
- `week3_scaling.csv`, `week3_grid_refinement.csv`, `week3_hessian_conditioning.csv`, `week3_epsilon_continuation.csv`: Week 3 numerical records
- `week3_solver_scaling.png`, `week3_grid_refinement.png`, `week3_hessian_conditioning.png`: Week 3 diagnostic figures

Week 4 results in `results/`:

- `week4_joint_refinement.csv`: 160 joint runs; finite-grid LP prices, entropy bias, pricing hedge gaps, numerical convergence criteria.
- `week4_pricing_envelopes.csv`: 80 lower/upper hedging intervals.
- `week4_primal_dual_checks.csv`: 36 small-grid feasible correction/dual comparisons.
- `week4_quadratic_identity.csv`: exact martingale analytic control payoff.
- `week4_joint_refinement.png`, `week4_payoff_intervals.png`, `week4_pricing_envelopes.png`, `week4_hedging_certificates.png`.

## What is already implemented

1. Explicit martingale-consistent toy data (with a known feasible joint distribution).
2. Convex-order checks via call-option inequalities at all support knots.
3. Exact discrete lower and upper robust prices via SciPy HiGHS linear programming.
4. Row-exact entropic dual with analytic gradient **and Hessian**, log-sum-exp stabilisation, and independent column/martingale feasibility checks.
5. Damped dense Newton and L-BFGS benchmark, two-gauge handling, feasibility correction and numerical primal–dual bound diagnostics.
6. Reproducible epsilon sweeps, comparison CSV/plots, and 80 automated tests.
7. Matrix-free Hessian products, Newton–Krylov with optional physical stopping criteria, convex-order-preserving refinement, and scaling/continuation/conditioning experiments.

## Next research stages

- Stage 1: primal/dual LP certificates, exact known test cases, entropy duality write-up.
- Stage 2: **completed:** damped dense Newton, gauge and Hessian analysis.
- Stage 3: **Week 3 implemented:** matrix-free Newton–Krylov, physical stopping criteria, and convex-order-preserving grid family; **joint** epsilon/N error analysis is the next research step.
- Stage 4: **Week 4 implemented:** multiple payoffs, dual sub/superhedge certificates, finite-grid entropy bias and joint epsilon/grid study. **Next:** independent continuous-reference tests and model-derived financial marginals (Heston as extension).
- Stage 5 (optional): real options chains, arbitrage-free surface reconstruction, correct discounting and dividends.

## Scientific limits

- All pricing takes place under a risk-neutral **discounted** state-price process; with deterministic rates and dividends one must transform quoted prices consistently.
- Both benchmarks are intentionally small and synthetic. The dense Newton solver is a verified baseline, not a production-grade sparse Hessian algorithm.
- Separate **regularisation bias**, **grid error**, and **optimisation error**; never claim solver convergence from a pretty payoff plot. A small raw Gibbs dual identity is not a rigorous gap if the column or martingale constraints are violated; see Week 2 note.
- Generic discretisation of continuous marginals can violate convex order and make exact MOT infeasible. Use martingale-consistent constructions or principled repair/relaxation.
- Option prices are market data, not obtainable from SEC 10-K/13F filings. Real historical options data may require licences or academic access.

## Scientific references

See `docs/READING_LIST.md` and `docs/RESEARCH_PLAN.md`.

## Week 7 — Continuum outer pricing enclosures (v0.7)

This release now addresses a gap left open after Week 6: the distinction between a single model-generated martingale *witness* and convergence of **robust bounds over all continuous martingale couplings**.

- Independent exact-mean, equal-mass lognormal quantile-barycentre discretisation, with analytic L1 error estimates (no tail truncation).
- Universal relaxation on the **sum of absolute row-mass martingale residuals** with budget \(\delta=E_\nu|Y-r(Y)|\). This covers the projection of **every** continuous martingale coupling with the original marginal laws.
- Sparse, two-sided LPs and repaired floating-point dual lower/upper price inequalities, extended to continuous risk-neutral marginals by explicit Lipschitz/quantisation allowances.
- Mathematical convergence proof sketch, linked to prior Guo–Obłój martingale-relaxation work; no novelty claim.
- 14 nondegenerate continuum enclosures up to 96×96 states, 7 analytically known robust-bound controls, and an adversarial convex-order-infeasible grid pair that becomes feasible after relaxation.
- **168 automated tests passing** across Weeks 1–7 (see clean reproduction log).

Run: `python experiments/07_continuum_outer_enclosures.py`.

Read [Week 7 mathematical theory](docs/WEEK7_CONTINUUM_STABILITY_THEORY.md) and [Week 7 numerical results](docs/WEEK7_RESULTS.md).

**Important:** Enclosures are rigorously motivated inequalities in **exact arithmetic**, but current prices use floating-point inputs and HiGHS duals; they are *not formally verified interval-arithmetic enclosures*.
