# Week 6 numerical results — continuous-GBM quantization and discrete robust bounds

**Release:** v0.6, 12 November 2026.  
**Reproduce:** `OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/06_continuous_marginals.py` from repository root.  
**Source:** `src/mot_finance/week6.py`, with existing LP, dual-hedge and Newton–CG solvers reused unchanged.

## 1. Research question and experimental setup

Can continuous lognormal risk-neutral marginals be approximated by discrete laws that (a) preserve convex order and have an explicit martingale witness, (b) approximate continuous-model payoffs with quantifiable error, and (c) support stable exact finite-state MOT LP and entropy-regularised Newton–CG pricing calculations?

All experiments use normalized discounted stock price \(S_0=1\), volatility \(\sigma=0.23\), \(T_1=0.5\), \(T_2=1\). We compare proportional forward-start payoffs \((Y-kX)^+\) with \(k\in\{1,1.10\}\), plus the absolute-strike increment payoff \((Y-X-0.04)^+\). A mathematically exact Gaussian-bin conditional expectation determines each finite-state model. No option-chain observations are used.

We test two quantities that must **not be conflated**: (i) convergence of a single generating Black–Scholes model's price to the continuous analytical/integral price, and (ii) variation of the **finite-grid model-independent MOT extrema** as the discrete marginals change.

## 2. Continuous generating model convergence

The analytical continuous price for \((Y-X)^+\) is **0.064810367824**. Selected projected-model prices:

| Quantile bins per increment | Quantized model price | Absolute model-price gap | Early-date W₂ coupling bound | Late-date W₂ coupling bound |
|---:|---:|---:|---:|---:|
| 4 | 0.064596913 | 2.1346e-4 | 0.0636413 | 0.0911106 |
| 8 | 0.064596913 | 2.1346e-4 | 0.0409369 | 0.0586403 |
| 16 | 0.064623909 | 1.8646e-4 | 0.0267254 | 0.0382920 |
| 32 | 0.064810095 | 2.7284e-7 | 0.0176860 | 0.0253428 |
| 128 | 0.064810095 | 2.7284e-7 | 0.0080083 | 0.0114761 |
| 1024 | 0.064810361 | 6.525e-9 | 0.0025817 | 0.0036997 |

The price error is not smooth as a function of \(n\) because the forward-start payoff has a kink. The L² projection error and corresponding W₂ *upper bounds* decrease much more regularly. Conditional Jensen guarantees nonnegative model-price error and nondecreasing projected payoff prices along nested dyadic partitions, but it does **not** guarantee a particular smooth rate.

**Crucial caveat:** The proportional payoff factorises: \(\mathbb E[(Y_n-kX_n)^+]=S_0\mathbb E[(M_n-k)^+]\), independent of refinement of the first-date bins, provided they preserve the mean. Thus this single payoff would be too weak as sole evidence of *joint* discretisation quality.

## 3. Exact finite-grid model-independent bounds

For the payoff \((Y-X)^+\), the finite-state LP gives:

| Bins | Terminal states after merging | Exact finite-grid lower | Projected model price | Exact finite-grid upper |
|---:|---:|---:|---:|---:|
| 4 | 10 | 0.046955775 | 0.064596913 | 0.068118865 |
| 8 | 36 | 0.036102557 | 0.064596913 | 0.077377084 |
| 16 | 136 | 0.031640656 | 0.064623909 | 0.079548959 |
| 32 | 528 | 0.030857865 | 0.064810095 | 0.080368801 |

The **32×528** LP has 16,896 primal transport entries (before accounting for equality constraints). At each resolution the model-specific projected-GBM witness price lies between the two exact *finite-grid* bounds, as it must. Primal LP feasibility and dual sub/superhedging inequalities were checked numerically, including the identity that expected witness hedge slack equals the distance from the model price to the bound.

The interval becomes noticeably wider between 4 and 32 bins. This is not a defect: the coarse quantized marginals permit much less dispersion/dependence than the finer ones. **No continuous-marginal MOT interval or convergence rate has been certified.** The observed finite-grid extremal sequences are data, not evidence of a universal monotonicity law.

## 4. Independent non-homogeneous payoff test

We added \((Y-X-0.04)^+\) precisely because it cannot be evaluated by a simple \(S_0\) factorisation. Conditioning on \(S_{T_1}\) gives a one-dimensional lognormal integral evaluated independently by adaptive quadrature. Its reference continuous value is **0.048062939** (rounded).

| Bins | Discrete model price | Difference from continuous | Finite LP lower | Finite LP upper |
|---:|---:|---:|---:|---:|
| 8 | 0.04801462 | 4.83e-5 | see CSV | see CSV |
| 16 | 0.04802027 | 4.27e-5 | 0.01841762 | 0.06287143 |
| 24 | 0.04803453 | 2.84e-5 | 0.01771256 | 0.06345448 |
| 32 | 0.04804452 | 1.84e-5 | 0.01742294 | 0.06370020 |

The dyadic nested-grid model prices increase towards the continuous benchmark, consistent with Jensen's inequality. The results use both Brownian increments; they avoid overinterpreting the relatively easy proportional-forward-start price convergence.

## 5. Entropic finite-grid error vs computational cost

For each proportional strike ratio \(k\in\{1,1.1\}\), we benchmarked five grids \(n\in\{4,8,16,24,32\}\), two pricing sides, and two ε policies: **40 solver configurations** in all. Every run met the independent reduced-gradient, column-marginal and conditional-martingale error requirements. Requirements: dual gradient ≤1e-8, maximum column error ≤1e-8, maximum conditional martingale residual ≤5e-6.

For the 32-bin \(k=1\) test:

| ε policy | ε | Lower-side signed payoff bias | Upper-side signed payoff bias | Lower/upper Newton–CG steps |
|---|---:|---:|---:|---:|
| fixed | 0.015000 | 0.00958554 | 0.00624814 | 21 / 29 |
| entropy ceiling 0.003 | 0.000865617 | 0.00020686 | 0.00036907 | 90 / 198 |

The bias budget \(\varepsilon_n\min(H(\mu_n),H(\nu_n))=0.003\) is a **mathematical inequality for the exact feasible entropic optimiser on the fixed finite grid**. The observed biases are computed using numerically approximate Gibbs couplings (with independently checked residuals) and exact finite-grid LP targets. Better regularisation accuracy costs significantly more Newton–Krylov iterations, especially for the upper side.

**Negative result:** Fixing ε at 0.015 makes the payoff gap relative to the exact finite-grid bound *larger* as the number of states grows. Therefore grid refinement by itself is not sufficient to improve entropy-regularised robust pricing.

## 6. Conditional variance

With the projected Black–Scholes transition \(Y_n=X_nM_n\), normalized conditional variance satisfies \(\mathrm{Var}(Y_n\mid X_n=x_i)/x_i^2=\mathrm{Var}(M_n)\). The theoretical continuous factor is \(e^{\sigma^2(T_2-T_1)}-1\). We verified this identity numerically at each size.

However lower/upper near-extremal entropy couplings with exactly the same two discrete marginals have different \(\mathrm{Var}(Y\mid X=x_i)\). The conditional-variance plot makes clear that vanilla marginal information does not identify intermediate conditional volatility dynamics.

## 7. Validation and reproducibility

- Existing Week 1–5 test suite: **108 tests**.
- New Week 6 tests: **38 tests** (including 15 bin-mean/Jensen tests, 12 varying-parameter martingale validations, LP hedging identities, quadratic-increment identity, nested dyadic convergence, entropic-hedge checks, and cash-increment comparisons).
- Combined: **146 tests passed** in the source environment.
- Exact finite-grid pricing configurations: **14** for proportional forward-start payoffs plus **7** cash-increment payoffs (**42 LP extreme solves** for two sides).
- Newton–CG configurations: **40**, with **40/40** satisfying the independently checked numerical thresholds.
- Continuous-model convergence checks: **20** proportional payoff configurations, plus **10** cash-increment configurations.
- Rerun log and interpreter/package versions are written to `results/WEEK6_ENVIRONMENT.json`.

### Research artifacts

- `src/mot_finance/week6.py` — exact Gaussian-bin quantisation, witness construction, L² coupling bounds, analytic model and independent cash-increment reference.
- `tests/test_week6_continuous_quantization.py` — mathematical, financial and numerical unit tests.
- `experiments/06_continuous_marginals.py` — complete benchmark regeneration.
- `results/week6_gbm_discrete_mot_bounds.csv`
- `results/week6_continuous_model_convergence.csv`
- `results/week6_entropic_vs_exact_bounds.csv`
- `results/week6_cash_increment_option.csv`
- `results/week6_cash_increment_continuous_convergence.csv`
- `results/week6_continuous_price_convergence.png`
- `results/week6_finite_grid_robust_bounds.png`
- `results/week6_log_normal_marginal_errors.png`
- `results/week6_entropic_pricing_bias.png`
- `results/week6_cash_increment_validation.png`
- `results/week6_conditional_variance.png`

## 8. Next research milestone (Week 7)

The major missing theorem is convergence of the **MOT extrema** against the continuous-marginal robust bounds, not just convergence of the projected Black–Scholes witness's price. We should study a discretisation justified by Guo & Obłój (2019), potentially including a controlled relaxed martingale constraint, compare it against our exact-witness discretisation, and quantify the discrepancy. This will require careful control of marginal error and a theorem that applies to the *whole admissible class* of martingale couplings, not just the Black–Scholes coupling.

Real option-chain calibration remains beyond the current synthetic model-validation scope and is **not needed** to deliver this intermediate numerical-analysis milestone.
