# Week 11 — Results and verification audit

**Pricing model:** discounted zero-carry GBM, `S0=1`, `σ=.25`, `T1=.25`, `T2=1`, `K=.04` in `(Y−X−K)^+`. All input constants are interpreted as exact rationals. Each continuous marginal is lognormal. The model's own two-time law is a martingale witness, but the bound is uniform over *all* martingale couplings of these marginals.

## Fully checked continuous-market outer intervals

| n × n | Rationally verified lower, outward 9dp | Rationally verified upper, outward 9dp | Interval width (approx.) |
|---:|---:|---:|---:|
| 4 × 4 | 0.000000000 | 0.153772858 | 0.153773 |
| 8 × 8 | 0.009907687 | 0.131745630 | 0.121838 |
| 12 × 12 | 0.016928893 | 0.121254127 | 0.104325 |
| 16 × 16 | 0.021861086 | 0.115094700 | 0.093234 |
| 24 × 24 | 0.026589715 | 0.108199393 | 0.081610 |
| 32 × 32 | 0.029382856 | 0.104329547 | 0.074947 |

The independently numerically integrated Black–Scholes model-specific price is approximately `0.069383594`, inside every interval. This quadrature is only a smoke test; the rigorous outer enclosure does not use this number.

The financial uncertainty between the *true* continuous lower/upper prices need not vanish as `n→∞`. The observed decrease in outer width is therefore **not evidence that both true extrema coincide**. Even with arbitrary grid refinement, only the excess conservatism should ultimately vanish under suitable conditions.

## Verified architecture

1. **Exact rational transcendental enclosures:** Machin arctan series for π, exact integer square-root brackets, rational-series bounds for Φ and exp, rational bisection for Φ−1, exact lognormal truncated-moment identity.
2. **Rationalised quantiser:** barycentric bin nodes are enclosed and rounded to rational 10-decimal values, with certified 12-decimal upward error radii.
3. **Rigorous transport budgets:** an explicit rowwise drift relaxation valid for projected *all* continuous martingale couplings, and a call-specific payoff error budget incorporating the rational mean mismatch.
4. **Signed LP:** SciPy HiGHS generates candidate dual multipliers.
5. **Exact dual repair:** coefficients and multipliers become exact `Fraction`s; every dual inequality is verified exactly, without a numerical feasibility tolerance.
6. **Standalone verifier:** recomputes the entire construction from model parameters, checks dual inequalities and objectives and prints outward-rounded values. Runs without site packages (`python -S`).

## Important limitations

- This uses the **global relaxed LP** from Week 7. The tighter *lifted* LPs of Weeks 8–9 still need a separate rational-data/interval-capacity certification implementation. Therefore do not compare the displayed prices directly to the Week 9 values obtained with different σ/maturities and floating coefficients.
- The exactness is mathematical/arithmetic under the implementation and proof assumptions. The system is not formally verified in Lean/Coq and has not received independent external code review.
- We do not claim the present 32×32 interval is close to the optimal continuous robust interval; its conservatism has measurable quantisation and relaxation components.
- Runtime metrics include high-precision Fraction calculations, and will not directly compare with floating-point sparse Newton/LP performance.
- The entropy-regularised solver from Weeks 1–6 remains part of the repository but is not used in the Week 11 *certificate*; this is a separate verification layer.

## Regression & reproducibility

At development time all **270 tests** pass, including 29 new exact-Gaussian/dual tests. All six stored JSON certificates were recomputed by the standard-library-only verifier; deliberate multiplier corruptions were rejected in the test suite.

```powershell
py -m pip install -e ".[dev]"
$env:OPENBLAS_NUM_THREADS = "1"
py -m pytest -q
py experiments/11_verified_lognormal_outer_bounds.py
py -S scripts/verify_week11_certificates.py
```

The **last command is the proof check**; running the experiment without the checker should not be considered a completed verification.
