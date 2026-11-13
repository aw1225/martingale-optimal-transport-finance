# Week 12 numerical report — rationally verified lifted price enclosures

## Goal and key correction

Week 11 supplied exact-rational weak-dual certificates for the **global** martingale-relaxed finite LP with lognormal continuous marginals. Week 8 supplied a stronger **floating-point** lifted LP with signed terminal-bin residual variables. This experiment combines the two, carefully correcting the lifted constraints for the rational rounding of every bin barycentre. As shown in `WEEK12_VERIFIED_LIFTED_THEORY.md`, failing to make that correction would invalidate containment of all continuous martingales.

## Financial specification

- Discounted Black–Scholes marginals, but unknown martingale dependence across the two maturities.
- `S0=1`, Gaussian logvol scales `v1=1/8`, `v2=1/4` (so `sigma=1/4`, `T1=1/4`, `T2=1`).
- Cash-increment payoff `Phi=(Y-X-1/25)^+`.
- Equal-probability quantile grids `n=m` with `n=4,8,12,16,24,32`.
- A **single mass-adapted capacity tangent per side and terminal bin** at fraction `1/n` of each terminal bin's mass; this is not directly comparable to the five-cut Week 9 float-only timing study.
- Both global and lifted values include the exact same certified payoff projection allowance.

## Results: conservative continuous-MOT outer price intervals

| Bins each | Week 11 global interval | Week 12 lifted interval | Width reduction |
|---:|:---:|:---:|---:|
| 4 | [0.000000000, 0.153772858] | [0.000000000, 0.147886509] | 3.83% |
| 8 | [0.009907687, 0.131745630] | [0.010167828, 0.123457159] | 7.02% |
| 12 | [0.016928893, 0.121254127] | [0.018035160, 0.113348282] | 8.64% |
| 16 | [0.021861086, 0.115094700] | [0.023700141, 0.107847082] | 9.75% |
| 24 | [0.026589715, 0.108199393] | [0.027974062, 0.102080687] | 9.19% |
| 32 | [0.029382856, 0.104329547] | [0.030765802, 0.099092022] | 8.83% |

Displayed endpoints have been rounded **outwards to nine decimal places**. The exact rational endpoint values live in the verifier-readable certificate manifest. The width percentage refers to the difference between the two *outer price-enclosure widths*, not relative error to unknown continuous optimum prices.

At `32×32`: global width is about 0.07494669; lifted width about 0.06832622, or 8.83% narrower. The still-conservative interval contains the independently computed model-specific Black–Scholes payoff price, approximately 0.069383594 (Week 11 numerical integral). This model price is a consistency check, **not** an upper or lower MOT extremum.

## Computational overhead

Adding cellwise residual variables and verified capacity inequalities increases LP dimension and HiGHS work. At `32×32`, the lifted LP has `2*n^2+n = 2080` variables, `64` mass equalities, and additional row/column residual, global budget and tangent inequalities. See `results/week12_certified_comparison.csv` for *actual counts* and candidate-generation wall time on the current machine.

The exact-rational verifier is separate from the floating LP and recomputes its data from scratch. Its work is not included in the HiGHS candidate-generation time. This prevents us from claiming an apples-to-apples speed-up versus the global LP, since Week 12's objective is **verified tightness**, not runtime superiority.

## Checks and limitations

1. Exact-rational Gaussian enclosures and tangent inequalities are independently compared with SciPy CDF/PPF numerical values; these latter comparisons are only tests, not the proof.
2. The new LP includes source-row rounding residuals and terminal-column rounding residuals. In the limit of exact barycentres they reduce to the Week 8 exact equalities.
3. Rational LP weak duals are checked without invoking an optimiser; deliberately corrupted dual values and hashes are rejected.
4. Both pricing directions are audited separately; all six intervals reproduced by `python -S scripts/verify_week12_certificates.py`.
5. We did **not** prove that the continuous optimal bounds are equal to the endpoints, that the lifted relaxation is novel, or that lifting improves runtime.
6. We have not used real bid/ask option data. The financial model is a controlled Black–Scholes marginal setting.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python experiments/12_certified_lifted_bounds.py
python -S scripts/verify_week12_certificates.py
python -m pytest -q
```

On PowerShell, run `$env:OPENBLAS_NUM_THREADS = "1"` before launching Python.
