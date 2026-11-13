# Week 9 numerical report — cost and accuracy of call-price enclosures

## Scope

We study continuous two-maturity lognormal marginals using `S0=1`, `σ=0.23`, `T1=.5`, `T2=1`, discounted zero-carry prices, and payoff functions `(Y-X-.04)^+` and `(Y-X)^+`. At each equal-quantile bin count `n = 4, 8, 16, 24, 32, 48`, solve both pricing directions using the global Week 7 relaxation and four lifted tangent placements. Thus the main experiment has **60 configurations** (and 120 LP directions). All quoted runtimes are single-machine measurements and not deterministic complexity rates.

## Mathematical improvement

The previous analytic price-projection allowance `e_X+e_Y` is replaced with `(e_X+e_Y)/2`. Its proof in `WEEK9_SHARP_PROJECTION_THEORY.md` applies to **all** couplings with the given marginals. The LPs themselves are unchanged, so the gain is deterministic, not due to solver tuning.

## Largest grid (48 by 48)

| Payoff | Method | Previous outer width | New outer width | Measured two-solve time (s) | Inequality rows |
|---|---|---:|---:|---:|---:|
| Increment call | Global | 0.08192887 | 0.06886501 | 0.072 | 97 |
| Increment call | Median single anchor | 0.08180092 | 0.06873706 | 0.639 | 4,705 |
| Increment call | Mass-adapted single anchor | 0.07481613 | **0.06175227** | 2.381 | 4,705 |
| Increment call | Mass-adapted three anchors | 0.07453175 | **0.06146789** | 5.117 | 13,921 |
| Increment call | Five broad anchors | 0.07781603 | 0.06475217 | 4.973 | 23,137 |
| Forward-start call | Global | 0.08603866 | 0.07297480 | 0.070 | 97 |
| Forward-start call | Median single anchor | 0.08592210 | 0.07285824 | 0.577 | 4,705 |
| Forward-start call | Mass-adapted single anchor | 0.07845629 | **0.06539243** | 2.120 | 4,705 |
| Forward-start call | Mass-adapted three anchors | 0.07815057 | **0.06508671** | 3.930 | 13,921 |
| Forward-start call | Five broad anchors | 0.08196190 | 0.06889805 | 3.769 | 23,137 |

The improvement of the mass-adapted schedules over the five-cut baseline is **not** algebraically guaranteed. It is an empirical result from this benchmark. For the cash-increment example, changing from the Week 8 five-cut method (0.07781603) to the Week 9 *single mass-adapted anchor* (0.06175227) reduces reported outer width by approximately 20.6%, with fewer constraints and shorter measured runtime on this machine. Mass-adapted three-cut is tighter still but can cost more runtime than the five-cut method.

## Adaptive cutting-plane study

A separate experiment tested 8,16,24,32 bins. Both sides used up to four rounds and 24 new cell tangents per round, initialized from the mass-adapted single anchor. The preliminary adaptive approach was **not consistently better** than static mass-adapted three-cut, and no case satisfied the exact nonlinear capacity condition within the prescribed cut budget. For example, at 32 bins the interval widths were:

- mass-adapted one-cut: `0.06796864` (0.505 seconds);
- mass-adapted three-cut: `0.06742838` (0.905 seconds);
- adaptive: `0.06749654` (1.707 seconds).

Adaptive remains a viable research direction for LP basis reuse and stronger separation, but at present this result supports *static informed cut placement* over the prototype adaptive method.

## Error budget and limitations

Each outer interval has the decomposed width:

`width = (numerically optimised relaxed upper - relaxed lower) + 2 * b_n`,

where `b_n=(e_X+e_Y)/2` here. The finite LP interval does **not** equal the unknown continuous market-independent width, nor does its shrinkage constitute a convergence rate proof. Run-by-run LP feasibility residuals and repaired numerical dual gaps are retained in CSVs.

The exact-arithmetic proof produces valid continuous outer inequalities. The code evaluates normal CDF/inverse CDF and solves linear programs in ordinary IEEE floating point; this is an **audited numerical approximation**, not a fully outward-rounded formal certificate. The model-specific Black–Scholes price is used only as an independent containment check, not treated as a bound on continuous MOT extrema.

## Files

- `results/week9_projection_and_cut_placement.csv`: 60 main configurations.
- `results/week9_adaptive_cut_study.csv`: 12 adaptive/static comparisons.
- `results/WEEK9_SUMMARY.json`, `results/WEEK9_ADAPTIVE_SUMMARY.json`.
- `results/week9_projection_improvement.png`.
- `results/week9_cut_placement_widths.png`.
- `results/week9_cut_placement_runtime.png`.
- `results/week9_adaptive_vs_static.png`.

## Commands

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
py -m pip install -e ".[dev]"
py -m pytest -q
py experiments/09_projection_and_cut_placement.py
py experiments/09_adaptive_constraints.py
```
