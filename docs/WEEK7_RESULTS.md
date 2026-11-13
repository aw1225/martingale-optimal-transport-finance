# Week 7 numerical results — Continuum outer price inequalities

**Environment:** Python, NumPy, SciPy HiGHS, Matplotlib. All experiments use discounted/forward-normalised prices \(S_0=1\), zero interest/dividend carry, \(\sigma=0.23\), \(T_1=0.5\), \(T_2=1\). Source and target lognormal marginal laws are quantised **independently** by exact Gaussian quantile-bin conditional means.

## Experiment A: two nondegenerate forward-start payoffs

- Payoff A: \((Y-X)^+\), independent continuous Black–Scholes joint-model price 0.0648103678.
- Payoff B: \((Y-X-0.04)^+\), independently integrated continuous Black–Scholes joint-model price 0.0480629387.
- We calculate outer bounds for the **entire admissible continuous martingale family**, not just the Black–Scholes joint model.
- For each \(n\in\{4,8,16,32,48,64,96\}\), the relaxation budget is the exact terminal quantisation \(L^1\) error \(\delta_n=e_{Y,n}\), and the payoff correction is \(e_{X,n}+e_{Y,n}\). We solve two LPs per payoff and \(n\).

| bins per marginal | A outer lower | A outer upper | B outer lower | B outer upper |
|---:|---:|---:|---:|---:|
| 4 | -0.083844 | 0.212623 | -0.096233 | 0.196033 |
| 8 | -0.031454 | 0.164666 | -0.046327 | 0.146744 |
| 16 | -0.004086 | 0.131200 | -0.017421 | 0.113645 |
| 32 | 0.010114 | 0.110130 | -0.002295 | 0.092912 |
| 48 | 0.015890 | 0.101929 | 0.002937 | 0.084866 |
| 64 | 0.018900 | 0.097481 | 0.005783 | 0.080499 |
| 96 | 0.021987 | 0.092700 | 0.009122 | 0.075809 |

These brackets **contain** the independent Black–Scholes prices, as required. They are expected to remain wider than a point when the robust pricing bounds themselves are distinct. Negative lower endpoints on coarse grids are mathematically valid but financially loose; for nonnegative payoffs one may trivially improve them by taking \(\max(0,L_{\rm outer})\).

Across the 14 nondegenerate configurations, the largest reported numerical LP primal/adjusted-dual signed gap was about **1.12×10⁻¹³**. Maximum marginal equality residual was **5.55×10⁻¹⁷**. These are **floating-point diagnostics**, not interval-certified error bars.

## Experiment B: an analytically known *continuous robust* price

Set first-date discounted stock exactly \(X\equiv1\). Let \(Y\) have the Black–Scholes lognormal law at \(T=1\). The martingale coupling is necessarily \(\delta_1\otimes\nu\), so *both* continuous MOT extrema equal the exact Black–Scholes call price

\[
L=U=\mathbb E[(Y-1)^+]=0.0915548779556\ldots.
\]

The Week 7 discretised relaxed LP solves the same problem for a singleton source and quantised terminal lognormal law. Its outer endpoints contain the known exact price for **all** seven tested resolutions; the interval contracts as quantisation errors decrease. This is a stronger validation of *robust-endpoint* convergence than merely checking one non-degenerate model-specific price.

Full numerical results: `results/week7_known_exact_robust_bound.csv`.

## Experiment C: convex-order failure and repaired relaxed feasibility

Set both continuous marginals to the **same** lognormal law at \(T=0.5\), with a continuous martingale witness \(Y=X\). Quantise the first distribution using 16 bins and the terminal distribution using four bins. The discrete mean matches, but the minimum finite-strike call-price difference is **−0.0094580768**; therefore discrete convex order fails. The exact discrete martingale LP is correctly reported **infeasible**.

Using \(\delta=e_Y=0.0454251185\), the *relaxed* LP is feasible and gives a continuum outer enclosure approximately

\[
[-0.03727992,\quad 0.12686745].
\]

The true continuous robust interval is exactly \([0,0]\), because identical square-integrable marginals and the martingale property force \(E[(Y-X)^2]=0\), hence \(Y=X\) almost surely. Thus the enclosing interval is correct but deliberately conservative. This stress test isolates precisely the issue that Week 6's single feasible witness did not solve.

## Computational findings

1. The LP formulation is sparse in the transport entries but must still optimise \(n^2+n\) nonnegative variables. The 96×96 experiment has **9,312 variables**, and its two LP solves required approximately **0.59 s** in the captured run (timings are hardware-dependent).
2. A further exploratory attempt at \(n=128,192,256\) exceeded the interactive tool timeout. This is a **scaling limitation**, not evidence of an algorithmic asymptotic rate. The published dataset stops at n=96.
3. Our finite-resolution correction is computable from **exact marginal formulas** and does not require any chosen joint Black–Scholes model. However, the LP relaxation can be quite conservative at coarse resolution, and there is no claimed explicit convergence rate to the non-degenerate continuous extrema.
4. The known-exact robust control problem and the convex-order counterexample complement each other: one checks limiting price accuracy; the other checks that the relaxation handles precisely the discretisation pathology motivating its use.

## Further exact-marginal convergence diagnostic

The quantisation allowance can be checked in O(n) cost without solving the O(n²) LP. At 4,096 bins, the combined forward-start Lipschitz allowance is approximately **0.00022270**, while the terminal martingale-relaxation budget is approximately **0.00013376**. These are analytic marginal error estimates only: the continuum robust price interval at that resolution was **not** computed. The additional data are in `results/week7_quantization_asymptotic.csv`.

## Outputs

- `results/week7_continuum_outer_enclosures.csv`: 14 main configurations and complete dual/primal/residual diagnostics.
- `results/week7_known_exact_robust_bound.csv`: 7 known-exact robust-price controls.
- `results/week7_convex_order_stress.json`: equality-marginal, mismatched-grid adversarial case.
- `results/WEEK7_SUMMARY.json`: key numerical checks.
- `results/week7_quantization_asymptotic.csv`: exact marginal L1 budgets through 4,096 bins, independent of LP solves.
- `results/week7_continuum_outer_intervals.png`: model price and continuous outer price enclosures.
- `results/week7_error_and_width.png`: enclosure width (does **not** imply robust interval collapses to zero).
- `results/week7_quantization_budgets.png`: relaxation/transport-error budgets versus grid size.

## Honest interpretation

We have now *implemented and tested* the structure of a continuous-model outer price certificate, not just computed finite-grid bounds and extrapolated. The mathematical inequalities and convergence argument rely on established martingale-OT approximation theory; we must not represent this as a new theorem. To claim a formally machine-certified price, we still need outward-rounded interval evaluation of input marginals, error budgets and LP dual quantities. Future extensions should also consider stronger relaxations, tightness, robust payoff geometry, multi-maturity couplings, and bid–ask constrained marginals.
