# Week 14 — Numerical outcomes, independent checks and limitations

## Experimental specification

- Continuous **Bachelier** martingale: \(S_t=1+\sigma W_t\), with marginal standard deviations \(v_1=1/8\), \(v_2=1/4\), so \(\mathrm{sd}(Y-X)=\sqrt{3}/8\).
- Independently quantised Gaussian marginals with 4, 8, 12, 16 equal-probability bins, rationally enclosed conditional means and exact-rational upper bounds for quantisation errors.
- Three payoffs: \((Y-X-.04)^+\); the symmetric butterfly \((Y-X)^+-2(Y-X-.04)^++(Y-X-.08)^+\); an affine control \(.03+2(Y-X)\).
- Floating solver only proposes duals. An independent `python -O -S` standard-library verifier recomputes all rational Gaussian inputs and dual inequality corrections.
- These numbers are **continuous-price outer enclosures**, not exact MOT endpoints. They come from the **global** Week 11 relaxation; lifted cellwise Week 13 constraints have not yet been transported to the normal model.

## Verified outer intervals (decimal approximations; exact rational endpoints in JSON)

| Bins per marginal | Increment call | Butterfly | Affine control |
|---:|---:|---:|---:|
| 4 | [0.000000, 0.152892] | [0.000000, 0.114284] | [0.030000, 0.030000] |
| 8 | [0.008296, 0.129974] | [0.000000, 0.067888] | [0.030000, 0.030000] |
| 12 | [0.014133, 0.119599] | [0.000000, 0.061188] | [0.030000, 0.030000] |
| 16 | [0.019630, 0.113466] | [0.000000, 0.050608] | [0.030000, 0.030000] |

Independent Bachelier model-specific prices are approximately 0.067843 (increment call), 0.002890 (butterfly), and 0.030000 (affine). All three lie inside all twelve corresponding intervals. This is only a financial consistency check, not a numerical proof of sharpness.

## Payoff-aware analytical allowance

The butterfly (three hinges with weights 1, −2, 1) has global slope set 0,1,−1,0 and best affine-control Lipschitz constant 1, versus a naive sum of absolute per-hinge call coefficients totalling 4. Therefore its worst-case projection allowance is exactly half the naively summed per-hinge upper allowance (up to mean-error terms).

| Bins | Improved butterfly budget | Naive summed call budget |
|---:|---:|---:|
| 4 | 0.103860 | 0.207720 |
| 8 | 0.057982 | 0.115964 |
| 12 | 0.040864 | 0.081728 |
| 16 | 0.031781 | 0.063562 |

This does **not** mean the entire price interval shrinks by half; the numerical LP interval has a separate width. Nor does it establish that the affine control is globally optimal among all possible payoff-specific projection corrections.

## Timing and software

The recorded two-direction solve, market construction and candidate certification together take approximately 0.005–0.02 seconds per configuration on the current small grids. The full standalone certificate recheck, which recomputes exact-rational Gaussian brackets, is a separate, generally more expensive step. No asymptotic speed or accuracy rate is claimed from these tiny workloads.

The suite includes high-precision numerical comparisons (mpmath), split-at-kink Gaussian quadrature checks, rational finite-coupling tests, both normal- and lognormal-stage legacy regressions, and intentional adversarial certificate modifications. Tests are not a substitute for external proof review.

## Literature corrections adopted

1. **Guo–Obłój**: numerical martingale relaxation and convergence precede this project; their smooth-payoff quantitative bound requires additional regularity absent from our call kinks. A direct, elementary Lipschitz projection argument supports our budget instead.
2. **De March (2018)**: martingale entropy + Newton is prior art, previously missing from the working bibliography. Algorithmic novelty must not be asserted without comparison.
3. **Chen–Conforti–Ren–Wang (2024/2026)**: exponential convergence is for their specific one-dimensional entropic Sinkhorn problem and hypotheses, not our Newton–CG or continuous price enclosures.
4. **Chen–Xu–Zhang (Nov 2026)**: Wasserstein relaxation of the second marginal is mathematically distinct from our row-drift relaxed LP.
5. **Tang et al. (2026)**: proof-level technical verification remains incomplete without full article access. We explicitly classify it abstract-level, not falsely claim to have read every proof.
6. **Prior option bounds (Hobson, Neuberger, Klimmek; Badikov et al.)**: Black–Scholes model checks and forward-start bounds are established, not newly introduced here.

## Research assessment

This release is most valuable as a **critical-paper-audited computational finance research portfolio** demonstrating theorem-awareness, verified arithmetic, general payoff architecture, and cross-model robustness. It does not yet establish a unique publishable numerical theorem or a production-grade finance engine. The logical next steps are independent review of the Week 7–13 projection/lifted proof, port the certified lifted LP to Bachelier marginals, and seek a literature-comparable algorithmic advance.
