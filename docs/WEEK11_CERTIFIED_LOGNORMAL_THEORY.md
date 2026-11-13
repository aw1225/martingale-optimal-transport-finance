# Week 11 — A rationally checkable outer interval for continuous lognormal MOT

**Scope.** This is a proof-carrying numerical outer enclosure for a *continuous* martingale-OT pricing problem under two Black–Scholes lognormal marginals. It is not a proof that the endpoints equal the optimal continuous lower and upper prices. We use the simpler global martingale-relaxation LP (Week 7), not the more complicated lifted Week 8–9 LP, because this first exact-arithmetic implementation needs a completely auditable dual. The floating LP is used only to propose a candidate dual.

## 1. Financial model and target

Let the discounted risk-neutral asset satisfy `S_t=exp(σ W_t−σ² t/2)`, `S0=1`, `σ=1/4`, `T1=1/4`, and `T2=1`. The marginal lognormal parameters are therefore `v1=σ sqrt(T1)=1/8` and `v2=σ sqrt(T2)=1/4`. Set `X=S_T1`, `Y=S_T2` and payoff

`Φ(X,Y)=(Y−X−1/25)^+`.

The continuum lower and upper martingale-OT prices are the infimum and supremum of `Eπ[Φ]` over all couplings `π` of the two known lognormal marginals with `Eπ[Y|X]=X`.

The GBM path law establishes that this admissible set is nonempty. Our computational certificate must cover *all* its couplings, not only the GBM coupling.

## 2. Exact-rational normal distribution enclosures

The implementation contains no MPFR/Arb dependency and never uses a floating number to certify Gaussian coefficients. It uses only Python integers and `fractions.Fraction` in the proof-generating and verifying stages.

- **Pi.** Machin's identity `π=16 arctan(1/5)−4 arctan(1/239)` and alternating-series remainders produce rational endpoints `π−≤π≤π+`.
- **Normalising factor.** Integer `isqrt` produces rational outer bounds on `sqrt(2π)` and hence `1/sqrt(2π)`.
- **Normal CDF.** For `0≤z≤4`, write `Φ(z)=1/2+c∫_0^z exp(−t²/2)dt`. Integrate the exponential power series term-by-term, with an absolute remainder bounded by the first omitted term divided by `1−z²/[2(N+1)]`. For negative z, use `Φ(−z)=1−Φ(z)`. The code refuses unsupported arguments rather than silently making unverifiable claims.
- **Normal inverse.** For each interior quantile `j/n`, bisect on dyadic rational numbers, using CDF interval comparisons to maintain a proved bracket of `Φ^{-1}(j/n)`. The end bins have infinite Gaussian endpoints, handled exactly as CDF values 0 and 1.
- **Truncated moments.** With `S=exp(vZ−v²/2)`, the exact identity `E[S 1_{Z≤z}]=Φ(z−v)` gives interval brackets on every bin's true barycentre `x_i=n[Φ(z_{i+1}−v)−Φ(z_i−v)]`.

Each true barycentric node is replaced by a nearby rational node `x'_i` (or `y'_j`), and an **upper rational radius** `d_i≥|x'_i−x_i|` is stored. Final budgets are rounded *up* to rational multiples of `10^{-12}`.

## 3. Rigorous absolute quantisation error

For each rational node `x'_i` inside bin `(a,b]`, locate the threshold `z*` solving `exp(v z*−v²/2)=x'_i` using a second rational bisection with proved exponential-series enclosures.

Let `M(z)=Φ(z−v)` and `p_a=i/n`, `p_b=(i+1)/n`. The bin's expected absolute error is **exactly**

`E[|S−x'_i|1_{a<Z≤b}] = x'_i(2Φ(z*)−p_a−p_b) + M(a)+M(b)−2M(z*)`.

Evaluating this expression with CDF interval bounds, using the direction appropriate for an upper bound, and summing over the bins gives rational quantities `e_X'` and `e_Y'` satisfying

`E|X−q_X'(X)|≤e_X'`, `E|Y−q_Y'(Y)|≤e_Y'`.

We independently cross-check these bounds numerically against the earlier SciPy implementation. Such cross-checks are regression tests, **not** the basis of the proof.

## 4. The enlarged martingale budget

For arbitrary continuous martingale coupling π and its projection `γ` under the rational quantisers,

`m_i=E[(q_Y'(Y)−q_X'(X))1_{X in source bin i}]`.

Since `E[(Y−X)1_{A_i}]=0`,

`m_i = E[(q_Y'(Y)−Y)1_{A_i}] + E[(X−q_X'(X))1_{A_i}]`.

The true conditional source mean in bin i is `x_i`, so the last term equals `(x_i−x'_i)/n`. By the triangle inequality,

`Σ_i |m_i| ≤ e_Y' + (1/n) Σ_i d_i =: δ`.

Thus **every** parent continuous martingale projects into the relaxed rational LP with the exact rational budget δ.

## 5. Payoff-quantisation allowance (call-specific)

Write `Z=Y−kX−K` and `Z'=q_Y'(Y)−kq_X'(X)−K`, where `k≥0`.

Using `z^+=(z+|z|)/2`, the triangle inequality, and the fact that the *true* marginal means are both 1,

`|E Z^+−E (Z')^+| ≤ (k e_X'+e_Y'+|Δ_m|)/2 =: A`,

where the exact rational rounded-mean mismatch is

`Δ_m=(1−(1/m)Σ_j y'_j)−k(1−(1/n)Σ_i x'_i)`.

**Do not omit the mean-mismatch term:** barycentric nodes rounded to rational values no longer preserve the mean *exactly*. That small term is necessary for an honest sharp-call allowance.

## 6. The exact rational LP and dual

For π≥0 and per-source slacks `z_i≥0`, the finite relaxed constraints are:

- `Σ_j π_ij=1/n` and `Σ_i π_ij=1/m`;
- `−z_i≤Σ_j(y'_j−x'_i)π_ij≤z_i`;
- `Σ_i z_i≤δ`.

For sign `s=+1` (lower) or `s=−1` (upper), minimize `Σ_ij s Φ_ij π_ij`.

With equality multipliers `λ_i`, `β_j` and nonpositive inequality multipliers `η_i^+`, `η_i^-`, `η_B`, the exact dual feasibility conditions are:

- `η_i^+,η_i^-,η_B ≤ 0`;
- `λ_i+β_j+(η_i^+−η_i^-)(y'_j−x'_i) ≤ s Φ_ij` for every i,j;
- `−η_i^+−η_i^-+η_B ≤ 0` for every i.

The weak-dual lower bound on the *signed* finite LP is

`D_s=Σ_i λ_i/n+Σ_j β_j/m+δ η_B`.

HiGHS only proposes the multipliers. They are converted to bounded-denominator rationals; `η_B` is decreased until all slack inequalities hold; each source equality intercept is lowered until all price inequalities hold. The checker then recomputes every inequality and `D_s` with exact rational arithmetic.

Consequently, for the **true continuous** MOT prices,

`max(0,D_+−A) ≤ P_continuous_lower ≤ P_continuous_upper ≤ −D_-+A`.

These remain true even if HiGHS's primal iterate is infeasible or nonoptimal, because only exact *dual feasibility* is required. The nonnegativity truncation uses the call's nonnegative payoff.

## 7. Certified display and scope

The JSON manifest contains all rational coefficients, budgets, dual multipliers, and exact rational endpoint values. `scripts/verify_week11_certificates.py` runs with `python -S` (standard library only) and regenerates the Gaussian brackets and all LP coefficients, then checks the exact dual inequalities and the endpoint computations.

Nine-place-decimal outputs are **outward** rounded: floor the lower rational endpoint and ceiling the upper rational endpoint at `10^{-9}`. Ordinary `f'{price:.9f}'` would round to nearest and could invalidate the printed price enclosure.

This is a rigorously justified enclosure conditional on the mathematical derivations and correctness of the small proof-checker implementation. It is **not a formally verified theorem in a proof assistant**, not a certified optimal bound, and not a certified lifted-LP (Week 8–9) result. It covers specified zero-carry Black–Scholes marginals, not real bid–ask option surfaces.

## 8. References

- Guo and Obłój (2019), *Computational methods for martingale optimal transport problems*, Annals of Applied Probability 29, 3311–3347, https://doi.org/10.1214/19-AAP1481.
- Johansson, *Arb: efficient arbitrary-precision midpoint-radius interval arithmetic*, IEEE Transactions on Computers (2017). https://doi.org/10.1109/TC.2017.2690633. An excellent mature library for future generalisation; the present exact-rational evaluator was used because Arb/python-flint was unavailable in this runtime.
