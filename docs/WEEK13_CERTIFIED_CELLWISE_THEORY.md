# Week 13 — Certified terminal-bin absolute-error budgets

**Research status (12 November 2026):** a rigorously *mathematically motivated* extension of the v0.12 lifted martingale LP, implemented and checked with exact-rational finite coefficients and dual arithmetic. The numerical results below are *outer enclosures* for continuous-model-independent derivative prices, not exact values of continuous MOT extrema and not a new theorem claim. Independent external mathematical review remains necessary.

## 1. Setting and why global residual bounds are conservative

Let the two discounted-price marginal distributions be `mu` and `nu`, with `mu` preceding `nu` in convex order. A continuous admissible coupling satisfies `E[Y|X]=X`. Let `(A_i)` and `(B_j)` be marginal quantile-bin partitions; rational grid nodes `x_i,y_j` approximate the exact conditional means with rigorously controlled errors as in Week 12.

For any such continuous coupling define the cell mass and signed terminal error

```
gamma_ij = P(X in A_i, Y in B_j),
w_ij = E[(y_j - Y) 1_{X in A_i, Y in B_j}].
```

The Week 12 relaxation bound `|w_ij| <= e_Y` for all `(i,j)` used a *total* terminal quantisation-error budget. The following stronger inequality holds for every `j`:

```
sum_i |w_ij|
    <= sum_i E[ |Y-y_j| 1_{X in A_i, Y in B_j} ]
     = E[ |Y-y_j| 1_{Y in B_j} ]
    <= e_j.
```

The last `e_j` is a rigorously rounded **upper** bound for the true binwise deviation. This holds even for arbitrarily dependent `(X,Y)`; neither the Black–Scholes joint distribution nor the finite LP's chosen optimiser enters the proof.

## 2. Exact-rational bounds on each lognormal-bin absolute deviation

For `Y=exp(vZ-v^2/2)`, where `Z` is standard normal, write `Q(u)=exp(v Phi^{-1}(u)-v^2/2)`. For equiprobable bin `B_j` in rank space, `a=j/m`, `b=(j+1)/m` and rational centre `y_j`, let

```
z*_j = [log(y_j)+v^2/2] / v,
p*_j = Phi(z*_j),
M(p) = int_0^p Q(u)du = Phi(Phi^{-1}(p)-v).
```

Because the node lies strictly inside its quantile bin on our test cases, splitting the absolute integral at `p*` gives

```
E[ |Y-y_j| 1_{Y in B_j} ]
  = y_j (2p*_j - a - b) + M(a) + M(b) - 2M(p*_j).
```

This is valid for a rationally rounded `y_j`; it **must not** silently replace the rounded node by the exact barycentre. Our Week 11 Gaussian interval routines enclose the quantile threshold, `Phi` and truncated moments using exact fractions with analytic remainder bounds. We take upper endpoints with rational upward rounding for every term. The resulting vector `(e_j)` is independently reconstructed by the verifier.

The sum of the certified per-bin errors agrees with the earlier global certified budget up to independent upward-rounding differences (order `10^-11` for the 32-bin test).

## 3. Two equivalent valid methods to exploit the budgets

### 3.1 Sparse signed cutting planes

For *every* sign vector `s=(s_1,...,s_n)` with entries in `[-1,1]`, the inequality

```
sum_i s_i w_ij <= e_j
```

is valid. A separation heuristic chooses `s_i=sign(w_ij)` from an LP candidate and adds violated inequalities. This never removes an actual projected continuous martingale, regardless of the sign pattern selected or whether the heuristic converges.

Stopping after a fixed number of rounds leaves a *relaxation*: its price endpoints are still valid outer bounds, but potentially conservative. The number of valid sign cuts needed in harder cases can become large, so this approach should not be described as uniformly faster.

### 3.2 Compact exact `L1` representation

Introduce `t_ij >= 0` and the inequalities

```
 w_ij - t_ij <= 0,
-w_ij - t_ij <= 0,
sum_i t_ij <= e_j   for each j.
```

These are an exact finite LP representation of `sum_i|w_ij|<=e_j` after projecting out the auxiliary `t` variables. For a given feasible projected continuous coupling, take `t_ij=|w_ij|`; thus the extra constraints exclude no genuine continuous martingale. Compared with the signed cutting-plane version, this creates `n*m` additional nonnegative variables and `2*n*m+m` inequalities but only one solve for each pricing direction.

All previous Week 12 rounded-barycentre equalities/inequalities, terminal-bin capacity tangents, signed martingale-budget constraints, and continuous-payoff projection allowance are retained unchanged. Thus **no new payoff-approximation claim** is required.

## 4. Exactly audited weak dual for the compact LP

Write variables `v=(gamma,w,z,t)` and rational LP constraints `Ev=b`, `Av<=d`. Let `c` be the *signed* payoff cost (`+Phi` for lower, `-Phi` for upper). Given arbitrary exact-rational equality multipliers `lambda` and **nonpositive** inequality multipliers `eta`, define

```
r = c - E^T lambda - A^T eta.
```

For every LP-feasible `v`,

```
c^T v >= lambda^T b + eta^T d + B(r),

B(r) = min(0, min_ij r_gamma,ij)
       -sum_ij e_j |r_w,ij|
       +Delta min(0, min_i r_z,i)
       +sum_j e_j min(0, min_i r_t,ij).
```

Proof: `c^T v=lambda^T Ev+eta^T Av+r^T v`; the sign restriction on `eta` gives `eta^T Av >= eta^T d`. For the four parts of `r^T v`, use respectively `(gamma>=0,sum gamma=1)`, `(|w_ij|<=e_j)`, `(z>=0,sum z<=Delta)`, and `(t>=0,sum_i t_ij<=e_j)`. No assertion about the accuracy of the floating LP solution is needed.

The signed objective lower bounds `D_lower,D_upper` imply the continuous robust price enclosure

```
max(0, D_lower - A_payoff)
     <= inf_M E[Phi]
     <= sup_M E[Phi]
     <= -D_upper + A_payoff,
```

where `A_payoff` is the existing rigorously bounded quantisation allowance for `Phi=(Y-kX-K)^+` with `k>=0`.

**Important limitation:** these are rational weak-duality bounds for an *outer relaxation*, not proofs of optimality of its LP solver's floating candidate or of continuous MOT endpoints. The code's correctness is audited through tests but is not proof-assistant certified.

## 5. Verification protocol

1. Candidate LP construction and `HiGHS` dual multiplier generation use NumPy/SciPy and floating point.
2. `scripts/verify_week13_certificates.py` runs with `python -O -S` and only the Python standard library, rebuilding the quantile-bin rational data, exact per-bin budgets, all LP coefficients and all dual corrections independently.
3. The verifier also checks all outward-rounded endpoints and compares them with stored exact rational values. Three payoff families are examined.
4. The tested certificate manifest is bound to the exact-arithmetic source module SHA-256 digest to detect accidental source changes. This is an integrity check, **not a cryptographic guarantee against a malicious replacement of the checker and manifest together**.
5. Adversarial tests deliberately change signs, dual objective values and hashes. Invalid candidates are rejected even under `python -O`.

## 6. What is new to this *project* and what remains uncertain

This stage provides a new-to-our-project rational per-bin L1 error layer, compact LP implementation, sparse-cut comparison, additional strikes and ratios, and an independent verifier. It is a specific synthesis of established martingale transport, quantisation, tangent-capacity and weak-dual ideas. We do **not** claim that the inequalities, formulations or their use in verified optimization are unpublished inventions. A literature review and external peer critique are still required for any paper novelty claim.

## Sources

- Guo & Obłój (2019), *Computational methods for martingale optimal transport problems*, Ann. Applied Probability 29(6), DOI 10.1214/19-AAP1481.
- Eckstein, Guo, Lim & Obłój (2021), *Robust pricing and hedging of options on multiple assets and its numerics*, SIAM J. Financial Mathematics 12, DOI 10.1137/19M1286256.
- Engström, Källblad & Karlsson (2025), *Computation of robust option prices via structured multimarginal martingale optimal transport*, DOI 10.1137/24M1670573.
- Liang, Nutz, Sheng & Tissot-Daguette (2026), *Bid--Ask Martingale Optimal Transport*, arXiv:2603.24605, a natural financial extension, **not** implemented here.
- Chen, Xu & Zhang (2026-11-05), *Entropic Martingale Optimal Transport with Wasserstein Relaxed Marginal Constraints*, arXiv:2611.08743, relevant emerging work on marginal robustness, distinct from our binwise formulation.
