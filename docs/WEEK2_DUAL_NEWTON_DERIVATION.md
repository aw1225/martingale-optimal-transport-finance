# Week 2 mathematical note — entropic dual, Hessian, Newton steps, and certification

**Status (11 November 2026):** derivations implemented, finite-difference checked, and benchmarked on two synthetic martingale problems. This note describes our *specific* two-marginal, row-normalised finite-dimensional dual; it is not a reproduction of every method in Tang et al. (2026).

## 1. Financial model and primal problem

Work with a discounted tradable price process under a pricing measure and two maturities, represented by finite states `x_i`, `y_j` with probability vectors `mu`, `nu`. Equal means and `mu <=_cx nu` are necessary (and in 1D sufficient) for a martingale coupling. Define

- `delta_ij = y_j - x_i`;
- `R_ij = mu_i nu_j > 0`;
- `c_ij = s Phi_ij`, where `s=+1` for the lower bound and `s=-1` for the upper bound.

For `epsilon > 0`, solve

```text
min_{pi >= 0}    sum_{ij} c_ij pi_ij + eps sum_{ij} pi_ij log(pi_ij / R_ij)
subject to       sum_j pi_ij = mu_i
                 sum_i pi_ij = nu_j
                 sum_j delta_ij pi_ij = 0  for every i.
```

All marginals are probability measures. We treat `0 log(0/R)=0` by continuity. The entropic objective is a *signed* pricing objective, not itself a model-independent bound. The economically relevant price reported is `sum pi_ij Phi_ij`.

## 2. Eliminate row probabilities exactly

Write `pi_ij = mu_i p_ij` with `sum_j p_ij=1` for every row. Introduce multipliers `g_j` for target marginals and `h_i` for martingale moments. For a fixed `i`, minimise over its conditional distribution `p_i`:

```text
mu_i sum_j p_ij [ c_ij - g_j - h_i delta_ij
                   + eps log(p_ij / nu_j)]
```

under `sum_j p_ij = 1`. The Gibbs variational identity gives

```text
Z_i = sum_j nu_j exp[(g_j + h_i delta_ij - c_ij)/eps]
p_ij = nu_j exp[(g_j + h_i delta_ij - c_ij)/eps] / Z_i
pi_ij = mu_i p_ij.
```

The concave Lagrange dual is `d(g,h)=-F(g,h)`, where

```text
F(g,h) = eps sum_i mu_i log Z_i - sum_j nu_j g_j.
```

Hence we minimise `F`. The implementation uses `logsumexp(log(nu_j)+(...)/eps)` to avoid explicit overflow/underflow.

## 3. Two gauge freedoms

`F` is unchanged under

```text
g_j -> g_j + a + b y_j,
h_i -> h_i - b,
```

provided `sum mu_i x_i = sum nu_j y_j`. Indeed the numerator exponent in row `i` shifts by the row constant `a + b x_i`, so `p_i` is unchanged and the potential linear term cancels by equal masses and means.

We remove both gauges with `g_0 = h_0 = 0`, leaving `(ny-1)+(nx-1)` unknowns. The excluded first target-column sum is implied by the remaining target columns and row normalisation. Similarly, the excluded first source martingale moment follows from equality of marginal means and all the other source moments.

**Potential numerical failure:** an additional *approximate* null direction can occur when small `eps` concentrates a row distribution onto very few states. Exact gauge removal alone does not ensure a well-conditioned Hessian. If no strictly positive admissible coupling exists, finite dual multipliers may fail to exist or diverge.

## 4. Gradient = constraint defects

Define

```text
m_i = sum_j p_ij delta_ij,
col_j = sum_i mu_i p_ij.
```

Then

```text
(dF/dg_j) = col_j - nu_j,
(dF/dh_i) = mu_i m_i = sum_j delta_ij pi_ij.
```

In the gauge-fixed coordinate vector, retain only `j>0`, `i>0`. Therefore stationarity of the smooth dual enforces *all* column and martingale constraints, modulo the redundant equations and rounding.

## 5. Analytic Hessian = conditional covariance

Define the feature vector `f_{ij}` with a component `1_{j=k}` for each free target potential `g_k`, `k>0`, and a component `delta_ij 1_{i=l}` for each free martingale multiplier `h_l`, `l>0`.

The Hessian is

```text
H = (1/eps) sum_i mu_i Cov_{Y|X=x_i}(f_i(Y), f_i(Y)).
```

This proves `H` is symmetric positive semidefinite; after gauge fixing and suitable full-support/nondegeneracy assumptions it is positive definite. Its blocks are:

```text
H_{g_j g_k} = (1/eps) sum_i mu_i [p_ij 1_{j=k} - p_ij p_ik]

H_{g_j h_i} = (mu_i/eps) p_ij (delta_ij - m_i)

H_{h_i h_l} = 0                           for i != l

H_{h_i h_i} = (mu_i/eps)[sum_j p_ij delta_ij^2 - m_i^2]
```

where free indices satisfy `j,k>0`, `i,l>0`. The code computes this **analytic dense Hessian** rather than using finite differences in the optimisation loop. The derivative tests independently compare its entries with central differences of the analytic gradient.

## 6. Damped Newton with safeguards

At iterate `z=(g_free,h_free)` solve approximately

```text
(H(z) + lambda I) d = -grad F(z).
```

A conditioning-aware diagonal shift `lambda` prevents unstable huge steps when the Hessian is near rank deficient. The current small-scale implementation also caps the maximum component of `d` (trust-region-like safeguard), then uses Armijo backtracking:

```text
F(z + alpha d) <= F(z) + 1e-4 alpha grad F(z)^T d.
```

Accept the step only if the function is finite and decreases sufficiently. Convergence is defined by `||grad F||_infty <= gtol`, not by `scipy.optimize`'s generic success flag alone. At finite precision, Newton can stagnate under very small `eps`; the implementation reports failures rather than quietly claiming convergence. Dense Hessian and eigenvalue computations scale poorly for large supports; sparse/Newton–Krylov methods are a later research direction.

## 7. What is (and is not) a primal–dual certificate?

For arbitrary potentials, `-F(z)` is a **dual lower bound** on the optimal *signed regularised primal objective*. The Gibbs coupling `pi(z)` has exact row sums, but generally not exact target marginals or moments.

A tempting quantity is

```text
J_eps(pi(z)) + F(z).
```

It satisfies the exact algebraic identity

```text
J_eps(pi(z)) + F(z)
   = sum_j g_j (sum_i pi_ij - nu_j)
     + sum_i h_i sum_j delta_ij pi_ij.
```

This can be **zero even when constraints fail** (for example `g=h=0`). Therefore it is NOT a certified primal–dual gap unless the coupling is already feasible. The old starter reported its absolute value. The v0.2 repository labels it a *raw stationarity identity gap* and retains the legacy key only for compatibility.

To obtain a *numerical* primal upper bound, our small-benchmark tool corrects the Gibbs coupling to a nonnegative matrix `q` satisfying the linear equalities to numerical tolerance. It first uses an active-set Euclidean projection and falls back to a minimum-L1 auxiliary LP. Then:

```text
lower dual bound = -F(z)
upper feasible primal = J_eps(q)
reported regularised gap = J_eps(q) + F(z).
```

This value is nonnegative in exact arithmetic. Negative values around `1e-13` occur in our experiments due to floating-point corrections and should be read as **zero within numerical error**, not as a violation of weak duality.

**Certification limitation:** `HiGHS` and floating-point projection provide numerical feasibility evidence, NOT rigorous interval-arithmetic certification. A future verified-computing extension could produce machine-checkable outward-rounded enclosures. Do not describe the Week 2 result as a formal interval proof.

## 8. Relation to unregularised LP prices

The LP lower/upper robust prices are obtained independently via HiGHS, including financial sub-/superhedge dual certificates. For any exactly feasible regularised coupling,

```text
LP_lower <= E_pi[Phi] <= LP_upper.
```

For an optimal signed-cost LP plan `pi_0` and exact entropic optimum `pi_eps`, the finite-grid bias envelope is:

```text
0 <= E_{pi_eps}[c] - E_{pi_0}[c]
   <= eps KL(pi_0 || mu outer nu).
```

This bounds bias relative to the **fixed-grid** LP and says nothing by itself about continuum-grid error. The experiments report pricing gap, dual residual, feasible-correction size, the signed regularised gap, and solver timings separately.

## 9. Reproducible checks and limitations

Run:

```bash
python -m pytest -q
python experiments/01_toy_bounds.py
python experiments/02_newton_vs_lbfgs.py
```

`tests/test_entropic_newton.py` checks analytic gradient and Hessian against SciPy central differences for both sides and several epsilon values; PSD/symmetry; exact row normalisation; column/martingale gradient; comparison with LP and L-BFGS; gauge-count/rank; strict-feasibility projection and input validation. The benchmark sweeps both a 3x5 trinomial case and a 5x7 **strictly interior** coupling constructed using exponential tilting, which avoids independently discretised incompatible marginals.

**Currently unaddressed:** large sparse supports, convergence-rate proofs for our implementation, market-data calibration, multi-marginal structure, and performance at vanishing epsilon with insufficient interiority. None should be claimed complete.

## Key sources

- Beiglböck, Henry-Labordère, and Penkner (2013), *Model-independent bounds for option prices — a mass transport approach*. https://doi.org/10.1007/s00780-013-0205-8
- Chen, Conforti, Ren, and Wang (2024), *Convergence of Sinkhorn's Algorithm for Entropic Martingale Optimal Transport Problem*. https://arxiv.org/abs/2407.14186
- Tang, Shavlovsky, Rahmanian, Xiao, and Ying (2026), *An efficient algorithm for entropic optimal transport under martingale-type constraints*. https://doi.org/10.1007/s40687-026-00637-8

Our gauge-fixed, row-normalised dense Newton formulation is an independently implemented baseline. We are not claiming to have reproduced the sparsity or convergence guarantees of Tang et al.
