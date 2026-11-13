# Week 3 — Matrix-free Newton–Krylov mathematics

**Version:** v0.3.0 — 11 November 2026  
**Scope:** finite-dimensional, two-marginal, discounted martingale optimal transport (MOT), with known strictly positive marginals.  
**Purpose:** derive a reproducible, *independently testable* Hessian-vector operator and explain physical feasibility checks.

## 1. Primal and row-normalised dual

Given finite supports `x_i`, `y_j` with positive probability masses `mu_i`, `nu_j` and equal means, write `delta_ij = y_j - x_i`. For `s=+1` (lower robust price) and `s=-1` (upper robust price), the regularised primal is

```
min_{pi >= 0}  sum_ij s * Phi_ij * pi_ij + eps * KL(pi || mu tensor nu)
subject to      sum_j pi_ij = mu_i
                sum_i pi_ij = nu_j
                sum_j delta_ij pi_ij = 0  for every i.
```

Let `c_ij=s*Phi_ij` and `R_ij=mu_i*nu_j`. After eliminating the row normalisations, parameterise

```
p_ij = softmax_j[log nu_j + (g_j + h_i delta_ij - c_ij)/eps],
pi_ij = mu_i * p_ij.
```

The dual *minimisation* objective is

```
F(g,h) = eps sum_i mu_i log sum_j nu_j exp[(g_j+h_i delta_ij-c_ij)/eps]
         - sum_j nu_j g_j.
```

A full two-parameter affine gauge leaves this objective unchanged:

```
g_j -> g_j + a + b*y_j,  h_i -> h_i - b.
```

Since `sum_i mu_i*x_i = sum_j nu_j*y_j`, the added term vanishes. We fix `g_0=0` and `h_0=0`, leaving `d=(Ny-1)+(Nx-1)` free coordinates.

The gradient is

```
∂F/∂g_j = sum_i pi_ij - nu_j,  j >= 1,
∂F/∂h_i = sum_j delta_ij pi_ij, i >= 1.
```

The omitted marginal and martingale equalities follow algebraically from mass conservation, matching means, and the included conditions *at the exact solution*. Their numerical residuals need not be as small as the largest reduced-gradient component.

## 2. Conditional covariance Hessian

For each row `i` and pair `i,j`, let `f_ij` be the vector of reduced constraint features:

```
f_ij = (indicator[j=k] for k=1,...,Ny-1;
        indicator[i=l] * (y_j-x_i) for l=1,...,Nx-1).
```

Then the Hessian is the weighted conditional covariance

```
H = (1/eps) sum_i mu_i Cov_{j~p_i}(f_ij,f_ij).
```

For any vector `v` of reduced dual-coordinate perturbations,

```
v^T H v = (1/eps) sum_i mu_i Var_{j~p_i}(f_ij^T v) >= 0.
```

This proves symmetric positive semidefiniteness, subject to roundoff. After gauge fixing and with strictly positive couplings, the Hessian is typically positive definite; as eps becomes small, it can be *effectively* singular in floating point.

### Exact matrix-free Hessian-vector product

Extend `v_g` and `v_h` with leading zeros matching the gauge. Form, for all `(i,j)`:

```
a_ij = v_g,j + v_h,i * delta_ij,
m_i  = sum_j p_ij * a_ij,
q_ij = (mu_i/eps) * p_ij * (a_ij-m_i).
```

Then

```
(Hv)_g,j = sum_i q_ij             for j>=1,
(Hv)_h,i = sum_j q_ij * delta_ij  for i>=1.
```

Every operation is elementwise or a row/column reduction. The arithmetic and scratch storage per HVP are **O(Nx*Ny)**, with no explicit `d x d` Hessian. The code caches the current Gibbs coupling within the outer Newton iteration so CG does not recompute exponentials at every inner iteration.

### Jacobi preconditioner

The diagonal is also available analytically:

```
H_gj,gj = (1/eps) sum_i mu_i * p_ij * (1-p_ij),
H_hi,hi = (mu_i/eps) [ E_p_i(delta_i^2) - E_p_i(delta_i)^2 ].
```

The preconditioner is `M = diag(H) + lambda*I` with `lambda>0`.

## 3. Damped Newton–CG and floating-point safeguards

At a dual iterate `z`, solve approximately

```
(H(z)+lambda I) d = -gradient F(z)
```

using preconditioned conjugate gradients. The method uses:

1. Analytic matrix-free Hessian-vector products.
2. Diagonal preconditioning and a positive damping shift.
3. Adaptive inner CG stopping, tighter near outer convergence.
4. A potential-space trust-step cap and Armijo backtracking on the **real dual objective**, not on the gradient norm.
5. A narrow, explicitly justified roundoff safeguard when dual values round to the same floating-point number *and* the independent gradient improves substantially.
6. Honest failure statuses on reaching an iteration cap or line-search failure.

The `newton_cg` method is an **independently implemented matrix-free reference**, not the exact sparse-Newton scheme of Tang et al. (2026).

## 4. Why reduced stationarity does not suffice

The conditional martingale error has an important scaling:

```
R_i^{conditional} = (sum_j pi_ij * (y_j-x_i)) / mu_i.
```

For a low-mass row `mu_i`, a tiny mass-weighted dual gradient can still give a substantial error in the *conditional expectation* `E[Y|X=x_i]`.

Similarly, the omitted column-0 residual equals the negative sum of the remaining column residuals, and therefore can be larger than the largest free-column component.

Week 3 extends `newton_cg` so the caller can independently require:

```
max(abs(reduced_gradient)) <= gradient_tol,
max_j abs(sum_i pi_ij - nu_j) <= column_tol,
max_i abs(E_pi[Y|X=x_i]-x_i) <= conditional_tol.
```

These must **all** hold before the solver reports its own success when the optional physical tolerances are supplied.

## 5. Martingale-consistent grid refinement

We cannot discretise two continuous marginals independently: they may fail convex order and have no feasible martingale coupling. Instead, we construct a single fixed continuous martingale family:

- The initial state `X` has a truncated Gaussian-like density on `[0.8,1.2]`.
- For each `X=x`, the conditional law `Y|X=x` is an exponential tilt of a truncated Gaussian-like base density on `[0.6,1.4]`.
- The tilt parameter `theta(x)` is the unique solution to `E_theta[Y]=x` because the conditional mean is strictly increasing in theta for this bounded non-degenerate exponential family.
- Trapezoidal quadrature approximates the initial and conditional laws on each grid.
- Crucially, the target marginal `nu_j = sum_i mu_i p_ij` is **induced from the same martingale witness**.

Therefore, for every tested grid,

```
sum_j pi_ij * (y_j-x_i) = 0,
nu_j = sum_i pi_ij,
```

up to the root-finder's numerical tolerance. This ensures finite-grid martingale consistency, while retaining a fixed underlying continuous model as the grids are refined. It does not, by itself, prove convergence rates for the computed robust price bounds.

## 6. Cost and conditioning

Let `d=Nx+Ny-2`. A dense Hessian stores `O(d^2)` numbers and repeatedly performs factorizations/eigenvalue checks. Matrix-free CG uses `O(Nx*Ny)` arithmetic per HVP and retains the Gibbs coupling of that size; it avoids a second dense Hessian array, but **does not magically reduce the O(Nx*Ny) cost of storing the coupling**.

The number of CG iterations depends on conditioning and the quality of the preconditioner; there is no unconditional speedup. Our current dense method remains competitive on small grids. For the plots of Hessian condition number, we form the Hessian **only for dimension at most 80** and calculate eigenvalues; the matrix-free solver itself never uses this spectrum.

## 7. Certification limits

Small-grid exact unregularised MOT bounds are computed with HiGHS LP. The grid-refinement script additionally evaluates the entropy-selected expected payoff. Those expectations are **not** exact bounds.

The Week 3 large-grid solver reports numerical stationarity and primal equality residuals, not a rigorous interval-verified primal–dual gap. The Week 2 feasible-projection/dual-gap routine remains available for small cases. To certify the large-grid regularised objective, one would additionally need a reliable feasible primal correction and a validated dual lower bound with controlled numerical errors.

## References

- Tang, Shavlovsky, Rahmanian, Xiao & Ying, *An efficient algorithm for entropic optimal transport under martingale-type constraints*, Research in Mathematical Sciences **13**, article 59 (2026), DOI: 10.1007/s40687-026-00637-8.
- Chen, Conforti, Ren & Wang, *Convergence of Sinkhorn's Algorithm for Entropic Martingale Optimal Transport Problem*, arXiv:2407.14186 (2024).
- Beiglböck, Henry-Labordère & Penkner, *Model-independent bounds for option prices—a mass transport approach*, Finance and Stochastics **17** (2013).
