# Week 9 mathematical note: mean-preserving payoff projection and cellwise tangent placement

**Status:** independently implemented numerical research. The identities below are proved in exact arithmetic. The reported LP outputs are floating-point approximations and are **not** formally verified interval-arithmetic enclosures. This proof is an elementary specialisation of convex-call algebra, not a claim of a new theorem.

## 1. Continuous problem and its independent quantisations

Let `μ,ν` have finite first moments, common mean and nonempty martingale coupling set `M(μ,ν)`. The discounted prices `X,Y` are nonnegative and satisfy `E[Y|X]=X` under admissible laws. Let `q_X,q_Y` be barycentric quantisers satisfying

`E[q_X(X)] = E[X]`, `E[q_Y(Y)] = E[Y]`, and

`e_X = E|X-q_X(X)|`, `e_Y = E|Y-q_Y(Y)|`.

Quantisation is **independent** in each marginal, even when the original `(X,Y)` is coupled. The projected coupling `π_ij=P(q_X(X)=x_i,q_Y(Y)=y_j)` need not be a discrete martingale. The Week 7 relaxed LP and Week 8 lifted LP both include it among their exact-arithmetic feasible points, using the terminal signed-residual variables.

## 2. Sharper projection for convex call-type payoffs

**Proposition (factor-two call projection).** For constants `k>=0` and `K` in `R`, let

`C(X,Y) = (Y-kX-K)^+`, `C_n(X,Y) = (q_Y(Y)-k q_X(X)-K)^+`.

Then under **any coupling** with the given marginals:

`|E[C] - E[C_n]| <= (e_Y+k e_X)/2`.

**Proof.** Put `Z=Y-kX-K`, `Z_n=q_Y(Y)-kq_X(X)-K`. By exact preservation of marginal means, `E[Z]=E[Z_n]`. Using the pointwise identity `z^+=(z+|z|)/2`,

```
E[Z^+]-E[Z_n^+]
  = (E|Z| - E|Z_n|)/2
```

and thus, by the reverse triangle inequality,

```
|E[Z^+]-E[Z_n^+]| <= E|Z-Z_n|/2
                            <= (e_Y+k e_X)/2.
```

No joint distribution is singled out, so this is uniform over every *martingale* coupling in particular. It applies to absolute-strike increment calls (`k=1`, arbitrary `K`) and proportional forward-start calls (`K=0`, `k>0`). It must **not** be automatically substituted for a general Lipschitz payoff without this structure.

## 3. Consequences for *continuous-marginal* robust prices

For `L = inf_{P in M(μ,ν)} E_P[C]` and `U = sup_{P in M(μ,ν)} E_P[C]`, let `L_n^rel`, `U_n^rel` denote the **exact** optima of either the Week 7 global or Week 8 lifted relaxed discrete LP. Projection of every continuous martingale coupling into that LP plus the proposition implies

`L_n^rel - b_n <= L <= U <= U_n^rel + b_n`,

where `b_n=(e_Y+k e_X)/2`.

This is stricter than the previous `E_tr=e_Y+k e_X` on **both ends**; the reduction in total interval width is exactly `(e_Y+k e_X)` with no change to the LP. Note: the enclosure is still not necessarily tight; the two LP extrema are generally separated because of genuine model-independent uncertainty and finite relaxation.

The code uses a numerically repaired finite LP dual, not a guaranteed exact LP solution. All mathematical inequalities refer to exact coefficients and exact dual feasibility, with floating errors monitored in the experiment.

## 4. Placement of capacity tangents: a distribution-aware heuristic

In the lifted LP, the mass `π_ij` in each terminal bin `j` is bounded by its total mass `ν_j`. The true signed terminal quantisation error `e_ij` satisfies

`L_j(π_ij) <= e_ij <= U_j(π_ij)`.

These nonlinear envelopes are approximated by valid tangent lines at a chosen fraction `f` of the terminal bin mass. With approximately independent source and terminal bins, `π_ij ≈ μ_i ν_j`, therefore the **typical conditional fraction** is `π_ij/ν_j≈μ_i`. For equal-mass source quantile bins, `μ_i=1/n_source`.

Week 8's `f=.5` (single tangent) or broad `.1,.25,.5,.75,.9` anchors may be far from the relevant fraction when `n_source` is large. Week 9 tests:

- `median`: one tangent at `f=.5`;
- `mass-1`: one at `f=1/n_source`;
- `mass-3`: three at `f=.4/n_source, 1/n_source, 3/n_source` (safely clamped to the open unit interval);
- `5-cut`: five standard fixed anchors.

Every tangent is a globally valid outer inequality, **regardless of how the anchor is selected**. This is an LP representation heuristic, not a theorem that one anchor schedule dominates another.

## 5. Adaptive tangent cutting planes

At each LP optimum `(π,e)`, compare cell errors against exact `U_j(π_ij)` and `L_j(π_ij)`, add tangents at the most violated cells, then resolve. A finite sequence produces valid outer LP relaxations throughout. However:

- when terminated after a limited number of cuts, the solution may still violate the nonlinear envelopes;
- it is not a certificate of full nonlinear capacity membership;
- it need not outperform a well-chosen static multi-anchor approximation;
- an increase in LP size may outweigh a modest gain in the outer price interval.

Our Week 9 benchmark reports the *remaining capacity violation* and iteration budget, rather than mislabelling such an incomplete cutting-plane run as converged.

## 6. Open questions for a full computational-finance paper

- Can joint/martingale-specific coupling constraints improve the factor-two **universal** call buffer further for financial marginals?
- Can the lifted LP be solved with warm-started HiGHS simplex basis reuse or with a specialised block-structured primal-dual method?
- Can normal quantile integrals, tangent coefficients and dual feasibility be enclosed by MPFR/MPFI directed rounding to provide strictly validated floating-point price enclosures?
- How do the cost-benefit and grid convergence change for implied risk-neutral marginals recovered from observed option bid/ask quotes?

## Related published foundations

- Guo and Obłój, *Computational methods for martingale optimal transport problems*, **Annals of Applied Probability** 29(6), 3311–3347 (2019), DOI https://doi.org/10.1214/19-AAP1481.
- Beiglböck, Henry-Labordère and Penkner, *Model-independent bounds for option prices—a mass transport approach* (2013), DOI https://doi.org/10.1007/s00780-013-0205-8.

The numerical speedups and the factor-two mathematical bound are independently derived/implemented here, but have **not** been audited for academic novelty against every related specialised quantisation result.
