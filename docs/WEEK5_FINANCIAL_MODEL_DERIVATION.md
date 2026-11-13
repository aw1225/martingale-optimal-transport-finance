# Week 5 — Financial derivations: martingale witness, robust bounds and hedge slack

**Status:** Reproducible finite-state numerical experiments, not empirical SPX calibration or a novel pricing theorem. All quoted prices are in forward/discount-normalised units (`r=q=0`, `S0=1`).

## 1. The object we price

Two dates `0<T1<T2`. Let `X=S_T1`, `Y=S_T2` and `Phi_k(x,y)=(y-k*x)^+`. Under the pricing measure, `E[Y | X]=X` when the stock is already discounted/normalised and has no carry. Its one-dimensional marginals `mu`, `nu` can be inferred from perfectly arbitrage-free vanilla-call curves in principle.

The robust interval conditional on exactly these marginal laws is

```
L(mu,nu) = inf_{pi in M(mu,nu)} <Phi,pi>
U(mu,nu) = sup_{pi in M(mu,nu)} <Phi,pi>,
```

where `M(mu,nu)` enforces row sums `mu`, column sums `nu`, and each row's conditional moment `sum_j (y_j-x_i) pi_ij=0`. An exact martingale model supplies a **feasible witness** `pi_model`. Therefore, without assuming any particular stochastic-volatility dynamics,

`L(mu,nu) <= <Phi,pi_model> <= U(mu,nu)`.

This statement holds when **the same exact marginals** are used for all three quantities. In particular, *a continuous-time Black–Scholes price need not lie in the finite CRR-grid interval*, because their marginal distributions differ at finite `n`.

## 2. Continuous-time Black–Scholes control value

Under `dS_t = sigma S_t dW_t`, with zero interest and dividends,

`Y = X M`, where `M=exp(-0.5 sigma^2 tau + sigma sqrt(tau) Z)`, `Z~N(0,1)` independent of `X`, and `tau=T2-T1`.

Hence

`E[(Y-kX)^+] = E[X] E[(M-k)^+] = S0 (N(d1) - k N(d2))`,

with

`d1 = (-ln k + 0.5 sigma^2 tau)/(sigma sqrt(tau))`, `d2=d1-sigma sqrt(tau)`.

This continuous expression is an **external convergence target for the CRR model-specific price**, not a finite-grid MOT bound or a model-independent price.

## 3. Exactly martingale CRR discrete joint distribution

Use `n=n1+n2` time steps of size `dt=T2/n`, and set

`u=exp(sigma sqrt(dt))`, `d=u^-1`, `p=(1-d)/(u-d)`.

For `K1~Bin(n1,p)` and an independent `K2~Bin(n2,p)`, define

`X = S0 u^K1 d^(n1-K1)`, `Y = X u^K2 d^(n2-K2)`.

Because `p*u+(1-p)*d=1`, `E[Y|K1]=X`. The joint distribution is formed **analytically**, not by a finite path simulation. Each atom is

`pi[i,i+l] = P(K1=i) P(K2=l)`.

We obtain the marginals by summing this same joint array; no arbitrary discretisation of either marginal can break convex order.

The CRR-specific conditional variance can be computed independently:

`Var(Y | X=x) = x^2 * ((p*u^2+(1-p)*d^2)^n2 - 1)`.

It is a test of both the scenario generator and the variance diagnostic.

## 4. Martingale-corrected Heston-inspired scenario tree

The second model is **not exact Heston**. It is a transparent two-step finite scenario approximation to the variance dynamics

`dv_t = kappa(theta-v_t)dt + xi sqrt(v_t)dW^v_t`, `dS_t/S_t=sqrt(v_t)dW^s_t`, `corr(dW^s,dW^v)=rho`.

At each step use two independent symmetric Rademacher shocks `Zv`, `Zi`, setting

`Zs = rho*Zv + sqrt(1-rho^2)*Zi`.

The variance is updated with positivity truncation:

`v' = max(0, v + kappa(theta-v)dt + xi sqrt(v dt) Zv)`.

For each branch define `R=exp(-0.5 v dt + sqrt(v dt)*Zs)`; replace it by the corrected return

`R_corr = R / (sum_branches prob*R)`.

This ensures `E[R_corr | current (S,v)] =1` **for the discrete distribution itself**. Thus the stock is a true martingale in the scenario tree, even though the quadrature shocks are not Gaussian and the process is only a coarse Heston-inspired approximation. Duplicate observed stock states are merged before the MOT calculation; variance is a hidden state, not part of the one-dimensional stock coordinate.

We compute exact finite-scenario expectations as the model-price benchmark. The exercise does **not** claim that these are actual continuous-time Heston prices, risk-neutral distributions from traded market options, or a calibrated stochastic-volatility surface.

## 5. Semi-static hedging check

For lower pricing the LP dual supplies `(a_i,b_j,h_i)` satisfying

`a_i + b_j + h_i(y_j-x_i) <= Phi_ij` for every grid pair.

For an exact model coupling `pi_model`, integrating both sides yields

`L <= E_model[Phi]`, and

`E_model[Phi] - L = sum_ij pi_model_ij (Phi_ij - hedge_ij)`.

The right side is the **model-expected slack** of the subhedge, which we numerically check against the left side. Upper pricing is analogous with a superhedge and the reverse inequality. This adds a financial interpretation to the LP dual beyond computing a numerical optimum.

These are hedges only over the **finite listed stock-price grid**. A finite-grid superhedge is not automatically a pathwise hedge for arbitrary off-grid stock prices.

## 6. Conditional variance is generally NOT identified by vanilla prices

For an exact martingale coupling,

`Var(Y|X=x) = E[(Y-x)^2|X=x]`.

But `E[(Y-X)^2] = E[Y^2] - E[X^2]` is identified *in aggregate* by the marginals. Therefore two martingale couplings with identical marginals can have different **state-by-state** variances, while having the same `mu`-weighted average of conditional variances. We compare the model's own conditional variances to the conditional variances of entropy-selected lower/upper extremisers. It would be incorrect to describe the latter as recovering the model's true volatility.

At numerically approximate entropic couplings, `variance_given_x` recomputes the actual conditional mean instead of assuming the martingale residual is exactly zero.

## 7. LP numerical tolerances matter for rare bins

A fine CRR tree has marginal probabilities smaller than the generic HiGHS default feasibility threshold. A numerically **valid** witness can exist while a default `linprog(method='highs')` call reports infeasibility. The Week 5 experiments run HiGHS with both primal and dual feasibility tolerances `1e-10`, then check marginals, martingale moments, dual hedge slack and primal--dual gap independently. This is numerical validation, not interval-arithmetic certification.

## References / related work

- Hobson & Neuberger, *Robust bounds for forward start options*, Mathematical Finance 22 (2012), https://openaccess.city.ac.uk/id/eprint/15211/
- Hobson & Klimmek, *Robust price bounds for the forward starting straddle*, Finance and Stochastics 19 (2015), https://wrap.warwick.ac.uk/id/eprint/64197/
- Badikov, Jacquier, Liu & Roome, *No-arbitrage bounds for the forward smile given marginals*, Quantitative Finance 17 (2017), https://doi.org/10.1080/14697688.2016.1267392
- Andersen, *Efficient simulation of the Heston stochastic volatility model* (2008), https://www.maths.univ-evry.fr/pages_perso/crepey/Finance/andersen%20vol%20sto.pdf
