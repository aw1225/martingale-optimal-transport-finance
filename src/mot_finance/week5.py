"""Week 5: model-specific risk-neutral *finite-state* witnesses for MOT.

Prices and states are in discounted forward units: rate/dividend/carry zero.
GBM benchmarks use a Cox--Ross--Rubinstein recombining tree, which is a
martingale approximating the continuous-time Black--Scholes model.  Heston
benchmarks use a deliberately small martingale-corrected stochastic-volatility
scenario tree, NOT exact Heston marginals or a production Heston scheme.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
import numpy as np
from scipy.special import ndtr

from .core import DiscreteMOT, feasibility_diagnostics, convex_order_diagnostics


@dataclass(frozen=True)
class ModelBenchmark:
    problem: DiscreteMOT
    model_name: str
    model_price: float
    model_conditional_variance: np.ndarray
    notes: str


def forward_start_black_scholes_price(s0: float, volatility: float,
                                      tau: float, strike_ratio: float = 1.) -> float:
    """Undiscounted forward-start call E[(S_T2 - k S_T1)+] for zero carry.

    For GBM S_T2=S_T1*M, M independent of S_T1, E[M]=1.  Consequently
    the price is S0 times an ordinary Black--Scholes call on M with forward 1.
    """
    if s0 <= 0 or volatility < 0 or tau <= 0 or strike_ratio <= 0:
        raise ValueError('invalid forward start parameters')
    a = volatility*np.sqrt(tau)
    if a == 0:
        return float(s0*max(1.-strike_ratio, 0.))
    d1 = (-np.log(strike_ratio)+0.5*a*a)/a
    return float(s0*(ndtr(d1)-strike_ratio*ndtr(d1-a)))


def crr_two_maturity_benchmark(n1: int = 3, n2: int = 3,
                               s0: float = 1., volatility: float = .23,
                               t1: float = .5, t2: float = 1.,
                               strike_ratio: float = 1.) -> ModelBenchmark:
    """Exact two-maturity distribution for a CRR approximation to GBM.

    A *single* dt=(t2/(n1+n2)) is used, with the first maturity at n1*dt.
    To give desired times exactly, n1/t1 must equal n2/(t2-t1).
    Earlier/up-to-date marginals are induced from the same joint witness;
    convex order holds without separately rounding the marginals.
    """
    if n1 < 1 or n2 < 1 or s0 <= 0 or volatility <= 0 or not(0 < t1 < t2):
        raise ValueError('invalid CRR parameters')
    dt = t2/(n1+n2)
    if abs(n1*dt-t1) > 1e-10:
        raise ValueError('n1 and n2 must match desired time ratio')
    up = np.exp(volatility*np.sqrt(dt)); down = 1/up
    p = (1-down)/(up-down)
    if not 0 < p < 1:
        raise RuntimeError('CRR risk neutral probability invalid')
    x = s0 * np.exp((2*np.arange(n1+1)-n1)*volatility*np.sqrt(dt))
    y = s0 * np.exp((2*np.arange(n1+n2+1)-(n1+n2))*volatility*np.sqrt(dt))
    mu = np.asarray([comb(n1,i)*p**i*(1-p)**(n1-i) for i in range(n1+1)])
    step = np.asarray([comb(n2,k)*p**k*(1-p)**(n2-k) for k in range(n2+1)])
    witness = np.zeros((n1+1,n1+n2+1))
    for i in range(n1+1):
        witness[i,i:i+n2+1] = mu[i]*step
    nu = witness.sum(axis=0)
    payoff = np.maximum(y[None,:] - strike_ratio*x[:,None], 0.)
    problem = DiscreteMOT(x,y,mu,nu,payoff,witness)
    variance = ((witness / mu[:,None]) * (y[None,:]-x[:,None])**2).sum(axis=1)
    if not convex_order_diagnostics(problem)['passes'] or feasibility_diagnostics(problem,witness)['martingale_conditional_residual_inf']>1e-10:
        raise AssertionError('model witness unexpectedly violates martingality')
    return ModelBenchmark(problem,'CRR / Black--Scholes approximation',float(np.sum(witness*payoff)),variance,
                          'CRR is a discretisation of GBM, not exact lognormal marginals.')


def variance_given_x(problem: DiscreteMOT, pi: np.ndarray) -> np.ndarray:
    """Conditional second central moment for exact martingale couplings.

    For approximate couplings, this is E[(Y-x)^2|x], not Var(Y|x)
    unless E[Y|x]=x to numerical accuracy. For an actual variance use
    the measured conditional mean rather than assuming zero residual.
    """
    cond = np.asarray(pi) / problem.mu[:,None]
    mean = cond @ problem.y
    return cond @ (problem.y**2) - mean**2


def _two_point_correlated_scenarios(rho: float):
    """Discrete ±1 shocks: Z_s=rho*Z_v+sqrt(1-rho²)*Z_indep.

    Each scenario is equally likely and E[Z_s Z_v]=rho, while E[Z_s²]=1.
    """
    if not -1 < rho < 1:
        raise ValueError('rho must lie strictly between -1 and 1')
    vals=[]
    for zv in (-1.,1.):
        for zi in (-1.,1.):
            vals.append((rho*zv + np.sqrt(1-rho*rho)*zi, zv, .25))
    return vals


def heston_scenario_benchmark(s0: float = 1., v0: float = 0.04,
                              kappa: float = 1.5, theta: float = .04,
                              volvol: float = .35, rho: float = -.5,
                              dt: float = .25,
                              strike_ratio: float = 1.) -> ModelBenchmark:
    """Two-step *martingale corrected* stochastic variance Euler scenario tree.

    This is a finite-state Heston-inspired approximation with four discrete
    correlated innovations at each step.  It is deliberately not the QE,
    Broadie--Kaya exact or continuous-time Heston scheme.

    v_next=max(0,v+kappa(theta-v)dt+volvol*sqrt(vdt)*Z_v).
    Gross stock return in each branch is exp(-.5*vdt+sqrt(vdt)*Z_s)
    normalized by its discrete conditional mean. This guarantees the stock
    is a true martingale under the *finite scenario measure* even though a
    Rademacher-quadrature exponential is not exactly lognormal.
    """
    if not all(np.isfinite(z) for z in (s0,v0,kappa,theta,volvol,rho,dt)):
        raise ValueError('non-finite parameter')
    if min(s0,v0,kappa,theta,dt) <= 0 or volvol < 0:
        raise ValueError('invalid variance parameters')
    scenarios=_two_point_correlated_scenarios(rho)

    def branches(s, v):
        raw = np.array([np.exp(-.5*v*dt + np.sqrt(v*dt)*zs) for zs,zv,p in scenarios])
        probs = np.array([p for zs,zv,p in scenarios])
        gross = raw / (probs@raw)  # exact discrete martingale correction
        stocks = s*gross
        variances = np.array([max(0.,v+kappa*(theta-v)*dt+volvol*np.sqrt(v*dt)*zv)
                              for zs,zv,p in scenarios])
        return stocks, variances, probs

    x, vx, mu = branches(s0,v0)
    n=len(x)
    child_prices=[]
    witness_rows=[]
    for i in range(n):
        child, vnew, p = branches(x[i],vx[i])
        child_prices.extend(child)
        row=np.zeros(n*n)
        row[i*n:(i+1)*n]=mu[i]*p
        witness_rows.append(row)
    y_unsorted=np.asarray(child_prices)
    pi_unsorted=np.asarray(witness_rows)
    order_x=np.argsort(x)
    order_y=np.argsort(y_unsorted)
    x=x[order_x]
    mu=mu[order_x]
    pi=pi_unsorted[order_x,:][:,order_y]
    y=y_unsorted[order_y]
    # Merge indistinguishable first-maturity stock prices before imposing MOT
    # constraints. In particular rho=0 has first-date duplicate prices from
    # different hidden-variance branches; the observation for two-date MOT is
    # the STOCK price alone, not its unobserved variance state.
    x_unique=[]
    masses=[]
    merged_rows=[]
    for i,xi in enumerate(x):
        if x_unique and abs(xi-x_unique[-1]) < 1e-12:
            masses[-1] += mu[i]
            merged_rows[-1] += pi[i]
        else:
            x_unique.append(float(xi)); masses.append(float(mu[i])); merged_rows.append(pi[i].copy())
    x=np.asarray(x_unique)
    mu=np.asarray(masses)
    pi=np.vstack(merged_rows)
    # Merge practically identical terminal states; zero variance branches
    # can produce duplicates and lead to singular columns in the dual.
    support=[]
    columns=[]
    for j,yj in enumerate(y):
        if support and abs(yj-support[-1]) < 1e-12:
            columns[-1] += pi[:,j]
        else:
            support.append(float(yj)); columns.append(pi[:,j].copy())
    y=np.asarray(support)
    pi=np.column_stack(columns)
    nu=pi.sum(axis=0)
    payoff=np.maximum(y[None,:]-strike_ratio*x[:,None],0.)
    problem=DiscreteMOT(x,y,mu,nu,payoff,pi)
    fd=feasibility_diagnostics(problem,pi)
    if fd['martingale_conditional_residual_inf'] > 1e-10 or not convex_order_diagnostics(problem)['passes']:
        raise AssertionError('discrete stochastic variance model violates no-arbitrage')
    return ModelBenchmark(problem,'Heston-inspired corrected two-step scenario tree',
                          float(np.sum(pi*payoff)),variance_given_x(problem,pi),
                          'Finite scenario Heston-inspired approximation, NOT exact Heston calibration or marginals.')
