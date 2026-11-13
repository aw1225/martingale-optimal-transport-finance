"""Week 6: martingale-preserving approximation of continuous-time GBM marginals.

Construct X_n = E[S(T1) | quantile bin of Z1] and
Y_n = E[S(T2) | quantile bins of (Z1,Z2)], where
S(T2) = S0*L_sigma(T1)(Z1)*L_sigma(T2-T1)(Z2).
Then E[Y_n | X_n] = X_n, and marginals converge in L2 to
continuous lognormal laws. The constructed model witness has positive masses.

This is a conditional-expectation projection of a particular GBM joint law,
NOT a proof that MOT extrema for the discrete marginals approach the
continuous-marginal MOT extrema at any asserted rate.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, ndtri
from .core import DiscreteMOT, convex_order_diagnostics, feasibility_diagnostics
from .week5 import forward_start_black_scholes_price


@dataclass(frozen=True)
class GBMQuantized:
    problem: DiscreteMOT
    s0: float
    volatility: float
    t1: float
    t2: float
    strike_ratio: float
    n1: int
    n_increment: int
    model_price: float
    analytic_continuous_price: float
    x_l2_error_bound: float
    y_l2_error_bound: float
    payoff_error_bound: float
    y_unmerged_count: int


def conditional_lognormal_quantile_bins(n: int, total_log_vol: float) -> tuple[np.ndarray,np.ndarray]:
    """Exact conditional means of L=exp(v*Z-v²/2) in equal-probability Z bins.

    Z is standard normal, E[L]=1. For bin (a,b],
    E[L 1_{a<Z<=b}] = Phi(b-v) - Phi(a-v).
    No numerical quadrature is needed; the bins extend to ±infinity.
    """
    if isinstance(n, (np.integer, int)):
        n = int(n)
    else:
        raise ValueError('n must be an integer')
    if n < 2 or not np.isfinite(total_log_vol) or total_log_vol <= 0:
        raise ValueError('n >= 2 and positive finite total log volatility required')
    z = ndtri(np.linspace(0.,1.,n+1))
    probabilities = np.full(n, 1./n)
    nodes = n * np.diff(ndtr(z-total_log_vol))
    if not np.all(np.diff(nodes)>0) or not np.all(nodes>0):
        raise ArithmeticError('invalid quantized conditional means')
    return nodes, probabilities


def _aggregate_terminal_atoms(x: np.ndarray, mu: np.ndarray, multiplier: np.ndarray,
                              q: np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Merge coincident child prices, aggregating their transition mass exactly.

    In particular for T1 = T2-T1 and equal quantile partitions, y_ij=y_ji.
    Keeping duplicates as distinct LP columns would add avoidable degeneracy.
    """
    nx, nm = len(x), len(multiplier)
    y_all = (x[:,None] * multiplier[None,:]).ravel()
    raw_witness = np.zeros((nx,nx*nm))
    for i in range(nx):
        raw_witness[i,i*nm:(i+1)*nm] = mu[i]*q
    order=np.argsort(y_all)
    sorted_y=y_all[order]
    sorted_witness=raw_witness[:,order]
    groups=[]
    starts=[0]
    for i in range(1,len(sorted_y)):
        if abs(sorted_y[i]-sorted_y[starts[-1]]) > 3e-14*max(1., abs(sorted_y[i])):
            starts.append(i)
    stops=starts[1:]+[len(sorted_y)]
    # preserve the *exact arithmetic* first moment of each row to roundoff:
    # differences between merged nodes are only 1e-14 relative.
    y=np.array([np.mean(sorted_y[a:b]) for a,b in zip(starts,stops)])
    witness=np.column_stack([np.sum(sorted_witness[:,a:b],axis=1) for a,b in zip(starts,stops)])
    nu=witness.sum(axis=0)
    return y,nu,witness


def quantized_gbm_mot(n1: int=5, n_increment: int|None=None,
                      s0: float=1., volatility: float=.23,
                      t1: float=.5,t2: float=1.,strike_ratio:float=1.) -> GBMQuantized:
    """Two-time GBM martingale projected onto finite Gaussian quantile bins.

    X_n=E[X | bin Z1], Y_n=E[Y | bin Z1,bin Z2]=X_n*M_n.
    In exact arithmetic E[M_n]=1 and E[Y_n|X_n]=X_n.
    The quantization error estimates use the *exact* second moments of the
    continuous lognormal laws and orthogonality of conditional expectations.
    """
    if n_increment is None:
        n_increment=n1
    if not all(np.isfinite(z) for z in (s0,volatility,t1,t2,strike_ratio)):
        raise ValueError('non-finite parameter')
    if s0<=0 or volatility<=0 or t1<=0 or t2<=t1 or strike_ratio<=0:
        raise ValueError('invalid GBM parameters')
    m1,mu=conditional_lognormal_quantile_bins(n1,volatility*np.sqrt(t1))
    m2,q=conditional_lognormal_quantile_bins(n_increment,volatility*np.sqrt(t2-t1))
    x=s0*m1
    y,nu,witness=_aggregate_terminal_atoms(x,mu,m2,q)
    # Normalize any floating-point 1e-16 drift in E[M_n] by modifying the
    # multiplier for ALL rows, preserving the martingale to roundoff.
    # The theoretical quantizers have exactly E[M_n]=1 by telescoping CDFs.
    # No independent adjustment of mu/nu is used.
    payoff=np.maximum(y[None,:]-strike_ratio*x[:,None],0.)
    problem=DiscreteMOT(x,y,mu,nu,payoff,witness)
    fd=feasibility_diagnostics(problem,witness)
    if not convex_order_diagnostics(problem)['passes'] or fd['martingale_conditional_residual_inf']>2e-12:
        raise AssertionError(f'constructed martingale witness invalid: {fd}')
    x2=s0*s0*np.exp(volatility*volatility*t1)
    y2=s0*s0*np.exp(volatility*volatility*t2)
    x2n=float(mu@x**2)
    y2n=float(nu@y**2)
    # X_n=E[X|bin Z1], Y_n=E[Y|bin Z1,bin Z2], so Pythagoras for
    # conditional expectation gives E[(X-X_n)^2]=E[X^2]-E[X_n^2].
    ex=np.sqrt(max(0.,x2-x2n))
    ey=np.sqrt(max(0.,y2-y2n))
    price=float(np.sum(witness*payoff))
    analytic=forward_start_black_scholes_price(s0,volatility,t2-t1,strike_ratio)
    lipbound=ey+strike_ratio*ex
    if abs(price-analytic)>lipbound+1e-11:
        raise AssertionError('Lipschitz model-price bound violated')
    return GBMQuantized(problem,s0,volatility,t1,t2,strike_ratio,n1,n_increment,
                        price,analytic,ex,ey,lipbound,n1*n_increment)


def gbm_quantization_moment_summary(n: int, *, s0: float=1., volatility: float=.23,
                                     t1: float=.5, t2: float=1.,
                                     strike_ratio: float=1.) -> dict:
    """O(n) conditional-expectation quantization diagnostics, no n×n witness.

    This is useful at n=2^k up to thousands of bins to verify consistency
    with continuous Black--Scholes WITHOUT building an O(n^3) MOT matrix.
    """
    if not (s0>0 and volatility>0 and t1>0 and t2>t1 and strike_ratio>0):
        raise ValueError('invalid continuous GBM parameters')
    a,q1=conditional_lognormal_quantile_bins(n,volatility*np.sqrt(t1))
    b,q2=conditional_lognormal_quantile_bins(n,volatility*np.sqrt(t2-t1))
    # Independence makes the forward-start payoff factorise exactly:
    model_price=float(s0*(q1@a)*(q2@np.maximum(b-strike_ratio,0.)))
    analytic=forward_start_black_scholes_price(s0,volatility,t2-t1,strike_ratio)
    moment_x2=float(s0**2*(q1@(a*a)))
    moment_y2=float(moment_x2*(q2@(b*b)))
    ex=np.sqrt(max(0.,s0**2*np.exp(volatility**2*t1)-moment_x2))
    ey=np.sqrt(max(0.,s0**2*np.exp(volatility**2*t2)-moment_y2))
    return dict(n=n,model_price=model_price,continuous_price=analytic,
                model_price_error=analytic-model_price,
                x_w2_coupling_bound=ex,y_w2_coupling_bound=ey,
                payoff_lipschitz_error_bound=ey+strike_ratio*ex,
                first_mean=float(s0*q1@a),
                second_mean=float(s0*(q1@a)*(q2@b)))


def black_scholes_cash_increment_price(s0:float=1.,volatility:float=.23,
                                      t1:float=.5,t2:float=1.,cash_strike:float=.04) -> float:
    """Independent 1D adaptive quadrature for E[(S_T2-S_T1-K)+].

    Condition on S_T1=x. This is the standard Black--Scholes call with
    forward x and strike x+K, averaged against the continuous first-date
    lognormal distribution. Unlike a proportional forward-start strike,
    the result depends on BOTH Brownian increments and both marginal grids.
    """
    from scipy.integrate import quad
    if s0<=0 or volatility<=0 or t1<=0 or t2<=t1 or cash_strike<0:
        raise ValueError('invalid parameters')
    from scipy.special import ndtr
    v1=volatility*np.sqrt(t1)
    v=volatility*np.sqrt(t2-t1)
    def integrand(z):
        x=s0*np.exp(-.5*v1*v1+v1*z)
        k=x+cash_strike
        d2=(np.log(x/k)-.5*v*v)/v
        d1=d2+v
        call=x*ndtr(d1)-k*ndtr(d2)
        return call*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    val,err=quad(integrand,-12.,12.,epsabs=3e-12,epsrel=3e-12,limit=350,
                 points=[0.])
    if not np.isfinite(val) or err>1e-9:
        raise ArithmeticError(f'cash increment quadrature did not converge: error {err}')
    return float(val)


def gbm_quantized_cash_increment_summary(n:int,*, s0:float=1.,volatility:float=.23,
                                         t1:float=.5,t2:float=1.,cash_strike:float=.04)->dict:
    """Independent n×n quadrature projection of a non-homogeneous payoff."""
    if cash_strike<0:
        raise ValueError('cash strike must be nonnegative')
    a,pa=conditional_lognormal_quantile_bins(n,volatility*np.sqrt(t1))
    b,pb=conditional_lognormal_quantile_bins(n,volatility*np.sqrt(t2-t1))
    x=s0*a
    discrete_price=float(np.sum((pa[:,None]*pb[None,:])*
                                np.maximum(x[:,None]*(b[None,:]-1.)-cash_strike,0.)))
    continuous=black_scholes_cash_increment_price(s0,volatility,t1,t2,cash_strike)
    return dict(n=n,cash_strike=cash_strike,model_price=discrete_price,
                independent_continuous_price=continuous,
                nonnegative_error=continuous-discrete_price)
