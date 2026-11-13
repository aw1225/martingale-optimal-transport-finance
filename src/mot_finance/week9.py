"""Week 9: exact-arithmetic improvement to continuous call-price envelopes.

For Phi(x,y)=(y-k*x-K)_+ and barycentric discretisations q_X, q_Y,
Z=Y-kX-K, Zn=q_Y(Y)-k*q_X(X)-K have equal expectation. Since
z_+=(z+|z|)/2, the absolute difference in expected call payoffs is
bounded by 1/2 E|Z-Zn| <= 1/2(e_Y+k*e_X). This holds under EVERY
coupling with the given marginals and does not assume a martingale until
we project admissible couplings into the lifted LP. This halving is not
an improvement to the LP extremum, but to the universal analytic buffer.

LP dual checks are numerical, not outward-rounded interval certificates.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from .week7 import QuantizedLognormal, continuous_outer_interval
from .week8 import lifted_outer_interval, solve_lifted_bound


def call_projection_allowance(early: QuantizedLognormal, late: QuantizedLognormal,
                              *,payoff_kind:str='increment',strike:float=0.) -> float:
    """Sharp factor-2 improvement in the *analytic* Lipschitz buffer.

    Increment payoff: (Y-X-K)_+ for any K; forward start: (Y-kX)_+ for k>0.
    Requires barycentric quantizers (equal source/quantized unconditional means).
    """
    if payoff_kind=='increment':
        k=1.
    elif payoff_kind=='forward_start' and strike>0:
        k=float(strike)
    else:
        raise ValueError('invalid call payoff kind or strike ratio')
    if not np.isfinite(k) or not np.isfinite(early.l1_error) or not np.isfinite(late.l1_error):
        raise ValueError('nonfinite input')
    if early.l1_error<0 or late.l1_error<0:
        raise ValueError('quantization errors must be nonnegative')
    for q in (early,late):
        if abs(np.dot(q.masses,q.nodes)-q.exact_mean)>1e-9*max(1.,abs(q.exact_mean)):
            raise ValueError('mean-preserving barycentric discretization required')
        if abs(np.sum(q.masses)-1.)>1e-10 or np.any(q.masses<0):
            raise ValueError('invalid discrete probability masses')
    return float(.5*(k*early.l1_error+late.l1_error))


def improved_global_interval(early:QuantizedLognormal,late:QuantizedLognormal,*,
                             payoff_kind='increment',strike=0.):
    obj=continuous_outer_interval(early,late,payoff_kind=payoff_kind,strike=strike)
    new=call_projection_allowance(early,late,payoff_kind=payoff_kind,strike=strike)
    old=obj['payoff_error']
    obj.update(lower_outer=obj['lower']['dual']['signed_dual_bound']-new,
               upper_outer=-obj['upper']['dual']['signed_dual_bound']+new,
               payoff_transport_allowance=new,old_allowance=old)
    return obj


def improved_lifted_interval(early:QuantizedLognormal,late:QuantizedLognormal,*,
                              payoff_kind='increment',strike=0.,
                              fractions=(.1,.25,.5,.75,.9),volatility=.23,
                              maturity=1.,s0=1.,extra_cuts=()):
    # Run both sides with identical constraints and independent repaired duals.
    lo=solve_lifted_bound(early,late,side='lower',payoff_kind=payoff_kind,
                           strike=strike,fractions=fractions,volatility=volatility,
                           maturity=maturity,s0=s0,extra_cuts=extra_cuts)
    hi=solve_lifted_bound(early,late,side='upper',payoff_kind=payoff_kind,
                           strike=strike,fractions=fractions,volatility=volatility,
                           maturity=maturity,s0=s0,extra_cuts=extra_cuts)
    new=call_projection_allowance(early,late,payoff_kind=payoff_kind,strike=strike)
    old=2*new
    return dict(lower_outer=lo['signed_dual_lower']-new,
                upper_outer=-hi['signed_dual_lower']+new,
                lower=lo,upper=hi,payoff_transport_allowance=new,old_allowance=old,
                n_variables=lo['n_variables'],n_inequalities=lo['n_inequalities'])


def mass_adapted_fractions(nsource:int,method:str='1-cut')->tuple[float,...]:
    """Static anchor fractions near typical conditional cell mass pi_ij / nu_j.

    This heuristic changes ONLY the tangent outer approximation, not validity.
    """
    if nsource<2:raise ValueError('at least two source states')
    if method=='1-cut':vals=(1./nsource,)
    elif method=='3-cut':vals=(.4/nsource,1./nsource,3./nsource)
    elif method=='median':vals=(.5,)
    elif method=='5-cut':vals=(.1,.25,.5,.75,.9)
    else:raise ValueError('invalid anchor schedule')
    return tuple(sorted(set(min(.995,max(.005,v)) for v in vals)))


def budget_decomposition(old_lower,old_upper,old_allowance,new_allowance)->dict:
    """Separates model uncertainty width from the *analytic* pricing buffer.

    The LP interval width is numerical and must not be confused with the
    unknown continuous true robust interval.
    """
    lp_width=float(old_upper-old_lower-2*old_allowance)
    return dict(lp_relaxation_width=lp_width,old_transport_share=2*old_allowance,
                new_transport_share=2*new_allowance,
                old_outer_width=float(old_upper-old_lower),
                new_outer_width=float(lp_width+2*new_allowance))


def improved_adaptive_interval(early:QuantizedLognormal,late:QuantizedLognormal,*,
                               payoff_kind='increment',strike=0.,volatility=.23,
                               maturity=1.,s0=1.,max_rounds=4,
                               cuts_per_round=32,violation_tol=1e-8):
    """Finite-round valid adaptive *outer* approximation from mass-adapted cuts.

    Adaptive termination does not certify exact nonlinear capacity membership;
    the LP relaxations retain the mathematically valid outer-envelope property.
    """
    from .week8 import solve_adaptive_lifted_bound
    fracs=mass_adapted_fractions(len(early.nodes),'1-cut')
    kw=dict(payoff_kind=payoff_kind,strike=strike,volatility=volatility,
            maturity=maturity,s0=s0,max_rounds=max_rounds,cuts_per_round=cuts_per_round,
            violation_tol=violation_tol,fractions=fracs)
    low=solve_adaptive_lifted_bound(early,late,side='lower',**kw)
    high=solve_adaptive_lifted_bound(early,late,side='upper',**kw)
    err=call_projection_allowance(early,late,payoff_kind=payoff_kind,strike=strike)
    return dict(lower_outer=low['signed_dual_lower']-err,
                upper_outer=-high['signed_dual_lower']+err,
                lower=low,upper=high,payoff_transport_allowance=err,
                number_of_rounds=len(low['adaptive_history'])+len(high['adaptive_history']),
                total_extra_cuts=low['adaptive_extra_cuts']+high['adaptive_extra_cuts'])
