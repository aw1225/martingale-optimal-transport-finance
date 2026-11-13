"""Week 9 universal call-projection inequality and non-exclusion checks."""
import numpy as np
import pytest
from scipy.special import ndtri
from mot_finance.week7 import lognormal_barycentric_bins,continuous_outer_interval
from mot_finance.week9 import (call_projection_allowance,improved_global_interval,
                                  improved_lifted_interval,mass_adapted_fractions)
from mot_finance.week5 import forward_start_black_scholes_price
from mot_finance.week6 import black_scholes_cash_increment_price

@pytest.mark.parametrize('n',[4,8,16,32])
@pytest.mark.parametrize('kind,strike',[('increment',.04),('increment',0.),('forward_start',.9),('forward_start',1.),('forward_start',1.1)])
def test_sharp_allowance_and_expected_means(n,kind,strike):
    early=lognormal_barycentric_bins(n,maturity=.5)
    late=lognormal_barycentric_bins(n,maturity=1.)
    k=1 if kind=='increment' else strike
    expected=.5*(k*early.l1_error+late.l1_error)
    assert np.isclose(call_projection_allowance(early,late,payoff_kind=kind,strike=strike),expected)
    assert abs(early.masses@early.nodes-early.exact_mean)<1e-13
    assert abs(late.masses@late.nodes-late.exact_mean)<1e-13

@pytest.mark.parametrize('n',[4,8,16])
@pytest.mark.parametrize('kind,strike',[('increment',.04),('forward_start',1.)])
def test_sharper_continuum_bounds_enclose_known_model(n,kind,strike):
    early=lognormal_barycentric_bins(n,maturity=.5)
    late=lognormal_barycentric_bins(n,maturity=1.)
    prior=continuous_outer_interval(early,late,payoff_kind=kind,strike=strike)
    improved=improved_global_interval(early,late,payoff_kind=kind,strike=strike)
    model=(black_scholes_cash_increment_price(1.,.23,.5,1.,strike)
           if kind=='increment' else forward_start_black_scholes_price(1.,.23,.5,strike))
    assert improved['lower_outer']>=prior['lower_outer']-1e-11
    assert improved['upper_outer']<=prior['upper_outer']+1e-11
    assert improved['lower_outer']<=model+1e-8<=improved['upper_outer']+1e-8
    assert np.isclose(improved['payoff_transport_allowance']*2,prior['payoff_error'])

@pytest.mark.parametrize('n',[4,8,12])
def test_lifted_mass_adapted_tangents_are_valid(n):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    model=black_scholes_cash_increment_price(1.,.23,.5,1.,.04)
    for method in ('median','1-cut','3-cut','5-cut'):
        fracs=mass_adapted_fractions(n,method)
        obj=improved_lifted_interval(a,b,payoff_kind='increment',strike=.04,fractions=fracs)
        assert obj['lower_outer']<=model+5e-8
        assert obj['upper_outer']>=model-5e-8
        assert obj['lower']['diagnostic']['eq_residual_inf']<1e-7
        assert obj['upper']['diagnostic']['eq_residual_inf']<1e-7
        assert obj['lower']['duality_gap']>=-1e-7
        assert obj['upper']['duality_gap']>=-1e-7

def test_projection_bound_cannot_be_better_without_using_additional_structure():
    # Construct any two integrable equal-mean paired Z, Zq with sign swaps.
    # |E Z+ - E Zq+| can approach 1/2 E|Z-Zq|.
    z=np.array([2.,-2.]); zq=np.array([0.,0.])
    err=np.mean(np.abs(z-zq))
    diff=np.mean(np.maximum(z,0))-np.mean(np.maximum(zq,0))
    assert np.isclose(diff,err/2)

@pytest.mark.parametrize('method',['1-cut','3-cut','median','5-cut'])
def test_anchor_schedule_range(method):
    for n in [2,4,8,16,32,64]:
        a=mass_adapted_fractions(n,method)
        assert all(0<f<1 for f in a)
        assert tuple(sorted(set(a)))==a

def test_sharp_allowance_remains_valid_when_discrete_convex_order_fails():
    # Continuum X=Y with same lognormal law is a martingale, even if unequal
    # independent quantile grid sizes do not admit a discrete martingale.
    a=lognormal_barycentric_bins(16,maturity=.5)
    b=lognormal_barycentric_bins(4,maturity=.5)
    obj=improved_lifted_interval(a,b,payoff_kind='increment',strike=0.,maturity=.5)
    assert obj['lower_outer']<=1e-8
    assert obj['upper_outer']>=-1e-8

def test_input_must_preserve_mean():
    from dataclasses import replace
    a=lognormal_barycentric_bins(6,maturity=.5)
    b=lognormal_barycentric_bins(6,maturity=1.)
    with pytest.raises(ValueError,match='mean-preserving'):
        call_projection_allowance(replace(a,nodes=a.nodes*1.01),b)
