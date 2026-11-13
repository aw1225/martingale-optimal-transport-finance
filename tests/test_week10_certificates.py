from fractions import Fraction as F
from copy import deepcopy
import numpy as np
import pytest
from scipy.optimize import linprog
from mot_finance.week10 import (
    rational_mot_problem,exact_rational_mot_certificate,
    verify_exact_mot_certificate,rational_projection_counterexample,
    exact_rational_relaxed_bound,compile_lifted,solve_compiled,
    compare_variants)
from mot_finance.week7 import lognormal_barycentric_bins
from mot_finance.week9 import mass_adapted_fractions


def test_known_rational_exact_prices_and_hedges():
    market=rational_mot_problem()
    low=exact_rational_mot_certificate(market,'lower')
    high=exact_rational_mot_certificate(market,'upper')
    assert low['market_price']==F(7,96)
    assert high['market_price']==F(1,8)
    assert low['signed_primal']==low['signed_dual']
    assert high['signed_primal']==high['signed_dual']
    assert all(isinstance(v,F) for row in low['pi'] for v in row)
    assert all(isinstance(v,F) for v in high['a'])


def test_certificate_checker_rejects_perturbed_primal_and_hedge():
    market=rational_mot_problem()
    sol=exact_rational_mot_certificate(market,'lower')
    p=deepcopy(sol['pi']);p[0][0]+=F(1,1000)
    with pytest.raises(AssertionError):
        verify_exact_mot_certificate(market,p,sol['a'],sol['b'],sol['h'],'lower')
    a=deepcopy(sol['a']);a[0]+=F(10)
    with pytest.raises(AssertionError):
        verify_exact_mot_certificate(market,sol['pi'],a,sol['b'],sol['h'],'lower')


def test_parent_martingale_projection_is_inexact_and_relaxed_is_exactly_certified():
    m=rational_projection_counterexample()
    assert sum(abs(sum(m['witness'][i][j]*(m['y'][j]-m['x'][i]) for j in range(2))) for i in range(4))==m['delta']
    lo=exact_rational_relaxed_bound(m,'lower')
    hi=exact_rational_relaxed_bound(m,'upper')
    assert lo['price']==0
    assert hi['price']==F(3,16)
    assert lo['signed_primal']==lo['signed_dual']
    assert hi['signed_primal']==hi['signed_dual']
    assert lo['price']-m['projection_allowance']<=m['exact_parent_price']
    assert hi['price']+m['projection_allowance']>=m['exact_parent_price']
    # The projected marginals cannot admit an EXACT discrete martingale:
    # test the convex call-spread inequality explicitly with rational arithmetic.
    strike=F(1,2)
    call_early=sum(a*max(F(0),x-strike) for a,x in zip(m['mu'],m['x']))
    call_late=sum(a*max(F(0),y-strike) for a,y in zip(m['nu'],m['y']))
    assert call_late<call_early


@pytest.mark.parametrize('n',[4,8,12,16])
@pytest.mark.parametrize('n_cuts',[1,3])
def test_lp_variants_produce_equivalent_enclosures(n,n_cuts):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    r=compare_variants(a,b,n_cuts=n_cuts)
    assert len(r)==3
    base=r[0]
    for row in r:
        assert abs(row['lower_outer']-base['lower_outer'])<1e-10
        assert abs(row['upper_outer']-base['upper_outer'])<1e-10
        assert row['eq_error']<1e-8
        assert row['ub_error']<1e-8
        assert row['dual_gap']>-1e-7
    assert r[2]['nvars']==r[0]['nvars']-n

@pytest.mark.parametrize('n',[8,16])
def test_both_sides_reuse_same_matrix(n):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    fs=mass_adapted_fractions(n,'1-cut')
    lp=compile_lifted(a,b,fractions=fs,variant='full')
    id_before=id(lp.aeq)
    low=solve_compiled(lp,a,b,side='lower')
    high=solve_compiled(lp,a,b,side='upper')
    assert id(lp.aeq)==id_before
    assert low['price']<=high['price']
    assert low['numeric_duality_gap']>=-1e-8
    assert high['numeric_duality_gap']>=-1e-8


def test_reduced_variant_requires_matching_means():
    from dataclasses import replace
    a=lognormal_barycentric_bins(4,maturity=.5)
    b=lognormal_barycentric_bins(4,maturity=1.)
    b=replace(b,nodes=b.nodes*1.01)
    with pytest.raises((ValueError,AssertionError)):
        compile_lifted(a,b,fractions=(.25,),variant='reduced')
