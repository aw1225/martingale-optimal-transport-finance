"""Week 11 exact Gaussian enclosures, rational proof checker and tampering tests."""
from fractions import Fraction as F
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.special import ndtr, ndtri
from mot_finance.week11_exact import (
    normal_cdf, normal_quantile, exp_bracket, pi_bracket,
    lognormal_certified_quantiles,build_certified_problem,
    verify_stored_dual,_dual_exact_from_candidate)
from mot_finance.week11 import generate_continuum_certificate
from mot_finance.week7 import lognormal_barycentric_bins

@pytest.mark.parametrize('z',[-3,-2,-1,0,0.25,1,2,3])
def test_cdf_interval_encloses_independent_scipy_float(z):
    # Smoke check only; scientific validity comes from exact Taylor remainders.
    a,b=normal_cdf(F(str(z)))
    assert float(a)-3e-15<=ndtr(z)<=float(b)+3e-15
    assert a<=b

@pytest.mark.parametrize('p',[F(1,32),F(1,8),F(1,4),F(1,2),F(3,4),F(31,32)])
def test_quantile_bracket(p):
    a,b=normal_quantile(p)
    assert a<=b
    assert normal_cdf(a)[0]<=p<=normal_cdf(b)[1]
    assert float(a)-1e-12<=ndtri(float(p))<=float(b)+1e-12

@pytest.mark.parametrize('q',[F(-1),F(-1,4),F(0),F(1,3),F(1)])
def test_exp_bracket(q):
    import math
    a,b=exp_bracket(q)
    assert a<=b
    assert float(a)-1e-14<=math.exp(float(q))<=float(b)+1e-14

@pytest.mark.parametrize('n',[4,8,16,32])
def test_certified_absolute_quantization_bounds(n):
    for v in (F(1,8),F(1,4)):
        c=lognormal_certified_quantiles(n,v)
        numerical=lognormal_barycentric_bins(n,volatility=float(v),maturity=1.)
        assert abs(float(sum(c.nodes,F(0))/n)-1.)<1e-8
        assert float(c.first_abs_upper)+2e-12>=numerical.l1_error
        assert float(c.first_abs_upper)-numerical.l1_error<1e-7
        assert max(abs(float(a)-float(b)) for a,b in zip(c.nodes,numerical.nodes))<1e-8

@pytest.mark.parametrize('n',[4,8,16])
def test_independent_exact_weak_dual(n):
    m,l,u=generate_continuum_certificate(n)
    assert verify_stored_dual(m,'lower',l['lam'],l['eta'])==l['D']
    assert verify_stored_dual(m,'upper',u['lam'],u['eta'])==u['D']
    assert l['continuum_bound']<=u['continuum_bound']
    assert m['delta']>0 and m['payoff_budget']>0


def test_exact_checker_rejects_corrupted_dual():
    m,l,_=generate_continuum_certificate(4)
    bad=l['lam'].copy();bad[0]+=F(1)
    with pytest.raises(ArithmeticError):
        verify_stored_dual(m,'lower',bad,l['eta'])


def test_exact_checker_rejects_sign_corruption():
    m,l,_=generate_continuum_certificate(4)
    bad=l['eta'].copy();bad[0]=F(1)
    with pytest.raises(ArithmeticError):
        verify_stored_dual(m,'lower',l['lam'],bad)


def test_pi_is_proved_in_three_to_four():
    a,b=pi_bracket()
    assert F(3)<a<b<F(4)
