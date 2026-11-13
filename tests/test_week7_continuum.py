"""Independent finite checks for the Week 7 relaxed-continuum construction."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm
from mot_finance.week7 import (lognormal_barycentric_bins, outer_bound_problem,
                               relaxed_martingale_matrices, solve_relaxed_bound,
                               continuous_outer_interval,QuantizedLognormal)
from mot_finance.core import convex_order_diagnostics,solve_exact_bound
from mot_finance.week5 import forward_start_black_scholes_price

@pytest.mark.parametrize('n',[2,4,8,16,32,64])
def test_barycentres_have_exact_mean(n):
    q=lognormal_barycentric_bins(n,maturity=.5)
    assert abs(q.nodes@q.masses-1.)<2e-12
    assert np.all(np.diff(q.nodes)>0)
    assert 0.<q.l1_error<.15

@pytest.mark.parametrize('n',[4,8,16])
def test_l1_quantization_matches_independent_quadrature(n):
    q=lognormal_barycentric_bins(n,volatility=.23,maturity=.5)
    v=.23*np.sqrt(.5)
    edges=norm.ppf(np.linspace(0,1,n+1))
    numerical=0.
    for i in range(n):
        a,b=edges[i],edges[i+1]
        center=(np.log(q.nodes[i])+.5*v*v)/v
        fun=lambda z: abs(np.exp(v*z-.5*v*v)-q.nodes[i])*norm.pdf(z)
        lo,_=quad(fun,a,center,epsabs=1e-11)
        hi,_=quad(fun,center,b,epsabs=1e-11)
        numerical+=lo+hi
    assert abs(numerical-q.l1_error)<2e-9

@pytest.mark.parametrize('n',[4,8,16,32])
def test_martingale_budget_and_continuum_price(n):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    out=continuous_outer_interval(a,b,payoff_kind='forward_start',strike=1.)
    truth=forward_start_black_scholes_price(1.,.23,.5,1.)
    assert out['lower_outer']-1e-8<=truth<=out['upper_outer']+1e-8
    for side in ('lower','upper'):
        sol=out[side]
        assert sol['primal_dual_gap']>=-1e-9
        assert sol['primal_dual_gap']<1e-7
        assert sol['diagnostics']['l1_budget_excess']<1e-7
        assert sol['diagnostics']['row_inf']<1e-8
        assert sol['diagnostics']['col_inf']<1e-8
        assert sol['dual']['max_payoff_violation']<1e-10
        assert sol['dual']['max_slack_violation']<1e-10

@pytest.mark.parametrize('n',[4,8,16,32])
def test_one_atom_true_robust_price_bracket(n):
    a=QuantizedLognormal(np.array([1.]),np.array([1.]),0.,1.,1.)
    b=lognormal_barycentric_bins(n,maturity=1.)
    out=continuous_outer_interval(a,b)
    true=forward_start_black_scholes_price(1.,.23,1.,1.)
    assert out['lower_outer']-1e-9<=true<=out['upper_outer']+1e-9
    assert abs(out['relaxed_upper_primal']-out['relaxed_lower_primal'])<1e-9


def test_exact_mot_can_fail_where_relaxed_remains_feasible():
    src=lognormal_barycentric_bins(16,maturity=.5)
    dst=lognormal_barycentric_bins(4,maturity=.5)
    prob=outer_bound_problem(src,dst)
    assert not convex_order_diagnostics(prob)['passes']
    with pytest.raises(RuntimeError):solve_exact_bound(prob,'lower')
    out=continuous_outer_interval(src,dst)
    assert out['lower_outer']<=0<=out['upper_outer']


def test_relaxed_sparse_problem_dimensions():
    a=lognormal_barycentric_bins(4,maturity=.5)
    b=lognormal_barycentric_bins(7,maturity=1.)
    p=outer_bound_problem(a,b)
    ae,be,au=relaxed_martingale_matrices(p)
    assert ae.shape==(11,32)
    assert au.shape==(9,32)
    assert ae.format=='csr' and au.format=='csr'
    out=solve_relaxed_bound(p,b.l1_error,'lower')
    assert out['primal_dual_gap']<1e-7

@pytest.mark.parametrize('kind,strike',[('increment',.04),('forward_start',.8),('forward_start',1.15)])
def test_positive_strike_payoffs_are_enclosed(kind,strike):
    a=lognormal_barycentric_bins(8,maturity=.5)
    b=lognormal_barycentric_bins(8,maturity=1.)
    out=continuous_outer_interval(a,b,payoff_kind=kind,strike=strike)
    assert out['upper_outer']>=out['lower_outer']
    assert abs(out['payoff_error'] - ((1 if kind=='increment' else strike)*a.l1_error+b.l1_error))<1e-14
