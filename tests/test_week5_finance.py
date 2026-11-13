"""Independent financial-model sanity checks for Week 5."""
import numpy as np
import pytest
from scipy.stats import norm

from mot_finance.core import solve_exact_bound, convex_order_diagnostics, feasibility_diagnostics
from mot_finance.week5 import (
    crr_two_maturity_benchmark, forward_start_black_scholes_price,
    heston_scenario_benchmark, variance_given_x,
)


@pytest.mark.parametrize('n', [1,2,3,4,6,8,12])
def test_crr_joint_witness_is_exact_martingale(n):
    bench = crr_two_maturity_benchmark(n,n)
    p=bench.problem
    assert convex_order_diagnostics(p)['passes']
    assert abs(p.mu @ p.x - 1) < 1e-12
    assert abs(p.nu @ p.y - 1) < 1e-12
    assert feasibility_diagnostics(p,p.witness)['martingale_conditional_residual_inf'] < 1e-12
    assert np.isclose(bench.model_price, np.sum(p.witness*p.payoff),atol=1e-14)
    assert np.allclose(variance_given_x(p,p.witness),bench.model_conditional_variance,atol=1e-12)


@pytest.mark.parametrize('k',[.85,1.0,1.12])
def test_black_scholes_closed_form_is_forward_start_identity(k):
    sigma=.23; tau=.5; s0=1.3
    a=sigma*np.sqrt(tau)
    d1=(-np.log(k)+.5*a*a)/a
    expected=s0*(norm.cdf(d1)-k*norm.cdf(d1-a))
    assert abs(forward_start_black_scholes_price(s0,sigma,tau,k)-expected)<1e-14
    assert forward_start_black_scholes_price(s0,0,tau,k)==pytest.approx(s0*max(1-k,0))


@pytest.mark.parametrize('n',[2,4,8])
@pytest.mark.parametrize('k',[1.,1.1])
def test_model_specific_payoff_inside_its_own_finite_grid_bounds(n,k):
    bench=crr_two_maturity_benchmark(n,n,strike_ratio=k)
    lower=solve_exact_bound(bench.problem,'lower')
    upper=solve_exact_bound(bench.problem,'upper')
    assert lower['price']-1e-10 <= bench.model_price <= upper['price']+1e-10
    pi=bench.problem.witness
    assert np.min(lower['hedge_slack_min']) >= -1e-9
    assert np.min(upper['hedge_slack_min']) >= -1e-9
    assert np.sum(pi*(bench.problem.payoff-lower['hedge_payoff']))==pytest.approx(bench.model_price-lower['dual_price'],abs=1e-10)
    assert np.sum(pi*(upper['hedge_payoff']-bench.problem.payoff))==pytest.approx(upper['dual_price']-bench.model_price,abs=1e-10)


@pytest.mark.parametrize('rho',[-.6,-.3,0.,.3,.6])
def test_heston_approximation_is_martingale_and_respects_bounds(rho):
    bench=heston_scenario_benchmark(rho=rho)
    p=bench.problem
    assert np.min(p.x)>0 and np.min(p.y)>0
    assert convex_order_diagnostics(p)['passes']
    assert feasibility_diagnostics(p,p.witness)['martingale_conditional_residual_inf'] < 1e-10
    assert abs(float(p.mu@p.x)-1.) <1e-12
    assert np.allclose(variance_given_x(p,p.witness),bench.model_conditional_variance,atol=1e-12)
    lo,hi=[solve_exact_bound(p,s)['price'] for s in ('lower','upper')]
    assert lo-1e-10 <=bench.model_price <=hi+1e-10


def test_heston_hidden_state_duplicates_not_counted_as_different_stock_levels():
    b=heston_scenario_benchmark(rho=0)
    assert len(np.unique(np.round(b.problem.x,12)))==len(b.problem.x)
    assert len(b.problem.x)==2


def test_lattice_and_continuous_bs_have_different_marginals():
    # The continuous BS price can be OUTSIDE the discrete bound interval.
    # This must not be misreported as a violation of model independence.
    b=crr_two_maturity_benchmark(2,2)
    upper=solve_exact_bound(b.problem,'upper')['price']
    analytic=forward_start_black_scholes_price(1,.23,.5)
    assert analytic>upper


@pytest.mark.parametrize('bad',[-.01,0])
def test_bad_black_scholes_volatility_rejected(bad):
    if bad==0:
        assert forward_start_black_scholes_price(1,0,.5)==pytest.approx(0)
    else:
        with pytest.raises(ValueError):forward_start_black_scholes_price(1,bad,.5)


def test_highs_tight_tolerance_for_rare_crr_tail_bins():
    # At n=16 the smallest final atom has mass ~1e-10, so default LP
    # feasibility tolerances can misclassify a genuinely feasible instance.
    p=crr_two_maturity_benchmark(16,16).problem
    assert np.min(p.nu)<1e-9
    for side in ('lower','upper'):
        r=solve_exact_bound(p,side,highs_feasibility_tolerance=1e-10)
        assert r['primal_dual_gap']<1e-9
        assert r['hedge_slack_min']>=-1e-9
        assert r['diagnostics']['martingale_conditional_residual_inf']<1e-9
        assert r['diagnostics']['column_residual_inf']<1e-9


def test_known_crr_variance_matches_binomial_moment_formula():
    n=8; sigma=.23;dt=1./(2*n)
    b=crr_two_maturity_benchmark(n,n,volatility=sigma)
    u=np.exp(sigma*np.sqrt(dt)); d=1./u
    prob=(1-d)/(u-d)
    factor=(prob*u*u+(1-prob)*d*d)**n-1
    assert np.allclose(b.model_conditional_variance,b.problem.x**2*factor,rtol=1e-11,atol=1e-12)


def test_aggregate_quadratic_variation_is_marginally_identified():
    b=crr_two_maturity_benchmark(6,6)
    p=b.problem
    expected=np.dot(p.nu,p.y**2)-np.dot(p.mu,p.x**2)
    assert np.dot(p.mu,variance_given_x(p,p.witness))==pytest.approx(expected,abs=1e-12)
    for side in ('lower','upper'):
        q=solve_exact_bound(p,side)['pi']
        assert np.dot(p.mu,variance_given_x(p,q))==pytest.approx(expected,abs=1e-10)
