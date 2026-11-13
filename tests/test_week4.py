"""Week 4 independent dual hedge, convex-order and bias tests."""
import numpy as np
import pytest
from mot_finance import (make_refined_martingale_example, make_trinomial_example,
                         solve_exact_bound, solve_entropic_bound, feasibility_diagnostics)
from mot_finance.week4 import (make_payoff, PAYOFF_NAMES,
     dual_hedge_from_potentials, entropy_bias_bounds, martingale_quadratic_value)


@pytest.mark.parametrize('kind', PAYOFF_NAMES)
@pytest.mark.parametrize('side', ['lower','upper'])
def test_potential_hedge_is_pathwise_admissible_and_bounds_lp(kind,side):
    p = make_payoff(make_refined_martingale_example(9,13),kind)
    lp = solve_exact_bound(p,side)
    dual = solve_entropic_bound(p,side,.01,method='newton_cg',maxiter=160,
                                gtol=1e-9,column_tol=1e-9,conditional_tol=1e-7)
    assert dual['success'], dual['message']
    hd = dual_hedge_from_potentials(p,side,dual['potentials'])
    assert hd['hedge_slack_min'] >= -1e-12
    if side=='lower':
        assert hd['financial_price_bound'] <= lp['price'] + 1e-11
    else:
        assert hd['financial_price_bound'] >= lp['price'] - 1e-11
    assert hd['hedge_slack_min'] <= 1e-12


@pytest.mark.parametrize('side', ['lower','upper'])
def test_weak_duality_for_arbitrary_potentials(side):
    p=make_trinomial_example()
    rng=np.random.default_rng(448)
    z=rng.standard_normal(len(p.x)+len(p.y)-2)*.17
    h=dual_hedge_from_potentials(p,side,z)
    objective=float(np.sum(p.witness*p.payoff))
    if side=='lower':
        assert h['financial_price_bound'] <= objective+1e-12
    else:
        assert h['financial_price_bound'] >= objective-1e-12


@pytest.mark.parametrize('nx,ny', [(5,7),(9,13),(17,25)])
def test_quadratic_variation_is_marginal_determined(nx,ny):
    p=make_payoff(make_refined_martingale_example(nx,ny),'quadratic_variation')
    expected=martingale_quadratic_value(p)
    assert abs(float(np.sum(p.witness*p.payoff))-expected)<1e-12
    for side in ('lower','upper'):
        lp=solve_exact_bound(p,side)
        assert abs(lp['price']-expected)<2e-8
    assert abs(solve_exact_bound(p,'upper')['price']-
               solve_exact_bound(p,'lower')['price']) < 2e-8


@pytest.mark.parametrize('kind', ['increment_call','upside_squared'])
@pytest.mark.parametrize('side', ['lower','upper'])
def test_entropy_bias_inequalities_on_solved_couplings(kind,side):
    p=make_payoff(make_refined_martingale_example(9,13),kind)
    lp=solve_exact_bound(p,side)
    sign=1.0 if side=='lower' else -1.0
    for eps in (.03,.01,.003):
        reg=solve_entropic_bound(p,side,eps,method='newton_cg',maxiter=180,
                                gtol=1e-10,column_tol=1e-10,conditional_tol=1e-8)
        assert reg['success'],reg['message']
        b=entropy_bias_bounds(p,eps,lp['pi'])
        obs=sign*(reg['price']-lp['price'])
        # Approximate Gibbs coupling has tiny but nonzero physical defects.
        # Tolerances below explicitly cover the measured numerical error.
        assert obs>=-2e-7
        assert obs<=b['lp_specific_bias_bound']+2e-7
        assert b['lp_specific_bias_bound']<=b['universal_bias_bound']+1e-13


def test_entropy_bias_uses_exactly_feasible_marginal_distribution():
    p=make_payoff(make_refined_martingale_example(5,7),'increment_call')
    lp=solve_exact_bound(p,'lower')
    b=entropy_bias_bounds(p,.01,lp['pi'])
    assert b['universal_bias_bound']>0
    assert 0<=b['lp_specific_bias_bound']<=b['universal_bias_bound']

@pytest.mark.parametrize('nx,ny',[(5,7),(17,25),(65,97)])
def test_entropy_calibrated_epsilon_has_grid_budget(nx,ny):
    from mot_finance.week4 import entropy
    p=make_refined_martingale_example(nx,ny)
    dx=float(np.diff(p.x).mean())
    cap=min(entropy(p.mu),entropy(p.nu))
    epsilon=.12*dx/cap
    b=entropy_bias_bounds(p,epsilon)
    np.testing.assert_allclose(b['universal_bias_bound'],.12*dx,rtol=1e-13)


@pytest.mark.parametrize('kind', PAYOFF_NAMES)
def test_dual_hedges_enclose_every_feasible_martingale_price(kind):
    p=make_payoff(make_trinomial_example(),kind)
    rng=np.random.default_rng(2026)
    z=rng.normal(0,.02,len(p.x)+len(p.y)-2)
    lower=dual_hedge_from_potentials(p,'lower',z)['financial_price_bound']
    upper=dual_hedge_from_potentials(p,'upper',z)['financial_price_bound']
    lp_l=solve_exact_bound(p,'lower')['price']
    lp_u=solve_exact_bound(p,'upper')['price']
    assert lower<=lp_l+1e-12
    assert upper>=lp_u-1e-12


def test_physical_constraint_gate_rejects_unconverged_solution():
    from mot_finance.week4 import physical_constraints_met
    p=make_trinomial_example()
    r=solve_entropic_bound(p,'lower',.02,method='newton_cg',maxiter=0)
    assert not physical_constraints_met(r,grad_tol=1e-9,
                                        col_tol=1e-9,cond_tol=1e-9)
