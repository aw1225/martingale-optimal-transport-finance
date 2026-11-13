"""Exact conditional-expectation identities and finite MOT validation."""
from __future__ import annotations
import numpy as np
import pytest
from mot_finance.week6 import (
    conditional_lognormal_quantile_bins,
    quantized_gbm_mot,
    gbm_quantization_moment_summary,
)
from mot_finance.core import (
    convex_order_diagnostics, feasibility_diagnostics, solve_exact_bound,
)
from mot_finance.week4 import martingale_quadratic_value, dual_hedge_from_potentials
from mot_finance.entropic import solve_entropic_bound


@pytest.mark.parametrize('v',[0.05,0.16,0.45])
@pytest.mark.parametrize('n',[2,3,7,16,32])
def test_conditional_lognormal_quantizer_preserves_mean(n,v):
    nodes,weights=conditional_lognormal_quantile_bins(n,v)
    assert np.isclose(weights.sum(),1.,atol=1e-14)
    assert np.isclose(weights@nodes,1.,atol=2e-14)
    assert np.all(np.diff(nodes)>0)
    # Conditional means are an L2 projection, so Jensen implies
    # E[L_n^2] <= E[L^2] = exp(v^2).
    assert weights@(nodes**2) <= np.exp(v*v)+1e-12


@pytest.mark.parametrize('n1,n2',[(3,5),(4,4),(8,8),(11,7)])
@pytest.mark.parametrize('strike',[0.95,1.,1.1])
def test_projection_preserves_martingale_convex_order_and_payoff(n1,n2,strike):
    model=quantized_gbm_mot(n1,n2,volatility=.24,t1=.35,t2=1.1,
                            s0=1.15,strike_ratio=strike)
    p=model.problem
    d=feasibility_diagnostics(p,p.witness)
    assert d['row_residual_inf'] < 1e-13
    assert d['column_residual_inf'] < 1e-13
    assert d['martingale_conditional_residual_inf'] < 1e-12
    assert convex_order_diagnostics(p)['passes']
    assert np.isclose(p.mu@p.x,1.15,atol=1e-12)
    assert np.isclose(p.nu@p.y,1.15,atol=1e-12)
    assert p.payoff.size == p.witness.size
    assert model.model_price <= model.analytic_continuous_price + 1e-12
    assert abs(model.model_price-model.analytic_continuous_price) <= model.payoff_error_bound+1e-12
    # Corollary of orthogonality of conditional expectations.
    assert model.x_l2_error_bound>=0 and model.y_l2_error_bound>=0
    assert np.all(p.mu>0) and np.all(p.nu>0)


@pytest.mark.parametrize('n',[3,5,8])
def test_lp_encloses_discrete_witness_and_hedge_slack(n):
    m=quantized_gbm_mot(n)
    p=m.problem
    for side in ('lower','upper'):
        res=solve_exact_bound(p,side,highs_feasibility_tolerance=1e-10)
        if side=='lower':
            assert res['price'] <= m.model_price+1e-9
            computed=float(np.sum(p.witness*(p.payoff-res['hedge_payoff'])))
            assert np.isclose(computed,m.model_price-res['price'],atol=1e-8)
        else:
            assert m.model_price <= res['price']+1e-9
            computed=float(np.sum(p.witness*(res['hedge_payoff']-p.payoff)))
            assert np.isclose(computed,res['price']-m.model_price,atol=1e-8)
        assert res['hedge_slack_min'] > -1e-9
        assert res['primal_dual_gap']<1e-8


def test_quadratic_increment_identity_matches_gbm_projected_moments():
    m=quantized_gbm_mot(10)
    p=m.problem
    lhs=float(np.sum(p.witness*(p.y[None,:]-p.x[:,None])**2))
    rhs=float(p.nu@(p.y**2)-p.mu@(p.x**2))
    assert np.isclose(lhs,rhs,atol=1e-12)
    assert np.isclose(rhs,martingale_quadratic_value(p),atol=1e-12)


def test_dyadic_quantizations_are_nested_and_price_is_monotone():
    vals=[gbm_quantization_moment_summary(n) for n in (2,4,8,16,32,64,128,256)]
    prices=np.array([v['model_price'] for v in vals])
    assert np.min(np.diff(prices)) >= -1e-11
    assert prices[-1] < vals[-1]['continuous_price']+1e-11
    assert vals[-1]['continuous_price']-prices[-1] < 5e-5
    assert vals[-1]['y_w2_coupling_bound'] < vals[0]['y_w2_coupling_bound']


@pytest.mark.parametrize('n',[3,8,12])
def test_fast_summary_agrees_with_explicit_coupling(n):
    model=quantized_gbm_mot(n)
    fast=gbm_quantization_moment_summary(n)
    assert np.isclose(model.model_price, fast['model_price'],atol=5e-14)
    assert np.isclose(model.x_l2_error_bound,fast['x_w2_coupling_bound'],atol=2e-13)
    assert np.isclose(model.y_l2_error_bound,fast['y_w2_coupling_bound'],atol=2e-13)


def test_entropic_bounds_and_hypothesis_hedges():
    p=quantized_gbm_mot(4).problem
    for side in ('lower','upper'):
        lp=solve_exact_bound(p,side,highs_feasibility_tolerance=1e-10)
        sol=solve_entropic_bound(p,side,.01,method='newton_cg',maxiter=240,
                                gtol=1e-8,column_tol=1e-8,conditional_tol=5e-6)
        h=dual_hedge_from_potentials(p,side,sol['potentials'])
        assert sol['diagnostics']['column_residual_inf']<1e-8
        assert sol['diagnostics']['martingale_conditional_residual_inf']<5e-6
        assert h['hedge_slack_min']>=-1e-10
        if side=='lower':
            assert h['financial_price_bound'] <= lp['price']+1e-8
        else:
            assert h['financial_price_bound'] >= lp['price']-1e-8


def test_cash_increment_analytical_limit_and_jensen_dyadic():
    from mot_finance.week6 import (
        black_scholes_cash_increment_price,gbm_quantized_cash_increment_summary
    )
    from mot_finance.week5 import forward_start_black_scholes_price
    zero=black_scholes_cash_increment_price(cash_strike=0.)
    assert np.isclose(zero,forward_start_black_scholes_price(1.,.23,.5),atol=2e-12)
    vals=[gbm_quantized_cash_increment_summary(n) for n in (2,4,8,16,32,64,128,256)]
    errors=[v['nonnegative_error'] for v in vals]
    assert min(errors)>=-2e-12
    assert np.max(np.diff([v['model_price'] for v in vals]))>=0
    assert np.min(np.diff([v['model_price'] for v in vals]))>=-2e-12
    assert errors[-1]<1e-4


def test_cash_increment_finite_grid_LP_and_same_marginals():
    from mot_finance.core import DiscreteMOT
    from mot_finance.week6 import gbm_quantized_cash_increment_summary
    for n in (3,6,10):
        m=quantized_gbm_mot(n);p=m.problem
        payoff=np.maximum(p.y[None,:]-p.x[:,None]-.04,0.)
        cash=DiscreteMOT(p.x,p.y,p.mu,p.nu,payoff,p.witness)
        price=float(np.sum(p.witness*payoff))
        summary=gbm_quantized_cash_increment_summary(n)
        assert np.isclose(price,summary['model_price'],atol=1e-12)
        lo=solve_exact_bound(cash,'lower',highs_feasibility_tolerance=1e-10)
        hi=solve_exact_bound(cash,'upper',highs_feasibility_tolerance=1e-10)
        assert lo['price']-1e-9<=price<=hi['price']+1e-9
