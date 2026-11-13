"""Week 16: mathematical identities, algorithm equivalence, certified Bachelier.

Designed to detect failures in sparsification, Schur directions, certificates
and the exact-vs-relaxed formulation distinction.
"""
from __future__ import annotations
import json
from fractions import Fraction as F
import numpy as np
import pytest
from scipy.optimize import minimize
from mot_finance.core import (make_trinomial_example,make_strictly_feasible_example,
                              make_refined_martingale_example)
from mot_finance.tang_reference import TangRelaxedEntropyDual
from mot_finance.tang_algorithms import (_column_scale,_newton_arrow_direction,
    _sparse_hessian,solve_tang_alternating,solve_tang_sparse_newton)
from mot_finance.week14_exact import bachelier_certified_quantiles,HingePortfolio,certified_portfolio_problem
from mot_finance.week16_bachelier import (_normal_partial_first_moment,
    normal_bin_abs_errors,normal_bin_tangent,build_bachelier_lifted_lp)
from mot_finance.week13 import solve_cell_lp
from mot_finance.week13_exact import exact_cell_interval


@pytest.mark.parametrize('factory',[make_trinomial_example,make_strictly_feasible_example])
def test_full_sparse_hessian_is_exact_analytic_action(factory):
    p=factory();d=TangRelaxedEntropyDual(p,delta=.08,eta=5)
    z=np.linspace(-.07,.04,d.dimension);v=np.cos(np.arange(d.dimension)+.6)
    H,k=_sparse_hessian(d,z,1.)
    assert k==p.payoff.size
    np.testing.assert_allclose(H@v,-d.hessian_vector_product(z,v),rtol=1e-11,atol=5e-11)
    np.testing.assert_allclose(H.toarray(),H.toarray().T,atol=1e-13)


def test_block_arrow_direction_agrees_with_full_hessian_subsystem():
    d=TangRelaxedEntropyDual(make_trinomial_example(),delta=.09,eta=5.)
    z=np.linspace(-.03,.02,d.dimension)
    direction,slope=_newton_arrow_direction(d,z,ridge=1e-5)
    H,_=_sparse_hessian(d,z,1.)
    m,n=d.m,d.n
    inds=np.r_[np.arange(m),np.arange(m+n,3*m+n+1)]
    Hg=H.toarray()[np.ix_(inds,inds)] + np.eye(len(inds))*1e-5*d.eta
    gg=d.evaluate(z).gradient[inds]
    dense=np.linalg.solve(Hg,gg)
    np.testing.assert_allclose(direction[inds],dense,rtol=2e-9,atol=2e-9)
    assert slope>0


def test_sinkhorn_column_update_is_exact_and_raises_dual():
    d=TangRelaxedEntropyDual(make_trinomial_example(),delta=.08,eta=5.)
    z=np.linspace(-.02,.02,d.dimension)
    updated=_column_scale(d,z)
    np.testing.assert_allclose(d.evaluate(updated).P.sum(axis=0),d.problem.nu,
                               rtol=3e-14,atol=3e-14)
    assert d.evaluate(updated).value >= d.evaluate(z).value-1e-12


@pytest.mark.parametrize('factory',[make_trinomial_example,make_strictly_feasible_example])
def test_tang_alternating_matches_generic_optimal_dual(factory):
    p=factory();d=TangRelaxedEntropyDual(p,delta=.07,eta=10.)
    alt=solve_tang_alternating(d,max_outer=140,grad_tol=3e-7,phys_tol=3e-7)
    ref=minimize(lambda z:(-d.evaluate(z).value,-d.evaluate(z).gradient),
                 np.zeros(d.dimension),method='L-BFGS-B',jac=True,
                 options={'maxiter':2500,'ftol':1e-14,'gtol':1e-9})
    assert alt.status=='converged'
    assert alt.stationary_inf<3e-7
    assert alt.primal_eq_inf<3e-7
    assert abs(alt.dual_value-d.evaluate(ref.x).value)<1e-5
    assert alt.drift_budget_excess<1e-5


def test_sparse_newton_refinement_improves_suboptimal_warm_start():
    d=TangRelaxedEntropyDual(make_trinomial_example(),delta=.07,eta=15.)
    warm=solve_tang_alternating(d,max_outer=5,inner_steps=2)
    full=solve_tang_sparse_newton(d,z0=warm.z,rho=1.,max_steps=15,grad_tol=2e-7)
    assert full.status=='converged'
    assert full.stationary_inf < 2e-7
    assert full.dual_value>=warm.dual_value-1e-10


def test_sparse_hessian_keeps_fraction_and_has_finite_data():
    d=TangRelaxedEntropyDual(make_refined_martingale_example(9,13),delta=.07,eta=4.)
    z=np.zeros(d.dimension)
    H,k=_sparse_hessian(d,z,.2)
    assert k==int(np.ceil(.2*9*13))
    assert H.nnz>0
    assert np.all(np.isfinite(H.data))


@pytest.mark.parametrize('n',[4,8,12])
def test_normal_cell_error_budgets_and_capacity_tangents(n):
    b=bachelier_certified_quantiles(n,F(1,4))
    caps=normal_bin_abs_errors(b)
    assert len(caps)==n and sum(caps,F(0))<b.first_abs_upper+F(1,10**8)
    assert _normal_partial_first_moment(F(1),b.v)==(F(1),F(1))
    # Test numerical signs of every rational tangent at selected cell masses
    from scipy.stats import norm
    import math
    def I(p):
        return 0. if p==0 else 1. if p==1 else p-float(b.v)*norm.pdf(norm.ppf(p))
    for j in range(n):
        for side in ('lower','upper'):
            t=normal_bin_tangent(j,n,b.nodes[j],b.v,F(1,n),side)
            for alpha in np.linspace(0,1/n,17):
                L=j/n;R=(j+1)/n
                value=(float(b.nodes[j])*alpha-(I(L+alpha)-I(L)) if side=='upper'
                       else float(b.nodes[j])*alpha-(I(R)-I(R-alpha)))
                tangent=float(t.slope)*alpha+float(t.intercept)
                if side=='upper':assert value <= tangent+2e-10
                else:assert value >= tangent-2e-10


def test_verified_normal_cellwise_is_valid_and_no_wider_than_lifted():
    n=4;e=bachelier_certified_quantiles(n,F(1,8))
    l=bachelier_certified_quantiles(n,F(1,4))
    market=certified_portfolio_problem(e,l,HingePortfolio((F(1,25),),(F(1),)))
    lifted=build_bachelier_lifted_lp(market,e,l,cellwise=False)
    cell=build_bachelier_lifted_lp(market,e,l,cellwise=True)
    a=[solve_cell_lp(lifted,side) for side in ('lower','upper')]
    b=[solve_cell_lp(cell,side) for side in ('lower','upper')]
    la=exact_cell_interval(lifted,a[0]['certificate'],a[1]['certificate'])
    lb=exact_cell_interval(cell,b[0]['certificate'],b[1]['certificate'])
    assert lb[0]>=la[0]-F(1,10**7)
    assert lb[1]<=la[1]+F(1,10**7)


def test_verified_manifest_rejects_mutated_dual_and_code_hash(tmp_path):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/verify_week16_certificates.py'
    sp=importlib.util.spec_from_file_location('week16_verifier',path)
    v=importlib.util.module_from_spec(sp);sp.loader.exec_module(v)
    source=Path(__file__).resolve().parents[1]/'results/week16_normal_cellwise_certificates.json'
    doc=json.loads(source.read_text())
    assert len(v.verify(source))>=4
    doc['certificates'][0]['lower']['D']='999'
    dest=tmp_path/'broken.json';dest.write_text(json.dumps(doc))
    with pytest.raises(ArithmeticError):v.verify(dest)
    doc=json.loads(source.read_text());doc['source_sha256']['week16_bachelier.py']='0'*64
    dest.write_text(json.dumps(doc))
    with pytest.raises(ArithmeticError):v.verify(dest)
