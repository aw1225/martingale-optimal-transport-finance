"""Week 3 tests: exact HVPs, martingale-consistent grids, Krylov solver."""
import numpy as np
import pytest

from mot_finance import (
    make_trinomial_example, make_refined_martingale_example,
    solve_entropic_bound, convex_order_diagnostics,
    feasibility_diagnostics,
)
from mot_finance.entropic import RowNormalisedMartingaleDual


@pytest.mark.parametrize("nx,ny", [(3, 5), (5, 7), (9, 13), (17, 25)])
@pytest.mark.parametrize("eps", [0.06, 0.01])
def test_matrix_free_hessian_product_matches_dense(nx, ny, eps):
    p = make_refined_martingale_example(nx, ny)
    dual = RowNormalisedMartingaleDual(p, "lower", eps)
    rng = np.random.default_rng(nx * 3 + ny)
    z = rng.standard_normal(dual.dimension) * 0.002
    v = rng.standard_normal(dual.dimension)
    ev = dual.evaluate(z, with_hessian=True)
    hv = dual.hessian_vector_product(z, v, coupling=ev.coupling)
    np.testing.assert_allclose(hv, ev.hessian @ v, rtol=2e-11, atol=4e-13)
    np.testing.assert_allclose(dual.hessian_diagonal(z, coupling=ev.coupling),
                               np.diag(ev.hessian), rtol=2e-11, atol=4e-13)
    assert v @ hv >= -1e-12


@pytest.mark.parametrize("nx,ny", [(5,7), (9,13), (17,25), (33,49)])
def test_refined_grids_remain_martingale_feasible(nx,ny):
    p = make_refined_martingale_example(nx,ny)
    assert convex_order_diagnostics(p)["passes"]
    assert p.witness.min() > 0
    diag = feasibility_diagnostics(p, p.witness)
    assert diag["row_residual_inf"] < 1e-13
    assert diag["column_residual_inf"] < 1e-13
    assert diag["martingale_conditional_residual_inf"] < 3e-12
    assert abs(p.mu @ p.x - p.nu @ p.y) < 1e-12


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("eps", [.03,.015,.0075])
def test_newton_cg_agrees_with_dense_newton_on_small_case(side,eps):
    p = make_trinomial_example()
    krylov = solve_entropic_bound(p,side,eps,method="newton_cg",
                                 maxiter=250,gtol=1e-9,certify_feasible=True)
    dense = solve_entropic_bound(p,side,eps,method="newton",
                                maxiter=250,gtol=1e-9)
    assert krylov["success"], krylov["message"]
    assert krylov["hessian_vector_products"] > 0
    assert krylov["cg_iterations"] > 0
    assert krylov["hessian_evaluations"] == 0
    assert krylov["dual_gradient_inf"] <= 1e-9
    assert abs(krylov["price"]-dense["price"]) <= 2e-7
    assert -1e-10 <= krylov["certified_regularized_gap"] <= 1e-8


@pytest.mark.parametrize("eps", [.03,.015,.0075])
def test_medium_grid_solver_without_dense_hessian(eps):
    p = make_refined_martingale_example(17,25)
    r = solve_entropic_bound(p,"lower",eps,method="newton_cg",
                             maxiter=150,gtol=1e-8)
    assert r["success"]
    assert r["dual_gradient_inf"] <= 1e-8
    assert r["diagnostics"]["column_residual_inf"] < 2e-8
    assert r["diagnostics"]["martingale_conditional_residual_inf"] < 5e-6


def test_matrix_free_hvp_still_works_at_small_epsilon():
    p = make_refined_martingale_example(9,13)
    dual = RowNormalisedMartingaleDual(p, "upper", .003)
    z = np.linspace(-.005,.008,dual.dimension)
    v = np.linspace(-1,1,dual.dimension)
    ev = dual.evaluate(z,with_hessian=True)
    np.testing.assert_allclose(dual.hessian_vector_product(z,v),ev.hessian@v,
                               rtol=2e-10,atol=1e-12)


def test_newton_krylov_enforces_physical_constraints_on_large_grid():
    p=make_refined_martingale_example(65,97)
    r=solve_entropic_bound(
        p,"lower",.03,method="newton_cg",maxiter=100,
        gtol=1e-8,column_tol=1e-8,conditional_tol=5e-6,
    )
    assert r["success"]
    assert r["diagnostics"]["column_residual_inf"]<=1e-8
    assert r["diagnostics"]["martingale_conditional_residual_inf"]<=5e-6


def test_krylov_zero_iteration_does_not_falsely_claim_convergence():
    p=make_refined_martingale_example(9,13)
    r=solve_entropic_bound(
        p,"lower",.03,method="newton_cg",maxiter=0,
        gtol=1e-10,column_tol=1e-10,conditional_tol=1e-10,
    )
    assert not r["success"]
    assert r["iterations"]==0
    assert r["dual_gradient_inf"]>1e-10
