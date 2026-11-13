"""Independent numerical checks for the row-normalised entropic dual."""

import numpy as np
import pytest

from mot_finance import (
    RowNormalisedMartingaleDual, make_trinomial_example,
    solve_entropic_bound, solve_exact_bound,
    project_coupling_to_feasible,
)
from mot_finance.core import constraint_matrix


def central_jacobian(func, point, step):
    """Independent centered finite differences, without internal SciPy APIs."""
    out = []
    for k in range(len(point)):
        shift = np.zeros_like(point)
        shift[k] = step
        out.append((np.atleast_1d(func(point + shift)) -
                    np.atleast_1d(func(point - shift))) / (2 * step))
    return np.column_stack(out)


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("eps", [0.06, 0.015])
def test_analytic_gradient_against_independent_central_differences(side, eps):
    p = make_trinomial_example(0.95)
    dual = RowNormalisedMartingaleDual(p, side, eps)
    z = np.array([.006, -.011, .017, -.009, .004, -.008])
    exact = dual.evaluate(z)
    approximate = central_jacobian(
        lambda zz: dual.evaluate(zz).value, z, step=1e-6,
    ).reshape(-1)
    np.testing.assert_allclose(exact.gradient, approximate, atol=2e-9, rtol=3e-7)


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("eps", [0.06, 0.015])
def test_analytic_hessian_against_jacobian_of_gradient(side, eps):
    p = make_trinomial_example(0.95)
    dual = RowNormalisedMartingaleDual(p, side, eps)
    z = np.array([.006, -.011, .017, -.009, .004, -.008])
    exact = dual.evaluate(z, with_hessian=True)
    approximate = central_jacobian(
        lambda zz: dual.evaluate(zz).gradient, z, step=5e-7,
    )
    np.testing.assert_allclose(exact.hessian, approximate, atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(exact.hessian, exact.hessian.T, atol=1e-14)
    assert np.linalg.eigvalsh(exact.hessian).min() > -1e-10


@pytest.mark.parametrize("eps", [0.06, 0.03, 0.015, 0.003])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_damped_newton_matches_lp_and_lbfgs_with_feasible_correction(eps, side):
    p = make_trinomial_example()
    exact = solve_exact_bound(p, side)
    newton = solve_entropic_bound(
        p, side, eps, method="newton", maxiter=250,
        gtol=1e-10, certify_feasible=True,
    )
    lbfgs = solve_entropic_bound(
        p, side, eps, method="lbfgs", maxiter=1000, gtol=1e-11,
    )
    assert newton["success"], newton["message"]
    assert newton["dual_gradient_inf"] < 1e-10
    assert newton["diagnostics"]["column_residual_inf"] < 2e-10
    assert newton["diagnostics"]["martingale_conditional_residual_inf"] < 5e-10
    assert newton["feasible_projection_diagnostics"]["negative_mass_min"] >= 0
    assert newton["feasible_projection_diagnostics"]["column_residual_inf"] < 1e-10
    assert newton["feasible_projection_diagnostics"]["martingale_conditional_residual_inf"] < 1e-10
    assert -5e-11 <= newton["certified_regularized_gap"] < 1e-8
    assert abs(newton["price"] - lbfgs["price"]) < 1e-6
    if side == "lower":
        assert newton["price"] + 1e-8 >= exact["price"]
    else:
        assert newton["price"] - 1e-8 <= exact["price"]


def test_row_normalisation_and_dual_gradient_constraints_independently():
    p = make_trinomial_example()
    dual = RowNormalisedMartingaleDual(p, "lower", 0.02)
    z = np.array([.01, -.02, .005, -.007, .006, -.009])
    evaluation = dual.evaluate(z)
    coupling = evaluation.coupling
    np.testing.assert_allclose(coupling.sum(axis=1), p.mu, atol=1e-14)
    column_defect = coupling.sum(axis=0) - p.nu
    mart_defect = np.sum(coupling * (p.y[None, :] - p.x[:, None]), axis=1)
    np.testing.assert_allclose(evaluation.gradient, np.r_[column_defect[1:], mart_defect[1:]])


def test_gauge_fixing_dimension_matches_constraint_rank():
    p = make_trinomial_example()
    A, _ = constraint_matrix(p)
    dual = RowNormalisedMartingaleDual(p, "lower", 0.025)
    # There are two redundant rows in [row sums; column sums; mart moments].
    assert np.linalg.matrix_rank(A) == A.shape[0] - 2
    assert dual.dimension == A.shape[0] - len(p.x) - 2


def test_infeasible_candidate_can_be_repaired_and_repair_is_reported():
    p = make_trinomial_example()
    candidate = np.outer(p.mu, p.nu)
    assert abs(np.sum(candidate * (p.y[None, :] - p.x[:, None]))) < 1e-13
    repaired = project_coupling_to_feasible(p, candidate)
    assert repaired["l1_correction"] > 0
    assert repaired["diagnostics"]["negative_mass_min"] >= -1e-10
    assert repaired["diagnostics"]["row_residual_inf"] < 1e-9
    assert repaired["diagnostics"]["column_residual_inf"] < 1e-9
    assert repaired["diagnostics"]["martingale_conditional_residual_inf"] < 1e-8


def test_input_validation_for_dual_and_newton():
    p = make_trinomial_example()
    with pytest.raises(ValueError, match="epsilon"):
        RowNormalisedMartingaleDual(p, "lower", 0)
    with pytest.raises(ValueError, match="potentials"):
        RowNormalisedMartingaleDual(p, "upper", .02).evaluate(np.zeros(2))
    with pytest.raises(ValueError, match="method"):
        solve_entropic_bound(p, "lower", .02, method="mystery")


def test_zero_potentials_can_have_zero_raw_identity_gap_but_violated_constraints():
    """Demonstrates why the raw Gibbs identity cannot certify optimality."""
    from mot_finance.entropic import kl_from_product_marginals
    p = make_trinomial_example()
    eps = .02
    dual = RowNormalisedMartingaleDual(p, "lower", eps)
    ev = dual.evaluate(np.zeros(dual.dimension))
    raw = float(np.sum(p.payoff * ev.coupling) +
                eps * kl_from_product_marginals(p, ev.coupling) + ev.value)
    assert abs(raw) < 1e-13
    assert np.linalg.norm(ev.gradient, np.inf) > 1e-3


def test_strictly_interior_witness_and_newton_feasibility():
    from mot_finance import make_strictly_feasible_example, convex_order_diagnostics
    from mot_finance import feasibility_diagnostics
    p = make_strictly_feasible_example()
    assert np.min(p.witness) > 0
    assert convex_order_diagnostics(p)["passes"]
    assert feasibility_diagnostics(p, p.witness)["martingale_conditional_residual_inf"] < 1e-12
    r = solve_entropic_bound(p, "upper", .015, method="newton", maxiter=200)
    assert r["success"]
    assert r["dual_gradient_inf"] < 1e-10
