import numpy as np
import pytest
from mot_finance import (
    make_trinomial_example, convex_order_diagnostics,
    feasibility_diagnostics, solve_exact_bound, solve_entropic_bound,
)


def test_witness_exactly_martingale():
    p = make_trinomial_example()
    d = feasibility_diagnostics(p, p.witness)
    assert d["row_residual_inf"] < 1e-14
    assert d["column_residual_inf"] < 1e-14
    assert d["martingale_conditional_residual_inf"] < 1e-14
    assert convex_order_diagnostics(p)["passes"]


def test_lp_bounds_contain_reference_coupling():
    p = make_trinomial_example()
    lo = solve_exact_bound(p, "lower")
    hi = solve_exact_bound(p, "upper")
    price = feasibility_diagnostics(p, p.witness)["price"]
    assert lo["price"] <= price + 1e-11
    assert hi["price"] >= price - 1e-11
    assert hi["price"] - lo["price"] > 1e-3


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_entropic_solver_exact_linear_constraints_and_inside_lp_bounds(side):
    p = make_trinomial_example()
    lo = solve_exact_bound(p, "lower")["price"]
    hi = solve_exact_bound(p, "upper")["price"]
    r = solve_entropic_bound(p, side, 0.01)
    d = r["diagnostics"]
    assert d["row_residual_inf"] < 1e-10
    assert d["column_residual_inf"] < 2e-7
    assert d["martingale_conditional_residual_inf"] < 2e-7
    assert lo - 1e-8 <= r["price"] <= hi + 1e-8


def test_convex_order_failure():
    from mot_finance.core import DiscreteMOT
    x = np.array([0., 2.])
    y = np.array([1.])
    p = DiscreteMOT(x, y, np.array([.5, .5]), np.array([1.]),
                    np.zeros((2,1)))
    assert not convex_order_diagnostics(p)["passes"]
    with pytest.raises(RuntimeError, match="infeasible"):
        solve_exact_bound(p, "lower")


def test_only_terminal_payoff_is_marginal_determined():
    p = make_trinomial_example()
    from mot_finance.core import DiscreteMOT
    fixed_payoff = np.tile(np.maximum(p.y-1, 0), (len(p.x),1))
    q = DiscreteMOT(p.x, p.y, p.mu, p.nu, fixed_payoff)
    lo = solve_exact_bound(q, "lower")["price"]
    hi = solve_exact_bound(q, "upper")["price"]
    assert abs(lo-hi) < 1e-10


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_lp_dual_has_exact_semi_static_hedge_certificate(side):
    p = make_trinomial_example()
    r = solve_exact_bound(p, side)
    assert r["primal_dual_gap"] < 1e-10
    assert r["hedge_slack_min"] >= -1e-10
    a = r["hedge_early"][:, None]
    b = r["hedge_late"][None, :]
    h = r["hedge_stock_units"][:, None]
    reconstructed = a + b + h*(p.y[None,:]-p.x[:,None])
    assert np.max(np.abs(reconstructed-r["hedge_payoff"])) < 1e-12
