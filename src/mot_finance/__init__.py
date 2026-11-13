"""Discrete martingale optimal transport research toolkit."""

from .core import (DiscreteMOT, make_trinomial_example, make_strictly_feasible_example, make_refined_martingale_example, solve_exact_bound,
                   solve_entropic_bound, feasibility_diagnostics,
                   convex_order_diagnostics)

__all__ = ["DiscreteMOT", "make_trinomial_example", "make_strictly_feasible_example", "make_refined_martingale_example", "solve_exact_bound",
           "solve_entropic_bound", "feasibility_diagnostics",
           "convex_order_diagnostics"]

from .entropic import RowNormalisedMartingaleDual, project_coupling_to_feasible
__all__ += ["RowNormalisedMartingaleDual", "project_coupling_to_feasible"]

from .week4 import (make_payoff, PAYOFF_NAMES, dual_hedge_from_potentials,
                    entropy_bias_bounds, martingale_quadratic_value)
__all__ += ['make_payoff', 'PAYOFF_NAMES', 'dual_hedge_from_potentials',
            'entropy_bias_bounds', 'martingale_quadratic_value']
