"""Week 4: independent finite-grid MOT hedging diagnostics and bias analysis.

All claims refer to a *finite* martingale transport polytope. The formulas
below are algebraic in exact arithmetic; floating point checks and HiGHS
solutions are numerical, not interval-arithmetic certified enclosures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from .core import DiscreteMOT
from .entropic import kl_from_product_marginals

PAYOFF_NAMES = (
    'increment_call', 'leveraged_forward_call', 'upside_squared',
    'quadratic_variation',
)


def make_payoff(problem: DiscreteMOT, kind: str) -> DiscreteMOT:
    """Assign a payoff without changing supports, marginals or witness."""
    if kind not in PAYOFF_NAMES:
        raise ValueError(f'kind must be one of {PAYOFF_NAMES}')
    x, y = problem.x[:, None], problem.y[None, :]
    if kind == 'increment_call':
        payoff = np.maximum(y-x, 0.0)
    elif kind == 'leveraged_forward_call':
        payoff = np.maximum(y-1.10*x, 0.0)
    elif kind == 'upside_squared':
        payoff = np.maximum(y-x, 0.0)**2
    else:
        payoff = (y-x)**2
    return DiscreteMOT(problem.x, problem.y, problem.mu, problem.nu,
                       payoff, problem.witness)


def entropy(mass: np.ndarray) -> float:
    mass = np.asarray(mass)
    if np.any(mass <= 0):
        raise ValueError('positive marginal masses required')
    return float(-np.dot(mass, np.log(mass)))


def martingale_quadratic_value(problem: DiscreteMOT) -> float:
    """E[(Y-X)^2]=E[Y^2]-E[X^2] for ANY martingale coupling."""
    return float(np.dot(problem.nu, problem.y**2)
                 - np.dot(problem.mu, problem.x**2))


def dual_hedge_from_potentials(
    problem: DiscreteMOT,
    side: Literal['lower', 'upper'],
    potentials: np.ndarray,
) -> dict:
    """Feasible *unregularised* semi-static hedge from arbitrary dual potentials.

    For signed cost c=s*Phi, take g_0=h_0=0 and
      a_i=min_j[c_ij-g_j-h_i(y_j-x_i)].
    Then a_i+g_j+h_i*delta_ij <= c_ij for every i,j. This is a
    FINITE-GRID LP dual subhedge of c; flip signs for upper pricing.

    It requires no feasible entropic primal coupling and is therefore a
    useful numerical cross-check on Newton's result. The upper bound from
    a *feasible primal coupling* remains a separate construction.
    """
    if side not in ('lower', 'upper'):
        raise ValueError('invalid side')
    nx, ny = problem.payoff.shape
    z = np.asarray(potentials, dtype=float)
    if z.shape != (nx+ny-2,) or not np.all(np.isfinite(z)):
        raise ValueError('invalid dual potential vector')
    sign = 1.0 if side == 'lower' else -1.0
    g = np.r_[0.0, z[:ny-1]]
    h = np.r_[0.0, z[ny-1:]]
    delta = problem.y[None,:] - problem.x[:,None]
    c = sign * problem.payoff
    a = np.min(c-g[None,:]-h[:,None]*delta, axis=1)
    signed_hedge = a[:,None]+g[None,:]+h[:,None]*delta
    slack = c-signed_hedge
    signed_price = float(problem.mu@a+problem.nu@g)
    # for upper (sign=-1), flip to get a superhedge of Phi
    financial_price = sign*signed_price
    return {
        'signed_cost_dual_lower_bound': signed_price,
        'financial_price_bound': financial_price,
        'hedge_early': sign*a,
        'hedge_late': sign*g,
        'hedge_stock_units': sign*h,
        'hedge_slack_min': float(slack.min()),
        'hedge_slack_max': float(slack.max()),
        'side': side,
    }


def entropy_bias_bounds(problem: DiscreteMOT, epsilon: float,
                        lp_optimal_coupling: np.ndarray | None = None) -> dict:
    """Finite-grid bound on *expected payoff* bias under exact entropic optimum.

    If pi0 is a non-entropic optimum and pie an exact entropic optimum,
    0 <= s(<Phi,pie>-<Phi,pi0>)
       <= eps*(KL(pi0||mu*nu)-KL(pie||mu*nu))
       <= eps*KL(pi0||mu*nu)
       <= eps*min(H(mu),H(nu)).

    The last inequality holds for ALL finite joint laws with the two
    marginals since KL(pi||mu nu)=I(X;Y) <= min(H(X),H(Y)).
    The result does *not* automatically cover an infeasible approximate
    coupling returned by an unconverged numerical optimisation.
    """
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError('epsilon must be strictly positive')
    universal = epsilon * min(entropy(problem.mu), entropy(problem.nu))
    tighter = None
    if lp_optimal_coupling is not None:
        tighter = epsilon * kl_from_product_marginals(problem, lp_optimal_coupling)
    return {
        'universal_bias_bound': float(universal),
        'lp_specific_bias_bound': None if tighter is None else float(tighter),
        'entropy_mu': entropy(problem.mu),
        'entropy_nu': entropy(problem.nu),
    }


def physical_constraints_met(r: dict, *, grad_tol=1e-8,
                             col_tol=1e-8, cond_tol=5e-6) -> bool:
    d = r['diagnostics']
    return bool(r['dual_gradient_inf'] <= grad_tol and
                d['column_residual_inf'] <= col_tol and
                d['martingale_conditional_residual_inf'] <= cond_tol)
