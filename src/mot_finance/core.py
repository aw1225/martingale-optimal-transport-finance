"""A small, auditable reference implementation of two-marginal MOT.

All prices are in discounted/forward-normalized units; the state-price process
is assumed to be a martingale under the risk-neutral measure. The reference
R=mu tensor nu is strictly positive in the example.

References: Beiglbock, Henry-Labordere & Penkner (2013); Guo & Obloj (2019/20);
Chen, Conforti, Ren & Wang (2024); Engstrom, Kallblad & Karlsson (2025).
"""

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.optimize import linprog, brentq
from scipy.special import logsumexp


@dataclass(frozen=True)
class DiscreteMOT:
    x: np.ndarray
    y: np.ndarray
    mu: np.ndarray
    nu: np.ndarray
    payoff: np.ndarray
    witness: np.ndarray | None = None

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        y = np.asarray(self.y, dtype=float)
        mu = np.asarray(self.mu, dtype=float)
        nu = np.asarray(self.nu, dtype=float)
        payoff = np.asarray(self.payoff, dtype=float)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("Supports must be one-dimensional")
        if payoff.shape != (len(x), len(y)):
            raise ValueError("payoff must be len(x) by len(y)")
        if mu.shape != x.shape or nu.shape != y.shape:
            raise ValueError("marginal/support shapes do not match")
        if np.any(mu <= 0) or np.any(nu <= 0):
            raise ValueError("this reference implementation assumes positive masses")
        if abs(mu.sum()-1) > 1e-10 or abs(nu.sum()-1) > 1e-10:
            raise ValueError("marginal probabilities must sum to one")
        if not np.all(np.isfinite(payoff)):
            raise ValueError("payoff must be finite")
        for k, v in dict(x=x, y=y, mu=mu, nu=nu, payoff=payoff).items():
            object.__setattr__(self, k, v)


def make_trinomial_example(strike_ratio: float = 1.0) -> DiscreteMOT:
    """Feasible toy model constructed from a valid one-step martingale kernel.

    X: {0.8, 1.0, 1.2}; each state evolves by a symmetric trinomial step
    {-0.2, 0, +0.2} with weights {1/4, 1/2, 1/4}. E[Y|X]=X exactly.
    Payoff is a forward-start call max(Y - strike_ratio*X, 0).
    """
    x = np.array([0.8, 1.0, 1.2])
    mu = np.array([0.25, 0.50, 0.25])
    y = np.array([0.6, 0.8, 1.0, 1.2, 1.4])
    kernel = np.array([
        [0.25, 0.50, 0.25, 0, 0],
        [0, 0.25, 0.50, 0.25, 0],
        [0, 0, 0.25, 0.50, 0.25],
    ])
    witness = mu[:, None] * kernel
    nu = witness.sum(axis=0)
    payoff = np.maximum(y[None, :] - strike_ratio*x[:, None], 0.0)
    return DiscreteMOT(x, y, mu, nu, payoff, witness)


def make_strictly_feasible_example(nx: int = 5, ny: int = 7,
                                   strike_ratio: float = 1.0) -> DiscreteMOT:
    """Positive interior martingale coupling on non-identical grids.

    Conditional exponential tilting of a common strictly-positive base
    distribution matches E[Y|X=x_i]=x_i. This is a useful *strictly feasible*
    numerical benchmark without relying on an independently sampled nu.
    """
    if nx < 2 or ny < 3:
        raise ValueError("require at least two source and three target states")
    x = np.linspace(0.8, 1.2, nx)
    y = np.linspace(0.6, 1.4, ny)
    mu = np.exp(-0.5 * ((x-1.0)/0.2)**2)
    mu /= mu.sum()
    base = -0.5 * ((y-1.0)/0.22)**2

    def conditional(theta):
        logits = base + theta*(y-1.0)
        p = np.exp(logits - logsumexp(logits))
        return p

    kernel = np.zeros((nx, ny))
    for i, xi in enumerate(x):
        theta = brentq(lambda th: conditional(th) @ y - xi, -1000, 1000)
        kernel[i, :] = conditional(theta)
    witness = mu[:,None] * kernel
    nu = witness.sum(axis=0)
    payoff = np.maximum(y[None,:] - strike_ratio*x[:,None], 0)
    return DiscreteMOT(x, y, mu, nu, payoff, witness)



def make_refined_martingale_example(
    nx: int = 9, ny: int = 13, strike_ratio: float = 1.0
) -> DiscreteMOT:
    """Discretise one *fixed* continuous martingale family on nested-like grids.

    X has a truncated Gaussian density on [0.8,1.2]. Conditional on X=x,
    Y has a Gaussian-base exponential tilt on [0.6,1.4], whose tilt is solved
    to enforce E[Y|X=x]=x. Both measures are approximated by trapezoidal
    quadrature. The resulting discrete Y marginal is induced from the joint
    witness, not discretised independently, so convex order survives every
    refinement. Positive witness entries also make the entropy dual interior.

    Refining (nx, ny) changes quadrature only, not the underlying continuous
    stochastic family; grid-convergence claims still require independent
    numerical evidence.
    """
    if nx < 3 or ny < 5:
        raise ValueError("nx>=3 and ny>=5 required")
    x = np.linspace(0.8, 1.2, nx)
    y = np.linspace(0.6, 1.4, ny)
    qx = np.ones(nx)
    qx[[0, -1]] *= 0.5
    qy = np.ones(ny)
    qy[[0, -1]] *= 0.5
    mu_unnorm = qx * np.exp(-0.5 * ((x - 1.0) / 0.135)**2)
    mu = mu_unnorm / mu_unnorm.sum()
    base_logits = np.log(qy) - 0.5 * ((y - 1.0) / 0.23)**2

    def conditional(theta: float) -> np.ndarray:
        logits = base_logits + theta * (y - 1.0)
        return np.exp(logits - logsumexp(logits))

    kernel = np.empty((nx, ny))
    for i, xi in enumerate(x):
        theta = brentq(lambda z: conditional(z) @ y - xi, -1000, 1000,
                       xtol=1e-13)
        kernel[i] = conditional(theta)
    witness = mu[:, None] * kernel
    nu = witness.sum(axis=0)
    payoff = np.maximum(y[None, :] - strike_ratio * x[:, None], 0.0)
    return DiscreteMOT(x, y, mu, nu, payoff, witness)

def constraint_matrix(problem: DiscreteMOT) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = len(problem.x), len(problem.y)
    rows = []
    rhs = []
    for i in range(nx):
        a = np.zeros((nx, ny))
        a[i, :] = 1
        rows.append(a.ravel())
        rhs.append(problem.mu[i])
    for j in range(ny):
        a = np.zeros((nx, ny))
        a[:, j] = 1
        rows.append(a.ravel())
        rhs.append(problem.nu[j])
    for i in range(nx):
        a = np.zeros((nx, ny))
        a[i, :] = problem.y - problem.x[i]
        rows.append(a.ravel())
        rhs.append(0.0)
    return np.asarray(rows), np.asarray(rhs)


def call_expectation(support: np.ndarray, masses: np.ndarray, strike: float) -> float:
    return float(np.dot(masses, np.maximum(support - strike, 0.0)))


def convex_order_diagnostics(problem: DiscreteMOT) -> dict:
    """On finite 1D supports, comparing calls at all knots is sufficient.

    Equality of masses and means is also required. Uses undiscounted calls of
    the common martingale-normalised state variable.
    """
    strikes = np.unique(np.r_[problem.x, problem.y])
    call_early = np.array([call_expectation(problem.x, problem.mu, k) for k in strikes])
    call_late = np.array([call_expectation(problem.y, problem.nu, k) for k in strikes])
    gaps = call_late - call_early
    mean_gap = float(problem.nu @ problem.y - problem.mu @ problem.x)
    return {
        "mean_gap": mean_gap,
        "min_call_spread": float(np.min(gaps)),
        "call_spreads": gaps,
        "strikes": strikes,
        "passes": bool(abs(mean_gap) < 1e-10 and min(gaps) >= -1e-10),
    }


def feasibility_diagnostics(problem: DiscreteMOT, pi: np.ndarray) -> dict:
    if pi.shape != problem.payoff.shape:
        raise ValueError("pi has incorrect shape")
    row_error = float(np.max(np.abs(pi.sum(axis=1)-problem.mu)))
    col_error = float(np.max(np.abs(pi.sum(axis=0)-problem.nu)))
    mart = (pi * (problem.y[None,:]-problem.x[:,None])).sum(axis=1)
    mart_abs = float(np.max(np.abs(mart)))
    # Conditional martingale error E[Y|X=x]-x, for interpretability.
    mart_cond = float(np.max(np.abs(mart / problem.mu)))
    return {
        "row_residual_inf": row_error,
        "column_residual_inf": col_error,
        "martingale_mass_residual_inf": mart_abs,
        "martingale_conditional_residual_inf": mart_cond,
        "negative_mass_min": float(np.min(pi)),
        "price": float(np.sum(pi*problem.payoff)),
    }


def solve_exact_bound(problem: DiscreteMOT, side: Literal["lower", "upper"],
                      *, highs_feasibility_tolerance: float | None = None) -> dict:
    """Finite-state LP benchmark (HiGHS); returns a numerical optimum.

    For thin-tailed models with marginal atoms near/below the default HiGHS
    feasibility threshold (e.g. fine CRR binomial trees), the default LP may
    falsely report infeasibility. Set highs_feasibility_tolerance=1e-10 to
    tighten BOTH primal and dual feasibility tolerances. Always independently
    inspect output primal/dual residuals; this is not interval certification.
    """
    if side not in ("lower", "upper"):
        raise ValueError("side must be 'lower' or 'upper'")
    sign = 1.0 if side == "lower" else -1.0
    A, b = constraint_matrix(problem)
    opts=None
    if highs_feasibility_tolerance is not None:
        if not 1e-10 <= highs_feasibility_tolerance <= 1e-4:
            raise ValueError('HiGHS tolerances must be between 1e-10 and 1e-4')
        opts={'primal_feasibility_tolerance':highs_feasibility_tolerance,
              'dual_feasibility_tolerance':highs_feasibility_tolerance}
    result = linprog(sign*problem.payoff.ravel(), A_eq=A, b_eq=b,
                     bounds=(0, None), method="highs",options=opts)
    if not result.success:
        raise RuntimeError(f"LP failed or martingale marginals infeasible: {result.message}")
    pi = result.x.reshape(problem.payoff.shape)
    nx, ny = problem.payoff.shape
    # SciPy minimises sign * payoff. Converting the LP equality dual variables
    # back by sign yields a subhedge for the lower problem and a superhedge
    # for the upper problem, using the same (mu,nu,martingale) constraint basis.
    dual_coefficients = sign * np.asarray(result.eqlin.marginals)
    hedging_payoff = (A.T @ dual_coefficients).reshape(problem.payoff.shape)
    dual_price = float(b @ dual_coefficients)
    hedge_slack = sign*(problem.payoff-hedging_payoff)
    return {
        "pi": pi, "price": float((pi*problem.payoff).sum()),
        "dual_price": dual_price,
        "primal_dual_gap": abs(float((pi*problem.payoff).sum())-dual_price),
        "hedge_payoff": hedging_payoff,
        "hedge_slack_min": float(hedge_slack.min()),
        "hedge_early": dual_coefficients[:nx],
        "hedge_late": dual_coefficients[nx:nx+ny],
        "hedge_stock_units": dual_coefficients[nx+ny:],
        "solver_message": result.message,
        "diagnostics": feasibility_diagnostics(problem, pi)}


def solve_entropic_bound(*args, **kwargs):
    """Backward-compatible public entry point; see :mod:`mot_finance.entropic`."""
    from .entropic import solve_entropic_bound as _solve
    return _solve(*args, **kwargs)
