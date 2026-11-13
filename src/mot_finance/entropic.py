"""Row-normalised entropic martingale optimal transport (two finite marginals).

This implements a mathematically explicit smooth convex dual with *exact*
row-marginal constraints and *numerically enforced* column/martingale
constraints. Dense Hessians are intended for modest research benchmarks,
not for production-scale option chains.

Scientific caveat: a dual gradient close to zero is a feasibility diagnostic;
for a rigorous primal--dual certificate the computed coupling is projected
onto the feasible polytope via an auxiliary linear programme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError, qr
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

from .core import DiscreteMOT, constraint_matrix, feasibility_diagnostics


@dataclass
class DualEvaluation:
    value: float
    gradient: np.ndarray
    coupling: np.ndarray
    hessian: np.ndarray | None = None


class RowNormalisedMartingaleDual:
    r"""Convex *minimisation* dual F(g,h) of entropic MOT.

    Cost c = +Phi for a lower bound or -Phi for an upper bound.
    The row-normalised coupling is
        pi_ij = mu_i softmax_j(log(nu_j)+(g_j+h_i*(y_j-x_i)-c_ij)/eps).
    We fix g_0=h_0=0. These remove the constant and affine gauges:
        g_j -> g_j + a + b*y_j; h_i -> h_i - b.
    This two-gauge convention is legitimate when both marginals have the
    same mean; the omitted first-row moment is implied by other constraints.

    Hessian is (1/eps) sum_i mu_i Cov_{p_i}(f_i,f_i), where the feature
    vector f_ij = [1_{j=k}, (y_j-x_i)1_{i=l}] for k,l>0.
    """

    def __init__(self, problem: DiscreteMOT, side: Literal["lower", "upper"], epsilon: float):
        if side not in ("lower", "upper"):
            raise ValueError("side must be 'lower' or 'upper'")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and > 0")
        if abs(float(problem.mu @ problem.x - problem.nu @ problem.y)) > 1e-10:
            raise ValueError("marginal means must match for martingale dual gauge fixing")
        self.problem = problem
        self.side = side
        self.epsilon = float(epsilon)
        self.sign = 1.0 if side == "lower" else -1.0
        self.cost = self.sign * problem.payoff
        self.delta = problem.y[None, :] - problem.x[:, None]
        self.log_nu = np.log(problem.nu)
        self.nx, self.ny = problem.payoff.shape
        self.dimension = (self.ny - 1) + (self.nx - 1)

    def validate_potentials(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if z.shape != (self.dimension,) or not np.all(np.isfinite(z)):
            raise ValueError(f"potentials must be a finite vector of length {self.dimension}")
        return z

    def evaluate(self, z: np.ndarray, with_hessian: bool = False) -> DualEvaluation:
        z = self.validate_potentials(z)
        g = np.r_[0.0, z[: self.ny - 1]]
        h = np.r_[0.0, z[self.ny - 1 :]]
        logits = self.log_nu[None, :] + (
            g[None, :] + h[:, None] * self.delta - self.cost
        ) / self.epsilon
        log_z = logsumexp(logits, axis=1)
        p = np.exp(logits - log_z[:, None])  # exact row normalisation
        pi = self.problem.mu[:, None] * p

        value = float(self.epsilon * (self.problem.mu @ log_z) - self.problem.nu @ g)
        moments = np.sum(pi * self.delta, axis=1)
        gradient = np.r_[pi.sum(axis=0)[1:] - self.problem.nu[1:], moments[1:]]

        if not with_hessian:
            return DualEvaluation(value, gradient, pi)

        # The conditional covariance representation is symmetric PSD by construction.
        ng = self.ny - 1
        H = np.zeros((self.dimension, self.dimension), dtype=float)
        for i in range(self.nx):
            p_i = p[i]
            p_g = p_i[1:]
            mass = self.problem.mu[i] / self.epsilon
            H[:ng, :ng] += mass * (np.diag(p_g) - np.outer(p_g, p_g))
            if i == 0:
                continue
            delta_i = self.delta[i]
            expected_delta = float(p_i @ delta_i)
            cross = mass * p_g * (delta_i[1:] - expected_delta)
            hi = ng + i - 1
            H[:ng, hi] = cross
            H[hi, :ng] = cross
            variance = float(p_i @ (delta_i ** 2) - expected_delta ** 2)
            H[hi, hi] = mass * max(0.0, variance)

        H = 0.5 * (H + H.T)
        return DualEvaluation(value, gradient, pi, H)


    def hessian_vector_product(
        self, z: np.ndarray, vector: np.ndarray,
        *, coupling: np.ndarray | None = None
    ) -> np.ndarray:
        """Exact Hessian action without forming an (nx+ny-2)^2 array.

        H v = eps^-1 sum_i mu_i Cov_{p_i}(features,features) v.
        The optional coupling is cached during a Newton-CG iteration. Cost
        and scratch space per action are O(nx*ny), not O(d^2), d=nx+ny-2.
        """
        self.validate_potentials(z)
        v = self.validate_potentials(vector)
        if coupling is None:
            coupling = self.evaluate(z).coupling
        p = np.asarray(coupling) / self.problem.mu[:, None]
        if p.shape != (self.nx, self.ny):
            raise ValueError("coupling has incorrect shape")
        # f_ij @ v, with fixed-gauge entries (g_0,h_0) zero.
        vg = np.r_[0.0, v[:self.ny - 1]]
        vh = np.r_[0.0, v[self.ny - 1:]]
        a = vg[None, :] + vh[:, None] * self.delta
        centered = a - np.sum(p * a, axis=1, keepdims=True)
        weighted = (self.problem.mu[:, None] / self.epsilon) * p * centered
        return np.r_[weighted.sum(axis=0)[1:],
                     np.sum(weighted * self.delta, axis=1)[1:]]

    def hessian_diagonal(
        self, z: np.ndarray, *, coupling: np.ndarray | None = None
    ) -> np.ndarray:
        """Exact diagonal used for Jacobi/Levenberg CG preconditioning."""
        self.validate_potentials(z)
        if coupling is None:
            coupling = self.evaluate(z).coupling
        p = np.asarray(coupling) / self.problem.mu[:, None]
        w = self.problem.mu[:, None] / self.epsilon
        dg = np.sum(w * p[:, 1:] * (1.0 - p[:, 1:]), axis=0)
        mean_delta = np.sum(p * self.delta, axis=1)
        variance = np.sum(p * self.delta**2, axis=1) - mean_delta**2
        dh = self.problem.mu[1:] / self.epsilon * np.maximum(variance[1:], 0.0)
        return np.r_[dg, dh]


def _newton_minimise(
    dual: RowNormalisedMartingaleDual,
    initial: np.ndarray,
    *,
    maxiter: int,
    gtol: float,
) -> dict:
    """Safeguarded damped Newton with a PSD Hessian and Armijo backtracking.

    A Levenberg-type diagonal shift is increased when Hessian conditioning or
    line search prevents progress. An Armijo fallback uses steepest descent.
    A line-search failure is *not* silently labelled convergence.
    """
    z = initial.copy()
    history: list[dict] = []
    nfev = 0
    nhev = 0
    accepted_steps = 0
    status = "iteration limit reached"
    success = False

    for iteration in range(maxiter + 1):
        ev = dual.evaluate(z, with_hessian=True)
        nfev += 1
        nhev += 1
        g = ev.gradient
        grad_inf = float(np.max(np.abs(g))) if g.size else 0.0
        if grad_inf <= gtol:
            status = "gradient infinity norm <= tolerance"
            success = True
            break
        if iteration == maxiter:
            break

        H = ev.hessian
        # Regularisation is dimensionally scaled to the Hessian diagonal.
        scale = max(float(np.max(np.diag(H))), 1.0)
        # Entropy at small eps can leave entire rows nearly deterministic.
        # In that regime H is effectively rank-deficient even after removing
        # the exact gauges. Cholesky alone is not a conditioning diagnostic:
        # it may accept matrices with eigenvalues near machine precision and
        # return a gigantic, useless Newton step.
        eig_min = float(np.linalg.eigvalsh(H)[0])
        damping = max(0.0, 1e-7 * scale - eig_min)
        direction = None
        for attempt in range(14):
            try:
                factor = cho_factor(H + damping * np.eye(len(z)), lower=True, check_finite=True)
                p = cho_solve(factor, -g)
                if np.all(np.isfinite(p)) and np.dot(g, p) < 0:
                    direction = p
                    break
            except (LinAlgError, ValueError):
                pass
            damping = (1e-10 * scale) if damping == 0 else damping * 10

        if direction is None:
            direction = -g / max(np.linalg.norm(g), 1.0)
            damping = float("nan")

        # Trust-region cap in potential units; line search then controls
        # nonlinearities caused by exp((g+h*delta-c)/eps).
        max_abs = float(np.max(np.abs(direction)))
        if max_abs > 0.25:
            direction *= 0.25 / max_abs
        slope = float(g @ direction)
        alpha = 1.0
        accepted = False
        # Backtracking on the convex dual, not just the feasibility residual.
        for _ in range(50):
            trial = z + alpha * direction
            trial_value = dual.evaluate(trial, with_hessian=False).value
            nfev += 1
            if np.isfinite(trial_value) and trial_value <= ev.value + 1e-4 * alpha * slope:
                z = trial
                accepted = True
                break
            alpha *= 0.5
        history.append({
            "iteration": iteration,
            "dual_value": ev.value,
            "gradient_inf": grad_inf,
            "step": alpha if accepted else 0.0,
            "damping": damping,
        })
        if not accepted:
            status = "Armijo line search failed"
            break
        accepted_steps += 1

    final_ev = dual.evaluate(z)
    nfev += 1
    return {
        "x": z,
        "success": success,
        "message": status,
        "nit": accepted_steps,
        "nfev": nfev,
        "nhev": nhev,
        "history": history,
        "final_gradient_inf": float(np.max(np.abs(final_ev.gradient))),
    }


def project_coupling_to_feasible(problem: DiscreteMOT, candidate: np.ndarray) -> dict:
    """Numerically feasible correction onto the exact discrete MOT polytope.

    First tries an active-set Euclidean projection; on failure falls back to
    min ||q-candidate||_1 via an auxiliary LP. The returned residuals quantify
    finite-precision feasibility. Intended for small research benchmarks.
    """
    candidate = np.asarray(candidate, dtype=float)
    if candidate.shape != problem.payoff.shape or not np.all(np.isfinite(candidate)):
        raise ValueError("invalid candidate coupling shape or values")
    A, b = constraint_matrix(problem)
    m = candidate.size
    # First try the Euclidean projection onto the equality affine subspace.
    # Remove redundant equalities (the rows and columns sum to the same one,
    # and one martingale condition is implied by mean equality). This is much
    # more accurate than an L1 LP when candidate is already near feasible:
    # HiGHS feasibility tolerances can otherwise perturb O(1e-14) candidates
    # by ~1e-7 and spoil a useful duality-gap estimate.
    _, r, piv = qr(A.T, pivoting=True, mode="economic")
    tol = 1e-11 * max(A.shape) * max(1.0, abs(r[0, 0]))
    rank = int(np.sum(np.abs(np.diag(r)) > tol))
    Ared = A[piv[:rank], :]
    bred = b[piv[:rank]]
    pvec = candidate.ravel()
    # Active-set Euclidean projection: iteratively fix negative components
    # at zero and solve the equality-constrained minimum-L2 correction over
    # the remaining indices. Sufficient for nearby, feasible toy couplings;
    # if it gets stuck, the fallback LP below is authoritative.
    active = np.zeros(m, dtype=bool)
    for _ in range(m + 1):
        free = ~active
        if not np.any(free):
            break
        af = Ared[:, free]
        gram = af @ af.T
        rhs = bred - af @ pvec[free]
        correction = af.T @ np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]
        qvec = np.zeros(m)
        qvec[free] = pvec[free] + correction
        equality_error = float(np.max(np.abs(A @ qvec - b)))
        if np.min(qvec[free]) >= -1e-12 and equality_error < 1e-10:
            qvec = np.maximum(qvec, 0.0)
            # A final clipping could introduce only a roundoff-sized defect.
            if np.max(np.abs(A @ qvec - b)) < 1e-10:
                q = qvec.reshape(candidate.shape)
                return {
                    "pi": q,
                    "l1_correction": float(np.abs(q - candidate).sum()),
                    "diagnostics": feasibility_diagnostics(problem, q),
                    "repair_method": "active-set Euclidean projection",
                }
        bad = np.where(free & (qvec < -1e-12))[0]
        if not bad.size:
            break
        worst = bad[np.argmin(qvec[bad])]
        active[worst] = True

    # For a coupling far from feasibility, enforce nonnegativity directly.
    # This L1 auxiliary LP is safe for small experiments but need not yield
    # a smooth projection or high relative accuracy near tiny entries.
    identity = np.eye(m)
    A_ub = np.block([[identity, -identity], [-identity, -identity]])
    b_ub = np.r_[candidate.ravel(), -candidate.ravel()]
    objective = np.r_[np.zeros(m), np.ones(m)]
    eq = np.hstack([A, np.zeros((A.shape[0], m))])
    res = linprog(objective, A_ub=A_ub, b_ub=b_ub,
                  A_eq=eq, b_eq=b, bounds=(0.0, None), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10,
                           "dual_feasibility_tolerance": 1e-10})
    if not res.success:
        raise RuntimeError(f"feasible projection LP failed: {res.message}")
    q = res.x[:m].reshape(candidate.shape)
    if np.max(np.abs(A @ q.ravel() - b)) > 1e-8:
        raise RuntimeError("projection failed equality feasibility check")
    return {
        "pi": q,
        "l1_correction": float(np.abs(q - candidate).sum()),
        "diagnostics": feasibility_diagnostics(problem, q),
        "repair_method": "L1 linear programme",
    }


def kl_from_product_marginals(problem: DiscreteMOT, pi: np.ndarray) -> float:
    """KL(pi || mu outer nu), including the 0*log(0) convention."""
    reference = np.outer(problem.mu, problem.nu)
    positive = pi > 0
    if np.any(pi < 0):
        raise ValueError("KL requires a nonnegative coupling")
    return float(np.sum(pi[positive] * np.log(pi[positive] / reference[positive])))


def solve_entropic_bound(
    problem: DiscreteMOT,
    side: Literal["lower", "upper"],
    epsilon: float,
    maxiter: int = 20000,
    starting_potentials: np.ndarray | None = None,
    *,
    method: Literal["lbfgs", "newton", "newton_cg"] = "lbfgs",
    gtol: float = 1e-10,
    certify_feasible: bool = False,
    column_tol: float | None = None,
    conditional_tol: float | None = None,
) -> dict:
    """Solve the smooth dual with either L-BFGS or damped dense Newton.

    `dual_lower_bound` is a valid lower bound on the *signed regularised*
    primal optimum, even when the current Gibbs coupling has nonzero moment
    defects. A feasible projected coupling gives a primal upper bound and
    hence a meaningful certified gap when `certify_feasible=True`.

    `regularized_primal_dual_gap` is retained for backward compatibility but
    is **not a certificate** without feasibility: it is a defect-weighted
    dual identity and may be zero for an infeasible coupling. Prefer
    `certified_regularized_gap` together with `feasibility_diagnostics`.
    """
    dual = RowNormalisedMartingaleDual(problem, side, epsilon)
    initial = (np.zeros(dual.dimension, dtype=float)
               if starting_potentials is None
               else dual.validate_potentials(starting_potentials).copy())
    if maxiter < 0 or gtol <= 0:
        raise ValueError("maxiter must be nonnegative and gtol positive")

    if method == "lbfgs":
        def fg(z):
            ev = dual.evaluate(z)
            return ev.value, ev.gradient
        opt = minimize(fg, initial, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "ftol": 1e-15,
                                "gtol": gtol, "maxls": 50, "maxcor": 30})
        solver = {"x": opt.x, "success": bool(opt.success),
                  "message": str(opt.message), "nit": int(opt.nit),
                  "nfev": int(opt.nfev), "nhev": 0, "history": []}
    elif method == "newton":
        solver = _newton_minimise(dual, initial, maxiter=maxiter, gtol=gtol)
    elif method == "newton_cg":
        from .newton_krylov import newton_cg_minimise
        solver = newton_cg_minimise(
            dual, initial, maxiter=maxiter, gtol=gtol,
            column_tol=column_tol, conditional_tol=conditional_tol,
        )
    else:
        raise ValueError("method must be 'lbfgs', 'newton', or 'newton_cg'")

    ev = dual.evaluate(solver["x"])
    pi = ev.coupling
    diag = feasibility_diagnostics(problem, pi)
    kl = kl_from_product_marginals(problem, pi)
    signed_primal = float(dual.sign * diag["price"] + epsilon * kl)
    dual_lower_bound = float(-ev.value)

    result = {
        "pi": pi, "price": diag["price"],
        "regularized_objective": signed_primal,
        # Legacy quantity. Do NOT use it as a certificate on an infeasible pi.
        "regularized_primal_dual_gap": abs(signed_primal + ev.value),
        "raw_stationarity_identity_gap": abs(signed_primal + ev.value),
        "dual_lower_bound": dual_lower_bound,
        "kl": kl, "epsilon": epsilon, "side": side,
        "method": method, "success": bool(solver["success"]),
        "message": solver["message"],
        "iterations": int(solver["nit"]),
        "function_evaluations": int(solver["nfev"]),
        "hessian_evaluations": int(solver["nhev"]),
        "hessian_vector_products": int(solver.get("nhvp", 0)),
        "cg_iterations": int(solver.get("cg_iterations", 0)),
        "cg_failures": int(solver.get("cg_failures", 0)),
        "dual_gradient_inf": float(np.max(np.abs(ev.gradient))) if ev.gradient.size else 0.0,
        "potentials": solver["x"],
        "diagnostics": diag,
        "history": solver["history"],
        "certified_regularized_gap": None,
        "feasible_projection_l1": None,
        "feasible_objective_upper_bound": None,
    }

    if certify_feasible:
        repaired = project_coupling_to_feasible(problem, pi)
        feasible_pi = repaired["pi"]
        feasible_kl = kl_from_product_marginals(problem, feasible_pi)
        feasible_obj = float(dual.sign * np.sum(feasible_pi * problem.payoff)
                             + epsilon * feasible_kl)
        result.update({
            "certified_regularized_gap": feasible_obj - dual_lower_bound,
            "feasible_projection_l1": repaired["l1_correction"],
            "feasible_objective_upper_bound": feasible_obj,
            "feasible_projection_diagnostics": repaired["diagnostics"],
        })
    return result
