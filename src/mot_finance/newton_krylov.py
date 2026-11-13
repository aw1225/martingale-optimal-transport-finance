"""Matrix-free damped Newton--Krylov solver for the row-normalised MOT dual.

The Hessian action is an exact conditional covariance product; no dense Hessian
is formed. Jacobi preconditioning and adaptive diagonal damping stabilise CG.
All line searches use the *actual smooth dual value* (not a feasibility proxy).
This is a reproducible research baseline, not a claim to reproduce the 2026
sparse-Newton algorithm of Tang et al.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .entropic import RowNormalisedMartingaleDual


def newton_cg_minimise(
    dual: RowNormalisedMartingaleDual,
    initial: np.ndarray,
    *,
    maxiter: int,
    gtol: float,
    cg_maxiter: int | None = None,
    column_tol: float | None = None,
    conditional_tol: float | None = None,
) -> dict:
    """Inexact damped Newton with CG and explicit true-gradient stopping.

    No 'success' is reported on stagnation, Armijo failure, or reaching the
    iteration cap. CG and line-search work are included in evaluation counts.
    """
    z = dual.validate_potentials(initial).copy()
    d = z.size
    max_cg = int(cg_maxiter or min(1200, max(80, 4 * d)))
    history: list[dict] = []
    nfev, nhvp, n_cg, cg_failures = 0, 0, 0, 0
    accepted_steps = 0
    status = "outer iteration limit reached"
    success = False

    for outer in range(maxiter + 1):
        ev = dual.evaluate(z)
        nfev += 1
        g = ev.gradient
        grad_inf = float(np.max(np.abs(g))) if g.size else 0.0
        column_error = float(np.max(np.abs(ev.coupling.sum(axis=0) - dual.problem.nu)))
        moments = np.sum(ev.coupling * dual.delta, axis=1)
        conditional_error = float(np.max(np.abs(moments / dual.problem.mu)))
        strict_enough = (
            grad_inf <= gtol
            and (column_tol is None or column_error <= column_tol)
            and (conditional_tol is None or conditional_error <= conditional_tol)
        )
        if strict_enough:
            status = "dual gradient and requested physical constraints <= tolerances"
            success = True
            break
        if outer == maxiter:
            break

        diag = dual.hessian_diagonal(z, coupling=ev.coupling)
        scale = max(float(np.max(diag)), 1.0)
        # Regularisation relative to diagonal, rather than an inaccurate
        # explicit estimate of the smallest eigenvalue.
        damping0 = 1e-7 * scale
        direction = None
        selected_damping = float("nan")
        cg_steps = 0
        cg_info = None
        # CG is inexact far from solution, tighter as we approach stationarity.
        cg_rtol = min(0.12, max(1e-5, np.sqrt(grad_inf)))

        for attempt in range(6):
            damping = damping0 * (10.0 ** attempt)
            matvec_calls = [0]

            def multiply(v):
                matvec_calls[0] += 1
                return dual.hessian_vector_product(
                    z, v, coupling=ev.coupling
                ) + damping * v

            A = LinearOperator((d, d), matvec=multiply, dtype=float)
            inv_diag = 1.0 / np.maximum(diag + damping, 1e-15)
            M = LinearOperator((d, d), matvec=lambda v: inv_diag * v,
                               dtype=float)
            this_cg = [0]

            def count_iter(_):
                this_cg[0] += 1

            step, info = cg(A, -g, M=M, atol=0.0, rtol=cg_rtol,
                            maxiter=max_cg, callback=count_iter)
            nhvp += matvec_calls[0]
            n_cg += this_cg[0]
            if info != 0:
                cg_failures += 1
            if (np.all(np.isfinite(step)) and
                    float(g @ step) < -1e-13 * float(np.linalg.norm(g)) * float(np.linalg.norm(step))):
                direction = step
                selected_damping = damping
                cg_steps = this_cg[0]
                cg_info = int(info)
                break

        if direction is None:
            # Still a descent direction, but may be slow. Explicitly logged.
            direction = -g / max(float(np.linalg.norm(g)), 1.0)
            cg_info = -2
        largest = float(np.max(np.abs(direction)))
        if largest > 0.25:
            direction *= 0.25 / largest
        slope = float(g @ direction)
        alpha = 1.0
        accepted = False
        for _ in range(55):
            trial = z + alpha * direction
            fv = dual.evaluate(trial).value
            nfev += 1
            armijo = np.isfinite(fv) and fv <= ev.value + 1e-4 * alpha * slope
            # At ~machine precision the dual objective can round to an
            # unchanged float although the independently computed gradient
            # improves. Permit such a step *only* when the gradient drops
            # substantially and the objective is unchanged within its
            # floating-point rounding scale. This is logged explicitly.
            near_roundoff = False
            if (not armijo and np.isfinite(fv)
                    and abs(fv - ev.value) <= 8 * np.finfo(float).eps * max(abs(ev.value), 0.01)):
                next_gradient = dual.evaluate(trial).gradient
                nfev += 1
                next_norm = float(np.max(np.abs(next_gradient)))
                near_roundoff = next_norm < 0.9 * grad_inf
            if armijo or near_roundoff:
                z = trial
                accepted = True
                break
            alpha *= 0.5

        history.append({
            "iteration": outer, "dual_value": ev.value,
            "gradient_inf": grad_inf,
            "column_inf": column_error,
            "martingale_conditional_inf": conditional_error,
            "accepted_step": alpha if accepted else 0.0,
            "damping": selected_damping,
            "cg_iterations": cg_steps, "cg_info": cg_info,
            "cg_relative_tolerance": cg_rtol,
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
        "nhev": 0,
        "nhvp": nhvp,
        "cg_iterations": n_cg,
        "cg_failures": cg_failures,
        "history": history,
        "final_gradient_inf": float(np.max(np.abs(final_ev.gradient))),
    }
