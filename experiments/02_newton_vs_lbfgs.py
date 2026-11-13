"""Week 2 comparison: exact LP vs row-normalised dual L-BFGS vs Newton.

Run from project root after editable installation:
    python experiments/02_newton_vs_lbfgs.py

CSV and plots are intentionally deterministic except for CPU wall-clock timing;
reported runtimes are medians of repeated in-process solves and are NOT a
claim of scalable performance.
"""

from __future__ import annotations
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mot_finance import (
    make_trinomial_example, make_strictly_feasible_example,
    solve_entropic_bound, solve_exact_bound, convex_order_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
EPSILONS = [0.06, 0.03, 0.015, 0.0075, 0.003]
BENCHMARKS = {
    "trinomial_3x5": make_trinomial_example(),
    "interior_5x7": make_strictly_feasible_example(),
}


def main():
    rows: list[dict] = []
    for case_name, problem in BENCHMARKS.items():
        assert convex_order_diagnostics(problem)["passes"]
        for side in ("lower", "upper"):
            lp = solve_exact_bound(problem, side)
            for eps in EPSILONS:
                for method in ("lbfgs", "newton"):
                    # Do one unmeasured warmup to avoid installation/BLAS noise.
                    _ = solve_entropic_bound(
                        problem, side, eps, method=method,
                        maxiter=400, gtol=1e-10, certify_feasible=False,
                    )
                    wall_times = []
                    runs = []
                    for _ in range(5):
                        t0 = perf_counter()
                        r = solve_entropic_bound(
                            problem, side, eps, method=method,
                            maxiter=400, gtol=1e-10, certify_feasible=False,
                        )
                        wall_times.append(perf_counter()-t0)
                        runs.append(r)
                    r = runs[-1]
                    # Small benchmark certification intentionally excluded from
                    # timing, so optimisation runtimes compare like for like.
                    certified = solve_entropic_bound(
                        problem, side, eps, method=method,
                        maxiter=400, gtol=1e-10, certify_feasible=True,
                    )
                    diag = r["diagnostics"]
                    correction_diag = certified["feasible_projection_diagnostics"]
                    rows.append({
                        "case": case_name,
                        "nx": len(problem.x),
                        "ny": len(problem.y),
                        "side": side,
                        "epsilon": eps,
                        "method": method,
                        "LP_exact_bound": lp["price"],
                        "entropic_expected_payoff": r["price"],
                        "absolute_pricing_gap_to_LP": abs(r["price"]-lp["price"]),
                        "solver_reported_success": r["success"],
                        "met_gradient_tol_1e-10": r["dual_gradient_inf"] <= 1e-10,
                        "iterations": r["iterations"],
                        "objective_evaluations": r["function_evaluations"],
                        "hessian_evaluations": r["hessian_evaluations"],
                        "median_solve_seconds_5runs": median(wall_times),
                        "grad_inf": r["dual_gradient_inf"],
                        "column_inf": diag["column_residual_inf"],
                        "martingale_conditional_inf": diag["martingale_conditional_residual_inf"],
                        "feasible_projection_l1": certified["feasible_projection_l1"],
                        "feasible_column_inf": correction_diag["column_residual_inf"],
                        "feasible_martingale_inf": correction_diag["martingale_conditional_residual_inf"],
                        "signed_feasible_primal_minus_dual": certified["certified_regularized_gap"],
                    })
                    print(
                        f"{case_name:14} {side:5} eps={eps:<7} {method:6} "
                        f"n={r['iterations']:3d} residual={r['dual_gradient_inf']:.2e} "
                        f"time_med={median(wall_times):.4g}s"
                    )

    path = OUT / "week2_solver_benchmark.csv"
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Compare iteration counts on the larger interior benchmark only.
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for side in ("lower", "upper"):
        for method in ("lbfgs", "newton"):
            r = [d for d in rows if d["case"] == "interior_5x7"
                 and d["side"] == side and d["method"] == method]
            ax.plot([d["epsilon"] for d in r], [d["iterations"] for d in r],
                    "-o", label=f"{method} / {side}")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set(xlabel="Entropy coefficient ε (decreasing to the right)",
           ylabel="Accepted iterations / quasi-Newton iterations",
           title="5×7 strictly feasible martingale benchmark")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "week2_solver_iterations.png", dpi=180)
    plt.close(fig)

    # Precision comparison: method success does not imply requested gradient
    # tolerance; L-BFGS can stop on relative function decrease first.
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for side in ("lower", "upper"):
        for method in ("lbfgs", "newton"):
            r = [d for d in rows if d["case"] == "interior_5x7"
                 and d["side"] == side and d["method"] == method]
            ax.semilogy([d["epsilon"] for d in r],
                        [max(d["grad_inf"], 1e-17) for d in r],
                        "-o", label=f"{method} / {side}")
    ax.axhline(1e-10, linestyle="--", linewidth=1,
               label="Requested gradient tolerance")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set(xlabel="Entropy coefficient ε (decreasing to the right)",
           ylabel="Infinity norm of reduced dual gradient",
           title="Stationarity and constraint precision, 5×7 benchmark")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "week2_gradient_residuals.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved {len(rows)} solver records to {path}")


if __name__ == "__main__":
    main()
