"""Week 3: matched-tolerance scaling, conditioning and grid convergence.

Run from project root after installation:
    python experiments/03_scaling_matrixfree.py
Or without installation:
    PYTHONPATH=src python experiments/03_scaling_matrixfree.py

Results in results/week3_*.csv and results/week3_*.png.
Wall-clock medians depend on machine and BLAS settings. Bounds use strictly
synthetic marginals; these are NOT real market prices or asymptotic proofs.
"""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mot_finance import (
    make_refined_martingale_example, solve_entropic_bound,
    solve_exact_bound, convex_order_diagnostics, feasibility_diagnostics,
)
from mot_finance.entropic import RowNormalisedMartingaleDual

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
GRID_SIZES = [(5, 7), (9, 13), (17, 25), (33, 49), (65, 97), (129, 193)]
EPSILONS = [0.03, 0.0075, 0.003]
SIDES = ("lower", "upper")
GRAD_TOL = 1e-8
COL_TOL = 1e-8
COND_MART_TOL = 5e-6
REPEATS = 3


def save_rows(filename, rows):
    path = OUT / filename
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}", flush=True)


def meets_target(r):
    d = r["diagnostics"]
    return (r["dual_gradient_inf"] <= GRAD_TOL
            and d["column_residual_inf"] <= COL_TOL
            and d["martingale_conditional_residual_inf"] <= COND_MART_TOL)


def solve_timed(problem, side, eps, method, *, initial=None, maxiter=450):
    t0 = perf_counter()
    r = solve_entropic_bound(
        problem, side, eps, method=method, maxiter=maxiter,
        gtol=GRAD_TOL, starting_potentials=initial,
        certify_feasible=False,
        column_tol=COL_TOL if method == "newton_cg" else None,
        conditional_tol=COND_MART_TOL if method == "newton_cg" else None,
    )
    return r, perf_counter() - t0


def run_scaling():
    rows = []
    problems = {}
    for nx, ny in GRID_SIZES:
        problem = make_refined_martingale_example(nx, ny)
        problems[(nx, ny)] = problem
        assert convex_order_diagnostics(problem)["passes"]
        assert feasibility_diagnostics(problem, problem.witness)["martingale_conditional_residual_inf"] < 1e-10
        methods = ["lbfgs", "newton_cg"]
        if nx <= 33:
            methods.append("newton")
        for side in SIDES:
            for eps in EPSILONS:
                for method in methods:
                    maxiter = 450 if method == "lbfgs" else 180
                    # In-process warmup (not timed).
                    solve_timed(problem, side, eps, method, maxiter=maxiter)
                    wall = []
                    reps = []
                    for _ in range(REPEATS):
                        r, seconds = solve_timed(problem, side, eps, method, maxiter=maxiter)
                        wall.append(seconds)
                        reps.append(r)
                    r = reps[-1]
                    k = nx + ny - 2
                    passed = meets_target(r)
                    rows.append({
                        "nx": nx, "ny": ny, "dual_dimension": k,
                        "number_of_coupling_entries": nx * ny,
                        "side": side, "epsilon": eps, "method": method,
                        "median_seconds_3_runs": median(wall),
                        "repro_success": r["success"],
                        "matched_tolerances_met": passed,
                        "outer_iterations": r["iterations"],
                        "gradient_inf": r["dual_gradient_inf"],
                        "column_inf": r["diagnostics"]["column_residual_inf"],
                        "martingale_conditional_inf": r["diagnostics"]["martingale_conditional_residual_inf"],
                        "hessian_vector_products": r["hessian_vector_products"],
                        "cg_iterations": r["cg_iterations"],
                        "cg_failures": r["cg_failures"],
                        "function_evaluations": r["function_evaluations"],
                        "hessian_evaluations": r["hessian_evaluations"],
                        "expected_payoff": r["price"],
                        "dense_hessian_bytes_theoretical": 8 * k * k,
                        "coupling_bytes_theoretical": 8 * nx * ny,
                    })
                    print(f"{nx:3}x{ny:<3} {side:<5} e={eps:<7} {method:<9} "
                          f"time={median(wall):.4f}s  it={r['iterations']:3} "
                          f"grad={r['dual_gradient_inf']:.1e} met={passed}", flush=True)
    save_rows("week3_scaling.csv", rows)
    return rows, problems


def run_grid_convergence(problems):
    rows = []
    for (nx,ny), p in problems.items():
        # The finest level is not used as a surrogate for an exact continuous
        # MOT price: these are exact finite-grid LP results only.
        l = solve_exact_bound(p, "lower") if nx <= 65 else None
        u = solve_exact_bound(p, "upper") if nx <= 65 else None
        entry = {
            "nx":nx,"ny":ny, "grid_dx": float(np.diff(p.x).mean()),
            "grid_dy":float(np.diff(p.y).mean()),
            "LP_lower":l["price"] if l else None,
            "LP_upper":u["price"] if u else None,
        }
        for side in SIDES:
            rr=solve_entropic_bound(p,side,.0075,method="newton_cg",maxiter=260,gtol=1e-8,
                                    column_tol=COL_TOL,conditional_tol=COND_MART_TOL)
            entry[f"eps_0075_{side}_payoff"] = rr["price"]
            entry[f"eps_0075_{side}_meets_target"] = meets_target(rr)
            entry[f"eps_0075_{side}_gap_to_exact_LP"] = (
                abs(rr["price"] - (l if side == "lower" else u)["price"])
                if l is not None else None
            )
        rows.append(entry)
    save_rows("week3_grid_refinement.csv",rows)
    return rows


def run_conditioning(problems):
    rows=[]
    for (nx,ny),p in problems.items():
        if nx>33:
            continue  # explicit dense eigen spectra are intentionally limited
        for eps in EPSILONS:
            for side in SIDES:
                dual=RowNormalisedMartingaleDual(p,side,eps)
                r=solve_entropic_bound(p,side,eps,method="newton_cg",maxiter=220,gtol=1e-8,
                                       column_tol=COL_TOL,conditional_tol=COND_MART_TOL)
                H=dual.evaluate(r["potentials"],with_hessian=True).hessian
                eig=np.linalg.eigvalsh(H)
                biggest=float(eig[-1]); smallest=float(eig[0])
                # Near-zero eig can be swamped by floating-point roundoff:
                # never present a finite spectral condition number then.
                reliable=smallest>1e-12*max(biggest,1.0)
                rows.append({
                    "nx":nx,"ny":ny,"side":side,"epsilon":eps,
                    "dimension":dual.dimension,
                    "eig_min":smallest,"eig_max":biggest,
                    "condition_number_if_resolved":biggest/smallest if reliable else None,
                    "near_singular_at_float64_resolution":not reliable,
                    "stationarity_inf":r["dual_gradient_inf"],
                })
    save_rows("week3_hessian_conditioning.csv",rows)
    return rows


def run_continuation(problems):
    p=problems[(65,97)]
    rows=[]
    for side in SIDES:
        initial=None
        for eps in [0.06,0.03,0.015,0.0075,0.003]:
            for approach,initial_pot in [("cold",None),("epsilon_continuation",initial)]:
                r,t=solve_timed(p,side,eps,"newton_cg",initial=initial_pot,maxiter=80)
                rows.append({
                    "side":side,"epsilon":eps,"approach":approach,
                    "seconds_one_run":t,"iterations":r["iterations"],
                    "gradient_inf":r["dual_gradient_inf"],
                    "martingale_conditional_inf":r["diagnostics"]["martingale_conditional_residual_inf"],
                    "met_target":meets_target(r),
                })
                print(f"continuation {side} eps={eps} {approach}: "
                      f"{r['iterations']} steps, eligible={meets_target(r)}", flush=True)
                if approach=="epsilon_continuation":
                    initial=r["potentials"] if r["success"] else None
    save_rows("week3_epsilon_continuation.csv",rows)
    return rows


def plot_outputs(scaling, grid, cond):
    # Show all runtimes; use solid lines ONLY for runs meeting every target,
    # with x symbols explicitly identifying excluded/missed-tolerance runs.
    fig,ax=plt.subplots(figsize=(9,5.6))
    for method in ["newton_cg","newton","lbfgs"]:
        rr=[r for r in scaling if r["side"]=="lower" and r["epsilon"]==.0075
            and r["method"]==method]
        passed=[r for r in rr if r["matched_tolerances_met"]]
        failed=[r for r in rr if not r["matched_tolerances_met"]]
        color=None
        if passed:
            line,=ax.plot([r["number_of_coupling_entries"] for r in passed],
                          [r["median_seconds_3_runs"] for r in passed],
                          "-o",label=f"{method}: met target")
            color=line.get_color()
        if failed:
            ax.scatter([r["number_of_coupling_entries"] for r in failed],
                       [r["median_seconds_3_runs"] for r in failed],
                       marker="x",s=55,color=color,
                       label=f"{method}: missed target")
    ax.set(xlabel="Number of coupling entries Nx × Ny",
           ylabel="Median solver runtime (s, 3 runs)",
           title="Week 3: solver scaling at ε=0.0075 (lower side; x = missed tolerance)")
    ax.set_xscale("log");ax.set_yscale("log")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(OUT/"week3_solver_scaling.png",dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.2,5.4))
    g=[r for r in grid if r["LP_lower"] is not None]
    ax.plot([r["nx"] for r in g],[r["LP_lower"] for r in g],"-o",label="Lower exact-grid LP")
    ax.plot([r["nx"] for r in g],[r["LP_upper"] for r in g],"-o",label="Upper exact-grid LP")
    ax.plot([r["nx"] for r in g],[r["eps_0075_lower_payoff"] for r in g],"--x",label="Lower entropic payoff (ε=.0075)")
    ax.plot([r["nx"] for r in g],[r["eps_0075_upper_payoff"] for r in g],"--x",label="Upper entropic payoff (ε=.0075)")
    ax.set(xlabel="Source grid states Nx (target Ny ≈ 1.5 Nx)",
           ylabel="Forward-start call value in discounted units",
           title="Grid-refined martingale marginals: LP bounds versus regularised expectations")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(OUT/"week3_grid_refinement.png",dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.2,5.2))
    for nx in [5,9,17,33]:
        rr=[r for r in cond if r["nx"]==nx and r["side"]=="lower" and r["condition_number_if_resolved"]]
        if rr:
            ax.semilogy([r["epsilon"] for r in rr],[r["condition_number_if_resolved"] for r in rr],"-o",label=f"Nx={nx}")
    ax.set(xlabel="Entropy parameter ε",
           ylabel="Resolved spectral condition number",
           title="Dual Hessian conditioning (lower-side, finite-grid spectral estimates)")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(OUT/"week3_hessian_conditioning.png",dpi=180)
    plt.close(fig)


def main():
    scaling,problems=run_scaling()
    grid=run_grid_convergence(problems)
    cond=run_conditioning(problems)
    run_continuation(problems)
    plot_outputs(scaling,grid,cond)
    print("Week 3 experiment completed. Eligible successes:",
          sum(bool(r["matched_tolerances_met"]) for r in scaling),"/",len(scaling),flush=True)


if __name__=="__main__":
    main()
