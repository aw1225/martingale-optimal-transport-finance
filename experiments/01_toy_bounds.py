"""Run with: python experiments/01_toy_bounds.py (after pip install -e .)"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mot_finance import (make_trinomial_example, solve_exact_bound,
                         solve_entropic_bound, convex_order_diagnostics,
                         feasibility_diagnostics)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
P = make_trinomial_example(strike_ratio=1.0)

if not convex_order_diagnostics(P)["passes"]:
    raise RuntimeError("Synthetic marginals violate convex order")

lower = solve_exact_bound(P, "lower")
upper = solve_exact_bound(P, "upper")
print("Synthetic two-maturity forward-start option")
print("x =", P.x, ", mu =", P.mu)
print("y =", P.y, ", nu =", P.nu)
print(f"Witness price: {feasibility_diagnostics(P,P.witness)['price']:.8f}")
print(f"Discrete LP bounds: [{lower['price']:.8f}, {upper['price']:.8f}]")

rows = []
R = np.outer(P.mu, P.nu)
def kl_discrete(pi, reference):
    mask = pi > 0
    return float(np.sum(pi[mask] * np.log(pi[mask]/reference[mask])))

for eps in [0.06, 0.03, 0.015, 0.0075, 0.003]:
    for side, exact in [("lower", lower), ("upper", upper)]:
        result = solve_entropic_bound(P, side, eps)
        diag = result["diagnostics"]
        gap = (result["price"] - exact["price"]) if side == "lower" else (exact["price"]-result["price"])
        rows.append({
            "epsilon": eps,
            "side": side,
            "lp_price": exact["price"],
            "entropic_expected_payoff": result["price"],
            "pricing_gap_to_lp": gap,
            "theoretical_bias_upper_bound": eps*kl_discrete(exact["pi"], R),
            "regularized_objective": result["regularized_objective"],
            "regularized_primal_dual_gap": result["regularized_primal_dual_gap"],
            "kl_from_independence": result["kl"],
            "iterations": result["iterations"],
            "dual_gradient_inf": result["dual_gradient_inf"],
            "row_residual_inf": diag["row_residual_inf"],
            "column_residual_inf": diag["column_residual_inf"],
            "martingale_conditional_residual_inf": diag["martingale_conditional_residual_inf"],
            "solver_success": result["success"],
        })
        print(f"eps={eps:.4f} {side:5s} E[payoff]={result['price']:.8f} "
              f"gap={gap:.3e} column={diag['column_residual_inf']:.1e} "
              f"mart={diag['martingale_conditional_residual_inf']:.1e} "
              f"iter={result['iterations']:4d} success={result['success']}")

with (RESULTS / "toy_epsilon_sweep.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(figsize=(7, 4.8))
for side in ["lower", "upper"]:
    subset = [r for r in rows if r["side"] == side]
    ax.loglog([r["epsilon"] for r in subset],
              [max(r["pricing_gap_to_lp"], 1e-14) for r in subset],
              marker="o", label=side)
ax.set(xlabel="Entropy coefficient epsilon", ylabel="|Expected payoff - exact LP bound|",
       title="Bias toward the exact discrete MOT bound")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "toy_regularization_bias.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.8))
for side in ["lower", "upper"]:
    subset = [r for r in rows if r["side"] == side]
    ax.loglog([r["epsilon"] for r in subset],
              [max(r["martingale_conditional_residual_inf"], 1e-16) for r in subset],
              marker="o", label=side)
ax.set(xlabel="Entropy coefficient epsilon",
       ylabel="Max conditional martingale residual",
       title="Feasibility of entropy-regularised solutions")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "toy_martingale_residual.png", dpi=200)
plt.close(fig)

print(f"\nArtifacts saved in {RESULTS}")
