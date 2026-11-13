"""Reproduce an independently coded LP comparison for the Tang 2025 v1 model.

This does *not* implement their SNS algorithm or reproduce n=800 timing results.
Scientific outputs: exact finite LP vs relaxed finite LP, entropic-dual
small-case trajectory, and independent Week 7 matrix agreement.
"""
from __future__ import annotations

from pathlib import Path
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from mot_finance.core import make_trinomial_example, make_strictly_feasible_example, solve_exact_bound
from mot_finance.tang_reference import TangRelaxedEntropyDual, solve_relaxed_mot_lp
from mot_finance.week7 import solve_relaxed_bound

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)


def main():
    cases={'toy_3x5': make_trinomial_example(),
           'interior_5x7':make_strictly_feasible_example()}
    records=[]
    for name,p in cases.items():
        for delta in [0.,.005,.01,.025,.05,.10]:
            for side in ['lower','upper']:
                tic=time.perf_counter()
                result=solve_relaxed_mot_lp(p,side=side,delta=delta)
                elapsed=time.perf_counter()-tic
                check=solve_relaxed_bound(p,delta=delta,side=side)
                if abs(result.price-check['price'])>1e-8:raise RuntimeError('independent LP disagreement')
                records.append(dict(problem=name,delta=delta,side=side,price=result.price,
                                    l1_drift=result.martingale_l1,row_inf=result.row_residual_inf,
                                    col_inf=result.column_residual_inf,budget_excess=result.budget_excess,
                                    seconds=elapsed, independent_lp_abs_diff=abs(result.price-check['price'])))
    with open(OUT/'week15_relaxation_vs_exact.csv','w',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    # Exact vs relaxed bound on the same fixed finite feasible marginals.
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    for name,p in cases.items():
        subset=[r for r in records if r['problem']==name]
        for side,style in [('lower','-'),('upper','--')]:
            a=[r for r in subset if r['side']==side]
            ax.plot([r['delta'] for r in a],[r['price'] for r in a],
                    linestyle=style,marker='o',markersize=3,label=f'{name}: {side}')
    ax.set_xlabel('Martingale drift budget δ (L1, finite LP)')
    ax.set_ylabel('Payoff expectation (normalized units)')
    ax.set_title('Relaxing the martingale constraint widens finite-state bounds')
    ax.legend(fontsize=8)
    ax.grid(True,alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/'week15_relaxation_effect.png',dpi=160)
    plt.close(fig)

    # Source's unconstrained entropic dual on a tiny problem at inverse entropy η.
    # This is NOT SNS. L-BFGS is only an independent optimizer for audit purposes.
    p=cases['toy_3x5']; delta=.04
    rows=[]
    for eta in (5.,10.,20.,40.,80.):
        dual=TangRelaxedEntropyDual(p,delta=delta,eta=eta)
        def fun(z):
            ev=dual.evaluate(z)
            return -ev.value,-ev.gradient
        t=time.perf_counter()
        opt=minimize(fun,np.zeros(dual.dimension),method='L-BFGS-B',jac=True,
                     options={'maxiter':1500,'ftol':1e-14,'gtol':1e-9,'maxls':50})
        ev=dual.evaluate(opt.x)
        drift=float(np.abs((ev.P*(p.y[None,:]-p.x[:,None])).sum(axis=1)).sum())
        lp=solve_relaxed_mot_lp(p,side='lower',delta=delta)
        rows.append(dict(eta=eta,entropy_strength=1/eta,iterations=opt.nit,
                         optimization_flag=bool(opt.success),gradient_inf=float(np.max(np.abs(ev.gradient))),
                         mass_error=float(np.max(np.abs(ev.P.sum(axis=1)-p.mu))),
                         drift_l1=drift,finite_lp_lower=lp.price,
                         entropic_coupling_payoff=float(np.sum(ev.P*p.payoff)),seconds=time.perf_counter()-t))
    with open(OUT/'week15_tang_dual_small_case.csv','w',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print('Finite LP benchmark:')
    for name in cases:
        p=cases[name]
        lo=solve_exact_bound(p,'lower')['price']; up=solve_exact_bound(p,'upper')['price']
        print(name, 'exact finite prices:',f'[{lo:.9f}, {up:.9f}]')
    print('Tang entropy dual small-case diagnostic (NOT SNS):')
    for row in rows:
        print('eta=%3d payoff=%.9f drift=%.6f grad_inf=%.2g' %
              (row['eta'],row['entropic_coupling_payoff'],row['drift_l1'],row['gradient_inf']))
    print('Created', OUT/'week15_relaxation_vs_exact.csv')

if __name__=='__main__':main()
