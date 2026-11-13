"""Week 7: certified-in-exact-arithmetic continuum outer enclosures.

Run with PYTHONPATH=src python experiments/07_continuum_outer_enclosures.py
Produces CSV + 3 figures. For numeric LPs, reports floating-point dual residuals
and gaps; does not claim a machine-verified interval arithmetic certificate.
"""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mot_finance.week7 import (lognormal_barycentric_bins,continuous_outer_interval,
                               outer_bound_problem,QuantizedLognormal)
from mot_finance.core import convex_order_diagnostics, solve_exact_bound
from mot_finance.week5 import forward_start_black_scholes_price
from mot_finance.week6 import black_scholes_cash_increment_price

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
S0=1.; SIGMA=.23; T1=.5;T2=1.


def record(n1,n2,kind,strike,t1,t2,continuous_price=None):
    e=lognormal_barycentric_bins(n1,S0,SIGMA,t1)
    l=lognormal_barycentric_bins(n2,S0,SIGMA,t2)
    t=time.perf_counter()
    out=continuous_outer_interval(e,l,payoff_kind=kind,strike=strike)
    elapsed=time.perf_counter()-t
    p=outer_bound_problem(e,l,payoff_kind=kind,strike=strike)
    diag=convex_order_diagnostics(p)
    if continuous_price is not None:
        assert out['lower_outer']-1e-8 <= continuous_price <= out['upper_outer']+1e-8
    lo=out['lower'];up=out['upper']
    return dict(n_source=n1,n_target=n2,payoff=kind,strike=strike,t1=t1,t2=t2,
                continuous_model_price=continuous_price,
                outer_lower=out['lower_outer'],outer_upper=out['upper_outer'],
                outer_width=out['upper_outer']-out['lower_outer'],
                relaxed_lower=lo['price'],relaxed_upper=up['price'],
                e_x=out['early_l1'],e_y=out['late_l1'],delta=out['epsilon_martingale'],
                payoff_transport_allowance=out['payoff_error'],
                lp_duality_gap_lower=lo['primal_dual_gap'],lp_duality_gap_upper=up['primal_dual_gap'],
                mass_error_inf=max(lo['diagnostics']['row_inf'],lo['diagnostics']['col_inf'],
                                   up['diagnostics']['row_inf'],up['diagnostics']['col_inf']),
                max_martingale_l1=max(lo['diagnostics']['martingale_l1'],up['diagnostics']['martingale_l1']),
                min_convex_order_call_spread=diag['min_call_spread'],
                discrete_convex_order=diag['passes'],
                runtime_seconds=elapsed)


def run():
    sizes=[4,8,16,32,48,64,96]
    price1=forward_start_black_scholes_price(S0,SIGMA,T2-T1,1.)
    price2=black_scholes_cash_increment_price(S0,SIGMA,T1,T2,.04)
    rows=[]
    for n in sizes:
        for kind,strike,price in [('forward_start',1.,price1),('increment',.04,price2)]:
            row=record(n,n,kind,strike,T1,T2,price)
            rows.append(row)
            print(f'{kind:14s} {n:3d}: [{row["outer_lower"]:.8f}, {row["outer_upper"]:.8f}], '
                  f'width={row["outer_width"]:.6f}, delta={row["delta"]:.6f}')
    filename=OUT/'week7_continuum_outer_enclosures.csv'
    with filename.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    # An exact, nontrivial control family: X=constant=1, T1=0.
    # Its continuous robust lower and upper are BOTH the Black-Scholes call value.
    exact=forward_start_black_scholes_price(1.,SIGMA,1.,1.)
    atom=QuantizedLognormal(np.array([1.]),np.array([1.]),0.,1.,1.)
    atom_rows=[]
    for n in sizes:
        l=lognormal_barycentric_bins(n,S0,SIGMA,1.)
        v=continuous_outer_interval(atom,l,payoff_kind='increment',strike=0.)
        assert v['lower_outer']-1e-10 <=exact<=v['upper_outer']+1e-10
        atom_rows.append(dict(n_terminal=n,exact_continuum_mot_price=exact,
                              outer_lower=v['lower_outer'],outer_upper=v['upper_outer'],
                              outer_width=v['upper_outer']-v['lower_outer'],
                              terminal_quantization_l1=l.l1_error))
    with (OUT/'week7_known_exact_robust_bound.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(atom_rows[0]));writer.writeheader();writer.writerows(atom_rows)

    # Stress test: same marginal, different discretisations -> convex-order failure.
    src=lognormal_barycentric_bins(16,S0,SIGMA,.5)
    dst=lognormal_barycentric_bins(4,S0,SIGMA,.5)
    q=outer_bound_problem(src,dst)
    co=convex_order_diagnostics(q)
    assert not co['passes']
    exact_infeasible=False
    try:
        solve_exact_bound(q,'lower')
    except RuntimeError:
        exact_infeasible=True
    if not exact_infeasible:
        raise AssertionError('expected convex-order-invalid LP to be infeasible')
    v=continuous_outer_interval(src,dst)
    assert v['lower_outer']<=0<=v['upper_outer']
    stress=dict(n_source=16,n_target=4,continuous_marginals='identical lognormal',
                true_exact_continuous_robust_price=0.,
                min_discrete_convex_order_spread=co['min_call_spread'],
                exact_finite_mot_infeasible=exact_infeasible,
                relaxed_lp_feasible=True,delta=v['epsilon_martingale'],
                outer_lower=v['lower_outer'],outer_upper=v['upper_outer'])
    (OUT/'week7_convex_order_stress.json').write_text(json.dumps(stress,indent=2)+'\n')

    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    for ax,(kind,strike,price,title) in zip(axes,[('forward_start',1.,price1,'Forward-start call'),
                                                  ('increment',.04,price2,'Cash-increment call')]):
        rr=[r for r in rows if r['payoff']==kind]
        nn=[r['n_source'] for r in rr]
        ax.plot(nn,[r['outer_lower'] for r in rr],marker='o',label='Continuum outer lower')
        ax.plot(nn,[r['outer_upper'] for r in rr],marker='o',label='Continuum outer upper')
        ax.axhline(price,linestyle='--',label='Black–Scholes model price')
        ax.set(title=title,xlabel='Quantile bins per marginal',ylabel='Normalized payoff price')
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(OUT/'week7_continuum_outer_intervals.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.5,4.5))
    ax.loglog(sizes,[r['outer_width'] for r in rows if r['payoff']=='forward_start'],marker='o',label='Nondegenerate continuum enclosure width')
    ax.loglog(sizes,[r['outer_width'] for r in atom_rows],marker='s',label='Known-exact robust problem: width')
    ax.loglog(sizes,[r['terminal_quantization_l1'] for r in atom_rows],linestyle=':',label='Terminal L1 quantization error')
    ax.set(xlabel='Quantile bins n',ylabel='Error / enclosure width',title='What converges, and what remains unknown')
    ax.grid(alpha=.3,which='both');ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'week7_error_and_width.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(sizes,[r['payoff_transport_allowance'] for r in rows if r['payoff']=='forward_start'],marker='o',label='Payoff transport allowance')
    ax.plot(sizes,[r['delta'] for r in rows if r['payoff']=='forward_start'],marker='s',label='Permitted total martingale defect δ')
    ax.set(xlabel='Quantile bins n',ylabel='Exact first-moment allowance',title='Analytical discretisation budgets')
    ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(OUT/'week7_quantization_budgets.png',dpi=190);plt.close(fig)

    # This O(n) independent check can extend far beyond affordable n^2 LP grids.
    # It verifies that the mathematical discretisation budgets themselves vanish.
    quant_rows=[]
    for n in [4,8,16,32,64,96,128,256,512,1024,2048,4096]:
        qx=lognormal_barycentric_bins(n,S0,SIGMA,T1)
        qy=lognormal_barycentric_bins(n,S0,SIGMA,T2)
        quant_rows.append(dict(n=n,e_x=qx.l1_error,e_y=qy.l1_error,
                               total_lipschitz_allowance=qx.l1_error+qy.l1_error,
                               martingale_budget=qy.l1_error))
    with (OUT/'week7_quantization_asymptotic.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(quant_rows[0]));writer.writeheader();writer.writerows(quant_rows)

    summary=dict(number_main_cases=len(rows),number_exact_control_cases=len(atom_rows),
                 max_primal_dual_gap=max(max(abs(r['lp_duality_gap_lower']),abs(r['lp_duality_gap_upper'])) for r in rows),
                 maximum_marginal_residual=max(r['mass_error_inf'] for r in rows),
                 black_scholes_forward_start_price=price1,black_scholes_cash_increment_price=price2,
                 exact_atm_single_start_robust_price=exact,
                 stress=stress)
    (OUT/'WEEK7_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
