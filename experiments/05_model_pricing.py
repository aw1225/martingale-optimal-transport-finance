"""Week 5: risk-neutral model prices inside same-marginal robust MOT bounds.

Run: OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/05_model_pricing.py

Important: the analytic continuous-time Black--Scholes forward-start price is
not obliged to lie inside a finite CRR MOT interval; they have different
marginals. Only the CRR *model price* is directly comparable to those bounds.
"""
from __future__ import annotations
import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mot_finance.core import solve_exact_bound, convex_order_diagnostics, feasibility_diagnostics
from mot_finance.entropic import solve_entropic_bound
from mot_finance.week5 import (
    crr_two_maturity_benchmark, forward_start_black_scholes_price,
    heston_scenario_benchmark, variance_given_x,
)
from mot_finance.week4 import dual_hedge_from_potentials

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)


def write_csv(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print('saved',name,len(rows),'rows',flush=True)


def evaluate_model(model):
    p=model.problem
    checks=feasibility_diagnostics(p,p.witness)
    if checks['martingale_conditional_residual_inf']>1e-10 or not convex_order_diagnostics(p)['passes']:
        raise AssertionError('model witness infeasible')
    t0=perf_counter()
    lo=solve_exact_bound(p,'lower',highs_feasibility_tolerance=1e-10);hi=solve_exact_bound(p,'upper',highs_feasibility_tolerance=1e-10)
    elapsed=perf_counter()-t0
    model_price=model.model_price
    if not (lo['price']-1e-9<=model_price<=hi['price']+1e-9):
        raise AssertionError('model-specific price not enclosed by its OWN marginals')
    return dict(model=model.model_name,nx=len(p.x),ny=len(p.y),entries=p.payoff.size,
                model_price=model_price,exact_LP_lower=lo['price'],exact_LP_upper=hi['price'],
                interval_width=hi['price']-lo['price'],
                model_fraction_of_interval=(model_price-lo['price'])/(hi['price']-lo['price']),
                lower_hedge_slack_expectation=float(np.sum(p.witness*(p.payoff-lo['hedge_payoff']))),
                upper_hedge_slack_expectation=float(np.sum(p.witness*(hi['hedge_payoff']-p.payoff))),
                lower_gap=model_price-lo['price'],upper_gap=hi['price']-model_price,
                witness_col_error=checks['column_residual_inf'],
                witness_conditional_error=checks['martingale_conditional_residual_inf'],
                lp_seconds=elapsed),lo,hi


def entropic_sweep(model, lp_lo,lp_hi,eps_list=(.03,.015,.0075)):
    p=model.problem
    result=[]
    by_side={}
    for side,lp in [('lower',lp_lo),('upper',lp_hi)]:
        for eps in eps_list:
            start=perf_counter()
            r=solve_entropic_bound(p,side,eps,method='newton_cg',maxiter=320,
                                   gtol=1e-8,column_tol=1e-8,conditional_tol=5e-6)
            seconds=perf_counter()-start
            diag=r['diagnostics']
            met=(r['dual_gradient_inf']<1e-8 and diag['column_residual_inf']<1e-8
                 and diag['martingale_conditional_residual_inf']<5e-6)
            h=dual_hedge_from_potentials(p,side,r['potentials'])
            model_var=model.model_conditional_variance
            ent_var=variance_given_x(p,r['pi'])
            row=dict(model=model.model_name,nx=len(p.x),ny=len(p.y),side=side,
                     epsilon=eps,model_price=model.model_price,
                     finite_grid_exact_LP_price=lp['price'],
                     entropy_selected_payoff=r['price'],
                     entropy_price_bias_signed=(1 if side=='lower' else -1)*(r['price']-lp['price']),
                     dual_semi_static_hedge_price=h['financial_price_bound'],
                     hedge_slack_min=h['hedge_slack_min'],
                     model_v_entropy_cond_variance_mean_abs_diff=float(np.sum(p.mu*np.abs(model_var-ent_var))),
                     model_v_entropy_cond_variance_max_diff=float(np.max(np.abs(model_var-ent_var))),
                     solver_iterations=r['iterations'],hessian_vector_products=r['hessian_vector_products'],
                     runtime_seconds=seconds,gradient_inf=r['dual_gradient_inf'],
                     marginal_residual_inf=diag['column_residual_inf'],
                     martingale_conditional_residual_inf=diag['martingale_conditional_residual_inf'],
                     independent_tolerances_pass=met,solver_success=r['success'])
            result.append(row)
            by_side[side,eps]=r
            print(f'{model.model_name} {len(p.x)}x{len(p.y)} {side} eps={eps} '
                  f'iter={r["iterations"]} pass={met} bias={row["entropy_price_bias_signed"]:.4g}',flush=True)
    return result,by_side


def black_scholes_experiment():
    all_rows=[];entropy_rows=[]; selected=None
    sigma=.23; s0=1.; tau=.5
    analytic=forward_start_black_scholes_price(s0,sigma,tau)
    for n in (2,4,6,8,12,16):
        model=crr_two_maturity_benchmark(n,n,s0=s0,volatility=sigma,t1=tau,t2=1.)
        row,lo,hi=evaluate_model(model)
        row.update(n_steps_first=n,n_steps_second=n,continuous_BS_analytic=analytic,
                   discrete_CRR_vs_continuous_BS=model.model_price-analytic,
                   continuous_BS_in_discrete_MOT_interval=(lo['price']<=analytic<=hi['price']))
        all_rows.append(row)
        if n in (2,4,8,12):
            ent,curves=entropic_sweep(model,lo,hi)
            for e in ent:e['n_steps']=n
            entropy_rows+=ent
            if n==8:selected=(model,curves)
    write_csv('week5_crr_vs_bs.csv',all_rows)
    write_csv('week5_crr_entropy.csv',entropy_rows)
    return all_rows,entropy_rows,selected


def stochastic_volatility_experiment():
    rows=[];entropy=[]
    for rho in (-.6,-.3,0.,.3,.6):
        model=heston_scenario_benchmark(rho=rho)
        row,lo,hi=evaluate_model(model)
        row['rho']=rho
        row['model_qualification']='finite two-step corrected Euler/scenario; not exact Heston marginals'
        rows.append(row)
        data,curves=entropic_sweep(model,lo,hi,eps_list=(.03,.01))
        for d in data:d['rho']=rho
        entropy.extend(data)
    write_csv('week5_stochastic_volatility.csv',rows)
    write_csv('week5_stochastic_volatility_entropy.csv',entropy)
    return rows,entropy


def plots(bs_rows,bs_ent, selected,heston_rows):
    plt.rcParams.update({'font.size':10})
    n=np.array([r['n_steps_first'] for r in bs_rows])
    fig,axs=plt.subplots(1,2,figsize=(12,4.3))
    axs[0].plot(n,[r['model_price'] for r in bs_rows],'o-',label='Discrete CRR model price')
    axs[0].axhline(bs_rows[0]['continuous_BS_analytic'],ls='--',color='black',label='Continuous Black–Scholes analytic')
    axs[0].set(xlabel='CRR steps per maturity interval',ylabel='Forward-start call price',title='Discrete model convergence to Black–Scholes')
    axs[0].legend(fontsize=8);axs[0].grid(alpha=.25)
    axs[1].plot(n,[r['exact_LP_lower'] for r in bs_rows],'v-',label='Exact CRR-marginal lower MOT')
    axs[1].plot(n,[r['model_price'] for r in bs_rows],'o-',label='Discrete CRR model price')
    axs[1].plot(n,[r['exact_LP_upper'] for r in bs_rows],'^-',label='Exact CRR-marginal upper MOT')
    axs[1].set(xlabel='CRR steps per maturity interval',ylabel='Finite-state payoff',title='Robust bounds for SAME marginal pair')
    axs[1].legend(fontsize=8);axs[1].grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/'week5_black_scholes_bounds.png',dpi=180);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(12,4.3))
    for side,color in [('lower','C0'),('upper','C1')]:
        v=[r for r in bs_ent if r['side']==side and r['n_steps']==8]
        v=sorted(v,key=lambda x:x['epsilon'])
        axs[0].plot([r['epsilon'] for r in v],[r['entropy_price_bias_signed'] for r in v],'o-',color=color,label=side)
    axs[0].set(xlabel='ε',ylabel='Signed payoff gap vs discrete LP',title='Entropy-price bias (9×17 CRR grid)')
    axs[0].legend();axs[0].grid(alpha=.3)
    model,results=selected
    x=model.problem.x
    axs[1].plot(x,model.model_conditional_variance,'ko-',label='True CRR conditional variance')
    for side,color in [('lower','C0'),('upper','C1')]:
        r=results[(side,.0075)]
        axs[1].plot(x,variance_given_x(model.problem,r['pi']),'x--',label=f'Entropy selected {side}',color=color)
    axs[1].set(xlabel='First maturity discounted stock X',ylabel='Var(Y | X)',title='Variance is NOT identified by vanilla marginals')
    axs[1].legend(fontsize=8);axs[1].grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/'week5_entropy_conditional_variance.png',dpi=180);plt.close(fig)

    hr=sorted(heston_rows,key=lambda z:z['rho'])
    rho=[z['rho'] for z in hr]
    fig,ax=plt.subplots(figsize=(7.7,4.5))
    ax.plot(rho,[z['exact_LP_lower'] for z in hr],'v-',label='Lower MOT bound')
    ax.plot(rho,[z['model_price'] for z in hr],'o-',label='Scenario-model price')
    ax.plot(rho,[z['exact_LP_upper'] for z in hr],'^-',label='Upper MOT bound')
    ax.set(xlabel='Stock/variance shock correlation ρ',ylabel='Forward-start call price',
           title='Finite Heston-inspired scenario model (not continuous Heston)')
    ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'week5_heston_scenario_bounds.png',dpi=180);plt.close(fig)


def main():
    bs,bsent,selected=black_scholes_experiment()
    h,hent=stochastic_volatility_experiment()
    plots(bs,bsent,selected,h)
    passed=sum(r['independent_tolerances_pass'] for r in bsent+hent)
    print('TOTAL_ENTROPIC_CASES',len(bsent)+len(hent),'PASSED',passed)
    print('BS_ANALYTIC',bs[0]['continuous_BS_analytic'])
    print('LATTICE_LAST',bs[-1])
    print('HESTON_MINUS',h[0]);print('HESTON_PLUS',h[-1])
    if passed!=len(bsent)+len(hent):
        raise RuntimeError('some entropy solves failed independent physical checks')

if __name__=='__main__':
    main()
