"""Week 6: continuous GBM -> martingale-preserving quantization -> MOT bounds.

Reproduction (run from repo root):
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/06_continuous_marginals.py

This computes exact finite-state LP extrema, NOT exact continuous-marginal MOT
extrema. The quantized model's pricing convergence has a separate proof based
on conditional Jensen and an explicit L2 coupling error, not on LP stability.
"""
from __future__ import annotations
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from mot_finance.week6 import (quantized_gbm_mot, gbm_quantization_moment_summary,
                                  gbm_quantized_cash_increment_summary)
from mot_finance.core import (DiscreteMOT, solve_exact_bound, convex_order_diagnostics,
                              feasibility_diagnostics)
from mot_finance.entropic import solve_entropic_bound
from mot_finance.week4 import dual_hedge_from_potentials, entropy
from mot_finance.week5 import variance_given_x

OUT=Path(__file__).resolve().parents[1]/'results'
OUT.mkdir(exist_ok=True)
GRID_SIZES=(2,4,8,12,16,24,32)
STRIKES=(1.,1.1)
ENTROPIC_SIZES=(4,8,16,24,32)
ENTROPY_BUDGET=0.003


def save_csv(name: str, rows: list[dict]):
    if not rows: return
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'WROTE {name} [{len(rows)} rows]',flush=True)


def compute_lp_study():
    results=[]; cache={}
    for k in STRIKES:
        for n in GRID_SIZES:
            model=quantized_gbm_mot(n,strike_ratio=k)
            p=model.problem
            d=feasibility_diagnostics(p,p.witness)
            assert convex_order_diagnostics(p)['passes']
            assert d['martingale_conditional_residual_inf']<2e-12
            start=perf_counter()
            lo=solve_exact_bound(p,'lower',highs_feasibility_tolerance=1e-10)
            hi=solve_exact_bound(p,'upper',highs_feasibility_tolerance=1e-10)
            elapsed=perf_counter()-start
            if not (lo['price']-1e-8 <= model.model_price <= hi['price']+1e-8):
                raise AssertionError('same-marginal MOT interval excludes witness model price')
            low_slack=float(np.sum(p.witness*(p.payoff-lo['hedge_payoff'])))
            high_slack=float(np.sum(p.witness*(hi['hedge_payoff']-p.payoff)))
            if max(abs(low_slack-(model.model_price-lo['price'])),
                   abs(high_slack-(hi['price']-model.model_price)))>2e-8:
                raise AssertionError('hedging P&L identity failed')
            qmodel=variance_given_x(p,p.witness)
            expected_normalized=np.exp(.23**2*.5)-1.
            normalized_var=float(np.mean(qmodel/(p.x**2)))
            # All first states have the same normalized variance because
            # Y_n = X_n*M_n with M_n independent of X_n.
            if np.max(np.abs(qmodel/p.x**2-normalized_var))>1e-10:
                raise AssertionError('discrete GBM increment variance not state independent')
            row=dict(n=n,strike_ratio=k,first_support=n,terminal_support=len(p.y),
                 coupling_entries=p.payoff.size,model_price=model.model_price,
                 continuous_BS_price=model.analytic_continuous_price,
                 continuous_minus_discrete_model=model.analytic_continuous_price-model.model_price,
                 model_Lipschitz_error_ceiling=model.payoff_error_bound,
                 W2_early_coupling_bound=model.x_l2_error_bound,
                 W2_late_coupling_bound=model.y_l2_error_bound,
                 LP_lower=lo['price'],LP_upper=hi['price'],LP_interval_width=hi['price']-lo['price'],
                 model_minus_LP_lower=model.model_price-lo['price'],
                 LP_upper_minus_model=hi['price']-model.model_price,
                 LP_dual_lower_slack_min=lo['hedge_slack_min'],
                 LP_dual_upper_slack_min=hi['hedge_slack_min'],
                 model_expected_lower_hedge_slack=low_slack,
                 model_expected_upper_hedge_slack=high_slack,
                 normalized_conditional_variance_model=normalized_var,
                 normalized_conditional_variance_continuous=expected_normalized,
                 LP_total_seconds=elapsed,
                 witness_conditional_residual=d['martingale_conditional_residual_inf'],
                 convex_order_min_call_spread=convex_order_diagnostics(p)['min_call_spread'])
            results.append(row)
            cache[k,n]=(model,lo,hi)
            print(f'LP k={k:1.2f}, n={n:2d}, {n}x{len(p.y)}, '
                  f'[{lo["price"]:.8f}, {hi["price"]:.8f}], '
                  f'model={model.model_price:.8f} [{elapsed:.2f}s]',flush=True)
    save_csv('week6_gbm_discrete_mot_bounds.csv',results)
    return results,cache


def compute_model_convergence():
    rows=[]
    for k in STRIKES:
        for n in (2,4,8,16,32,64,128,256,512,1024):
            z=gbm_quantization_moment_summary(n,strike_ratio=k)
            z['strike_ratio']=k
            rows.append(z)
    save_csv('week6_continuous_model_convergence.csv',rows)
    return rows


def compute_entropic(cache):
    rows=[]; selected={}
    for k in STRIKES:
        for n in ENTROPIC_SIZES:
            model,lo,hi=cache[k,n]
            p=model.problem
            for policy,eps in [('fixed_0.015',0.015),
                               ('entropy_ceiling_0.003',ENTROPY_BUDGET/min(entropy(p.mu),entropy(p.nu)))]:
                for side,lp in [('lower',lo),('upper',hi)]:
                    start=perf_counter()
                    res=solve_entropic_bound(p,side,float(eps),method='newton_cg',
                       maxiter=360,gtol=1e-8,column_tol=1e-8,conditional_tol=5e-6)
                    elapsed=perf_counter()-start
                    d=res['diagnostics']
                    passes=bool(res['dual_gradient_inf']<=1e-8+1e-12 and
                                d['column_residual_inf']<=1e-8+1e-12 and
                                d['martingale_conditional_residual_inf']<=5e-6+1e-12)
                    hedge=dual_hedge_from_potentials(p,side,res['potentials'])
                    signed_bias=(1 if side=='lower' else -1)*(res['price']-lp['price'])
                    if not passes:
                        raise AssertionError(f'entropic feasibility not met for {(k,n,policy,side)}: {d}')
                    if signed_bias < -1e-6:
                        raise AssertionError('entropic objective below exact discrete LP optimum')
                    if side=='lower' and hedge['financial_price_bound']>lp['price']+1e-7:
                        raise AssertionError('lower hedging inequality invalid')
                    if side=='upper' and hedge['financial_price_bound']<lp['price']-1e-7:
                        raise AssertionError('upper hedging inequality invalid')
                    row=dict(strike_ratio=k,n=n,terminal_support=len(p.y),
                       side=side,epsilon_policy=policy,epsilon=float(eps),
                       analytic_entropy_bias_ceiling=float(eps*min(entropy(p.mu),entropy(p.nu))),
                       LP_exact_finite_price=lp['price'],entropy_selected_expected_payoff=res['price'],
                       signed_payoff_bias=signed_bias,dual_hedge_outer_price=hedge['financial_price_bound'],
                       hedge_slack_min=hedge['hedge_slack_min'],
                       newton_iterations=res['iterations'],hessian_vector_products=res['hessian_vector_products'],
                       runtime_sec=elapsed,dual_gradient_inf=res['dual_gradient_inf'],
                       column_residual_inf=d['column_residual_inf'],
                       conditional_martingale_residual_inf=d['martingale_conditional_residual_inf'],
                       physical_tolerances_pass=passes)
                    rows.append(row)
                    if k==1. and n==16 and policy=='entropy_ceiling_0.003':
                        selected[side]=dict(p=p,res=res,model=model)
                    print(f'ENT k={k:.2f} n={n} {policy} {side} '
                          f'bias={signed_bias:.7f} / ceil={eps*min(entropy(p.mu),entropy(p.nu)):.5f}, '
                          f'iter={res["iterations"]}, pass={passes}',flush=True)
    save_csv('week6_entropic_vs_exact_bounds.csv',rows)
    return rows,selected



def compute_cash_increment_study():
    """Non-homogeneous payoff checks BOTH time grids, with independent integral."""
    rows=[]
    for n in (2,4,8,12,16,24,32):
        m=quantized_gbm_mot(n)
        p=m.problem
        cash_strike=.04
        cost=np.maximum(p.y[None,:]-p.x[:,None]-cash_strike,0.)
        cash_problem=DiscreteMOT(p.x,p.y,p.mu,p.nu,cost,p.witness)
        model_price=float(np.sum(p.witness*cost))
        benchmark=gbm_quantized_cash_increment_summary(n,cash_strike=cash_strike)
        if abs(model_price-benchmark['model_price'])>1e-12:
            raise AssertionError('independent tensor calculation disagrees with MOT witness')
        lo=solve_exact_bound(cash_problem,'lower',highs_feasibility_tolerance=1e-10)
        hi=solve_exact_bound(cash_problem,'upper',highs_feasibility_tolerance=1e-10)
        if not lo['price']-1e-8 <= model_price <= hi['price']+1e-8:
            raise AssertionError('cash increment model outside finite MOT interval')
        rows.append(dict(n=n,cash_strike=cash_strike,
              model_price=model_price,
              independent_continuous_price=benchmark['independent_continuous_price'],
              model_price_error=benchmark['nonnegative_error'],
              finite_LP_lower=lo['price'],finite_LP_upper=hi['price'],
              entries=cash_problem.payoff.size))
        print(f'CASH n={n} k={cash_strike}: model={model_price:.8f}, '
              f'analytic_integral={benchmark["independent_continuous_price"]:.8f}',flush=True)
    save_csv('week6_cash_increment_option.csv',rows)
    high=[]
    for n in (2,4,8,16,32,64,128,256,512,1024):
        high.append(gbm_quantized_cash_increment_summary(n,cash_strike=.04))
    save_csv('week6_cash_increment_continuous_convergence.csv',high)
    return rows,high


def make_plots(lp_rows,model_rows,ent_rows,selected,cash_rows,cash_high):
    plt.rcParams.update({'font.size':10})
    fig, ax=plt.subplots(1,2,figsize=(12.5,4.7))
    for ia,k in enumerate(STRIKES):
        dat=sorted([r for r in model_rows if r['strike_ratio']==k],key=lambda r:r['n'])
        ax[ia].loglog([r['n'] for r in dat],
                 [max(r['model_price_error'],1e-16) for r in dat],
                 'o-',label='Analytic BS − projected-model call')
        ax[ia].loglog([r['n'] for r in dat],
                 [r['payoff_lipschitz_error_bound'] for r in dat],
                 's--',label='Guaranteed Lipschitz error ceiling')
        ax[ia].set(xlabel='Number of quantile bins per Brownian increment',
               ylabel='Nonnegative forward-start pricing error',
               title=f'Continuous Black–Scholes approximation: strike ratio {k:g}')
        ax[ia].grid(alpha=.3);ax[ia].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'week6_continuous_price_convergence.png',dpi=190);plt.close(fig)

    fig, ax=plt.subplots(1,2,figsize=(12.5,4.7))
    for ia,k in enumerate(STRIKES):
        dat=sorted([r for r in lp_rows if r['strike_ratio']==k],key=lambda r:r['n'])
        n=[r['n'] for r in dat]
        ax[ia].plot(n,[r['LP_lower'] for r in dat],'v-',label='Exact finite-grid LP lower')
        ax[ia].plot(n,[r['model_price'] for r in dat],'o-',label='Quantized model price')
        ax[ia].plot(n,[r['LP_upper'] for r in dat],'^-',label='Exact finite-grid LP upper')
        ax[ia].axhline(dat[0]['continuous_BS_price'],ls='--',color='gray',
                       label='Continuous BS price (different marginals)')
        ax[ia].set(xlabel='Number of quantile bins per Brownian increment',
                   ylabel='Undiscounted forward-start call price',
                   title=f'Robust LP interval for SAME finite marginals: k={k:g}')
        ax[ia].grid(alpha=.3);ax[ia].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'week6_finite_grid_robust_bounds.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.8))
    dat=sorted([r for r in model_rows if r['strike_ratio']==1.],key=lambda r:r['n'])
    ns=[r['n'] for r in dat]
    ax.loglog(ns,[r['x_w2_coupling_bound'] for r in dat],'o-',label='W₂ upper bound: first-date marginal')
    ax.loglog(ns,[r['y_w2_coupling_bound'] for r in dat],'s-',label='W₂ upper bound: second-date marginal')
    ax.set(xlabel='Number of quantile bins',ylabel='L² coupling error / W₂ upper bound',
           title='Analytical marginal discretization errors')
    ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'week6_log_normal_marginal_errors.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(12.5,4.7))
    for ia,side in enumerate(('lower','upper')):
        for policy,marker in [('fixed_0.015','o-'),('entropy_ceiling_0.003','s--')]:
            data=sorted([r for r in ent_rows if r['strike_ratio']==1. and r['side']==side
                         and r['epsilon_policy']==policy],key=lambda r:r['n'])
            ax[ia].plot([r['n'] for r in data], [r['signed_payoff_bias'] for r in data],
                        marker,label=policy.replace('_',' '))
        ax[ia].set(xlabel='Number of quantile bins',ylabel='Signed payoff bias vs finite-grid LP',
                   title=f'Entropic {side} pricing error (fixed finite-grid target)')
        ax[ia].grid(alpha=.3);ax[ia].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'week6_entropic_pricing_bias.png',dpi=190);plt.close(fig)

    if len(selected)==2:
        p=selected['lower']['p'];model=selected['lower']['model']
        fig,ax=plt.subplots(figsize=(8,4.6))
        ax.plot(p.x,variance_given_x(p,p.witness),'o-',label='Quantized GBM witness')
        for side,marker in [('lower','s--'),('upper','^--')]:
            ax.plot(p.x,variance_given_x(p,selected[side]['res']['pi']),marker,
                    label=f'Entropic {side} extremal coupling')
        ax.set(xlabel='First-date state X',ylabel='Conditional variance Var(Y | X=x)',
               title='Different martingale couplings, same marginals (n=16)')
        ax.grid(alpha=.3);ax.legend()
        fig.tight_layout();fig.savefig(OUT/'week6_conditional_variance.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(12.5,4.7))
    dat=sorted(cash_rows,key=lambda r:r['n'])
    n=[r['n'] for r in dat]
    ax[0].plot(n,[r['finite_LP_lower'] for r in dat],'v-',label='Exact finite-grid lower')
    ax[0].plot(n,[r['model_price'] for r in dat],'o-',label='Projected GBM model')
    ax[0].plot(n,[r['finite_LP_upper'] for r in dat],'^-',label='Exact finite-grid upper')
    ax[0].axhline(dat[0]['independent_continuous_price'],ls='--',color='gray',
                label='Independent 1D BS integral (different marginals)')
    ax[0].set(xlabel='Number of bins per Gaussian increment',
              ylabel='Price of (Y-X-0.04)+',title='Non-homogeneous cash-increment payoff')
    ax[0].grid(alpha=.3);ax[0].legend(fontsize=8)
    ax[1].loglog([r['n'] for r in cash_high],
                 [max(r['nonnegative_error'],1e-16) for r in cash_high],
                 'o-',label='Continuous BS quadrature − discrete model price')
    ax[1].set(xlabel='Number of bins per Gaussian increment',
              ylabel='Nonnegative pricing error',title='Joint-model convergence without homogeneity')
    ax[1].grid(alpha=.3);ax[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'week6_cash_increment_validation.png',dpi=190);plt.close(fig)


def main():
    t0=perf_counter()
    lp,cache=compute_lp_study()
    model=compute_model_convergence()
    entropy_rows,selected=compute_entropic(cache)
    cash_rows,cash_high=compute_cash_increment_study()
    make_plots(lp,model,entropy_rows,selected,cash_rows,cash_high)
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             mpl=matplotlib.__version__,total_seconds=perf_counter()-t0,
             finite_grid_lp_cases=len(lp),entropic_cases=len(entropy_rows),
             continuous_model_cases=len(model),cash_LP_cases=len(cash_rows),
             cash_continuous_cases=len(cash_high),
             entropic_cases_passing=sum(int(r['physical_tolerances_pass']) for r in entropy_rows))
    (OUT/'WEEK6_ENVIRONMENT.json').write_text(json.dumps(env,indent=2)+'\n',encoding='utf-8')
    print('SUMMARY',json.dumps(env,indent=2),flush=True)


if __name__=='__main__':
    main()
