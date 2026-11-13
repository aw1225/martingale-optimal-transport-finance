"""Week 9: theorem-backed halved payoff allowance and budget-conscious tangents.

Run: OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/09_projection_and_cut_placement.py
All reported prices are numerically evaluated LP/dual bounds, not interval-arithmetic certificates.
"""
from __future__ import annotations
import csv,json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mot_finance.week7 import lognormal_barycentric_bins,continuous_outer_interval
from mot_finance.week9 import improved_global_interval,improved_lifted_interval,mass_adapted_fractions
from mot_finance.week5 import forward_start_black_scholes_price
from mot_finance.week6 import black_scholes_cash_increment_price

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results';RESULTS.mkdir(exist_ok=True)
S0=1.;SIG=.23;T1=.5;T2=1.
SIZES=(4,8,16,24,32,48)
KINDS=(('increment',.04),('forward_start',1.))
METHODS=('global','median','mass-1','mass-3','5-cut')

def run():
    records=[]
    for n in SIZES:
        early=lognormal_barycentric_bins(n,s0=S0,volatility=SIG,maturity=T1)
        late=lognormal_barycentric_bins(n,s0=S0,volatility=SIG,maturity=T2)
        for kind,strike in KINDS:
            model=(black_scholes_cash_increment_price(S0,SIG,T1,T2,strike) if kind=='increment'
                   else forward_start_black_scholes_price(S0,SIG,T2-T1,strike))
            for method in METHODS:
                t0=time.perf_counter()
                if method=='global':
                    obj=improved_global_interval(early,late,payoff_kind=kind,strike=strike)
                    lower=obj['lower_outer'];upper=obj['upper_outer']
                    lpdlo=obj['lower']['dual']['signed_dual_bound'];lpdup=-obj['upper']['dual']['signed_dual_bound']
                    gap=max(abs(obj['lower']['primal_dual_gap']),abs(obj['upper']['primal_dual_gap']))
                    neq=n*n+n; ncuts=2*n+1
                    violation=max(obj['lower']['diagnostics']['l1_budget_excess'],obj['upper']['diagnostics']['l1_budget_excess'])
                    eq=max(*(obj[s]['diagnostics'][v] for s in ('lower','upper') for v in ('row_inf','col_inf')))
                else:
                    fracs=mass_adapted_fractions(n,{'median':'median','mass-1':'1-cut','mass-3':'3-cut','5-cut':'5-cut'}[method])
                    obj=improved_lifted_interval(early,late,payoff_kind=kind,strike=strike,
                                                fractions=fracs,volatility=SIG,maturity=T2,s0=S0)
                    lower=obj['lower_outer'];upper=obj['upper_outer']
                    lpdlo=obj['lower']['signed_dual_lower'];lpdup=-obj['upper']['signed_dual_lower']
                    gap=max(abs(obj[s]['duality_gap']) for s in ('lower','upper'))
                    neq=obj['n_variables'];ncuts=obj['n_inequalities']
                    violation=max(obj[s]['diagnostic']['ub_violation_max'] for s in ('lower','upper'))
                    eq=max(obj[s]['diagnostic']['eq_residual_inf'] for s in ('lower','upper'))
                secs=time.perf_counter()-t0
                original_allowance=early.l1_error*(1 if kind=='increment' else strike)+late.l1_error
                new_allowance=original_allowance/2
                oldwidth=lpdup-lpdlo+2*original_allowance
                newwidth=upper-lower
                if lower>model+3e-8 or upper<model-3e-8:
                    raise AssertionError(f'model price excluded at n={n}, kind={kind}, method={method}: {lower} {model} {upper}')
                if violation>2e-7 or eq>2e-7 or gap>3e-6:
                    raise AssertionError(f'LP inaccurate: n={n}, kind={kind}, method={method}, gap={gap}, eq={eq}, ub={violation}')
                row=dict(n=n,payoff=kind,strike=strike,method=method,
                         model_price=model,lower_outer=lower,upper_outer=upper,
                         old_width=oldwidth,new_width=newwidth,relative_width_saving=(oldwidth-newwidth)/oldwidth,
                         finite_lp_interval_width=lpdup-lpdlo,
                         old_analytic_share=2*original_allowance,new_analytic_share=2*new_allowance,
                         runtime_s=secs,n_variables=neq,n_inequalities=ncuts,
                         max_numerical_dual_gap=gap,max_equality_residual=eq,max_inequality_residual=violation)
                records.append(row)
                print(f'{kind:13s} n={n:2d} {method:7s} width old={oldwidth:.7f} new={newwidth:.7f} time={secs:.3f}s',flush=True)
    with (RESULTS/'week9_projection_and_cut_placement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    lookup={(r['n'],r['payoff'],r['method']):r for r in records}
    for n in SIZES:
        for kind,_ in KINDS:
            glob=lookup[n,kind,'global']
            for method in METHODS[1:]:
                rr=lookup[n,kind,method]
                if rr['new_width']>glob['new_width']+1e-7:
                    raise AssertionError('lifted LP gives looser width than original LP')
    # 2 plots without chosen colours. First: analytic improvement independent of LP method.
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.5))
    for ax,(kind,_) in zip(axes,KINDS):
        old=[lookup[n,kind,'5-cut']['old_width'] for n in SIZES]
        new=[lookup[n,kind,'5-cut']['new_width'] for n in SIZES]
        ax.plot(SIZES,old,'o-',label='Week 8: standard Lipschitz buffer')
        ax.plot(SIZES,new,'s-',label='Week 9: mean-preserving call buffer')
        ax.set(title=kind,xlabel='Quantile bins / marginal',ylabel='Continuous-price outer width')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(RESULTS/'week9_projection_improvement.png',dpi=185);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.5))
    for ax,(kind,_) in zip(axes,KINDS):
        for method in METHODS:
            vals=[lookup[n,kind,method] for n in SIZES]
            ax.plot(SIZES,[r['new_width'] for r in vals],marker='o',label=method)
        ax.set(title=kind,xlabel='Quantile bins / marginal',ylabel='Continuous-price outer width')
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(RESULTS/'week9_cut_placement_widths.png',dpi=185);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,5))
    for method in METHODS:
        vals=[lookup[n,'increment',method] for n in SIZES]
        ax.plot(SIZES,[r['runtime_s'] for r in vals],marker='o',label=method)
    ax.set(xlabel='Quantile bins / marginal',ylabel='Two LP solve times (seconds)',title='Cut placement: computation versus resolution',yscale='log')
    ax.grid(alpha=.25,which='both');ax.legend();fig.tight_layout()
    fig.savefig(RESULTS/'week9_cut_placement_runtime.png',dpi=185);plt.close(fig)
    summary={'n_cases':len(records),'sizes':SIZES,'methods':METHODS,'payoffs':[k for k,_ in KINDS],
             'max_numerical_dual_gap':max(r['max_numerical_dual_gap'] for r in records),
             'max_eq_residual':max(r['max_equality_residual'] for r in records),
             'largest_grid':{kind:{method:lookup[48,kind,method] for method in METHODS} for kind,_ in KINDS}}
    (RESULTS/'WEEK9_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'n_cases':summary['n_cases'],'largest_grid':{kind:{m:round(v['new_width'],7) for m,v in d.items()} for kind,d in summary['largest_grid'].items()}},indent=2))
    return records
if __name__=='__main__':run()
