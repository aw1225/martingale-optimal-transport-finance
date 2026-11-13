"""Week 8: sharpen continuous-market outer enclosures with terminal-cell information.

Run: python experiments/08_lifted_outer_bounds.py
Comparison includes Week 7 global L1 relaxation versus a lifted LP enforcing
piecewise-linear outer capacity constraints on the hidden signed terminal
quantisation error in each cell. All prices are *floating-point numerical*
evaluations of exact-arithmetic outer inequalities.
"""
import csv
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mot_finance.week7 import lognormal_barycentric_bins,continuous_outer_interval
from mot_finance.week8 import lifted_outer_interval,CellCapacity
from mot_finance.week5 import forward_start_black_scholes_price
from mot_finance.week6 import black_scholes_cash_increment_price

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
S0=1.;SIG=.23;T1=.5;T2=1.
LEVELS={
 'global': (),
 '1 cut': (.5,),
 '3 cuts': (.25,.5,.75),
 '5 cuts': (.1,.25,.5,.75,.9),
}
SIZES=(4,8,16,24,32,48)


def run():
    rows=[]
    for n in SIZES:
        a=lognormal_barycentric_bins(n,s0=S0,volatility=SIG,maturity=T1)
        b=lognormal_barycentric_bins(n,s0=S0,volatility=SIG,maturity=T2)
        for kind,strike in [('increment',.04),('forward_start',1.)]:
            model=(black_scholes_cash_increment_price(S0,SIG,T1,T2,strike)
                   if kind=='increment' else forward_start_black_scholes_price(S0,SIG,T2-T1,strike))
            for label,fracs in LEVELS.items():
                t=time.perf_counter()
                if label=='global':
                    obj=continuous_outer_interval(a,b,payoff_kind=kind,strike=strike)
                    low=obj['lower_outer'];up=obj['upper_outer']
                    lp_gap=max(abs(obj['lower']['primal_dual_gap']),abs(obj['upper']['primal_dual_gap']))
                    nvars=n*n+n
                    ncons=2*n+1
                    max_eq=max(obj['lower']['diagnostics']['row_inf'],obj['upper']['diagnostics']['row_inf'],
                               obj['lower']['diagnostics']['col_inf'],obj['upper']['diagnostics']['col_inf'])
                    max_ub=max(obj['lower']['diagnostics']['l1_budget_excess'],obj['upper']['diagnostics']['l1_budget_excess'])
                else:
                    obj=lifted_outer_interval(a,b,payoff_kind=kind,strike=strike,fractions=fracs,
                                               s0=S0,volatility=SIG,maturity=T2)
                    low=obj['lower_outer'];up=obj['upper_outer']
                    lp_gap=max(abs(obj['lower']['duality_gap']),abs(obj['upper']['duality_gap']))
                    nvars=obj['lower']['n_variables'];ncons=obj['lower']['n_inequalities']
                    max_eq=max(obj['lower']['diagnostic']['eq_residual_inf'],obj['upper']['diagnostic']['eq_residual_inf'])
                    max_ub=max(obj['lower']['diagnostic']['ub_violation_max'],obj['upper']['diagnostic']['ub_violation_max'])
                elapsed=time.perf_counter()-t
                if low>model+1e-7 or up<model-1e-7:
                    raise AssertionError(f'continuous model price excluded: {n,kind,label,low,model,up}')
                if max_eq>1e-7 or max_ub>1e-7:
                    raise AssertionError(f'LP constraints not met: {n,kind,label,max_eq,max_ub}')
                row=dict(n=n,payoff=kind,strike=strike,relaxation=label,n_cuts=len(fracs),
                         lower_outer=low,upper_outer=up,width=up-low,continuous_model_price=model,
                         payoff_transport_allowance=(1 if kind=='increment' else strike)*a.l1_error+b.l1_error,
                         runtime_s=elapsed,n_variables=nvars,n_inequalities=ncons,
                         numerical_primal_dual_gap=lp_gap,max_eq_violation=max_eq,max_ub_violation=max_ub)
                rows.append(row)
                print(f'{kind:14s} n={n:2d} {label:7s} width={up-low:.7f} time={elapsed:.3f}s',flush=True)
    lookup={(r['n'],r['payoff'],r['relaxation']):r for r in rows}
    for n in SIZES:
        for kind in ('increment','forward_start'):
            ref=lookup[(n,kind,'global')]
            prev=ref['width']
            for label in ('1 cut','3 cuts','5 cuts'):
                rr=lookup[(n,kind,label)]
                if rr['width']>prev+3e-7:
                    raise AssertionError('nonmonotone outer envelopes')
                prev=rr['width']

    with (OUT/'week8_lifted_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    # Independent known-exact continuous-martingale stress case X=Y.
    src=lognormal_barycentric_bins(16,maturity=.5)
    tgt=lognormal_barycentric_bins(4,maturity=.5)
    old=continuous_outer_interval(src,tgt)
    new=lifted_outer_interval(src,tgt,maturity=.5)
    assert new['lower_outer']<=1e-8<=new['upper_outer']+1e-8
    assert new['lower_outer']>=old['lower_outer']-1e-8
    assert new['upper_outer']<=old['upper_outer']+1e-8
    stress=dict(case='X = Y, unequal quantile bin counts 16 and 4',
                true_continuous_robust_lower=0.,true_continuous_robust_upper=0.,
                old_outer=[old['lower_outer'],old['upper_outer']],
                lifted_outer=[new['lower_outer'],new['upper_outer']],
                old_width=old['upper_outer']-old['lower_outer'],
                lifted_width=new['upper_outer']-new['lower_outer'])
    (OUT/'week8_known_exact_stress.json').write_text(json.dumps(stress,indent=2)+'\n')

    fig,axes=plt.subplots(1,2,figsize=(12.4,4.65))
    for ax,kind in zip(axes,['increment','forward_start']):
        for label in LEVELS:
            vals=[lookup[(n,kind,label)] for n in SIZES]
            ax.plot(SIZES,[z['width'] for z in vals],marker='o',label=label)
        ax.set(xlabel='Quantile bins per marginal',ylabel='Continuous-price outer interval width',
               title=('Cash-increment call' if kind=='increment' else 'Proportional forward-start call'))
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/'week8_enclosure_widths.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.4,4.75))
    for label in LEVELS:
        v=[lookup[(n,'increment',label)] for n in SIZES]
        ax.plot(SIZES,[r['runtime_s'] for r in v],marker='o',label=label)
    ax.set(xlabel='Quantile bins per marginal',ylabel='Measured total lower + upper solve time (s)',
           title='Cost of tighter outer relaxations',yscale='log')
    ax.grid(alpha=.25,which='both');ax.legend();fig.tight_layout()
    fig.savefig(OUT/'week8_cost_accuracy.png',dpi=190);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.6))
    ref=[lookup[(n,'increment','global')] for n in SIZES]
    new=[lookup[(n,'increment','5 cuts')] for n in SIZES]
    ax.plot(SIZES,[v['lower_outer'] for v in ref],marker='o',label='Global lower')
    ax.plot(SIZES,[v['upper_outer'] for v in ref],marker='o',label='Global upper')
    ax.plot(SIZES,[v['lower_outer'] for v in new],marker='s',label='Lifted lower (5 cuts)')
    ax.plot(SIZES,[v['upper_outer'] for v in new],marker='s',label='Lifted upper (5 cuts)')
    ax.axhline(ref[0]['continuous_model_price'],color='black',linestyle='--',alpha=.7,label='Black–Scholes model price')
    ax.set(xlabel='Quantile bins',ylabel='Normalized price',title='Effect of lifted conditional-error constraints')
    ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'week8_cash_enclosure_comparison.png',dpi=190);plt.close(fig)

    improvement={}
    for kind in ('increment','forward_start'):
        v=lookup[(48,kind,'global')]['width'];u=lookup[(48,kind,'5 cuts')]['width']
        improvement[kind]=dict(baseline_width=v,lifted_width=u,
                                fractional_width_reduction=(v-u)/v,
                                runtime_ratio=lookup[(48,kind,'5 cuts')]['runtime_s']/lookup[(48,kind,'global')]['runtime_s'])
    summary=dict(tested_grid_sizes=SIZES,model_types=['increment','forward_start'],
                 constraints=tuple(LEVELS),n_cases=len(rows),max_numerical_dual_gap=max(r['numerical_primal_dual_gap'] for r in rows),
                 max_eq_residual=max(r['max_eq_violation'] for r in rows),
                 max_inequality_violation=max(r['max_ub_violation'] for r in rows),
                 improvements_48=improvement,known_exact_stress=stress)
    (OUT/'WEEK8_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
