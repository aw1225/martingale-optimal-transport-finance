"""Research-only benchmark: adaptive valid cell tangents vs static tangent placement.
Does not claim full nonlinear separation convergence when the cut budget expires.
"""
import csv,time,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mot_finance.week7 import lognormal_barycentric_bins
from mot_finance.week9 import mass_adapted_fractions,improved_lifted_interval,improved_adaptive_interval
from mot_finance.week6 import black_scholes_cash_increment_price
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
SIZES=(8,16,24,32)

def run():
    allrows=[];model=black_scholes_cash_increment_price(1.,.23,.5,1.,.04)
    for n in SIZES:
        a=lognormal_barycentric_bins(n,maturity=.5)
        b=lognormal_barycentric_bins(n,maturity=1.)
        for method in ('mass-1','mass-3','adaptive'):
            t=time.perf_counter()
            if method=='adaptive':
                r=improved_adaptive_interval(a,b,payoff_kind='increment',strike=.04,
                                              max_rounds=4,cuts_per_round=24)
                nrounds=r['number_of_rounds'];cuts=r['total_extra_cuts']
                converged=bool(r['lower']['adaptive_converged'] and r['upper']['adaptive_converged'])
                remaining=max(r[s]['adaptive_history'][-1]['maximum_capacity_violation'] for s in ('lower','upper'))
            else:
                f=mass_adapted_fractions(n,'1-cut' if method=='mass-1' else '3-cut')
                r=improved_lifted_interval(a,b,payoff_kind='increment',strike=.04,fractions=f)
                nrounds=2;cuts=0;converged=False;remaining=float('nan')
            secs=time.perf_counter()-t
            width=r['upper_outer']-r['lower_outer']
            if not (r['lower_outer']<model+1e-7 and model<r['upper_outer']+1e-7):
                raise AssertionError('model price excluded')
            allrows.append(dict(n=n,method=method,width=width,runtime_s=secs,n_solver_rounds=nrounds,
                                n_extra_cuts=cuts,nonlinear_capacity_met=converged,
                                max_remaining_capacity_violation=remaining,
                                max_lp_gap=max(r[s]['duality_gap'] for s in ('lower','upper'))))
            print(f'{method:8s} n={n:2d} width={width:.7f} time={secs:.3f}s rounds={nrounds} extra={cuts}',flush=True)
    with (OUT/'week9_adaptive_cut_study.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for method in ('mass-1','mass-3','adaptive'):
        rr=[r for r in allrows if r['method']==method]
        axes[0].plot([r['n'] for r in rr],[r['width'] for r in rr],marker='o',label=method)
        axes[1].plot([r['n'] for r in rr],[r['runtime_s'] for r in rr],marker='o',label=method)
    axes[0].set(xlabel='Quantile bins per marginal',ylabel='Continuous outer interval width',title='Tightness')
    axes[1].set(xlabel='Quantile bins per marginal',ylabel='Wall time for two solves (s)',title='Cost',yscale='log')
    for ax in axes:ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'week9_adaptive_vs_static.png',dpi=185);plt.close(fig)
    (OUT/'WEEK9_ADAPTIVE_SUMMARY.json').write_text(json.dumps(dict(n_cases=len(allrows),rows=allrows),indent=2)+'\n')
    return allrows
if __name__=='__main__':run()
