"""Week 10 reproducible certificate and matrix-structure experiments.

Run with OPENBLAS_NUM_THREADS=1 to make timings less noisy.
Do not treat floating point lognormal LPs as formally certified.
"""
from __future__ import annotations
import os,sys,json,csv,platform,time,subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from mot_finance.week10 import (rational_mot_problem,exact_rational_mot_certificate,
              rational_projection_counterexample,exact_rational_relaxed_bound,
              fraction_json,compare_variants)
from mot_finance.week7 import lognormal_barycentric_bins
from mot_finance.week6 import black_scholes_cash_increment_price

out=root/'results';out.mkdir(exist_ok=True)
market=rational_mot_problem()
rat={side:exact_rational_mot_certificate(market,side) for side in ['lower','upper']}
proj=rational_projection_counterexample()
relax={side:exact_rational_relaxed_bound(proj,side) for side in ['lower','upper']}
with (out/'week10_exact_rational_certificates.json').open('w') as f:
    json.dump(fraction_json(dict(market=market,exact=rat,
            projected_market=proj,projected_relaxed=relax)),f,indent=2)
print('Exact discrete MOT prices:',rat['lower']['market_price'],rat['upper']['market_price'])
print('Exact projected relaxed prices:',relax['lower']['price'],relax['upper']['price'])

rows=[]
for n in [8,16,24,32]:
    early=lognormal_barycentric_bins(n,maturity=.5)
    late=lognormal_barycentric_bins(n,maturity=1.)
    for cuts in ([1,3] if n<=24 else [1]):
        for repeat in range(2):
            comps=compare_variants(early,late,n_cuts=cuts)
            for r in comps:
                r.update(n=n,cuts=cuts,repeat=repeat,
                    black_scholes_reference=black_scholes_cash_increment_price(1.,.23,.5,1.,.04))
                assert r['eq_error']<=1e-7 and r['ub_error']<=1e-7
                assert r['lower_outer']<=r['black_scholes_reference']+1e-9
                assert r['upper_outer']>=r['black_scholes_reference']-1e-9
                rows.append(r)
            min_lo=min(r['lower_outer'] for r in comps)
            max_lo=max(r['lower_outer'] for r in comps)
            assert max_lo-min_lo<1e-8,(n,cuts,max_lo-min_lo)
            min_hi=min(r['upper_outer'] for r in comps)
            max_hi=max(r['upper_outer'] for r in comps)
            assert max_hi-min_hi<1e-8,(n,cuts,max_hi-min_hi)
        print(f'Completed n={n}, cuts={cuts}',flush=True)

csvpath=out/'week10_structural_lp_benchmarks.csv'
keys=list(rows[0].keys())
with csvpath.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

median=[]
for n in sorted(set(v['n'] for v in rows)):
 for cuts in ([1,3] if n<=24 else [1]):
  for v in ['full','drop_equalities','reduced']:
   match=[r for r in rows if r['n']==n and r['cuts']==cuts and r['variant']==v]
   assert len(match)==2
   r=match[0]
   median.append(dict(n=n,cuts=cuts,variant=v,
              median_s=float(np.median([t['total_s'] for t in match])),
              min_s=min(t['total_s'] for t in match),max_s=max(t['total_s'] for t in match),
              nvars=r['nvars'],n_eq=r['n_eq'],n_ub=r['n_ub'],
              nnz_ub=r['nnz_ub'],width=r['width'],
              max_primal_err=max(t['eq_error'] for t in match),
              max_dual_gap=max(t['dual_gap'] for t in match)))
with (out/'week10_structural_lp_medians.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(median[0].keys()));writer.writeheader();writer.writerows(median)

fig, ax=plt.subplots(figsize=(8.6,5.7))
for v in ['full','drop_equalities','reduced']:
    grp=sorted((r for r in median if r['cuts']==1 and r['variant']==v),key=lambda r:r['n'])
    ax.plot([r['n'] for r in grp],[r['median_s'] for r in grp],marker='o',label=v.replace('_',' '))
ax.set(xlabel='Barycentric bins per marginal',ylabel='Median assembly + two LP solves (s)',
       title='Week 10: structural LP variants (one mass-adapted tangent)')
ax.set_yscale('log');ax.grid(alpha=.25);ax.legend()
fig.tight_layout();fig.savefig(out/'week10_lp_structure_runtime.png',dpi=180)
plt.close(fig)

fig,ax=plt.subplots(figsize=(8.6,5.7))
for v in ['full','reduced']:
    grp=sorted((r for r in median if r['cuts']==1 and r['variant']==v),key=lambda r:r['n'])
    ax.plot([r['n'] for r in grp],[r['nnz_ub'] for r in grp],marker='o',label=v)
ax.set(xlabel='Bins per marginal',ylabel='Nonzeros in inequality matrix',
       title='Week 10: variable elimination creates constraint fill-in')
ax.grid(alpha=.25);ax.legend();fig.tight_layout()
fig.savefig(out/'week10_constraint_fill.png',dpi=180);plt.close(fig)

summary={'date':'2026-11-12','environment':{'python':sys.version.split()[0],
    'numpy':np.__version__,'scipy':__import__('scipy').__version__,
    'processor':platform.processor(),'platform':platform.platform(),
    'OPENBLAS_NUM_THREADS':os.getenv('OPENBLAS_NUM_THREADS')},
    'exact_mot':{'lower':str(rat['lower']['market_price']),
                 'upper':str(rat['upper']['market_price'])},
    'exact_relaxed':{'lower':str(relax['lower']['price']),
                     'upper':str(relax['upper']['price']),
                     'outer_lower':str(relax['lower']['price']-proj['projection_allowance']),
                     'outer_upper':str(relax['upper']['price']+proj['projection_allowance'])},
    'benchmark':{'configurations':len(rows),'median_rows':len(median),
                 'largest_grid':32,'repeats_per_configuration':2}}
(out/'WEEK10_SUMMARY.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
