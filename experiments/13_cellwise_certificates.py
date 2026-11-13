"""Week 13: rational per-bin errors, all-column L1 lifts and sparse cuts.

Run with OPENBLAS_NUM_THREADS=1 for more reproducible timings. The SciPy
solver is *only* the certificate candidate generator, not the verifier.
"""
from __future__ import annotations
import csv,hashlib,json,time
from fractions import Fraction as F
from pathlib import Path
from mot_finance.week11_exact import (lognormal_certified_quantiles,
                                       build_certified_problem,_floor,_ceil)
from mot_finance.week12_exact import (build_exact_lifted,exact_lifted_interval,
                                      rational_export)
from mot_finance.week12 import float_candidate
from mot_finance.week13_exact import (build_cell_lp,exact_cell_interval)
from mot_finance.week13 import solve_cell_lp,adaptive_l1_cuts

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
EXACT_FILES=('week11_exact.py','week12_exact.py','week13_exact.py')


def digest():
    sha=hashlib.sha256()
    for name in EXACT_FILES:
        sha.update(name.encode('ascii'))
        sha.update((ROOT/'src'/'mot_finance'/name).read_bytes())
    return sha.hexdigest()


def signed_data(fit):
    return {'lam':rational_export(fit['lam']), 'eta':rational_export(fit['eta']),
            'D':str(fit['certificate']['D']),'seconds':fit['runtime'],
            'floating_objective':fit['floating_objective'],
            'eq_residual':fit['eq_residual'],
            'ineq_violation':fit['ineq_violation']}


def original_side(fit):
    return {'lam':rational_export(fit['lam']),'eta':rational_export(fit['eta']),
            'D':str(fit['proof']['D']),
            'floating_objective':float(fit['lp_price'])}


def outward_pair(L,U):
    return [str(F(_floor(L*10**9),10**9)),str(F(_ceil(U*10**9),10**9))]


def run_case(n,ratio,strike,*,add_cuts=False):
    t0=time.perf_counter()
    early=lognormal_certified_quantiles(n,F(1,8))
    late=lognormal_certified_quantiles(n,F(1,4))
    market=build_certified_problem(early,late,ratio=ratio,strike=strike)
    elapsed_inputs=time.perf_counter()-t0
    base_lp=build_exact_lifted(market,early,late,fractions=(F(1,n),))
    baseline={}
    t0=time.perf_counter()
    for side in ('lower','upper'):
        fit=float_candidate(base_lp,side)
        # Numerical benchmark is the Week 12 verified weak dual.
        baseline[side]={'lam':fit['lam'],'eta':fit['eta'],
                         'proof':fit['proof'],'float_price':float(fit['lp_price'])}
    elapsed_base=time.perf_counter()-t0
    bL,bU=exact_lifted_interval(base_lp,baseline['lower']['proof'],baseline['upper']['proof'])
    lp=build_cell_lp(market,early,late,abs_aux=True)
    t0=time.perf_counter()
    compact={side:solve_cell_lp(lp,side) for side in ('lower','upper')}
    elapsed_comp=time.perf_counter()-t0
    L,U=exact_cell_interval(lp,compact['lower']['certificate'],compact['upper']['certificate'])
    cutdata=None; cuttime=None; cutinterval=None
    if add_cuts:
        cr={side:adaptive_l1_cuts(market,early,late,side,max_rounds=3)
            for side in ('lower','upper')}
        cuttime=sum(a['total_solver_seconds'] for a in cr.values())
        cL,cU=exact_cell_interval(cr['lower']['lp'],cr['lower']['fit']['certificate'],
                                  cr['upper']['fit']['certificate'])
        cutinterval=(cL,cU)
        cutdata={side:{'cuts':[{'j':s.j,'signs':list(s.signs)} for s in cr[side]['cuts']],
                       'history':cr[side]['history'],
                       'fit':signed_data(cr[side]['fit']),
                       'max_l1_violation':cr[side]['max_l1_violation']}
                  for side in ('lower','upper')}
    case={'n':n,'fraction':str(F(1,n)),'certified_per_bin_caps':rational_export(lp.caps),
          'counts':lp.counts(), 'input_seconds':elapsed_inputs,
          'baseline_seconds':elapsed_base, 'compact_seconds':elapsed_comp,
          'baseline':{s:{'lam':rational_export(baseline[s]['lam']),
                         'eta':rational_export(baseline[s]['eta']),
                         'D':str(baseline[s]['proof']['D'])}
                      for s in ('lower','upper')},
          'compact':{s:signed_data(compact[s]) for s in ('lower','upper')},
          'reported_base':rational_export((bL,bU)),
          'reported_compact':rational_export((L,U)),
          'reported_compact_outward_9dp':outward_pair(L,U),
          'sparse_cut':cutdata,
          'reported_cut':rational_export(cutinterval) if cutinterval else None}
    widthb=float(bU-bL); widthc=float(U-L)
    row={'n':n,'ratio':str(ratio),'strike':str(strike),
         'baseline_lower':float(bL),'baseline_upper':float(bU),
         'compact_lower':float(L),'compact_upper':float(U),
         'baseline_width':widthb,'compact_width':widthc,
         'improvement_pct':100*(1-widthc/widthb),
         'baseline_seconds':elapsed_base,'compact_seconds':elapsed_comp,
         'input_seconds':elapsed_inputs,
         'baseline_variables':base_lp.nvar,'compact_variables':lp.nvar,
         'baseline_inequalities':len(base_lp.ineqs),'compact_inequalities':len(lp.ineqs),
         'sparse_cut_width':float(cutinterval[1]-cutinterval[0]) if cutinterval else '',
         'sparse_cut_seconds':cuttime if cuttime is not None else '',
         'lower_lp_iterations':compact['lower']['iter'],'upper_lp_iterations':compact['upper']['iter']}
    return case,row


def main():
    OUT.mkdir(exist_ok=True)
    configurations=(
     ('cash_4pct',F(1),F(1,25),(4,8,12,16,24,32)),
     ('cash_10pct',F(1),F(1,10),(8,16,24)),
     ('forward_start_110pct',F(11,10),F(0),(8,16,24)),
    )
    manifest={'schema_version':1,'exact_modules_sha256':digest(),
              'source_v':'1/8','terminal_v':'1/4',
              'explanation':'Weak LP duals certified in exact rationals; no solver trust',
              'families':[]}
    rows=[]
    for label,ratio,strike,ns in configurations:
        fam={'name':label,'ratio':str(ratio),'strike':str(strike),'cases':[]}
        for n in ns:
            print(f'{label}, grid {n}...',flush=True)
            case,row=run_case(n,ratio,strike,add_cuts=(label=='cash_4pct' and n in (8,16)))
            fam['cases'].append(case);row['family']=label;rows.append(row)
            print(f'  v0.12 width {row["baseline_width"]:.9f}, compact width {row["compact_width"]:.9f},'
                  f' gain {row["improvement_pct"]:.2f}%, baseline {row["baseline_seconds"]:.3f}s,'
                  f' compact {row["compact_seconds"]:.3f}s',flush=True)
        manifest['families'].append(fam)
    (OUT/'week13_rational_certificates.json').write_text(json.dumps(manifest,indent=2))
    with (OUT/'week13_method_comparison.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.6,5))
    for family in ('cash_4pct','cash_10pct','forward_start_110pct'):
        data=[z for z in rows if z['family']==family]
        ax.plot([r['n'] for r in data],[r['baseline_width'] for r in data],
                'o--',label=f'{family}: v0.12')
        ax.plot([r['n'] for r in data],[r['compact_width'] for r in data],
                's-',label=f'{family}: column L1')
    ax.set(xlabel='Quantile bins per marginal',ylabel='Verified continuous-price interval width',
           title='Week 13 — Certified binwise residual budgets')
    ax.legend(fontsize=8);ax.grid(alpha=.18);fig.tight_layout()
    fig.savefig(OUT/'week13_verified_intervals.png',dpi=180);plt.close(fig)
    data=[z for z in rows if z['family']=='cash_4pct']
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    ax.plot([r['n'] for r in data],[r['baseline_seconds'] for r in data],
            'o-',label='Old lifted LP: two solves + exact certificate')
    ax.plot([r['n'] for r in data],[r['compact_seconds'] for r in data],
            's-',label='Column L1: two solves + exact certificate')
    ax.set(xlabel='Quantile bins per marginal',ylabel='Elapsed time (s)',
           title='Cost of tighter certified constraints (single-process)')
    ax.grid(alpha=.18);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(OUT/'week13_certified_runtime.png',dpi=180);plt.close(fig)
    print('Wrote manifest, CSV and figures',flush=True)


if __name__=='__main__': main()
