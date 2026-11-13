"""Create Week 12 global-vs-lifted candidate certificates and comparison plots."""
from __future__ import annotations
import csv,hashlib,json,time
from fractions import Fraction as F
from pathlib import Path
from mot_finance.week12 import run_comparison
from mot_finance.week12_exact import rational_export,down,up

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
EXACTS=['week11_exact.py','week12_exact.py']

def digest():
    h=hashlib.sha256()
    for f in EXACTS:
        h.update(f.encode());h.update((ROOT/'src'/'mot_finance'/f).read_bytes())
    return h.hexdigest()

def main(ns=(4,8,12,16,24,32),make_plot=True):
    doc={'schema_version':1,'exact_modules_sha256':digest(),
         'parameters':{'source_v':'1/8','target_v':'1/4','strike':'1/25','ratio':'1'},
         'note':'Conservative continuous outer enclosures. Duals recomputed from exact rational LP data.',
         'configurations':[]}
    rows=[]
    for n in ns:
        start=time.perf_counter()
        res=run_comparison(n,(F(1,n),))
        gl,gu=res['global_interval']; ll,lu=res['lifted_interval']
        assert ll>=gl and lu<=gu,(n,'the lifted certificate should improve here')
        case={'n':n,'fraction':str(F(1,n)),
              'global':{'lower':{key:rational_export(res['global_lower'][key]) for key in ('lam','eta','D','continuum_bound')},
                        'upper':{key:rational_export(res['global_upper'][key]) for key in ('lam','eta','D','continuum_bound')}},
              'lifted':{'lower':{'lam':rational_export(res['lifted_lower']['lam']),
                                  'eta':rational_export(res['lifted_lower']['eta']),
                                  'D':str(res['lifted_lower']['proof']['D'])},
                        'upper':{'lam':rational_export(res['lifted_upper']['lam']),
                                  'eta':rational_export(res['lifted_upper']['eta']),
                                  'D':str(res['lifted_upper']['proof']['D'])}},
              'reported_exact_interval':[str(ll),str(lu)],
              'lp_counts':res['lp_counts']}
        doc['configurations'].append(case)
        imp=100*(1-float((lu-ll)/(gu-gl)))
        row={'n':n,'global_lower':float(gl),'global_upper':float(gu),
             'lifted_lower':float(ll),'lifted_upper':float(lu),
             'global_width':float(gu-gl),'lifted_width':float(lu-ll),
             'width_improvement_pct':imp,
             'global_lower_outward_9dp':float(down(gl,10**9)),
             'global_upper_outward_9dp':float(up(gu,10**9)),
             'lifted_lower_outward_9dp':float(down(ll,10**9)),
             'lifted_upper_outward_9dp':float(up(lu,10**9)),
             'candidates_seconds':time.perf_counter()-start,
             **res['lp_counts'],
             'lower_highs_iterations':res['lifted_lower']['nit'],
             'upper_highs_iterations':res['lifted_upper']['nit']}
        rows.append(row)
        print('n',n,'global',f'[{float(gl):.9f},{float(gu):.9f}]',
              'lifted',f'[{float(ll):.9f},{float(lu):.9f}]',
              'gain',f'{imp:.2f}%',flush=True)
    (OUT/'week12_verified_lifted_certificates.json').write_text(json.dumps(doc,indent=2))
    with (OUT/'week12_certified_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    if make_plot:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8.8,5.2))
        x=[r['n'] for r in rows]
        ax.plot(x,[r['global_width'] for r in rows],'o-',label='Week 11 verified global')
        ax.plot(x,[r['lifted_width'] for r in rows],'s-',label='Week 12 verified lifted')
        ax.set_xlabel('Number of quantile bins per marginal')
        ax.set_ylabel('Certified outer interval width')
        ax.set_title('Tighter verified continuous MOT price enclosures')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(OUT/'week12_verified_width_comparison.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.8,4.8))
        ax.plot(x,[r['width_improvement_pct'] for r in rows],'o-')
        ax.set_xlabel('Quantile bins per marginal')
        ax.set_ylabel('Reduction of verified interval width (%)')
        ax.set_title('Improvement from rationally verified lifted constraints')
        ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(OUT/'week12_verified_gain.png',dpi=180);plt.close(fig)
    print('Exported exact rational certificate candidates and CSV')

if __name__=='__main__':main()
