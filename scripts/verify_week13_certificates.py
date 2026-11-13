"""Independent Week 13 rational certificate verifier (Python stdlib only).

Call: python -O -S scripts/verify_week13_certificates.py [manifest.json]

Reconstructs Gaussian enclosures, terminal per-bin capacities, LP matrices,
LP dual inequalities and outward rounding. Neither SciPy nor NumPy is used.
The mathematical argument remains subject to independent human review.
"""
from __future__ import annotations
import hashlib,json,sys,types
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
pkg=types.ModuleType('mot_finance')
pkg.__path__=[str(ROOT/'src'/'mot_finance')]
sys.modules['mot_finance']=pkg
from mot_finance.week11_exact import (lognormal_certified_quantiles,
  build_certified_problem,_floor,_ceil)
from mot_finance.week12_exact import (build_exact_lifted,exact_lifted_weak_dual,
  exact_lifted_interval)
from mot_finance.week13_exact import (RationalCut,build_cell_lp,
  exact_cell_weak_dual,exact_cell_interval)


def must(ok,msg):
    if not ok:raise ArithmeticError(msg)


def digest():
    h=hashlib.sha256()
    for name in ('week11_exact.py','week12_exact.py','week13_exact.py'):
        h.update(name.encode('ascii'));h.update((ROOT/'src'/'mot_finance'/name).read_bytes())
    return h.hexdigest()


def verify(path):
    doc=json.loads(Path(path).read_text())
    must(doc['schema_version']==1,'unexpected manifest schema')
    must(doc['exact_modules_sha256']==digest(),'rational source integrity mismatch')
    must(doc['source_v']=='1/8' and doc['terminal_v']=='1/4','parameters changed')
    must(len(doc['families'])>=1,'empty manifest')
    accepted={'cash_4pct':(F(1),F(1,25)),
              'cash_10pct':(F(1),F(1,10)),
              'forward_start_110pct':(F(11,10),F(0))}
    ncases=0;outputs=[];seen=set()
    for fam in doc['families']:
        name=fam['name']
        must(name in accepted and name not in seen,'unexpected or duplicate payoff')
        seen.add(name)
        k,K=accepted[name]
        must(F(fam['ratio'])==k and F(fam['strike'])==K,'payoff parameter mismatch')
        sizes=set()
        for case in fam['cases']:
            n=case['n'];must(type(n) is int and 2<=n<=32,'unsupported grid')
            must(n not in sizes,'duplicate grid')
            sizes.add(n)
            must(F(case['fraction'])==F(1,n),'tangent anchor mismatch')
            e=lognormal_certified_quantiles(n,F(1,8))
            l=lognormal_certified_quantiles(n,F(1,4))
            m=build_certified_problem(e,l,ratio=k,strike=K)
            base=build_exact_lifted(m,e,l,fractions=(F(1,n),))
            lp=build_cell_lp(m,e,l,fractions=(F(1,n),),abs_aux=True)
            must([str(z) for z in lp.caps]==case['certified_per_bin_caps'],
                 'terminal error capacities altered')
            must(lp.counts()==case['counts'],'LP structure altered')
            old={};new={}
            for side in ('lower','upper'):
                cand=case['baseline'][side]
                got=exact_lifted_weak_dual(base,side,
                     [F(z) for z in cand['lam']],[F(z) for z in cand['eta']])
                must(str(got['D'])==cand['D'],f'baseline dual altered: {name}/{n}/{side}')
                old[side]=got
                cand=case['compact'][side]
                got=exact_cell_weak_dual(lp,side,
                     [F(z) for z in cand['lam']],[F(z) for z in cand['eta']])
                must(str(got['D'])==cand['D'],f'column-L1 dual altered: {name}/{n}/{side}')
                new[side]=got
            oldint=exact_lifted_interval(base,old['lower'],old['upper'])
            newint=exact_cell_interval(lp,new['lower'],new['upper'])
            must([str(z) for z in oldint]==case['reported_base'],'baseline interval altered')
            must([str(z) for z in newint]==case['reported_compact'],'compact interval altered')
            outward=[str(F(_floor(newint[0]*10**9),10**9)),
                     str(F(_ceil(newint[1]*10**9),10**9))]
            must(outward==case['reported_compact_outward_9dp'],'outward decimals invalid')
            must(newint[0]<=newint[1] and oldint[0]<=oldint[1],
                 'inverted financial interval')
            if case['sparse_cut'] is not None:
                cut_cert={}
                for side in ('lower','upper'):
                    cuts=tuple(RationalCut(row['j'],tuple(row['signs']))
                               for row in case['sparse_cut'][side]['cuts'])
                    clp=build_cell_lp(m,e,l,fractions=(F(1,n),),cuts=cuts)
                    d=case['sparse_cut'][side]['fit']
                    val=exact_cell_weak_dual(clp,side,[F(z) for z in d['lam']],
                                            [F(z) for z in d['eta']])
                    must(str(val['D'])==d['D'],'sparse cut certificate altered')
                    cut_cert[side]=val
                cint=exact_cell_interval(clp,cut_cert['lower'],cut_cert['upper'])
                must([str(z) for z in cint]==case['reported_cut'],'cut interval changed')
            ncases+=1
            print(f'RECHECKED {name:24s} n={n:2d}: [{float(newint[0]):.9f}, {float(newint[1]):.9f}] '
                  f'(outward: {outward})',flush=True)
            outputs.append((name,n,newint,oldint))
    print(f'ALL {ncases} WEEK 13 RATIONAL FINANCIAL INTERVALS RECHECKED')
    return outputs

if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'/'week13_rational_certificates.json'
    verify(path)
