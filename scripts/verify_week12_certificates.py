"""Read-only, standard-library-only Week 12 certificate verifier.

Recomputes every Gaussian interval, LP matrix coefficient, rational weak dual
and continuum price bound. Does not import or run NumPy, SciPy, or HiGHS.
"""
from __future__ import annotations
import hashlib,sys,json,types
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
# Bypass package __init__, which imports optional numpy/scipy.
pkg=types.ModuleType('mot_finance')
pkg.__path__=[str(ROOT/'src'/'mot_finance')]
sys.modules['mot_finance']=pkg
from mot_finance.week11_exact import (lognormal_certified_quantiles,
    build_certified_problem,verify_stored_dual,_floor,_ceil)
from mot_finance.week12_exact import (build_exact_lifted,
    exact_lifted_weak_dual,exact_lifted_interval)


def must(condition, message):
    if not condition: raise ArithmeticError(message)

def digest():
    h=hashlib.sha256()
    for f in ('week11_exact.py','week12_exact.py'):
        h.update(f.encode());h.update((ROOT/'src'/'mot_finance'/f).read_bytes())
    return h.hexdigest()

def verify(path):
    doc=json.loads(Path(path).read_text())
    must(doc['schema_version']==1,'schema version mismatch')
    must(doc['exact_modules_sha256']==digest(),'verification source changed')
    p=doc['parameters'];must(p=={'source_v':'1/8','target_v':'1/4','strike':'1/25','ratio':'1'},'unexpected model parameters')
    out=[]
    for case in doc['configurations']:
        n=case['n'];must(type(n) is int and 2<=n<=32,'unsupported grid size')
        must(F(case['fraction'])==F(1,n),'anchor fraction mismatch')
        early=lognormal_certified_quantiles(n,F(1,8))
        late=lognormal_certified_quantiles(n,F(1,4))
        market=build_certified_problem(early,late,ratio=F(1),strike=F(1,25))
        lp=build_exact_lifted(market,early,late,fractions=(F(1,n),))
        must(lp.coefficient_counts()==case['lp_counts'],'LP structure count mismatch')
        lifted={}
        for side in ('lower','upper'):
            gl=case['global'][side]
            G=verify_stored_dual(market,side,[F(z) for z in gl['lam']],[F(z) for z in gl['eta']])
            must(G==F(gl['D']),f'global candidate altered at {n}')
            from_global=max(F(0),G-market['payoff_budget']) if side=='lower' else -G+market['payoff_budget']
            must(from_global==F(gl['continuum_bound']),'global outer endpoint changed')
            lifted_candidate=case['lifted'][side]
            L=exact_lifted_weak_dual(lp,side,
                     [F(z) for z in lifted_candidate['lam']],
                     [F(z) for z in lifted_candidate['eta']])
            must(L['D']==F(lifted_candidate['D']),f'lifted candidate altered at {n}')
            lifted[side]=L
        lower,upper=exact_lifted_interval(lp,lifted['lower'],lifted['upper'])
        must([str(lower),str(upper)]==case['reported_exact_interval'],'reported exact endpoints changed')
        must(lower<=upper,'interval inverted')
        Glo=F(case['global']['lower']['continuum_bound']);Ghi=F(case['global']['upper']['continuum_bound'])
        # This property is observed in tested cases, not required by weak duality:
        must(Glo<=lower<=upper<=Ghi,'observed nesting violated')
        out.append((n,lower,upper,Glo,Ghi))
        lo=F(_floor(lower*10**9),10**9)
        hi=F(_ceil(upper*10**9),10**9)
        must(lo<=lower<=upper<=hi,'outward rounding invalid')
        print(f'RECHECKED n={n:2d}: [{float(lo):.9f}, {float(hi):.9f}] (outward nine decimals)')
    return out

if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'/'week12_verified_lifted_certificates.json'
    verify(path)
    print('ALL LIFTED CONTINUUM ENCLOSURES VERIFIED WITH EXACT FRACTIONS')
