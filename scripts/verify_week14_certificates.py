"""Independent standard-library-only certificate verifier for Week 14.
Run: python -O -S scripts/verify_week14_certificates.py
"""
from __future__ import annotations
import sys,hashlib,json,importlib.util
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
MODULES={}
for name in ('week11_exact','week14_exact'):
    f=ROOT/'src'/'mot_finance'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(f'mot_finance.{name}',f)
    if 'mot_finance' not in sys.modules:
        import types
        pkg=types.ModuleType('mot_finance');pkg.__path__=[]
        sys.modules['mot_finance']=pkg
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod);MODULES[name]=mod
base=MODULES['week11_exact'];wk=MODULES['week14_exact']


def require(c,msg):
    if not c:raise ArithmeticError(msg)


def verify(path=None):
    path=Path(path) if path else ROOT/'results/week14_bachelier_rational_certificates.json'
    doc=json.loads(path.read_text())
    require(doc['schema']==1,'schema mismatch')
    for name,digest in doc['source_sha256'].items():
        require(name in ('week11_exact.py','week14_exact.py'),'unknown source file')
        fp=ROOT/'src/mot_finance'/name
        require(hashlib.sha256(fp.read_bytes()).hexdigest()==digest,'source digest has changed')
    allout=[]
    for c in doc['configurations']:
        name=c['payoff_name'];n=c['n']
        require(name in ('increment_call','call_butterfly','affine_control'),'bad payoff label')
        e=wk.bachelier_certified_quantiles(n,F(c['early_v']))
        l=wk.bachelier_certified_quantiles(n,F(c['late_v']))
        h=c['payoff']
        p=wk.HingePortfolio(tuple(map(F,h['strikes'])),tuple(map(F,h['weights'])),
                            F(h['affine_slope']),F(h['intercept']))
        m=wk.certified_portfolio_problem(e,l,p)
        require(base.rational_json(m)==c['market'],f'{n}/{name}: reconstructed market mismatch')
        bounds=[]
        for side in ('lower','upper'):
            d=c[side];lam=list(map(F,d['lam']));eta=list(map(F,d['eta']))
            D=base.verify_stored_dual(m,side,lam,eta)
            require(D==F(d['D']),f'{n}/{name}: changed dual objective')
            val=(max(F(0),D-m['payoff_budget']) if side=='lower'
                 else -D+m['payoff_budget'])
            if side=='lower' and name=='affine_control':
                # No positivity correction for general signed linear payout.
                val=D-m['payoff_budget']
            require(val==F(d['outer']),f'{n}/{name}: altered interval endpoint')
            bounds.append(val)
        require(bounds[0]<=bounds[1],f'{n}/{name}: inverted interval')
        allout.append((n,name,*bounds))
        print(f'RECHECKED {n:2d} {name:16s} [{float(bounds[0]):.9f}, {float(bounds[1]):.9f}]')
    return allout

if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else None)
    print('WEEK 14 EXACT-RATIONAL RECHECK COMPLETED')
