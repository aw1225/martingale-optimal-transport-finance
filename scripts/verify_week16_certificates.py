"""Standard-library-only independent exact arithmetic verifier.

Usage: python -O -S scripts/verify_week16_certificates.py
Does not import NumPy, SciPy, matplotlib, or any floating LP candidate code.
Checks rational input reconstruction, all inequalities and signed price bounds.
"""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
import sys,json,hashlib,importlib.util,types
ROOT=Path(__file__).resolve().parents[1]
files=('week11_exact','week12_exact','week13_exact','week14_exact','week16_bachelier')
mods={}
if 'mot_finance' in sys.modules and hasattr(sys.modules['mot_finance'],'__file__'):
    # Under pytest, do not overwrite the live package or cached module objects.
    # The standalone -S path below independently loads precisely the same files.
    import importlib
    mods={name:importlib.import_module('mot_finance.'+name) for name in files}
else:
    pkg=types.ModuleType('mot_finance');pkg.__path__=[]
    sys.modules['mot_finance']=pkg
    for name in files:
        path=ROOT/'src/mot_finance'/f'{name}.py'
        spec=importlib.util.spec_from_file_location('mot_finance.'+name,path)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
        spec.loader.exec_module(mod);mods[name]=mod


def require(cond,msg):
    if not cond:raise ArithmeticError(msg)


def verify(manifest=None):
    path=Path(manifest) if manifest else ROOT/'results/week16_normal_cellwise_certificates.json'
    doc=json.loads(path.read_text());require(doc.get('schema')==1,'bad schema')
    require(set(doc['source_sha256'])=={n+'.py' for n in files},'hash manifest missing or unexpected')
    for name,digest in doc['source_sha256'].items():
        require(hashlib.sha256((ROOT/'src/mot_finance'/name).read_bytes()).hexdigest()==digest,
                'exact-source code mismatch: '+name)
    w14=mods['week14_exact']; w16=mods['week16_bachelier'];w13=mods['week13_exact']
    table=[]
    for case in doc['certificates']:
        n=case['n'];name=case['payoff_name']
        require(name in ('increment_call','call_butterfly'),'unsupported payoff name')
        payoff=(w14.HingePortfolio((F(1,25),),(F(1),)) if name=='increment_call'
             else w14.HingePortfolio((F(0),F(1,25),F(2,25)),(F(1),F(-2),F(1))))
        early=w14.bachelier_certified_quantiles(n,F(case['early_v']))
        late=w14.bachelier_certified_quantiles(n,F(case['late_v']))
        market=w14.certified_portfolio_problem(early,late,payoff)
        lp=w16.build_bachelier_lifted_lp(market,early,late,cellwise=True)
        signed=[]
        for side in ('lower','upper'):
            data=case[side]
            lam=list(map(F,data['lam']));eta=list(map(F,data['eta']))
            d=w13.exact_cell_weak_dual(lp,side,lam,eta)
            require(d['D']==F(data['D']),f'{name} n={n} {side}: dual altered')
            signed.append(d)
        lo,hi=w13.exact_cell_interval(lp,signed[0],signed[1])
        require(lo==F(case['lower']['outer']) and hi==F(case['upper']['outer']),
                f'{name} n={n}: verified outer bound altered')
        require(lo<=hi,f'{name} n={n}: inverted bounds')
        table.append((n,name,lo,hi))
        print(f'RECHECKED n={n:2d} {name:<18} [{float(lo):.9f}, {float(hi):.9f}]')
    print(f'VERIFIED {len(table)} CERTIFICATES IN EXACT RATIONAL ARITHMETIC')
    return table

if __name__=='__main__':verify(sys.argv[1] if len(sys.argv)>1 else None)
