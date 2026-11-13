"""Read-only verifier, requiring ONLY Python's standard library.

The floating LP solver is not imported. It re-evaluates the complete Gaussian
rational enclosures, budgets, grid coefficients, dual feasibility and final
interval endpoints independently of the solver used to propose the dual.
"""
from __future__ import annotations
from fractions import Fraction as F
import importlib.util
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EXACT=ROOT/'src'/'mot_finance'/'week11_exact.py'
spec=importlib.util.spec_from_file_location('week11_exact_pure', EXACT)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def must(cond,msg):
    if not cond: raise AssertionError(msg)


def exactify(o):
    if isinstance(o,str):return F(o)
    if isinstance(o,list):return [exactify(v) for v in o]
    if isinstance(o,dict):return {k:exactify(v) for k,v in o.items()}
    raise TypeError(type(o))


def verify_file(path):
    doc=json.loads(Path(path).read_text())
    must(doc['schema_version']==1,'bad schema version')
    actual_digest=hashlib.sha256(EXACT.read_bytes()).hexdigest()
    must(doc['exact_verifier_sha256']==actual_digest,
         'proof-generation code has changed since certificate export')
    result=[]
    for c in doc['configurations']:
        n=int(c['n']);v1,v2=F(c['early_v']),F(c['late_v'])
        k,K=F(c['ratio']),F(c['strike'])
        must(v1>0 and v2>v1 and k>=0,'invalid continuous model')
        e=mod.lognormal_certified_quantiles(n,v1)
        l=mod.lognormal_certified_quantiles(n,v2)
        market=mod.build_certified_problem(e,l,ratio=k,strike=K)
        must(c['market']==mod.rational_json(market),f'market coefficients/budgets tampered n={n}')
        bounds=[]
        for side in ('lower','upper'):
            dual=c[side];lam=[F(x) for x in dual['lam']];eta=[F(x) for x in dual['eta']]
            D=mod.verify_stored_dual(market,side,lam,eta)
            must(D==F(dual['D']),'stored objective differs from rational dual')
            val=max(F(0),D-market['payoff_budget']) if side=='lower' else -D+market['payoff_budget']
            must(val==F(dual['continuum_bound']),f'bad outer endpoint n={n}')
            bounds.append(val)
        must(bounds[0]<=bounds[1],'inverted price interval')
        result.append((n,bounds[0],bounds[1]))
        L=F(mod._floor(bounds[0]*10**9),10**9)
        U=F(mod._ceil(bounds[1]*10**9),10**9)
        must(L<=bounds[0]<=bounds[1]<=U,'decimal outward-rounding failure')
        print(f'RECHECKED n={n:2d}: [{float(L):.9f}, {float(U):.9f}] (outward-rounded 9 d.p.)')
    return result


if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'/'week11_verified_rational_certificates.json'
    verify_file(p)
    print('ALL CONTINUUM ENCLOSURES RECOMPUTED AND CHECKED EXACTLY')
