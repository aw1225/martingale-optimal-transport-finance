"""Week 14: exact-rational Bachelier input candidates & payoff-family experiments."""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import hashlib,sys,csv,json
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mot_finance.week14_exact import (
    bachelier_certified_quantiles, HingePortfolio,
    certified_portfolio_problem)
from mot_finance.week11 import solve_and_certify
from mot_finance.week11_exact import rational_json,_floor,_ceil

PAYOFFS={
    'increment_call':HingePortfolio((F(1,25),),(F(1),)),
    'call_butterfly':HingePortfolio((F(0),F(1,25),F(2,25)),
                                   (F(1),F(-2),F(1))),
    'affine_control':HingePortfolio((),(),F(2),F(3,100)),
}

def gaussian_call(K,sigma):
    z=K/sigma
    phi=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return sigma*phi-K*ndtr(-z)

def model_price(name):
    s=np.sqrt(float(F(1,4)**2-F(1,8)**2))
    if name=='increment_call':return gaussian_call(.04,s)
    if name=='call_butterfly':return (gaussian_call(0,s)-2*gaussian_call(.04,s)
                                     +gaussian_call(.08,s))
    if name=='affine_control':return 2*0+.03
    raise ValueError(name)


def execute(ns=(4,8,12,16),outdir=None):
    out=Path(outdir) if outdir else ROOT/'results'
    out.mkdir(parents=True,exist_ok=True)
    certs=[]; records=[]
    for n in ns:
        early=bachelier_certified_quantiles(n,F(1,8))
        late=bachelier_certified_quantiles(n,F(1,4))
        for name,payoff in PAYOFFS.items():
            st=perf_counter()
            market=certified_portfolio_problem(early,late,payoff)
            low=solve_and_certify(market,'lower')
            high=solve_and_certify(market,'upper')
            lo,hi=low['continuum_bound'],high['continuum_bound']
            if name=='call_butterfly':lo=max(lo,F(0))
            if name=='increment_call':lo=max(lo,F(0))
            bm=model_price(name)
            if not float(lo)-1e-9<=bm<=float(hi)+1e-9:
                raise ArithmeticError(f'{n} {name}: analytic price outside certified outer interval')
            elapsed=perf_counter()-st
            records.append(dict(n=n,payoff=name,
                verified_lower=float(lo),verified_upper=float(hi),
                width=float(hi-lo),analytic_model_price=bm,
                payoff_budget=float(market['payoff_budget']),
                naive_per_hinge_budget=float(market['naive_individual_hinge_budget']),
                budget_saving=float(market['naive_individual_hinge_budget']-market['payoff_budget']),
                total_elapsed_seconds=elapsed))
            certs.append(rational_json(dict(n=n,payoff_name=name,market=market,
                early_v=F(1,8),late_v=F(1,4),payoff={
                    'strikes':payoff.strikes,'weights':payoff.weights,
                    'affine_slope':payoff.affine_slope,'intercept':payoff.intercept},
                lower=dict(lam=low['lam'],eta=low['eta'],D=low['D'],outer=lo),
                upper=dict(lam=high['lam'],eta=high['eta'],D=high['D'],outer=hi))))
            print(f'n={n:2d}, {name:<17} certified outer=[{float(lo):.8f},{float(hi):.8f}] '
                  f'budget={float(market["payoff_budget"]):.5f}  elapsed={elapsed:.2f}s',flush=True)
    files={n:hashlib.sha256((ROOT/'src/mot_finance'/n).read_bytes()).hexdigest()
           for n in ('week11_exact.py','week14_exact.py')}
    with open(out/'week14_bachelier_rational_certificates.json','w') as f:
        json.dump({'schema':1,'source_sha256':files,'configurations':certs},f,indent=2)
    with open(out/'week14_bachelier_comparison.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fig,ax=plt.subplots(figsize=(7.3,4.5))
    for name in ('increment_call','call_butterfly'):
        r=[q for q in records if q['payoff']==name]
        ax.plot([q['n'] for q in r],[q['width'] for q in r],marker='o',label=name.replace('_',' '))
    ax.set(xlabel='Quantile bins per marginal',ylabel='Verified continuous price interval width',
           title='Bachelier/normal MOT: exact-rational global enclosures')
    ax.legend();ax.grid(alpha=.3);fig.tight_layout()
    fig.savefig(out/'week14_bachelier_interval_widths.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.3,4.5))
    r=[q for q in records if q['payoff']=='call_butterfly']
    ax.plot([q['n'] for q in r],[q['payoff_budget'] for q in r],marker='o',label='Optimised slope-range allowance')
    ax.plot([q['n'] for q in r],[q['naive_per_hinge_budget'] for q in r],marker='s',label='Naive sum of individual call allowances')
    ax.set(xlabel='Quantile bins per marginal',ylabel='Quantisation allowance',
           title='Payoff-aware control variate: butterfly option')
    ax.legend();ax.grid(alpha=.3);fig.tight_layout()
    fig.savefig(out/'week14_payoff_budget_comparison.png',dpi=180);plt.close(fig)
    return records

if __name__=='__main__': execute()
