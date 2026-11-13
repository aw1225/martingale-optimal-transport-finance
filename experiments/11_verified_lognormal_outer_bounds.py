"""Reproduce Week 11 and write independently checkable rational certificates."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mot_finance.week11 import generate_continuum_certificate
from mot_finance.week11_exact import rational_json, _floor, _ceil


def main():
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    certs=[]; data=[]
    for n in (4,8,12,16,24,32):
        t=perf_counter();market,lower,upper=generate_continuum_certificate(n)
        duration=perf_counter()-t
        l=lower['continuum_bound'];u=upper['continuum_bound']
        outward_lower=F(_floor(l*10**9),10**9)
        outward_upper=F(_ceil(u*10**9),10**9)
        row=dict(n=n,lower=float(l),upper=float(u),
                 outward_lower_9dp=f'{float(outward_lower):.9f}',
                 outward_upper_9dp=f'{float(outward_upper):.9f}',width=float(u-l),
                 early_L1_budget=float(market['source_e']),late_L1_budget=float(market['target_e']),
                 martingale_budget=float(market['delta']),payoff_budget=float(market['payoff_budget']),
                 elapsed_s=duration)
        data.append(row)
        certs.append(rational_json(dict(n=n,early_v=F(1,8),late_v=F(1,4),
                     ratio=F(1),strike=F(1,25),
                     market=market,
                     lower=dict(lam=lower['lam'],eta=lower['eta'],D=lower['D'],
                                continuum_bound=lower['continuum_bound']),
                     upper=dict(lam=upper['lam'],eta=upper['eta'],D=upper['D'],
                                continuum_bound=upper['continuum_bound']))))
        print(f"n={n:2d} : [{float(l):.9f}, {float(u):.9f}], width={float(u-l):.9f}, {duration:.2f}s")
    exact_source=ROOT/'src'/'mot_finance'/'week11_exact.py'
    digest=hashlib.sha256(exact_source.read_bytes()).hexdigest()
    with open(out/'week11_verified_rational_certificates.json','w') as f:
        json.dump(dict(schema_version=1,method='rational-Taylor-Gaussian-and-exact-LP-dual',
                       exact_verifier_sha256=digest,configurations=certs),f,indent=2)
    with open(out/'week11_verified_continuum_bounds.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    fig,ax=plt.subplots(figsize=(7.1,4.7))
    ns=[r['n'] for r in data]
    ax.plot(ns,[r['lower'] for r in data],marker='o',label='Verified continuous lower enclosure')
    ax.plot(ns,[r['upper'] for r in data],marker='o',label='Verified continuous upper enclosure')
    ax.set(xlabel='Quantile bins per marginal',ylabel='Discounted price (S₀=1)',
           title='Rationally verified continuous lognormal MOT outer prices')
    ax.grid(True,alpha=.3);ax.legend(loc='best',fontsize=8)
    fig.tight_layout();fig.savefig(out/'week11_verified_outer_bounds.png',dpi=175);plt.close(fig)
    print('Verification input exported. Run: python scripts/verify_week11_certificates.py')

if __name__=='__main__':main()
