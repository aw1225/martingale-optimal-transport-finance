"""Week 12 floating LP candidate generator, never the mathematical verifier."""
from __future__ import annotations
from fractions import Fraction as F
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from .week11_exact import lognormal_certified_quantiles, build_certified_problem
from .week11 import solve_and_certify
from .week12_exact import build_exact_lifted,exact_lifted_weak_dual,exact_lifted_interval


def to_scipy(lp):
    def matrix(rows):
        rr=[]; cc=[]; dd=[]; b=[]
        for r,(d,v) in enumerate(rows):
            b.append(float(v))
            for k,a in d.items():
                rr.append(r);cc.append(k);dd.append(float(a))
        return sparse.csr_matrix((dd,(rr,cc)),shape=(len(rows),lp.nvar)),np.asarray(b)
    return (*matrix(lp.eqs),*matrix(lp.ineqs))


def float_candidate(lp,side='lower'):
    Aeq,beq,Aub,bub=to_scipy(lp)
    n=lp.n*lp.m
    bounds=[(0,None)]*n+[(-float(lp.wbox),float(lp.wbox))]*n+[(0,None)]*lp.n
    res=linprog([float(c) for c in lp.cost(side)], A_eq=Aeq,b_eq=beq,
                A_ub=Aub,b_ub=bub,bounds=bounds,method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError(f'{side}: {res.message}')
    rat=lambda t:F(float(t)).limit_denominator(10**8)
    lam=[rat(t) for t in res.eqlin.marginals]
    eta=[min(F(0),rat(t)) for t in res.ineqlin.marginals]
    proof=exact_lifted_weak_dual(lp,side,lam,eta)
    return {'lam':lam,'eta':eta,'proof':proof,
            'lp_price':F(str(float(res.fun))),'nit':res.nit,
            'eq_residual_inf':float(np.max(np.abs(Aeq@res.x-beq))),
            'ineq_violation':float(max(0,np.max(Aub@res.x-bub))),
            'nvar':lp.nvar,'ninequality':len(lp.ineqs)}


def run_comparison(n:int,fractions=(F(1,8),)):
    e=lognormal_certified_quantiles(n,F(1,8))
    l=lognormal_certified_quantiles(n,F(1,4))
    m=build_certified_problem(e,l,ratio=F(1),strike=F(1,25))
    gl=solve_and_certify(m,'lower')
    gu=solve_and_certify(m,'upper')
    lp=build_exact_lifted(m,e,l,fractions=fractions)
    lower=float_candidate(lp,'lower')
    upper=float_candidate(lp,'upper')
    L,U=exact_lifted_interval(lp,lower['proof'],upper['proof'])
    return dict(n=n,market=m,global_lower=gl,global_upper=gu,
                lifted_lower=lower,lifted_upper=upper,
                lifted_interval=(L,U),
                global_interval=(gl['continuum_bound'],gu['continuum_bound']),
                lp_counts=lp.coefficient_counts(),fractions=fractions)
