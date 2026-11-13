"""Week 13: SciPy candidate generator for audited per-bin and L1-cut LPs.

The optimiser never validates its own certificate: see week13_exact.py and
scripts/verify_week13_certificates.py.
"""
from __future__ import annotations
import time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from .week12 import to_scipy,run_comparison
from .week11_exact import lognormal_certified_quantiles,build_certified_problem
from .week13_exact import (RationalCut,build_cell_lp,exact_cell_weak_dual,
                            exact_cell_interval)


def solve_cell_lp(lp,side:str):
    Aeq,beq,Aub,bub=to_scipy(lp)
    n,m=lp.n,lp.m
    bounds=([(0,None)]*(n*m)+[(-float(lp.caps[j]),float(lp.caps[j]))
                               for i in range(n) for j in range(m)]
                      +[(0,None)]*n + ([(0,None)]*(n*m) if lp.abs_aux else []))
    st=time.perf_counter()
    res=linprog([float(z) for z in lp.cost(side)],
                A_eq=Aeq,b_eq=beq,A_ub=Aub,b_ub=bub,bounds=bounds,
                method='highs',options={
                  'primal_feasibility_tolerance':1e-9,
                  'dual_feasibility_tolerance':1e-9})
    elapsed=time.perf_counter()-st
    if not res.success: raise RuntimeError(f'{side} optimisation failed: {res.message}')
    rat=lambda q:F(int(round(float(q)*10**10)),10**10)
    lam=[rat(z) for z in res.eqlin.marginals]
    eta=[min(F(0),rat(z)) for z in res.ineqlin.marginals]
    cert=exact_cell_weak_dual(lp,side,lam,eta)
    nn=n*m
    residual=np.asarray(res.x[nn:2*nn]).reshape(n,m)
    L1=np.sum(np.abs(residual),axis=0)
    return dict(lam=lam,eta=eta,certificate=cert,primal=res.x,
                w=residual, L1=L1, runtime=elapsed,iter=int(res.nit),
                floating_objective=float(res.fun),
                eq_residual=float(np.max(np.abs(Aeq@res.x-beq))),
                ineq_violation=float(max(0,np.max(Aub@res.x-bub))),
                nvar=lp.nvar,nineq=len(lp.ineqs))


def adaptive_l1_cuts(market,early,late,side,*,max_rounds=3, cut_tol=2e-10,
                     fractions=None):
    """Column L1 cuts via exact rational bounds, candidates from float solver.

    The cut sign vector is a *valid* global inequality regardless of which
    candidate produced it. Cut addition is a heuristic, not a proof step.
    """
    n,m=len(market['x']),len(market['y'])
    cuts=[]; history=[]; used=set()
    for k in range(max_rounds+1):
        lp=build_cell_lp(market,early,late,fractions=fractions,cuts=cuts)
        fit=solve_cell_lp(lp,side)
        violations=fit['L1']-np.asarray([float(z) for z in lp.caps])
        max_bad=float(max(0,np.max(violations)))
        history.append({'round':k,'cuts':len(cuts), 'runtime':fit['runtime'],
                        'max_l1_violation':max_bad,
                        'interval_objective_float':float(fit['certificate']['D'])})
        if max_bad<=cut_tol or k==max_rounds:break
        additions=0
        for j in np.where(violations>cut_tol)[0]:
            sg=tuple(1 if z>=0 else -1 for z in fit['w'][:,j])
            key=(int(j),sg)
            if key not in used:
                used.add(key);cuts.append(RationalCut(int(j),sg));additions+=1
        if not additions:break
    return {'lp':lp,'fit':fit,'cuts':tuple(cuts), 'history':history,
            'max_l1_violation':max_bad,
            'total_solver_seconds':sum(r['runtime'] for r in history)}


def compare_methods(n,ratio=F(1),strike=F(1,25),rounds=2):
    early=lognormal_certified_quantiles(n,F(1,8))
    late=lognormal_certified_quantiles(n,F(1,4))
    mkt=build_certified_problem(early,late,ratio=ratio,strike=strike)
    baseline=run_comparison(n,(F(1,n),)) if ratio==1 and strike==F(1,25) else None
    cell={};cuts={}
    for side in ('lower','upper'):
        lp=build_cell_lp(mkt,early,late)
        cell[side]=(lp,solve_cell_lp(lp,side))
        cuts[side]=adaptive_l1_cuts(mkt,early,late,side,max_rounds=rounds)
    cell_int=exact_cell_interval(cell['lower'][0],cell['lower'][1]['certificate'],cell['upper'][1]['certificate'])
    cuts_int=exact_cell_interval(cuts['lower']['lp'],cuts['lower']['fit']['certificate'],cuts['upper']['fit']['certificate'])
    return {'n':n,'market':mkt,'early':early,'late':late,
            'baseline':baseline,'cell':cell,'cuts':cuts,
            'cell_interval':cell_int,'cut_interval':cuts_int,
            'ratio':F(ratio),'strike':F(strike)}
