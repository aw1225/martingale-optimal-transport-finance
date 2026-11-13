"""Week 11 LP candidate generation. Final proof lives in week11_exact.py.

SciPy solves only suggest dual multipliers. Exact-rational verification is
independent of scipy and numpy; see scripts/verify_week11_certificate.py.
"""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from .week11_exact import (CertifiedMarginal,lognormal_certified_quantiles,
    build_certified_problem,_dual_exact_from_candidate,_check,verify_stored_dual,
    rational_json)

def solve_and_certify(market,side='lower'):
    """Float HiGHS supplies candidate; bound is proved with rational dual."""
    n,m=len(market['x']),len(market['y'])
    from scipy import sparse
    nn=n*m; total=nn+n
    ri=np.repeat(np.arange(n),m); cj=np.tile(np.arange(m),n)
    indices=np.arange(nn)
    ae=sparse.coo_matrix((np.ones(2*nn),
        (np.r_[ri,n+cj],np.r_[indices,indices])),shape=(n+m,total)).tocsr()
    dr=np.array([float(market['y'][j]-market['x'][i]) for i in range(n) for j in range(m)])
    ub_rows=np.r_[ri,n+ri,np.arange(n),n+np.arange(n),np.full(n,2*n)]
    ub_cols=np.r_[indices,indices,np.arange(nn,total),np.arange(nn,total),np.arange(nn,total)]
    ub_data=np.r_[dr,-dr,-np.ones(n),-np.ones(n),np.ones(n)]
    au=sparse.coo_matrix((ub_data,(ub_rows,ub_cols)),shape=(2*n+1,total)).tocsr()
    sign=1 if side=='lower' else -1
    c=np.r_[np.array([sign*float(v) for row in market['payoff'] for v in row]),np.zeros(n)]
    be=np.array([float(z) for z in market['mu']+market['nu']])
    bu=np.r_[np.zeros(2*n),float(market['delta'])]
    result=linprog(c,A_eq=ae,b_eq=be,A_ub=au,b_ub=bu,
        bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,
                                                 'dual_feasibility_tolerance':1e-9})
    if not result.success:raise RuntimeError(result.message)
    proof=_dual_exact_from_candidate(market,side,result.eqlin.marginals,result.ineqlin.marginals)
    return dict(**proof,raw_lp_value=F(str(result.fun)),
                continuum_bound=(max(F(0),proof['D']-market['payoff_budget']) if side=='lower'
                                 else -proof['D']+market['payoff_budget']),
                n=n,m=m)


def generate_continuum_certificate(n:int=4, ratio=F(1), strike=F(1,25)):
    early=lognormal_certified_quantiles(n,F(1,8))
    late=lognormal_certified_quantiles(n,F(1,4))
    market=build_certified_problem(early,late,ratio=ratio,strike=strike)
    lower=solve_and_certify(market,'lower')
    upper=solve_and_certify(market,'upper')
    _check(lower['continuum_bound']<=upper['continuum_bound'],'outer interval inverted')
    return market,lower,upper


