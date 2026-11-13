"""Week 10: reusable lifted LPs, terminal-residual elimination, and exact rational LP witnesses.

Do not confuse finite-rational certificates with outward-rounded continuum prices.
The latter also require certified lognormal quantiles, moments and cdf evaluations.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter
from typing import Any
import json
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from .core import DiscreteMOT
from .week7 import outer_bound_problem
from .week8 import build_lifted_lp, LiftedLP, _conservative_signed_lower


def _require(condition: bool, message: str):
    """Always-on verification, including when Python is invoked with -O."""
    if not condition:
        raise AssertionError(message)


def q(x: Any, max_denominator: int=65536) -> F:
    """Rationalise solver candidates; exact certificates are checked afterwards."""
    return F(float(x)).limit_denominator(max_denominator)


def rational_mot_problem():
    """A nontrivial but exactly feasible one-step martingale market."""
    x=[F(1,2),F(1),F(3,2)]
    y=[F(0),F(1,2),F(1),F(3,2),F(2)]
    mu=[F(1,4),F(1,2),F(1,4)]
    # explicit martingale witness with symmetric 1/2 increments
    witness=[[F(1,8),F(0),F(1,8),F(0),F(0)],
             [F(0),F(1,4),F(0),F(1,4),F(0)],
             [F(0),F(0),F(1,8),F(0),F(1,8)]]
    nu=[sum(row[j] for row in witness) for j in range(len(y))]
    payoff=[[max(F(0), yy-xx-F(1,4)) for yy in y] for xx in x]
    _require(all((sum(row) == mu[i] for i, row in enumerate(witness))), 'Exact-arithmetic certificate check failed')
    _require(all((sum((witness[i][j] * (y[j] - x[i]) for j in range(len(y)))) == 0 for i in range(len(x)))), 'Exact-arithmetic certificate check failed')
    return dict(x=x,y=y,mu=mu,nu=nu,payoff=payoff,witness=witness)


def verify_exact_mot_certificate(market: dict, pi: list[list[F]], a: list[F], b: list[F], h: list[F], side: str):
    """Checks *exactly* primal feasibility, dual feasibility and objective equality."""
    x,y,mu,nu,phi=(market[k] for k in ['x','y','mu','nu','payoff'])
    n,m=len(x),len(y)
    _require(side in ('lower', 'upper'), 'Exact-arithmetic certificate check failed')
    sign=1 if side=='lower' else -1
    _require(len(pi) == n and all((len(row) == m for row in pi)), 'Exact-arithmetic certificate check failed')
    _require(all((t >= 0 for row in pi for t in row)), 'Exact-arithmetic certificate check failed')
    _require(all((sum(pi[i]) == mu[i] for i in range(n))), 'Exact-arithmetic certificate check failed')
    _require(all((sum((pi[i][j] for i in range(n))) == nu[j] for j in range(m))), 'Exact-arithmetic certificate check failed')
    _require(all((sum((pi[i][j] * (y[j] - x[i]) for j in range(m))) == 0 for i in range(n))), 'Exact-arithmetic certificate check failed')
    _require(all((a[i] + b[j] + h[i] * (y[j] - x[i]) <= sign * phi[i][j] for i in range(n) for j in range(m))), 'Exact-arithmetic certificate check failed')
    primal=sum(sign*phi[i][j]*pi[i][j] for i in range(n) for j in range(m))
    dual=sum(mu[i]*a[i] for i in range(n))+sum(nu[j]*b[j] for j in range(m))
    _require(primal == dual, f'exact nonzero duality gap {primal - dual}')
    return dict(side=side,signed_primal=primal,signed_dual=dual,market_price=sign*primal,
                pi=pi, a=a,b=b,h=h)


def exact_rational_mot_certificate(market:dict,side='lower',max_denominator=65536)->dict:
    """Use a floating LP only to FIND a candidate, then check it with Fraction.

    Should the rationalised candidate not satisfy all equalities exactly, fail rather
    than silently call a floating solution an exact proof.
    """
    from .core import DiscreteMOT
    x,y,mu,nu,phi=(market[k] for k in ['x','y','mu','nu','payoff'])
    problem=DiscreteMOT(x=np.array(x,float),y=np.array(y,float),
            mu=np.array(mu,float),nu=np.array(nu,float),payoff=np.array(phi,float))
    n,m=len(x),len(y); nn=n*m
    # Direct LP constraint matrix deliberately independently assembled.
    A=np.zeros((2*n+m,nn),dtype=float)
    for i in range(n):
        for j in range(m):
            k=i*m+j
            A[i,k]=1.
            A[n+j,k]=1.
            A[n+m+i,k]=float(y[j]-x[i])
    b_eq=np.r_[np.asarray(mu,float),np.asarray(nu,float),np.zeros(n)]
    sign=1 if side=='lower' else -1
    obj=np.array([sign*float(phi[i][j]) for i in range(n) for j in range(m)])
    sol=linprog(obj,A_eq=A,b_eq=b_eq,bounds=(0,None),method='highs',
                options={'presolve':True})
    if not sol.success:raise RuntimeError(sol.message)
    pi=[[q(sol.x[i*m+j],max_denominator) for j in range(m)] for i in range(n)]
    d=[q(v,max_denominator) for v in sol.eqlin.marginals]
    # Keeping the column multipliers and hedge deltas and repairing each
    # source intercept via a rational min creates an exactly feasible dual.
    b=d[n:n+m]
    h=d[n+m:n+m+n]
    a=[min(sign*phi[i][j]-b[j]-h[i]*(y[j]-x[i]) for j in range(m)) for i in range(n)]
    result=verify_exact_mot_certificate(market,pi,a,b,h,side)
    return result


def fraction_json(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,dict):return {str(k):fraction_json(t) for k,t in v.items()}
    if isinstance(v,(list,tuple)):return [fraction_json(t) for t in v]
    return v


def _validate_same_mean(early,late):
    a=float(np.dot(early.masses,early.nodes))
    b=float(np.dot(late.masses,late.nodes))
    if abs(a-b)>1e-11*max(1,abs(a),abs(b)):
        raise ValueError('reduced formulation requires matching discrete means')


@dataclass
class CompiledLifted:
    # selected LP matrices with original problem retained for independent residual checks
    aeq:sparse.csr_matrix
    beq:np.ndarray
    aub:sparse.csr_matrix
    bub:np.ndarray
    bounds:list
    nsource:int
    ntarget:int
    ebound:np.ndarray
    budget:float
    map_to_full:sparse.csr_matrix
    original:LiftedLP
    variant:str


def compile_lifted(early,late,*,fractions,variant='full',volatility=.23,maturity=1.,s0=1.):
    """Compile a reusable LP for BOTH pricing directions with identical constraints.

    'reduced': eliminate last-source terminal residual in each target bin,
    remove two redundant equalities and add bounds for eliminated residuals.
    This maintains exact-arithmetic equivalence when means agree; it can
    increase matrix fill-in, so speed-ups are NOT assumed.
    """
    if variant not in ('full','reduced','drop_equalities'):
        raise ValueError('unknown LP variant')
    if variant!='full':
        _validate_same_mean(early,late)
    full=build_lifted_lp(early,late,fractions=fractions,volatility=volatility,
                         maturity=maturity,s0=s0)
    nx,ny=full.nsource,full.ntarget
    nn=nx*ny
    nfull=2*nn+nx
    if variant=='full':
        T=sparse.identity(nfull,format='csr')
        return CompiledLifted(full.aeq,full.beq,full.aub,full.bub,full.bounds,
                              nx,ny,full.ebound,full.budget,T,full,variant)
    # Always omit last target mass and last source drift; both follow from
    # the remaining constraints and the matching mean condition.
    keep=np.r_[np.arange(nx),np.arange(nx,nx+ny-1),
               np.arange(nx+ny,nx+ny+nx-1),
               np.arange(2*nx+ny,2*nx+2*ny)]
    if variant=='drop_equalities':
        T=sparse.identity(nfull,format='csr')
        return CompiledLifted(full.aeq[keep].tocsr(),full.beq[keep],full.aub,full.bub,
                              full.bounds,nx,ny,full.ebound,full.budget,T,full,variant)
    # Map reduced coordinates r=[pi, e(first nx-1 rows),z] to full vector.
    nred=nn+(nx-1)*ny+nx
    rr=[]; cc=[]; vv=[]
    for p in range(nn):rr.append(p);cc.append(p);vv.append(1.)
    for i in range(nx-1):
        for j in range(ny):
            r=nn+i*ny+j;c=nn+i*ny+j
            rr.append(r);cc.append(c);vv.append(1.)
            rr.append(nn+(nx-1)*ny+j);cc.append(c);vv.append(-1.)
    for i in range(nx):
        rr.append(2*nn+i);cc.append(nn+(nx-1)*ny+i);vv.append(1.)
    T=sparse.coo_matrix((vv,(rr,cc)),shape=(nfull,nred)).tocsr()
    # terminal error column equalities become zero automatically; all original
    # mass and source constraints except redundant source drift remain.
    keep_red=np.r_[np.arange(nx),np.arange(nx,nx+ny-1),
                   np.arange(nx+ny,nx+ny+nx-1)]
    aeq=(full.aeq[keep_red]@T).tocsr()
    aub=(full.aub@T).tocsr()
    # Bounds on last source's eliminated e_{last,j} must become inequalities.
    rows=[]; cols=[]; values=[]
    for j in range(ny):
        for i in range(nx-1):
            rows.extend((2*j,2*j+1))
            cols.extend((nn+i*ny+j,nn+i*ny+j))
            values.extend((-1.,1.))
    aux=sparse.coo_matrix((values,(rows,cols)),shape=(2*ny,nred)).tocsr()
    aub=sparse.vstack([aub,aux],format='csr')
    bub=np.r_[full.bub,np.repeat(full.ebound,2)]
    bounds=full.bounds[:nn+(nx-1)*ny]+full.bounds[2*nn:]
    return CompiledLifted(aeq,full.beq[keep_red],aub,bub,bounds,nx,ny,full.ebound,
                          full.budget,T,full,variant)


def _signed_dual_bound(solution,lp:CompiledLifted,obj:np.ndarray)->dict:
    """A *numerical* algebraic weak-duality bound, corrected for reduced costs.

    Uses pi >=0 and sum pi=1, |e_ij| <= bin error /2, z>=0 and sum z <= eY.
    Extra eliminated-e inequalities are already included in lp.aub.
    """
    lam=np.asarray(solution.eqlin.marginals,float)
    eta=np.minimum(np.asarray(solution.ineqlin.marginals,float),0.)
    red=obj-lp.aeq.T@lam-lp.aub.T@eta
    nx,ny=lp.nsource,lp.ntarget; nn=nx*ny
    ne=(nx-1)*ny if lp.variant=='reduced' else nn
    cp=min(0.,float(np.min(red[:nn])))
    ce=-float(np.sum(np.abs(red[nn:nn+ne].reshape(-1,ny))*lp.ebound[None,:]))
    cz=min(0.,float(np.min(red[nn+ne:]))) * lp.budget
    return dict(lower=float(lam@lp.beq+eta@lp.bub+cp+ce+cz),
                pi_correction=cp,e_correction=ce,z_correction=cz,
                max_reduced_cost=float(np.max(np.abs(red))))


def solve_compiled(lp:CompiledLifted,early,late,*,side='lower',payoff_kind='increment',strike=.04,
                   feasibility_tol=1e-9)->dict:
    sign=1 if side=='lower' else -1 if side=='upper' else None
    if sign is None:raise ValueError('side must be lower or upper')
    prob=outer_bound_problem(early,late,payoff_kind=payoff_kind,strike=strike)
    nn=lp.nsource*lp.ntarget
    c_full=np.r_[sign*prob.payoff.ravel(),np.zeros(nn+lp.nsource)]
    c=np.asarray(lp.map_to_full.T@c_full).ravel()
    start=perf_counter()
    res=linprog(c,A_eq=lp.aeq,b_eq=lp.beq,A_ub=lp.aub,b_ub=lp.bub,bounds=lp.bounds,
                method='highs',options={'primal_feasibility_tolerance':feasibility_tol,
                                        'dual_feasibility_tolerance':feasibility_tol})
    t=perf_counter()-start
    if not res.success:raise RuntimeError(res.message)
    full=np.asarray(lp.map_to_full@res.x).ravel()
    full_lp=lp.original
    eq_err=float(np.max(np.abs(full_lp.aeq@full-full_lp.beq)))
    ub_err=float(np.max(full_lp.aub@full-full_lp.bub))
    pi=full[:nn].reshape(lp.nsource,lp.ntarget)
    drift=np.sum(pi*(late.nodes[None,:]-early.nodes[:,None]),axis=1)
    price=float(np.sum(pi*prob.payoff))
    d=_signed_dual_bound(res,lp,c)
    return dict(price=price,signed_dual_lower=d['lower'],
                numeric_duality_gap=sign*price-d['lower'],
                runtime_s=t,eq_inf=eq_err,ub_violation=ub_err,
                drift_l1=float(np.sum(np.abs(drift))),
                nvars=lp.aeq.shape[1],n_eq=lp.aeq.shape[0],n_ub=lp.aub.shape[0],
                nnz_eq=lp.aeq.nnz,nnz_ub=lp.aub.nnz,
                variant=lp.variant,side=side,dual_corrections=d,pi=pi)


def compare_variants(early,late,*,n_cuts=1,strike=.04,kind='increment'):
    from .week9 import mass_adapted_fractions,call_projection_allowance
    fs=mass_adapted_fractions(len(early.nodes),f'{n_cuts}-cut')
    err=call_projection_allowance(early,late,payoff_kind=kind,strike=strike)
    out=[]
    for var in ('full','drop_equalities','reduced'):
        ta=perf_counter()
        lp=compile_lifted(early,late,fractions=fs,variant=var)
        tb=perf_counter()-ta
        lo=solve_compiled(lp,early,late,side='lower',payoff_kind=kind,strike=strike)
        hi=solve_compiled(lp,early,late,side='upper',payoff_kind=kind,strike=strike)
        out.append(dict(variant=var,assembly_s=tb,solve_s=lo['runtime_s']+hi['runtime_s'],
                        total_s=tb+lo['runtime_s']+hi['runtime_s'],
                        lower_outer=lo['signed_dual_lower']-err,
                        upper_outer=-hi['signed_dual_lower']+err,
                        width=-hi['signed_dual_lower']-lo['signed_dual_lower']+2*err,
                        nvars=lo['nvars'],n_eq=lo['n_eq'],n_ub=lo['n_ub'],
                        nnz_eq=lo['nnz_eq'],nnz_ub=lo['nnz_ub'],
                        eq_error=max(lo['eq_inf'],hi['eq_inf']),
                        ub_error=max(lo['ub_violation'],hi['ub_violation']),
                        dual_gap=max(lo['numeric_duality_gap'],hi['numeric_duality_gap'])))
    return out


def rational_projection_counterexample():
    """A fully exact discrete parent martingale whose asymmetric quantisers break convex order.

    X=Y on {0,1,2,3}, each mass 1/4. Early grid is identity;
    late quantiser maps {0,1}->1/2 and {2,3}->5/2.
    Exact MOT on these *quantised* marginals is infeasible, yet the relaxed
    LP is feasible because the true parent model projects into it.
    """
    fine=[F(0),F(1),F(2),F(3)]
    x=fine
    y=[F(1,2),F(5,2)]
    mu=[F(1,4)]*4
    nu=[F(1,2)]*2
    # parent discrete model has Y=X a.s.
    projection=[[F(1,4),F(0)],[F(1,4),F(0)],
                [F(0),F(1,4)],[F(0),F(1,4)]]
    residual=[sum((y[j]-x[i])*projection[i][j] for j in range(2)) for i in range(4)]
    _require(sum((abs(v) for v in residual)) == F(1, 2), 'Exact-arithmetic certificate check failed')
    payoff=[[max(F(0),yy-xx-F(1,2)) for yy in y] for xx in x]
    return dict(x=x,y=y,mu=mu,nu=nu,payoff=payoff,witness=projection,
                delta=F(1,2),early_l1=F(0),late_l1=F(1,2),
                exact_parent_price=F(0),projection_allowance=F(1,4))


def exact_rational_relaxed_bound(market:dict,side='lower',max_denominator=65536):
    """Proof-quality rational primal/dual certificates for the relaxed MOT LP.

    Uses float SciPy only to propose a vertex and dual multipliers. Every
    reported mathematical claim is re-checked using exact Fraction arithmetic.
    """
    x,y,mu,nu,phi=(market[k] for k in ['x','y','mu','nu','payoff'])
    delta=market['delta']
    nx,ny=len(x),len(y);nn=nx*ny;nv=nn+nx
    sign=1 if side=='lower' else -1 if side=='upper' else None
    if sign is None:raise ValueError('invalid side')
    aeq=np.zeros((nx+ny,nv));beq=np.array(mu+nu,float)
    aub=np.zeros((2*nx+1,nv));bub=np.zeros(2*nx+1);bub[-1]=float(delta)
    c=np.zeros(nv)
    for i in range(nx):
        for j in range(ny):
            k=i*ny+j;aeq[i,k]=1.;aeq[nx+j,k]=1.
            d=float(y[j]-x[i]);aub[i,k]=d;aub[nx+i,k]=-d
            c[k]=sign*float(phi[i][j])
        aub[i,nn+i]=-1.;aub[nx+i,nn+i]=-1.
        aub[2*nx,nn+i]=1.
    sol=linprog(c,A_eq=aeq,b_eq=beq,A_ub=aub,b_ub=bub,bounds=(0,None),method='highs')
    if not sol.success:raise RuntimeError(sol.message)
    pi=[[q(sol.x[i*ny+j],max_denominator) for j in range(ny)] for i in range(nx)]
    z=[q(v,max_denominator) for v in sol.x[nn:]]
    lam=[q(v,max_denominator) for v in sol.eqlin.marginals]
    eta=[min(F(0),q(v,max_denominator)) for v in sol.ineqlin.marginals]
    eta[-1]=min(eta[-1],*(eta[i]+eta[nx+i] for i in range(nx)))
    b=lam[nx:];h=[eta[i]-eta[nx+i] for i in range(nx)]
    a=[min(sign*phi[i][j]-b[j]-h[i]*(y[j]-x[i]) for j in range(ny)) for i in range(nx)]
    _require(all((v >= 0 for row in pi for v in row)), 'Exact-arithmetic certificate check failed')
    _require(all((v >= 0 for v in z)), 'Exact-arithmetic certificate check failed')
    _require(all((sum(pi[i]) == mu[i] for i in range(nx))), 'Exact-arithmetic certificate check failed')
    _require(all((sum((pi[i][j] for i in range(nx))) == nu[j] for j in range(ny))), 'Exact-arithmetic certificate check failed')
    _require(all((sum((pi[i][j] * (y[j] - x[i]) for j in range(ny))) <= z[i] for i in range(nx))), 'Exact-arithmetic certificate check failed')
    _require(all((-sum((pi[i][j] * (y[j] - x[i]) for j in range(ny))) <= z[i] for i in range(nx))), 'Exact-arithmetic certificate check failed')
    _require(sum(z) <= delta, 'Exact-arithmetic certificate check failed')
    _require(all((a[i] + b[j] + h[i] * (y[j] - x[i]) <= sign * phi[i][j] for i in range(nx) for j in range(ny))), 'Exact-arithmetic certificate check failed')
    _require(all((-(eta[i] + eta[nx + i]) + eta[-1] <= 0 for i in range(nx))), 'Exact-arithmetic certificate check failed')
    primal=sum(sign*pi[i][j]*phi[i][j] for i in range(nx) for j in range(ny))
    dual=sum(mu[i]*a[i] for i in range(nx))+sum(nu[j]*b[j] for j in range(ny))+delta*eta[-1]
    _require(primal == dual, f'exact rational relaxed-LP duality gap {primal - dual}')
    return dict(side=side,signed_primal=primal,signed_dual=dual,price=sign*primal,
                pi=pi,z=z,a=a,b=b,h=h,eta=eta)
