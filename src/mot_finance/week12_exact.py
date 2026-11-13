"""Week 12: rigorously conservative lifted martingale LP in exact rationals.

This module does not import numerical optimisation packages. Gaussian values
are enclosed by the already-audited rational routines in week11_exact.
The exact weak-duality verifier works without an LP solver.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from typing import Dict
from .week11_exact import (normal_quantile, normal_cdf, exp_bracket,
                           _floor,_ceil, lognormal_certified_quantiles,
                           build_certified_problem)

SCALE = 10**11

def down(x: F, scale=SCALE) -> F:
    return F(_floor(x*scale),scale)

def up(x: F, scale=SCALE) -> F:
    return F(_ceil(x*scale),scale)

@lru_cache(None)
def shifted_lognormal_mass(p: F, v: F):
    """Rigorous enclosure for integral_0^p Q(u)du = Phi(Phi^-1(p)-v)."""
    if p==0:return F(0),F(0)
    if p==1:return F(1),F(1)
    zl,zu=normal_quantile(p)
    return down(normal_cdf(zl-v)[0]), up(normal_cdf(zu-v)[1])

@lru_cache(None)
def lognormal_quantile_enclosure(p: F,v:F):
    if not F(0)<p<F(1):raise ValueError('interior quantile required')
    zl,zu=normal_quantile(p)
    return down(exp_bracket(v*zl-v*v/2)[0]),up(exp_bracket(v*zu-v*v/2)[1])

@dataclass(frozen=True)
class Tangent:
    j: int
    side: str
    fraction: F
    slope: F
    intercept: F


def certified_tangent(j:int, m:int, y:F, v:F, fraction:F, side:str) -> Tangent:
    """Valid outer rational tangent for cell signed residual w_ij.

    Upper: w_ij <= slope*pi_ij + intercept.
    Lower: w_ij >= slope*pi_ij + intercept.
    All source bin allocations satisfy the bounds. Barycentre y is the
    *rational* node, not the unrounded lognormal conditional mean.
    """
    f=F(fraction)
    if not F(0)<f<1:raise ValueError('fraction must be interior')
    a=f/m; mass=F(1,m); width=max(a,mass-a)
    left=F(j,m); right=F(j+1,m)
    if side=='upper':
        p=left+a
        I0lo,I0hi=shifted_lognormal_mass(left,v)
        I1lo,I1hi=shifted_lognormal_mass(p,v)
        val= y*a-I1lo+I0hi   # upper bound on U(a)
        qlo,qhi=lognormal_quantile_enclosure(p,v)
    elif side=='lower':
        p=right-a
        I0lo,I0hi=shifted_lognormal_mass(p,v)
        I1lo,I1hi=shifted_lognormal_mass(right,v)
        val=y*a-I1hi+I0lo    # lower bound on L(a)
        qlo,qhi=lognormal_quantile_enclosure(p,v)
    else:raise ValueError('unknown tangent direction')
    slo,shi=y-qhi,y-qlo
    slope=F(_floor((slo+shi)*SCALE/F(2)+F(1,2)),SCALE)
    sr=max(abs(slope-slo),abs(slope-shi))
    if side=='upper':
        intercept=up(val-slope*a+sr*width)
    else:
        intercept=down(val-slope*a-sr*width)
    return Tangent(j,side,f,slope,intercept)

@dataclass
class ExactLP:
    market: dict
    n: int
    m: int
    nvar: int
    eqs: list
    ineqs: list
    wbox: F
    tangents: tuple
    def cost(self,side:str):
        sign=1 if side=='lower' else -1
        return [F(sign)*p for row in self.market['payoff'] for p in row]+[F(0)]*(self.n*self.m+self.n)
    def coefficient_counts(self):
        return {'variables':self.nvar,'equalities':len(self.eqs), 'inequalities':len(self.ineqs),
                'nonzeros_eq':sum(len(a) for a,b in self.eqs),
                'nonzeros_ub':sum(len(a) for a,b in self.ineqs)}


def build_exact_lifted(market:dict,early,late, fractions=(F(1,8),)) -> ExactLP:
    x,y=market['x'],market['y'];n,m=len(x),len(y);nn=n*m
    if n<2 or m<2:raise ValueError('need two marginal grids')
    if early.nodes!=x or late.nodes!=y:raise ValueError('market/marginal mismatch')
    if tuple(market['mu'])!=(F(1,n),)*n or tuple(market['nu'])!=(F(1,m),)*m:
        raise ValueError('only equal mass quantile cells supported')
    fractions=tuple(sorted(set(F(f) for f in fractions)))
    tangents=tuple(certified_tangent(j,m,y[j],late.v,f,side)
       for j in range(m) for f in fractions for side in ('upper','lower'))
    pi=lambda i,j:i*m+j
    w=lambda i,j:nn+i*m+j
    s=lambda i:2*nn+i
    def nz(d):return {k:v for k,v in d.items() if v}
    eqs=[];ineq=[]
    # Exact rational marginal equalities.
    for i in range(n):eqs.append((nz({pi(i,j):F(1) for j in range(m)}),F(1,n)))
    for j in range(m):eqs.append((nz({pi(i,j):F(1) for i in range(n)}),F(1,m)))
    # Barycentre rounding requires row and column *inequalities*, not equalities.
    for i in range(n):
        dr={w(i,j):F(1) for j in range(m)}
        dr.update({pi(i,j):-(y[j]-x[i]) for j in range(m)})
        cap=early.radii[i]/n
        ineq.append((nz(dr),cap))
        ineq.append((nz({k:-v for k,v in dr.items()}),cap))
    for j in range(m):
        dr={w(i,j):F(1) for i in range(n)}
        cap=late.radii[j]/m
        ineq.append((dr,cap))
        ineq.append((nz({k:-v for k,v in dr.items()}),cap))
    # Week 11 global L1 martingale budget.
    for i in range(n):
        drift={pi(i,j): y[j]-x[i] for j in range(m)}
        drift[s(i)]=-F(1)
        ineq.append((nz(drift),F(0)))
        ineq.append((nz({k:(-v if k!=s(i) else v) for k,v in drift.items()}),F(0)))
    ineq.append(({s(i):F(1) for i in range(n)},market['delta']))
    # Conservative tangent envelopes for all pi_ij.
    for t in tangents:
        for i in range(n):
            if t.side=='upper':
                ineq.append((nz({w(i,t.j):F(1),pi(i,t.j):-t.slope}),t.intercept))
            else:
                ineq.append((nz({w(i,t.j):-F(1),pi(i,t.j):t.slope}),-t.intercept))
    # All cell errors are bounded by the global certified L1 quantisation error.
    return ExactLP(market,n,m,2*nn+n,eqs,ineq,late.first_abs_upper,tangents)


def exact_lifted_weak_dual(lp:ExactLP,side:str,lam:list[F],eta:list[F]):
    """Rational global lower bound on min_{v feasible} c^T v.

    Only uses exact equalities, exact conservative inequalities, sum pi=1,
    sum s<=delta, pi,s>=0, |w_ij|<=wbox. No reliance on solver tolerances.
    """
    if side not in ('lower','upper'):raise ValueError('invalid pricing direction')
    if len(lam)!=len(lp.eqs) or len(eta)!=len(lp.ineqs):
        raise ArithmeticError('wrong dimensions')
    if not all(isinstance(z,F) for z in lam+eta):raise ArithmeticError('nonrational candidate')
    if any(z>0 for z in eta):raise ArithmeticError('inequality multiplier must be <=0')
    r=lp.cost(side)
    dual=F(0)
    for t,(row,b) in zip(lam,lp.eqs):
        dual+=t*b
        if t:
            for k,a in row.items():r[k]-=t*a
    for t,(row,b) in zip(eta,lp.ineqs):
        dual+=t*b
        if t:
            for k,a in row.items():r[k]-=t*a
    nn=lp.n*lp.m
    pi_correction=min(F(0),*r[:nn])
    w_correction=-lp.wbox*sum((abs(z) for z in r[nn:2*nn]),F(0))
    s_correction=lp.market['delta']*min(F(0),*r[2*nn:])
    lower=dual+pi_correction+w_correction+s_correction
    return {'D':lower,'raw':dual,'pi_correction':pi_correction,
            'w_correction':w_correction,'s_correction':s_correction,
            'max_redcost':max(abs(v) for v in r)}


def exact_lifted_interval(lp:ExactLP,lower,upper):
    """Input two exact signed weak-dual objects; return continuous enclosure."""
    a=lp.market['payoff_budget']
    lo=max(F(0),lower['D']-a)
    hi=-upper['D']+a
    if lo>hi:raise ArithmeticError('inverted interval')
    return lo,hi


def rational_export(o):
    if isinstance(o,F):return str(o)
    if isinstance(o,Tangent):return {'j':o.j,'side':o.side,'fraction':str(o.fraction),
            'slope':str(o.slope),'intercept':str(o.intercept)}
    if isinstance(o,dict):return {str(k):rational_export(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)):return [rational_export(v) for v in o]
    return o
