"""Week 16: certified Bachelier lifted + terminal-cell L1 MOT relaxation.

All coefficient construction and dual checking use exact Fraction arithmetic.
This file deliberately does not change any Week 11-14 exact-source modules
whose hashes are referenced by existing historical certificate manifests.

Tangent capacities for Bachelier Y=1+v*Z use the primitive
I(p)=integral_0^p Q_Y(u)du = p-v*phi(Phi^{-1}(p)).
"""
from __future__ import annotations
from fractions import Fraction as F
from functools import lru_cache
from .week11_exact import normal_quantile,normal_cdf,rounded_up
from .week14_exact import normal_pdf,pdf_on_bracket
from .week12_exact import (Tangent,ExactLP,down,up,SCALE)
from .week13_exact import CellLP


def _check(cond,reason):
    if not cond: raise ArithmeticError(reason)


@lru_cache(maxsize=None)
def _normal_partial_first_moment(p:F,v:F):
    """Rational interval for E[Y * 1_{F_Y(Y)<=p}] with Y=1+v Z."""
    p=F(p);v=F(v)
    _check(F(0)<=p<=F(1) and v>0,'invalid truncated-moment input')
    if p in (0,1):return (p,p)
    z=normal_quantile(p)
    plo,phi=pdf_on_bracket(*z)
    return down(p-v*phi),up(p-v*plo)


@lru_cache(maxsize=None)
def _normal_price_quantile(p:F,v:F):
    zlo,zhi=normal_quantile(p)
    return down(1+v*zlo),up(1+v*zhi)


def normal_bin_tangent(j:int,m:int,y:F,v:F,fraction:F,side:str):
    """Exact rational globally valid tangent of signed terminal-bin capacity.

    For any coupling projected from a continuous Bachelier distribution,
    U_j(a)>=w_ij>=L_j(a); upper tangent to concave U, lower tangent to
    convex L. Errors in Gaussian moments AND tangent slopes are outward.
    """
    f=F(fraction);v=F(v);y=F(y)
    _check(0<=j<m and 0<f<1 and v>0,'invalid tangent arguments')
    a=f/m;left=F(j,m);right=F(j+1,m)
    width=max(a,F(1,m)-a)
    if side=='upper':
        p=left+a
        L=_normal_partial_first_moment(left,v)
        R=_normal_partial_first_moment(p,v)
        val_hi=y*a-R[0]+L[1]
    elif side=='lower':
        p=right-a
        L=_normal_partial_first_moment(p,v)
        R=_normal_partial_first_moment(right,v)
        val_lo=y*a-R[1]+L[0]
    else:raise ValueError('unknown tangent side')
    qlo,qhi=_normal_price_quantile(p,v)
    slo,shi=y-qhi,y-qlo
    slope=F((slo+shi)*SCALE//2,SCALE)
    sr=max(abs(slope-slo),abs(slope-shi))
    intercept=(up(val_hi-slope*a+sr*width) if side=='upper'
               else down(val_lo-slope*a-sr*width))
    return Tangent(j,side,f,slope,intercept)


def normal_bin_abs_errors(late):
    """Upper bounds on E[|Y-y_j| 1_{Y in bin_j}], with rational node y_j."""
    n=len(late.nodes);v=late.v
    _check(2<=n<=32 and v>0,'unsupported Bachelier bin count')
    endpoints=[None]+[normal_quantile(F(j,n)) for j in range(1,n)]+[None]
    pdf=[(F(0),F(0)) if j in (0,n) else pdf_on_bracket(*endpoints[j])
         for j in range(n+1)]
    out=[]
    for j,y in enumerate(late.nodes):
        z=(y-1)/v
        lo,hi=normal_cdf(z)
        _check(lo>F(j,n) and hi<F(j+1,n),'rational split outside quantile bin')
        pl,pu=normal_pdf(z)
        phi_term=v*(2*pu-pdf[j][0]-pdf[j+1][0])
        a=2*lo-F(2*j+1,n);b=2*hi-F(2*j+1,n)
        linear_hi=max((y-1)*a,(y-1)*b)
        upper=rounded_up(linear_hi+phi_term,10**12)
        _check(upper>0,'nonpositive bin absolute bound')
        out.append(upper)
    # Different rounding of independently bounded bins can exceed the
    # separately computed global bound by a few units in the last place.
    _check(sum(out,F(0))<=late.first_abs_upper+F(1,10**8),
           'unexpected disagreement with certified total bin error')
    return tuple(out)


def build_bachelier_lifted_lp(market,early,late,*,fractions=None,cellwise=True):
    """Bachelier counterpart of Week 12's lifted LP (unaltered source).

    Returns Week 13 CellLP so its proven rational weak dual checker can be
    reused exactly, including pi/s/w/t variable domains and corrections.
    """
    x,y=market['x'],market['y'];n,m=len(x),len(y);nn=n*m
    _check(n>=2 and m>=2 and tuple(x)==early.nodes and tuple(y)==late.nodes,
           'market/marginal mismatch')
    _check(all(u==F(1,n) for u in market['mu']) and
           all(v==F(1,m) for v in market['nu']),'equal-quantile masses expected')
    if fractions is None:fractions=(F(1,n),)
    fractions=tuple(sorted(set(F(f) for f in fractions)))
    tangents=tuple(normal_bin_tangent(j,m,y[j],late.v,f,side)
                   for j in range(m) for f in fractions
                   for side in ('upper','lower'))
    pi=lambda i,j:i*m+j
    w=lambda i,j:nn+i*m+j
    s=lambda i:2*nn+i
    nz=lambda d:{k:v for k,v in d.items() if v}
    eqs=[];ineq=[]
    for i in range(n):eqs.append(({pi(i,j):F(1) for j in range(m)},F(1,n)))
    for j in range(m):eqs.append(({pi(i,j):F(1) for i in range(n)},F(1,m)))
    for i in range(n):
        dr={w(i,j):F(1) for j in range(m)}
        dr.update({pi(i,j):-(y[j]-x[i]) for j in range(m)})
        cap=early.radii[i]/n
        ineq.append((nz(dr),cap));ineq.append((nz({k:-v for k,v in dr.items()}),cap))
    for j in range(m):
        dr={w(i,j):F(1) for i in range(n)}
        cap=late.radii[j]/m
        ineq.append((dr,cap));ineq.append((nz({k:-v for k,v in dr.items()}),cap))
    for i in range(n):
        dr={pi(i,j):y[j]-x[i] for j in range(m)}
        dr[s(i)]=-F(1)
        ineq.append((nz(dr),F(0)))
        ineq.append((nz({k:(-v if k!=s(i) else v) for k,v in dr.items()}),F(0)))
    ineq.append(({s(i):F(1) for i in range(n)},market['delta']))
    for t in tangents:
        for i in range(n):
            if t.side=='upper':
                ineq.append((nz({w(i,t.j):F(1),pi(i,t.j):-t.slope}),t.intercept))
            else:
                ineq.append((nz({w(i,t.j):-F(1),pi(i,t.j):t.slope}),-t.intercept))
    caps=normal_bin_abs_errors(late)
    base=ExactLP(market,n,m,2*nn+n,eqs,ineq,late.first_abs_upper,tangents)
    return CellLP(base,caps,(),bool(cellwise))
