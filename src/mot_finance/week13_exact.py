"""Week 13: per-bin rational capacities and independently audited LP certificates.

For Y partitioned into equiprobable quantile bins B_j, w_ij is the signed
terminal quantisation error assigned to source bin A_i. Then
sum_i |w_ij| <= E[|Y-y_j| 1_{Y in B_j}] <= e_j.

This module uses only the Python standard library. It never calls an LP solver.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from .week11_exact import (
    normal_quantile, normal_cdf, _lognormal_threshold, rounded_up,
    build_certified_problem, lognormal_certified_quantiles,
)
from .week12_exact import (ExactLP, build_exact_lifted, exact_lifted_interval)


def _must(cond, what):
    if not cond:
        raise ArithmeticError(what)


@lru_cache(maxsize=128)
def terminal_bin_abs_error_upper(nodes: tuple[F, ...], v: F) -> tuple[F, ...]:
    """Rational upper bounds on E[|Y-y_j| 1_{Y in B_j}].

    Uses exact split at price y_j and certified Gaussian tail moments. It
    incorporates rational node-rounding error, not just true barycentres.
    """
    n = len(nodes)
    _must(n >= 2 and v > 0 and all(x > 0 for x in nodes), 'invalid marginal')
    bounds = [None] + [normal_quantile(F(j, n)) for j in range(1, n)] + [None]
    out = []
    for j, x in enumerate(nodes):
        zl, zu = _lognormal_threshold(x, v)
        left, right = F(j, n), F(j+1, n)
        _must(normal_cdf(zl)[0] >= left and normal_cdf(zu)[1] <= right,
              'node threshold outside its terminal quantile bin')
        Mleft_hi = F(0) if j == 0 else normal_cdf(bounds[j][1]-v)[1]
        Mright_hi = F(1) if j == n-1 else normal_cdf(bounds[j+1][1]-v)[1]
        pstar_hi = normal_cdf(zu)[1]
        Mstar_lo = normal_cdf(zl-v)[0]
        bound = x*(2*pstar_hi-left-right) + Mright_hi+Mleft_hi-2*Mstar_lo
        _must(bound >= 0,'negative absolute error bound')
        out.append(rounded_up(bound,10**12))
    return tuple(out)


def capacities_from_marginal(marginal):
    caps=terminal_bin_abs_error_upper(tuple(marginal.nodes),marginal.v)
    _must(sum(caps,F(0)) >= marginal.first_abs_upper-F(1,10**9),
          'bin budget conflicts with older certified total')
    return caps


@dataclass(frozen=True)
class RationalCut:
    """Valid upper inequality sum_i signs[i] w_ij <= e_j."""
    j: int
    signs: tuple[int, ...]

    def __post_init__(self):
        _must(all(s in (-1,0,1) for s in self.signs), 'invalid signed cut')


@dataclass
class CellLP:
    base: ExactLP
    caps: tuple[F,...]
    cuts: tuple[RationalCut,...]
    abs_aux: bool = False

    @property
    def n(self): return self.base.n
    @property
    def m(self): return self.base.m
    @property
    def nvar(self): return self.base.nvar + (self.n*self.m if self.abs_aux else 0)
    @property
    def eqs(self): return self.base.eqs
    @property
    def market(self): return self.base.market
    @property
    def ineqs(self):
        """Reuse original exact LP constraints, append exact valid L1 cuts."""
        nn=self.n*self.m
        rows=list(self.base.ineqs)
        for cut in self.cuts:
            _must(0<=cut.j<self.m and len(cut.signs)==self.n,'malformed cut')
            row={nn+i*self.m+cut.j:F(s) for i,s in enumerate(cut.signs) if s}
            rows.append((row,self.caps[cut.j]))
        if self.abs_aux:
            for i in range(self.n):
                for j in range(self.m):
                    w=nn+i*self.m+j
                    t=self.base.nvar+i*self.m+j
                    rows.append(({w:F(1),t:-F(1)},F(0)))
                    rows.append(({w:-F(1),t:-F(1)},F(0)))
            for j in range(self.m):
                rows.append(({self.base.nvar+i*self.m+j:F(1) for i in range(self.n)},self.caps[j]))
        return rows
    def cost(self,side): return self.base.cost(side)+([F(0)]*(self.n*self.m) if self.abs_aux else [])
    def counts(self):
        return {'variables':self.nvar, 'equalities':len(self.eqs),
                'inequalities':len(self.ineqs), 'cuts':len(self.cuts),
                'ineq_nonzeros':sum(len(a) for a,b in self.ineqs), 'abs_aux':self.abs_aux}


def build_cell_lp(market,early,late,*,fractions=None,cuts=(),abs_aux=False):
    n,m=len(market['x']),len(market['y'])
    fractions=tuple(fractions) if fractions is not None else (F(1,n),)
    base=build_exact_lifted(market,early,late,fractions=fractions)
    caps=capacities_from_marginal(late)
    _must(sum(caps,F(0)) <= late.first_abs_upper+F(1,10**9),
          'per-bin error sum unexpectedly larger than total allowance')
    return CellLP(base,caps,tuple(cuts),bool(abs_aux))


def exact_cell_weak_dual(lp:CellLP,side:str,lam:list[F],eta:list[F]):
    """Lower bound for signed LP objective, over its exact feasible set.

    We rely only on: pi>=0, sum pi=1; s>=0, sum s<=delta;
    |w_ij|<=e_j; and the verified equality/inequality constraints.
    """
    if side not in ('lower','upper'): raise ValueError('bad side')
    _must(len(lam)==len(lp.eqs) and len(eta)==len(lp.ineqs),'bad multiplier size')
    _must(all(type(z) is F for z in lam+eta),'multipliers not exact fractions')
    _must(all(z<=0 for z in eta),'inequality multiplier sign incorrect')
    r=lp.cost(side)
    obj=F(0)
    for z,(row,b) in zip(lam,lp.eqs):
        obj+=z*b
        for k,a in row.items():r[k]-=z*a
    for z,(row,b) in zip(eta,lp.ineqs):
        obj+=z*b
        for k,a in row.items():r[k]-=z*a
    nn=lp.n*lp.m
    pi_corr=min(F(0),*r[:nn])
    w_corr=-sum((lp.caps[j]*abs(r[nn+i*lp.m+j])
                for i in range(lp.n) for j in range(lp.m)), F(0))
    s_corr=lp.market['delta']*min(F(0),*r[2*nn:])
    t_corr=F(0)
    if lp.abs_aux:
        t_corr=sum((lp.caps[j]*min(F(0),*(r[lp.base.nvar+i*lp.m+j]
                                          for i in range(lp.n)))
                    for j in range(lp.m)),F(0))
    return {'D':obj+pi_corr+w_corr+s_corr+t_corr, 'raw':obj,
            't_correction':t_corr,
            'pi_correction':pi_corr,'w_correction':w_corr,
            's_correction':s_corr}


def exact_cell_interval(lp:CellLP,lower,upper):
    return exact_lifted_interval(lp.base,lower,upper)
