"""Week 14: two rigorously justified extensions of the verification pipeline.

(1) Zero-carry Bachelier (normal) marginals, from rational enclosures of
    normal CDF/quantile/PDF and exact barycentric quantisation errors.
(2) Payoff-aware projection allowances for finite combinations of call hinges:
    subtract the minimax affine slope from the piecewise-linear payoff.

All certificate-producing functions use fractions.Fraction and the audited
Week 11 rational normal routines; NumPy/SciPy appear only in candidate
optimisation, never in this file.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from .week11_exact import (
    CertifiedMarginal, normal_cdf, normal_quantile, normal_scale,
    exp_bracket, sqrt_bracket, rounded_rational_interval, rounded_up,
    build_certified_problem, _check,
)

@lru_cache(None)
def normal_pdf(z: F) -> tuple[F,F]:
    """Exact rational outer enclosure of standard normal density phi(z)."""
    lo,hi=exp_bracket(-z*z/F(2))
    sl,su=normal_scale()
    return sl*lo, su*hi


def pdf_on_bracket(z_lower: F,z_upper: F) -> tuple[F,F]:
    """Include every phi(z), z in [z_lower,z_upper], using monotonic |z|."""
    _check(z_lower<=z_upper,'bad normal location bracket')
    nearest=F(0) if z_lower<=0<=z_upper else min(abs(z_lower),abs(z_upper))
    furthest=max(abs(z_lower),abs(z_upper))
    low=normal_pdf(furthest)[0]
    high=normal_pdf(nearest)[1]
    return low,high


def bachelier_certified_quantiles(n: int,v: F,scale: int=10**10) -> CertifiedMarginal:
    """Exact rational outward bounds for S=1+v Z, Z~N(0,1), v>0.

    Bin means x_j = 1 + v*n * (phi(z_j)-phi(z_{j+1})).
    L1 error budget is the *exact* E|S-x_j| per bin formula evaluated by
    rigorous intervals, where x_j is the stored rational node (not an
    unrounded conditional expectation).
    """
    v=F(v)
    _check(2<=n<=32 and v>0,'supported grid sizes 2-32 and positive v')
    z=[None]+[normal_quantile(F(j,n)) for j in range(1,n)]+[None]
    pdf=[]
    for j in range(n+1):
        pdf.append((F(0),F(0)) if j in (0,n) else pdf_on_bracket(*z[j]))
    nodes=[]; radii=[]; total_e=F(0)
    for j in range(n):
        a,b=pdf[j],pdf[j+1]
        mean_lo=1+v*n*(a[0]-b[1])
        mean_hi=1+v*n*(a[1]-b[0])
        _check(mean_lo<=mean_hi,'invalid mean enclosure')
        x,d=rounded_rational_interval(mean_lo,mean_hi,scale)
        nodes.append(x)
        radii.append(rounded_up(d))
        zstar=(x-1)/v
        _check(-4<=zstar<=4,'quantised node outside normal CDF domain')
        fL,fU=normal_cdf(zstar)
        _check(fL>F(j,n) and fU<F(j+1,n),
               'split point must lie strictly in its own quantile cell')
        pL,pU=normal_pdf(zstar)
        # E|S-x|1_cell = (x-1)[2Phi(z*)-pa-pb]
        #                    +v[2phi(z*)-phi(a)-phi(b)]
        C=2*fL-F(2*j+1,n)
        D=2*fU-F(2*j+1,n)
        linear_hi=max((x-1)*C,(x-1)*D)
        err_hi=linear_hi+v*(2*pU-a[0]-b[0])
        _check(err_hi>0,'invalid L1 envelope')
        total_e+=err_hi
    return CertifiedMarginal(v,tuple(nodes),tuple(radii),rounded_up(total_e),
                             F(1),'Bachelier normal: exact rational Gaussian L1')


@dataclass(frozen=True)
class HingePortfolio:
    """f(z)=intercept + affine_slope*z + sum w_j (z-K_j)^+."""
    strikes: tuple[F,...]
    weights: tuple[F,...]
    affine_slope: F=F(0)
    intercept: F=F(0)

    def __post_init__(self):
        _check(len(self.strikes)==len(self.weights),'mismatched knots')
        _check(tuple(self.strikes)==tuple(sorted(self.strikes)),'strikes unordered')
        _check(all(isinstance(v,F) for v in
                   (*self.strikes,*self.weights,self.affine_slope,self.intercept)),
               'all coefficients must be exact rationals')

    def value(self,z:F) -> F:
        return (self.intercept+self.affine_slope*z+
                sum((w*max(F(0),z-k) for k,w in zip(self.strikes,self.weights)),F(0)))

    def slopes(self):
        s=self.affine_slope
        out=[s]
        for w in self.weights:
            s+=w
            out.append(s)
        return tuple(out)

    def minimax_slope(self):
        ss=self.slopes()
        return (max(ss)+min(ss))/2

    def residual_lipschitz(self):
        ss=self.slopes()
        return (max(ss)-min(ss))/2

    def payoff_budget(self,early:CertifiedMarginal,late:CertifiedMarginal,
                      ratio:F=F(1)) -> tuple[F,F]:
        """Rigorous bound on |E f(Y-kX)-E f(qY-k qX)|.

        Decompose f(z)=b*z + g(z), where g is L-Lipschitz and b is
        the midpoint of the extrema of f's slopes. The mean mismatch is
        evaluated *exactly* for stored rational quantizer nodes.
        """
        ratio=F(ratio)
        _check(ratio>=0,'ratio must be nonnegative')
        mismatch=(late.known_mean-sum(late.nodes,F(0))/len(late.nodes)
                  -ratio*(early.known_mean-sum(early.nodes,F(0))/len(early.nodes)))
        e=late.first_abs_upper+ratio*early.first_abs_upper
        L=self.residual_lipschitz()
        b=self.minimax_slope()
        budget=L*e+abs(b*mismatch)
        # For comparison, bounding each hinge separately via week 9's
        # centred-positive-part inequality (plus the linear payoff term).
        naive=(sum((abs(w) for w in self.weights),F(0))*(e+abs(mismatch))/2
               +abs(self.affine_slope*mismatch))
        return budget,naive


def certified_portfolio_problem(early:CertifiedMarginal,late:CertifiedMarginal,
                                payoff:HingePortfolio,ratio:F=F(1)):
    ratio=F(ratio)
    market=build_certified_problem(early,late,ratio=ratio,strike=F(0))
    market['payoff']=[[payoff.value(y-ratio*x) for y in market['y']]
                      for x in market['x']]
    budget,naive=payoff.payoff_budget(early,late,ratio)
    market['payoff_budget']=budget
    market['naive_individual_hinge_budget']=naive
    market['slope_range_lipschitz']=payoff.residual_lipschitz()
    market['minimax_affine_control_slope']=payoff.minimax_slope()
    market['notes']='Bachelier or other exact-rational marginal, hinge portfolio, affine-control projection'
    return market

