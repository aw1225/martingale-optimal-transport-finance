"""Week 11: exactly auditable, conservative lognormal MOT outer prices.

No arbitrary precision floating-point operations enter the certification step:
normal CDF, its quantiles, Gaussian truncated moments and lognormal second
moments are enclosed using *rational Taylor series + proved remainders*.
The LP solver merely proposes dual multipliers; primal-dual inequalities and
all reported final bounds are checked with fractions.Fraction.

Current scope: positive lognormal marginals of zero-carry GBM with S0=1,
volatility-scaled sqrt maturities v1=1/8, v2=1/4, at grids <=16 bins.
This is a certified outer interval, NOT a certified approximation of the
optimal continuous lower/upper endpoints separately.
"""
from __future__ import annotations
from fractions import Fraction as F
from functools import lru_cache
from dataclasses import dataclass
from math import isqrt


def _check(cond, msg):
    if not cond: raise ArithmeticError(msg)


def _floor(f: F) -> int:
    return f.numerator // f.denominator


def _ceil(f: F) -> int:
    return -_floor(-f)


def sqrt_bracket(q: F, places=36):
    """Exact rational outer rounding of sqrt(q), no libm involvement."""
    _check(q >= 0,'negative radicand')
    unit=10**places
    k=isqrt(_floor(q*unit*unit))
    return F(k,unit),F(k+1,unit)


def _atan_one_over(k: int, terms: int):
    """Strict alternating-series bracket for arctan(1/k)."""
    s=F(0)
    for i in range(terms):
        z=F(1,k**(2*i+1)*(2*i+1))
        s += z if i%2==0 else -z
    z=F(1,k**(2*terms+1)*(2*terms+1))
    return (s, s+z) if terms%2==0 else (s-z,s)

@lru_cache(None)
def pi_bracket():
    aL,aU=_atan_one_over(5,30)
    bL,bU=_atan_one_over(239,30)
    l,u=16*aL-4*bU,16*aU-4*bL
    _check(F(3)<l<u<F(4),'bad pi')
    return l,u

@lru_cache(None)
def normal_scale():
    """Enclose 1/sqrt(2*pi) via Machin formula and exact integer sqrt."""
    pl,pu=pi_bracket()
    sl,_=sqrt_bracket(2*pl)
    _,su=sqrt_bracket(2*pu)
    return 1/su,1/sl

@lru_cache(None)
def normal_cdf(z: F, terms=55):
    """Rigorous rational enclosure of Phi(z), for |z|<=4.

    Integral from 0 to z of exp(-t²/2) dt is a power series. Absolute
    remainder bounded by first neglected term divided by 1-r where
    r=|z|²/(2*(terms+1)) <1. No accidental reliance on alternating
    monotonicity near the origin.
    """
    if not -4<=z<=4: raise ValueError('normal CDF implementation restricted to [-4,4]')
    if not z: return F(1,2),F(1,2)
    if z<0:
        lo,hi=normal_cdf(-z,terms)
        return 1-hi,1-lo
    s=F(0)
    for k in range(terms):
        term=z**(2*k+1)/F(2**k*__import__('math').factorial(k)*(2*k+1))
        s += term if k%2==0 else -term
    next_term=z**(2*terms+1)/F(2**terms*__import__('math').factorial(terms)*(2*terms+1))
    r=z*z/F(2*(terms+1))
    _check(r<1,'series remainder not controlled')
    tail=next_term/(1-r)
    cL,cU=normal_scale()
    lo=F(1,2)+max(F(0),s-tail)*cL
    hi=F(1,2)+(s+tail)*cU
    _check(0<=lo<=hi<=1,'normal CDF failed enclosure sanity')
    return lo,hi


@lru_cache(None)
def normal_quantile(p:F,bits=42):
    """Rational bisection certificate for Phi^{-1}(p)."""
    _check(0<p<1,'p must be interior')
    if p==F(1,2): return F(0),F(0)
    lo,hi=F(-4),F(4)
    _check(normal_cdf(lo)[1]<p<normal_cdf(hi)[0], 'initial quantile bracket not certified')
    for _ in range(bits+3):
        mid=(lo+hi)/2
        a,b=normal_cdf(mid)
        if b<p: lo=mid
        elif a>p: hi=mid
        else:
            # interval cannot locate sign; still retain the current enclosure
            break
    _check(normal_cdf(lo)[0]<=p<=normal_cdf(hi)[1],'invalid quantile bracket')
    return lo,hi


def positive_exp(q:F, terms=65):
    """Rigorous positive-input exp(q) by nonnegative Taylor + tail."""
    _check(q>=0,'positive_exp accepts nonnegative q')
    s=F(0)
    for k in range(terms): s+=q**k/F(__import__('math').factorial(k))
    r=q/F(terms+1)
    _check(r<1,'exp series not controlled')
    extra=(q**terms/F(__import__('math').factorial(terms)))/(1-r)
    return s,s+extra


def exp_bracket(q:F):
    if q>=0: return positive_exp(q)
    a,b=positive_exp(-q)
    return 1/b,1/a




def _lognormal_threshold(x:F,v:F,bits=44):
    """Bracket z* solving exp(v*z* - v*v/2) = x, rigorously."""
    _check(x>0 and v>0,'invalid threshold')
    a,b=F(-4),F(4)
    _check(exp_bracket(v*a-v*v/2)[1]<x<exp_bracket(v*b-v*v/2)[0],
           'threshold outside certified domain')
    for _ in range(bits):
        z=(a+b)/2
        lo,hi=exp_bracket(v*z-v*v/2)
        if hi<x:a=z
        elif lo>x:b=z
        else:break
    return a,b


def absolute_quantization_error_upper(n:int,v:F, z_bounds,
                                      mean_nodes):
    """Upper bound E|S - x_j| by splitting each quantile bin at
    its certified price threshold; exact normal CDF / truncated moments
    evaluated through rational interval bounds.
    """
    ans=F(0)
    for i,x in enumerate(mean_nodes):
        zl,zu=_lognormal_threshold(x,v)
        pa,pb=F(i,n),F(i+1,n)
        # Confirm that the exact sign switch occurs within its actual bin.
        _check(normal_cdf(zl)[0]>pa and normal_cdf(zu)[1]<pb,
               'price threshold not internal to bin')
        fa,fb=(F(0),F(0)) if i==0 else (normal_cdf(z_bounds[i][0]-v)[0],normal_cdf(z_bounds[i][1]-v)[1])
        ga,gb=(F(1),F(1)) if i==n-1 else (normal_cdf(z_bounds[i+1][0]-v)[0],normal_cdf(z_bounds[i+1][1]-v)[1])
        fstar_hi=normal_cdf(zu)[1]
        mstar_lo=normal_cdf(zl-v)[0]
        # Exact formula e_i=x(2 Phi(z*)-pa-pb) + M(b)+M(a)-2M(z*).
        hi=x*(2*fstar_hi-pa-pb)+gb+fb-2*mstar_lo
        _check(hi>0,'invalid absolute error enclosure')
        ans+=hi
    return ans


def rounded_up(q:F, scale:int=10**12):
    return F(_ceil(q*scale),scale)


def rounded_rational_interval(a:F,b:F,scale:int=10**10):
    """Round interval midpoint to rational decimal; return a certified radius."""
    mid=(a+b)/2
    t=_floor(mid*scale+F(1,2))
    x=F(t,scale)
    d=max(abs(x-a),abs(b-x))
    return x,d

@dataclass(frozen=True)
class CertifiedMarginal:
    v: F
    nodes: tuple[F,...]
    radii: tuple[F,...]
    first_abs_upper: F
    known_mean: F
    method: str


def lognormal_certified_quantiles(n:int,v:F,scale=10**10)->CertifiedMarginal:
    """Certified enclosure for barycentric quantile nodes and E|X-q(X)|.

    Enclosure for L1 quantization error uses conditional-mean L2 identity
    and Cauchy-Schwarz, hence is conservative but fully rigorous.
    """
    if n<2 or n>32:raise ValueError('supported grids 2..32')
    v=F(v)
    zs=[None]+[normal_quantile(F(j,n)) for j in range(1,n)]+[None]
    xs=[]; ds=[]; lower_sq=F(0)
    for j in range(n):
        # z boundaries bracketed. Applying z->z-v preserves ordering.
        if j==0: al=au=F(0)
        else: al,au=normal_cdf(zs[j][0]-v)[0],normal_cdf(zs[j][1]-v)[1]
        if j==n-1: bl=bu=F(1)
        else: bl,bu=normal_cdf(zs[j+1][0]-v)[0],normal_cdf(zs[j+1][1]-v)[1]
        lo=n*(bl-au); hi=n*(bu-al)
        _check(lo>0 and hi>=lo,'invalid conditional mean interval')
        x,d=rounded_rational_interval(lo,hi,scale)
        xs.append(x);ds.append(rounded_up(d))
        lower_sq+=lo*lo/F(n)
    # Optional L2 error bound for independent cross-check of the tight L1 expression.
    _,moment_hi=exp_bracket(v*v)
    var_up=max(F(0),moment_hi-lower_sq)
    _,err_u=sqrt_bracket(var_up,places=27)
    l1_upper=rounded_up(absolute_quantization_error_upper(n,v,zs,xs))
    _check(l1_upper<=err_u+sum(ds,F(0))/n,'L1 upper exceeds independently certified L2 envelope')
    return CertifiedMarginal(v,tuple(xs),tuple(ds),l1_upper,F(1),
                             'exact-rational Gaussian split L1 bound')


def build_certified_problem(early:CertifiedMarginal, late:CertifiedMarginal,
                            *,strike=F(1,25),ratio=F(1)):
    """Build exact rational finite LP and continuum transport allowance.

    payoff=(Y-ratio*X-strike)^+. For projected continuum martingales,
    total rowwise drift <= eY + average source barycentric node rounding.
    The payoff perturbation uses equal-mean positive-part identity with an
    exact correction for the small mean mismatch due to node rounding.
    """
    x,y=early.nodes,late.nodes
    n,m=len(x),len(y)
    k,K=F(ratio),F(strike)
    _check(k>=0,'only nonnegative ratio supported')
    massx=[F(1,n)]*n; massy=[F(1,m)]*m
    dx=sum(early.radii,F(0))/n
    delta=late.first_abs_upper+dx
    # E[Y-kX-K] -(E[Yq]-kE[Xq]-K), exact using known means.
    mismatch=late.known_mean-sum(y,F(0))/m-k*(early.known_mean-sum(x,F(0))/n)
    payoff_budget=(k*early.first_abs_upper+late.first_abs_upper+abs(mismatch))/2
    _check(delta>=0 and payoff_budget>=0,'invalid budgets')
    p=[[max(F(0),yj-k*xi-K) for yj in y] for xi in x]
    return dict(x=x,y=y,mu=massx,nu=massy,payoff=p,
                delta=delta,payoff_budget=payoff_budget,
                source_e=early.first_abs_upper,target_e=late.first_abs_upper,
                mass_mismatch=mismatch,
                notes='exact rational finite coefficients; certified conservative Gaussian budgets')


def _dual_exact_from_candidate(market, side:str, lam_floats, eta_floats):
    """Construct exact rational weak-dual certificate for min +/- payoff.

    h_i^+,h_i^- slacks use eta <= 0, source intercept repair.
    Do *not* rely on solver optimality, feasibility, basis, or tolerances.
    """
    x,y=market['x'],market['y']; n,m=len(x),len(y)
    _check(len(lam_floats)==n+m and len(eta_floats)==2*n+1,'dual dimensions')
    sign=1 if side=='lower' else -1
    # Rationalise to manageable precision; exact feasibility checked anew.
    rat=lambda z:F(float(z)).limit_denominator(10**8)
    lam=[rat(q) for q in lam_floats]
    eta=[min(F(0),rat(q)) for q in eta_floats]
    eta[-1]=min(eta[-1], *(eta[i]+eta[n+i] for i in range(n)))
    # Exact source intercept adjustment: for each row restore all pi inequalities.
    for i in range(n):
        violation=max(lam[i]+lam[n+j]
                     +(eta[i]-eta[n+i])*(y[j]-x[i])
                     -sign*market['payoff'][i][j] for j in range(m))
        if violation>0:lam[i]-=violation
    for i in range(n):
        _check(eta[i]+eta[n+i]-eta[-1]>=0,'slack variable dual sign wrong')
        for j in range(m):
            lhs=lam[i]+lam[n+j]+(eta[i]-eta[n+i])*(y[j]-x[i])
            _check(lhs<=sign*market['payoff'][i][j],'payoff dual inequality wrong')
    _check(all(t<=0 for t in eta),'wrong dual sign')
    D=sum((market['mu'][i]*lam[i] for i in range(n)),F(0))
    D+=sum((market['nu'][j]*lam[n+j] for j in range(m)),F(0))
    D+=market['delta']*eta[-1]
    return dict(D=D,lam=lam,eta=eta,side=side,
                dual_exact=True)




def verify_stored_dual(market, side, lam,eta):
    """Independent exact-rational feasibility/weak-duality check (no SciPy)."""
    x,y=market['x'],market['y'];n,m=len(x),len(y)
    _check(side in ('lower','upper'),'bad side')
    sign=1 if side=='lower' else -1
    _check(len(lam)==n+m and len(eta)==2*n+1,'bad multiplier dimensions')
    _check(all(isinstance(t,F) for t in lam+eta),'non-rational multiplier')
    _check(all(t<=0 for t in eta),'negative-sign LP multipliers invalid')
    for i in range(n):
        _check(-eta[i]-eta[n+i]+eta[-1]<=0,'slack inequality')
        for j in range(m):
            _check(lam[i]+lam[n+j]+(eta[i]-eta[n+i])*(y[j]-x[i])
                   <=sign*market['payoff'][i][j],'payoff inequality')
    D=sum((market['mu'][i]*lam[i] for i in range(n)),F(0))
    D+=sum((market['nu'][j]*lam[n+j] for j in range(m)),F(0))
    D+=market['delta']*eta[-1]
    return D


def rational_json(obj):
    if isinstance(obj,F):return str(obj)
    if isinstance(obj,dict):return {str(k):rational_json(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [rational_json(v) for v in obj]
    return obj
