"""Week 8 validation: analytic capacity, universal inclusion, independent dual bounds."""
import numpy as np
import pytest
from scipy.special import ndtr,ndtri
from scipy.optimize import linprog
from mot_finance.week7 import (lognormal_barycentric_bins,outer_bound_problem,
                               continuous_outer_interval)
from mot_finance.week8 import (CellCapacity,build_lifted_lp,
                               lifted_outer_interval,solve_lifted_bound,
                               _conservative_signed_lower)
from mot_finance.week5 import forward_start_black_scholes_price
from mot_finance.week6 import black_scholes_cash_increment_price


def same_process_projection(n_source,n_target,volatility=.23,maturity=.5):
    """Analytical projection of the continuous martingale X=Y.

    Both partitions are in common probability-quantile coordinates. This
    provides an independently constructed feasible lifted witness even when
    independent quantisation destroys discrete convex order.
    """
    a=lognormal_barycentric_bins(n_source,volatility=volatility,maturity=maturity)
    b=lognormal_barycentric_bins(n_target,volatility=volatility,maturity=maturity)
    pi=np.zeros((n_source,n_target));err=np.zeros_like(pi)
    v=volatility*np.sqrt(maturity)
    for i in range(n_source):
        for j in range(n_target):
            left=max(i/n_source,j/n_target)
            right=min((i+1)/n_source,(j+1)/n_target)
            if right>left:
                mass=right-left
                moment=ndtr(ndtri(right)-v)-ndtr(ndtri(left)-v)
                pi[i,j]=mass
                err[i,j]=b.nodes[j]*mass-moment
    drift=np.sum(pi*(b.nodes[None,:]-a.nodes[:,None]),axis=1)
    return a,b,pi,err,np.abs(drift)

@pytest.mark.parametrize('n',[3,7,15])
def test_bin_error_decomposition(n):
    q=lognormal_barycentric_bins(n,maturity=1.)
    c=CellCapacity(q.nodes,maturity=1.)
    errors=[]
    for j in range(n):
        err=c.absolute_error_bin(j)
        assert err>0
        assert abs(c.upper(j,c.bin_mass)-0)<1e-15
        assert abs(c.upper(j,0))<1e-15
        assert abs(c.upper(j,.5*c.bin_mass)-c.tangent(j,.5,'upper')[1]
                   -c.tangent(j,.5,'upper')[0]*.5*c.bin_mass)<1e-12
        errors.append(err)
    assert abs(sum(errors)-q.l1_error)<1e-13

@pytest.mark.parametrize('n',[4,9])
def test_capacity_tangents_enclose_entire_concave_curves(n):
    q=lognormal_barycentric_bins(n,maturity=1.)
    c=CellCapacity(q.nodes,maturity=1.)
    for j in range(n):
        for fr in [.08,.2,.5,.8,.92]:
            for a_fraction in np.linspace(.005,.995,35):
                a=a_fraction*c.bin_mass
                su,bu=c.tangent(j,fr,'upper')
                sl,bl=c.tangent(j,fr,'lower')
                assert c.upper(j,a)<=su*a+bu+2e-13
                lower=-c.upper(j,c.bin_mass-a)
                assert lower>=sl*a+bl-2e-13

@pytest.mark.parametrize('ns,nt',[(4,4),(8,5),(16,4),(12,11)])
def test_known_continuous_martingale_projection_feasible(ns,nt):
    a,b,pi,err,z=same_process_projection(ns,nt)
    lp=build_lifted_lp(a,b,maturity=.5)
    x=np.r_[pi.ravel(),err.ravel(),z]
    assert abs(pi.sum()-1)<1e-13
    assert np.max(np.abs(lp.aeq@x-lp.beq))<1e-12
    assert np.max(lp.aub@x-lp.bub)<3e-12
    n=ns*nt
    assert np.max(np.abs(err))<=np.max(lp.ebound)+1e-11
    for k,(lo,hi) in enumerate(lp.bounds):
        assert x[k]>=lo-2e-12
        if hi is not None: assert x[k]<=hi+2e-12

@pytest.mark.parametrize('n',[4,8,16])
@pytest.mark.parametrize('kind,k', [('forward_start',1.),('increment',.04)])
def test_lifted_is_tighter_and_contains_model_price(n,kind,k):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    old=continuous_outer_interval(a,b,payoff_kind=kind,strike=k)
    new=lifted_outer_interval(a,b,payoff_kind=kind,strike=k)
    model=(forward_start_black_scholes_price(1.,.23,.5,k) if kind=='forward_start'
           else black_scholes_cash_increment_price(1.,.23,.5,1.,k))
    assert new['lower_outer']+1e-8>=old['lower_outer']
    assert new['upper_outer']<=old['upper_outer']+1e-8
    assert new['lower_outer']<model<new['upper_outer']
    for side in ('lower','upper'):
        s=new[side]
        assert s['duality_gap']>=-1e-8
        assert s['duality_gap']<5e-8
        assert s['diagnostic']['eq_residual_inf']<2e-8
        assert s['diagnostic']['ub_violation_max']<2e-8
        assert s['diagnostic']['source_error_identity_inf']<2e-8
        assert s['diagnostic']['terminal_error_column_inf']<2e-8

@pytest.mark.parametrize('side',["lower","upper"])
def test_dual_correction_remains_lower_under_perturbed_multipliers(side):
    from types import SimpleNamespace
    n=5
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    lp=build_lifted_lp(a,b,maturity=1.)
    phi=outer_bound_problem(a,b,payoff_kind='increment',strike=.04).payoff
    sign=1 if side=='lower' else -1
    c=np.r_[sign*phi.ravel(),np.zeros(n*n+n)]
    res=linprog(c,A_eq=lp.aeq,b_eq=lp.beq,A_ub=lp.aub,b_ub=lp.bub,
                bounds=lp.bounds,method='highs')
    assert res.success
    rng=np.random.default_rng(8273)
    for scale in (0.,1e-6,1e-4,1e-2):
        fake=SimpleNamespace(eqlin=SimpleNamespace(marginals=res.eqlin.marginals+rng.normal(size=len(lp.beq))*scale),
                             ineqlin=SimpleNamespace(marginals=res.ineqlin.marginals+rng.normal(size=len(lp.bub))*scale))
        corrected=_conservative_signed_lower(fake,lp,c)
        assert corrected['signed_dual_bound']<=res.fun+1e-9

def test_invalid_quantizers_rejected():
    q=lognormal_barycentric_bins(4,maturity=1.)
    with pytest.raises(ValueError):CellCapacity(q.nodes*1.01,maturity=1.)
    with pytest.raises(ValueError):build_lifted_lp(q,q,fractions=(0.,.2))

@pytest.mark.parametrize('side',['lower','upper'])
def test_adaptive_cuts_keep_outer_bound_valid(side):
    from mot_finance.week8 import solve_adaptive_lifted_bound
    n=6
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    old=continuous_outer_interval(a,b,payoff_kind='increment',strike=.04)
    res=solve_adaptive_lifted_bound(a,b,side=side,max_rounds=4,cuts_per_round=12)
    assert res['duality_gap']<1e-8
    prices=[r['price'] for r in res['adaptive_history']]
    if side=='lower':
        assert all(y>=x-1e-9 for x,y in zip(prices,prices[1:]))
        assert res['signed_dual_lower']-a.l1_error-b.l1_error>=old['lower_outer']-1e-8
    else:
        assert all(y<=x+1e-9 for x,y in zip(prices,prices[1:]))
        assert -res['signed_dual_lower']+a.l1_error+b.l1_error<=old['upper_outer']+1e-8
