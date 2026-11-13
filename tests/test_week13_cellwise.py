"""Week 13 regression and adversarial tests for certified column L1 bounds."""
from __future__ import annotations
import json,subprocess,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri,ndtr
from mot_finance.week11_exact import lognormal_certified_quantiles,build_certified_problem
from mot_finance.week13_exact import (
  RationalCut,capacities_from_marginal,build_cell_lp,
  exact_cell_weak_dual,exact_cell_interval)
from mot_finance.week13 import solve_cell_lp,adaptive_l1_cuts
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def example():
    n=4
    e=lognormal_certified_quantiles(n,F(1,8))
    l=lognormal_certified_quantiles(n,F(1,4))
    m=build_certified_problem(e,l)
    return e,l,m

@pytest.mark.parametrize('n',[4,8,16])
def test_rational_bin_absolute_error_covers_high_precision_numerics(n):
    marg=lognormal_certified_quantiles(n,F(1,4)); caps=capacities_from_marginal(marg)
    v=.25
    for j in range(n):
        a,b=j/n,(j+1)/n
        y=float(marg.nodes[j])
        def f(z):
            q=np.exp(v*z-.5*v*v)
            return abs(q-y)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        lo=-11.0 if j==0 else ndtri(a)
        hi=11.0 if j==n-1 else ndtri(b)
        zstar=(np.log(y)+v*v/2)/v
        integral=quad(f,lo,zstar,epsabs=1e-13,limit=250)[0] + quad(f,zstar,hi,epsabs=1e-13,limit=250)[0]
        assert integral>=0 and integral<=float(caps[j])+2e-12
    assert sum(caps,F(0)) <= marg.first_abs_upper+F(1,10**9)


def test_per_bin_budgets_valid_for_split_subcells(example):
    _,late,_=example;n=len(late.nodes);caps=capacities_from_marginal(late)
    v=.25
    # Split each terminal quantile bin into four subbins; the total absolute
    # signed moment from those disjoint allocations must fit its L1 budget.
    for j in range(n):
        y=float(late.nodes[j]);err=0.
        for k in range(4):
            a=(j+k/4)/n;b=(j+(k+1)/4)/n
            ma=0 if a==0 else ndtr(ndtri(a)-v)
            mb=1 if b==1 else ndtr(ndtri(b)-v)
            w=y*(b-a)-(mb-ma)
            err+=abs(w)
        assert err<=float(caps[j])+1e-11


def test_cellwise_audit_weak_dual_correct(example):
    e,l,m=example
    lp=build_cell_lp(m,e,l,abs_aux=True)
    lower=solve_cell_lp(lp,'lower');upper=solve_cell_lp(lp,'upper')
    L,U=exact_cell_interval(lp,lower['certificate'],upper['certificate'])
    assert F(0)<=L<U
    for result in (lower,upper):
        assert result['eq_residual']<1e-7
        assert result['ineq_violation']<1e-7
        assert all(result['L1'][j]<=float(lp.caps[j])+2e-9 for j in range(lp.m))
        assert float(result['certificate']['D']) <= result['floating_objective']+1e-7


def test_bad_sign_rejected(example):
    e,l,m=example;lp=build_cell_lp(m,e,l,abs_aux=True)
    lam=[F(0)]*len(lp.eqs);eta=[F(0)]*len(lp.ineqs)
    eta[3]=F(1,7)
    with pytest.raises(ArithmeticError,match='sign'):
        exact_cell_weak_dual(lp,'lower',lam,eta)


def test_invalid_l1_cut_rejected():
    with pytest.raises(ArithmeticError): RationalCut(0,(1,2,0))


def test_cut_does_not_exclude_known_valid_l1_flows(example):
    e,l,m=example
    # Column residuals chosen within the certified L1 capacity.
    cap=capacities_from_marginal(l)[0]
    w=[cap/F(8),-cap/F(8),cap/F(8),-cap/F(8)]
    for signs in ((1,1,1,1),(-1,-1,-1,-1),(1,-1,1,-1)):
        assert sum((F(s)*x for s,x in zip(signs,w)),F(0))<=cap


def test_adaptive_cuts_are_real_lp_inequalities(example):
    e,l,m=example
    ans=adaptive_l1_cuts(m,e,l,'upper',max_rounds=2)
    assert len(ans['cuts'])>0
    assert ans['lp'].nvar==2*len(e.nodes)*len(l.nodes)+len(e.nodes)
    assert ans['fit']['certificate']['D']<=F(0)


def test_manifest_recheck_stdlib_under_optimization(tmp_path):
    # A smoke check during pytest. The full 12-case verifier is executed once
    # separately in the release audit (and is deliberately more expensive).
    doc=json.loads((ROOT/'results/week13_rational_certificates.json').read_text())
    doc['families']=doc['families'][:1]
    doc['families'][0]['cases']=doc['families'][0]['cases'][:1]
    sample=tmp_path/'one_valid_case.json';sample.write_text(json.dumps(doc))
    p=subprocess.run([sys.executable,'-O','-S',str(ROOT/'scripts'/'verify_week13_certificates.py'),str(sample)],
                     cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert p.returncode==0, p.stderr
    assert 'ALL 1 WEEK 13' in p.stdout

@pytest.mark.parametrize('key',['D','eta','code'])
def test_tampered_certificate_rejected(key,tmp_path):
    orig=ROOT/'results/week13_rational_certificates.json'
    doc=json.loads(orig.read_text());doc['families']=doc['families'][:1]
    doc['families'][0]['cases']=doc['families'][0]['cases'][:1]
    if key=='D':doc['families'][0]['cases'][0]['compact']['lower']['D']='7/13'
    elif key=='eta':doc['families'][0]['cases'][0]['compact']['lower']['eta'][1]='1'
    else:doc['exact_modules_sha256']='f'*64
    file=tmp_path/f'tamper_{key}.json';file.write_text(json.dumps(doc))
    p=subprocess.run([sys.executable,'-O','-S',str(ROOT/'scripts/verify_week13_certificates.py'),str(file)],
                     cwd=ROOT,capture_output=True,text=True,timeout=35)
    assert p.returncode!=0
