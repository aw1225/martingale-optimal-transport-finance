"""Week 12: exact certificates, analytic tangent enclosures, adversarial edits."""
from __future__ import annotations
import json,subprocess,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pytest
from scipy.special import ndtr,ndtri
from mot_finance.week11_exact import lognormal_certified_quantiles,build_certified_problem
from mot_finance.week12_exact import (build_exact_lifted,certified_tangent,
    exact_lifted_weak_dual,exact_lifted_interval,shifted_lognormal_mass,
    lognormal_quantile_enclosure)
from mot_finance.week12 import to_scipy,float_candidate
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def small_lp():
    e=lognormal_certified_quantiles(4,F(1,8));l=lognormal_certified_quantiles(4,F(1,4))
    return build_exact_lifted(build_certified_problem(e,l,strike=F(1,25)),e,l,(F(1,4),))

def test_rational_gaussian_mass_encloses_libm_reference():
    for p in [F(1,16),F(1,8),F(3,8),F(3,4),F(15,16)]:
        a,b=shifted_lognormal_mass(p,F(1,4))
        ref=ndtr(ndtri(float(p))-.25)
        assert float(a)-2e-14<=ref<=float(b)+2e-14
        c,d=lognormal_quantile_enclosure(p,F(1,4))
        expected=np.exp(.25*ndtri(float(p))-.5*.25**2)
        assert float(c)-2e-14<=expected<=float(d)+2e-14

@pytest.mark.parametrize('m',[4,8])
@pytest.mark.parametrize('side',['upper','lower'])
def test_outer_tangents_enclose_exact_lognormal_capacities(m,side):
    late=lognormal_certified_quantiles(m,F(1,4))
    v=.25
    for j in range(m):
        y=float(late.nodes[j]); t=certified_tangent(j,m,late.nodes[j],F(1,4),F(1,m),side)
        for r in np.linspace(.005,.995,20):
            a=float(r/m)
            lo=j/m;hi=(j+1)/m
            if side=='upper':
                upper=y*a -(ndtr(ndtri(lo+a)-v)- (0 if j==0 else ndtr(ndtri(lo)-v)))
                assert upper<=float(t.slope)*a+float(t.intercept)+1e-11
            else:
                lower=y*a -( (1 if j==m-1 else ndtr(ndtri(hi)-v)) -ndtr(ndtri(hi-a)-v))
                assert lower>=float(t.slope)*a+float(t.intercept)-1e-11

def test_rational_lp_dense_coefficient_agreement(small_lp):
    Aeq,beq,Aub,bub=to_scipy(small_lp)
    assert Aeq.shape==(8,small_lp.nvar)
    assert Aub.shape==(len(small_lp.ineqs),small_lp.nvar)
    for k,(d,b) in enumerate(small_lp.eqs):
        v=np.asarray(Aeq.getrow(k).toarray()[0])
        assert all(abs(v[i]-float(z))<1e-14 for i,z in d.items())
        assert abs(beq[k]-float(b))<1e-14

def test_exact_candidate_bounds_are_finite(small_lp):
    lower=float_candidate(small_lp,'lower')
    upper=float_candidate(small_lp,'upper')
    L,U=exact_lifted_interval(small_lp,lower['proof'],upper['proof'])
    assert F(0)<=L<U
    assert lower['eq_residual_inf']<1e-7 and upper['eq_residual_inf']<1e-7
    assert lower['ineq_violation']<1e-7 and upper['ineq_violation']<1e-7

def test_nonnegative_inequality_multiplier_rejected(small_lp):
    lam=[F(0)]*len(small_lp.eqs)
    eta=[F(0)]*len(small_lp.ineqs)
    eta[2]=F(1)
    with pytest.raises(ArithmeticError):
        exact_lifted_weak_dual(small_lp,'lower',lam,eta)

def test_invalid_certificate_dimensions_rejected(small_lp):
    with pytest.raises(ArithmeticError):
        exact_lifted_weak_dual(small_lp,'lower',[F(0)], [F(0)]*len(small_lp.ineqs))

def test_perturbed_coefficients_detected_by_verifier(tmp_path):
    original=ROOT/'results'/'week12_verified_lifted_certificates.json'
    if not original.exists():pytest.skip('run Week 12 experiment first')
    doc=json.loads(original.read_text());doc['configurations']=doc['configurations'][:1]
    doc['configurations'][0]['lifted']['lower']['D']='123/7'
    bad=tmp_path/'tampered.json';bad.write_text(json.dumps(doc))
    p=subprocess.run([sys.executable,'-S',str(ROOT/'scripts'/'verify_week12_certificates.py'),str(bad)],
                     capture_output=True,text=True,cwd=ROOT)
    assert p.returncode!=0

def test_hash_detects_replaced_exact_source(tmp_path):
    original=ROOT/'results'/'week12_verified_lifted_certificates.json'
    if not original.exists():pytest.skip('run Week 12 experiment first')
    doc=json.loads(original.read_text());doc['exact_modules_sha256']='0'*64
    bad=tmp_path/'bad_hash.json';bad.write_text(json.dumps(doc))
    p=subprocess.run([sys.executable,'-S',str(ROOT/'scripts'/'verify_week12_certificates.py'),str(bad)],
                     capture_output=True,text=True,cwd=ROOT)
    assert p.returncode!=0


def test_invalid_certificate_rejected_under_python_optimization(tmp_path):
    original=ROOT/'results'/'week12_verified_lifted_certificates.json'
    doc=json.loads(original.read_text())
    doc['configurations']=doc['configurations'][:1]
    doc['configurations'][0]['lifted']['upper']['D']='0'
    bad=tmp_path/'tampered_optimized.json'
    bad.write_text(json.dumps(doc))
    completed=subprocess.run([sys.executable,'-O','-S',str(ROOT/'scripts'/'verify_week12_certificates.py'),str(bad)],
                             capture_output=True,text=True,cwd=ROOT)
    assert completed.returncode != 0
