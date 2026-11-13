"""Week 14 proof and certificate regression tests."""
import csv
import json
import math
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm
from mot_finance.week14_exact import (
    normal_pdf,pdf_on_bracket,bachelier_certified_quantiles,
    HingePortfolio,certified_portfolio_problem)
from mot_finance.week11_exact import normal_quantile

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('z',[-3,-1,0,F(1,3),2,F(7,2)])
def test_pdf_rational_enclosure(z):
    l,u=normal_pdf(F(z))
    true=math.exp(-float(z)**2/2)/math.sqrt(2*math.pi)
    # Binary64 exp/sqrt has rounding error larger than this ultra-tight
    # rational interval. Compare to an independent high-precision evaluator.
    import mpmath as mp
    mp.mp.dps=90
    r=mp.mpf(F(z).numerator)/F(z).denominator
    truth=mp.exp(-r*r/2)/mp.sqrt(2*mp.pi)
    ml=mp.mpf(l.numerator)/l.denominator
    mu=mp.mpf(u.numerator)/u.denominator
    assert ml<=truth<=mu
    assert float(u-l)<1e-20
    assert abs(float(l)-true)<1e-14

@pytest.mark.parametrize('n,v',[(4,F(1,8)),(8,F(1,8)),(8,F(1,4)),(16,F(1,4))])
def test_normal_bin_means_and_l1_error(n,v):
    q=bachelier_certified_quantiles(n,v)
    z=norm.ppf(np.linspace(0.,1.,n+1))
    means=1+float(v)*n*(norm.pdf(z[:-1])-norm.pdf(z[1:]))
    assert max(abs(float(q.nodes[j])-means[j]) for j in range(n))<3e-9
    # Each bounded bin has exactly its own quantization error; integrate with
    # an explicit split at the zero of S-x rather than across the kink.
    e=0.
    for j,x in enumerate(q.nodes):
        zstar=(float(x)-1)/float(v)
        left=quad(lambda t: abs(1+float(v)*t-float(x))*norm.pdf(t),
                  z[j],zstar,epsabs=1e-13)[0]
        right=quad(lambda t: abs(1+float(v)*t-float(x))*norm.pdf(t),
                   zstar,z[j+1],epsabs=1e-13)[0]
        e+=left+right
    assert e<=float(q.first_abs_upper)+2e-11
    assert float(q.first_abs_upper)-e<3e-9
    assert float(sum(q.nodes,F(0))/n-1)<1e-10


def test_payoff_slope_range_and_affine_invariance():
    c=HingePortfolio((F(0),F(1,25),F(2,25)),(F(1),F(-2),F(1)))
    assert c.slopes()==(F(0),F(1),F(-1),F(0))
    assert c.minimax_slope()==0
    assert c.residual_lipschitz()==1
    affine=HingePortfolio((),(),F(2),F(3,100))
    assert affine.residual_lipschitz()==0
    e=bachelier_certified_quantiles(8,F(1,8))
    l=bachelier_certified_quantiles(8,F(1,4))
    budget,naive=c.payoff_budget(e,l)
    assert 0<budget<naive
    assert float(budget/naive)==pytest.approx(.5,abs=1e-8)
    bm=certified_portfolio_problem(e,l,affine)
    assert bm['payoff_budget']==0

@pytest.mark.parametrize('seed',range(8))
def test_projection_bound_for_arbitrary_finite_couplings(seed):
    rng=np.random.default_rng(seed)
    aa=[F(-2),F(-1),F(1),F(3),F(4),F(7)]
    bb=[F(-4),F(-1),F(2),F(3),F(6),F(9)]
    w=[F(int(z),1000) for z in rng.integers(1,9,size=36)]
    total=sum(w,F(0));w=[x/total for x in w]
    # Construct bin means using actual joint marginal probabilities;
    # then the affine control argument must hold independently of coupling.
    pX=[sum(w[i*6+j] for j in range(6)) for i in range(6)]
    pY=[sum(w[i*6+j] for i in range(6)) for j in range(6)]
    qX={g:sum(aa[i]*pX[i] for i in range(6) if i//2==g)/
         sum(pX[i] for i in range(6) if i//2==g) for g in range(3)}
    qY={g:sum(bb[j]*pY[j] for j in range(6) if j//2==g)/
         sum(pY[j] for j in range(6) if j//2==g) for g in range(3)}
    ex=sum(abs(aa[i]-qX[i//2])*pX[i] for i in range(6))
    ey=sum(abs(bb[j]-qY[j//2])*pY[j] for j in range(6))
    for portfolio in (
        HingePortfolio((F(0),),(F(1),)),
        HingePortfolio((F(0),F(1),F(2)),(F(1),F(-2),F(1))),
        HingePortfolio((),(),F(2))):
        original=sum(w[i*6+j]*portfolio.value(bb[j]-aa[i])
                     for i in range(6) for j in range(6))
        projected=sum(w[i*6+j]*portfolio.value(qY[j//2]-qX[i//2])
                      for i in range(6) for j in range(6))
        assert abs(original-projected)<=portfolio.residual_lipschitz()*(ex+ey)


def test_independent_certificate_and_adversarial_mutations(tmp_path):
    src=ROOT/'results/week14_bachelier_rational_certificates.json'
    if not src.exists():pytest.skip('run Week 14 experiment to create manifest')
    verifier=ROOT/'scripts/verify_week14_certificates.py'
    valid=subprocess.run([sys.executable,'-O','-S',str(verifier),str(src)],
                         capture_output=True,text=True,timeout=60)
    assert valid.returncode==0,valid.stderr
    for change in ('wrong_hash','modified_objective','invalid_dual_sign','changed_data'):
        data=json.loads(src.read_text())
        if change=='wrong_hash':
            data['source_sha256']['week14_exact.py']='0'*64
        elif change=='modified_objective':
            data['configurations'][0]['lower']['D']='314/159'
        elif change=='invalid_dual_sign':
            data['configurations'][0]['lower']['eta'][0]='100'
        else:
            data['configurations'][0]['market']['delta']='1/999999'
        tampered=tmp_path/f'{change}.json'
        tampered.write_text(json.dumps(data))
        result=subprocess.run([sys.executable,'-O','-S',str(verifier),str(tampered)],
                              capture_output=True,text=True,timeout=30)
        assert result.returncode!=0,change
