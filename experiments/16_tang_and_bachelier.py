"""Research reproducibility experiment: matched Tang entropy and certified normal MOT.

Run with PYTHONPATH=src python experiments/16_tang_and_bachelier.py; --quick
for smoke testing. All prices are normalized undiscounted values.
"""
from __future__ import annotations
import sys,csv,json,hashlib,argparse
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mot_finance.core import make_trinomial_example,make_strictly_feasible_example, DiscreteMOT
from mot_finance.tang_reference import TangRelaxedEntropyDual,solve_relaxed_mot_lp
from mot_finance.tang_algorithms import solve_tang_alternating,solve_tang_sparse_newton
from mot_finance.week14_exact import bachelier_certified_quantiles,HingePortfolio,certified_portfolio_problem
from mot_finance.week16_bachelier import build_bachelier_lifted_lp
from mot_finance.week13 import solve_cell_lp
from mot_finance.week13_exact import exact_cell_interval
from mot_finance.week11 import solve_and_certify
from mot_finance.week11_exact import rational_json

PAYOFFS={
 'increment_call':HingePortfolio((F(1,25),),(F(1),)),
 'call_butterfly':HingePortfolio((F(0),F(1,25),F(2,25)),(F(1),F(-2),F(1))),
}

def tang_compare(quick=False):
    cases=[]
    for pname,factory in (('3x5',make_trinomial_example),('5x7',make_strictly_feasible_example)):
      p=factory()
      for inv_eta in ([5.,15.] if quick else [5.,15.,35.]):
       for side in ('lower','upper'):
        if side=='upper':
          prob=DiscreteMOT(p.x,p.y,p.mu,p.nu,-p.payoff)
        else:prob=p
        d=TangRelaxedEntropyDual(prob,delta=.07,eta=inv_eta)
        cold=solve_tang_alternating(d,max_outer=150,inner_steps=3,
                                    grad_tol=2e-7,phys_tol=2e-7)
        # An early stop at 5 iterations gives the sparse Newton method
        # work to do; report both as distinct policies, not a race.
        warm=solve_tang_alternating(d,max_outer=5,inner_steps=2,
                                    grad_tol=2e-7,phys_tol=2e-7)
        for rho in (.15,.5,1.):
            sns=solve_tang_sparse_newton(d,z0=warm.z,rho=rho,
                                          max_steps=45,grad_tol=2e-7,phys_tol=2e-7)
            cases.append(dict(problem=pname,side=side,eta=inv_eta,delta=.07,
              algorithm=f'sparse-{rho}',status=sns.status,iterations=sns.iterations,
              elapsed_seconds=sns.elapsed_seconds+warm.elapsed_seconds,
              objective=sns.dual_value,gradient_inf=sns.stationary_inf,
              marginal_inf=max(sns.row_residual_inf,sns.column_residual_inf),
              drift_budget_excess=sns.drift_budget_excess,
              uncertified_objective_difference=sns.primal_entropy_value-sns.dual_value,
              hessian_kept_fraction=rho))
        cases.append(dict(problem=pname,side=side,eta=inv_eta,delta=.07,
          algorithm='alternating',status=cold.status,iterations=cold.iterations,
          elapsed_seconds=cold.elapsed_seconds,objective=cold.dual_value,
          gradient_inf=cold.stationary_inf,
          marginal_inf=max(cold.row_residual_inf,cold.column_residual_inf),
          drift_budget_excess=cold.drift_budget_excess,
          uncertified_objective_difference=cold.primal_entropy_value-cold.dual_value,
          hessian_kept_fraction=1.))
        def obj(z):
            ev=d.evaluate(z);return -ev.value,-ev.gradient
        st=perf_counter()
        ref=minimize(obj,np.zeros(d.dimension),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=3000,gtol=1e-9,ftol=1e-15))
        re=d.evaluate(ref.x)
        cases.append(dict(problem=pname,side=side,eta=inv_eta,delta=.07,
          algorithm='lbfgs',status=('library_success' if ref.success else 'library_stopped'),
          iterations=int(ref.nit),elapsed_seconds=perf_counter()-st,
          objective=re.value,gradient_inf=float(np.max(np.abs(re.gradient))),
          marginal_inf=float(max(np.max(abs(re.P.sum(axis=0)-p.nu)),
                                 np.max(abs(re.P.sum(axis=1)-p.mu)))),
          drift_budget_excess=float(max(0,np.sum(abs(re.P@p.y-p.mu*p.x))-.07)),
          uncertified_objective_difference=None,hessian_kept_fraction=1.))
        print(f'{pname} {side} eta={inv_eta:g}: alt {cold.status}/{cold.iterations}, '
              f'LBFGS gradient {float(np.max(np.abs(re.gradient))):.1e}',flush=True)
    return cases


def normal_model_call(strike):
    # For a Bachelier martingale v1=1/8, v2=1/4, the increment is
    # N(0,v2^2-v1^2); these are MODEL-SPECIFIC prices, not MOT extrema.
    std=np.sqrt(float(F(1,4)**2-F(1,8)**2))
    z=float(strike)/std
    return float(std*np.exp(-z*z/2)/np.sqrt(2*np.pi)-float(strike)*ndtr(-z))


def bachelier_compare(ns=(4,8,12,16),payoffs=('increment_call','call_butterfly')):
    records=[];certificates=[]
    for n in ns:
        early=bachelier_certified_quantiles(n,F(1,8));late=bachelier_certified_quantiles(n,F(1,4))
        for name in payoffs:
            market=certified_portfolio_problem(early,late,PAYOFFS[name])
            start=perf_counter()
            g_lo=solve_and_certify(market,'lower');g_hi=solve_and_certify(market,'upper')
            global_time=perf_counter()-start
            methods={'lifted':build_bachelier_lifted_lp(market,early,late,cellwise=False),
                     'cellwise':build_bachelier_lifted_lp(market,early,late,cellwise=True)}
            global_pair=(g_lo['continuum_bound'],g_hi['continuum_bound'])
            for method,lp in methods.items():
                st=perf_counter()
                lower=solve_cell_lp(lp,'lower')
                upper=solve_cell_lp(lp,'upper')
                bounds=exact_cell_interval(lp,lower['certificate'],upper['certificate'])
                elapsed=perf_counter()-st
                if not (bounds[0]<=global_pair[1] and bounds[1]>=global_pair[0]):
                    raise ArithmeticError('disjoint valid outer enclosures')
                for side,dat in [('lower',lower),('upper',upper)]:
                    if dat['eq_residual']>1e-7 or dat['ineq_violation']>1e-7:
                        raise ArithmeticError(f'floating LP residual too large: {method} {n} {side}')
                reference=(normal_model_call(F(1,25)) if name=='increment_call'
                           else normal_model_call(F(0))-2*normal_model_call(F(1,25))
                                +normal_model_call(F(2,25)))
                if not float(bounds[0])-1e-9 <= reference <= float(bounds[1])+1e-9:
                    raise ArithmeticError('model-specific Bachelier price outside verified envelope')
                record=dict(n=n,payoff=name,method=method,
                    independent_bachelier_model_price=reference,
                    verified_lower=float(bounds[0]),verified_upper=float(bounds[1]),
                    verified_width=float(bounds[1]-bounds[0]),
                    global_verified_lower=float(global_pair[0]),
                    global_verified_upper=float(global_pair[1]),
                    global_verified_width=float(global_pair[1]-global_pair[0]),
                    elapsed_seconds=elapsed,global_elapsed_seconds=global_time,
                    variables=lp.nvar,inequalities=len(lp.ineqs),
                    matrix_nonzeros=lp.counts()['ineq_nonzeros'],
                    candidate_max_eq_residual=max(lower['eq_residual'],upper['eq_residual']),
                    candidate_max_ineq_violation=max(lower['ineq_violation'],upper['ineq_violation']))
                records.append(record)
                if method=='cellwise':
                    certificates.append(rational_json(dict(n=n,payoff_name=name,
                      early_v=F(1,8),late_v=F(1,4),
                      lower=dict(lam=lower['lam'],eta=lower['eta'],
                                 D=lower['certificate']['D'],outer=bounds[0]),
                      upper=dict(lam=upper['lam'],eta=upper['eta'],
                                 D=upper['certificate']['D'],outer=bounds[1]))))
                print(f'normal n={n} {name} {method}: [{float(bounds[0]):.8f}, '
                      f'{float(bounds[1]):.8f}] in {elapsed:.2f}s',flush=True)
    return records,certificates


def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(quick=False):
    from matplotlib import pyplot as plt
    out=ROOT/'results';out.mkdir(exist_ok=True)
    t=tang_compare(quick)
    write_csv(out/'week16_tang_matched_algorithms.csv',t)
    rows,certs=bachelier_compare((4,8) if quick else (4,8,12,16))
    write_csv(out/'week16_normal_verified_methods.csv',rows)
    digest_files=('week11_exact.py','week12_exact.py','week13_exact.py','week14_exact.py','week16_bachelier.py')
    digests={n:hashlib.sha256((ROOT/'src/mot_finance'/n).read_bytes()).hexdigest() for n in digest_files}
    manifest=dict(schema=1,source_sha256=digests,certificates=certs)
    (out/'week16_normal_cellwise_certificates.json').write_text(json.dumps(manifest,indent=2))
    # Only the explicitly independently verified rational bounds are plotted.
    fig,ax=plt.subplots(figsize=(8,4.4))
    styles={('increment_call','lifted'):'-o',('increment_call','cellwise'):'-s',
            ('call_butterfly','lifted'):'--o',('call_butterfly','cellwise'):'--s'}
    for payoff in PAYOFFS:
      for method in ('lifted','cellwise'):
        subset=[z for z in rows if z['payoff']==payoff and z['method']==method]
        if subset:
          ax.plot([z['n'] for z in subset],[z['verified_width'] for z in subset],
                  styles[(payoff,method)],label=payoff.replace('_',' ')+' '+method)
    ax.set(xlabel='Quantile bins per marginal',ylabel='Exact-rational verified outer interval width',
           title='Bachelier continuous MOT: verified lift versus cellwise')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'week16_verified_normal_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.2))
    for name in ('alternating','lbfgs','sparse-0.15','sparse-0.5','sparse-1.0'):
      subset=[z for z in t if z['problem']=='5x7' and z['side']=='lower' and z['algorithm']==name]
      if subset:ax.plot([z['eta'] for z in subset],[max(z['gradient_inf'],1e-14) for z in subset],'-o',label=name)
    ax.set_yscale('log');ax.set(xlabel='Inverse entropy η',ylabel='Final dual gradient infinity norm',
                  title='Tang matched-dual residuals (5×7, lower price)')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'week16_tang_residuals.png',dpi=180);plt.close(fig)
    return t,rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    main(args.quick)
