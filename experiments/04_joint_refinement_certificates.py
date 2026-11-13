"""Week 4: joint grid/epsilon study, payoff families, exact LP and hedge certificates.

Run from project root:
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/04_joint_refinement_certificates.py

Only synthetic martingale-consistent marginals are used. Finest discrete LP
bounds are *comparison values*, not certified continuous-distribution prices.
"""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mot_finance import (make_refined_martingale_example, solve_exact_bound,
                         solve_entropic_bound, convex_order_diagnostics,
                         feasibility_diagnostics)
from mot_finance.week4 import (
    PAYOFF_NAMES, make_payoff, martingale_quadratic_value,
    dual_hedge_from_potentials, entropy_bias_bounds, physical_constraints_met, entropy,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
OUT.mkdir(exist_ok=True)
GRIDS = [(5,7),(9,13),(17,25),(33,49),(65,97)]
SIDES = ('lower','upper')
GTOL, CTOL, MTOL = 1e-8, 1e-8, 5e-6


def dump_csv(filename: str, data: list[dict]):
    with (OUT/filename).open('w', newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(f'Wrote {len(data)} records: {filename}',flush=True)


def solve_case(problem,side,eps):
    t0=perf_counter()
    r=solve_entropic_bound(problem,side,eps,method='newton_cg',maxiter=600,
                           gtol=GTOL,column_tol=CTOL,conditional_tol=MTOL)
    return r,perf_counter()-t0


def build_reference_grid_prices():
    reference={}
    for nx,ny in GRIDS:
        p0=make_refined_martingale_example(nx,ny)
        assert convex_order_diagnostics(p0)['passes']
        assert feasibility_diagnostics(p0,p0.witness)['martingale_conditional_residual_inf']<1e-10
        for kind in PAYOFF_NAMES:
            p=make_payoff(p0,kind)
            for side in SIDES:
                lp=solve_exact_bound(p,side)
                reference[(nx,ny,kind,side)] = lp
    return reference


def joint_experiment(reference):
    rows=[]
    for nx,ny in GRIDS:
        base=make_refined_martingale_example(nx,ny)
        dx=float(np.diff(base.x).mean())
        eps_policies={'fixed_0.0075':0.0075,
                      'coupled_0.24_dx':0.24*dx,
                      'coupled_0.12_dx':0.12*dx,
                      'entropy_budget_dx':0.12*dx/min(entropy(base.mu),entropy(base.nu))}
        for kind in PAYOFF_NAMES:
            p=make_payoff(base,kind)
            for side in SIDES:
                lp=reference[(nx,ny,kind,side)]
                finest=reference[(GRIDS[-1][0],GRIDS[-1][1],kind,side)]
                sign=1.0 if side=='lower' else -1.0
                for label,eps in eps_policies.items():
                    r,secs=solve_case(p,side,eps)
                    met=physical_constraints_met(r,grad_tol=GTOL,col_tol=CTOL,cond_tol=MTOL)
                    hedge=dual_hedge_from_potentials(p,side,r['potentials'])
                    eb=entropy_bias_bounds(p,eps,lp['pi'])
                    # Signed relative gap is nonnegative for an exactly feasible,
                    # exactly solved entropy-regularised coupling. Our Gibbs plan
                    # is only approximately feasible; report its true residuals.
                    signed_bias=sign*(r['price']-lp['price'])
                    hedge_gap=sign*(lp['price']-hedge['financial_price_bound'])
                    rows.append({
                        'payoff':kind,'nx':nx,'ny':ny,'grid_dx':dx,
                        'entries':nx*ny,'side':side,'epsilon_policy':label,
                        'epsilon':eps,
                        'exact_finite_grid_LP':lp['price'],
                        'LP_primal_dual_gap':lp['primal_dual_gap'],
                        'LP_hedge_min_slack':lp['hedge_slack_min'],
                        'finest_grid_LP_reference':finest['price'],
                        'finite_grid_difference_to_finest':abs(lp['price']-finest['price']),
                        'entropy_selected_payoff_not_certified_feasible':r['price'],
                        'regularization_gap_signed_to_finite_LP':signed_bias,
                        'discrepancy_to_finest_grid_LP':abs(r['price']-finest['price']),
                        'regularization_bias_bound_uniform':eb['universal_bias_bound'],
                        'regularization_bias_bound_LP_specific':eb['lp_specific_bias_bound'],
                        'dual_hedge_price_bound':hedge['financial_price_bound'],
                        'dual_hedge_signed_gap_to_LP':hedge_gap,
                        'dual_hedge_min_slack':hedge['hedge_slack_min'],
                        'physical_tolerances_met':met,'solver_success':r['success'],
                        'dual_gradient_inf':r['dual_gradient_inf'],
                        'column_residual_inf':r['diagnostics']['column_residual_inf'],
                        'martingale_conditional_inf':r['diagnostics']['martingale_conditional_residual_inf'],
                        'solver_iterations':r['iterations'],
                        'solver_hvp':r['hessian_vector_products'],
                        'solve_seconds':secs,
                    })
                    print(f'{nx:2d}x{ny:2d} {kind:24s} {side:5s} {label:16s} '
                          f'ε={eps:.5g} bias={signed_bias:.2e} dual_hedge_gap={hedge_gap:.2e} '
                          f'met={met}',flush=True)
    dump_csv('week4_joint_refinement.csv',rows)
    return rows


def certification_experiment(reference):
    rows=[]
    for nx,ny in GRIDS[:3]:
        base=make_refined_martingale_example(nx,ny)
        for kind in ('increment_call','leveraged_forward_call'):
            p=make_payoff(base,kind)
            for side in SIDES:
                lp=reference[(nx,ny,kind,side)]
                for eps in (.015,.0075,.003):
                    r=solve_entropic_bound(p,side,eps,method='newton_cg',
                         maxiter=350,gtol=1e-10,column_tol=1e-10,
                         conditional_tol=1e-8,certify_feasible=True)
                    fd=r['feasible_projection_diagnostics']
                    rows.append({
                        'nx':nx,'ny':ny,'payoff':kind,'side':side,'epsilon':eps,
                        'regularised_signed_dual_lower':r['dual_lower_bound'],
                        'regularised_feasible_primal_upper':r['feasible_objective_upper_bound'],
                        'regularised_numerical_primal_dual_gap':r['certified_regularized_gap'],
                        'feasible_projection_l1':r['feasible_projection_l1'],
                        'projected_row_residual_inf':fd['row_residual_inf'],
                        'projected_column_residual_inf':fd['column_residual_inf'],
                        'projected_conditional_martingale_inf':fd['martingale_conditional_residual_inf'],
                        'unregularised_exact_finite_LP':lp['price'],
                        'solver_success':r['success'],
                    })
    dump_csv('week4_primal_dual_checks.csv',rows)
    return rows


def pricing_envelopes(data):
    """Combine separate signed-price dual hedges into finite-grid outer bounds."""
    grouped={}
    for row in data:
        key=(row['nx'],row['ny'],row['payoff'],row['epsilon_policy'])
        grouped.setdefault(key,{})[row['side']]=row
    envelopes=[]
    for key, by_side in grouped.items():
        lo,up=by_side['lower'],by_side['upper']
        lower=float(lo['dual_hedge_price_bound'])
        upper=float(up['dual_hedge_price_bound'])
        lp_lo=float(lo['exact_finite_grid_LP'])
        lp_up=float(up['exact_finite_grid_LP'])
        envelopes.append({
            'nx':key[0],'ny':key[1],'payoff':key[2],
            'epsilon_policy':key[3],'epsilon':lo['epsilon'],
            'hedge_lower_finite_grid':lower,
            'exact_LP_lower':lp_lo,'exact_LP_upper':lp_up,
            'hedge_upper_finite_grid':upper,
            'extra_width_vs_exact_LP':(upper-lower)-(lp_up-lp_lo),
            'outer_interval_contains_LP_interval':(lower<=lp_lo+1e-10 and
                                                   upper>=lp_up-1e-10),
            'both_physical_solver_tolerances_met':(
                lo['physical_tolerances_met'] and up['physical_tolerances_met']),
            'min_lower_hedge_slack':lo['dual_hedge_min_slack'],
            'min_upper_hedge_slack':up['dual_hedge_min_slack'],
        })
    dump_csv('week4_pricing_envelopes.csv',envelopes)
    return envelopes


def payoff_sanity(reference):
    rows=[]
    for nx,ny in GRIDS:
        base=make_refined_martingale_example(nx,ny)
        p=make_payoff(base,'quadratic_variation')
        truth=martingale_quadratic_value(p)
        low=reference[(nx,ny,'quadratic_variation','lower')]['price']
        high=reference[(nx,ny,'quadratic_variation','upper')]['price']
        rows.append({'nx':nx,'ny':ny,'marginal_formula':truth,
                     'LP_lower':low,'LP_upper':high,
                     'LP_interval_width':high-low,
                     'LP_error_vs_identity':max(abs(low-truth),abs(high-truth))})
    dump_csv('week4_quadratic_identity.csv',rows)
    return rows


def draw_figures(data,reference,envelopes):
    # Fixed vs coupled epsilon: exact finite LP-relative bias for two payoff kinds.
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    colors=None
    for ki,kind in enumerate(('increment_call','leveraged_forward_call')):
        for si,side in enumerate(SIDES):
            ax=axes[ki,si]
            for label in ('fixed_0.0075','coupled_0.24_dx','coupled_0.12_dx','entropy_budget_dx'):
                rr=[r for r in data if r['payoff']==kind and r['side']==side
                    and r['epsilon_policy']==label]
                rr.sort(key=lambda r:r['nx'])
                ax.plot([r['nx'] for r in rr],
                        [max(abs(r['regularization_gap_signed_to_finite_LP']),1e-11) for r in rr],
                        '-o',label=label)
            ax.set_xscale('log',base=2); ax.set_yscale('log')
            ax.set_title(f'{kind} / {side}')
            ax.grid(alpha=.25); ax.set_ylabel('Payoff gap to finite-grid LP')
            ax.set_xlabel('Number of X states')
            if ki==0 and si==0: ax.legend(fontsize=8)
    fig.suptitle('Week 4: joint grid–ε refinement (finite-grid references)')
    fig.tight_layout()
    fig.savefig(OUT/'week4_joint_refinement.png',dpi=170)
    plt.close(fig)

    # LP bounds across grids and all four different payoffs.
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,kind in zip(axes.ravel(),PAYOFF_NAMES):
        ns=[nx for nx,ny in GRIDS]
        lo=[reference[(nx,ny,kind,'lower')]['price'] for nx,ny in GRIDS]
        hi=[reference[(nx,ny,kind,'upper')]['price'] for nx,ny in GRIDS]
        ax.plot(ns,lo,'-o',label='LP lower')
        ax.plot(ns,hi,'-s',label='LP upper')
        if kind=='quadratic_variation':
            ax.plot(ns,[(lambda p:martingale_quadratic_value(p))(
                make_payoff(make_refined_martingale_example(nx,ny),kind)) for nx,ny in GRIDS],
                ':',label='Marginal identity')
        ax.set_title(kind);ax.set_xlabel('Number of X states')
        ax.set_ylabel('Discounted model-independent price')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle('Exact finite-grid martingale-OT intervals: four payoffs')
    fig.tight_layout()
    fig.savefig(OUT/'week4_payoff_intervals.png',dpi=170)
    plt.close(fig)

    # Dual price certificates enclose all admissible finite-grid prices.
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,kind in zip(axes,('increment_call','leveraged_forward_call')):
        rr=[r for r in envelopes if r['nx']==65 and r['payoff']==kind]
        rr.sort(key=lambda z: float(z['epsilon']),reverse=True)
        xs=np.arange(len(rr))
        ax.plot(xs,[float(r['hedge_lower_finite_grid']) for r in rr],'-o',label='Dual lower hedge')
        ax.plot(xs,[float(r['hedge_upper_finite_grid']) for r in rr],'-s',label='Dual upper hedge')
        ax.axhline(float(rr[0]['exact_LP_lower']),ls=':',label='Exact LP lower')
        ax.axhline(float(rr[0]['exact_LP_upper']),ls=':',label='Exact LP upper')
        ax.set_xticks(xs,[f"{float(r['epsilon']):.4g}" for r in rr],rotation=25)
        ax.set_xlabel('ε');ax.set_title(kind)
        ax.set_ylabel('Finite-grid discounted price')
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.suptitle('Price-side feasible hedges from entropic potentials (65×97)')
    fig.tight_layout()
    fig.savefig(OUT/'week4_pricing_envelopes.png',dpi=170)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5))
    for side in SIDES:
        for nx,ny in GRIDS[1::2]:
            rr=[r for r in data if r['payoff']=='increment_call' and r['side']==side
                and r['nx']==nx]
            rr.sort(key=lambda r:r['epsilon'])
            ax.loglog([r['epsilon'] for r in rr],
                      [max(r['dual_hedge_signed_gap_to_LP'],1e-12) for r in rr],
                      '-o',label=f'{side}, {nx}×{ny}')
    ax.set_xlabel('ε')
    ax.set_ylabel('Gap between hedging certificate and exact finite LP')
    ax.set_title('Independently feasible price-side dual certificates')
    ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'week4_hedging_certificates.png',dpi=170)
    plt.close(fig)


def main():
    lp=build_reference_grid_prices()
    rows=joint_experiment(lp)
    checks=certification_experiment(lp)
    quadratic=payoff_sanity(lp)
    envelopes=pricing_envelopes(rows)
    draw_figures(rows,lp,envelopes)
    passed=[r for r in rows if r['physical_tolerances_met']]
    max_qerr=max(r['LP_error_vs_identity'] for r in quadratic)
    print(f'Week4: {len(rows)} joint runs, {len(passed)} passed physical tolerances; '
          f'{len(checks)} corrected primal–dual comparisons; '
          f'quadratic identity max error={max_qerr:.3e}',flush=True)
    if len(passed)!=len(rows):
        print('WARNING: incomplete tolerance pass — inspect rows rather than assuming success.')
    if not all(e['outer_interval_contains_LP_interval'] for e in envelopes):
        raise AssertionError('feasible hedging price envelope failed')
    if max_qerr>1e-7:
        raise AssertionError('quadratic identity check failed')


if __name__=='__main__':
    main()
