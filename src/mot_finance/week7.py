"""Week 7: rigorous-continuum motivation, finite relaxed LPs and dual hedges.

The deterministic marginal quantizers are *separate* functions of X and Y:
  q_mu(x) = E[X | X in its quantile bin], q_nu(y) analogous.
Any original martingale law pushes to the same finite marginal laws, although
its projected law is generally only an APPROXIMATE martingale.

If delta = E_nu |Y - q_nu(Y)|, then the TOTAL unconditional martingale
mass residual sum_i |E[(Y_n-X_n) 1_{X_n=x_i}]| <= delta.
For a separately 1-Lipschitz payoff, continuum lower/upper MOT bounds are
bracketed by relaxed discrete LP values plus/minus e_mu+e_nu.

These are rigorous mathematical inequalities for exact LPs/integrals; floating-
point computations here are numerical checks, NOT interval-arithmetic proofs.
This construction is inspired by the established Guo--Obloj relaxed-MOT
approach; it is not claimed to be a novel algorithm/theorem.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import linprog
from scipy import sparse
from .core import DiscreteMOT


@dataclass(frozen=True)
class QuantizedLognormal:
    nodes: np.ndarray
    masses: np.ndarray
    l1_error: float
    exact_mean: float
    exact_second_moment: float


def lognormal_barycentric_bins(n: int, s0: float = 1., volatility: float = .23,
                               maturity: float = .5) -> QuantizedLognormal:
    """Exact mean and L1 quantisation error for equiprobable normal bins.

    S=s0*exp(v Z-v^2/2), v=volatility*sqrt(maturity), Z~N(0,1).
    A bin (a,b) has E[S 1_bin] = s0 * (Phi(b-v)-Phi(a-v)).
    The absolute first-moment error is evaluated by splitting at S=m_i.
    """
    if not isinstance(n,(int,np.integer)) or n<2:
        raise ValueError('n must be an integer >= 2')
    if not (s0>0 and volatility>0 and maturity>0):
        raise ValueError('s0, volatility, maturity must be positive')
    n=int(n); v=float(volatility*np.sqrt(maturity))
    z=ndtri(np.linspace(0.,1.,n+1))
    m=s0*n*np.diff(ndtr(z-v))
    if np.any(m<=0) or not np.all(np.diff(m)>0):
        raise ArithmeticError('invalid barycentric quantization')
    z_m=(np.log(m/s0)+v*v/2)/v
    z_hi=z[1:]
    # upper tail within each bin: E[(S-m) 1_{Z>z_m, Z in bin}].
    p_above=ndtr(z_hi)-ndtr(z_m)
    e_above=s0*(ndtr(z_hi-v)-ndtr(z_m-v))
    per_bin=2*(e_above-m*p_above)
    err=float(np.sum(per_bin))
    if err<0 or not np.isfinite(err):
        raise ArithmeticError('invalid L1 quantisation error')
    return QuantizedLognormal(m,np.full(n,1./n),err,s0,s0*s0*np.exp(v*v))


def outer_bound_problem(early: QuantizedLognormal, late: QuantizedLognormal,
                        *, payoff_kind: str='increment', strike: float=0.) -> DiscreteMOT:
    x,y=early.nodes,late.nodes
    if payoff_kind=='increment':
        phi=np.maximum(y[None,:]-x[:,None]-strike,0.)
    elif payoff_kind=='forward_start':
        if strike<=0:
            raise ValueError('forward-start ratio must be positive')
        phi=np.maximum(y[None,:]-strike*x[:,None],0.)
    else:
        raise ValueError('unknown payoff')
    return DiscreteMOT(x=x,y=y,mu=early.masses,nu=late.masses,payoff=phi)


def relaxed_martingale_matrices(problem: DiscreteMOT):
    """Sparse linprog matrices for pi_ij >=0, slack z_i >=0.

    Rows/columns are exact; -z_i <= sum_j (y_j-x_i)pi_ij <= z_i,
    and sum_i z_i <= delta.
    """
    nx,ny=problem.payoff.shape
    n=nx*ny+nx
    I=np.repeat(np.arange(nx),ny)
    J=np.tile(np.arange(ny),nx)
    ids=np.arange(nx*ny)
    # Exact marginal constraints; one column equation redundant but harmless.
    aeq=sparse.coo_matrix((np.ones(2*nx*ny),
                           (np.r_[I,nx+J],np.r_[ids,ids])),
                          shape=(nx+ny,n)).tocsr()
    beq=np.r_[problem.mu,problem.nu]
    dr=problem.y[J]-problem.x[I]
    # per-row plus/minus inequalities, with -z_i in both rows.
    uz=np.arange(nx*ny,n)
    ub_rows=np.r_[I,nx+I,np.arange(nx),nx+np.arange(nx),np.full(nx,2*nx)]
    ub_cols=np.r_[ids,ids,uz,uz,uz]
    ub_data=np.r_[dr,-dr,-np.ones(nx),-np.ones(nx),np.ones(nx)]
    aub=sparse.coo_matrix((ub_data,(ub_rows,ub_cols)),
                          shape=(2*nx+1,n)).tocsr()
    return aeq,beq,aub


def _lp_dual_hedge(problem: DiscreteMOT, side: str, eq_mult: np.ndarray,
                   ub_mult: np.ndarray, delta: float) -> dict:
    """Repair floating-point LP dual multipliers into algebraically feasible
    finite-dimensional subhedge for signed LP by shifting source intercepts
    and the relaxation-budget multiplier. All evaluations are floating point.
    """
    nx,ny=problem.payoff.shape
    sign=1 if side=='lower' else -1
    lam=np.array(eq_mult,dtype=float,copy=True)
    eta=np.minimum(np.array(ub_mult,dtype=float,copy=True),0.)
    # z_i: -(eta_plus+eta_minus)+eta_budget <= 0.
    eta[-1]=min(eta[-1],float(np.min(eta[:nx]+eta[nx:2*nx])))
    target=(lam[:nx,None]+lam[nx:][None,:]
            +(eta[:nx,None]-eta[nx:2*nx,None])*(problem.y[None,:]-problem.x[:,None]))
    repair=max(0.,float(np.max(target-sign*problem.payoff)))
    lam[:nx]-=repair+1.e-13 # conservative tiny numerical cushion
    hedge=(lam[:nx,None]+lam[nx:][None,:]
           +(eta[:nx,None]-eta[nx:2*nx,None])*(problem.y[None,:]-problem.x[:,None]))
    zcoef=-(eta[:nx]+eta[nx:2*nx])+eta[-1]
    assert np.max(hedge-sign*problem.payoff)<5e-11
    assert np.max(zcoef)<5e-11 and np.max(eta)<5e-11
    signed_dual=float(problem.mu@lam[:nx]+problem.nu@lam[nx:]+delta*eta[-1])
    return dict(signed_dual_bound=signed_dual, max_payoff_violation=float(np.max(hedge-sign*problem.payoff)),
                max_slack_violation=float(np.max(zcoef)),budget_multiplier=float(eta[-1]),
                repair_shift=repair,source_intercepts=lam[:nx],target_intercepts=lam[nx:],
                martingale_coefficients=eta[:nx]-eta[nx:2*nx])


def solve_relaxed_bound(problem: DiscreteMOT,delta:float,side:str='lower',
                        feasibility_tol:float=1e-9)->dict:
    if side not in ('lower','upper'):raise ValueError('side must be lower or upper')
    if delta<0:raise ValueError('delta must be nonnegative')
    nx,ny=problem.payoff.shape
    ae,be,au=relaxed_martingale_matrices(problem)
    sign=1 if side=='lower' else -1
    c=np.r_[sign*problem.payoff.ravel(), np.zeros(nx)]
    bu=np.r_[np.zeros(2*nx),delta]
    # Small coefficient scaling in nonnegative constraints is intentional.
    result=linprog(c,A_eq=ae,b_eq=be,A_ub=au,b_ub=bu,bounds=(0.,None),
                   method='highs',options={'primal_feasibility_tolerance':feasibility_tol,
                                            'dual_feasibility_tolerance':feasibility_tol})
    if not result.success:
        raise RuntimeError('relaxed LP failed: '+result.message)
    pi=result.x[:nx*ny].reshape((nx,ny))
    z=result.x[nx*ny:]
    row=pi.sum(axis=1)-problem.mu
    col=pi.sum(axis=0)-problem.nu
    md=np.sum(pi*(problem.y[None,:]-problem.x[:,None]),axis=1)
    mass_violation=float(np.sum(np.abs(md)))
    diag=dict(row_inf=float(np.max(np.abs(row))),col_inf=float(np.max(np.abs(col))),
              martingale_l1=mass_violation,slack_budget=float(np.sum(z)),
              minimum_mass=float(np.min(pi)),
              l1_budget_excess=max(0.,mass_violation-delta))
    hedge=_lp_dual_hedge(problem,side,result.eqlin.marginals,result.ineqlin.marginals,delta)
    val=float(np.sum(pi*problem.payoff))
    signed_primal=sign*val
    signed_dual=hedge['signed_dual_bound']
    gap=signed_primal-signed_dual
    if gap< -5e-7:
        raise ArithmeticError('significant inconsistent duality gap: '+str(gap))
    return dict(price=val,side=side,pi=pi,delta=delta,diagnostics=diag,
                dual=hedge,primal_dual_gap=float(gap),solver_status=result.message)


def continuous_outer_interval(early:QuantizedLognormal,late:QuantizedLognormal,
                              *,payoff_kind:str='increment',strike:float=0.):
    """Validated *mathematical* continuum outer enclosure, evaluated in float.

    |Phi(x,y)-Phi(x',y')| <= Lx|x-x'|+Ly|y-y'|.
    For (y-x-K)+, Lx=Ly=1. For (y-kx)+, Lx=k, Ly=1.
    """
    p=outer_bound_problem(early,late,payoff_kind=payoff_kind,strike=strike)
    dx=1. if payoff_kind=='increment' else strike
    payoff_err=dx*early.l1_error+late.l1_error
    d=late.l1_error
    lower=solve_relaxed_bound(p,d,'lower')
    upper=solve_relaxed_bound(p,d,'upper')
    # corrected signed duals give a FINITE-LP weak-duality bounding inequality,
    # then the analytic quantization L1 bound extends it to continuum.
    low=lower['dual']['signed_dual_bound']-payoff_err
    high=-upper['dual']['signed_dual_bound']+payoff_err
    return dict(lower_outer=low,upper_outer=high,
                relaxed_lower_primal=lower['price'],relaxed_upper_primal=upper['price'],
                lower=lower,upper=upper,epsilon_martingale=d,
                payoff_error=payoff_err,early_l1=early.l1_error,late_l1=late.l1_error)
