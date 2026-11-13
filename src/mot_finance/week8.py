"""Week 8: finite-dimensional *outer* relaxations with terminal-cell information.

Given any continuous martingale (X,Y), quantise separately with barycentric
quantile bins x_i=E[X|A_i], y_j=E[Y|B_j]. Its projection pi_ij has latent
signed terminal-quantisation residuals
    e_ij=E[(y_j-Y) 1_{X in A_i, Y in B_j}].
These satisfy
    sum_j e_ij = sum_j (y_j-x_i)pi_ij,
    sum_i e_ij = 0.
For a fixed bin B_j, the maximum residual that can be allocated to a
subset of that bin of probability a is a concave function U_j(a), explicitly
integrable under a lognormal distribution. Its lower counterpart is
L_j(a)=-U_j(nu_j-a). Tangent inequalities provide a polyhedral outer
relaxation of the exact nonlinear residual-capacity inequalities.

Every genuine continuous martingale projects to a feasible LP point, so the
finite LP extrema + Lipschitz quantisation allowances give valid outer bounds
in exact arithmetic. Floating-point computations are NOT formal certificates.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.special import ndtr, ndtri
from .week7 import QuantizedLognormal, outer_bound_problem, continuous_outer_interval


@dataclass(frozen=True)
class CellCapacity:
    """Terminal-bin residual capacity with equal-probability lognormal bins."""
    nodes: np.ndarray
    volatility: float = .23
    maturity: float = 1.
    s0: float = 1.

    def __post_init__(self):
        if self.volatility <= 0 or self.maturity <= 0 or self.s0 <= 0:
            raise ValueError('lognormal parameters must be positive')
        if len(self.nodes) < 2 or np.any(np.asarray(self.nodes) <= 0):
            raise ValueError('must provide at least two positive terminal nodes')
        v = self.volatility*np.sqrt(self.maturity)
        edges = ndtri(np.linspace(0.,1.,len(self.nodes)+1))
        exact = self.s0*len(self.nodes)*np.diff(ndtr(edges-v))
        if not np.allclose(exact,self.nodes,rtol=0.,atol=2e-12):
            raise ValueError('nodes must match barycentric lognormal quantiles')

    @property
    def n(self):
        return len(self.nodes)

    @property
    def bin_mass(self):
        return 1./self.n

    def upper(self,j:int,a:float) -> float:
        """Exact U_j(a) = sup_{A subset B_j, P(A)=a} E[(y_j-Y)1_A]."""
        mass=self.bin_mass
        if not (0<=a<=mass):
            raise ValueError('mass outside bin')
        if a==0. or a==mass:
            return 0.
        v=self.volatility*np.sqrt(self.maturity)
        low=j*mass
        zlo=ndtri(low)
        zhi=ndtri(low+a)
        moment=self.s0*(ndtr(zhi-v)-ndtr(zlo-v))
        return float(self.nodes[j]*a-moment)

    def slope_upper(self,j:int,a:float) -> float:
        if not (0<a<self.bin_mass):
            raise ValueError('require interior mass')
        v=self.volatility*np.sqrt(self.maturity)
        z=ndtri(j*self.bin_mass+a)
        y=self.s0*np.exp(v*z-.5*v*v)
        return float(self.nodes[j]-y)

    def tangent(self,j:int,fraction:float,side:str):
        if not (0<fraction<1):
            raise ValueError('fraction must be interior')
        a=fraction*self.bin_mass
        if side=='upper':
            slope=self.slope_upper(j,a)
            intercept=self.upper(j,a)-slope*a
        elif side=='lower':
            other=self.bin_mass-a
            slope=self.slope_upper(j,other)
            intercept=-self.upper(j,other)-slope*a
        else:
            raise ValueError('side must be upper/lower')
        return float(slope),float(intercept)

    def absolute_error_bin(self,j:int) -> float:
        """Exact E[|Y-y_j|1_Bj]."""
        v=self.volatility*np.sqrt(self.maturity)
        z0=ndtri(j*self.bin_mass)
        z1=ndtri((j+1)*self.bin_mass)
        zcenter=(np.log(self.nodes[j]/self.s0)+.5*v*v)/v
        p=ndtr(z1)-ndtr(zcenter)
        t=self.s0*(ndtr(z1-v)-ndtr(zcenter-v))
        return max(0.,float(2*(t-self.nodes[j]*p)))


@dataclass
class LiftedLP:
    aeq:sparse.csr_matrix
    beq:np.ndarray
    aub:sparse.csr_matrix
    bub:np.ndarray
    bounds:list
    nsource:int
    ntarget:int
    budget:float
    ebound:np.ndarray
    tangents:tuple


def build_lifted_lp(early:QuantizedLognormal, late:QuantizedLognormal,
                    *,volatility:float=.23, maturity:float=1.,s0:float=1.,
                    fractions=(.1,.3,.5,.7,.9),tangent_cushion:float=1e-12,
                    extra_cuts=())->LiftedLP:
    """Build LP on (pi_ij, e_ij, z_i). All inequalities are OUTER.

    Adds exact projected row/terminal-bin moment equalities and tangent
    inequalities for each cell, plus Week 7's global L1 martingale budget.
    """
    if not tangent_cushion>=0:raise ValueError('negative cushion')
    nx,ny=len(early.nodes),len(late.nodes)
    c=CellCapacity(late.nodes,volatility,maturity,s0)
    if not np.allclose(late.masses,1./ny,rtol=0,atol=1e-12):
        raise ValueError('only equiprobable terminal bins supported')
    ks=tuple(sorted(set(float(v) for v in fractions)))
    if len(ks)<1 or not all(0<v<1 for v in ks):
        raise ValueError('need interior tangent fractions')
    nn=nx*ny
    pi_start=0;e_start=nn;z_start=2*nn
    nvars=2*nn+nx
    iids=np.repeat(np.arange(nx),ny)
    jids=np.tile(np.arange(ny),nx)
    ids=np.arange(nn)
    # Equalities: source and target masses, source projected drift, target e col sums.
    r=np.r_[iids,nx+jids,nx+ny+iids,nx+ny+iids,2*nx+ny+jids]
    cc=np.r_[ids,ids,ids,nn+ids,nn+ids]
    dat=np.r_[np.ones(2*nn),(late.nodes[jids]-early.nodes[iids]),
              -np.ones(nn),np.ones(nn)]
    aeq=sparse.coo_matrix((dat,(r,cc)),shape=(2*(nx+ny),nvars)).tocsr()
    beq=np.r_[early.masses,late.masses,np.zeros(nx+ny)]
    # inequality rows, global L1 budget: +/-m_i<=z_i, sum z_i<=eY
    rr=[];cc=[];vv=[];bb=[]
    def add(coeff:tuple,bound:float):
        row=len(bb)
        for index,val in coeff:
            rr.append(row);cc.append(index);vv.append(val)
        bb.append(bound)
    for i in range(nx):
        pids=np.arange(i*ny,(i+1)*ny)
        delta=late.nodes-early.nodes[i]
        add([(int(pids[j]),float(delta[j])) for j in range(ny)]+[(z_start+i,-1.)],0.)
        add([(int(pids[j]),float(-delta[j])) for j in range(ny)]+[(z_start+i,-1.)],0.)
    add([(z_start+i,1.) for i in range(nx)],late.l1_error)
    # eij<=u(a0)+u'(a0)(piij-a0), lower symmetrical.
    for j in range(ny):
        for f in ks:
            su,bu=c.tangent(j,f,'upper')
            sl,bl=c.tangent(j,f,'lower')
            for i in range(nx):
                id0=i*ny+j
                add([(e_start+id0,1.),(id0,-su)],bu+tangent_cushion)
                add([(e_start+id0,-1.),(id0,sl)],-bl+tangent_cushion)
    # A small set of cell-specific tangents can be generated adaptively.
    for i,j,f,side in extra_cuts:
        if not (0<=i<nx and 0<=j<ny):
            raise ValueError('invalid extra cut cell')
        slope,intercept=c.tangent(j,float(f),side)
        id0=i*ny+j
        if side=='upper':
            add([(e_start+id0,1.),(id0,-slope)],intercept+tangent_cushion)
        else:
            add([(e_start+id0,-1.),(id0,slope)],-intercept+tangent_cushion)
    aub=sparse.coo_matrix((np.asarray(vv), (np.asarray(rr),np.asarray(cc))),
                          shape=(len(bb),nvars)).tocsr()
    ebound=np.array([c.absolute_error_bin(j)/2. for j in range(ny)])
    bounds=[(0.,None)]*nn+ [(-float(ebound[j]),float(ebound[j])) for i in range(nx) for j in range(ny)] +[(0.,None)]*nx
    return LiftedLP(aeq,beq,aub,np.asarray(bb),bounds,nx,ny,late.l1_error,ebound,ks)


def _conservative_signed_lower(result,lp:LiftedLP, objective:np.ndarray)->dict:
    """Finite-dimensional dual lower bound corrected using variable boxes.

    All assertions are exact in real arithmetic for the supplied matrix and
    rhs coefficients. Floating arithmetic here is a *numerical* certificate,
    not a formal interval-arithmetic enclosure.
    """
    lam=np.asarray(result.eqlin.marginals,dtype=float)
    eta=np.minimum(np.asarray(result.ineqlin.marginals,dtype=float),0.)
    red=objective-(lp.aeq.T@lam+lp.aub.T@eta)
    nx,ny=lp.nsource,lp.ntarget
    n=nx*ny
    # pi>=0 and sum pi=1; e has rigorously safe per-cell box; z>=0 and sum z<=budget.
    pi_correction=min(0.,float(np.min(red[:n])))
    e_correction=-float(np.sum(np.abs(red[n:2*n].reshape(nx,ny))*lp.ebound[None,:]))
    z_correction=min(0.,float(np.min(red[2*n:]))) * lp.budget
    signed_dual=float(lam@lp.beq+eta@lp.bub+pi_correction+e_correction+z_correction)
    return dict(signed_dual_bound=signed_dual,dual_raw=float(lam@lp.beq+eta@lp.bub),
                correction_pi=pi_correction,correction_e=e_correction,
                correction_z=z_correction,reduced_cost_inf=float(np.max(np.abs(red[n:2*n]))),
                max_dual_positive_restriction=float(np.max(eta)))


def solve_lifted_bound(early:QuantizedLognormal,late:QuantizedLognormal,
                       *,side:str='lower',payoff_kind:str='increment',strike:float=0.,
                       fractions=(.1,.3,.5,.7,.9),volatility:float=.23,
                       maturity:float=1.,s0:float=1.,feasibility_tol=1e-9,
                       extra_cuts=())->dict:
    if side not in ('lower','upper'):raise ValueError('unknown side')
    lp=build_lifted_lp(early,late,volatility=volatility,maturity=maturity,s0=s0,
                       fractions=fractions,extra_cuts=extra_cuts)
    prob=outer_bound_problem(early,late,payoff_kind=payoff_kind,strike=strike)
    nx,ny=lp.nsource,lp.ntarget;n=nx*ny
    sign=1 if side=='lower' else -1
    obj=np.r_[sign*prob.payoff.ravel(),np.zeros(n+nx)]
    res=linprog(obj,A_eq=lp.aeq,b_eq=lp.beq,A_ub=lp.aub,b_ub=lp.bub,
                bounds=lp.bounds,method='highs',options={'primal_feasibility_tolerance':feasibility_tol,
                                                          'dual_feasibility_tolerance':feasibility_tol})
    if not res.success:raise RuntimeError('lifted LP failed: '+res.message)
    pi=res.x[:n].reshape(nx,ny);e=res.x[n:2*n].reshape(nx,ny);z=res.x[2*n:]
    resid=np.sum(pi*(late.nodes[None,:]-early.nodes[:,None]),axis=1)
    diag=dict(eq_residual_inf=float(np.max(np.abs(lp.aeq@res.x-lp.beq))),
              ub_violation_max=float(np.max(lp.aub@res.x-lp.bub)),
              row_drift_l1=float(np.sum(np.abs(resid))),
              terminal_error_column_inf=float(np.max(np.abs(e.sum(axis=0)))),
              source_error_identity_inf=float(np.max(np.abs(e.sum(axis=1)-resid))),
              max_negative_pi=float(max(0.,-pi.min())))
    cert=_conservative_signed_lower(res,lp,obj)
    price=float(np.sum(pi*prob.payoff))
    gap=float(sign*price-cert['signed_dual_bound'])
    return dict(price=price,pi=pi,errors=e,slacks=z,
                signed_dual_lower=cert['signed_dual_bound'],duality_gap=gap,
                diagnostic=diag,dual=cert,success=True,
                solve_message=res.message,n_tangents=len(lp.tangents),
                n_variables=len(obj),n_inequalities=len(lp.bub),n_extra_cuts=len(extra_cuts))


def lifted_outer_interval(early,late,*,payoff_kind='increment',strike=0.,
                          fractions=(.1,.3,.5,.7,.9),volatility=.23,maturity=1.,s0=1.):
    dx=1. if payoff_kind=='increment' else strike
    if payoff_kind=='forward_start' and strike<=0:raise ValueError('strike ratio positive')
    E=dx*early.l1_error+late.l1_error
    lo=solve_lifted_bound(early,late,side='lower',payoff_kind=payoff_kind,strike=strike,
                          fractions=fractions,volatility=volatility,maturity=maturity,s0=s0)
    hi=solve_lifted_bound(early,late,side='upper',payoff_kind=payoff_kind,strike=strike,
                          fractions=fractions,volatility=volatility,maturity=maturity,s0=s0)
    return dict(lower_outer=lo['signed_dual_lower']-E,
                upper_outer=-hi['signed_dual_lower']+E,
                lower=lo,upper=hi,payoff_transport_allowance=E)


def solve_adaptive_lifted_bound(early:QuantizedLognormal,late:QuantizedLognormal,
                                *,side='lower',payoff_kind='increment',strike=.04,
                                fractions=(.5,),max_rounds=6,cuts_per_round=48,
                                violation_tol=1e-8,volatility=.23,maturity=1.,s0=1.):
    """Outer approximation via *valid* dynamically generated cell tangents.

    Every intermediate LP is a valid continuous-pricing outer relaxation.
    Stopping before the nonlinear cell capacities are satisfied simply yields
    a weaker (still valid) bound. This is not a claim of exact convergence.
    """
    c=CellCapacity(late.nodes,volatility,maturity,s0)
    cuts=[];history=[]; seen=set()
    for rd in range(max_rounds):
        res=solve_lifted_bound(early,late,side=side,payoff_kind=payoff_kind,
            strike=strike,fractions=fractions,volatility=volatility,maturity=maturity,
            s0=s0,extra_cuts=cuts)
        pi=res['pi'];err=res['errors']
        candidates=[]
        nx,ny=pi.shape
        for j in range(ny):
            for i in range(nx):
                amount=float(np.clip(pi[i,j],0.,c.bin_mass))
                U=c.upper(j,amount)
                L=-c.upper(j,c.bin_mass-amount)
                if err[i,j]>U+violation_tol:
                    candidates.append((err[i,j]-U,i,j,amount/c.bin_mass,'upper'))
                if err[i,j]<L-violation_tol:
                    candidates.append((L-err[i,j],i,j,amount/c.bin_mass,'lower'))
        candidates.sort(reverse=True)
        history.append(dict(round=rd,price=res['price'],n_cuts=len(cuts),
                            n_violated_cells=len(candidates),
                            maximum_capacity_violation=(candidates[0][0] if candidates else 0.)))
        if not candidates or rd==max_rounds-1:
            break
        new=0
        for _,i,j,fr,side0 in candidates:
            fraction=float(np.clip(fr,1e-5,1-1e-5))
            key=(i,j,round(fraction,9),side0)
            if key in seen:continue
            seen.add(key);cuts.append((i,j,fraction,side0));new+=1
            if new>=cuts_per_round:break
        if not new:break
    return dict(**res,adaptive_history=history,adaptive_converged=(not candidates),
                adaptive_extra_cuts=len(cuts))
