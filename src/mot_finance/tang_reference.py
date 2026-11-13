"""Independent, auditable finite-state reference for Tang et al. (2025 v1 / 2026).

Research scope: reproduces the *mathematical finite LP* (their Eq. (4)-(5))
and evaluates their unconstrained entropic dual (Eq. (8)). It does NOT
reproduce their Sinkhorn-Newton-Sparse algorithm and makes NO speed claims.

Notation: delta is the martingale constraint L1 budget (paper epsilon),
eta is the inverse entropy strength (our exact entropy epsilon = 1/eta).

All numerical results below are floating-point; this module is NOT a
continuous-price or exact-rational certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

from .core import DiscreteMOT


@dataclass
class RelaxedLPResult:
    side: str
    price: float
    coupling: np.ndarray
    slack: np.ndarray
    martingale_l1: float
    column_residual_inf: float
    row_residual_inf: float
    budget_excess: float
    iterations: int


def _relaxed_matrices(problem: DiscreteMOT) -> tuple[csr_matrix, np.ndarray, csr_matrix]:
    """Construct sparse matrices independently of Week 7's LP builder."""
    m, n = problem.payoff.shape
    nn, total = m*n, m*n+m
    er, ec, ev, ur, uc, uv = [], [], [], [], [], []
    # Source marginals, then target marginals
    for i in range(m):
        for j in range(n):
            k = i*n+j
            er.extend((i, m+j)); ec.extend((k,k)); ev.extend((1.,1.))
            d = float(problem.y[j] - problem.x[i])
            # +drift -slack <=0 ; -drift -slack <=0
            ur.extend((i,m+i)); uc.extend((k,k)); uv.extend((d,-d))
        ur.extend((i,m+i,2*m))
        uc.extend((nn+i,nn+i,nn+i))
        uv.extend((-1.,-1.,1.))
    Aeq=coo_matrix((ev,(er,ec)),shape=(m+n,total)).tocsr()
    Aub=coo_matrix((uv,(ur,uc)),shape=(2*m+1,total)).tocsr()
    beq=np.r_[problem.mu,problem.nu]
    return Aeq,beq,Aub


def solve_relaxed_mot_lp(problem: DiscreteMOT, *, side: str, delta: float) -> RelaxedLPResult:
    """Tang et al. Equation (5), with rectangular supports allowed."""
    if side not in ('lower','upper'):
        raise ValueError('side must be lower or upper')
    if not np.isfinite(delta) or delta < 0:
        raise ValueError('delta must be nonnegative and finite')
    m,n=problem.payoff.shape
    Aeq,beq,Aub=_relaxed_matrices(problem)
    s=1. if side=='lower' else -1.
    c=np.r_[s*problem.payoff.ravel(),np.zeros(m)]
    ub=np.r_[np.zeros(2*m),float(delta)]
    result=linprog(c,A_eq=Aeq,b_eq=beq,A_ub=Aub,b_ub=ub,
                   bounds=(0,None),method='highs',
                   options={'primal_feasibility_tolerance':1e-9,
                            'dual_feasibility_tolerance':1e-9})
    if not result.success:
        raise RuntimeError('relaxed LP: '+result.message)
    coupling=result.x[:m*n].reshape(m,n)
    slack=result.x[m*n:]
    drift=(coupling*(problem.y[None,:]-problem.x[:,None])).sum(axis=1)
    return RelaxedLPResult(
      side=side,price=float(np.sum(coupling*problem.payoff)),coupling=coupling,slack=slack,
      martingale_l1=float(np.abs(drift).sum()),
      column_residual_inf=float(np.max(np.abs(coupling.sum(axis=0)-problem.nu))),
      row_residual_inf=float(np.max(np.abs(coupling.sum(axis=1)-problem.mu))),
      budget_excess=max(0.,float(np.abs(drift).sum())-delta),iterations=int(result.nit))


@dataclass
class TangDualEvaluation:
    """The paper's dual f and its gradient, not our row-normalised dual."""
    value: float
    gradient: np.ndarray
    P: np.ndarray
    S: np.ndarray
    T: np.ndarray
    E: np.ndarray
    q: float


class TangRelaxedEntropyDual:
    """Equation (8) specialised to one-dimensional finite supports.

    z = [x_dual (m), y_dual (n), A (m), B (m), u (1)].
    Uses the paper's H(M) = sum M_ij log(M_ij), and includes slack entropies.
    Intended for finite-difference and algebraic checks, not a robust solver.
    """
    def __init__(self, problem: DiscreteMOT, *, delta: float, eta: float):
        if not np.isfinite(delta) or delta <= 0: raise ValueError('delta must be positive')
        if not np.isfinite(eta) or eta <= 0: raise ValueError('eta must be positive')
        self.problem=problem
        self.delta=float(delta); self.eta=float(eta)
        self.m,self.n=problem.payoff.shape
        self.dimension=3*self.m+self.n+1

    def _unpack(self,z):
        z=np.asarray(z,dtype=float)
        if z.shape!=(self.dimension,) or not np.all(np.isfinite(z)):
            raise ValueError('invalid dual parameter vector')
        m,n=self.m,self.n
        return z[:m],z[m:m+n],z[m+n:2*m+n],z[2*m+n:3*m+n],z[-1]

    @staticmethod
    def _safe_exp(a):
        # Avoid reporting clipped exponents as the exact smooth dual.
        if np.max(a)>700 or np.min(a)<-745:
            raise FloatingPointError('dual exponential outside reliable floating range')
        return np.exp(a)

    def evaluate(self,z):
        x,y,a,b,u=self._unpack(z)
        p=self.problem
        eta=self.eta
        P=self._safe_exp(eta*(-p.payoff +x[:,None]+y[None,:]+(a+b)[:,None]*p.y[None,:])-1.)
        S=self._safe_exp(eta*a-1.)
        T=self._safe_exp(-eta*b-1.)
        E=self._safe_exp(eta*(u-a+b)-1.)
        q=float(self._safe_exp(np.asarray(eta*u-1.)))
        W=p.mu*p.x
        value=float((x@p.mu+y@p.nu+(a+b)@W+self.delta*u)
                    -(P.sum()+S.sum()+T.sum()+E.sum()+q)/eta)
        py=P@p.y
        gradient=np.r_[p.mu-P.sum(axis=1),p.nu-P.sum(axis=0),
                       W-py-S+E,W-py+T-E,self.delta-E.sum()-q]
        return TangDualEvaluation(value,gradient,P,S,T,E,q)

    def hessian_vector_product(self,z,vec):
        """Analytic negative-semidefinite action on a dual perturbation."""
        ev=self.evaluate(z)
        vx,vy,va,vb,vu=self._unpack(vec)
        eta=self.eta; p=self.problem
        pdir=vx[:,None]+vy[None,:]+(va+vb)[:,None]*p.y[None,:]
        wp=ev.P*pdir
        es=va; et=-vb; ee=-va+vb+vu
        outx=wp.sum(axis=1)
        outy=wp.sum(axis=0)
        outa=(wp*p.y[None,:]).sum(axis=1)+ev.S*es-ev.E*ee
        outb=(wp*p.y[None,:]).sum(axis=1)-ev.T*et+ev.E*ee
        outu=ev.E.sum()*0+np.dot(ev.E,ee)+ev.q*vu
        return -eta*np.r_[outx,outy,outa,outb,outu]
