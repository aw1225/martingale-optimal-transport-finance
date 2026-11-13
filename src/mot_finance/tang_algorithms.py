"""Week 16: independently implemented Tang et al. (2025 arXiv v1) algorithms.

This is a research reproduction of Algorithm 1's alternating y-column scaling
and g=(x,A,B,u) arrowhead Newton block. An *experimental* sparse full-Newton
stage follows the sparsification prescription of Algorithm 2 but is not an
exact reproduction of its authors' implementation or complexity guarantees.

Both work on the *relaxed martingale + slack-entropy* dual from Equation (8).
The exact-martingale conditional-covariance Newton method elsewhere in this
repository solves a different objective and must not be speed-compared blindly.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, eye as sparse_eye
from scipy.sparse.linalg import spsolve
from .tang_reference import TangRelaxedEntropyDual


@dataclass
class IterativeResult:
    z: np.ndarray
    dual_value: float
    primal_entropy_value: float
    coupling: np.ndarray
    row_residual_inf: float
    column_residual_inf: float
    drift_l1: float
    drift_budget_excess: float
    stationary_inf: float
    primal_eq_inf: float
    algorithm: str
    iterations: int
    inner_newton_steps: int
    outer_iterations: int
    elapsed_seconds: float
    status: str
    trace: list


def _diagnostics(dual: TangRelaxedEntropyDual, z, algorithm, iters, steps,
                 elapsed, status, trace):
    ev=dual.evaluate(z)
    p=ev.P
    mu,nu=dual.problem.mu,dual.problem.nu
    Y,X=dual.problem.y,dual.problem.x
    drift=(p*Y[None,:]).sum(axis=1)-mu*X
    # Extended primal equalities from the paper's slack representation.
    source=ev.S-(mu*X-(p*Y[None,:]).sum(axis=1)+ev.E)
    target=ev.T-((p*Y[None,:]).sum(axis=1)-mu*X+ev.E)
    slack=ev.E.sum()+ev.q-dual.delta
    entropy=lambda a: float(np.sum(a*np.log(a))) if np.all(a>0) else float(np.sum(np.where(a>0,a*np.log(np.maximum(a,1e-300)),0)))
    obj=float(np.sum(dual.problem.payoff*p)+
              (entropy(p)+entropy(ev.S)+entropy(ev.T)+entropy(ev.E)+entropy(np.asarray([ev.q])))/dual.eta)
    return IterativeResult(z.copy(),ev.value,obj,p.copy(),
        float(np.max(np.abs(p.sum(axis=1)-mu))),
        float(np.max(np.abs(p.sum(axis=0)-nu))),
        float(np.sum(np.abs(drift))),
        float(max(0.,np.sum(np.abs(drift))-dual.delta)),
        float(np.max(np.abs(ev.gradient))),
        float(max(np.max(np.abs(source)),np.max(np.abs(target)),abs(slack))),
        algorithm,iters,steps,iters,elapsed,status,trace)


def _newton_arrow_direction(dual:TangRelaxedEntropyDual, z, ridge=1e-9):
    """Solve the fixed-y positive Hessian (arrowhead) analytically by Schur.

    One 3x3 local block per source row, coupled only through global u.
    This avoids dense Hessian assembly and corresponds to the sparse g update
    justified by the paper's exact block sparsity calculation.
    """
    ev=dual.evaluate(z)
    m,n=dual.m,dual.n
    mu=ev.P.sum(axis=1)
    p1=ev.P@dual.problem.y
    p2=ev.P@(dual.problem.y**2)
    A=np.zeros((m,3,3),dtype=float)
    A[:,0,0]=mu
    A[:,0,1]=A[:,1,0]=p1
    A[:,0,2]=A[:,2,0]=p1
    A[:,1,1]=p2+ev.S+ev.E
    A[:,2,2]=p2+ev.T+ev.E
    A[:,1,2]=A[:,2,1]=p2-ev.E
    idx=np.arange(3)
    A[:,idx,idx]+=ridge
    c=np.zeros((m,3))
    c[:,1]=-ev.E
    c[:,2]=ev.E
    gx=ev.gradient[:m]
    ga=ev.gradient[m+n:2*m+n]
    gb=ev.gradient[2*m+n:3*m+n]
    rhs=np.stack((gx,ga,gb),axis=1)/dual.eta
    rhs_u=ev.gradient[-1]/dual.eta
    try:
        sol=np.linalg.solve(A,np.stack([rhs,c],axis=-1))
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError('local arrowhead Newton block singular') from exc
    ai_b,ai_c=sol[:,:,0],sol[:,:,1]
    schur=float(np.sum(ev.E)+ev.q+ridge-np.sum(c*ai_c))
    if schur<=1e-16 or not np.isfinite(schur):
        raise ArithmeticError('arrowhead Schur complement not positive')
    du=float((rhs_u-np.sum(c*ai_b))/schur)
    rows=ai_b-ai_c*du
    step=np.zeros(dual.dimension)
    step[:m]=rows[:,0]
    step[m+n:2*m+n]=rows[:,1]
    step[2*m+n:3*m+n]=rows[:,2]
    step[-1]=du
    slope=float(ev.gradient@step)
    if not np.isfinite(slope) or slope<=0:raise ArithmeticError('not a Newton ascent direction')
    return step,slope


def _armijo(dual,z,step,slope,base,*,alpha0=1.,shrink=.5,max_backtracks=32):
    for backtrack in range(max_backtracks):
        alpha=alpha0*shrink**backtrack
        znew=z+alpha*step
        try: new=dual.evaluate(znew)
        except (FloatingPointError,OverflowError,ValueError):continue
        if np.isfinite(new.value) and new.value>=base+1e-4*alpha*slope-1e-12:
            return znew,alpha,backtrack
    return None,0.,max_backtracks


def _column_scale(dual,z):
    ev=dual.evaluate(z)
    mass=ev.P.sum(axis=0)
    if not np.all(mass>0):raise ArithmeticError('zero column in Sinkhorn scaling')
    z1=z.copy()
    z1[dual.m:dual.m+dual.n]+=(np.log(dual.problem.nu)-np.log(mass))/dual.eta
    return z1


def solve_tang_alternating(dual:TangRelaxedEntropyDual,*,z0=None,
         max_outer=150,inner_steps=3,grad_tol=5e-7,phys_tol=2e-7,
         max_seconds=None,trace_every=1):
    """Alternating y scaling + sparse fixed-y Newton (Tang et al. Alg. 1).

    Returns status explicitly. Do not infer numerical accuracy merely from
    iteration count, objective change, or a solver-reported 'success'.
    """
    z=np.zeros(dual.dimension) if z0 is None else np.asarray(z0,float).copy()
    if z.shape!=(dual.dimension,):raise ValueError('bad warm start size')
    st=perf_counter();trace=[];total_steps=0;status='maximum_iterations';outer=0
    for outer in range(1,max_outer+1):
        if max_seconds is not None and perf_counter()-st>max_seconds:
            status='time_limit';break
        try:z=_column_scale(dual,z)
        except (FloatingPointError,ArithmeticError):
            status='column_scaling_failed';break
        # A small number of Newton steps for the row-local block per Alg. 1.
        failed=False
        for _ in range(inner_steps):
            base=dual.evaluate(z)
            gg=np.r_[base.gradient[:dual.m],base.gradient[dual.m+dual.n:]]
            if float(np.max(np.abs(gg)))<grad_tol*0.05:break
            chosen=None
            for ridge in (1e-10,1e-8,1e-6,1e-4,1e-2,1.):
                try:
                    step,slope=_newton_arrow_direction(dual,z,ridge)
                    trial,alpha,_=_armijo(dual,z,step,slope,base.value)
                    if trial is not None:
                        chosen=trial;break
                except (ArithmeticError,FloatingPointError,np.linalg.LinAlgError):pass
            if chosen is None:
                failed=True;break
            z=chosen;total_steps+=1
        ev=dual.evaluate(z)
        g=float(np.max(np.abs(ev.gradient)))
        if outer%trace_every==0 or outer==1:
            trace.append({'outer':outer,'dual':ev.value,'gradient_inf':g,
                'column_inf':float(np.max(np.abs(ev.P.sum(axis=0)-dual.problem.nu))),
                'row_inf':float(np.max(np.abs(ev.P.sum(axis=1)-dual.problem.mu)))})
        if g<=grad_tol and float(np.max(np.abs(ev.P.sum(axis=0)-dual.problem.nu)))<=phys_tol and float(np.max(np.abs(ev.P.sum(axis=1)-dual.problem.mu)))<=phys_tol:
            status='converged';break
        if failed:
            # A block may stagnate near machine precision even when g_y
            # remains nonzero: report explicitly instead of claiming success.
            status='newton_block_stalled';break
    return _diagnostics(dual,z,'Tang Algorithm 1 (alternating)',outer,total_steps,
                        perf_counter()-st,status,trace)


def _sparse_hessian(dual,z,rho):
    """Positive -Hessian with full diagonal blocks and sparse cross y-g blocks.

    Selection follows the paper: retain the largest ceil(rho*m*n) entries
    of P for cross blocks; keep all exact row and column Hessian diagonals.
    """
    ev=dual.evaluate(z)
    m,n=dual.m,dual.n
    P=ev.P;eta=dual.eta
    k=max(1,min(m*n,int(np.ceil(rho*m*n))))
    flat=P.ravel()
    chosen=np.arange(m*n) if k==m*n else np.argpartition(flat,-k)[-k:]
    ii=chosen//n;jj=chosen%n
    r=[];c=[];val=[]
    def add(i,j,x):
        if x:
            r.append(int(i));c.append(int(j));val.append(float(x)*eta)
            if i!=j:
                r.append(int(j));c.append(int(i));val.append(float(x)*eta)
    ox=0;oy=m;oa=m+n;ob=2*m+n;ou=3*m+n
    pr=P.sum(axis=1);p1=P@dual.problem.y;p2=P@(dual.problem.y**2)
    for i in range(m):
        add(ox+i,ox+i,pr[i])
        add(ox+i,oa+i,p1[i]);add(ox+i,ob+i,p1[i])
        add(oa+i,oa+i,p2[i]+ev.S[i]+ev.E[i])
        add(ob+i,ob+i,p2[i]+ev.T[i]+ev.E[i])
        add(oa+i,ob+i,p2[i]-ev.E[i])
        add(oa+i,ou,-ev.E[i]);add(ob+i,ou,ev.E[i])
    for j in range(n):add(oy+j,oy+j,P[:,j].sum())
    add(ou,ou,ev.E.sum()+ev.q)
    for i,j in zip(ii,jj):
        add(oy+j,ox+i,P[i,j]);add(oy+j,oa+i,P[i,j]*dual.problem.y[j]);
        add(oy+j,ob+i,P[i,j]*dual.problem.y[j])
    H=coo_matrix((val,(r,c)),shape=(dual.dimension,dual.dimension)).tocsr()
    return H,k


def solve_tang_sparse_newton(dual:TangRelaxedEntropyDual,*,z0,
        rho=.15,max_steps=25,grad_tol=5e-7,phys_tol=2e-7):
    """Experimental full sparse-Newton refinement (Algorithm 2 structure).

    Does not claim authors' source-code equivalence; uses damped sparse solves
    and an independently checked line search. Status is explicit.
    """
    if not 0<rho<=1:raise ValueError('rho must be in (0,1]')
    z=np.asarray(z0,float).copy()
    st=perf_counter();status='maximum_iterations';trace=[];total=0
    for k in range(max_steps+1):
        ev=dual.evaluate(z)
        g=np.max(np.abs(ev.gradient))
        trace.append({'step':k,'dual':ev.value,'gradient_inf':float(g)})
        if g<=grad_tol and np.max(np.abs(ev.P.sum(axis=1)-dual.problem.mu))<=phys_tol and np.max(np.abs(ev.P.sum(axis=0)-dual.problem.nu))<=phys_tol:
            status='converged';break
        if k==max_steps:break
        H,keep=_sparse_hessian(dual,z,rho)
        if H.nnz==0:
            status='singular_hessian';break
        chosen=None
        for ridge in (1e-9,1e-7,1e-5,1e-3,1e-1,1.):
            try:
                step=spsolve(H+sparse_eye(dual.dimension,format='csr')*(ridge*dual.eta),ev.gradient)
                slope=float(ev.gradient@step)
                if not np.all(np.isfinite(step)) or slope<=1e-16:continue
                trial,alpha,bt=_armijo(dual,z,step,slope,ev.value)
                if trial is not None:
                    chosen=trial;break
            except (ArithmeticError,FloatingPointError,ValueError):pass
        if chosen is None:
            status='sparse_step_stalled';break
        z=chosen;total+=1
    res=_diagnostics(dual,z,f'Tang SNS-inspired sparse Newton (rho={rho})',k,total,
                     perf_counter()-st,status,trace)
    return res
