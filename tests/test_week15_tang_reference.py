import numpy as np
import pytest
from mot_finance.core import make_trinomial_example, make_strictly_feasible_example, solve_exact_bound, DiscreteMOT
from mot_finance.tang_reference import TangRelaxedEntropyDual, solve_relaxed_mot_lp
from mot_finance.week7 import solve_relaxed_bound
from mot_finance.week10 import rational_projection_counterexample


def test_tang_relaxed_matches_exact_at_zero():
    problem=make_trinomial_example()
    for side in ['lower','upper']:
        relaxed=solve_relaxed_mot_lp(problem,side=side,delta=0.)
        exact=solve_exact_bound(problem,side=side)
        assert abs(relaxed.price-exact['price']) < 1e-9
        assert relaxed.martingale_l1 < 1e-8


def test_relaxed_prices_monotonic_in_budget():
    p=make_strictly_feasible_example()
    levels=[0.,.005,.03,.1]
    lows=[solve_relaxed_mot_lp(p,side='lower',delta=d).price for d in levels]
    ups=[solve_relaxed_mot_lp(p,side='upper',delta=d).price for d in levels]
    assert np.all(np.diff(lows)<=1e-8)
    assert np.all(np.diff(ups)>=-1e-8)
    assert all(l<=u+1e-8 for l,u in zip(lows,ups))


def test_independent_relaxed_matrices_match_existing_week7():
    p=make_trinomial_example()
    for d in [0.0,0.01,0.1]:
        for side in ['lower','upper']:
            ours=solve_relaxed_mot_lp(p,side=side,delta=d)
            earlier=solve_relaxed_bound(p,delta=d,side=side)
            assert ours.price==pytest.approx(earlier['price'],abs=5e-9)


def test_convex_order_broken_discrete_marginals_relaxed_witness():
    c=rational_projection_counterexample()
    p=DiscreteMOT(np.array(list(map(float,c['x']))),np.array(list(map(float,c['y']))),
                  np.array(list(map(float,c['mu']))),np.array(list(map(float,c['nu']))),
                  np.array([[float(z) for z in row] for row in c['payoff']]))
    lp=solve_relaxed_mot_lp(p,side='lower',delta=.5)
    assert lp.martingale_l1 <=.5+1e-8
    assert lp.budget_excess <=1e-8
    # The exact infeasibility was already established by an exact rational
    # convex-order witness in Week 10; do not rely on a float LP to assert it.
    assert float(c['delta']) ==.5


@pytest.mark.parametrize("problem_factory", [make_trinomial_example, make_strictly_feasible_example])
def test_tang_dual_gradient_and_hessian_action(problem_factory):
    p=problem_factory()
    d=TangRelaxedEntropyDual(p,delta=.07,eta=5.)
    z=np.linspace(-.03,.03,d.dimension)
    v=np.linspace(.09,-.08,d.dimension)
    ev=d.evaluate(z)
    h=1e-6
    fd=np.empty(d.dimension)
    for k in range(d.dimension):
        direction=np.zeros(d.dimension); direction[k]=1
        fd[k]=(d.evaluate(z+h*direction).value-d.evaluate(z-h*direction).value)/(2*h)
    assert np.max(np.abs(ev.gradient-fd))<2e-8
    fd_h=(d.evaluate(z+h*v).gradient-d.evaluate(z-h*v).gradient)/(2*h)
    hv=d.hessian_vector_product(z,v)
    assert np.max(np.abs(hv-fd_h))<2e-7
    assert np.dot(v,hv)<=1e-9
    # f is concave, unlike the convex negative dual used in our row-normalised code.


def test_reference_distinguishes_delta_and_inverse_entropy():
    p=make_trinomial_example()
    with pytest.raises(ValueError): TangRelaxedEntropyDual(p,delta=0,eta=10)
    with pytest.raises(ValueError): TangRelaxedEntropyDual(p,delta=.2,eta=0)
