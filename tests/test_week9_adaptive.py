import numpy as np
import pytest
from mot_finance.week7 import lognormal_barycentric_bins
from mot_finance.week9 import (improved_adaptive_interval,improved_lifted_interval,mass_adapted_fractions)
from mot_finance.week6 import black_scholes_cash_increment_price

@pytest.mark.parametrize('n',[4,8,12])
def test_adaptive_continuous_enclosures(n):
    a=lognormal_barycentric_bins(n,maturity=.5)
    b=lognormal_barycentric_bins(n,maturity=1.)
    base=improved_lifted_interval(a,b,payoff_kind='increment',strike=.04,
                                  fractions=mass_adapted_fractions(n,'1-cut'))
    adaptive=improved_adaptive_interval(a,b,payoff_kind='increment',strike=.04,
                                        max_rounds=4,cuts_per_round=24)
    model=black_scholes_cash_increment_price(1.,.23,.5,1.,.04)
    assert adaptive['lower_outer']+1e-8>=base['lower_outer']
    assert adaptive['upper_outer']<=base['upper_outer']+1e-8
    assert adaptive['lower_outer']<=model+1e-7<=adaptive['upper_outer']+1e-7
    for side in ('lower','upper'):
        obj=adaptive[side]
        assert obj['diagnostic']['eq_residual_inf']<1e-7
        assert obj['diagnostic']['ub_violation_max']<1e-7
        assert obj['duality_gap']>=-1e-7
        assert obj['adaptive_extra_cuts']>=0
        vals=[x['price'] for x in obj['adaptive_history']]
        if side=='lower': assert all(y>=x-1e-8 for x,y in zip(vals,vals[1:]))
        else: assert all(y<=x+1e-8 for x,y in zip(vals,vals[1:]))
