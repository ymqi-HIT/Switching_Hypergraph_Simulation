"""Fast mixed-order zero-reference lower certificate, with coordinate pivots.
At x=0, all degree>=2 derivatives vanish. Linear controllability of the
true single-tail Jacobian is therefore an endpoint variational lower bound.
It is not an upper bound on nonlinear rank. No time-exponential truncation.
"""
from .model import validate,dynamic_hash,require_piecewise_constant
from .v33_linear import modular

def certify(case,budget):
    require_piecewise_constant(case,'mixed zero linearization')
    if not any(len(e['tail'])==1 for s in case['snapshots'] for e in s):return None
    a=validate(dict(case,snapshots=[[e for e in s if len(e['tail'])==1] for s in case['snapshots']]))
    z=modular(a,budget)
    if z is None:return None
    return dict(kind='mixed_zero_linear_modular',case_sha256=dynamic_hash(case),rank_lower=z['rank_lower'],pivot_rows=z['pivot_rows'],scope='fixed_duration_dimension_lower_bound',linear_certificate=z)
