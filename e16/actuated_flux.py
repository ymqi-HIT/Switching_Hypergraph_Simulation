"""Exact span certificate for polynomial systems with directly assignable tails.

Feedback assigns arbitrary small smooth trajectories to driven coordinates.
If all drift terms into undriven coordinates depend only on driven coordinates,
then undriven terminal states are integrals of the monomial flux vectors.
Disjoint interior bump controls with varying amplitude span every independent
monomial direction (monomials are linearly independent). The driven endpoints
supply |D| further directions. A single qualifying window gives a lower bound
by zero prefix and local flow diffeomorphism suffix. All qualifying windows
provide exact dimension by containment in the sum of flux spaces.
"""
from .model import Budget,dynamic_hash
from .algebra import RationalColumnSpace
import sympy as sp


def certify(c,budget=None):
    budget=budget or Budget();n=c['n'];D=set(c['drivers']);U=sorted(set(range(n))-D);di={v:i for i,v in enumerate(U)}
    total=RationalColumnSpace(len(U),budget);best=0;all_good=True;qualified=[]
    for k,snap in enumerate(c['snapshots']):
        columns={};good=True
        for e in snap:
            budget.tick();hs=set(e['head'])-D
            if not hs:continue
            if not set(e['tail'])<=D:good=False;break
            col=columns.setdefault(tuple(e['tail']),{})
            for v in hs:col[di[v]]=col.get(di[v],sp.Integer(0))+sp.Rational(e['gain'])
        if not good:all_good=False;continue
        qualified.append(k);local=RationalColumnSpace(len(U),budget);local.add_columns(columns.values());best=max(best,local.rank);total.add_columns(columns.values())
    r=len(D)+(total.rank if all_good else best)
    return dict(kind='actuated_flux_span',case_sha256=dynamic_hash(c),rank_lower=r,dimension_exact=all_good or r==n,qualified_windows=qualified)
