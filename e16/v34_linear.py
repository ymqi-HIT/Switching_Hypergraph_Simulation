"""Fixed rational static Kalman rank lower bound modulo a prime.
Unlike modular time-exponential truncation, powers A^j are exact polynomials.
No claim about rational rank when a modular minor vanishes.
"""
import numpy as np
from .model import dynamic_hash,require_piecewise_constant,ResourceLimit
from .proof_extensions import PRIME,residue

def certify(case,budget):
    require_piecewise_constant(case,'static modular Kalman')
    if len(case['snapshots'])!=1 or any(len(e['tail'])!=1 for e in case['snapshots'][0]):raise ValueError('static linear model required')
    n=case['n'];p=PRIME
    if n*p*p>=2**63:raise ResourceLimit('modular matrix arithmetic cap')
    A=np.zeros((n,n),dtype=np.int64)
    for e in case['snapshots'][0]:
        budget.tick()
        for h in e['head']:A[h,e['tail'][0]]=(A[h,e['tail'][0]]+residue(e['gain']))%p
    basis={};front=[]
    def add(col):
        budget.tick();col=col.copy()%p
        for i,b in sorted(basis.items()):
            if col[i]:col=(col-int(col[i])*b)%p
        nz=np.flatnonzero(col)
        if len(nz):
            i=int(nz[0]);v=col*pow(int(col[i]),-1,p)%p;basis[i]=v;front.append(v)
    for d in case['drivers']:
        v=np.zeros(n,dtype=np.int64);v[d]=1;add(v)
    k=0
    while k<len(front) and len(basis)<n:
        budget.tick();add(A@front[k]%p);k+=1
    return dict(kind='static_linear_modular',case_sha256=dynamic_hash(case),rank_lower=len(basis),prime=p,scope='fixed_duration_dimension_lower_bound')
