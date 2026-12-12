"""Fixed-time linear reachable-space recursion; interval branch proves lower rank only.
No pulse discretization is required: each dwell's exact Kalman space is reachable.
"""
from fractions import Fraction as Q
import numpy as np
import sympy as sp
from .model import Budget, dynamic_hash
from .algebra import RationalColumnSpace
from .verified_interval import Iv, expm_and_int_iv


def certify(case,budget=None):
    budget=budget or Budget();n=case['n'];D=case['drivers']
    if any(len(e['tail'])!=1 for s in case['snapshots'] for e in s):raise ValueError('linear only')
    from .certificates import reference_matrices,select_minor
    mats=reference_matrices(case); R=sp.zeros(n,0); box=None
    for A0,t in zip(mats,case['durations']):
        budget.tick(); A=sp.SparseMatrix(n,n,{(i,j):sp.Rational(str(x)) for i,row in enumerate(A0) for j,x in enumerate(row) if x})
        K=RationalColumnSpace(n,budget);front=sp.eye(n)[:,D]; K.add(front);old=set()
        while K.rank<n:
            budget.tick(); new=[(i,c) for i,c in K.basis.items() if i not in old]
            if not new:break
            old=set(K.basis); F=sp.SparseMatrix(n,len(new),{(i,j):x for j,(_,col) in enumerate(new) for i,x in col.items()});K.add(A*F)
        B=K.matrix()
        if K.rank==n:return dict(kind='switching_linear_space',case_sha256=dynamic_hash(case),rank_lower=n,dimension_exact=True)
        # Acyclic support implies nilpotency. Use exact exponential action only
        # on the existing basis; no n-by-n exponential or pulse Jacobian.
        from .exact_endpoint import snapshot_order,UnsupportedSnapshot
        from .design import make_edge
        try:
            snapshot_order([make_edge([j],[i],f'a{i}_{j}',str(x)) for (i,j),x in A.todok().items()],n);dag=True
        except UnsupportedSnapshot:dag=False
        if box is None and (dag or R.cols==0):
            E=R;term=R
            if R.cols:
                for j in range(1,n):
                    budget.tick();term=(A*term)*sp.Rational(str(Q(t)/j))
                    if not any(term):break
                    E=E+term
            S=RationalColumnSpace(n,budget);S.add(E);S.add(B);R=S.matrix()
            if S.rank==n:return dict(kind='switching_linear_space',case_sha256=dynamic_hash(case),rank_lower=n,dimension_exact=True)
        else:
            if box is None:box=Iv.of(np.asarray([[Q(str(x)) for x in row] for row in R.tolist()],dtype=object).reshape(n,R.cols)) if R.cols else Iv.of(np.zeros((n,0)))
            E,_=expm_and_int_iv(np.asarray(A0,dtype=object),Q(t),budget=budget)
            P=E.mul(box);V=Iv.of(np.asarray([[Q(str(x)) for x in row] for row in B.tolist()],dtype=object).reshape(n,B.cols)) if B.cols else Iv.of(np.zeros((n,0)))
            W=Iv(np.hstack((P.lo,V.lo)),np.hstack((P.hi,V.hi)))
            minor=select_minor(W.lo,W.hi,budget);r=minor['rank_lower']
            if r==n:return dict(kind='switching_linear_space',case_sha256=dynamic_hash(case),rank_lower=n,dimension_exact=True)
            # Retain selected original columns, never a numerical orthogonal basis.
            cols=minor.get('columns',[]);box=Iv(W.lo[:,cols],W.hi[:,cols]);R=None
    return dict(kind='switching_linear_space',case_sha256=dynamic_hash(case),rank_lower=R.cols if box is None else box.lo.shape[1],dimension_exact=box is None)
