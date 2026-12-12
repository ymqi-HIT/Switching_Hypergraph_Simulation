"""Published native predicates, not switching terminal certificates."""
from itertools import combinations_with_replacement, permutations, product
import random
import sympy as sp
from .model import ResourceLimit, with_drivers
from .algebra import fields, activation, RationalColumnSpace


def dong_rank(f, x, t, B, budget, column_cap, point=None):
    # Dong et al. 2024, Prop. 1. One bracket for EACH input column.
    # Deduplication of identically equal symbolic columns preserves descendants.
    if B.cols==0:return 0
    n=len(x); M=[B[:,j] for j in range(B.cols)]; seen=set(); cols=[]; J=f.jacobian(x)
    for level in range(n):
        fresh=[]
        for m in M:
            budget.tick(); key=tuple(sp.expand(z) for z in m)
            if not any(key) or key in seen: continue
            seen.add(key); fresh.append(sp.Matrix(key)); cols.append(sp.Matrix(key))
            if len(cols)>column_cap: raise ResourceLimit('Dong symbolic column cap')
        if not fresh: break
        C=sp.Matrix.hstack(*cols)
        if point is not None: C=C.subs(point)
        rank=int(C.rank()); budget.tick()
        if rank==n or level==n-1: return rank
        M=[]
        for m in fresh:
            budget.tick(); dm=m.jacobian(x)
            M.append(J*m-dm*f-m.diff(t))
            for j in range(B.cols): M.append(B[:,j].jacobian(x)*m-dm*B[:,j])
            if len(M)>column_cap*(1+B.cols): raise ResourceLimit('Dong frontier cap')
    return int((sp.Matrix.hstack(*cols).subs(point) if point is not None else sp.Matrix.hstack(*cols)).rank()) if cols else 0


def dong_selector(c,budget,seed,cap,checkpoint,point_mode='origin',snapshot_extension=False):
    n=c['n']; rng=random.Random(seed); x,_,fs,t=fields(c,time_dependent=True)
    if len(fs)!=1 and not snapshot_extension: raise ValueError('native Dong requires smooth field, not a snapshot sequence')
    # At interior times only; max/min/sum of local ranks is not terminal rank.
    pts={v:sp.Integer(0 if point_mode=='origin' else 1) for v in x};pts[t]=sp.Integer(1)
    def score(D):
        B=sp.eye(n)[:,D]
        return sum(dong_rank(f,x,t,B,budget,cap,pts) for f in fs)
    return greedy(n,score,n*len(fs),rng,budget,checkpoint)


def greedy(n,score,target,rng,budget,checkpoint):
    D=[]; r=0; history=[]
    checkpoint(dict(drivers=[],native_rank=0,history=[],native_complete=False))
    while r<target and len(D)<n:
        vals=[]
        for v in range(n):
            if v not in D:
                budget.tick(); vals.append((score(sorted(D+[v])),v))
        best=max(a for a,v in vals); v=rng.choice([v for a,v in vals if a==best]);D.append(v);r=best
        history.append(dict(node=v,rank=r,candidates=vals))
        checkpoint(dict(drivers=list(D),native_rank=r,history=list(history),native_complete=r==target))
    return dict(drivers=D,native_rank=r,history=history,native_complete=r==target)


def chen_rank(c,D,budget,cap):
    # Chen et al. 2021 Alg.1: basis of span of all earlier columns and
    # A applied to (k-1)-fold Kronecker powers of that basis. Symmetric
    # input modes permit combinations with replacement (multilinearity).
    if len(c['snapshots'])!=1: raise ValueError('static only')
    es=c['snapshots'][0]; degrees={len(e['tail']) for e in es}
    if len(degrees)>1: raise ValueError('Chen 2021 homogeneous model only')
    n=c['n'];d=next(iter(degrees),1); S=RationalColumnSpace(n,budget)
    S.add(sp.eye(n)[:,D]); visits=0
    from fractions import Fraction as Q
    for _ in range(n-1):
        basis=S.matrix();r=basis.cols
        if r==n or r==0:return r
        for inds in combinations_with_replacement(range(r),d):
            budget.tick();visits+=1
            if visits>cap:raise ResourceLimit('Chen tensor contraction cap')
            out=[sp.Integer(0)]*n
            for e in es:
                # almost-symmetric tensor with coefficient gain/d! for each permutation
                val=sum(sp.prod(basis[v,j] for v,j in zip(e['tail'],p)) for p in permutations(inds))/sp.factorial(d)
                for h in e['head']:out[h]+=sp.Rational(e['gain'])*val
            S.add(sp.Matrix(out))
            if len(S.basis)==n:return n
        if len(S.basis)==r:return r
    return len(S.basis)


def chen_selector(c,budget,seed,cap,checkpoint):
    return greedy(c['n'],lambda D:chen_rank(c,D,budget,cap),c['n'],random.Random(seed),budget,checkpoint)


def mag_selector(c,budget,seed,checkpoint):
    # Pickard et al. 2026 Alg.1: edge-to-head maximum matching, then
    # all-tail WalkReach. On shared-coefficient broadcast model only a heuristic.
    n=c['n']; es=c['snapshots'][0]; rng=random.Random(seed); order=list(range(n));rng.shuffle(order)
    adj={v:[i for i,e in enumerate(es) if v in e['head']] for v in order};matched={}
    def augment(v,seen):
        for i in adj[v]:
            budget.tick()
            if i in seen:continue
            seen.add(i)
            if i not in matched or augment(matched[i],seen):matched[i]=v;return True
        return False
    for v in order:augment(v,set())
    D=[v for v in order if v not in matched.values()]
    while True:
        A=activation(c,D,budget)[-1]; out=dict(drivers=list(D),native_rank=len(A),native_complete=len(A)==n)
        checkpoint(out)
        if len(A)==n:return out
        options=[(len(activation(c,D+[v],budget)[-1]),v) for v in order if v not in A]
        best=max(a for a,v in options);D.append(next(v for a,v in options if a==best))


def published_dong_examples(budget,cap):
    # IEEE L-CSS 2024 Sec V-A: tensor entries (not normalized edge weights),
    # original time-dependent single input B, symbolic state/time rank.
    x=sp.symbols('x0:4');t=sp.Symbol('t', nonzero=True)
    f=[sp.Integer(0)]*4
    for edge,w in [((0,1,3),2*t),((0,2,3),-t)]:
        for h in edge:f[h]+=2*w*sp.prod(x[v] for v in edge if v!=h)
    B=sp.Matrix([0,1/t,t,0]);r1=dong_rank(sp.Matrix(f),x,t,B,budget,cap)
    f=sp.Matrix([2*t**2*x[1]*x[3],0,2*x[1]*x[3]/t,4*t*x[0]*x[2]])
    B=sp.Matrix([2*t,1/t,t,t**2]);r2=dong_rank(f,x,t,B,budget,cap)
    return dict(ranks=[r1,r2],published=[3,4],match=[r1==3,r2==4])


def chen_numeric_rank(c,D,budget,cap,rtol=1e-10):
    """Chen 2021 economy-SVD recursion, symmetric input-mode contraction.
    Numerical native rank (not a terminal certificate). No explicit Kronecker
    matrix: combinations with replacement generate the same span.
    """
    import numpy as np
    from scipy.linalg import svd
    if len(c['snapshots'])!=1:raise ValueError('Chen native static only')
    es=c['snapshots'][0];ds={len(e['tail']) for e in es};n=c['n'];d=next(iter(ds),1)
    if len(ds)>1:raise ValueError('homogeneous tensor required')
    from fractions import Fraction as Q
    from math import factorial
    if not D:return 0
    B=np.eye(n)[:,D];visits=0
    # Batch contraction: vectorize across hyperedge occurrences, not across all tensor entries.
    tails=np.array([e['tail'] for e in es],dtype=int).reshape(-1,d);g=np.array([float(Q(e['gain'])) for e in es]);H=np.zeros((n,len(es)))
    for j,e in enumerate(es):H[e['head'],j]=g[j]
    for _ in range(n-1):
        r=B.shape[1]
        if r==n:return r
        block=[];S=B
        def compress(X):
            budget.tick();U,z,_=svd(X,full_matrices=False,check_finite=True);return U[:,z>rtol*z[0]] if len(z) and z[0]>0 else U[:,:0]
        for inds in combinations_with_replacement(range(r),d):
            budget.tick();visits+=1
            if visits>cap:raise ResourceLimit('Chen contraction cap')
            vals=np.zeros(len(es))
            for perm in permutations(inds):vals+=np.prod(B[tails,np.array(perm)],axis=1)
            block.append(H@(vals/factorial(d)))
            if len(block)>=128:
                S=compress(np.column_stack([S,*block]));block=[]
                if S.shape[1]==n:return n
        if block:S=compress(np.column_stack([S,*block]))
        if S.shape[1]==r:return r
        B=S
    return B.shape[1]


def chen_numeric_selector(c,budget,seed,cap,checkpoint):
    return greedy(c['n'],lambda D:chen_numeric_rank(c,D,budget,cap),c['n'],random.Random(seed),budget,checkpoint)
