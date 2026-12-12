"""Numerical block reachability greedy proposal. Original exact replay decides rank."""
import numpy as np
from scipy.linalg import expm,orth
from fractions import Fraction as Q
from .model import ResourceLimit

def propose(c,must,budget):
    n=c['n'];mats=[];trans=[]
    for s,t in zip(c['snapshots'],c['durations']):
        budget.tick();A=np.zeros((n,n))
        for e in s:
            for h in e['head']:A[h,e['tail'][0]]+=float(Q(e['gain']))
        mats.append(A);trans.append(expm(A*float(Q(t))))
    P=np.eye(n);blocks=[[] for _ in range(n)]
    for A,E in reversed(list(zip(mats,trans))):
        budget.tick();Z=np.eye(n);arr=[]
        for _ in range(n):
            budget.tick();arr.append(P@Z);Z=A@Z;scale=np.max(np.abs(Z),axis=0);Z/=np.where(scale>0,scale,1)[None,:]
            if not np.any(Z):break
        for v in range(n):blocks[v].append(np.column_stack([a[:,v] for a in arr]))
        P=P@E
    Bs=[orth(np.hstack(b),rcond=1e-10) for b in blocks];D=set(must)
    R=orth(np.hstack([Bs[v] for v in sorted(D)]),rcond=1e-10) if D else np.zeros((n,0))
    while R.shape[1]<n and len(D)<n:
        budget.tick();best=None
        for v in sorted(set(range(n))-D):
            budget.tick();B=Bs[v];Z=B-R@(R.T@B);Z=Z-R@(R.T@Z);s=np.linalg.svd(Z,compute_uv=False);gain=int(np.count_nonzero(s>1e-8));score=(gain,float(s[:gain].sum()),-v)
            if best is None or score>best[0]:best=(score,v)
        if best is None:break
        v=best[1];D.add(v);R=orth(np.hstack([R,Bs[v]]),rcond=1e-10)
    return sorted(D)


def modular(case,budget):
    """Feedback DAG fixed-time reachability over GF(p), a lower bound only.
    A finite nilpotent exponential is exact; no truncation of cyclic exponentials.
    Modular basis columns are combinations of rational reachable directions.
    """
    from .v33_feedback import reduced,acyclic
    from .proof_extensions import PRIME,residue
    from .model import dynamic_hash
    if any(len(e['tail'])!=1 for snap in case['snapshots'] for e in snap):raise ValueError('linear certificate requires linear drift')
    if not acyclic(case):return None
    c=reduced(case);n=c['n'];p=PRIME;D=c['drivers'];R=np.zeros((n,0),dtype=np.int64)
    if n>=p or n*p*p>=2**63:raise ResourceLimit('modular dot bound')
    def basis(M):
        M=M.copy()%p;rows=[];j=0
        for i in range(n):
            budget.tick()
            if j==M.shape[1]:break
            v=np.flatnonzero(M[i,j:])
            if not len(v):continue
            k=j+int(v[0]);M[:,[j,k]]=M[:,[k,j]];M[:,j]=M[:,j]*pow(int(M[i,j]),-1,p)%p
            M[:,j+1:]=(M[:,j+1:]-M[:,j,None]*M[i,j+1:][None,:])%p
            rows.append(i);j+=1
        return M[:,:j],rows
    for s,t in zip(c['snapshots'],c['durations']):
        budget.tick();A=np.zeros((n,n),dtype=np.int64)
        for e in s:
            for h in e['head']:A[h,e['tail'][0]]=(A[h,e['tail'][0]]+residue(e['gain']))%p
        K=np.eye(n,dtype=np.int64)[:,D];K,_=basis(K)
        while K.shape[1]<n:
            budget.tick();r=K.shape[1];K,_=basis(np.hstack([K,A@K%p]));
            if K.shape[1]==r:break
        E=R.copy();term=R.copy();dt=residue(t)
        for j in range(1,n):
            budget.tick();term=(A@term%p)*(dt*pow(j,-1,p)%p)%p
            if not np.any(term):break
            E=(E+term)%p
        R,rows=basis(np.hstack([E,K]))
        if R.shape[1]==n:break
    return dict(kind='feedback_linear_modular',case_sha256=dynamic_hash(case),rank_lower=R.shape[1],pivot_rows=rows,scope='fixed_duration_dimension_lower_bound')
