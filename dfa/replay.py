"""Rebuild the 24 arms and replay all endpoint and minimum certificates."""
from concurrent.futures import ProcessPoolExecutor
from pulses import make_case
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from sympy import Matrix, isprime

from pilot import P, ROOT, exact_transports, masks, model_hash, prepare, reduce
from e16.certificates import verify as verify_legacy
from e16.model import Budget

def count_passes(windows,n,D):
    active = sum(1<<j for j in D)
    columns = []
    for _,p in windows:
        rules = [(sum(1<<v for v in tail),sum(1<<i for i,v in enumerate(col) if v),col) for tail,col in p.items()]
        while True:
            entrants = 0
            for tail,head,_ in rules:
                if tail & active == tail:
                    entrants |= head
            if entrants & ~active == 0:
                break
            active |= entrants
        columns.extend(col for tail,_,col in rules if tail & active == tail)
    undriven=sorted(set(range(n))-set(D))
    mat=Matrix([list(col) for col in columns]).T[undriven,:] if columns else Matrix.zeros(len(undriven),0)
    return len(D)+mat.rank(),active

def verify_columns(windows,n,receipt,transport):
    D=receipt['drivers'];items=receipt['columns']
    assert D==sorted(set(D)) and all(0<=v<n for v in D)
    assert len(items)==n and len(set(map(tuple,items)))==n
    source={}
    for k,trial,d,v in items:
        assert 0<=k<len(windows) and v in D and (0<d<=22 and 0<=trial<2 or trial==-1 and d==0)
        if not d:
            source[k,trial,d,v]=transport[k][:,v]
    # Alternate computation: integrate the forward derivative, then invert its power series.
    for k,trial in sorted({(k,t) for k,t,d,v in items if d}):
        needed={(d,v) for a,b,d,v in items if (a,b)==(k,trial)}
        depth=max(d for d,_ in needed)
        terms=[(list(t),np.array([reduce(q) for q in row],dtype=np.int64)) for t,row in windows[k][1].items()]
        X=np.zeros((n,depth+1),dtype=np.int64)
        for v in D:
            X[v,1]=1+((v+13)*(trial+37)*7919+1123*v*v*(trial+19))%(P-1)
        forward=[np.eye(n,dtype=np.int64)]
        inverse=[forward[0]]
        J=[]
        for order in range(depth):
            def coefficient(tail):
                series=np.zeros(order+1,dtype=np.int64);series[0]=1
                for v in tail:
                    series=np.convolve(series,X[v,:order+1])[:order+1]%P
                return series[order]
            deriv=np.zeros((n,n),dtype=np.int64)
            rhs=np.zeros(n,dtype=np.int64)
            for tail,gain in terms:
                rhs=(rhs+coefficient(tail)*gain)%P
                for j,v in enumerate(tail):
                    deriv[:,v]=(deriv[:,v]+coefficient(tail[:j]+tail[j+1:])*gain)%P
            J.append(deriv)
            if order:
                X[:,order+1]=rhs*pow(order+1,-1,P)%P
            differential=sum(a@b for a,b in zip(J,forward[::-1]))
            forward.append(differential%P*pow(order+1,-1,P)%P)
            inverse.append(-sum(inverse[i]@forward[order+1-i] for i in range(order+1))%P)
            for d,v in needed:
                if d==order+1:
                    source[k,trial,d,v]=transport[k]@inverse[d][:,v]%P
    # Integer determinant is independent of the proposal's elimination.
    determinant=int(Matrix(np.column_stack([source[tuple(item)] for item in items]).tolist()).det(method='domain-ge'))
    assert determinant % P

def arm(job):
    r,windows,n,nodes=job
    assert model_hash(windows,nodes)==r['model_sha256']
    D0,L0,U0=masks(windows,n)
    assert tuple(r['mandatory'])==D0 and L0<=r['lower']<=r['upper']<=n
    # Any feasible set containing D0, at a size below r.lower, can be enlarged to r.lower-1.
    # At that size all candidate sets are ruled out. The initial incidence bound covers L0-1.
    if L0<r['lower']:
        size=r['lower']-1
        for optional in combinations(U0,size-len(D0)):
            rank,mask=count_passes(windows,n,tuple(sorted(D0+optional)))
            assert rank<n or mask!=(1<<n)-1
    for cert in r['minimum_witnesses']:
        assert len(cert['drivers'])==r['lower']==r['upper']
    if r['minimum_witnesses']:
        T=exact_transports(windows,n)
        for cert in r['minimum_witnesses']:
            verify_columns(windows,n,cert,T)
    else:
        z=r['jet'];assert len(z['drivers'])==r['upper'] and z['certificate']['rank_lower']==n
        verify_legacy(make_case(windows,n,z['drivers']),z['certificate'],Budget(operations=20000000))
    return r['lower']==r['upper']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dfa',type=Path)
    args=parser.parse_args()
    assert __debug__ and isprime(P)
    cert=json.loads((ROOT/'jet_certificates.json').read_text())
    assert hashlib.sha256(args.dfa.read_bytes()).hexdigest()==cert['input_sha256']
    nodes,conditions,*_=prepare(args.dfa)
    assert cert['nodes']==nodes and len(cert['results'])==24
    assert {(r['condition'],r['weight'],r['model']) for r in cert['results']}=={(*k,m) for k,g in conditions.items() for m in g}
    jobs=[(r,conditions[r['condition'],r['weight']][r['model']],len(nodes),nodes) for r in cert['results']]
    with ProcessPoolExecutor(6) as pool:
        successes=list(pool.map(arm,jobs))
    print('24/24 paired-model arms replayed;',sum(successes),'exact minima')
    # Verify the rank loss when replaying a specific average optimum on the chronological model.
    x=json.loads((ROOT/'transfer.json').read_text())
    for r in x:
        windows=conditions['prime',r['weight']]['chronological']
        D=r['drivers']
        rank,mask=count_passes(windows,len(nodes),D)
        assert rank==14 and mask==(1<<len(nodes))-1
        active=set(D)
        for _,p in windows:
            prev=-1
            while prev!=len(active):
                prev=len(active)
                for tail,col in p.items():
                    if active.issuperset(tail):
                        active.update(i for i,q in enumerate(col) if q)
            assert all(sum(a*b for a,b in zip(r['invariant'],col))==0 for tail,col in p.items() if active.issuperset(tail))
        assert all(r['invariant'][i]==0 for i in D)
        average=next(z for z in cert['results'] if (z['condition'],z['weight'],z['model'])==('prime',r['weight'],'average'))
        assert any(c['drivers']==D for c in average['minimum_witnesses'])
        if r['weight']=='unit':
            verify_legacy(make_case(windows,len(nodes),D),r['jet'],Budget(operations=20000000))
            assert r['jet']['rank_lower']==14
    print('Transferred average optimum: dimension at most 14 in both weight modes; exactly 14 with unit gains.')

if __name__=='__main__':
    main()
