"""Independent integer Krylov oracle; not the production rational rank engine."""
from fractions import Fraction
from math import gcd,lcm
from .model import require_piecewise_constant


def _primitive(v):
    d=0
    for x in v:d=gcd(d,x)
    return [x//d for x in v] if d>1 else v


def quotient_rank(case,drivers,budget):
    require_piecewise_constant(case, 'independent_linear.quotient_rank')
    n=case['n'];D=sorted(set(drivers));Z=sorted(set(range(n))-set(D))
    if not D or not Z:return len(D)
    # Scale the entire drift by a common positive integer. This preserves
    # the Krylov subspace, including each seed column.
    den=1
    for e in case['snapshots'][0]:
        budget.tick();den=lcm(den,Fraction(e['gain']).denominator)
    zi={v:i for i,v in enumerate(Z)};di={v:i for i,v in enumerate(D)}
    A=[{} for _ in Z];B=[[0]*len(Z) for _ in D]
    for e in case['snapshots'][0]:
        budget.tick();t=e['tail'][0];q=int(Fraction(e['gain'])*den)
        for h in e['head']:
            if h not in zi:continue
            i=zi[h]
            if t in zi:A[i][zi[t]]=A[i].get(zi[t],0)+q
            elif t in di:B[di[t]][i]+=q
    pivots={};queue=[]
    def add(v):
        v=_primitive(v)
        for i,w in sorted(pivots.items()):
            budget.tick()
            if v[i]:
                a,b=w[i],v[i];v=_primitive([a*x-b*y for x,y in zip(v,w)])
        i=next((i for i,x in enumerate(v) if x),None)
        if i is not None:pivots[i]=v;queue.append(v)
    for v in B:
        add(v)
        if len(pivots)==len(Z):return n
    pos=0
    while pos<len(queue):
        budget.tick();v=queue[pos];pos+=1
        add([sum(q*v[j] for j,q in row.items()) for row in A])
        if len(pivots)==len(Z):return n
    return len(D)+len(pivots)
