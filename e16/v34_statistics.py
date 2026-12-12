"""Exact partial-identification arithmetic; never infer an unobserved optimal family."""
from fractions import Fraction as Q
import math

def propagate_minimum(point,generic):
    lp,up=point;lg,ug=generic
    p=(max(lp,lg),up);g=(lg,min(ug,up))
    if p[0]>p[1] or g[0]>g[1]:raise ValueError('cross-scope minimum contradiction')
    return p,g

def sum_tighten(bounds,L,U):
    """Projection of probability box intersected with L <= sum p <= U."""
    p=[(Q(a),Q(b)) for a,b in bounds];l=sum(a for a,b in p);u=sum(b for a,b in p)
    if any(not 0<=a<=b<=1 for a,b in p) or l>U or u<L:raise ValueError('inconsistent probability mass bounds')
    return [[max(a,Q(L)-u+b),min(b,Q(U)-l+a)] for a,b in p]

def family_bounds(n,f,minimum,default,point_witness=None,parent_upper=None):
    """Use exact family ledger plus existence witnesses only when cardinality is proved."""
    p=[list(map(Q,x)) for x in (f['marginals'] if f else default)];L,U=minimum
    if L==U:
        M=math.comb(n,L)
        if f and f.get('minimum')==L and f.get('count_upper') is not None:M=min(M,f['count_upper'])
        if M<=0:raise ValueError('empty optimal family')
        if f and parent_upper==L:
            for row in f.get('roles',[]):
                for mode,q in row['conditions'].items():
                    if q['status']!='feasible':continue
                    v=row['node']
                    # A feasible witness has <= U nodes. If U is the true optimum, it is optimal.
                    if mode=='include':p[v][0]=max(p[v][0],Q(1,M))
                    if mode=='exclude':p[v][1]=min(p[v][1],1-Q(1,M))
        if point_witness is not None:
            # Point optimal witness is a generic optimum only with equal exact minima.
            D=set(point_witness)
            for v in range(n):
                if v in D:p[v][0]=max(p[v][0],Q(1,M))
                else:p[v][1]=min(p[v][1],1-Q(1,M))
    return sum_tighten(p,L,U)

def linear_extreme(weights,bounds,L,U,maximize=False):
    """Exact linear objective on a box with a total-mass interval.
    Start at lower endpoints; add negative-cost capacity (or positive for max),
    then fill required mass in ascending signed-cost order. No floating LP.
    """
    w=list(map(Q,weights));p=[(Q(a),Q(b)) for a,b in bounds]
    if maximize:w=[-x for x in w]
    L,U=Q(L),Q(U);mass=sum(a for a,b in p);capacity=sum(b for a,b in p)
    if mass>U or capacity<L:raise ValueError('infeasible mass constraint')
    value=sum(q*a for q,(a,b) in zip(w,p))
    for i in sorted(range(len(w)),key=lambda i:w[i]):
        a,b=p[i];q=w[i];need=max(Q(0),L-mass)
        step=min(b-a,U-mass) if q<0 else min(b-a,need)
        value+=step*q;mass+=step
    if mass<L:raise AssertionError('mass allocation incomplete')
    return -value if maximize else value

def objective_interval(weights,bounds,L,U):
    return (linear_extreme(weights,bounds,L,U),linear_extreme(weights,bounds,L,U,True))
