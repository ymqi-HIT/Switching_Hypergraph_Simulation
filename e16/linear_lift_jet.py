"""Certified fixed-time amplitude coefficients for cyclic linear parts.

Since f(0)=0, x(epsilon,w) is analytic around zero input at any fixed
finite positive time vector. The coefficient of epsilon^d in a state
monomial of weight > d is exactly zero. The remaining finite coefficient
system is LINEAR, including the pulse derivatives, even for nonlinear
cyclic dynamics. This is an exact jet, not a truncated ODE approximation.
Each sparse matrix exponential action is enclosed by a Taylor polynomial
plus an exact rational norm remainder. A nonzero determinant coefficient
certifies a full terminal Jacobian at some sufficiently small amplitude.
"""
from fractions import Fraction as Q
from collections import defaultdict,Counter
from itertools import combinations_with_replacement, permutations, product
import math
import numpy as np
from scipy.sparse import csr_matrix
from .model import Budget,ResourceLimit,dynamic_hash,require_piecewise_constant
from .verified_interval import Iv,scalar_bounds,check_binary64,_finite
from .nonlinear import Box


def weights(case,order):
    n=case['n'];w=[order+1]*n
    for v in case['drivers']:w[v]=1
    edges=[e for s in case['snapshots'] for e in s];changed=True
    while changed:
        changed=False
        for e in edges:
            z=sum(w[v] for v in e['tail'])
            for h in e['head']:
                if z<w[h]:w[h]=z;changed=True
    return w


def adapted_rows(case,w,budget,adapt_depth=2):
    """Common linear-invariant spans containing amplitude coefficients 1–3.

    The quadratic contribution at order three uses W1 × W2. Cubic drift
    uses W1 × W1 × W1. Each slot is symmetrized over the tail coordinates.
    Annihilators are therefore exact zeros below their recorded order.
    """
    import sympy as sp
    n=case['n'];D=case['drivers'];As=[]
    for snap in case['snapshots']:
        A=sp.zeros(n)
        for e in snap:
            if len(e['tail'])==1:
                for h in e['head']:A[h,e['tail'][0]]+=sp.Rational(e['gain'])
        As.append(A)
    def close(cols):
        C=sp.Matrix.hstack(*cols) if cols else sp.zeros(n,0)
        while True:
            budget.tick();basis=C.columnspace();B=sp.Matrix.hstack(*basis) if basis else sp.zeros(n,0)
            if B.cols==n:return B
            C=sp.Matrix.hstack(B,*(A*B for A in As))
            if C.rank()==B.cols:return B
    def polarized(edges, bases, columns):
        directions = tuple(zip(bases, columns))
        assignments = set(permutations(range(len(directions))))
        # Repeated slots contribute the same product. Dividing out their
        # multiplicity is unnecessary for a span, so retain all assignments.
        result = sp.zeros(n, 1)
        for edge in edges:
            budget.tick()
            coefficient = sum(math.prod(
                directions[j][0][v, directions[j][1]]
                for v, j in zip(edge['tail'], ordering)
            ) for ordering in assignments)
            if coefficient:
                for h in edge['head']:
                    result[h] += sp.Rational(edge['gain']) * coefficient
        return result

    B = close([sp.eye(n)[:, i] for i in D])
    W = [B]
    for degree in range(2, adapt_depth + 1):
        prior = W[-1]
        if prior.cols == n:
            break
        terms = [prior[:, i] for i in range(prior.cols)]
        for snap in case['snapshots']:
            quadratics = [e for e in snap if len(e['tail']) == 2]
            cubics = [e for e in snap if len(e['tail']) == 3]
            if quadratics:
                pairs = (combinations_with_replacement(range(B.cols), 2) if degree == 2
                         else product(range(B.cols), range(prior.cols)))
                for columns in pairs:
                    budget.tick()
                    term = polarized(quadratics, (B, prior), columns)
                    if any(term):
                        terms.append(term)
            if degree == 3 and cubics:
                for columns in combinations_with_replacement(range(B.cols), 3):
                    budget.tick()
                    term = polarized(cubics, (B, B, B), columns)
                    if any(term):
                        terms.append(term)
        W.append(close(terms))
    rows=[];orders=[]
    def add(v,degree):
        budget.tick();r=v.T if v.cols==1 else v
        if rows and sp.Matrix.vstack(*rows,r).rank()==len(rows):return
        if not rows and not any(r):return
        rows.append(r);orders.append(max(degree,min(w[i] for i in range(n) if r[i])))
    # Start with exact nodewise high-order directions, then extend by
    # common annihilators in descending order of guaranteed vanishing.
    for i in sorted(range(n),key=lambda i:-w[i]):
        if w[i]>1:add(sp.eye(n)[:,i],w[i])
    for d,V in reversed(list(enumerate(W,1))):
        for v in V.T.nullspace():add(v,d+1)
    for i in range(n):add(sp.eye(n)[:,i],1)
    if len(rows)!=n:raise AssertionError('adapted row basis not invertible')
    return [[Q(str(v)) for v in row] for row in rows],orders


class SparseInterval:
    """Same midpoint-radius dot-product bound as verified_interval.Iv.mul.
    Use full inner dimension in gamma_k (conservative for CSR); exact zero
    entries are omitted. Every nonzero rational entry is outward enclosed.
    """
    def __init__(self,M,entries):
        rows=[];cols=[];center=[];rad=[];self.norm=[Q(0)]*M
        for (i,j),x in entries.items():
            if not x:continue
            l,h=scalar_bounds(x);c=l/2+h/2;r=float(np.nextafter(max(c-l,h-c),np.inf))
            rows.append(i);cols.append(j);center.append(c);rad.append(r);self.norm[i]+=abs(x)
        _finite(center);_finite(rad)
        self.A=csr_matrix((center,(rows,cols)),shape=(M,M));self.R=csr_matrix((rad,(rows,cols)),shape=(M,M));self.absA=abs(self.A);self.M=M
    def mul(self,z):
        up=lambda x:_finite(np.nextafter(x,np.inf))
        bc=_finite(z.lo/2+z.hi/2);br=up(np.maximum(bc-z.lo,z.hi-bc));k=self.M;u=2.0**-53;eta=2.0**-1074
        ku=(k+2)*u
        if ku>=.5:raise ResourceLimit('sparse interval dimension cap')
        g=float(np.nextafter(ku/(1-ku),np.inf));fac=float(np.nextafter(1/(1-g),np.inf));under=float(np.nextafter(3*k*eta,np.inf))
        b_abs=np.abs(bc);rad1=up(up(g*b_abs)+br);bt=up(b_abs+br)
        cc=_finite(self.A@bc);r1=_finite(self.absA@rad1);r2=_finite(self.R@bt);rad=up(fac*up(up(r1+r2)+under))
        return Iv(_finite(np.nextafter(cc-rad,-np.inf)),up(cc+rad))


def coefficients(case,witness,order,budget=None,max_monomials=1800,taylor_order=24,max_steps=1024,adapt_depth=2):
    require_piecewise_constant(case,'fixed_linear_lift_jet');check_binary64();budget=budget or Budget()
    if type(order) is not int or not 1<=order<=10 or type(max_monomials) is not int or not 1<=max_monomials<=6000 or type(taylor_order) is not int or not 16<=taylor_order<=40 or type(max_steps) is not int or not 1<=max_steps<=8192 or type(adapt_depth) is not int or adapt_depth not in (2,3):raise ValueError('invalid lift limits')
    n=case['n'];D=case['drivers'];m=len(D);q=sum(map(len,witness))*m
    if len(witness)!=len(case['snapshots']):raise ValueError('window mismatch')
    w=weights(case,order)
    if max(w)>order:raise ResourceLimit('amplitude order insufficient for activation')
    mon=[]
    def gen(prefix,first,mass):
        for v in range(first,n):
            weight=mass+w[v]
            if weight>order:continue
            budget.tick();t=prefix+(v,);mon.append((t,weight))
            if len(mon)>max_monomials:raise ResourceLimit('lift monomial cap')
            gen(t,v,weight)
    gen((),0,0);basis=[(0,())]
    for d in range(1,order+1):
        basis.extend((d,t) for t,k in mon if k<=d)
        if len(basis)>max_monomials:raise ResourceLimit('lift coefficient cap')
    ix={v:i for i,v in enumerate(basis)};M=len(basis);z0=np.zeros((M,q+1));z0[0,0]=1;Z=Iv(z0,z0.copy());seg=steps=0
    for snap,t,window in zip(case['snapshots'],case['durations'],witness):
        if not window or sum((Q(s['length']) for s in window),Q(0))!=Q(t):raise ValueError('duration mismatch')
        incoming=[[] for _ in range(n)]
        for e in snap:
            for h in e['head']:incoming[h].append((tuple(e['tail']),Q(e['gain'])))
        drift=defaultdict(Q);inputs=[defaultdict(Q) for _ in D];di={v:j for j,v in enumerate(D)}
        for i,(d,monomial) in enumerate(basis[1:],1):
            budget.tick()
            for v,multiplicity in Counter(monomial).items():
                rem=list(monomial);rem.remove(v)
                for tail,g in incoming[v]:
                    j=ix.get((d,tuple(sorted(rem+list(tail)))))
                    if j is not None:drift[i,j]+=multiplicity*g
                if v in di:
                    j=ix.get((d-1,tuple(rem)))
                    if j is not None:inputs[di[v]][i,j]+=multiplicity
        Bs=[SparseInterval(M,x) for x in inputs]
        for spec in window:
            h=Q(spec['length']);amp=spec['amplitudes']
            if h<=0 or len(amp)!=m:raise ValueError('invalid pulse')
            entries=defaultdict(Q,drift)
            for a,B in zip(amp,inputs):
                for ij,v in B.items():entries[ij]+=Q(a)*v
            A=SparseInterval(M,entries);norm=max((A.norm[i]+max((B.norm[i] for B in Bs),default=Q(0)) for i in range(M)),default=Q(0))
            # augmented operator norm: each sensitivity has exactly one
            # B_j*z forcing in its own column, not all m inputs summed.
            count=max(1,math.ceil(h*norm/2));dt=h/count;x=dt*norm
            if steps+count>max_steps:raise ResourceLimit('lift Taylor step cap')
            rem_factor=x**(taylor_order+1)/math.factorial(taylor_order+1)/(1-x/Q(taylor_order+2))
            def apply(v):
                out=A.mul(v)
                state=Iv(v.lo[:,:1],v.hi[:,:1])
                for j,B in enumerate(Bs):
                    k=1+seg*m+j;add=B.mul(state);old=Iv(out.lo[:,k:k+1],out.hi[:,k:k+1]).add(add)
                    out.lo[:,k:k+1]=old.lo;out.hi[:,k:k+1]=old.hi
                return out
            for _ in range(count):
                budget.tick();steps+=1;term=Z;total=Z
                for j in range(1,taylor_order+1):
                    budget.tick();term=apply(term).scale(dt/j);total=total.add(term)
                bound=Q(float(max(np.max(np.abs(Z.lo)),np.max(np.abs(Z.hi)))))*rem_factor
                rad=scalar_bounds(bound)[1];Z=Iv(np.nextafter(total.lo-rad,-np.inf),np.nextafter(total.hi+rad,np.inf))
            seg+=1
    R,orders=adapted_rows(case,w,budget,adapt_depth)
    if max(orders)>order:raise ResourceLimit('amplitude order insufficient for invariant-span directions')
    # Transform the terminal coefficient matrices using an exact rational,
    # invertible row basis; all removed coefficients vanish by construction.
    RR=Iv.of(np.array(R,dtype=object));precision=min(order-v+1 for v in orders)
    lo=np.empty((n,q,precision));hi=lo.copy()
    raw=[]
    for d in range(1,order+1):
        a=np.zeros((n,q));b=a.copy()
        for i in range(n):
            k=ix.get((d,(i,)))
            if k is not None:a[i]=Z.lo[k,1:];b[i]=Z.hi[k,1:]
        raw.append(RR.mul(Iv(a,b)))
    for i in range(n):
        for j in range(precision):
            z=raw[orders[i]+j-1];lo[i,:,j]=z.lo[i];hi[i,:,j]=z.hi[i]
    return lo,hi,orders


def det_coefficients(lo,hi,budget):
    n,_,p=lo.shape
    if n>12:raise ResourceLimit('determinant coefficient subset cap')
    zero=lambda:Box(np.zeros(p),np.zeros(p))
    dp={0:Box.exact([1]+[0]*(p-1))}
    for row in range(n):
        nxt={}
        for mask,v in dp.items():
            for j in range(n):
                if mask>>j&1:continue
                budget.tick();term=zero();b=Box(lo[row,j],hi[row,j])
                for k in range(p):
                    x=v.take(slice(0,p-k)).mul(b.take(k));acc=term.take(slice(k,None)).add(x);term.lo[k:]=acc.lo;term.hi[k:]=acc.hi
                if (mask>>(j+1)).bit_count()%2:term=Box(-term.hi,-term.lo)
                key=mask|(1<<j);nxt[key]=nxt[key].add(term) if key in nxt else term
        dp=nxt
    return dp[(1<<n)-1]


def certify(case,witness,order,budget,**options):
    from .certificates import select_minor
    from scipy.linalg import qr
    n=case['n'];lo,hi,w=coefficients(case,witness,order,budget,**options)
    if lo.shape[1]<n:return None
    c=select_minor(lo[:,:,0],hi[:,:,0],budget)
    base=dict(kind='fixed_linear_lift_jet',case_sha256=dynamic_hash(case),rank_lower=n,witness=witness,order=order,options=options,weights=w,scope='fixed_duration_dimension_lower_bound')
    if c['rank_lower']==n:return dict(base,mode='leading',minor=c)
    if n>12 or lo.shape[2]<2:return None
    mid=lo/2+hi/2
    for scale in (0.125,0.5,1.0):
        a=sum(mid[:,:,j]*scale**j for j in range(mid.shape[2]));row=np.max(np.abs(a),axis=1);a=a/np.where(row>0,row,1)[:,None]
        col=np.max(np.abs(a),axis=0);a=a/np.where(col>0,col,1)[None,:]
        try:_,_,perm=qr(a,mode='economic',pivoting=True)
        except np.linalg.LinAlgError:continue
        ids=list(map(int,perm[:n]));b=det_coefficients(lo[:,ids,:],hi[:,ids,:],budget)
        nz=np.flatnonzero((b.lo>0)|(b.hi<0))
        if len(nz):return dict(base,mode='determinant_coefficient',columns=ids,coefficient=int(nz[0]))
    return None


def replay(case,cert,budget):
    from .certificates import _scale_columns_pow2
    from .verified_interval import neumann_worst
    n=case['n'];lo,hi,w=coefficients(case,cert['witness'],cert['order'],budget,**cert['options'])
    if cert['rank_lower']!=n or cert['weights']!=w:raise ValueError('invalid fixed lift rank claim')
    def indices(x,size):
        if not isinstance(x,list) or len(x)!=n or len(set(x))!=n or any(type(i) is not int or not 0<=i<size for i in x):raise ValueError('invalid fixed lift minor indices')
        return x
    if cert['mode']=='leading':
        c=cert['minor'];rows=indices(c['rows'],n);cols=indices(c['columns'],lo.shape[1]);a,b=lo[:,:,0][np.ix_(rows,cols)],hi[:,:,0][np.ix_(rows,cols)]
        a,b=_scale_columns_pow2(a,b,c['column_scale_exponents'])
        P=np.asarray(c['preconditioner'])
        if P.shape!=(n,n) or P.dtype.kind not in 'ifu' or not np.all(np.isfinite(P)):raise ValueError('invalid fixed lift preconditioner')
        if not neumann_worst(P,a,b)<1:raise ValueError('fixed lift leading minor not certified')
    elif cert['mode']=='determinant_coefficient':
        cols=indices(cert['columns'],lo.shape[1]);j=cert['coefficient'];b=det_coefficients(lo[:,cols,:],hi[:,cols,:],budget)
        if type(j) is not int or not 0<=j<len(b.lo) or not (b.lo[j]>0 or b.hi[j]<0):raise ValueError('fixed lift determinant coefficient not certified')
    else:raise ValueError('unknown fixed lift proof mode')
    return True
