"""Fixed-duration exact amplitude jets when each *linear part* is acyclic.

For u=epsilon*w, differentiate with respect to w (not epsilon). Both the
state and its pulse Jacobian have zero constant coefficient. At degree d
in epsilon the nonlinear terms involve strictly lower degrees; the linear
part is solved in its topological order. All time integrals are exact modulo
p. A certified full formal rank implies a nonzero analytic minor at some
small nonzero amplitude, at the ORIGINAL weights and durations. No claim
about an actual truncated trajectory or about rank when the test fails.
"""
from fractions import Fraction as Q
import numpy as np
from .model import Budget, ResourceLimit, dynamic_hash, require_piecewise_constant
from .proof_extensions import PRIME, residue, series_rank
from .exact_endpoint import snapshot_order


def degree_bound(case,order):
    """Per-window triangular time-degree bound, independent of residues.
    With longest linear path h vertices, d-th amplitude coefficient has
    time degree <= (2*d-1)*h. Previous windows contribute constants in time.
    """
    n=case['n'];height=1
    for snap in case['snapshots']:
        es=[e for e in snap if len(e['tail'])==1];topo=snapshot_order(es,n);depth=[1]*n;out=[[] for _ in range(n)]
        for e in es:out[e['tail'][0]].extend(e['head'])
        for v in topo:
            for u in out[v]:depth[u]=max(depth[u],depth[v]+1)
        height=max(height,max(depth))
    return (2*order-1)*height


def amplitude_jet(case,witness,order,budget=None,max_degree=1024,profile_orders=None,rank_strategy=None):
    require_piecewise_constant(case,'fixed_amplitude_jet');budget=budget or Budget()
    p=PRIME;n=case['n'];D=case['drivers'];m=len(D)
    if type(order) is not int or not 1<=order<=32 or type(max_degree) is not int or not 1<=max_degree<=4096:
        raise ValueError('invalid amplitude jet limits')
    if len(witness)!=len(case['snapshots']):raise ValueError('window mismatch')
    # Bound rational time degrees independently of residues. At order d,
    # deg <= (2d-1)n, by induction through nonlinear products and <=n
    # triangular integrations. Thus no denominator multiple of p occurs.
    if degree_bound(case,order)>max_degree:raise ResourceLimit('rational time-degree bound')
    # Reuse exact modular inverses across all state/degree integrations.
    inv_table=np.asarray([0]+[pow(j,-1,p) for j in range(1,max_degree+1)],dtype=np.int64)
    q=sum(map(len,witness))*m
    # Guard native allocations independently of Python operation counters.
    if (order+1)*n*(q+1)>8_000_000:raise ResourceLimit('amplitude coefficient allocation cap')
    init=np.zeros((order+1,n,q+1),dtype=np.int64)
    di={v:j for j,v in enumerate(D)};seg=0
    def add(a,b):
        c=np.zeros((a.shape[0],max(a.shape[1],b.shape[1])),dtype=np.int64);c[:,:a.shape[1]]=a;c[:,:b.shape[1]]+=b
        return c%p
    def conv(a,b):return np.convolve(a,b)%p
    def dual(a,b):
        budget.tick(a.shape[0]);cols=a.shape[0]
        # Exact modulo arithmetic: zero modulo p is safe for coefficient
        # computation (never used as a characteristic-zero exclusion).
        if not np.any(a) or not np.any(b):return np.zeros((cols,1),dtype=np.int64)
        def batch_conv(A,v):
            # Sum of shifted products; avoid thousands of Python calls to
            # np.convolve. Accumulators safe: degree <=4096, p<2**16.
            out=np.zeros((A.shape[0],A.shape[1]+len(v)-1),dtype=np.int64)
            for j in np.flatnonzero(v):out[:,j:j+A.shape[1]]+=A*int(v[j])
            return out%p
        if min(a.shape[1],b.shape[1])<=24:
            out=batch_conv(a,b[0]);out[1:]=(out[1:]+batch_conv(b[1:],a[0]))%p
        else:
            out=np.empty((cols,a.shape[1]+b.shape[1]-1),dtype=np.int64);out[0]=conv(a[0],b[0])
            for j in range(1,cols):out[j]=(conv(a[j],b[0])+conv(a[0],b[j]))%p
        nz=np.flatnonzero(np.any(out,axis=0));return out[:,:int(nz[-1])+1] if len(nz) else out[:,:1]
    def comps(d,r):
        if r==1:
            if d>=1:yield (d,)
        else:
            for a in range(1,d-r+2):
                for b in comps(d-a,r-1):yield (a,)+b
    for snap,t,window in zip(case['snapshots'],case['durations'],witness):
        linear=[e for e in snap if len(e['tail'])==1];topo=snapshot_order(linear,n)
        if not window or sum((Q(s['length']) for s in window),Q(0))!=Q(t):raise ValueError('duration mismatch')
        incoming=[[] for _ in range(n)];nonlinear=[]
        for e in snap:
            g=residue(e['gain']);tail=e['tail'];head=e['head']
            if len(tail)==1:
                for h in head:incoming[h].append((tail[0],g))
            else:nonlinear.append((tail,head,g))
        for spec in window:
            h=Q(spec['length']);amp=spec['amplitudes'];cols=1+(seg+1)*m
            if h<=0 or len(amp)!=m:raise ValueError('invalid segment')
            hh=residue(h);Z=[[None]*n for _ in range(order+1)];nz=[[False]*n for _ in range(order+1)];first=[order+1]*n
            for d in range(1,order+1):
                F=[np.zeros((cols,1),dtype=np.int64) for _ in range(n)]
                if d==1:
                    for v,j in di.items():F[v][0,0]=residue(amp[j]);F[v][1+seg*m+j,0]=1
                for tail,head,g in nonlinear:
                    if sum(first[v] for v in tail)>d:continue
                    for ds in comps(d,len(tail)):
                        budget.tick()
                        if not all(nz[i][v] for i,v in zip(ds,tail)):continue
                        prod=np.zeros((cols,1),dtype=np.int64);prod[0,0]=g
                        for i,v in zip(ds,tail):
                            prod=dual(prod,Z[i][v])
                            if not np.any(prod):break
                        for v in head:F[v]=add(F[v],prod)
                for v in topo:
                    budget.tick();f=F[v]
                    for src,g in incoming[v]:f=add(f,Z[d][src]*g%p)
                    # Trim only after the independent degree bound above.
                    while f.shape[1]>1 and not np.any(f[:,-1]):f=f[:,:-1]
                    if f.shape[1]>max_degree:raise ResourceLimit('time degree cap')
                    inv=inv_table[1:f.shape[1]+1]
                    Z[d][v]=np.concatenate((init[d,v,:cols,None],f*inv[None,:]%p),axis=1)
                    nz[d][v]=bool(np.any(Z[d][v]))
                    if nz[d][v]:first[v]=min(first[v],d)
                for v in topo:
                    a=Z[d][v];powers=np.asarray([pow(hh,k,p) for k in range(a.shape[1])],dtype=np.int64)
                    init[d,v,:cols]=a@powers%p
            seg+=1
    if rank_strategy not in (None,'row_precision'):raise ValueError('invalid series rank strategy')
    if rank_strategy=='row_precision':
        from .proof_extensions import series_rank_rows as formal_rank
    else:formal_rank=series_rank
    matrix=init[:,:,1:].transpose(1,2,0)
    pivots=None
    if rank_strategy=='row_precision':r,rows,cols=formal_rank(matrix,budget,return_pivots=True);pivots=(rows,cols)
    else:r=formal_rank(matrix,budget)
    cert=dict(kind='fixed_amplitude_jet',case_sha256=dynamic_hash(case),rank_lower=r,prime=p,order=order,max_degree=max_degree,witness=witness,scope='fixed_duration_dimension_lower_bound')
    if rank_strategy is not None:cert['rank_strategy']=rank_strategy
    if pivots is not None:cert['pivot_rows'],cert['pivot_columns']=pivots
    if profile_orders is not None:
        if sorted(set(profile_orders))!=profile_orders or any(type(j) is not int or not 1<=j<=order for j in profile_orders):raise ValueError('invalid profile orders')
        cert['profile_orders']=profile_orders
        cert['profile']=[dict(order=j,rank_lower=r if j==order else formal_rank(init[:j+1,:,1:].transpose(1,2,0),budget)) for j in profile_orders]
    return cert
