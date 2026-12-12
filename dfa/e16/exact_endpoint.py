"""Exact finite-pulse endpoint derivatives for snapshot-wise acyclic polynomial drifts.

All coefficients, trajectories, sensitivities and selected minor determinants
are Fractions. Each snapshot must have an acyclic tail-to-head dependency graph.
This proves polynomial flow by triangular integration; it is NOT a truncated
Taylor integrator or a snapshot-wise equilibrium-clamping rule. Resource exits
are unresolved. Cyclic systems may use the separate verified linear certificates.
"""
from fractions import Fraction as F
import hashlib
import heapq
import json
from . import model as _exact_serialization_policy


class EndpointResourceLimit(RuntimeError):
    """Exact arithmetic budget exhausted; dimension remains unresolved."""


class UnsupportedSnapshot(RuntimeError):
    """A cyclic snapshot requires the full nonlinear verification path."""


class Budget:
    def __init__(self, max_degree=128, max_operations=2000000, max_bits=8192, deadline=None):
        self.max_degree, self.max_operations, self.max_bits = max_degree,max_operations,max_bits
        self.deadline=deadline
        self.operations=0
        self.observed_degree=0
        self.observed_coefficient_bits=0

    def scalar(self, x):
        self.check([F(x)])
        return x

    def check(self, coefficients):
        if self.deadline: self.deadline.tick()
        self.operations+=len(coefficients)
        self.observed_degree=max(self.observed_degree,len(coefficients)-1)
        self.observed_coefficient_bits=max(self.observed_coefficient_bits,
            max((max(x.numerator.bit_length(),x.denominator.bit_length()) for x in coefficients),default=0))
        if self.operations>self.max_operations:raise EndpointResourceLimit('exact arithmetic operation budget')
        if len(coefficients)>self.max_degree+1:raise EndpointResourceLimit('polynomial degree budget')
        if any(max(x.numerator.bit_length(),x.denominator.bit_length())>self.max_bits for x in coefficients):
            raise EndpointResourceLimit('exact coefficient bit-size budget')
        return coefficients


def _trim(a):
    while len(a)>1 and a[-1]==0:a.pop()
    return a


def add(a,b,budget):
    out=[F(0)]*max(len(a),len(b))
    for i,x in enumerate(a):out[i]+=x
    for i,x in enumerate(b):out[i]+=x
    return budget.check(_trim(out))


def scale(a,c,budget):
    return budget.check(_trim([x*c for x in a]))


def mul(a,b,budget):
    if not any(a) or not any(b):return [F(0)]
    if len(a)+len(b)-2>budget.max_degree:raise EndpointResourceLimit('polynomial degree budget')
    out=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            out[i+j]+=x*y
            budget.operations+=1
            if budget.operations>budget.max_operations:raise EndpointResourceLimit('exact arithmetic operation budget')
    return budget.check(_trim(out))


def integral(a,initial,budget):
    return budget.check(_trim([initial]+[x/F(i+1) for i,x in enumerate(a)]))


def value(a,t,budget):
    total=F(0)
    for x in reversed(a):
        total=total*t+x
        budget.check([total])
    return total


def snapshot_order(edges,n):
    successors=[set() for _ in range(n)];indegree=[0]*n
    for e in edges:
        for head in e['head']:
            for tail in e['tail']:
                if head not in successors[tail]:
                    successors[tail].add(head);indegree[head]+=1
    ready=[v for v in range(n) if indegree[v]==0];heapq.heapify(ready);order=[]
    while ready:
        v=heapq.heappop(ready);order.append(v)
        for w in sorted(successors[v]):
            indegree[w]-=1
            if indegree[w]==0:heapq.heappush(ready,w)
    if len(order)!=n:raise UnsupportedSnapshot('snapshot has a directed dependency cycle')
    return order


def fingerprint(case):
    data=dict(n=case['n'],drivers=list(case['drivers']),durations=[str(F(t)) for t in case['durations']],
              snapshots=[[dict(tail=list(e['tail']),head=list(e['head']),gain=str(F(e['gain'])),parameter=e['parameter']) for e in snap] for snap in case['snapshots']])
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def rational_minor(matrix,rows,columns, arithmetic=None):
    arithmetic=arithmetic or Budget()
    if len(rows)!=len(columns):raise ValueError('minor must be square')
    a=[[F(matrix[i][j]) for j in columns] for i in rows];det=F(1)
    for j in range(len(a)):
        pivot=next((i for i in range(j,len(a)) if a[i][j]),None)
        if pivot is None:return F(0)
        if pivot!=j:a[pivot],a[j]=a[j],a[pivot];det=-det
        pv=a[j][j];det=arithmetic.scalar(det*pv)
        for i in range(j+1,len(a)):
            factor=arithmetic.scalar(a[i][j]/pv)
            for k in range(j+1,len(a)):a[i][k]=arithmetic.scalar(a[i][k]-arithmetic.scalar(factor*a[j][k]))
            a[i][j]=F(0)
    return det


def rank_and_minor(matrix, arithmetic=None):
    arithmetic=arithmetic or Budget()
    a=[list(row) for row in matrix];ids=list(range(len(a)))
    r,rows,columns=0,[],[]
    for j in range(len(a[0]) if a else 0):
        pivot=next((i for i in range(r,len(a)) if a[i][j]),None)
        if pivot is None:continue
        a[pivot],a[r]=a[r],a[pivot];ids[pivot],ids[r]=ids[r],ids[pivot]
        rows.append(ids[r]);columns.append(j);pv=a[r][j]
        for i in range(r+1,len(a)):
            factor=arithmetic.scalar(a[i][j]/pv)
            for k in range(j+1,len(a[i])):a[i][k]=arithmetic.scalar(a[i][k]-arithmetic.scalar(factor*a[r][k]))
            a[i][j]=F(0)
        r+=1
        if r==len(a):break
    return r,rows,columns,rational_minor(matrix,rows,columns,arithmetic)


def _flow(case,witness,statistics=None,arithmetic=None,**budget_options):
    _exact_serialization_policy.require_piecewise_constant(case, 'exact_endpoint._flow')
    n,D=case['n'],list(case['drivers'])
    if len(witness)!=len(case['snapshots']):raise ValueError('one witness list per snapshot required')
    segments=sum(len(w) for w in witness);columns=segments*len(D)
    budget=arithmetic or Budget(**budget_options);x=[F(0)]*n;y=[[F(0)]*columns for _ in range(n)]
    d_index={v:j for j,v in enumerate(D)};segment_id=0
    for k,edges in enumerate(case['snapshots']):
        order=snapshot_order(edges,n)
        if not witness[k]:raise ValueError('a window needs at least one positive segment')
        if sum((F(seg['length']) for seg in witness[k]),F(0))!=F(case['durations'][k]):
            raise ValueError('witness lengths do not match the case duration')
        incoming={v:[] for v in range(n)}
        for e in edges:
            for h in e['head']:incoming[h].append(e)
        for segment in witness[k]:
            length=F(segment['length']);amplitudes=[F(a) for a in segment['amplitudes']]
            if length<=0 or len(amplitudes)!=len(D):raise ValueError('invalid witness segment')
            xp=[None]*n;yp=[None]*n
            for v in order:
                d=d_index.get(v);dx=[amplitudes[d] if d is not None else F(0)]
                dy=[[F(int(d is not None and j==segment_id*len(D)+d))] for j in range(columns)]
                for e in incoming[v]:
                    tail=e['tail'];gain=F(e['gain']);product=[F(1)]
                    for t in tail:product=mul(product,xp[t],budget)
                    dx=add(dx,scale(product,gain,budget),budget)
                    for t in tail:
                        other=[gain]
                        for s in tail:
                            if s!=t:other=mul(other,xp[s],budget)
                        for j in range(columns):dy[j]=add(dy[j],mul(other,yp[t][j],budget),budget)
                xp[v]=integral(dx,x[v],budget)
                yp[v]=[integral(dy[j],y[v][j],budget) for j in range(columns)]
            x=[value(a,length,budget) for a in xp]
            y=[[value(a,length,budget) for a in row] for row in yp]
            segment_id+=1
    if statistics is not None:
        statistics.update(observed_degree=budget.observed_degree,
                          observed_coefficient_bits=budget.observed_coefficient_bits,
                          rational_operations=budget.operations)
    return x,y,budget.operations


def certify_endpoint(case,pieces=2,**limits):
    _exact_serialization_policy.require_piecewise_constant(case, 'exact_endpoint.certify_endpoint')
    if isinstance(pieces,bool) or not isinstance(pieces,int) or pieces<1:raise ValueError('positive integer pieces required')
    witness=[[dict(length=str(F(t)/pieces),amplitudes=['1']*len(case['drivers'])) for _ in range(pieces)] for t in case['durations']]
    arithmetic=Budget(**limits)
    x,y,operations=_flow(case,witness,arithmetic=arithmetic)
    rank,rows,columns,det=rank_and_minor(y,arithmetic)
    operations=arithmetic.operations
    if rank and det==0:raise AssertionError('zero selected exact minor')
    linear_exact=pieces>=case['n'] and all(len(e['tail'])==1 for snap in case['snapshots'] for e in snap)
    return dict(kind='exact_acyclic_endpoint',linear_dimension_exact=linear_exact,case_sha256=fingerprint(case),rank=rank,
                witness=witness,terminal_state=[str(v) for v in x],
                terminal_jacobian=[[str(v) for v in row] for row in y],
                minor_rows=rows,minor_columns=columns,minor_determinant=str(det),
                operations=operations,scope='specified_realization_exact_linear_dimension' if linear_exact else 'specified_realization_lower_bound_only')


def verify_endpoint_certificate(case,certificate,**limits):
    _exact_serialization_policy.require_piecewise_constant(case, 'exact_endpoint.verify_endpoint_certificate')
    if certificate.get('kind')!='exact_acyclic_endpoint' or certificate.get('case_sha256')!=fingerprint(case):
        raise ValueError('certificate kind or case fingerprint mismatch')
    arithmetic=Budget(**limits)
    x,y,_=_flow(case,certificate['witness'],arithmetic=arithmetic)
    if [str(v) for v in x]!=certificate['terminal_state']:raise ValueError('terminal state mismatch')
    if [[str(v) for v in row] for row in y]!=certificate['terminal_jacobian']:raise ValueError('Jacobian mismatch')
    rank,_,_,_=rank_and_minor(y,arithmetic);rows=certificate['minor_rows'];cols=certificate['minor_columns']
    if rank!=certificate['rank'] or len(rows)!=rank or len(cols)!=rank:raise ValueError('rank mismatch')
    if any(type(i) is not int or i<0 or i>=len(y) for i in rows) or len(set(rows))!=rank:raise ValueError('invalid minor rows')
    nc=len(y[0]) if y else 0
    if any(type(i) is not int or i<0 or i>=nc for i in cols) or len(set(cols))!=rank:raise ValueError('invalid minor columns')
    det=rational_minor(y,rows,cols,arithmetic)
    if det!=F(certificate['minor_determinant']) or det==0:raise ValueError('nonzero minor verification failed')
    linear_exact=bool(certificate.get('linear_dimension_exact',False))
    if linear_exact:
        if any(len(e['tail'])!=1 for snap in case['snapshots'] for e in snap):raise ValueError('nonlinear system is not exact linear dimension')
        for segments in certificate['witness']:
            if len(segments)<case['n'] or len({F(seg['length']) for seg in segments})!=1:
                raise ValueError('insufficient uniform linear moment grid')
    return dict(verified=True,verified_scope='endpoint_certificate_only',rank=rank,linear_dimension_exact=linear_exact,case_sha256=fingerprint(case),method='replayed_exact_triangular_polynomial_flow')

