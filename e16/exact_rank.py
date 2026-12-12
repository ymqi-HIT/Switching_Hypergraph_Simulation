"""Exact column-local parametric rank and general polynomial fallback.

For disjoint column parameter sets, determinant multilinearity gives the
linear/partition matroid intersection theorem. All arithmetic is rational;
no parameter sampling, float rank, or support-only exactness claim.
"""
from collections import deque
from fractions import Fraction
from .model import Budget, ResourceLimit


def _axpy(a,b,q):
    for i,v in b.items():
        x=a.get(i,0)+q*v
        if x:a[i]=x
        else:a.pop(i,None)


class _Coordinates:
    def __init__(self,budget):
        self.pivots={}; self.budget=budget

    def reduce(self,vector):
        v=dict(vector); coeff={}
        while v:
            self.budget.tick(); i=min(v)
            if i not in self.pivots: break
            u,c=self.pivots[i]; q=v[i]
            _axpy(v,u,-q); _axpy(coeff,c,q)
        return v,coeff

    def insert(self,vector,index):
        v,coeff=self.reduce(vector)
        if not v:return False
        i=min(v); q=Fraction(v[i]); rep={index:Fraction(1)}
        _axpy(rep,coeff,-1)
        self.pivots[i]=({k:Fraction(x)/q for k,x in v.items()},
                        {k:Fraction(x)/q for k,x in rep.items()})
        return True


def column_local_rank(groups, nrows, budget=None):
    """Maximum independent transversal of rational generator sets.

    Compress each column's generators to an actual basis subset (preserves
    its span, hence all attainable determinant ranks). Use shortest
    augmenting paths in the exact linear/partition exchange graph.
    """
    budget=budget or Budget(); vectors=[]; owner=[]; bygroup=[]
    for j,group in enumerate(groups):
        local=_Coordinates(budget); ids=[]
        for raw in group:
            budget.tick(); v={i:Fraction(x) for i,x in raw.items() if x}
            if any(not 0<=i<nrows for i in v):raise ValueError('generator row outside matrix')
            if local.insert(v,len(ids)):
                ids.append(len(vectors));vectors.append(v);owner.append(j)
            if len(ids)==nrows:break
        bygroup.append(ids)
    # Exact ambient span bound + greedy independent transversal. These are
    # mathematical accelerations, not a replacement for augmentation.
    union=_Coordinates(budget); greedy=_Coordinates(budget);selected=set()
    for ids in bygroup:
        for i in ids:
            if len(union.pivots)<nrows:union.insert(vectors[i],i)
        for i in ids:
            if greedy.insert(vectors[i],i):selected.add(i);break
    target=min(len(union.pivots),sum(bool(x) for x in bygroup))
    while len(selected)<target:
        budget.tick(); basis=_Coordinates(budget); occupied={}
        for i in sorted(selected):
            if not basis.insert(vectors[i],i):raise AssertionError('dependent matroid incumbent')
            if owner[i] in occupied:raise AssertionError('partition violation')
            occupied[owner[i]]=i
        # source: partition-addable outside element. sink: linear-addable.
        prev={i:None for i in range(len(vectors)) if owner[i] not in occupied}
        queue=deque(prev); end=None
        while queue:
            budget.tick(); i=queue.popleft()
            if i in selected:
                # partition exchange: only its own occupied group is needed;
                # unoccupied groups are already sources.
                neighbors=(j for j in bygroup[owner[i]] if j not in selected)
            else:
                residual,coeff=basis.reduce(vectors[i])
                if residual: end=i;break
                neighbors=sorted(coeff)
            for j in neighbors:
                if j not in prev:prev[j]=i;queue.append(j)
        if end is None:break
        while end is not None:
            if end in selected:selected.remove(end)
            else:selected.add(end)
            end=prev[end]
        # Check the augmentation invariant, including the final one.
        check=_Coordinates(budget); owners=set()
        for i in sorted(selected):
            if owner[i] in owners or not check.insert(vectors[i],i):
                raise AssertionError('invalid exact matroid augmentation')
            owners.add(owner[i])
    return len(selected)


def declared_column_generators(case,D,states,budget):
    """Direct coefficient extraction with exactly the incidence grouping.

    A label occurring in multiple retained nonzero columns is NOT local.
    Repeated use within a column is summed, including broadcast multiplicity.
    Fixed gains are collected in the single constant generator.
    """
    D=set(D); rows={v:i for i,v in enumerate(v for v in range(case['n']) if v not in D)}
    groups={}; labels={}; local=True
    for k,snap in enumerate(case['snapshots']):
        for e in snap:
            budget.tick(); tail=tuple(e['tail'])
            if states is not None and not set(tail)<=states[k]:continue
            key=(k,tail); group=groups.setdefault(key,{})
            heads=[rows[h] for h in e['head'] if h in rows]
            if not heads:continue
            free=e.get('free',True); label=e['parameter'] if free else None
            if free:
                if label in labels and labels[label]!=key:local=False
                labels[label]=key
            q=Fraction(e.get("gain_factor", "1")) if free else Fraction(e['gain'])
            col=group.setdefault(label,{})
            for i in heads: col[i]=col.get(i,0)+q
    return local, [list(g.values()) for g in groups.values()],len(rows)


def polynomial_rank(matrix,budget=None):
    """General exact polynomial/rational-function rank (fraction-free RREF).

    Recursion exhaustion inside this particular symbolic backend is a
    computational resource exit, not a negative certificate. Other errors
    propagate, including mathematical assertion failures.
    """
    from sympy.polys.matrices import DomainMatrix
    budget=budget or Budget(); budget.tick()
    try:
        dm=DomainMatrix.from_Matrix(matrix)
        # FF handles exact polynomial domains without field GCD at every pivot.
        _,_,pivots=dm.rref_den(method='FF')
        rank=len(pivots)
    except RecursionError as exc:
        raise ResourceLimit('symbolic_polynomial_rank_recursion_limit') from exc
    budget.tick();return rank
