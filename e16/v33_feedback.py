"""Feedback-equivalent rational jet certificate (not a truncated time exponential).
Driven drift cancellation uses u=v-B^T f(x). Smooth bounded controls and
variations on each dwell can be approximated by piecewise constants in L1;
a nonzero endpoint minor persists. Thus lower ranks transfer to original model.
"""
import copy
from .model import validate,dynamic_hash,require_piecewise_constant
from .fixed_amplitude import amplitude_jet,degree_bound
from .exact_endpoint import snapshot_order,UnsupportedSnapshot

def reduced(case):
    require_piecewise_constant(case,'feedback cancellation')
    c=copy.deepcopy(case);D=set(c['drivers']);snaps=[]
    for snap in c['snapshots']:
        es=[]
        for e in snap:
            h=sorted(set(e['head'])-D)
            if h:es.append(dict(e,head=h))
        snaps.append(es)
    c['snapshots']=snaps
    return validate(c)

def acyclic(case):
    try:
        for s in reduced(case)['snapshots']:snapshot_order([e for e in s if len(e['tail'])==1],case['n'])
        return True
    except UnsupportedSnapshot:return False

def certify(case,witness,order,budget,max_degree=4096,profile_orders=None):
    c=reduced(case)
    jet=amplitude_jet(c,witness,order,budget,max_degree,profile_orders,rank_strategy='row_precision')
    z=dict(kind='feedback_amplitude_jet',case_sha256=dynamic_hash(case),rank_lower=jet['rank_lower'],scope='fixed_duration_dimension_lower_bound',rank_strategy='row_precision',pivot_rows=jet['pivot_rows'],pivot_columns=jet['pivot_columns'],reduced_jet=jet)
    if profile_orders is not None:z.update(profile_orders=profile_orders,profile=jet['profile'])
    return z

def replay(case,cert,budget):
    j=cert['reduced_jet']
    if certify(case,j['witness'],j['order'],budget,j['max_degree'],j.get('profile_orders'))!=cert:raise ValueError('feedback jet mismatch')
    return True

def _tarjan_scc(nodes, adj):
    """Iterative Tarjan strongly connected components (pure Python, zero networkx)."""
    index = {}
    lowlink = {}
    on_stack = set()
    stack = []
    next_idx = 0
    sccs = []
    for root in nodes:
        if root in index:
            continue
        call = [(root, iter(adj[root]), True)]
        while call:
            v, it, entering = call[-1]
            if entering:
                index[v] = lowlink[v] = next_idx
                next_idx += 1
                stack.append(v)
                on_stack.add(v)
                call[-1] = (v, it, False)
            try:
                w = next(it)
                if w not in index:
                    call.append((w, iter(adj[w]), True))
                elif w in on_stack:
                    if index[w] < lowlink[v]:
                        lowlink[v] = index[w]
            except StopIteration:
                call.pop()
                if lowlink[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
                if call:
                    parent = call[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
    return sccs


def cycle_augmentation(case,drivers,budget):
    """Greedy feedback vertex heuristic, never an exclusion or a certificate."""
    D=set(drivers);n=case['n']
    active=set(range(n))-D
    snap_edges=[]
    for snap in case['snapshots']:
        edges={(e['tail'][0],h) for e in snap if len(e['tail'])==1 for h in e['head'] if e['tail'][0] in active and h in active}
        snap_edges.append(edges)
    while True:
        budget.tick();score={}
        nodes=sorted(active)
        for edges in snap_edges:
            adj={v:[] for v in nodes}
            indeg={v:0 for v in nodes}
            self_loop=set()
            for u,w in edges:
                if u in active and w in active:
                    adj[u].append(w)
                    indeg[w]+=1
                    if u==w:self_loop.add(u)
            for comp in _tarjan_scc(nodes,adj):
                if len(comp)>1 or any(v in self_loop for v in comp):
                    for v in comp:score[v]=score.get(v,0)+1+indeg[v]+len(adj[v])
        if not score:return sorted(D)
        v=max(score,key=lambda v:(score[v],-v));D.add(v);active.discard(v)


def wrap(case,inner):
    """A strict lower bound on the reduced dynamics transfers by feedback.
    Restrict the wrapper to validated nonmodular proof kinds; no arbitrary scores.
    """
    if inner is None:return None
    if inner['kind'] not in ('fixed_linear_lift_jet','scaled_projected_taylor'):raise ValueError('unsupported feedback proof')
    return dict(kind='feedback_validated_rank',case_sha256=dynamic_hash(case),rank_lower=inner['rank_lower'],scope='fixed_duration_dimension_lower_bound',reduced_certificate=inner)


def replay_validated(case,cert,budget):
    from .certificates import verify
    inner=cert['reduced_certificate']
    if wrap(case,inner)!=cert:raise ValueError('feedback validated proof provenance')
    verify(reduced(case),inner,budget)
    return True
