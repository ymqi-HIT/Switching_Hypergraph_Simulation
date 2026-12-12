"""Prespecified timing swaps preserving occurrence multiset, dwell and window size.
Not a single-edge causal isolation: the displaced unrelated occurrence is also
moved. Sham swaps match the two window indices and the two edge arities.
"""
import copy
from .model import validate,dynamic_hash
from .story_networks import integrated_terms
from .v30_metrics import node_features
from .model import Budget

def timing_pair(case,node):
    if len(set(case['durations']))!=1:return None
    S=case['snapshots'];heads=[(k,j) for k,s in enumerate(S) for j,e in enumerate(s) if node in e['head'] and node not in e['tail']]
    tails=[k for k,s in enumerate(S) for e in s if node in e['tail']]
    if not heads or not tails:return None
    late,j=heads[0];early=min(tails)
    if early>=late:return None
    A=S[late][j];arity=lambda e:(len(e['tail']),len(e['head']))
    def unrelated(e):return node not in e['head'] and node not in e['tail']
    early_ids=[i for i,e in enumerate(S[early]) if unrelated(e) and arity(e)==arity(A)]
    late_ids=[i for i,e in enumerate(S[late]) if unrelated(e) and arity(e)==arity(A)]
    if not early_ids or not late_ids:return None
    # deterministic, outcome-independent; ensure swaps actually change the field.
    def swap(i,k):
        c=copy.deepcopy(case);c['snapshots'][early][i],c['snapshots'][late][k]=c['snapshots'][late][k],c['snapshots'][early][i];c=validate(c)
        if integrated_terms(c)!=integrated_terms(case):raise AssertionError('timing swap changed aggregate')
        return c
    for i in early_ids:
        targeted=swap(i,j)
        for k in late_ids:
            sham=swap(i,k)
            if dynamic_hash(sham)!=dynamic_hash(case) and dynamic_hash(sham)!=dynamic_hash(targeted):
                return targeted,sham,dict(target_node=node,early_window=early,late_window=late,early_edge_index=i,late_head_index=j,sham_late_index=k)
    return None

def choose_target(case):
    # All outcomes hidden. Among nonmandatory nodes, use lagged dependency count.
    rows=node_features(case,Budget())
    for r in sorted(rows,key=lambda x:(-x['late_pairs'],x['node'])):
        if not r['mandatory'] and r['late_pairs']>0 and timing_pair(case,r['node']) is not None:return r['node']
    return None
