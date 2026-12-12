"""Exact counterfactual construction for the V27 scientific story.

No edges are collapsed, no interaction is assigned inferred observed roles.
Known rational coefficients multiply the original free parameters.
"""
from __future__ import annotations
import copy
import itertools
import random
from fractions import Fraction as Q
from collections import Counter
from .model import validate, require_piecewise_constant, canonical, seed_for, digest
from .design import make_edge, reorder, rewire


def average(case):
    case=validate(case);require_piecewise_constant(case,"time weighted average")
    T=sum(map(Q,case['durations']),Q(0));edges=[]
    for snap,t in zip(case['snapshots'],case['durations']):
        for edge in snap:
            e=copy.deepcopy(edge);factor=Q(t)/T
            e['gain']=str(Q(e['gain'])*factor)
            if e['free']:
                e['gain_factor']=str(Q(e.get('gain_factor','1'))*factor)
            else:
                # fixed labels carry no shared variable; occurrence coefficient is fixed
                e['parameter']='fixed_average_'+digest([e['parameter'],e['gain']])
            edges.append(e)
    # Independent of snapshot ordering, including duplicate occurrences.
    edges.sort(key=canonical)
    c=copy.deepcopy(case);c.update(snapshots=[edges],durations=[str(T)])
    metadata = c.setdefault("metadata", {})
    metadata.update(aggregation="average", comparison_scope="exact_weighted_field_same_parameter_map",
                    averaging_durations=case["durations"].copy())
    if "window_event_ids" in metadata:
        metadata["window_event_ids"] = [[edge["raw_event_id"] for edge in edges]]
    c=validate(c)
    if integrated_terms(case)!=integrated_terms(c):raise AssertionError('averaging failed to preserve integrated parameterized field')
    return c


def integrated_terms(case):
    """Coefficient map of integrated drift, preserving variable labels and constants."""
    out=Counter()
    for snap,t in zip(case['snapshots'],case['durations']):
        for e in snap:
            label=e['parameter'] if e.get('free',True) else None
            coef=Q(t)*(Q(e.get('gain_factor','1')) if label is not None else Q(e['gain']))
            for h in e['head']:out[(tuple(e['tail']),h,label)]+=coef
    return out


def snapshot_signature(snap):
    return Counter((tuple(e['tail']),tuple(e['head'])) for e in snap)


def turnover(case):
    """Adjacent multiset Jaccard distance; duplicate events remain occurrences."""
    sig=[snapshot_signature(s) for s in case['snapshots']];ds=[]
    for a,b in zip(sig,sig[1:]):
        union=sum((a|b).values());ds.append(Q(union-sum((a&b).values()),union) if union else Q(0))
    return sum(ds,Q(0))/len(ds) if ds else Q(0)


def role_signature(case):
    return [(Counter(v for e in s for v in e['tail']),Counter(v for e in s for v in e['head']),
             [(len(e['tail']),len(e['head']),len(set(e['tail'])&set(e['head']))) for e in s]) for s in case['snapshots']]


def degree_null(case,seed,attempts_per_occurrence):
    c,audit=rewire(case,'degree',seed,0,swaps_per_occurrence=attempts_per_occurrence)
    if role_signature(case)!=role_signature(c):raise AssertionError('degree null violated exact role constraints')
    for a,b in zip(case['snapshots'],c['snapshots']):
        for e,f in zip(a,b):
            if any(e[k]!=f[k] for k in ('parameter','gain','free')):raise AssertionError('null altered coefficients')
    return c,audit


def mechanisms():
    """Analytic four-node cases; no hard-coded solver results."""
    def c(s,tag):
        return validate(dict(n=4,snapshots=s,durations=['1']*len(s),drivers=[],metadata={'source':'mechanism','family':tag}))
    yield 'separated_flux',c([[make_edge([0,1],[2],'a')],[make_edge([0,1],[3],'b')]],'separated_flux')
    yield 'role_reversal',c([[make_edge([0,1],[2],'a')],[make_edge([0,2],[3],'b')],[make_edge([0,3],[1],'c')]],'role_reversal')
    yield 'nonlinear_constraint',c([[make_edge([0,1],[2],'a'),make_edge([0,1,2],[3],'b')],[make_edge([0,1,2],[3],'c')]],'nonlinear_constraint')


def controlled_case(n,L,density,tail_fraction,head_fraction,renewal,seed,total_duration):
    """Factorial generator with exact occurrence counts and declared renewal.

    Every window has the same number of slots; a fixed fraction of slots is
    independently redrawn from the same cardinality class. Actual turnover is
    measured, not equated with the renewal control. Coupled random streams across
    factor cells keep the cardinality slot assignment and renewal order aligned.
    """
    import math
    if n<4 or L<2:raise ValueError('factorial network requires n>=4 and L>=2')
    M=math.ceil(Q(density)*n);q_count=int(Q(tail_fraction)*M);h_count=int(Q(head_fraction)*M)
    num_renew=int(Q(renewal)*M)
    if not all(0<=x<=M for x in (q_count,h_count,num_renew)):raise ValueError('invalid factor fraction')
    order=list(range(M));random.Random(seed_for(seed,'tail_slots')).shuffle(order);multi_t=set(order[:q_count])
    order=list(range(M));random.Random(seed_for(seed,'head_slots')).shuffle(order);multi_h=set(order[:h_count])
    prev=[];snaps=[]
    for k in range(L):
        order=list(range(M));random.Random(seed_for(seed,k,'renewal')).shuffle(order);renew=set(order[:num_renew])
        snap=[]
        for j in range(M):
            rng=random.Random(seed_for(seed,k,j,'edge'))
            q=1+int(j in multi_t);h=1+int(j in multi_h)
            if k and j not in renew:
                snap.append(copy.deepcopy(prev[j]));continue
            else:
                ids=rng.sample(range(n),q+h);T,H=ids[:q],ids[q:]
            # Repeated slot in unchanged windows has the same coefficient at
            # the fixed point. An unchanged slot retains its parameter label; a renewed slot gets a new label.
            gain=Q(random.Random(seed_for(seed,j,'weight')).choice([1,2,3]))
            snap.append(make_edge(T,H,f'w_{k}_{j}',gain))
        snaps.append(snap);prev=snap
    return validate(dict(n=n,snapshots=snaps,durations=[str(Q(total_duration)/L)]*L,drivers=[],metadata=dict(source='synthetic',family='factorial',seed=seed,tail_fraction_requested=str(tail_fraction),head_fraction_requested=str(head_fraction),renewal_requested=str(renewal),multi_tail_fraction_realized=str(Q(q_count,M)),multi_head_fraction_realized=str(Q(h_count,M)),renewal_slot_fraction_realized=str(Q(num_renew,M)))))


def sample_nodes(n,limit,seed):
    if limit<1:raise ValueError('positive sample size required')
    return sorted(random.Random(seed).sample(range(n),min(n,limit)))


def reference_sets(n,draws,fraction,seed):
    """Finite prespecified reference ensemble, not an exact population expectation."""
    if draws<1 or not 0<=Q(fraction)<1:raise ValueError('invalid reference design')
    size=min(n-1,int(Q(fraction)*n));rng=random.Random(seed)
    # Each draw is stored exactly, shared across paired models; duplicates are
    # retained with their designed multiplicity. For each i take the first size entries after excluding i.
    return [rng.sample(range(n),size+1) for _ in range(draws)]


def slot_parameter(c):
    # Freeze gain and parameter label by slot across all windows, even if the
    # interaction is redrawn. Hence renewal does not also change parameter freedom.
    c=copy.deepcopy(c)
    for snap in c['snapshots']:
        for j,e in enumerate(snap):e['parameter']='slot_'+str(j)
    c['metadata']['parameter_sharing']='slot_across_windows'
    return validate(c)
