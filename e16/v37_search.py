"""Budgeted V37 search policies. All proposals and costs are heuristic only.
Strict exclusions and feasible incumbents continue to use the V36 proof paths.
No rule depends on a benchmark seed, row, node label, or archived witness.
"""
import itertools, math, random, os, json, time, copy
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from .model import ResourceLimit, seed_for, digest, dynamic_hash
from .algebra import mandatory
from .v35_search import depth_profile, depth_score

_stage=ContextVar('v37_stage',default='candidate')

@contextmanager
def stage(name):
    token=_stage.set(name)
    try:yield
    finally:_stage.reset(token)


def event(kind,**fields):
    """Optional process-local audit ledger; never a mathematical certificate."""
    path=os.environ.get('E16_V37_LEDGER')
    if path:
        row=dict(event=kind,stage=_stage.get(),monotonic=time.monotonic(),**fields)
        with open(path,'a',encoding='utf-8') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')


# Process-local, completed exact witness certificates only. Never cache a
# timeout or treat a failed witness as a rejection of a driver set.
_witness_cache=OrderedDict()

def jet_cached(case,w,order,cap,feedback,budget,fn):
    budget.tick();key=(dynamic_hash(case),digest(w),int(order),int(cap),bool(feedback))
    enabled=not os.environ.get('V31_NO_CACHE')
    if enabled and key in _witness_cache:
        _witness_cache.move_to_end(key)
        event('witness_cache_hit',case_sha256=key[0],witness_sha256=key[1],jet_order=order,feedback=feedback)
        return copy.deepcopy(_witness_cache[key])
    z=fn(budget)
    if enabled and z is not None:
        _witness_cache[key]=copy.deepcopy(z)
        if len(_witness_cache)>64:_witness_cache.popitem(last=False)
    return z


class AttemptLedger:
    """Scheduling ledger, NOT an exclusion proof. New seed/config or a larger
    granted budget permits revisits. Strict results are still replayed."""
    def __init__(self):self.rows={}
    def available(self,key,seconds):
        old=self.rows.get(key)
        return old is None or (not old[1] and seconds>old[0]*1.25+.05)
    def record(self,key,seconds,terminal):
        old=self.rows.get(key,(0.,False));self.rows[key]=(max(seconds,old[0]),terminal or old[1])


def summarize_ledger(path):
    from collections import Counter,defaultdict
    counts=Counter();seconds=defaultdict(float);statuses=Counter()
    for line in open(path,encoding='utf-8'):
        row=json.loads(line);kind=row['event'];counts[kind]+=1
        if 'elapsed_seconds' in row and kind in ('candidate_end','certificate_attempt','neighborhood_slice','phase_end'):
            seconds[kind]+=row['elapsed_seconds']
        if kind=='certificate_attempt':statuses[row['status']]+=1
    # Candidate time contains certificate time. Do not add overlapping totals.
    return dict(counts=dict(counts),inclusive_seconds=dict(seconds),certificate_status=dict(statuses),note='inclusive timers overlap; not additive')


def continue_activation_bounds(case,prior,budget,operations,target):
    """Resume at the first unproved cardinality of each component.
    The prior proof is same-run (or an independently replayed paired point
    proof). Only an entirely exhausted layer increments the lower bound.
    An interrupted layer restarts on a later slice; no persisted DFS stack.
    Replay checks the retained cut-supported bound and the stronger DFS layer independently.
    """
    from .activation_minimum import _components,_bits,_closure,_find_seeds
    if prior.get('kind')!='ordered_activation_seed_bounds' or prior.get('case_sha256')!=dynamic_hash(case):raise ValueError('activation continuation identity')
    record=copy.deepcopy(prior);components=_components(case,budget)
    if len(components)!=len(record['components']):raise ValueError('activation continuation components')
    search=budget.branch(None);search.limit=int(operations)
    try:
        for component,row in zip(components,record['components']):
            full,must,windows=component;vertices=[b.bit_length()-1 for b in _bits(full)]
            seeds=sum(1<<v for v in row['seeds'])
            if row['vertices']!=vertices or not max(1,must.bit_count())<=row['lower']<=len(row['seeds']) or seeds&~full or _closure(seeds,windows,search)[1]!=full:raise ValueError('activation continuation invalid row')
            cache={}
            while row['lower']<len(row['seeds']) and sum(r['lower'] for r in record['components'])<target:
                witness=_find_seeds(component,row['lower'],search,cache)
                if witness is None:
                    if 'ilp_cuts' in row and 'ilp_lower' not in row:
                        # Older rows have no independent cut bound to retain.
                        row.pop('ilp_cuts')
                    row['lower']+=1
                else:
                    row['seeds']=[b.bit_length()-1 for b in _bits(witness)];break
            if sum(r['lower'] for r in record['components'])>=target:break
    except ResourceLimit:pass
    record['lower']=sum(r['lower'] for r in record['components']);record['upper']=sum(len(r['seeds']) for r in record['components'])
    if not prior['lower']<=record['lower']<=record['upper']<=prior['upper']:raise AssertionError('activation continuation lost proof')
    return record


def mixed(case):
    orders={len(e['tail']) for s in case['snapshots'] for e in s}
    return 1 in orders and any(k>1 for k in orders)


def shallow(case,budget,threshold=4):
    # A cheap structural scheduling signal, not a controllability assertion.
    return mixed(case) and max(depth_profile(case,case['drivers'],budget,cap=threshold))<=threshold


def portfolio(case,orders,pieces,attempt_id,opt,budget):
    """Interleave order and witness diversity; preserve V36 deep-first lane.
    Entries (order,pieces,witness index) specify distinct exact rational tests.
    """
    if not orders:return []
    limit=int(opt.get('max_jet_trials',3));preferred=orders[0]
    low=4 if 4 in orders else min(orders)
    rich=max(pieces,4)
    if shallow(case,budget):
        seq=[(low,rich,attempt_id),(low,rich+1,attempt_id+1),(low,rich,attempt_id+2),
             (preferred,pieces,attempt_id)]
        seq += [(q,rich,attempt_id) for q in orders if q!=low]
    else:
        # Retain established high-order progression, including the alternate
        # witness of V36, rather than forcing low-order on deep cascades.
        seq=[(q,pieces,attempt_id) for q in orders[:limit]]
        if opt.get('alternate_jet',True):seq.append((preferred,pieces+1,attempt_id+1))
    return list(dict.fromkeys(seq))[:limit+1]


def _tarjan_cyclic_count(edges):
    adj = {}
    self_loops = set()
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set())
        if u == v:
            self_loops.add(u)
    index_counter = 0
    indices, lowlink, on_stack, stack = {}, {}, set(), []
    cyclic = 0
    for start in adj:
        if start in indices:
            continue
        call_stack = [(start, iter(adj[start]))]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(adj[w])))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1 or comp[0] in self_loops:
                        cyclic += len(comp)
    return cyclic


def feedback_cycles(case,D,budget):
    """Number of cyclic vertices after removal of driven incoming linear arcs (pure Python)."""
    D=set(D);total=0
    for snap in case['snapshots']:
        budget.tick(1+len(snap))
        edges = [(e['tail'][0],h) for e in snap if len(e['tail'])==1 for h in e['head'] if h not in D]
        total += _tarjan_cyclic_count(edges)
    return total


def neighborhood(case,D,lo,seed,budget,cap=160,paired=True,feedback=True):
    """Bounded deterministic neighborhood; mixed cardinalities and diversity.
    Screen failures here only prune PROPOSALS, never raise a minimum bound.
    Generic scope may still explore other paths (point support is heuristic).
    """
    from .v36_search import prepared_activation,prepared_support,bitset_states,support_full
    n=case['n'];D=set(D);must=mandatory(case);rem=sorted(D-must);rng=random.Random(seed)
    rng.shuffle(rem);windows=prepared_activation(case);groups=prepared_support(windows)
    singles=[tuple([v]) for v in rem] if len(D)>lo else []
    pairs=[]
    if paired and len(D)-2>=lo and len(rem)>=2:
        if math.comb(len(rem),2)<=cap*4:pairs=list(itertools.combinations(rem,2))
        else:
            pairs=sorted({tuple(sorted(rng.sample(rem,2))) for _ in range(cap*4)})[:cap*2]
        rng.shuffle(pairs)
    # Reserve room for both sizes and a few net-minus-one exchange proposals.
    # Enumerate all small neighborhoods, sample large ones deterministically.
    seq=[]
    for a,b in itertools.zip_longest(pairs[:cap//2],singles[:cap//2]):
        if a is not None:seq.append(sorted(D-set(a)))
        if b is not None:seq.append(sorted(D-set(b)))
    if paired and pairs and len(D)>lo:
        adds=sorted(set(range(n))-D);rng.shuffle(adds)
        seq.extend(sorted((D-set(pair))|{v}) for pair,v in zip(pairs[:max(1,cap//8)],adds))
    ranked=[];seen=set()
    for P in seq[:cap]:
        budget.tick();key=tuple(P)
        if key in seen:continue
        seen.add(key);states=bitset_states(P,windows,budget)
        if states[-1]!=(1<<n)-1 or not support_full(n,P,states,groups,budget):continue
        cy=feedback_cycles(case,P,budget) if feedback else 0
        d=depth_score(depth_profile(case,P,budget),4)
        ranked.append((cy,d,rng.random(),P))
    # Pareto-style cardinality lanes, cycling through two-node and one-node
    # reductions so a tied score or a difficult size cannot starve the other.
    by_size={k:iter(sorted([r for r in ranked if len(r[3])==k])) for k in sorted({len(r[3]) for r in ranked})}
    while by_size:
        for k in list(by_size):
            item=next(by_size[k],None)
            if item is None:del by_size[k]
            else:yield item[3]


def neighborhood_config(cfg,seconds,attempt=0):
    import copy
    from .v36_search import focused_config
    q=focused_config(cfg,seconds);o=q['certificate']['v32_high_order']
    o.update(orders=[4,8,12,16,24],initial_order=4,max_jet_trials=2,
             jet_seconds=min(3,seconds),v37_portfolio=cfg.get('v37_portfolio',True),witness_attempt=attempt)
    q['candidate_seconds']=min(seconds,cfg['candidate_seconds']);q['parameter_draws']=1
    return q
