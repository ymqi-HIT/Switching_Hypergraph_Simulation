"""V36 scheduling helpers. Scores and interrupted searches never prove exclusions."""
import copy
from .algebra import mandatory
from .model import ResourceLimit
from .v35_search import depth_extend, depth_profile


def activation_budget(cfg, case):
    # Extra effort is reserved for large, genuinely nonlinear systems.
    nonlinear = any(len(e['tail']) > 1 for s in case['snapshots'] for e in s)
    return cfg.get('v36_activation_seconds', 12) if nonlinear and case['n'] >= cfg.get('v36_large_n', 75) else cfg['screen_seconds']


def activation_search(case, cfg, budget):
    from .activation_minimum import activation_bounds
    nonlinear = any(len(e['tail']) > 1 for s in case['snapshots'] for e in s)
    cap = cfg.get('v36_activation_operations', 256000000) if nonlinear and case['n'] >= cfg.get('v36_large_n', 75) else cfg.get('v35_activation_max_operations', cfg['activation_operations'])
    # One continuous search: no repeated greedy seed construction or re-search
    # of already excluded layers when the operation allowance increases.
    return activation_bounds(case, budget, cap, reuse_closures=True, use_ilp=cfg.get('activation_use_ilp', True))


def prepared_activation(case):
    return [[(sum(1 << v for v in e['tail']), sum(1 << v for v in e['head'])) for e in snap] for snap in case['snapshots']]


def bitset_states(D, windows, budget):
    active = sum(1 << v for v in D)
    states = []
    for rules in windows:
        while True:
            budget.tick(1 + len(rules)); before = active
            for tails, heads in rules:
                if active & tails == tails:
                    active |= heads
            if active == before: break
        states.append(active)
    return states


def focused_config(cfg, seconds=6):
    from .v35_search import focused_config as old
    q = old(cfg, seconds)
    o = q['certificate']['v32_high_order']
    o.update(orders=[8,12,16,24], max_jet_trials=4, jet_seconds=min(2.5,seconds),
             v36_order_first=True, v36_retain_minors=True, completion_hint=0)
    return q


def depth_candidate(case, size, budget):
    """Rebuild all optional nodes, even at the screen witness cardinality."""
    return depth_extend(case, mandatory(case), size, budget)


def screen_layer(case, cardinality, passes, budget):
    """Complete activation-trap partition, followed by exact screen predicate.

    Return an exact-cardinality screen witness, or None ONLY if every branch
    has been excluded. A timeout is propagated. The trap is a failing closure
    superset; any feasible extension must select at least one vertex outside
    it. Branch on the first selected vertex of this cut, partitioning all
    extensions. Once activation is complete, enumerate all exact-size
    completions and apply the original point/declared incidence predicate.
    """
    import itertools
    from .activation_minimum import _bits, _closure
    n=case['n']; full=(1<<n)-1
    must=sum(1<<v for v in mandatory(case));windows=prepared_activation(case)
    stack=[(must,full^must)];cache={}
    def close(mask):
        if mask not in cache:
            value=_closure(mask,windows,budget)
            if len(cache)>=100000:cache.clear()
            cache[mask]=value
        return cache[mask]
    while stack:
        budget.tick();chosen,available=stack.pop()
        remaining=cardinality-chosen.bit_count()
        if remaining<0 or available.bit_count()<remaining:continue
        first,reached=close(chosen)
        if reached==full:
            for extra in itertools.combinations(_bits(available),remaining):
                budget.tick();mask=chosen|sum(extra)
                D=[bit.bit_length()-1 for bit in _bits(mask)]
                if passes(D):return D
            continue
        if not remaining or close(chosen|available)[1]!=full:continue
        failed=first
        for bit in _bits(available&~failed):
            if close(failed|bit)[1]!=full:failed|=bit
        cut=available&~failed;branches=[]
        for bit in _bits(cut):
            available^=bit;branches.append((chosen|bit,available))
        stack.extend(reversed(branches))
    return None


def prepared_support(windows):
    """One column per (window, tail monomial), with positive support union."""
    groups=[]
    for rules in windows:
        group={}
        for tail,head in rules:group[tail]=group.get(tail,0)|head
        groups.append(tuple(group.items()))
    return groups


def support_full(n,D,masks,groups,budget):
    """Exact bipartite matching test for full row support (necessary only).

    Positive gains imply no cancellation of a nonzero support entry, even
    with parameter sharing. A failed matching proves an incidence upper
    bound below full rank; a successful matching is NOT a rank proof.
    """
    free=((1<<n)-1)^sum(1<<v for v in D)
    target=free.bit_count()
    if not target:return True
    cols=[h&free for state,group in zip(masks,groups) for t,h in group if state&t==t and h&free]
    budget.tick(1+len(cols))
    if len(cols)<target:return False
    union=0
    for col in cols:union|=col
    if union!=free:return False
    cols.sort(key=int.bit_count);owner={};used=0
    def augment(j,seen):
        budget.tick();mask=cols[j]&~seen[0]
        while mask:
            bit=mask&-mask;mask^=bit
            if bit&seen[0]:continue
            seen[0]|=bit
            if bit not in owner or augment(owner[bit],seen):
                owner[bit]=j;return True
        return False
    for j,col in enumerate(cols):
        fresh=col&~used
        if fresh:
            bit=fresh&-fresh;owner[bit]=j;used|=bit
        elif augment(j,[0]):
            used=0
            for bit in owner:used|=bit
        if len(owner)==target:return True
    return False


def screen_budget(cfg,case):
    """Broadcast-heavy large systems get additional LOWER search, within parent budget."""
    mixed=any(len(e['tail'])>1 for s in case['snapshots'] for e in s)
    broadcast=any(len(e['head'])>1 for s in case['snapshots'] for e in s)
    return cfg.get('v36_broadcast_screen_seconds',18) if mixed and broadcast and case['n']>=cfg.get('v36_large_n',75) else cfg['screen_seconds']
