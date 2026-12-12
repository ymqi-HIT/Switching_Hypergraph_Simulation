"""Budgeted structural proposals. No score in this module proves a rank or a minimum.

Depth is a lower bound on the order of the first possible nonzero state
coefficient along small-amplitude inputs, for the positive, square-free,
zero-initial-state polynomial model. Saturation at cap+1 is intentional:
we need only distinguish orders through cap. A finite depth is not a rank
certificate (and a large depth is NOT an infeasibility certificate).
"""
import itertools, math, random
from .model import ResourceLimit
from .algebra import mandatory


def screen_task(cfg,c,scope):
    return dict(rank_scope='point' if scope=='point' else 'generic',
                activation_operations=cfg['activation_operations'],greedy_limit=c['n'],
                activation_use_ilp=cfg.get('activation_use_ilp', True),
                enum_cap=cfg.get('screen_layer_enumeration_cap',cfg['family_cap']),
                **({'bitset_screen':True,'trap_screen':True} if cfg.get('v36_revision') else {}))


def activation_search(c,cfg,budget):
    from .activation_minimum import activation_bounds
    base=cfg['activation_operations'];cap=max(base,cfg.get('v35_activation_max_operations',base))
    # Escalate only if the inexpensive pass leaves an unresolved activation gap.
    best=activation_bounds(c,budget,base,use_ilp=cfg.get('activation_use_ilp', True))
    while base<cap and best['lower']<best['upper']:
        try:
            budget.tick();base=min(cap,base*4)
            z=activation_bounds(c,budget,base,use_ilp=cfg.get('activation_use_ilp', True))
            if (z['lower'],-z['upper'])>(best['lower'],-best['upper']):best=z
        except ResourceLimit:break
    return best


def depth_profile(case,D,budget,cap=64):
    if type(cap) is not int or cap<1:raise ValueError('invalid depth cap')
    n=case['n'];D=set(D);depth=[1 if v in D else cap+1 for v in range(n)]
    for snap in case['snapshots']:
        while True:
            budget.tick(1+len(snap));changed=False
            for e in snap:
                d=min(cap+1,sum(depth[v] for v in e['tail']))
                for h in e['head']:
                    if d<depth[h]:depth[h]=d;changed=True
            if not changed:break
    return depth


def depth_score(depth,order=8):
    return (sum(v>2*order for v in depth),sum(v>order for v in depth),sum(depth))


def depth_extend(case,D,b,budget,order=8):
    D=set(D);n=case['n']
    if not len(D)<=b<=n:raise ValueError('invalid augmentation budget')
    while len(D)<b:
        budget.tick()
        v=min((v for v in range(n) if v not in D),key=lambda v:(depth_score(depth_profile(case,D|{v},budget),order),v))
        D.add(v)
    return sorted(D)


def missing_proposals(case,D,missing,b,seed,budget,cap=32):
    """Enumerate/sample combinations of missing pivot rows without materializing huge layers."""
    D=set(D);pool=sorted(set(missing)-D);k=b-len(D)
    if not 0<k<=len(pool):return
    rng=random.Random(seed);count=math.comb(len(pool),k)
    if count<=cap:
        seq=list(itertools.combinations(pool,k));rng.shuffle(seq)
    else:
        seq=(tuple(sorted(rng.sample(pool,k))) for _ in range(cap*3))
    seen=set()
    for extra in seq:
        budget.tick()
        if extra in seen:continue
        seen.add(extra);yield sorted(D|set(extra))
        if len(seen)>=cap:break


def focused_config(cfg,seconds=3):
    import copy
    q=copy.deepcopy(cfg);q['candidate_seconds']=min(seconds,cfg['candidate_seconds']);q['parameter_draws']=1
    q['certificate']['modules']=[]
    o=q['certificate']['v32_high_order'];o.update(orders=[8,12],initial_order=8,max_jet_trials=2,jet_seconds=min(2.5,seconds),taylor_draws=0,completion_hint=0,min_pulse_pieces=2)
    return q


def missing_swaps(case,D,missing,seed,budget,cap=16):
    """Same-cardinality proposals, not coordinate-completion certificates.
    Keep mandatory drivers; swap a nonmandatory source for a missing row.
    """
    D=set(D);rem=sorted(D-mandatory(case));add=sorted(set(missing)-D)
    pairs=list(itertools.product(rem,add));random.Random(seed).shuffle(pairs)
    for old,new in pairs[:cap]:
        budget.tick();yield sorted((D-{old})|{new})
