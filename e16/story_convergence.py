"""Proof-backed mechanism families and exact fixed-point rank decomposition.

The formula oracle is deliberately limited to regenerated positive-coefficient
families. No general hypergraph is classified by these formulae.
"""
from __future__ import annotations
from fractions import Fraction as Q
from collections import Counter
import itertools
import random
from .model import validate, with_drivers, dynamic_hash, seed_for, Budget, read_json
from .design import make_edge, reorder
from .story_networks import average
from .algebra import activation, mandatory, prepare_point_columns, RationalColumnSpace, screen


def family_case(spec):
    kind=spec['family']; n=spec['n']; S=[[],[]]
    def edge(k,t,h):
        S[k].append(make_edge(t,h,f'p_{k}_{len(S[k])}',1+(len(S[k])%3)))
    if kind=='role_reversal_blocks':
        if n<4 or n%4:raise ValueError('role reversal requires independent four-node blocks')
        S=[[],[],[]]
        for o in range(0,n,4):
            for k in range(3):edge(k,[o,o+1+k],[o+1+(k+1)%3])
    elif kind=='broadcast_split':
        q=spec['sources'];g=spec['groups'];h=n-q
        if not 1<=q<n or not 1<=g<=h:raise ValueError('invalid broadcast design')
        S=[[] for _ in range(g)]
        for k in range(g):edge(k,list(range(q)),list(range(q+k,n,g)))
    elif kind in ('causal_hub','linear_bottleneck'):
        q=1 if kind=='linear_bottleneck' else (n-1)//2
        if n<q+3 or (kind=='causal_hub' and q<2):raise ValueError('invalid bottleneck design')
        b=q;edge(0,list(range(min(q,2))),[b])
        for j,v in enumerate(range(q+1,n)):
            edge(1,[b] if q==1 else [j%q,b],[v])
        # Linear baseline uses a chain of length two, plus isolated nodes.
        # Multiple outputs with the same tail would instead introduce broadcast locks.
        if q==1:
            S[1]=[];edge(1,[b],[2])
    elif kind in ('constraint_separated','balanced_modules','constraint_repeated'):
        if kind=='balanced_modules':
            if n%9:raise ValueError('balanced modules require multiples of nine')
            for o in range(0,n,9):
                edge(0,[o,o+1],[o+2]);edge(1,[o,o+1],[o+3])
                edge(0,[o+4,o+6],[o+7]);edge(0,[o+5,o+6],[o+8]);edge(1,[o+4,o+5],[o+6])
        else:
            if n%4:raise ValueError('constraint modules require multiples of four')
            for o in range(0,n,4):
                edge(0,[o,o+1],[o+2]);edge(1,[o,o+1,o+2],[o+3])
                if kind=='constraint_repeated':edge(0,[o,o+1,o+2],[o+3])
    else:raise ValueError('unknown analytical family')
    c=validate(dict(n=n,drivers=[],snapshots=S,durations=[str(k+1) for k in range(len(S))],metadata={'source':'mechanism','family':kind,'analytic_spec':dict(spec)}))
    return c


def family_model(spec,mode):
    c=family_case(spec)
    if mode=='static':return average(c)
    if mode=='reverse':return reorder(c,list(reversed(range(len(c['snapshots'])))))
    if mode=='original':return c
    if spec['family']=='role_reversal_blocks' and mode.startswith('order_'):
        return reorder(c,[int(v) for v in mode.split('_')[1:]])
    raise ValueError('invalid mechanism mode')


def analytic_family(case,spec,mode,budget):
    expected=family_model(spec,mode)
    if dynamic_hash(with_drivers(case,[]))!=dynamic_hash(expected):raise ValueError('analytic case identity mismatch')
    n=case['n'];kind=spec['family'];p=[Q(0)]*n
    # A witness minimum set, one representative per independent product factor.
    D=set();factors=[]
    def fixed(nodes):
        for v in nodes:p[v]=Q(1);D.add(v)
    def omit_one(nodes):
        nodes=list(nodes);s=len(nodes)
        for v in nodes:p[v]=Q(s-1,s)
        D.update(nodes[1:]);factors.append(s)
    if kind=='role_reversal_blocks':
        # Independent four-node blocks (NOT a shared hub). Each hub has its
        # own input, so terminal sensitivities factor blockwise. A shared hub
        # would couple downstream fluxes and cannot justify this product law.
        for o in range(0,n,4):
            budget.tick();fixed([o]);triangle=set(range(o+1,o+4));eligible=[]
            for v in sorted(triangle):
                if mode=='static':eligible.append(v);continue
                active={o,v}
                for snap in case['snapshots']:
                    for e in snap:
                        if set(e['head'])<=triangle and set(e['tail'])<=active:
                            active.update(e['head'])
                if len(active)==4:eligible.append(v)
            if not eligible:raise AssertionError('triangle has no feasible seed')
            D.add(eligible[0]);factors.append(len(eligible))
            for v in eligible:p[v]=Q(1,len(eligible))
    elif kind=='broadcast_split':
        q=spec['sources'];g=spec['groups'];fixed(range(q))
        if mode=='static':omit_one(range(q,n))
        else:
            for k in range(g):omit_one(range(q+k,n,g))
    elif kind=='causal_hub':
        q=(n-1)//2;fixed(range(q));
        # For even n, one source would serve two heads, sharing a tail column.
        # Use disjoint output groups indexed by source; each group needs all but one driven.
        for j in range(q):omit_one(range(q+1+j,n,q))
        if mode=='reverse':fixed([q])
    elif kind=='linear_bottleneck':
        fixed([0]);fixed(range(3,n))
        if mode!='static':
            # With only a driven, forward order freezes b in the second
            # window, so c(T)=gain_G*duration_G*b(T). Reverse order leaves
            # c(T)=0. Both have one missing direction; driving b OR c is
            # sufficient (and the two minimum sets have equal weight).
            p[1]=p[2]=Q(1,2);D.add(1);factors.append(2)
    elif kind in ('constraint_separated','constraint_repeated'):
        for o in range(0,n,4):
            budget.tick();fixed([o,o+1])
            if mode=='static' or (mode=='reverse' and kind=='constraint_repeated'):
                omit_one([o+2,o+3])
            elif mode=='reverse':
                # z or w must be driven; either works
                omit_one([o+2,o+3])
    elif kind=='balanced_modules':
        for o in range(0,n,9):
            budget.tick();fixed([o,o+1,o+4,o+5])
            if mode=='static':omit_one([o+2,o+3])
            if mode=='original':fixed([o+6])
    else:raise ValueError(kind)
    import math
    if sum(p)!=len(D):raise AssertionError('family membership count')
    return {'case_sha256':dynamic_hash(case),'minimum':len(D),'drivers':sorted(D),'family_count':math.prod(factors),
            'p':[str(x) for x in p],'roles':['essential' if x==1 else 'excluded' if x==0 else 'interchangeable' for x in p],
            'spec':spec,'mode':mode,'scope':'all_positive_declared_parameters_and_durations_on_verified_family'}


def decomposition(case,D,budget,prepared=None,static=None,static_prepared=None):
    """All ranks use the same undriven rows; G-L is the upper-bound difference."""
    D=set(D);n=case['n'];static=average(case) if static is None else static
    ps=prepare_point_columns(case,budget) if prepared is None else prepared
    pa=prepare_point_columns(static,budget) if static_prepared is None else static_prepared
    sw=activation(case,D,budget);av=activation(static,D,budget)
    if not sw[-1]<=av[-1]:raise AssertionError('activation inclusion violated')
    rows={v:j for j,v in enumerate(i for i in range(n) if i not in D)}
    def rank(blocks,states):
        def cols():
            for block,state in zip(blocks,states):
                for tail,col in block:
                    budget.tick()
                    if tail<=state:yield {rows[v]:q for v,q in col.items() if v in rows}
        return RationalColumnSpace(len(rows),budget).add_columns(cols())
    ref=rank(ps,[av[-1]]*len(ps));a=rank(pa,av);s=rank(ps,sw)
    ua=len(D)+a;us=len(D)+s
    if min(ref-a,ref-s)<0 or ua>len(av[-1]) or us>len(sw[-1]):raise AssertionError('column-space containment violated')
    return dict(drivers=sorted(D),rank_ref=ref,rank_static=a,rank_switch=s,G_rank=ref-a,L_rank=ref-s,upper_static=ua,upper_switch=us,upper_difference=us-ua,active_static=len(av[-1]),active_switch=len(sw[-1]),activation_loss=len(av[-1])-len(sw[-1]))


def probe(case,task,budget):
    """Independent fixed-size references plus mandatory-only; exact for each reference."""
    n=case['n'];spec=task['probe'];must=mandatory(case);free=sorted(set(range(n))-must)
    a=average(case);ps=prepare_point_columns(case,budget);pa=prepare_point_columns(a,budget)
    rng=random.Random(spec['seed']);rows=[]
    explicit=spec.get('references')
    if explicit is None:
        explicit=[]
        for j in range(spec['draws']+1):
            D=must if j==0 else must|set(rng.sample(free,min(len(free),int(Q(spec['fraction'])*n))))
            explicit.append(dict(reference=j,drivers=sorted(D)))
    evaluated={}
    for j,ref in enumerate(explicit):
        budget.tick();D=ref['drivers']
        if ref['reference']!=j or D!=sorted(set(D)) or any(type(v) is not int or not 0<=v<n for v in D):raise ValueError('invalid frozen probe reference')
        if 'references' in spec:
            if (type(ref.get('draw')) is not int or ref['draw']<0 or type(ref.get('extra_budget')) is not int or ref['extra_budget']<0 or type(ref.get('reference_required_count')) is not int or ref['reference_required_count']<0 or len(D)!=ref['extra_budget']+ref['reference_required_count']):raise ValueError('invalid controlled budget metadata')
        row=dict(ref)
        key=tuple(D)
        if key not in evaluated:evaluated[key]=decomposition(case,D,budget,ps,a,pa)
        row.update(evaluated[key])
        if 'references' in spec:row['missing_mandatory']=len(must-set(D))
        rows.append(row)
    windows=Counter(t for block in ps for t,_ in block);cross=sum(v>1 for v in windows.values())
    minima=None
    if n<=spec['exact_screen_max_n']:
        minima={}
        for name,c,prep in [('static',a,pa),('switch',case,ps)]:
            act_min=inc_min=None;visited=0
            for k in range(len(must),n+1):
                for optional in itertools.combinations(free,k-len(must)):
                    budget.tick();D=must|set(optional);visited+=1
                    states=activation(c,D,budget)
                    if len(states[-1])<n:continue
                    if act_min is None:act_min=k
                    if screen(c,D,budget,prepared=prep,states=states)['rho_upper']==n:
                        inc_min=k;break
                if inc_min is not None:break
            if inc_min is None:raise AssertionError('all-node feasibility missing')
            minima[name]={'m_act':act_min,'m_inc':inc_min,'visited':visited}
        if minima['static']['m_act']>minima['switch']['m_act']:raise AssertionError('minimum activation ordering')
    return dict(case_sha256=dynamic_hash(case),references=rows,mandatory_count=len(must),distinct_tails=len(windows),repeated_window_tails=cross,screen_minima=minima,scope='fixed_realization_rank_upper_bounds_not_terminal_dimensions')


def coupled_case(n,links,seed):
    """Nested genuine cross-module interactions, with no inherited truth labels."""
    if n%9 or n<18 or links<0:raise ValueError('mixed design requires at least two 9-node blocks')
    c=family_case({'family':'balanced_modules','n':n});rng=random.Random(seed)
    for j in range(links):
        a,b=rng.sample(range(n//9),2);tail=rng.sample(range(9*a,9*a+9),2);head=rng.sample(range(9*b,9*b+9),1);k=rng.randrange(2)
        c['snapshots'][k].append(make_edge(tail,head,f'cross_{j}',rng.choice([1,2,3])))
    c['metadata']={'source':'synthetic','family':'mixed_coupled','links':links,'seed':seed}
    return validate(c)
