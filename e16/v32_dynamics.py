"""Matched reference trajectories, independent of selected optimal drivers.
All numerical features are conditional descriptors, not mathematical bounds.
Use common physical control grid (union of dwell boundaries), common amplitude
values by node and interval, and prespecified reference sets/marginal nodes.
"""
from fractions import Fraction as Q
from itertools import accumulate
import math,random
from .model import seed_for,with_drivers,ResourceLimit,digest
from .v32_sensitivity import safe_score,linear_acyclic


def matched_grid(models):
    ends=[list(accumulate(map(Q,c['durations']))) for c in models.values()]
    if len({e[-1] for e in ends})!=1:raise ValueError('matched total time')
    bounds=sorted({Q(0),*(t for e in ends for t in e)})
    # Split every physical interval into two equal pulses, shared by all models.
    return sorted(set(bounds)|{(a+b)/2 for a,b in zip(bounds,bounds[1:])})


def witness_on_grid(c,D,grid,seed):
    w=[];end=Q(0);j=0
    for dt in map(Q,c['durations']):
        end+=dt;win=[]
        while j<len(grid)-1 and grid[j+1]<=end:
            amp=[str(Q(random.Random(seed_for(seed,j,v)).choice([-3,-2,-1,1,2,3]),32)) for v in D]
            win.append(dict(length=str(grid[j+1]-grid[j]),amplitudes=amp));j+=1
        if not win or grid[j]!=end:raise ValueError('grid alignment')
        w.append(win)
    return w


def design(models,cfg,seed):
    n=models['original']['n'];o=cfg['v32_dynamic_features'];grid=matched_grid(models);rows=[]
    for b in sorted({max(1,min(n-1,math.ceil(Q(x)*n))) for x in cfg['budget_fractions']}):
        for j in range(o['draws']):
            rng=random.Random(seed_for(seed,b,j,'reference'));D=sorted(rng.sample(range(n),b));free=sorted(set(range(n))-set(D));vs=sorted(rng.sample(free,min(len(free),o.get('marginal_nodes',4))))
            rows.append(dict(b=b,draw=j,drivers=D,marginal_nodes=vs,seed=seed_for(seed,b,j,'pulse')))
    return grid,rows


def compute(models,cfg,budget,seed,save):
    from .fixed_amplitude import amplitude_jet,degree_bound
    o=cfg['v32_dynamic_features'];grid,refs=design(models,cfg,seed);out=dict(grid=list(map(str,grid)),design=refs,rows=[]);save(out)
    # Interleave modes and prioritize baseline reference trajectories before marginal probes.
    schedule=[]
    for r in refs:
        modes=list(models);shift=(r['draw']+r['b'])%len(modes);modes=modes[shift:]+modes[:shift]
        for v in [None]+r['marginal_nodes']:
            for m in modes:schedule.append((r,m,v))
    schedule.sort(key=lambda x:x[2] is not None)
    if cfg.get('v34_revision'):
        from .v34_resources import remaining
        # Score all baseline references first, then attempt certificates, then
        # marginal scores. Missing rows are explicit in report and replay.
        baseline=[x for x in schedule if x[2] is None];marginals=[x for x in schedule if x[2] is not None]
        cap=remaining(budget,60 if budget.seconds is None else budget.seconds)
        work={}
        def score_rows(items,part):
            for i,(r,m,v) in enumerate(items):
                try:
                    part.tick();D=sorted(r['drivers']+([v] if v is not None else []));p=with_drivers(models[m],D);w=witness_on_grid(p,D,grid,r['seed']);rec=dict(mode=m,b=r['b'],draw=r['draw'],node=v,drivers=D,score=None,jet=None);out['rows'].append(rec);save(out)
                    work[r['b'],r['draw'],m,v]=(rec,p,w)
                    sc=safe_score(p,w,part.branch(min(o['seconds'],remaining(part)/(len(items)-i))))
                    if sc is not None:rec['score']={k:sc[k] for k in ('rank','sigma_min','logdet','head','tail','score_scope')}
                    save(out)
                except ResourceLimit:break
        score_rows(baseline,budget.branch(cap*.35))
        part=budget.branch(cap*.45)
        for i,(r,m,v) in enumerate(baseline):
            item=work.get((r['b'],r['draw'],m,v))
            if item is None:continue
            rec,p,w=item
            try:
                local=part.branch(min(o['jet_seconds'],remaining(part)/(len(baseline)-i)))
                if linear_acyclic(p) and any(len(e['tail'])>1 for s in p['snapshots'] for e in s):
                    orders=[x for x in o['jet_orders'] if degree_bound(p,x)<=4096]
                    if orders:rec['jet']=amplitude_jet(p,w,max(orders),local,4096,orders,rank_strategy="row_precision");save(out)
            except (ResourceLimit,OverflowError):pass
            if cfg.get('v33_feedback_profiles') and r['draw']==0:
                from .v33_feedback import acyclic,reduced,certify
                try:
                    if acyclic(p):
                        orders=[x for x in o['jet_orders'] if degree_bound(reduced(p),x)<=4096]
                        if orders:rec['feedback_jet']=certify(p,w,max(orders),part.branch(min(o['jet_seconds'],remaining(part)/(len(baseline)-i))),4096,orders);save(out)
                except (ResourceLimit,OverflowError,ValueError):pass
        score_rows(marginals,budget)
        return out
    for r,m,v in schedule:
        c=models[m]
        budget.tick();D=sorted(r['drivers']+([v] if v is not None else []));p=with_drivers(c,D);w=witness_on_grid(p,D,grid,r['seed']);rec=dict(mode=m,b=r['b'],draw=r['draw'],node=v,drivers=D,score=None,jet=None);out['rows'].append(rec)
        score=safe_score(p,w,budget.branch(o['seconds']))
        if score is not None:rec['score']={k:score[k] for k in ('rank','sigma_min','logdet','head','tail','score_scope')}
        save(out)
        if v is None and linear_acyclic(p) and any(len(e['tail'])>1 for s in p['snapshots'] for e in s):
            orders=[x for x in o['jet_orders'] if degree_bound(p,x)<=4096]
            # Lower-order profiles are computed from one retained coefficient tensor.
            if orders:
                try:rec['jet']=amplitude_jet(p,w,max(orders),budget.branch(o['jet_seconds']),4096,orders,rank_strategy="row_precision")
                except (ResourceLimit,OverflowError):pass
        if cfg.get('v33_feedback_profiles') and v is None and r['draw']==0:
            from .v33_feedback import acyclic,reduced,certify
            if acyclic(p):
                orders=[x for x in o['jet_orders'] if degree_bound(reduced(p),x)<=4096]
                if orders:
                    try:rec['feedback_jet']=certify(p,w,max(orders),budget.branch(o['jet_seconds']),4096,orders)
                    except (ResourceLimit,OverflowError,ValueError):pass
        save(out)
    return out


def replay(models,cfg,seed,out,budget):
    import numpy as np
    from .v32_sensitivity import numerical_score
    from .certificates import verify
    from .fixed_amplitude import degree_bound
    grid,refs=design(models,cfg,seed)
    if out['grid']!=list(map(str,grid)) or out['design']!=refs:raise ValueError('changed matched trajectory design')
    lookup={(r['b'],r['draw']):r for r in refs};seen=set()
    for r in out['rows']:
        k=(r['b'],r['draw'],r['mode'],r['node']);budget.tick()
        if k in seen:raise ValueError('duplicate trajectory row')
        seen.add(k);ref=lookup[k[:2]];v=r['node']
        if v is not None and v not in ref['marginal_nodes']:raise ValueError('unplanned marginal node')
        D=sorted(ref['drivers']+([v] if v is not None else []));p=with_drivers(models[r['mode']],D);w=witness_on_grid(p,D,grid,ref['seed'])
        if r['drivers']!=D:raise ValueError('changed reference drivers')
        if r['score'] is not None:
            q=numerical_score(p,w,budget);z=r['score']
            if z['score_scope']!='numerical_witness_only' or z['rank']!=q['rank']:raise ValueError('numerical score replay mismatch')
            for f in ('head','tail','sigma_min','logdet'):
                if np.shape(z[f])!=np.shape(q[f]) or not np.allclose(z[f],q[f],rtol=1e-7,atol=1e-10):raise ValueError('numerical feature replay mismatch')
        if r['jet'] is not None:
            cert=r['jet'];orders=[x for x in cfg['v32_dynamic_features']['jet_orders'] if degree_bound(p,x)<=4096]
            if v is not None or cert['kind']!='fixed_amplitude_jet' or cert['witness']!=w or cert.get('profile_orders')!=orders:raise ValueError('jet profile provenance mismatch')
            verify(p,cert,budget)
        if r.get('feedback_jet') is not None:
            from .v33_feedback import reduced
            cert=r['feedback_jet'];orders=[x for x in cfg['v32_dynamic_features']['jet_orders'] if degree_bound(reduced(p),x)<=4096]
            if not cfg.get('v33_feedback_profiles') or v is not None or r['draw']!=0 or cert['kind']!='feedback_amplitude_jet' or cert['reduced_jet']['witness']!=w or cert.get('profile_orders')!=orders:raise ValueError('feedback profile provenance mismatch')
            verify(p,cert,budget)
    return True
