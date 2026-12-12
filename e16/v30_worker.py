"""Isolated V30 jobs; atomic checkpoints and explicit resource outcomes."""
import argparse,copy,os,time,random,traceback
from pathlib import Path
from .model import read_json,write_json,digest,dynamic_hash,code_fingerprint,Budget,ResourceLimit,seed_for,with_drivers
from .v30_solver import minimum,family_with_roles,choose_budget,rank_eval,candidates
from .v30_metrics import features,node_features
from .v30_baselines import dong_selector,chen_selector,chen_numeric_selector,mag_selector,published_dong_examples
from .scale_features import product_truth,screen_minimum,replay_screen
from .story_convergence import analytic_family,family_model
from .algebra import mandatory


def load_case(root,h):
    c=read_json(root/'cases'/(h+'.json'))
    if dynamic_hash(c)!=h:raise ValueError('case hash mismatch')
    return c


def run_task(root,t,cfg,budget,save):
    kind=t['kind'];seed=t.get('seed',0);c=load_case(root,t['case']) if 'case' in t else None
    if kind=='published_dong':return published_dong_examples(budget,cfg['column_cap'])
    if kind=='validation':
        from .oracles import enumerate_truth,check_interval,exact_dimension
        out={'rank':{},'minimum':{}}
        for scope in ('point','generic_fixed','generic'):
            r=rank_eval(c,c['drivers'],cfg,budget,scope,seed);out['rank'][scope]=r;save(out)
            m=minimum(with_drivers(c,[]),cfg,budget.branch(cfg['validation_min_seconds']),seed,scope,lambda r:None);out['minimum'][scope]=m;save(out)
            if scope=='point':check_interval(r['lower'],r['upper'],t['truth_rank']);check_interval(m['lower'],m['upper'],t['truth_point'])
            if scope=='generic':check_interval(m['lower'],m['upper'],t['truth_generic'])
        if c['n']<=8:
            try:
                out['independent_rank']=exact_dimension(c,c['drivers'],budget);out['independent_census']=enumerate_truth(c,budget,lambda z:None)
                rr=out['rank']['point'];check_interval(rr['lower'],rr['upper'],out['independent_rank']);cc=out['independent_census'];mm=out['minimum']['point'];check_interval(mm['lower'],mm['upper'],cc['m_lower'] if cc['m_lower']==cc['m_upper'] else None)
            except ResourceLimit:pass
        return out
    if kind=='minimum':
        point=read_json(root/'jobs'/t['point_parent']/'result.json').get('result') if 'point_parent' in t else None
        return minimum(c,cfg,budget,seed,t['scope'],save,point_parent=point)
    if kind=='family':
        p=read_json(root/'jobs'/t['parent']/'result.json')
        if p['status'] not in ('completed','resource_unresolved','timeout_unresolved') or not p.get('result'):raise ResourceLimit('minimum parent unavailable')
        if p['result']['scope']!=t['scope']:raise ValueError('family scope mismatch')
        return family_with_roles(c,p['result'],cfg,budget,seed,save)
    if kind=='analytic':
        spec=t['spec'];s=spec['spec']
        if spec['kind']=='product':return product_truth(c,{'product_spec':s},budget)
        out={'models':{},'pairs':[]}
        for m in ('static','original','reverse'):
            a=analytic_family(family_model(s,m),s,m,budget);out['models'][m]=dict(minimum=a['minimum'],count=a['family_count'],marginals=a['p'],drivers=a['drivers'])
        return out
    if kind=='screens':
        out={}
        for scope in ('point','generic_fixed'):
            from .v35_search import screen_task
            task=screen_task(cfg,c,scope)
            z=screen_minimum(c,task,budget.branch(cfg['screen_seconds']))
            if not cfg.get('v36_revision'):replay_screen(c,task,z,budget.branch(cfg['replay_seconds']))
            out[scope]=z
            if scope=='generic_fixed':out['generic']=copy.deepcopy(z)
            save(out)
        return out
    if kind=='dynamic_features':
        from .v32_dynamics import compute
        return compute({m:load_case(root,h) for m,h in t['models'].items()},cfg,budget,seed,save)
    if kind=='features':return features({m:load_case(root,h) for m,h in t['models'].items()},cfg,budget,seed,save)
    if kind=='budget_selection':return choose_budget(c,t['b'],cfg,budget,seed,'point',checkpoint=save)
    if kind=='budget_transfer':
        p=read_json(root/'jobs'/t['parent']/'result.json').get('result')
        if not p or not p.get('best'):raise ResourceLimit('source selection unavailable')
        D=p['best']['drivers'];target=load_case(root,t['target'])
        if len(D)!=t['b']:raise ValueError('source budget changed')
        save(dict(drivers=D,lower=len(D),upper=target['n'],scope='point',proofs=[]))
        return rank_eval(target,D,cfg,budget,'point',seed,checkpoint=save)
    if kind=='budget_pair':
        models={m:load_case(root,h) for m,h in t['models'].items()};b=t['b'];out={'selections':{},'transfer':{},'b':b}
        # Independent source jobs have identical hard budgets. No target peeking.
        for m,c in models.items():
            p=read_json(root/'jobs'/t['selection_parents'][m]/'result.json')
            z=p.get('result')
            if not z:raise ResourceLimit('source selection unavailable: '+m)
            out['selections'][m]=z;save(out)
        for target,srcs in [('original',list(models)),('reverse',['static','original','reverse'])]:
            for src in srcs:
                D=out['selections'][src]['best']['drivers']
                key=src+'__'+target
                if target==src:z=out['selections'][src]['best']
                elif t.get('transfer_parents'):
                    z=read_json(root/'jobs'/t['transfer_parents'][key]/'result.json').get('result')
                    if z is None:continue
                    if z['drivers']!=D:raise ValueError('transfer source changed')
                else:z=rank_eval(models[target],D,cfg,budget.branch(cfg.get('transfer_seconds',12)),'point',seed)
                out['transfer'][key]=z;save(out)
        # Exact-budget repair: test all one-exchanges first, then radius 2 etc
        # when combinatorially affordable. Unknown cannot exclude a radius.
        out['repair']={}
        if 'static__original' not in out['transfer']:return out
        base=out['selections']['static']['best']['drivers'];n=models['original']['n'];target=models['original'];source=out['transfer']['static__original'];best=out['selections']['original']['best'];upper=None;lower=0;records=[]
        if source['lower']==n:lower=upper=0
        elif source['upper']<n:lower=1
        if best['lower']==n:
            dist=len(set(base)-set(best['drivers']));upper=dist if upper is None else min(upper,dist)
        if upper!=0 and source['upper']<n:
            import itertools,math
            for radius in range(1,min(b,n-b)+1):
                if upper is not None and radius>=upper:break
                if math.comb(b,radius)*math.comb(n-b,radius)>cfg['repair_cap']:break
                all_no=True
                for rem in itertools.combinations(base,radius):
                    for add in itertools.combinations(sorted(set(range(n))-set(base)),radius):
                        budget.tick();D=sorted(set(base)-set(rem)|set(add));z=rank_eval(target,D,cfg,budget,'point',seed);records.append(z)
                        if z['lower']==n:upper=radius if upper is None else min(upper,radius);all_no=False;break
                        if z['upper']==n:all_no=False
                    if upper==radius:break
                if all_no and lower==radius:lower=radius+1
                if upper==radius:break
        out['repair']=dict(lower=lower,upper=upper,records=records,all_same_budget_excluded=lower>min(b,n-b));return out
    if kind=='minimum_transfer':
        source=load_case(root,t['source']);target=load_case(root,t['target']);a=read_json(root/'jobs'/t['parent']/'result.json').get('result');b=read_json(root/'jobs'/t['target_parent']/'result.json').get('result')
        if not a or not b:raise ResourceLimit('minimum transfer parents unavailable')
        D=a['best']['drivers'];k=len(D);n=target['n']
        def pack(r):
            status='success' if r['lower']==n else 'failure' if r['upper']<n else 'unknown'
            cause='budget_insufficient' if k<b['lower'] and status=='failure' else 'configuration_mismatch' if k>=b['upper'] and status=='failure' else 'unknown' if status=='failure' else 'not_failure'
            return dict(source_optimal=a['lower']==a['upper'],source_size=k,target_min_lower=b['lower'],target_min_upper=b['upper'],status=status,cause=cause,rank=r)
        save(pack(dict(drivers=D,lower=k,upper=n,scope='point',proofs=[])))
        r=rank_eval(target,D,cfg,budget,'point',seed,checkpoint=lambda r:save(pack(r)))
        return pack(r)
    if kind=='efficiency_check':
        src=load_case(root,t['source']);target=load_case(root,t['target']);n=target['n'];method=t['method'];p=read_json(root/'jobs'/t['parent']/'result.json');z=p.get('result') or {};out={'prefixes':[],'fixed_budget':[]};rng=random.Random(seed);order=list(range(n));rng.shuffle(order)
        # Post-hoc certification of recorded native prefixes. Source timestamp
        # is not the time when target certificate became available.
        for rec in z.get('progress',[]):
            budget.tick();D=rec.get('drivers',[])
            if any(a['drivers']==sorted(D) for a in out['prefixes']):continue
            q=rank_eval(target,D,cfg,budget,'point',seed);out['prefixes'].append(dict(q,source_time=rec['seconds']));save(out)
        for b in sorted({max(1,min(n-1,int(__import__('math').ceil(__import__('fractions').Fraction(x)*n)))) for x in cfg['budget_fractions']}):
            if method in ('proposed','static_proposed'):
                q=choose_budget(src,b,cfg,budget.branch(cfg['budget_search_seconds']),seed,'point')['best'];D=q['drivers'];policy='independent_exact_budget_search'
            elif method in ('activation','incidence'):
                try:D=next(candidates(src,b,seed,budget.branch(cfg['budget_search_seconds']),method,1));policy='screen_only_exact_budget'
                except (ResourceLimit,StopIteration):continue
            else:
                # Only the actual ordered prefix is used if available; if the native
                # algorithm stops earlier, explicitly label random extension.
                native=z.get('native') or {};D=list(native.get('drivers',[]));
                if not D and method not in ('random','degree'):continue
                D=(D+[v for v in order if v not in D])[:b];policy='native_prefix_or_seeded_padding'
                if method=='random':D=order[:b];policy='random_exact_budget'
                if method=='degree':
                    nf=node_features(src,budget);D=sorted(order,key=lambda v:(nf[v]['head'],-nf[v]['tail']))[:b];policy='degree_exact_budget'
            q=rank_eval(target,D,cfg,budget,'point',seed);out['fixed_budget'].append(dict(q,b=b,policy=policy));save(out)
        return out
    if kind=='efficiency':
        source=load_case(root,t['source']);target=load_case(root,t['target']);n=target['n'];method=t['method'];start=time.monotonic();out={'method':method,'native':None,'terminal':None,'native_seconds':None,'common_seconds':None,'progress':[]};cap=cfg['column_cap']
        def native(z):
            out['native']=copy.deepcopy(z);out['progress'].append(dict(seconds=time.monotonic()-start,drivers=z.get('drivers',[]),native_rank=z.get('native_rank')));save(out)
        if method in ('proposed','static_proposed'):
            def cp(z):out['native']=z;out['progress']=z['trace'];save(out)
            z=minimum(source,cfg,budget.branch(cfg['efficiency_native_seconds']),seed,'point',cp);out['native']=z;D=z['best']['drivers']
        else:
            try:
                b=budget.branch(cfg['efficiency_native_seconds'])
                if method.startswith('dong'):
                    z=dong_selector(source,b,seed,cap,native,'ones' if method=='dong_nonzero' else 'origin',method=='dong_snapshot_extension')
                elif method=='chen2021':z=chen_selector(source,b,seed,cap,native)
                elif method=='chen2021_svd':z=chen_numeric_selector(source,b,seed,cap,native)
                elif method=='mag':z=mag_selector(source,b,seed,native)
                else:
                    # Fixed ranking or screen-generated candidates; stop only on common source certificate.
                    rng=random.Random(seed);order=list(range(n));rng.shuffle(order)
                    if method=='degree':
                        rows=node_features(source,b);order.sort(key=lambda v:(rows[v]['head'],-rows[v]['tail']))
                    z=dict(drivers=[],native_complete=False)
                    for k in range(1,n+1):
                        b.tick()
                        if method in ('activation','incidence'):
                            D=next(candidates(source,k,seed,b,method,1))
                        else:D=order[:k]
                        if method in ('activation','incidence'):
                            from .v30_solver import screen_score
                            score=screen_score(source,D,b,None,method)[0];z=dict(drivers=sorted(D),native_rank=score,native_complete=score==n);native(z)
                            if score==n:break
                        else:
                            rr=rank_eval(source,D,cfg,b,'point',seed);z=dict(drivers=sorted(D),native_rank=rr['lower'],native_complete=rr['lower']==n,proof=rr);native(z)
                            if rr['lower']==n:break
                out['native']=z
            except ResourceLimit:out['native_status']='resource_unresolved'
            D=(out['native'] or {}).get('drivers',[])
        out['native_seconds']=time.monotonic()-start;save(out)
        # Always evaluate returned prefix, even if native solver incomplete.
        # Native rank is never substituted for target terminal rank.
        out['terminal']=out['native']['best'] if method in ('proposed','static_proposed') and t['source']==t['target'] else rank_eval(target,D,cfg,budget,'point',seed)
        out['common_seconds']=time.monotonic()-start;save(out)
        return out
    raise ValueError(kind)


def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('id');a=p.parse_args();root=Path(a.root);plan=read_json(root/'plan.json');t=next(z for z in plan['tasks'] if z['id']==a.id);cfg=plan['config'];folder=root/'jobs'/a.id;folder.mkdir(parents=True,exist_ok=True)
    if code_fingerprint()['sha256']!=plan['source_sha256']:raise ValueError('frozen source changed')
    import resource
    limit=cfg['memory_mb']*1024**2;resource.setrlimit(resource.RLIMIT_AS,(limit,limit));start=time.monotonic();last=None
    def save(z):
        nonlocal last
        write_json(folder/'checkpoint.json',dict(task_id=a.id,result=z,elapsed_seconds=time.monotonic()-start));last=True
    if cfg.get('v37_revision'):os.environ['E16_V37_LEDGER']=str(folder/'search_events.jsonl')
    os.environ['V31_PENDING_DIR']=str(folder/'pending_evidence')
    if cfg.get('v32_cross_task_cache'):os.environ['V32_CACHE_DIR']=str(root/'rank_cache')
    from .v32_tasks import dependency_hashes
    deps=dependency_hashes(root,t)
    if t['experiment']=='E2':os.environ['V31_NO_CACHE']='1'
    status='completed';error=None
    try:r=run_task(root,t,cfg,Budget(seconds=t['seconds']*.92),save)
    except (ResourceLimit,MemoryError) as e:status='resource_unresolved';error=str(e);r=read_json(folder/'checkpoint.json')['result'] if last else None
    except Exception as e:status='failed';error=traceback.format_exc();r=None
    write_json(folder/'result.json',dict(task_id=a.id,status=status,error=error,result=r,elapsed_seconds=time.monotonic()-start,plan_sha256=digest(plan),dependencies=deps))

if __name__=='__main__':main()
