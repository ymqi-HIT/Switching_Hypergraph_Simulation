"""Independent second replay of retained mathematical bounds and family counts."""
import itertools,math,sys,subprocess,concurrent.futures
from fractions import Fraction as Q
from pathlib import Path
from .model import read_json,write_json,digest,Budget,ResourceLimit,with_drivers,dynamic_hash
from .algebra import mandatory,screen,driver_lower
from .structural import generic_rank_upper,generic_driver_lower
from .verification import verify_evaluation
from .activation_minimum import replay_activation_bounds
from .scale_features import replay_screen,product_truth
from .v30_worker import load_case
from .v32_tasks import dependencies,dependency_hashes,phase,lineage_current


def rank_replay(c,r,budget):
    n=c['n'];D=r['drivers'];scope=r['scope'];
    if scope not in ('point','generic_fixed','generic') or D!=sorted(set(D)) or any(type(v) is not int or not 0<=v<n for v in D):raise ValueError('invalid rank scope/drivers')
    a=with_drivers(c,D);l=len(D);u=n
    if r.get('upper_proof')=='terminal_cut':
        from .dynamical_cuts import replay_rank_exclusion
        u=replay_rank_exclusion(c,D,scope,r.get('terminal_cut'),budget)
    elif r['upper']<n and r.get('upper_proof') not in ('symbolic_static_Kalman','ordered_invariant_motifs'):
        if scope=='point':u=screen(a,budget=budget)['rho_upper']
        else:
            u=generic_rank_upper(a,budget,support=True)
            if u>r['upper']:u=generic_rank_upper(a,budget,support=False)
    if r.get('upper_proof')=='ordered_invariant_motifs':
        from .v33_invariants import rank
        z=rank(a,budget)
        if z is None:raise ValueError('unrecognized invariant motif')
        l=u=z['rank_lower']
    if r.get('upper_proof')=='symbolic_static_Kalman':
        from .oracles import static_linear_family
        if scope=='point':raise ValueError('symbolic family rank used for point')
        from .v34_resources import symbolic_static
        l=u=symbolic_static(a,budget,seconds=10)
    # Verify parameter family identity, including fixed factors, labels and all non-free gains.
    def signature(x):
        return [(tuple((tuple(e['tail']),tuple(e['head']),e['parameter'],e['free'],e.get('gain_factor','1'),None if e['free'] else e['gain']) for e in s)) for s in x['snapshots']]
    for z in r.get('proofs',[]):
        x=z['case'];rec=z['record']
        if x['n']!=n or x['drivers']!=D or signature(x)!=signature(a):raise ValueError('witness outside declared parameter family')
        if scope in ('point','generic_fixed') and x['durations']!=a['durations']:raise ValueError('fixed durations changed')
        if scope=='point' and dynamic_hash(x)!=dynamic_hash(a):raise ValueError('point changed')
        from .model import validate
        validate(x);verify_evaluation(x,rec,budget);l=max(l,rec['rho_lower'])
        if scope=='point':u=min(u,rec['rho_upper'])
    if any(type(r[k]) is not int for k in ('lower','upper')) or not 0<=r['lower']<=r['upper']<=n or r['lower']>l or r['upper']<u:raise ValueError('unsupported rank bound')


from .v35_search import screen_task


def min_replay(c,r,cfg,budget):
    n=c['n'];scope=r['scope'];
    if scope not in ('point','generic_fixed','generic') or any(type(r[k]) is not int for k in ('lower','upper')) or not 0<=r['lower']<=r['upper']<=n:raise ValueError('invalid minimum scope or bounds')
    must=mandatory(c);free=sorted(set(range(n))-must);lo=len(must);proof=r.get('initial_proof',{})
    if 'ordered_invariant_motifs' in proof:
        from .v33_invariants import minimum
        z=minimum(c,budget)
        if z is None or z!=proof['ordered_invariant_motifs']:raise ValueError('invariant lower mismatch')
        lo=max(lo,z['lower'])
    if 'base_lower' in proof:lo=max(lo,driver_lower(c,budget)['m_lower'] if scope=='point' else generic_driver_lower(c,budget,support=True))
    if 'activation' in proof:lo=max(lo,replay_activation_bounds(c,proof['activation'],budget))
    if r.get('screen_min'):
        z=r['screen_min'];replay_screen(c,screen_task(cfg,c,scope),z,budget,activation_verified=('activation' in proof and z['activation']==proof['activation']));lo=max(lo,z['incidence_lower'])
    cut_lower=0
    if 'terminal_cut_budget' in proof:
        from .dynamical_cuts import replay_cut_budget
        cut_lower=replay_cut_budget(c,scope,proof['terminal_cut_budget'],budget)+1
    for layer in r['exclusions']:
        if layer['size']>lo and layer['size']==cut_lower:
            lo=cut_lower
        if layer['size']!=lo:raise ValueError('exclusion gap')
        expected={tuple(sorted(must|set(x))) for x in itertools.combinations(free,lo-len(must))};seen=set()
        for z in layer['records']:
            rank_replay(c,z,budget)
            if z['scope']!=scope or z['upper']>=n:raise ValueError('unresolved exclusion or wrong scope')
            seen.add(tuple(z['drivers']))
        if seen!=expected:raise ValueError('incomplete layer')
        lo+=1
    lo=max(lo,cut_lower)
    rank_replay(c,r['best'],budget)
    if r['best']['scope']!=scope or r['best']['lower']!=n or len(r['best']['drivers'])!=r['upper'] or not r['lower']<=lo or r['lower']>r['upper']:raise ValueError('minimum evidence mismatch')


def role_replay(c,rows,parent,cfg,budget):
    n=c['n'];V=set(range(n));must=mandatory(c);U=parent['upper'];scope=parent['scope'];overrides={};seen_nodes=set()
    for row in rows:
        v=row['node']
        if type(v)!=int or v not in V or v in seen_nodes:raise ValueError('invalid role node')
        seen_nodes.add(v)
        for mode,r in row['conditions'].items():
            if mode not in ('include','exclude'):raise ValueError('invalid role mode')
            req=must|({v} if mode=='include' else set());allow=V-({v} if mode=='exclude' else set());b=min(U,len(allow));D=set(parent['best']['drivers'])
            if r['required']!=sorted(req) or r['allowed']!=sorted(allow) or r['budget']!=b:raise ValueError('role constraints')
            feasible=req<=D<=allow;impossible=not req<=allow or len(req)>b;seen=set();all_no=True
            if 'terminal_cut_budget' in r:
                from .dynamical_cuts import replay_cut_budget
                quota=replay_cut_budget(c,scope,r['terminal_cut_budget'],budget,required=req,allowed=allow)
                if quota!=b:
                    raise ValueError('terminal role proof budget mismatch')
                impossible=True
            if 'maximal' in r:
                mx=r['maximal'];rank_replay(c,mx,budget)
                if mx['drivers']!=sorted(allow) or mx['scope']!=scope:raise ValueError('role maximal identity')
                impossible |= mx['upper']<n
            for q in r['records']:
                rank_replay(c,q,budget);ds=set(q['drivers']);key=tuple(q['drivers'])
                if q['scope']!=scope or len(ds)!=b or not req<=ds<=allow or key in seen:raise ValueError('invalid role witness')
                seen.add(key);all_no &= q['upper']<n;feasible |= q['lower']==n
            if req<=allow and len(req)<=b:
                impossible |= all_no and len(seen)==math.comb(len(allow-req),b-len(req))
            if r['status']=='impossible':
                if not impossible or feasible:raise ValueError('unsupported role exclusion')
                p=[0,0] if mode=='include' else [1,1]
                if v in overrides and overrides[v]!=p:raise ValueError('contradictory role evidence')
                overrides[v]=p
            elif r['status']=='feasible':
                if not feasible or impossible:raise ValueError('unsupported role feasibility')
            elif r['status']!='unknown':raise ValueError('role status')
    return overrides


def family_replay(c,r,parent,cfg,budget,*,parent_verified=False):
    if not parent_verified:min_replay(c,parent,cfg,budget)
    n=c['n'];must=mandatory(c);free=n-len(must)
    overrides=role_replay(c,r.get('roles',[]),parent,cfg,budget)
    if len(r['marginals'])!=n:raise ValueError('missing family marginals')
    if parent['lower']!=parent['upper']:
        if r['minimum'] is not None or r['complete'] or r.get('count_lower')!=1 or r.get('count_upper') is not None or r.get('records'):raise ValueError('unknown minimum misclassified')
        for v,p in enumerate(r['marginals']):
            expected=overrides.get(v,[1,1] if v in must else [0,1])
            if list(map(Q,p))!=list(map(Q,expected)):raise ValueError('unproved marginal for unknown minimum')
        return
    m=parent['lower'];
    if r['minimum']!=m:raise ValueError('wrong minimum cardinality in family')
    k=m-len(must);total=math.comb(free,k);yes={tuple(parent['best']['drivers'])};no=set()
    for z in r['records']:
        rank_replay(c,z,budget);D=tuple(z['drivers'])
        if z['scope']!=parent['scope'] or len(D)!=m or not must<=set(D):raise ValueError('wrong candidate layer')
        if z['lower']==n:yes.add(D)
        elif z['upper']<n:no.add(D)
    if set(map(tuple,r.get('yes',[])))!=yes or yes&no or r['count_lower']!=len(yes) or r['count_upper']!=total-len(no) or r['complete']!=(len(yes)+len(no)==total):raise ValueError('family count')
    for v,p in enumerate(r['marginals']):
        a=sum(v in D for D in yes);b=len(yes)-a;contain=total if v in must else math.comb(free-1,k-1) if k>0 else 0
        u1=contain-a-sum(v in D for D in no);u0=total-contain-b-sum(v not in D for D in no)
        expected=overrides.get(v,[Q(a,len(yes)+u0),Q(a+u1,len(yes)+u1)])
        if min(u0,u1)<0 or list(map(Q,p))!=list(map(Q,expected)):raise ValueError('family marginal')


def receipt_ok(root,ident):
    f=root/'jobs'/ident;p=f/'result.json';v=f/'verification.json'
    if not p.exists() or not v.exists():return False
    r=read_json(p);q=read_json(v)
    return lineage_current(root,ident) and q.get('status')=='verified' and q.get('result_sha256')==digest(r) and ('dependencies' not in r or q.get('dependencies',{})==r['dependencies']) and all((root/'jobs'/j/'result.json').exists() and h==digest(read_json(root/'jobs'/j/'result.json')) for j,h in q.get('dependencies',{}).items())


def verify_one(root,plan,t):
    p=root/'jobs'/t['id']/'result.json';r=read_json(p);z=r.get('result');cfg=plan['config'];b=Budget(seconds=cfg['verify_seconds']);c=load_case(root,t['case']) if 'case' in t else None
    if r['task_id']!=t['id']:raise ValueError('result_task_id_mismatch')
    if r['plan_sha256']!=digest(plan):raise ValueError('result_plan_hash_mismatch')
    if r['status']=='failed':raise ValueError('producer_failed: '+str(r.get('error')))
    if z is None:raise ValueError('no_checkpoint_evidence: '+str(r.get('status')))
    if plan['config'].get('v32_independent_transfer') and r.get('dependencies')!=dependency_hashes(root,t):raise ValueError('stale_dependency_hash')
    if not lineage_current(root,t['id']):raise ValueError('stale_transitive_dependency_hash')
    k=t['kind']
    if k=='minimum':
        if z['scope']!=t['scope']:raise ValueError('task scope mismatch')
        min_replay(c,z,cfg,b)
    elif k=='family':family_replay(c,z,read_json(root/'jobs'/t['parent']/'result.json')['result'],cfg,b,parent_verified=receipt_ok(root,t['parent']))
    elif k=='validation':
        for s,q in z['rank'].items():
            if q['scope']!=s or q['drivers']!=c['drivers']:raise ValueError('validation rank identity')
            rank_replay(c,q,b)
        for s,q in z['minimum'].items():
            if q['scope']!=s:raise ValueError('validation minimum scope')
            min_replay(with_drivers(c,[]),q,cfg,b)
        from .oracles import check_interval
        if 'point' in z['rank']:q=z['rank']['point'];check_interval(q['lower'],q['upper'],t['truth_rank'])
        for s,key in [('point','truth_point'),('generic','truth_generic')]:
            if s in z['minimum']:q=z['minimum'][s];check_interval(q['lower'],q['upper'],t[key])
        if z.get('independent_census') is not None:
            from .oracles import enumerate_truth,exact_dimension
            cc=enumerate_truth(c,b,lambda _:None)
            if digest(cc)!=digest(z['independent_census']) or z.get('independent_rank')!=exact_dimension(c,c['drivers'],b):raise ValueError('independent census mismatch')
            rr=z['rank']['point'];mm=z['minimum']['point'];check_interval(rr['lower'],rr['upper'],z['independent_rank']);check_interval(mm['lower'],mm['upper'],cc['m_lower'] if cc['m_lower']==cc['m_upper'] else None)
    elif k=='screens':
        for s,q in z.items():replay_screen(c,screen_task(cfg,c,s),q,b)
    elif k=='analytic':
        from .v30_worker import run_task
        if digest(z)!=digest(run_task(root,t,cfg,b,lambda r:None)):raise ValueError('analytic oracle mismatch')
    elif k=='budget_selection':
        if len(z['best']['drivers'])!=t['b'] or z['best']['scope']!='point':raise ValueError('selection budget/scope')
        rank_replay(c,z['best'],b)
        for q in z.get('attempts',[]):
            if len(q['drivers'])!=t['b'] or q['scope']!='point':raise ValueError('selection attempt budget/scope')
            rank_replay(c,q,b)
    elif k=='budget_transfer':
        p=read_json(root/'jobs'/t['parent']/'result.json')['result'];source=load_case(root,t['source']);target=load_case(root,t['target'])
        if len(p['best']['drivers'])!=t['b'] or z['drivers']!=p['best']['drivers'] or z['scope']!='point':raise ValueError('transfer identity')
        if not receipt_ok(root,t['parent']):rank_replay(source,p['best'],b)
        rank_replay(target,z,b)
    elif k=='budget_pair':
        models={m:load_case(root,h) for m,h in t['models'].items()}
        for m,q in z['selections'].items():
            if digest(q)!=digest(read_json(root/'jobs'/t['selection_parents'][m]/'result.json')['result']):raise ValueError('selection parent changed')
            if len(q['best']['drivers'])!=t['b']:raise ValueError('budget mismatch')
            if not receipt_ok(root,t['selection_parents'][m]):rank_replay(models[m],q['best'],b)
        for key,q in z['transfer'].items():
            src,target=key.split('__');D=z['selections'][src]['best']['drivers']
            if D!=q['drivers']:raise ValueError('transfer set changed')
            if t.get('transfer_parents') and src!=target:
                ident=t['transfer_parents'][key];p=read_json(root/'jobs'/ident/'result.json')
                if digest(q)!=digest(p['result']):raise ValueError('transfer parent changed')
                if not receipt_ok(root,ident):rank_replay(models[target],q,b)
            elif src==target:
                if digest(q)!=digest(z['selections'][src]['best']):raise ValueError('self transfer changed')
            else:rank_replay(models[target],q,b)
        rep=z.get('repair')
        if rep:
            source=z['transfer']['static__original'];target=z['selections']['original']['best'];base=set(source['drivers']);n=models['original']['n'];lower=int(source['upper']<n);upper=0 if source['lower']==n else None
            if target['lower']==n:
                dist=len(base-set(target['drivers']));upper=dist if upper is None else min(upper,dist)
            by_radius={}
            for q in rep['records']:
                rank_replay(models['original'],q,b);D=set(q['drivers']);dist=len(base-D)
                if len(D)!=len(base):raise ValueError('repair budget changed')
                if q['lower']==n:upper=dist if upper is None else min(upper,dist)
                if q['upper']<n:by_radius.setdefault(dist,set()).add(tuple(sorted(D)))
            while lower>0 and len(by_radius.get(lower,set()))==math.comb(len(base),lower)*math.comb(n-len(base),lower) and lower<=min(len(base),n-len(base)):lower+=1
            if rep['lower']>lower or (rep['upper'] is not None and (upper is None or rep['upper']<upper)):raise ValueError('repair interval unsupported')
    elif k=='minimum_transfer':
        source=load_case(root,t['source']);target=load_case(root,t['target']);a=read_json(root/'jobs'/t['parent']/'result.json')['result'];q=read_json(root/'jobs'/t['target_parent']/'result.json')['result'];
        if not receipt_ok(root,t['parent']):min_replay(source,a,cfg,b)
        if not receipt_ok(root,t['target_parent']):min_replay(target,q,cfg,b)
        rank_replay(target,z['rank'],b)
        if z['rank']['drivers']!=a['best']['drivers'] or z['source_optimal']!=(a['lower']==a['upper']):raise ValueError('minimum transfer source')
        n=target['n'];k0=len(a['best']['drivers']);status='success' if z['rank']['lower']==n else 'failure' if z['rank']['upper']<n else 'unknown';cause='budget_insufficient' if status=='failure' and k0<q['lower'] else 'configuration_mismatch' if status=='failure' and k0>=q['upper'] else 'unknown' if status=='failure' else 'not_failure'
        if z['source_size']!=k0 or z['target_min_lower']!=q['lower'] or z['target_min_upper']!=q['upper'] or z['status']!=status or z['cause']!=cause:raise ValueError('transfer classification')
    elif k=='efficiency_check':
        parent=read_json(root/'jobs'/t['parent']/'result.json').get('result') or {};recorded={(tuple(sorted(q.get('drivers',[]))),q['seconds']) for q in parent.get('progress',[])}
        if any((tuple(q['drivers']),q['source_time']) not in recorded for q in z['prefixes']):raise ValueError('prefix not present in native trace')
        for q in z['prefixes']+z['fixed_budget']:rank_replay(load_case(root,t['target']),q,b)
        if any(len(q['drivers'])!=q['b'] for q in z['fixed_budget']):raise ValueError('fixed-budget check')
    elif k=='efficiency':
        if z.get('terminal'):
            rank_replay(load_case(root,t['target']),z['terminal'],b);native=z.get('native') or {};D=native.get('best',{}).get('drivers',native.get('drivers',[]))
            if sorted(D)!=z['terminal']['drivers']:raise ValueError('native configuration not transferred')
        native=z.get('native') or {}
        if 'history' in native:
            D=[];n=t['n']
            for step in native['history']:
                vals=step['candidates'];v=step['node'];r0=step['rank']
                if {q[1] for q in vals}!=set(range(n))-set(D) or r0!=max(q[0] for q in vals) or [r0,v] not in vals:raise ValueError('invalid native greedy ledger')
                D.append(v)
            if D!=native['drivers']:raise ValueError('native greedy driver order')
        if t['method'] in ('proposed','static_proposed') and z.get('native'):min_replay(load_case(root,t['source']),z['native'],cfg,b)
    elif k=='dynamic_features':
        from .v32_dynamics import replay
        replay({m:load_case(root,h) for m,h in t['models'].items()},cfg,t['seed'],z,b)
    elif k=='features':
        from .v30_metrics import node_features
        for m,q in z['nodes'].items():
            if digest(q)!=digest(node_features(load_case(root,t['models'][m]),b)):raise ValueError('node feature mismatch')
        # reference/marginal outputs are deterministic exact screens, replay full job for completed feature task
        if r['status']!='completed':raise ValueError('partial feature job not fully replayed')
        if r['status']=='completed':
            from .v30_worker import run_task
            if digest(z)!=digest(run_task(root,t,cfg,b,lambda _:None)):raise ValueError('feature replay mismatch')
    elif k=='published_dong':
        from .v30_baselines import published_dong_examples
        if not all(z['match']) or digest(z)!=digest(published_dong_examples(b,cfg['column_cap'])):raise ValueError('published native example mismatch')
    else:raise ValueError(k)
    return digest(r)


def main():
    root=Path(sys.argv[1]);ident=sys.argv[2];p=read_json(root/'plan.json');t=next(t for t in p['tasks'] if t['id']==ident);f=root/'jobs'/ident/'verification.json'
    import resource
    limit=p['config']['memory_mb']*1024**2;resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    try:
        h=verify_one(root,p,t);deps=dependency_hashes(root,t);write_json(f,dict(status='verified',result_sha256=h,dependencies=deps,scope='terminal_certificates_and_declared_bounds; native_baseline_not_full_replay' if t['kind']=='efficiency' else 'declared_evidence'))
    except Exception as e:write_json(f,dict(status='unverified',error=type(e).__name__+': '+str(e)))


def verify_all(root,plan,workers):
    from collections import Counter
    def work(t):
        f=root/'jobs'/t['id'];v=f/'verification.json'
        if not (f/'result.json').exists():return 'unrun'
        if receipt_ok(root,t['id']):return 'verified_cached'
        v.unlink(missing_ok=True)
        try:subprocess.run([sys.executable,'-m','e16.v30_verify',str(root),t['id']],timeout=plan['config']['verify_seconds']+20,check=False)
        except subprocess.TimeoutExpired:return 'verify_timeout'
        return read_json(v)['status'] if v.exists() else 'verify_process_failure'
    total=Counter()
    for dependent in (0,1,2):
        tasks=[t for t in plan['tasks'] if phase(t)==dependent]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for i,status in enumerate(pool.map(work,tasks),1):
                total[status]+=1
                if i%10==0 or i==len(tasks):print('verify',dependent,i,len(tasks),dict(total),flush=True)
    return dict(total)

if __name__=='__main__':main()
