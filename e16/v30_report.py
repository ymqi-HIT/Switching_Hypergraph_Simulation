"""Publication tables: exact/interval estimands, independent-cluster uncertainty.
Never pool algorithm selection frequencies with uniform optimal-family membership.
"""
import csv,math,random,collections,itertools
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from .model import read_json,write_json,digest,seed_for,Budget
from .v30_worker import load_case
from .v30_metrics import node_features
from .v32_tasks import dependencies,lineage_current
from .v34_statistics import propagate_minimum,family_bounds,objective_interval


def num(x):return float(Q(x)) if x is not None else None

def outward(x,upper=False):
    q=Q(x);f=float(q);b=Q(f)
    if (upper and b<q) or (not upper and b>q):f=math.nextafter(f,math.inf if upper else -math.inf)
    return f

def probability_pair(z):return [outward(z[0]),outward(z[1],True)]


def write_csv(root,name,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p=root/(name+'.csv')
    with p.open('w',newline='',encoding='utf-8') as f:
        if keys:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    return len(rows)


def interval_summary(rows,seed,draws=2000,min_clusters=2):
    """Network-equal mathematical endpoint envelope; stratified cluster bootstrap.
    Bootstrap is descriptive, not simultaneous or proof of population significance.
    Sizes are fixed design strata if each cluster belongs to a single size.
    """
    if not rows:return None
    clusters=collections.defaultdict(list);by_network=collections.defaultdict(list);sizes=collections.defaultdict(set)
    for r in rows:
        by_network[(r['cluster'],r.get('base',r['cluster']))].append((Q(r['lower']),Q(r['upper'])))
        sizes[r['cluster']].add(r.get('n'))
    for (cluster,base),vals in by_network.items():
        clusters[cluster].append(tuple(sum(x[j] for x in vals)/len(vals) for j in (0,1)))
    vals=[x for v in clusters.values() for x in v];lo=sum(x[0] for x in vals)/len(vals);hi=sum(x[1] for x in vals)/len(vals)
    rng=random.Random(seed);strata=collections.defaultdict(list)
    stratified=all(len(v)==1 and None not in v for v in sizes.values()) and not any(r.get('experiment')=='E6' for r in rows)
    for k in clusters:strata[next(iter(sizes[k])) if stratified else 'all'].append(k)
    eligible=min(map(len,strata.values()))>=min_clusters and (stratified or all(r.get('experiment')=='E6' for r in rows))
    samples=[]
    if eligible:
        # Preserve the fixed size weights. Use cluster resampling only within size.
        for _ in range(draws):
            total=np.zeros(2)
            for ks in strata.values():
                pool=[x for k in rng.choices(ks,k=len(ks)) for x in clusters[k]]
                wt=sum(len(clusters[k]) for k in ks)/len(vals)
                total+=wt*np.mean(np.asarray(pool,dtype=float),axis=0)
            samples.append(total)
    return dict(networks=len(by_network),observations=len(rows),clusters=len(clusters),min_stratum_clusters=min(map(len,strata.values())),bootstrap_eligible=eligible,bootstrap_scope='stratified_size_cluster_descriptive' if stratified else 'whole_cluster_descriptive',lower=outward(lo),upper=outward(hi,True),negative_proven=sum(b<0 for a,b in vals),positive_proven=sum(a>0 for a,b in vals),negative_possible=sum(a<0 for a,b in vals),positive_possible=sum(b>0 for a,b in vals),bootstrap_lower=float(np.quantile(np.array(samples)[:,0],.025)) if samples else None,bootstrap_upper=float(np.quantile(np.array(samples)[:,1],.975)) if samples else None)


def slope_interval(rows,feature,controls,response):
    # Within-network partial slope, no node-level independence assumption.
    usable=[r for r in rows if not r['mandatory'] and all(r.get(k) is not None for k in [feature,*controls]) and r.get(response+'_lower') is not None]
    if len(usable)<=len(controls)+2:return None
    # Exact rational residualization, with a full-rank column subset.
    # Values supplied as float are represented by their exact binary value;
    # source probability bounds are widened separately where converted.
    import sympy as sp
    def rat(x):return sp.Rational(Q(x))
    x=sp.Matrix([rat(r[feature]) for r in usable]);C=sp.Matrix([[1]+[rat(r[k]) for k in controls] for r in usable]);_,piv=C.rref();C=C[:,list(piv)]
    resid=x-C*(C.T*C).inv()*(C.T*x);den=(resid.T*resid)[0]
    total=(x-sp.ones(len(x),1)*(sum(x)/len(x))).dot(x-sp.ones(len(x),1)*(sum(x)/len(x)))
    if den==0 or total==0 or den<total*sp.Rational(1,10**10):return None
    if feature.startswith('jacobian_') and (float(den)/len(usable))**.5<=max(1e-9,1e-7*max(float(r.get(feature+'_scale',0.0)) for r in usable)):return None
    w=resid/den;lo=hi=sp.Integer(0)
    for q,r in zip(w,usable):
        a,b=rat(r[response+'_lower']),rat(r[response+'_upper']);lo+=q*(a if q>=0 else b);hi+=q*(b if q>=0 else a)
    if response in ('p_left','p_right','delta','centered') and rows and all('left_m_lower' in r for r in rows) and len({r['node'] for r in rows})==len(rows)==rows[0]['n']:
        bynode={r['node']:Q(q) for q,r in zip(w,usable)};weights=[bynode.get(r['node'],Q(0)) for r in rows]
        def extrem(side):
            z=rows[0];return objective_interval(weights,[(r['p_'+side+'_lower'],r['p_'+side+'_upper']) for r in rows],z[side+'_m_lower'],z[side+'_m_upper'])
        a,b=extrem('left'),extrem('right')
        lo,hi=a if response=='p_left' else b if response=='p_right' else (b[0]-a[1],b[1]-a[0])
    # This is exact for the supplied decimal endpoints; input reporting
    # conversions mean the result is labelled numerical, not a formal proof.
    return dict(lower=outward(Q(lo)),upper=outward(Q(hi),True),nodes=len(usable),residual_ss=float(den),residual_fraction=float(den/total),standardized_residual_lower=float(lo)*(float(den)/len(usable))**.5 if feature.startswith('jacobian_') else None,standardized_residual_upper=float(hi)*(float(den)/len(usable))**.5 if feature.startswith('jacobian_') else None)


def report(root,plan,out,allow_unverified=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);R={};task_state={};inventory=[];T={t['id']:t for t in plan['tasks']};cohort=plan['cohort']
    plan_digest=digest(plan);lineage_memo={}
    for t in plan['tasks']:
        f=root/'jobs'/t['id'];p=f/'result.json';v=f/'verification.json';r=read_json(p) if p.exists() else {};receipt=read_json(v) if v.exists() else {};ok=receipt.get('status')=='verified' and receipt.get('result_sha256')==digest(r)
        for dep in dependencies(t):
            dp=root/'jobs'/dep/'result.json';ok=ok and dp.exists() and receipt.get('dependencies',{}).get(dep)==digest(read_json(dp))
        ok=ok and lineage_current(root,t['id'],lineage_memo)
        if r and (r.get('plan_sha256')!=plan_digest or r.get('task_id')!=t['id']):raise ValueError('wrong result envelope')
        if r.get('result') is not None and (ok or allow_unverified) and r.get('status')!='failed':R[t['id']]=r['result']
        task_state[t['id']]='verified' if (t['id'] in R) else ('unrun' if not r else ('failed' if r.get('status')=='failed' else 'replay_failed'))
        inventory.append(dict(id=t['id'],experiment=t['experiment'],kind=t['kind'],base=t.get('base'),status=r.get('status','unrun'),verified=ok,used=t['id'] in R,elapsed=r.get('elapsed_seconds')))
    # Refuse mixing exploratory and publication labels.
    report_mode='EXPLORATORY_UNVERIFIED' if allow_unverified else 'VERIFIED_ONLY';counts={};counts['execution_inventory']=write_csv(out,'execution_inventory',inventory)
    scope_propagation=[];jet_pairs=[];dyn_diagnostics=[];timing_interventions=[];valid=[];eff=[];anytime=[];eff_budget=[];demand=[];nodes=[];ident=[];budget_rows=[];selection=[];refs=[];marg=[];screens=[];costs=[];slopes=[];network=[];transfer=[];degree_bins=[];minimum_transfers=[];prefixes=[];reversals=[];contrasts=[];eff_paired=[];eff_budget_paired=[];network_slopes=[];dynamic_rows=[];dynamic_nodes=[];dynamic_marginals=[];jet_profiles=[];dynamic_coverage=[];dynamic_slopes=[];proof_profiles=[];invariance=[];feedback_profiles=[]
    for t in plan['tasks']:
        z=R.get(t['id']);k=t['kind']
        if k=='validation':
            import copy
            raw=copy.deepcopy(z or {});z=copy.deepcopy(z or {})
            # rank(point)<=rank(fixed generic)<=rank(joint generic); reverse for minima.
            for kind in ('rank','minimum'):
                records=z.get(kind,{})
                for a,b in (('point','generic_fixed'),('generic_fixed','generic'),('point','generic')):
                    if a not in records or b not in records:continue
                    x,y=records[a],records[b]
                    if kind=='rank':x['upper']=min(x['upper'],y['upper']);y['lower']=max(y['lower'],x['lower'])
                    else:x['lower']=max(x['lower'],y['lower']);y['upper']=min(y['upper'],x['upper'])
                    if any(q['lower']>q['upper'] for q in (x,y)):raise ValueError('validation scope contradiction')
                # propagate middle scope after outer constraints change
                for a,b in (('point','generic_fixed'),('generic_fixed','generic')):
                    if a in records and b in records:
                        x,y=records[a],records[b]
                        if kind=='rank':x['upper']=min(x['upper'],y['upper']);y['lower']=max(y['lower'],x['lower'])
                        else:x['lower']=max(x['lower'],y['lower']);y['upper']=min(y['upper'],x['upper'])
            for scope in ('point','generic_fixed','generic'):
                r=z.get('rank',{}).get(scope,{});m=z.get('minimum',{}).get(scope,{})
                valid.append(dict(base=t['base'],scope=scope,rank_truth=(t['truth_rank'] if t['truth_rank'] is not None else (z or {}).get('independent_rank')) if scope=='point' else None,rank_lower=r.get('lower'),rank_upper=r.get('upper'),minimum_truth=(t['truth_point'] if t['truth_point'] is not None else (((z or {}).get('independent_census') or {}).get('m_lower') if ((z or {}).get('independent_census') or {}).get('fully_labeled') else None)) if scope=='point' else t['truth_generic'] if scope=='generic' else None,m_lower=m.get('lower'),m_upper=m.get('upper'),census=(z or {}).get('independent_census')))
        if k=='published_dong':valid.append(dict(base=t['base'],scope='native_symbolic',rank_truth=[3,4],rank_lower=(z or {}).get('ranks'),rank_upper=(z or {}).get('ranks')))
        if k=='efficiency_check':
            for q in (z or {}).get('fixed_budget',[]):eff_budget.append(dict(base=t['base'],n=t['n'],domain=t['domain'],method=t['method'],**{a:q[a] for a in ('b','lower','upper','drivers','policy')}))
            for q in (z or {}).get('prefixes',[]):prefixes.append(dict(base=t['base'],n=t['n'],domain=t['domain'],method=t['method'],**{a:q[a] for a in ('source_time','lower','upper','drivers')}))
        if k=='minimum_transfer':
            if z:minimum_transfers.append(dict(base=t['base'],source=t['source_mode'],target=t['target_mode'],**{a:v for a,v in z.items() if a!='rank'},rho_lower=z['rank']['lower'],rho_upper=z['rank']['upper'],drivers=z['rank']['drivers']))
            else:minimum_transfers.append(dict(base=t['base'],source=t['source_mode'],target=t['target_mode'],status='unknown'))
        if k=='efficiency':
            n=t['n'];r=(z or {}).get('terminal') or {};native=(z or {}).get('native') or {};elapsed=(z or {}).get('native_seconds');common=(z or {}).get('common_seconds')
            eff.append(dict(base=t['base'],n=n,repeat=t['repeat'],domain=t['domain'],method=t['method'],native_seconds=elapsed,common_seconds=common,native_status=(z or {}).get('native_status'),native_rank_validation='native_ledger_only_not_terminal_proof',native_complete=native.get('native_complete',native.get('lower')==native.get('upper') if 'lower' in native else None),native_rank=native.get('native_rank'),m_lower=native.get('lower'),m_upper=native.get('upper'),drivers=r.get('drivers'),driver_count=len(r['drivers']) if 'drivers' in r else None,rho_lower=r.get('lower'),rho_upper=r.get('upper'),terminal_success=r.get('lower')==n if r else None))
            for v in (z or {}).get('progress',[]):anytime.append(dict(base=t['base'],n=n,domain=t['domain'],method=t['method'],**v))
            for v in (z or {}).get('common_prefix',[]):eff_budget.append(dict(base=t['base'],n=n,domain=t['domain'],method=t['method'],**{k:v[k] for k in ('b','source_time','lower','upper','drivers') if k in v}))
    # Pair like-for-like common terminal outcomes; preserve all scheduled E2 comparisons.
    ef={(r['base'],r['method']):r for r in eff};eb={(r['base'],r['method'],r['b']):r for r in eff_budget if 'b' in r and 'policy' in r}
    for (base,method),r in ef.items():
        if method=='proposed':continue
        p=ef[base,'proposed'];n=r['n'];same=bool(r['terminal_success'] and p['terminal_success'] and r['driver_count']==p['driver_count']);rt=r['common_seconds'];pt=p['common_seconds'];eff_paired.append(dict(base=base,domain=r['domain'],n=n,method=method,same_certified_driver_count=same,proposed_count=p['driver_count'],baseline_count=r['driver_count'],proposed_common_seconds=pt,baseline_common_seconds=rt,common_speed_ratio=rt/pt if same and pt and rt is not None else None,timing_scope='producer_plus_common_target_verification_excludes_independent_replay',proposed_success=p['terminal_success'],baseline_success=r['terminal_success']))
        for b in sorted({max(1,min(n-1,math.ceil(Q(x)*n))) for x in plan['config']['budget_fractions']}):
            a=eb.get((base,'proposed',b));z=eb.get((base,method,b));al,au=(a['lower'],a['upper']) if a else (b,n);zl,zu=(z['lower'],z['upper']) if z else (b,n);eff_budget_paired.append(dict(base=base,cluster=base,domain=r['domain'],n=n,method=method,b=b,fraction=b/n,lower=(al-zu)/n,upper=(au-zl)/n,proposed_observed=a is not None,baseline_observed=z is not None))
    for g in plan['groups']:
        local_selection=[];local_screens={};local_transfer=[];n=g['n'];meta=dict(experiment=g['experiment'],base=g['base'],cluster=g['cluster'],n=n,**{k:v for k,v in g['detail'].items() if not isinstance(v,(dict,list))});models={m:load_case(root,h) for m,h in g['models'].items()};analytic=R.get(g['analytic']) if g['analytic'] else None
        node_meta={k:v for k,v in meta.items() if k not in ('head','tail')};node_meta.update({k+'_factor':meta[k] for k in ('head','tail') if k in meta})
        # Node descriptors are cheap and recomputed even when rank feature job unresolved.
        NF={m:node_features(c,Budget()) for m,c in models.items()};minima={};families={}
        for m,c in models.items():
            raw={};fs={};rs={};aa=(analytic or {}).get('models',{}).get(m)
            default=[[1,1] if x['mandatory'] else [0,1] for x in NF[m]]
            scopes=[s for s in ('point','generic_fixed','generic') if s in g['ids'].get(m,{}) or aa is not None]
            if not scopes:scopes=['point','generic']
            for scope in scopes:
                ids=g['ids'].get(m,{}).get(scope,{})
                rs[scope]=R.get(ids.get('minimum'));fs[scope]=R.get(ids.get('family'))
                r=rs[scope];raw[scope]=(aa['minimum'],aa['minimum']) if aa else (r['lower'],r['upper']) if r else (sum(x['mandatory'] for x in NF[m]),n)
            new={s:raw[s] for s in scopes}
            for a,b in (('point','generic_fixed'),('generic_fixed','generic'),('point','generic')):
                if a in new and b in new:new[a],new[b]=propagate_minimum(new[a],new[b])
            for a,b in (('point','generic_fixed'),('generic_fixed','generic')):
                if a in new and b in new:new[a],new[b]=propagate_minimum(new[a],new[b])
            # Exact generic impossibility/necessity transfers to the point family only when both true minima are equal.
            for scope in scopes:
                l,u=new[scope];f=fs[scope];complete=bool(aa or f and f['complete']);cnt=aa['count'] if aa else f.get('count_lower') if complete else None
                equal_pg='point' in new and new['point'][0]==new['point'][1]==l==u
                if aa:p=[list(map(Q,[x,x])) for x in aa['marginals']]
                else:
                    w=rs['point']['best']['drivers'] if equal_pg and scope!='point' and rs.get('point') and rs['point'].get('best') and rs['point']['upper']==u else None
                    p=family_bounds(n,f,(l,u),default,w,raw[scope][1])
                    if scope=='point':
                        for gs in ('generic_fixed','generic'):
                            if gs in new and new['point'][0]==new['point'][1]==new[gs][0]==new[gs][1] and fs.get(gs):
                                from .v34_statistics import sum_tighten
                                for v,(a,b) in enumerate(fs[gs]['marginals']):
                                    if Q(a)==1:p[v][0]=Q(1)
                                    if Q(b)==0:p[v][1]=Q(0)
                                p=sum_tighten(p,l,u)
                p=[probability_pair(x) for x in p]
                minima[m,scope]=(l,u);families[m,scope]=(p,complete,cnt,f)
                scope_propagation.append(dict(**meta,mode=m,scope=scope,raw_lower=raw[scope][0],raw_upper=raw[scope][1],lower=l,upper=u,source_minimum=bool(rs[scope] or aa),family_observed=bool(f or aa),provenance='verified_cross_scope_minimum_and_mass_constraints'))
                for i,row in enumerate(NF[m]):
                    role='essential' if p[i][0]==1 else 'excluded' if p[i][1]==0 else 'interchangeable' if p[i][0]>0 and p[i][1]<1 else 'unresolved'
                    nodes.append(dict(**node_meta,mode=m,scope=scope,**row,p_lower=p[i][0],p_upper=p[i][1],m_lower=l,m_upper=u,complete=complete,optimal_count=cnt,role=role,role_provenance='verified_probability_and_mass_constraints' if role!='unresolved' else 'unknown'))
        group_scopes=[s for s in ('point','generic_fixed','generic') if any((m,s) in minima for m in models)]
        for a,b in [('static','original'),('original','reverse'),*[('original',m) for m in models if m.startswith('perm') or m in ('occurrence_shuffle','degree_null')]]:
            for s in group_scopes:
                if (a,s) not in minima or (b,s) not in minima:continue
                la,ua=minima[a,s];lb,ub=minima[b,s];P,ca,ka,fa=families[a,s];Z,cb,kb,fb=families[b,s];lsa=task_state.get(g['ids'].get(a,{}).get(s,{}).get('minimum'),'analytic' if analytic else 'unscheduled');lsb=task_state.get(g['ids'].get(b,{}).get(s,{}).get('minimum'),'analytic' if analytic else 'unscheduled');demand.append(dict(**meta,pair=a+'__'+b,scope=s,left_lower=la,left_upper=ua,right_lower=lb,right_upper=ub,left_status=lsa,right_status=lsb,left_source_minimum=(lsa in ('verified','analytic')),right_source_minimum=(lsb in ('verified','analytic')),lower=outward(Q(la-ub,n)),upper=outward(Q(ua-lb,n),True)))
                equal=la==ua==lb==ub;tv=1 if ua<lb or ub<la else None;inter=0 if tv==1 else None
                if analytic:
                    for r in analytic.get('pairs',[]):
                        if r['left']==a and r['right']==b:tv=num(r['tv']);inter=r['intersection']
                if ca and cb and fa and fb:
                    inter=len(set(map(tuple,fa['yes']))&set(map(tuple,fb['yes'])));tv=1-inter/max(ka,kb)
                # If exact same minimum, per-node bounds identify a reversal without complete family.
                reversal=sum(x[0]==1 and y[1]==0 or x[1]==0 and y[0]==1 for x,y in zip(P,Z)) if equal else None
                ident.append(dict(**meta,pair=a+'__'+b,scope=s,equal_minimum=equal,left_count=ka,right_count=kb,intersection=inter,tv=tv,identity_tv=tv if equal else None,essential_excluded_reversals=reversal))
                rrows=[]
                for v,(x,y) in enumerate(zip(P,Z)):
                    row=dict(**node_meta,pair=a+'__'+b,scope=s,**NF[b][v],p_left_lower=x[0],p_left_upper=x[1],p_right_lower=y[0],p_right_upper=y[1],left_m_lower=la,left_m_upper=ua,right_m_lower=lb,right_m_upper=ub,delta_lower=outward(Q(y[0])-Q(x[1])),delta_upper=outward(Q(y[1])-Q(x[0]),True),centered_lower=outward(Q(y[0])-Q(x[1])-Q(ub-la,n)),centered_upper=outward(Q(y[1])-Q(x[0])-Q(lb-ua,n),True),equal_minimum=equal,essential_excluded_reversal=(x[0]==1 and y[1]==0 or x[1]==0 and y[0]==1))
                    transfer.append(row);local_transfer.append(row);rrows.append(row)
                if b in ('original','reverse'):
                    for feat,controls in [('union_head',[]),('union_tail',[]),('head',[]),('tail',[]),('lag',['union_head','union_tail']),('multi_tail',['union_head','union_tail'])]:
                        for response in ('p_left','p_right','delta','centered'):
                            v=slope_interval(rrows,feat,controls,response)
                            if v:slopes.append(dict(**meta,pair=a+'__'+b,scope=s,estimand='optimal_membership_'+response,feature=feat,**v))
                        x=slope_interval(rrows,feat,controls,'p_left');y=slope_interval(rrows,feat,controls,'p_right')
                        if x and y:reversals.append(dict(**meta,pair=a+'__'+b,scope=s,feature=feat,reversal_evidence='numerical_endpoint_regression_not_formal_certificate',left_lower=x['lower'],left_upper=x['upper'],right_lower=y['lower'],right_upper=y['upper'],strict_reversal=(x['upper']<-1e-9 and y['lower']>1e-9 or y['upper']<-1e-9 and x['lower']>1e-9)))
        sr={m:R.get(j) for m,j in g['screens'].items()}
        for m,z in sr.items():
            for scope,r in (z or {}).items():
                al,au=r['activation']['lower'],r['activation']['upper'];il,iu=r['incidence_lower'],r['incidence_upper'];ml,mu=minima[m,scope]
                local_screens[m,scope]=dict(**meta,mode=m,scope=scope,activation_lower=al,activation_upper=au,incidence_lower=il,incidence_upper=iu,activation_cost_lower=al,activation_cost_upper=au,incidence_cost_lower=max(0,il-au),incidence_cost_upper=iu-al,dynamics_cost_lower=max(0,ml-iu),dynamics_cost_upper=mu-il);screens.append(local_screens[m,scope])
        for a,b in [('static','original'),('original','reverse')]:
            for s in group_scopes:
                x=local_screens.get((a,s));y=local_screens.get((b,s))
                if x and y:
                    for key in ('activation_cost','incidence_cost','dynamics_cost'):costs.append(dict(**meta,pair=a+'__'+b,scope=s,component=key,lower=(x[key+'_lower']-y[key+'_upper'])/n,upper=(x[key+'_upper']-y[key+'_lower'])/n))
        # All planned repeats enter preference bounds, including missing jobs.
        byb=collections.defaultdict(list)
        for j in g['budget_jobs']:byb[T[j]['b']].append(j)
        for b,jobs in byb.items():
            for j in jobs:
                z=R.get(j) or {};ts=dict(z.get('transfer',{}));ss=dict(z.get('selections',{}));repair=z.get('repair',{});rep=T[j]['repeat']
                # An exhausted repair/aggregation task must not erase independently
                # verified selection and transfer results.
                for mode,pid in T[j].get('selection_parents',{}).items():
                    if pid in R:ss[mode]=R[pid];ts[mode+'__'+mode]=R[pid]['best']
                for key,pid in T[j].get('transfer_parents',{}).items():
                    if pid in R:ts[key]=R[pid]
                for target,srcs in [('original',list(T[j]['models'])),('reverse',['static','original','reverse'])]:
                    for src in srcs:
                        A=ts.get(src+'__'+target);B=ts.get(target+'__'+target);al,au=(A['lower'],A['upper']) if A else (b,n);bl,bu=(B['lower'],B['upper']) if B else (b,n)
                        budget_rows.append(dict(**meta,b=b,fraction=b/n,repeat=rep,source=src,target=target,source_rank_lower=al,source_rank_upper=au,target_rank_lower=bl,target_rank_upper=bu,lower=0 if src==target or (A and B and A['drivers']==B['drivers']) else (bl-au)/n,upper=0 if src==target or (A and B and A['drivers']==B['drivers']) else (bu-al)/n,strict_rescue=bl==n and au<n,source_success=al==n,target_success=bl==n,repair_lower=repair.get('lower') if src=='static' and target=='original' else None,repair_upper=repair.get('upper') if src=='static' and target=='original' else None))
            for target in ('original','reverse'):
                rows=[]
                for v in range(n):
                    A=[];B=[]
                    for j in jobs:
                        z=R.get(j) or {};ss=dict(z.get('selections',{}));ss.update({m:R[pid] for m,pid in T[j].get('selection_parents',{}).items() if pid in R})
                        for m,d in [('static',A),(target,B)]:
                            q=ss.get(m,{}).get('best',{});d.append(int(v in q['drivers']) if q.get('lower')==n else None)
                    def bounds(x):return sum(v==1 for v in x)/len(x),(sum(v==1 for v in x)+sum(v is None for v in x))/len(x)
                    al,au=bounds(A);bl,bu=bounds(B);row=dict(**node_meta,b=b,fraction=b/n,target=target,**NF[target][v],frequency_estimand='certified_feasible_algorithm_output_over_all_planned_repetitions',static_frequency_lower=al,static_frequency_upper=au,switch_frequency_lower=bl,switch_frequency_upper=bu,delta_lower=bl-au,delta_upper=bu-al);selection.append(row);local_selection.append(row);rows.append(row)
                for feat,controls in [('union_head',[]),('union_tail',[]),('head',[]),('tail',[]),('lag',['union_head','union_tail']),('multi_tail',['union_head','union_tail'])]:
                    v=slope_interval(rows,feat,controls,'delta')
                    if v:slopes.append(dict(**meta,b=b,pair='static__'+target,scope='algorithm_fixed_budget',estimand='certified_algorithm_membership_delta',feature=feat,**v))
        dyn_id=g.get('dynamic_features')
        if dyn_id:
            from .v32_dynamics import design
            dt=T[dyn_id];dm={m:models[m] for m in dt['models']};grid,design_rows=design(dm,plan['config'],dt['seed']);z=R.get(dyn_id) or {};lookup={(q['b'],q['draw'],q['mode'],q['node']):q for q in z.get('rows',[])};dyn_by=collections.defaultdict(list)
            for d in design_rows:
                for mode in dm:
                    for v in [None]+d['marginal_nodes']:
                        q=lookup.get((d['b'],d['draw'],mode,v),{});sc=q.get('score');jet=q.get('jet');row=dict(**node_meta,b=d['b'],draw=d['draw'],mode=mode,node=v,reference_drivers=d['drivers'],observed=sc is not None,numerical_rank=sc['rank'] if sc else None,sigma_min=sc['sigma_min'] if sc else None,regularized_normalized_logdet=sc['logdet'] if sc else None,jet_observed=jet is not None);dynamic_rows.append(row)
                        if v is None:
                            dynamic_coverage.append(dict(**meta,b=d['b'],draw=d['draw'],mode=mode,observed=sc is not None,jet_observed=jet is not None))
                            for i in range(n):
                                dynamic_nodes.append(dict(**node_meta,b=d['b'],draw=d['draw'],mode=mode,node=i,reference_driver=i in d['drivers'],jacobian_in=sc['head'][i] if sc else None,jacobian_out=sc['tail'][i] if sc else None,estimand='matched_reference_trajectory_conditional'))
                            for order in plan['config']['v32_dynamic_features']['jet_orders']:
                                p=next((p for p in (jet or {}).get('profile',[]) if p['order']==order),None);jet_profiles.append(dict(**meta,b=d['b'],draw=d['draw'],mode=mode,order=order,rank_lower=p['rank_lower'] if p else None,observed=p is not None,estimand='witness_conditioned_certified_lower_rank_not_intrinsic_order'))
                            if plan['config'].get('v33_feedback_profiles') and d['draw']==0:
                                for order in plan['config']['v32_dynamic_features']['jet_orders']:
                                    p=next((p for p in (q.get('feedback_jet') or {}).get('profile',[]) if p['order']==order),None)
                                    feedback_profiles.append(dict(**meta,b=d['b'],draw=d['draw'],mode=mode,order=order,rank_lower=p['rank_lower'] if p else None,observed=p is not None,estimand='matched_feedback_policy_rank_lower_not_original_open_loop_profile'))
                        else:
                            base=lookup.get((d['b'],d['draw'],mode,None),{}).get('score');delta=sc['logdet']-base['logdet'] if sc and base else None
                            dynamic_marginals.append(dict(**node_meta,b=d['b'],draw=d['draw'],mode=mode,node=v,normalized_logdet_gain=delta,rank_gain=sc['rank']-base['rank'] if sc and base else None,observed=delta is not None))
                for target in ('original','reverse'):
                    for order in plan['config']['v32_dynamic_features']['jet_orders']:
                        def found(mode):
                            j=lookup.get((d['b'],d['draw'],mode,None),{}).get('jet') or {}
                            return next((p['rank_lower'] for p in j.get('profile',[]) if p['order']==order),None)
                        x,y=found('static'),found(target);a=max(d['b'],x or 0);b=max(d['b'],y or 0)
                        jet_pairs.append(dict(**meta,b=d['b'],draw=d['draw'],pair='static__'+target,order=order,left_certificate_lower=x,right_certificate_lower=y,paired_observed=x is not None and y is not None,certificate_lower_difference=y-x if x is not None and y is not None else None,terminal_rank_difference_lower=outward(Q(b-n,n)),terminal_rank_difference_upper=outward(Q(n-a,n),True),estimand='certificate_difference_only; terminal_dimension_envelope_separate'))
                # Pair exact same reference and node; missing data remain missing.
                for mode in ('original','reverse'):
                    a=lookup.get((d['b'],d['draw'],'static',None),{}).get('score');b0=lookup.get((d['b'],d['draw'],mode,None),{}).get('score')
                    if a and b0:
                        for i in range(n):dyn_by[d['b'],mode,i].append((b0['head'][i]-a['head'][i],b0['tail'][i]-a['tail'][i],max(abs(b0['head'][i]),abs(a['head'][i])),max(abs(b0['tail'][i]),abs(a['tail'][i]))))
            for b0,mode in sorted({(k[0],k[1]) for k in dyn_by}):
                for scope in ('point','generic_fixed','generic'):
                    rows=[]
                    for r in local_transfer:
                        z=dyn_by.get((b0,mode,r['node']))
                        if r['pair']=='static__'+mode and r['scope']==scope and z:rows.append(dict(r,jacobian_in_delta=float(np.mean([x[0] for x in z])),jacobian_out_delta=float(np.mean([x[1] for x in z])),jacobian_in_delta_scale=max(x[2] for x in z),jacobian_out_delta_scale=max(x[3] for x in z)))
                    for feat in ('jacobian_in_delta','jacobian_out_delta'):
                        values=[r[feat] for r in rows]
                        q=slope_interval(rows,feat,['union_head','union_tail'],'centered')
                        dyn_diagnostics.append(dict(**meta,b=b0,pair='static__'+mode,scope=scope,feature=feat,observed_nodes=len(values),planned_nodes=n,status='identified_numeric_descriptor' if q else 'not_identifiable_numerical_resolution' if values and max(map(abs,values))<=1e-9 else 'insufficient_variation_or_coverage'))
                        if q:dynamic_slopes.append(dict(**meta,b=b0,pair='static__'+mode,scope=scope,estimand='optimal_membership_centered',feature=feat,coverage='available_paired_reference_trajectories_only',**q))
            # Source/target identical-physics refinement is an invariant, not an effect.
        f=R.get(g['features']) or {}
        # Partial feature runs excluded from scientific associations unless all planned references are present.
        for m,z in f.get('network',{}).items():network.append(dict(meta,mode=m,**{k:v for k,v in z.items() if k not in ('nodes','n')}))
        for r in f.get('references',[]):
            A=r['models']['static'];B=r['models']['original'];r0=B.get('unrestricted_rank');refs.append(dict(**meta,b=r['b'],draw=r['draw'],drivers=r['drivers'],static_activation=A['activation'],switch_activation=B['activation'],activation_loss=(A['activation']-B['activation'])/n,flux_gain=(r0-A['incidence'])/n if r0 is not None else None,rank_loss=(r0-B['incidence'])/n if r0 is not None else None,static_rank=A['rank'],switch_rank=B['rank']))
        mg=collections.defaultdict(list)
        for r in f.get('marginals',[]):
            if 'static' in r['models'] and 'original' in r['models']:
                A=r['models']['static'];B=r['models']['original'];marg.append(dict(**meta,b=r['b'],draw=r['draw'],node=r['node'],activation_delta=B['activation']-A['activation'],rank_delta=B['rank']-A['rank']));mg[(r['b'],r['node'])].append((B['activation']-A['activation'],B['rank']-A['rank']))
        # reference-conditioned contributions are explanatory covariates, not true accessibility
        for b in byb:
            for target in ('original',):
                rows=[dict(r,activation_marginal=str(np.mean([x[0] for x in mg[b,r['node']]])),rank_marginal=str(np.mean([x[1] for x in mg[b,r['node']]]))) for r in local_selection if r['b']==b and r['target']==target and mg[b,r['node']]]
                for feat in ('activation_marginal','rank_marginal'):
                    v=slope_interval(rows,feat,['head','tail'],'delta')
                    if v:slopes.append(dict(**meta,b=b,pair='static__'+target,scope='algorithm_fixed_budget',estimand='certified_algorithm_membership_delta',feature=feat,**v))
        for b in sorted({k[0] for k in mg}):
            for scope in ('point','generic_fixed','generic'):
                rows=[dict(r,activation_marginal=str(np.mean([x[0] for x in mg[b,r['node']]])),rank_marginal=str(np.mean([x[1] for x in mg[b,r['node']]]))) for r in local_transfer if r['pair']=='static__original' and r['scope']==scope and mg[b,r['node']]]
                for feat in ('activation_marginal','rank_marginal'):
                    v=slope_interval(rows,feat,['head','tail'],'centered')
                    if v:slopes.append(dict(**meta,b=b,pair='static__original',scope=scope,estimand='optimal_membership_centered',feature=feat,**v))
    # Paired, frozen interventions; intervals include every unresolved pair.
    paired=collections.defaultdict(dict)
    for r in demand:
        if r['pair']!='static__original':continue
        if r['family']=='coupling':paired[('coupling',r['cluster'],r['scope'])][r['level']]=r
        if r['family']=='factorial':
            for factor in ('tail','head','density','renewal'):
                key=(factor,r['cluster'],r['scope'],*((f,r[f]) for f in ('tail','head','density','renewal') if f!=factor));paired[key][r[factor]]=r
    for key,d in paired.items():
        for a,b in itertools.combinations(sorted(d),2):
            x,y=d[a],d[b];contrasts.append(dict(experiment=x['experiment'],cluster=x['cluster'],base=x['base']+'__'+y['base'],n=x['n'],scope=x['scope'],factor=key[0],left=a,right=b,lower=outward(Q(y['lower'])-Q(x['upper'])),upper=outward(Q(y['upper'])-Q(x['lower']),True)))
    di={(r['base'],r['pair'],r['scope']):r for r in demand}
    for r in demand:
        src=r.get('intervention_source')
        if not src or r['pair']!='static__original' or r.get('family')=='node_timing_intervention':continue
        x=di.get((src,r['pair'],r['scope']))
        if x:contrasts.append(dict(experiment=r['experiment'],cluster=r['cluster'],base=src+'__'+r['base'],n=r['n'],scope=r['scope'],factor=r['family'],left='original_design',right='intervention',lower=outward(Q(r['lower'])-Q(x['upper'])),upper=outward(Q(r['upper'])-Q(x['lower']),True)))
    # Fixed-point invariance for refinement and same realized weights under
    # label-only interventions. The theoretical equality is not evidence of
    # matching solver quality; detect disjoint certified intervals.
    nx={(r['base'],r['mode'],r['scope'],r['node']):r for r in nodes}
    for g in plan['groups']:
        src=g['detail'].get('intervention_source');fam=g['detail'].get('family')
        if not src or fam not in ('identical_window_refinement','parameter_sharing'):continue
        for scope in ('point','generic_fixed','generic') if fam=='identical_window_refinement' else ('point',):
            for m in ('static','original','reverse'):
                x=nx.get((src,m,scope,0));y=nx.get((g['base'],m,scope,0))
                if not x or not y:continue
                clashes=sum(nx[src,m,scope,v]['p_lower']>nx[g['base'],m,scope,v]['p_upper'] or nx[g['base'],m,scope,v]['p_lower']>nx[src,m,scope,v]['p_upper'] for v in range(g['n']))
                invariance.append(dict(base=g['base'],source=src,family=fam,mode=m,scope=scope,source_lower=x['m_lower'],source_upper=x['m_upper'],refined_lower=y['m_lower'],refined_upper=y['m_upper'],minimum_conflict=x['m_lower']>y['m_upper'] or y['m_lower']>x['m_upper'],node_conflicts=clashes,exact_agreement=x['m_lower']==x['m_upper']==y['m_lower']==y['m_upper']))
    # Explicit same-node source/target/sham comparison. Named Pilot cases are exploratory only.
    for g in plan['groups']:
        d=g['detail']
        if d.get('family')!='node_timing_intervention':continue
        v=d['target_node'];src=d['intervention_source'];base=g['base']
        for scope in ('point','generic_fixed','generic'):
            x=nx.get((src,'original',scope,v));y=nx.get((base,'original',scope,v))
            if x and y:timing_interventions.append(dict(base=base,source=src,n=g['n'],cluster=g['cluster'],scope=scope,node=v,kind=d['intervention_kind'],case_study_only=d['case_study_only'],early_window=d['early_window'],late_window=d['late_window'],source_p_lower=x['p_lower'],source_p_upper=x['p_upper'],target_p_lower=y['p_lower'],target_p_upper=y['p_upper'],lower=outward(Q(y['p_lower'])-Q(x['p_upper'])),upper=outward(Q(y['p_upper'])-Q(x['p_lower']),True),source_min_lower=x['m_lower'],source_min_upper=x['m_upper'],target_min_lower=y['m_lower'],target_min_upper=y['m_upper'],source_lag=x['lag'],target_lag=y['lag'],estimand='paired_timing_swap_not_isolated_single_edge_effect'))
    # Network-level associations supplement (not replace) node preference.
    nfx={(r['base'],r['mode']):r for r in network};ng=collections.defaultdict(list)
    for r in demand:
        if r['pair']!='static__original' or r['experiment'] not in ('E5','E6'):continue
        a=nfx.get((r['base'],'static'));b=nfx.get((r['base'],'original'))
        if a and b:ng[(r['experiment'],r['scope'],r['family'])].append(dict(r,mandatory=False,response_lower=r['lower'],response_upper=r['upper'],head_cv2=a['head_cv2'],tail_cv2=a['tail_cv2'],late_dependency=b['late_dependency'],same_tail_separation=b['same_tail_separation'],turnover=b['turnover']))
    for (e,s,f),rs in ng.items():
        for feature,controls in [('head_cv2',['n']),('tail_cv2',['n']),('late_dependency',['n','head_cv2','tail_cv2']),('same_tail_separation',['n','head_cv2','tail_cv2']),('turnover',['n','head_cv2','tail_cv2'])]:
            z=slope_interval(rs,feature,controls,'response')
            if z:network_slopes.append(dict(experiment=e,scope=s,family=f,feature=feature,**z,coverage='feature_available_networks_only'))
    # Network-equal degree curves, stratified by mandatory role and scope; no pooling budgets.
    groups=collections.defaultdict(list)
    for r in nodes:
        if r['experiment'] not in ('E4','E5','E6') or r.get('case_study_only'):continue
        for feat in ('head','tail','union_head','union_tail'):
            groups[(r['experiment'],r['scope'],r['mode'],feat,r[feat],r['mandatory'],r['base'],r['n'])].append((r['p_lower'],r['p_upper'],r['cluster']))
    for key,z in groups.items():
        e,s,m,f,k,must,base,n0=key;degree_bins.append(dict(experiment=e,scope=s,mode=m,feature=f,degree=k,mandatory=must,base=base,n=n0,cluster=z[0][2],lower=outward(sum(Q(v[0]) for v in z)/len(z)),upper=outward(sum(Q(v[1]) for v in z)/len(z),True),nodes=len(z)))
    summaries=[]
    for name,data,keys in [('demand',demand,['experiment','family','pair','scope','tail','head']),('identity_budget',budget_rows,['experiment','family','source','target','fraction']),('trajectory_feature_slope',dynamic_slopes,['experiment','family','pair','scope','estimand','feature','b']),('feature_slope',slopes,['experiment','family','pair','scope','estimand','feature','b']),('degree_curve',degree_bins,['experiment','scope','mode','feature','degree','mandatory']),('cost_decomposition',costs,['experiment','family','pair','scope','component']),('controlled_contrast',contrasts,['experiment','scope','factor','left','right']),('empirical_budget', [r for r in budget_rows if r['experiment']=='E6'],['experiment','dataset','orientation','resolution','source','target','fraction'])]:
        gr=collections.defaultdict(list)
        for r in data:gr[tuple(r.get(k) for k in keys)].append(r)
        for key,z in gr.items():
            q=interval_summary(z,seed_for(plan['cohort'],name,key),plan['config']['bootstrap_draws'],plan['config'].get('v33_min_bootstrap_clusters',2));summaries.append(dict(table=name,**dict(zip(keys,key)),**q))
    quality=[]
    for t in plan['tasks']:
        if t['kind']!='budget_selection':continue
        q=(R.get(t['id']) or {}).get('best',{});quality.append(dict(base=t['base'],experiment=t['experiment'],mode=t['mode'],b=t['b'],repeat=t['repeat'],origin=q.get('origin','unavailable'),rank_lower=q.get('lower'),rank_upper=q.get('upper'),attempts=len((R.get(t['id']) or {}).get('attempts',[])),verified_feasible=q.get('lower')==load_case(root,t['case'])['n']))
    for name,data in [('trajectory_reference_scores',dynamic_rows),('trajectory_node_degrees',dynamic_nodes),('trajectory_marginals',dynamic_marginals),('jet_profiles',jet_profiles),('feedback_jet_profiles',feedback_profiles),('trajectory_coverage',dynamic_coverage),('trajectory_node_slopes',dynamic_slopes),('trajectory_slope_diagnostics',dyn_diagnostics),('paired_jet_profiles',jet_pairs),('scope_propagation',scope_propagation),('node_timing_interventions',timing_interventions),('representation_invariance',invariance)]:counts[name]=write_csv(out,name,data)
    counts['selection_quality']=write_csv(out,'selection_quality',quality)
    deg_hist=collections.Counter();seen=set()
    for r in nodes:
        key=(r['base'],r['mode'],r['node'])
        if key in seen:continue
        seen.add(key)
        for feat in ('head','tail','union_head','union_tail','head_weighted','tail_weighted','lag'):
            deg_hist[(r['experiment'],r['base'],r['mode'],feat,str(r[feat]))]+=1
    counts['degree_distribution']=write_csv(out,'degree_distribution',[dict(experiment=e,base=base,mode=mode,feature=feat,value=value,count=count) for (e,base,mode,feat,value),count in sorted(deg_hist.items())])
    role_rows=[]
    for r in transfer:
        if r.get('essential_excluded_reversal'):
            role_rows.append(dict(r))
    counts['strict_node_identity_reversals']=write_csv(out,'strict_node_identity_reversals',role_rows)
    if plan['config'].get('v36_revision'):
        counts['strict_identity_reversal_equal_minimum']=write_csv(out,'strict_identity_reversal_equal_minimum',[r for r in role_rows if r['equal_minimum']])
        counts['strict_identity_reversal_different_minimum']=write_csv(out,'strict_identity_reversal_different_minimum',[r for r in role_rows if r['left_m_upper']<r['right_m_lower'] or r['right_m_upper']<r['left_m_lower']])
        counts['strict_identity_reversal_minimum_unresolved']=write_csv(out,'strict_identity_reversal_minimum_unresolved',[r for r in role_rows if not r['equal_minimum'] and not (r['left_m_upper']<r['right_m_lower'] or r['right_m_upper']<r['left_m_lower'])])
        by_network=collections.defaultdict(list)
        for r in nodes:by_network[(r['experiment'],r['base'],r['mode'],r['scope'])].append(r)
        identity_quality=[]
        for (e,base,mode,scope),rs in sorted(by_network.items()):
            def identified(r):
                a,b=Q(r['p_lower']),Q(r['p_upper']);return a==b==0 or a==b==1 or 0<a<=b<1
            optional=[r for r in rs if not r['mandatory']]
            identity_quality.append(dict(experiment=e,base=base,mode=mode,scope=scope,n=len(rs),minimum_exact=rs[0]['m_lower']==rs[0]['m_upper'],minimum_lower=rs[0]['m_lower'],minimum_upper=rs[0]['m_upper'],identified_nodes=sum(identified(r) for r in rs),optional_nodes=len(optional),identified_optional_nodes=sum(identified(r) for r in optional),identification_rate=sum(identified(r) for r in rs)/len(rs),optional_identification_rate=sum(identified(r) for r in optional)/len(optional) if optional else None,mean_probability_width=float(sum(Q(r['p_upper'])-Q(r['p_lower']) for r in rs)/len(rs))))
        counts['driver_identity_quality']=write_csv(out,'driver_identity_quality',identity_quality)
    for name,data in [('validation',valid),('efficiency',eff),('efficiency_paired',eff_paired),('efficiency_budget_paired',eff_budget_paired),('network_feature_slopes',network_slopes),('anytime',anytime),('efficiency_fixed_budget',eff_budget),('efficiency_prefix_terminal',prefixes),('minimum_transfer',minimum_transfers),('demand',demand),('optimal_nodes',nodes),('identity',ident),('node_identity_changes',transfer),('equal_budget',budget_rows),('algorithm_node_frequency',selection),('reference_curves',refs),('node_marginal_features',marg),('screens',screens),('cost_decomposition',costs),('node_slopes',slopes),('degree_slope_reversals',reversals),('controlled_contrasts',contrasts),('network_features',network),('degree_bins',degree_bins),('summary_intervals',summaries),('empirical_sampling',plan['sampling'])]:counts[name]=write_csv(out,name,data)
    write_json(out/'manifest.json',dict(cohort=cohort,mode=report_mode,fixture_only=bool(plan['config'].get('smoke')),plan_sha256=digest(plan),source_sha256=plan['source_sha256'],config_sha256=digest(plan['config']),counts=counts,experiments=plan['experiments']))
    from .v30_plots import plots
    plots(out,valid,eff,anytime,demand,ident,budget_rows,degree_bins,summaries,cohort,eff_budget,costs,reversals,refs)
    from hashlib import sha256
    manifest=read_json(out/'manifest.json');manifest['output_sha256']={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'};write_json(out/'manifest.json',manifest)
    return counts


def compare(discovery,confirmation,out):
    A=Path(discovery);B=Path(confirmation);a=read_json(A/'manifest.json');b=read_json(B/'manifest.json')
    if a['cohort']!='discovery' or b['cohort']!='confirmation' or a['config_sha256']!=b['config_sha256'] or a['source_sha256']!=b['source_sha256'] or a['mode']!=b['mode'] or a['mode']!='VERIFIED_ONLY' or a['experiments']!=b['experiments']:raise ValueError('incompatible independent reports')
    from hashlib import sha256
    for root,manifest in ((A,a),(B,b)):
        for name,h in manifest.get('output_sha256',{}).items():
            if sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError('report contents changed')
    def read(p):
        with p.open() as f:return list(csv.DictReader(f))
    # Key excludes numerical outcomes and sampling statistics.
    keys=('table','experiment','family','pair','scope','tail','head','source','target','fraction','estimand','feature','b','mode','degree','mandatory','component','dataset','factor','left','right','orientation','resolution')
    def index(rows):return {tuple(r.get(k,'') for k in keys):r for r in rows}
    X=index(read(A/'summary_intervals.csv'));Y=index(read(B/'summary_intervals.csv'));out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    def direction(r):return 'positive' if float(r['lower'])>0 else 'negative' if float(r['upper'])<0 else 'unresolved'
    def bootdir(r):
        if not r or not r.get('bootstrap_lower') or not r.get('bootstrap_upper'):return 'unavailable'
        return 'positive' if float(r['bootstrap_lower'])>0 else 'negative' if float(r['bootstrap_upper'])<0 else 'unresolved'
    for key in sorted(set(X)|set(Y)):
        x,y=X.get(key),Y.get(key);d=direction(x) if x else 'missing';e=direction(y) if y else 'missing';rows.append(dict(**dict(zip(keys,key)),discovery=d,confirmation=e,replicated=d==e and d in ('positive','negative'),bootstrap_discovery=bootdir(x),bootstrap_confirmation=bootdir(y),bootstrap_direction_replicated=bootdir(x)==bootdir(y) and bootdir(x) in ('positive','negative'),discovery_lower=x['lower'] if x else None,discovery_upper=x['upper'] if x else None,confirmation_lower=y['lower'] if y else None,confirmation_upper=y['upper'] if y else None))
    return write_csv(out,'independent_replication',rows)
