"""V30 preregistered independent clusters, paired models and frozen tasks."""
import copy,itertools,math,random
from pathlib import Path
from fractions import Fraction as Q
from .model import validate,with_drivers,seed_for,digest,write_json,read_json,code_fingerprint,dynamic_hash
from .design import reorder,make_edge,generate,weight_family
from .story_networks import average,controlled_case,integrated_terms,degree_null
from .scale_features import product_case
from .story_convergence import coupled_case,family_model
from .oracles import benchmark,shared_slice


def examples():
    def make(n,S,D,durations=None):
        return validate(dict(n=n,snapshots=[[make_edge(t,h,f'e{k}_{j}',g) for j,(t,h,g) in enumerate(s)] for k,s in enumerate(S)],durations=durations or ['1']*len(S),drivers=D))
    yield 'halfspace',make(4,[[([0],[1,2],1),([1,2],[3],1)],[([0],[1],1)]],[0]),4,1,1
    yield 'nonlinear_invariant',make(3,[[([0],[1],1),([0,1],[2],1)]],[0]),2,2,2
    base=make(4,[[([0],[2],1),([0],[3],1),([1],[2],1),([1],[3],1)]],[0,1])
    yield 'unit_independent',base,3,3,2
    c=copy.deepcopy(base);c['snapshots'][0][-1]['gain']='2';yield 'nonunit_independent',validate(c),4,2,2
    c=copy.deepcopy(base)
    for e in c['snapshots'][0]:e['parameter']='shared'
    yield 'unit_shared',validate(c),3,3,3
    for sym in (True,False):
        c=shared_slice(4,sym);yield 'shared_slice_'+str(sym),c,3 if sym else 4,None,None


def symmetric_case(n,k,seed):
    rng=random.Random(seed);edges=set()
    while len(edges)<min(n//2,math.comb(n,k)):edges.add(tuple(sorted(rng.sample(range(n),k))))
    S=[]
    for j,e in enumerate(sorted(edges)):
        for v in e:S.append(make_edge([u for u in e if u!=v],[v],f'h{j}',1))
    return validate(dict(n=n,snapshots=[S],durations=['4'],drivers=[]))


def shifted_occurrences(c,seed):
    # equal dwell only, preserve integrated parameterized field and snapshot counts
    if len(set(c['durations']))!=1:raise ValueError('occurrence shuffle requires equal dwell')
    z=copy.deepcopy(c);sizes=[len(s) for s in z['snapshots']];es=[e for s in z['snapshots'] for e in s];random.Random(seed).shuffle(es);i=0
    for j,size in enumerate(sizes):z['snapshots'][j]=es[i:i+size];i+=size
    z=validate(z)
    if integrated_terms(z)!=integrated_terms(c):raise AssertionError('shuffle changed integrated field')
    return z


def prepare(cfg_path,out,data_root,experiments,cohort):
    root=Path(out).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('prepare requires empty directory')
    cfg=read_json(cfg_path);seed=seed_for(cfg['seed'],cohort);tasks=[];groups=[];sampling=[];cases={};src=code_fingerprint()['sha256']
    def add(exp,kind,case=None,**kw):
        task=dict(experiment=exp,kind=kind,seconds=cfg['seconds'][kind],**kw)
        if case is not None:
            h=dynamic_hash(case);cases[h]=case;task['case']=h
        task['id']=digest(task);tasks.append(task);return task['id']
    def group(exp,base,c,cluster,detail,analytic=None,do_min=True,do_budget=True,do_features=True):
        c=with_drivers(c,[]);n=c['n'];r=random.Random(seed_for(seed,base,'order'));L=len(c['snapshots']);models={'static':average(c),'original':c,'reverse':reorder(c,list(reversed(range(L))))}
        primary_index=None
        if exp=='E5' and cfg.get('v33_revision'):
            primary_index=int(cluster.split('_')[2]) if detail.get('family')=='heterogeneous' else int(cluster.rsplit('_',1)[-1])
        aux=primary_index is None or primary_index<cfg.get('v33_aux_clusters',10**9)
        nperm=cfg['permutations'] if aux else 0
        orders=list(itertools.permutations(range(L))) if L<=5 else []
        orders=[p for p in orders if p not in (tuple(range(L)),tuple(reversed(range(L))))]
        r.shuffle(orders)
        if L>5:
            orders=[]
            while len(orders)<nperm:
                p=tuple(r.sample(range(L),L))
                if p not in orders and p not in (tuple(range(L)),tuple(reversed(range(L)))):orders.append(p)
        for i,p in enumerate(orders[:nperm]):models[f'perm{i}']=reorder(c,list(p))
        for m,x in models.items():
            if integrated_terms(x)!=integrated_terms(c):raise AssertionError('order mismatch')
        if aux and detail.get('family') in ('factorial','empirical'):
            if len(set(c['durations']))==1:models['occurrence_shuffle']=shifted_occurrences(c,seed_for(seed,base,'occurrence'))
            z,audit=degree_null(c,seed_for(seed,base,'degree'),cfg['rewire_attempts']);models['degree_null']=z;detail=dict(detail,rewire_audit=audit)
        ids={};hashes={}
        for m,x in models.items():
            h=dynamic_hash(x);cases[h]=x;hashes[m]=h
            if do_min and (m in ('static','original','reverse') or n<=cfg['census_max_n']) and (analytic is None or m not in ('static','original','reverse')):
                ids[m]={}
                for scope in ('point','generic_fixed','generic'):
                    extra={'point_parent':ids[m]['point']['minimum']} if cfg.get('v34_revision') and scope!='point' else {}
                    mid=add(exp,'minimum',x,base=base,mode=m,scope=scope,seed=seed_for(seed,base,scope),**extra);fid=add(exp,'family',x,base=base,mode=m,scope=scope,seed=seed_for(seed,base,scope),parent=mid,**({'point_parent':extra['point_parent']} if extra else {}));ids[m][scope]=dict(minimum=mid,family=fid)
        if analytic is not None:aid=add(exp,'analytic',c,base=base,spec=analytic)
        else:aid=None
        # Predeclared actual budgets. Include no full-n budget; duplicates removed.
        budgets=sorted({max(1,min(n-1,math.ceil(Q(b)*n))) for b in cfg['budget_fractions']})
        bids=[]
        if do_budget:
            pairs=list(itertools.product(budgets,range(cfg['selection_repeats'])))
            if primary_index is not None and cfg.get('v33_primary_budget'):
                primary=max(1,min(n-1,math.ceil(Q(cfg['v33_primary_budget'])*n)))
                if not aux:pairs=[(primary,0)]
                else:pairs=[(primary,j) for j in range(cfg.get('v33_aux_repeats',3))]+[(b,0) for b in budgets if b!=primary]
            for b,j in pairs:
                ms={m:h for m,h in hashes.items() if m in ('static','original','reverse') or j==0};rs=seed_for(seed,base,b,j)
                parents={m:add(exp,'budget_selection',models[m],base=base,mode=m,b=b,seed=rs,repeat=j) for m in ms}
                if cfg.get('v32_independent_transfer'):
                    trans={}
                    for target,srcs in [('original',list(ms)),('reverse',['static','original','reverse'])]:
                        for src in srcs:
                            if src==target:continue
                            trans[src+'__'+target]=add(exp,'budget_transfer',None,base=base,source=ms[src],target=ms[target],source_mode=src,target_mode=target,b=b,seed=rs,repeat=j,parent=parents[src])
                    bids.append(add(exp,'budget_pair',None,base=base,models=ms,selection_parents=parents,transfer_parents=trans,b=b,seed=rs,repeat=j))
                else:bids.append(add(exp,'budget_pair',None,base=base,models=ms,selection_parents=parents,b=b,seed=rs,repeat=j))
        feat=add(exp,'features',c,base=base,models=hashes,seed=seed_for(seed,base,'features')) if do_features else None
        dyn=add(exp,'dynamic_features',c,base=base,models={m:h for m,h in hashes.items() if m in ('static','original','reverse')},seed=seed_for(seed,base,'dynamic_features')) if exp in ('E4','E5','E6') and cfg.get('v32_dynamic_features') and detail.get('family')!='node_timing_intervention' else None
        screens={m:add(exp,'screens',x,base=base,mode=m) for m,x in models.items() if m in ('static','original','reverse')} if do_min else {}
        transfers=[]
        if do_min and 'static' in ids and 'original' in ids:
            for a,b in [('static','original'),('original','reverse')]:
                if a in ids and b in ids:
                    transfers.append(add(exp,'minimum_transfer',None,base=base,source=hashes[a],target=hashes[b],source_mode=a,target_mode=b,parent=ids[a]['point']['minimum'],target_parent=ids[b]['point']['minimum'],seed=seed_for(seed,base,a,b)))
        groups.append(dict(experiment=exp,base=base,cluster=cluster,n=n,detail=detail,models=hashes,ids=ids,analytic=aid,budget_jobs=bids,features=feat,dynamic_features=dyn,screens=screens,minimum_transfers=transfers))
    if 'E1' in experiments:
        for name,c,r,mp,mg in examples():add('E1','validation',c,base=name,truth_rank=r,truth_point=mp,truth_generic=mg,seed=seed_for(seed,name))
        for n,f in itertools.product(cfg['truth_sizes'],('chain','broadcast','forward','reverse','feedback','resonance','off_resonance','shared_hub','connected_broadcast')):
            c=benchmark(n,f);m=c['metadata'];add('E1','validation',c,base=f'{f}_{n}',truth_rank=m['analytic_dimension'],truth_point=m['analytic_minimum'],truth_generic=m['analytic_minimum'] if f in ('chain','broadcast','forward','reverse','feedback','shared_hub','connected_broadcast') else None,seed=seed_for(seed,n,f))
        for n,L,j in itertools.product((5,8),(1,4),range(2)):
            rs=seed_for(seed,'independent_census',n,L,j);c=with_drivers(weight_family(generate(n,L,'1/2',[1],[1],'dag',rs,'4'),'independent',rs),[0]);add('E1','validation',c,base=f'independent_linear_{n}_{L}_{j}',truth_rank=None,truth_point=None,truth_generic=None,seed=rs)
        add('E1','published_dong',None,base='Dong_2024_VA')
    if 'E2' in experiments:
        for n,j in itertools.product(cfg['sizes'],range(cfg['efficiency_repeats'])):
            # Independent networks per repetition; homogeneous symmetric case supports Chen 2021 original tensor.
            rs=seed_for(seed,'E2',n,j)
            c=controlled_case(n,4,'1/2','1/2','1/2','1/2',rs,'4')
            linear=weight_family(generate(n,1,'1/2',[1],[1],'random',rs,'4'),'independent',rs)
            for domain,target in [('linear',linear),('homogeneous_symmetric',symmetric_case(n,4,rs)),('static_mixed',average(c)),('switching',c)]:
                target=with_drivers(target,[]);h=dynamic_hash(target);cases[h]=target;static=average(target);a=dynamic_hash(static);cases[a]=static
                methods=['proposed','dong_origin','dong_nonzero','mag','random','degree','activation','incidence']
                if domain=='switching':methods+=['static_proposed','dong_snapshot_extension']
                if domain=='homogeneous_symmetric':methods+=['chen2021','chen2021_svd']
                for method in methods:
                    source=h if method in ('proposed','dong_snapshot_extension','activation','incidence','random') else a
                    # ordinary degree is calculated from aggregate, not chronology
                    mid=add('E2','efficiency',None,base=f'e2_{n}_{j}_{domain}',target=h,source=source,domain=domain,method=method,seed=rs,n=n,repeat=j)
                    add('E2','efficiency_check',None,base=f'e2_{n}_{j}_{domain}',target=h,source=source,domain=domain,method=method,seed=rs,n=n,repeat=j,parent=mid)
    if 'E3' in experiments:
        for n,j,level in itertools.product(cfg['coupling_sizes'],range(cfg.get('v33_coupling_replicates',cfg['replicates'])),cfg['links_per_module']):
            cluster=f'coupling_{n}_{j}';c=coupled_case(n,level*(n//9),seed_for(seed,cluster));group('E3',f'{cluster}_{level}',c,cluster,dict(family='coupling',level=level),do_budget=False)
        for n,g in itertools.product(cfg['sizes'],(1,2,4,8)):
            spec=dict(family='broadcast_split',n=n,sources=max(2,n//4),groups=g);c=family_model(spec,'original');group('E3',f'broadcast_{n}_{g}',c,f'broadcast_{n}',dict(family='broadcast',groups=g),analytic=dict(kind='broadcast',spec=spec),do_budget=False)
    if 'E4' in experiments:
        for n,j,f in itertools.product(cfg['sizes'],range(cfg.get('v33_identity_replicates',cfg['replicates'])),('0','1/2','1')):
            q=n//4;r=random.Random(seed_for(seed,'product',n,j));order=r.sample(range(q),q);cy=set(order[:int(Q(f)*q)]);spec=dict(n=n,kinds=['cycle' if k in cy else 'broadcast' for k in range(q)],orders=[r.sample(range(3),3) for k in range(q)],split=[k%2==0 for k in range(q)])
            c=product_case(spec);group('E4',f'product_{n}_{j}_{f}',c,f'product_{n}_{j}',dict(family='product',cycle_fraction=f),analytic=dict(kind='product',spec=spec))
            # nested cross-block edges, preserving all base windows and coefficients
            for lev in cfg['identity_links']:
                z=copy.deepcopy(c);rng=random.Random(seed_for(seed,'identity_cross',n,j));
                for a in range(lev*q):
                    u,v=rng.sample(range(q),2);tail=rng.sample(range(4*u,4*u+4),2);head=[rng.randrange(4*v,4*v+4)];k=rng.randrange(3);z['snapshots'][k].append(make_edge(tail,head,f'cross_{a}',1))
                group('E4',f'identity_{n}_{j}_{f}_{lev}',validate(z),f'product_{n}_{j}',dict(family='identity_coupled',cycle_fraction=f,links_per_module=lev))
    if 'E5' in experiments:
        # Independent seed clusters crossed with density, tail/head size and renewal.
        for n,j,d,t,h,r in itertools.product(cfg['population_sizes'],range(cfg['replicates']),cfg['density_levels'],cfg.get('v33_tail_levels',['0','1']),('0','1'),('1/2','1')):
            cluster=f'factorial_{n}_{j}';base=f'{cluster}_{d}_{t}_{h}_{r}';rs=seed_for(seed,cluster)
            c=controlled_case(n,4,d,t,h,r,rs,'4')
            # Preserve frozen gain, decouple labels from renewal.
            for k,snap in enumerate(c['snapshots']):
                for j0,e in enumerate(snap):e['parameter']=f'ind_{k}_{j0}'
            c=validate(c);group('E5',base,c,cluster,dict(family='factorial',density=d,tail=t,head=h,renewal=r,parameter_policy='independent'))
            if cfg.get('v34_timing_interventions') and d=='1/2' and h=='0' and r=='1/2' and t in ('0','1') and j<cfg.get('v34_timing_clusters',1):
                from .v34_timing import choose_target,timing_pair
                exploratory={'factorial_12_0_1/2_1_0_1/2':7,'factorial_12_1_1/2_0_0_1/2':2}
                # Named discovery cases are outcome-selected and must not be treated as independent confirmation.
                known=cohort=='discovery' and base in exploratory
                target=exploratory[base] if known else choose_target(c)
                pair=timing_pair(c,target) if target is not None else None
                if pair:
                    x,y,info=pair
                    for label,z in [('head_advance',x),('sham',y)]:
                        group('E5',base+'_timing_'+label,z,cluster,dict(family='node_timing_intervention',density=d,tail=t,head=h,renewal=r,parameter_policy='independent',intervention_source=base,intervention_kind=label,case_study_only=known,**info),do_budget=False,do_features=False)

            if d=='1/2' and t==h=='1' and r=='1/2':
                # Pure parameter-label intervention at the identical frozen point.
                from .story_networks import slot_parameter
                z=slot_parameter(c);group('E5',base+'_shared',z,cluster,dict(family='parameter_sharing',density=d,tail=t,head=h,renewal=r,parameter_policy='slot_shared',intervention_source=base))
                from .design import refine_identical
                z=refine_identical(c,2);group('E5',base+'_refined',z,cluster,dict(family='identical_window_refinement',density=d,tail=t,head=h,renewal=r,window_count=8,intervention_source=base))
        for n,j,kind in itertools.product(cfg['population_sizes'],range(cfg.get('heterogeneous_replicates',0)),('hub','modular','small_world')):
            cluster=f'heterogeneous_{n}_{j}_{kind}';rs=seed_for(seed,cluster)
            if kind!='small_world':c=weight_family(generate(n,4,'1/2',[1,2],[1],'hub' if kind=='hub' else 'modular',rs,'4'),'independent',rs)
            else:
                rng=random.Random(rs);snaps=[]
                for k in range(4):
                    edges=[]
                    for a in range(n):
                        h=(a+1)%n if rng.random()>.2 else rng.choice([v for v in range(n) if v!=a]);tail=[a] if a%2==0 else sorted({a,(a-1)%n}-{h});edges.append(make_edge(tail,[h],f'sw_{k}_{a}',rng.choice([1,2,3])))
                    snaps.append(edges)
                c=validate(dict(n=n,snapshots=snaps,durations=['1']*4,drivers=[]))
            group('E5',cluster,c,cluster,dict(family='heterogeneous',topology_family=kind))
    if 'E6' in experiments:
        if (Path(data_root)/'SYNTHETIC_FIXTURE_ONLY.txt').exists() and not cfg.get('smoke'):raise ValueError('synthetic smoke fixtures cannot enter formal E6')
        from .data import DATASETS,read_events
        from .empirical_design import calibrated_models,validate_p3
        emp=copy.deepcopy(cfg['empirical']);validate_p3(emp,DATASETS,4)
        for name in DATASETS:
            events,nodes,raw=read_events(data_root,name)
            for base,c in calibrated_models(events,nodes,raw,name,emp['p3_sampling'],seed,4,'4',emp['exposure'],sampling):
                m=c['metadata'];group('E6',base,c,name,dict(family='empirical',dataset=name,core=m['p3_core_id'],orientation=m['orientation_stratum'],orientation_law=m.get('orientation_law',m.get('orientation')),resolution=m['resolution_stratum'],time_windows=m['time_windows'],subnetwork_scope=m['subnetwork_scope']))
    if cfg.get('smoke'):
        # Deterministic subset independent of results, retain all dependencies.
        keep_groups=[]
        for exp in ('E3','E4','E5','E6'):
            z=[g for g in groups if g['experiment']==exp]
            if z:keep_groups.append(next((g for g in z if g['analytic']),z[0]) if exp=='E3' else z[0])
        group_bases={g['base'] for g in keep_groups};groups=keep_groups
        tasks=[t for t in tasks if t.get('base') in group_bases or (t['experiment']=='E1' and t['base'] in ('unit_independent','shared_slice_True','Dong_2024_VA')) or (t['experiment']=='E2' and t.get('domain')=='linear' and t.get('method') in ('proposed','incidence','dong_origin'))]
        used=set()
        for t in tasks:
            for k in ('case','source','target'):
                if k in t:used.add(t[k])
            used.update(t.get('models',{}).values())
        cases={k:v for k,v in cases.items() if k in used}
    if len({t['id'] for t in tasks})!=len(tasks):raise AssertionError('duplicate task IDs')
    cap=sum(t['seconds']+cfg['verify_seconds'] for t in tasks)/3600
    if cap>cfg.get('max_nominal_hours',float('inf')):raise ValueError(f'plan exceeds global nominal wall cap: {cap:.1f} hours')
    for h,c in cases.items():write_json(root/'cases'/(h+'.json'),c)
    write_json(root/'plan.json',dict(config=cfg,source_sha256=src,cohort=cohort,experiments=experiments,tasks=tasks,groups=groups,sampling=sampling,case_ids=sorted(cases),case_metadata_hashes={h:digest(c) for h,c in cases.items()}))
    return dict(tasks=len(tasks),groups=len(groups),cases=len(cases),cohort=cohort)
