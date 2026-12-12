"""V29: exact finite-reference network descriptors, independent of optimum search.
No estimated accessibility, numerical rank or inferred optimum membership.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
import itertools, math, random
from .model import validate, with_drivers, dynamic_hash, seed_for, ResourceLimit
from .design import make_edge, reorder
from .story_networks import average, turnover, integrated_terms
from .algebra import activation, mandatory, incidence, rank_exact
from .structural import declared_rank


def avg(xs):
    xs=list(xs); return sum(xs,Q(0))/len(xs) if xs else None


def frac(a,b): return Q(a,b) if b else None

def ref_design(case,seed,draws):
    """Nested mandatory-conditioned finite references; budget is fraction of free nodes.
    A separate all-node uniform ensemble is not implicitly substituted.
    """
    n=case['n']; must=mandatory(case); free=sorted(set(range(n))-must)
    if draws<1: raise ValueError('positive draws required')
    rng=random.Random(seed); out=[]
    for j in range(draws):
        order=rng.sample(free,len(free))
        for b in (Q(1,4),Q(1,2)):
            k=math.floor(b*len(free)); D=sorted(must|set(order[:k]))
            out.append(dict(draw=j,budget=str(b),drivers=D,actual_fraction=str(Q(len(D),n))))
    return out


def pair_counts(T,H):
    # producer window k after consumer window j; equal-window pairs are possible
    # closure opportunities, not guaranteed paths. Includes repeated occurrences.
    all_pairs=sum(T.values())*sum(H.values()); late=sum(a*b for j,a in T.items() for k,b in H.items() if k>j)
    return late,all_pairs


def topology(case,budget):
    n=case['n']; L=len(case['snapshots']); tail=[Counter() for _ in range(n)]; head=[Counter() for _ in range(n)]; effective=[Counter() for _ in range(n)]
    mon=defaultdict(Counter); occurrence=0; mt=mh=overlap=0; parents=list(range(n)); labels=defaultdict(set)
    def root(v):
        while parents[v]!=v: v=parents[v]
        return v
    for k,s in enumerate(case['snapshots']):
        for e in s:
            budget.tick(); T=tuple(e['tail']); H=tuple(e['head']); E=set(H)-set(T)
            occurrence+=1;mt+=len(T)>1;mh+=len(H)>1;overlap+=bool(set(T)&set(H))
            for v in T:tail[v][k]+=1
            for v in H:head[v][k]+=1
            for v in E:effective[v][k]+=1
            mon[T][(k,H)]+=1
            if e['free']:labels[e['parameter']].add(k)
            vertices=sorted(set(T)|set(H));a=root(vertices[0])
            for v in vertices[1:]:parents[root(v)]=a
    ds=[sum(x.values()) for x in effective]; total=sum(ds);dt=[sum(x.values()) for x in tail];st=sum(dt)
    late=den=0; nodes=[]; must=mandatory(case)
    for v in range(n):
        a,b=pair_counts(tail[v],effective[v]);late+=a;den+=b
        nodes.append(dict(node=v,mandatory=v in must,tail_degree=sum(tail[v].values()),head_degree=sum(head[v].values()),effective_head_degree=ds[v],late_dependency=frac(a,b),tail_windows=len(tail[v]),effective_head_windows=len(effective[v]),first_tail=min(tail[v],default=None),first_effective_head=min(effective[v],default=None)))
    # Fraction of same-tail occurrence pairs that are in different windows AND
    # have different head sets. Distinguishes temporal direction diversity.
    sep=possible=0
    for counts in mon.values():
        budget.tick(len(counts)); size=sum(counts.values());possible+=math.comb(size,2)
        by_k=Counter();by_h=Counter()
        for (k,h),v in counts.items():by_k[k]+=v;by_h[h]+=v
        sep+=math.comb(size,2)-sum(math.comb(v,2) for v in by_k.values())-sum(math.comb(v,2) for v in by_h.values())+sum(math.comb(v,2) for v in counts.values())
    comps=Counter(root(v) for v in range(n))
    return dict(n=n,windows=L,occurrences=occurrence,occurrence_density=Q(occurrence,n*L),multi_tail=frac(mt,occurrence),multi_head=frac(mh,occurrence),overlap=frac(overlap,occurrence),turnover=turnover(case),late_dependency=frac(late,den),late_pair_count=den,same_tail_separation=frac(sep,possible),same_tail_pair_count=possible,head_cv2=Q(n*sum(x*x for x in ds),total*total)-1 if total else None,tail_cv2=Q(n*sum(x*x for x in dt),st*st)-1 if st else None,mandatory_fraction=Q(len(must),n),largest_component=Q(max(comps.values()),n),shared_parameter_fraction=frac(sum(len(v)>1 for v in labels.values()),len(labels)),nodes=nodes)


def enc(x):
    if isinstance(x,Q):return str(x)
    if isinstance(x,dict):return {k:enc(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [enc(v) for v in x]
    return x


def features(case,task,budget):
    refs=ref_design(case,task['reference_seed'],task['reference_draws']); static=average(case); n=case['n']; info=topology(case,budget)
    rows=[]; node_gain=defaultdict(list)
    for ref in refs:
        budget.tick();D=ref['drivers'];a=activation(static,D,budget)[-1];s=activation(case,D,budget)[-1]
        if not s<=a:raise AssertionError('activation inclusion')
        rows.append(dict(ref,activation_obstruction=frac(len(a)-len(s),n-len(D)),static_coverage=Q(len(a),n),switch_coverage=Q(len(s),n)))
        # Optional, only in a separately configured feature task. All nodes, not 30-node sample.
        if task.get('node_marginal',False) and ref['budget']=='1/4':
            for v in range(n):
                if v in D:continue
                a1=activation(static,D+[v],budget)[-1];s1=activation(case,D+[v],budget)[-1]
                node_gain[v].append(Q((len(s1)-len(s))-(len(a1)-len(a)),n))
    for r in info['nodes']:
        vals=node_gain[r['node']];r.update(temporal_marginal_activation=avg(vals),eligible_reference_draws=len(vals))
    return enc(dict(case_sha256=dynamic_hash(case),topology=info,references=rows,scope='finite_reference_topology_only'))


def rank_features(case,task,budget):
    static=average(case);n=case['n'];rows=[];scope=task['rank_scope']
    if scope not in ('point','generic'):raise ValueError('invalid rank scope')
    def rank(c,D,states):
        if scope=='generic':return declared_rank(c,D,True,budget,states)
        M,_=incidence(c,D,True,'point',budget,states);return rank_exact(M,budget)
    for ref in ref_design(case,task['reference_seed'],task['reference_draws']):
        budget.tick();D=ref['drivers']; a=activation(static,D,budget);s=activation(case,D,budget)
        if not s[-1]<=a[-1]:raise AssertionError('activation inclusion')
        ra=rank(static,D,a);rs=rank(case,D,s);r0=rank(case,D,[a[-1]]*len(s))
        if not max(ra,rs)<=r0<=n-len(D):raise AssertionError('rank containment')
        # Aggregation is a columnwise weighted sum over the SAME parameter field.
        # Both generic ranks at fixed frozen durations; never a full terminal rank.
        d=n-len(D)
        rows.append(dict(ref,rank_static=ra,rank_switch=rs,rank_reference=r0,flux_gain=frac(r0-ra,d),rank_loss=frac(r0-rs,d),rank_net=frac(rs-ra,d)))
    return enc(dict(case_sha256=dynamic_hash(case),references=rows,scope=scope,rank_predicate='active_incidence_rank_fixed_dwell'))


def product_case(spec):
    """Exact product family. Each four-node component is a role cycle or a
    two-source broadcast. Remainder coordinates are isolated and mandatory.
    Vary schedules and split fraction, not arbitrary formula labels.
    """
    n=spec['n'];q=n//4; kinds=spec['kinds']; orders=spec['orders']; split=spec['split']
    if n<4 or len(kinds)!=q or len(orders)!=q or len(split)!=q:raise ValueError('invalid product specification')
    S=[[],[],[]]
    for j in range(q):
        o=4*j;perm=orders[j]
        if sorted(perm)!=[0,1,2] or kinds[j] not in ('cycle','broadcast') or type(split[j]) is not bool:raise ValueError('invalid block specification')
        if kinds[j]=='cycle':
            for k,i in enumerate(perm):S[k].append(make_edge([o,o+1+i],[o+1+(i+1)%3],f'block_{j}_{i}',1))
        else:
            for i,k in enumerate([perm[0],perm[1] if split[j] else perm[0]]):S[k].append(make_edge([o,o+1],[o+2+i],f'block_{j}_{i}',1))
    return validate(dict(n=n,drivers=[],snapshots=S,durations=['1']*3,metadata=dict(source='analytical_product',family='schedule_product',product_spec=spec)))


def product_truth(case,task,budget):
    spec=task['product_spec']; expected=product_case(spec)
    if dynamic_hash(case)!=dynamic_hash(expected):raise ValueError('product truth case mismatch')
    n=case['n']; q=n//4; local={m:[] for m in ('static','original','reverse')}
    for j in range(q):
        budget.tick();o=4*j;perm=spec['orders'][j]
        for mode in local:
            if spec['kinds'][j]=='cycle':
                eligible=[]
                for v in range(3):
                    # Independent one-seed propagation on three-cycle, not production solver.
                    a={v}
                    if mode=='static':a={0,1,2}
                    else:
                        for i in perm if mode=='original' else reversed(perm):
                            if i in a:a.add((i+1)%3)
                    if len(a)==3:eligible.append(v)
                F=[[o,o+1+v] for v in eligible]
            else:
                F=[[o,o+1]] if mode!='static' and spec['split'][j] else [[o,o+1,o+2],[o,o+1,o+3]]
            if not F:raise AssertionError('empty local optimum')
            local[mode].append(F)
    for v in range(4*q,n):
        for m in local:local[m].append([[v]])
    models={}
    for m,blocks in local.items():
        p=[Q(0)]*n
        for F in blocks:
            for D in F:
                for v in D:p[v]+=Q(1,len(F))
        minimum=sum(len(F[0]) for F in blocks);count=math.prod(map(len,blocks))
        if sum(p)!=minimum:raise AssertionError('product marginal sum')
        models[m]=dict(minimum=minimum,count=count,marginals=p,local_optimal_families=blocks)
    pairs=[]
    for a,b in (('static','original'),('original','reverse')):
        A,B=models[a],models[b]; inter=math.prod(len({tuple(x) for x in X}&{tuple(y) for y in Y}) for X,Y in zip(local[a],local[b])); same=A['minimum']==B['minimum']
        tv=1-Q(inter,max(A['count'],B['count']));jac=1-Q(inter,A['count']+B['count']-inter)
        ok=math.prod(sum(any(set(E)<=set(D) for E in Y) for D in X) for X,Y in zip(local[a],local[b]))
        pairs.append(dict(left=a,right=b,intersection=inter,tv=tv,jaccard=jac,transfer=Q(ok,A['count'])))
    return enc(dict(case_sha256=dynamic_hash(case),models=models,pairs=pairs,scope='proved_positive_independent_blocks_all_weights_dwell'))


def screen_minimum(case,task,budget,activation_record=None,*,prior=None,stop_at=None):
    """Exact proof bounds, never a heuristic optimum. Enumerate a cardinality
    layer only if it fits a fixed candidate cap; large layers remain unknown.
    Activation branch-and-bound is the existing independent component solver.
    """
    from .activation_minimum import activation_bounds
    from .algebra import driver_lower
    from .structural import generic_driver_lower
    n=case['n'];scope=task['rank_scope'];must=mandatory(case);free=sorted(set(range(n))-must)
    act=activation_record if activation_record is not None else activation_bounds(case,budget,search_operations=task['activation_operations'],
                                                                                    use_ilp=task.get('activation_use_ilp', True))
    base=generic_driver_lower(case,budget) if scope=='generic' else driver_lower(case,budget)['m_lower']
    lower=max(base,act['lower']); witness=list(range(n)); visited=0; excluded=[]; trap_layers=[]
    if prior is not None:
        if prior['case_sha256']!=dynamic_hash(case) or prior['scope']!=scope or prior['activation']!=act or prior['base_lower']!=base:
            raise ValueError('screen continuation identity mismatch')
        lower=prior['incidence_lower'];witness=list(prior['incidence_witness']);visited=prior['visited'];excluded=list(prior['excluded_layers']);trap_layers=list(prior.get('trap_layers',[]))
        if excluded!=list(range(max(base,act['lower']),lower)) or not lower<=len(witness):raise ValueError('screen continuation bounds')
    windows=None
    if task.get('bitset_screen'):
        from .v36_search import prepared_activation,bitset_states,prepared_support,support_full
        windows=prepared_activation(case);support=prepared_support(windows)
    def passes(D):
        if windows is not None:
            masks=bitset_states(D,windows,budget)
            if masks[-1].bit_count()<n or not support_full(n,D,masks,support,budget):return False
            states=[{v for v in range(n) if mask & (1<<v)} for mask in masks]
        else:states=activation(case,D,budget)
        if len(states[-1])<n:return False
        if scope=='generic':r=declared_rank(case,D,True,budget,states)
        else:
            M,_=incidence(case,D,True,'point',budget,states);r=rank_exact(M,budget)
        return len(D)+r==n
    try:
        if prior is None:
            seeds=sorted(v for x in act['components'] for v in x['seeds'])
            if passes(seeds):witness=seeds
            # A deterministic feasible-screen incumbent (NOT a terminal witness).
            for v in free[:task['greedy_limit']]:
                budget.tick()
                if v in witness:
                    D=[x for x in witness if x!=v]
                    if passes(D):witness=D
        if lower>len(witness):raise AssertionError('screen bounds contradict')
        cap=task['enum_cap']
        while lower<len(witness) and (stop_at is None or lower<stop_at):
            k=lower-len(must);layer=math.comb(len(free),k)
            use_trap=task.get('trap_screen') and layer>4096
            if use_trap:
                from .v36_search import screen_layer
                found=screen_layer(case,lower,passes,budget)
            else:
                if layer>cap-visited:break
                found=None
                for rest in itertools.combinations(free,k):
                    budget.tick();visited+=1;D=sorted(must|set(rest))
                    if passes(D):found=D;break
            if found is not None:witness=found;break
            if use_trap:trap_layers.append(lower)
            excluded.append(lower);lower+=1
    except ResourceLimit:
        pass
    return dict(case_sha256=dynamic_hash(case),scope=scope,activation=act,incidence_lower=lower,incidence_upper=len(witness),incidence_witness=witness,base_lower=base,excluded_layers=excluded,visited=visited,**({'trap_layers':trap_layers} if task.get('trap_screen') else {}))


def replay_screen(case,task,r,budget,*,activation_verified=False):
    from .activation_minimum import replay_activation_bounds
    from .algebra import driver_lower
    from .structural import generic_driver_lower
    n=case['n'];scope=task['rank_scope'];must=mandatory(case);free=sorted(set(range(n))-must)
    if r['case_sha256']!=dynamic_hash(case) or r['scope']!=scope:raise ValueError('screen identity')
    if not activation_verified:replay_activation_bounds(case,r['activation'],budget)
    base=generic_driver_lower(case,budget) if scope=='generic' else driver_lower(case,budget)['m_lower']
    windows=None
    if task.get('bitset_screen'):
        from .v36_search import prepared_activation,bitset_states,prepared_support,support_full
        windows=prepared_activation(case);support=prepared_support(windows)
    def passes(D):
        if windows is not None:
            masks=bitset_states(D,windows,budget)
            if masks[-1].bit_count()<n or not support_full(n,D,masks,support,budget):return False
        # Independently reconstruct original activation states for all survivors.
        states=activation(case,D,budget)
        if len(states[-1])<n:return False
        if scope=='generic':rank=declared_rank(case,D,True,budget,states)
        else:
            M,_=incidence(case,D,True,'point',budget,states);rank=rank_exact(M,budget)
        return len(D)+rank==n
    lo=max(base,r['activation']['lower']);D=r['incidence_witness'];hi=r['incidence_upper']
    if r['base_lower']!=base or D!=sorted(set(D)) or not must<=set(D)<=set(range(n)) or len(D)!=hi or not lo<=r['incidence_lower']<=hi<=n or not passes(D):raise ValueError('screen witness/lower mismatch')
    if r['excluded_layers']!=list(range(lo,r['incidence_lower'])):raise ValueError('screen exclusion gaps')
    traps=r.get('trap_layers',[])
    if not isinstance(traps,list) or any(type(x) is not int for x in traps) or traps!=sorted(set(traps)) or not set(traps)<=set(r['excluded_layers']) or (traps and not task.get('trap_screen')):raise ValueError('invalid trap exclusion layers')
    count=0
    for size in r['excluded_layers']:
        if size in traps:
            from .v36_search import screen_layer
            if screen_layer(case,size,passes,budget) is not None:raise ValueError('false trap exclusion')
            continue
        count+=math.comb(len(free),size-len(must))
        if count>task['enum_cap']:raise ValueError('screen cap exceeded')
        for rest in itertools.combinations(free,size-len(must)):
            budget.tick()
            if passes(sorted(must|set(rest))):raise ValueError('false exclusion')
    if not count<=r['visited']<=task['enum_cap']:raise ValueError('screen visit count')
    return {'verified':True,'kind':'story_scale_screen'}
