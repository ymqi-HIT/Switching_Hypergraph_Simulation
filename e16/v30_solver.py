"""Proof-carrying budgeted selection and census. Unknown is never false."""
import copy,itertools,math,random,time,os
from pathlib import Path
from .model import write_json,digest,read_json
from fractions import Fraction as Q
from .model import Budget,ResourceLimit,with_drivers,validate,seed_for
from .algebra import activation,mandatory,screen,prepare_point_columns,driver_lower,incidence,rank_exact
from .analysis import evaluate
from .verification import verify_evaluation
from .structural import generic_rank_upper,generic_driver_lower
from .activation_minimum import activation_bounds,replay_activation_bounds


def parameter_draw(c,seed,j,joint=False):
    # j=0 is the frozen point. Other points respect declared sharing and factors.
    if j==0:return c
    c=copy.deepcopy(c); rng=random.Random(seed_for(seed,'parameter',j));values={}
    for snap in c['snapshots']:
        for e in snap:
            if e['free']:
                v=values.setdefault(e['parameter'],Q(rng.randint(1,9),rng.randint(1,9)))
                e['gain']=str(v*Q(e.get('gain_factor','1')))
    if joint and len(c["snapshots"])>1 and j%2==0:
        c["durations"]=[str(Q(t)*Q(rng.randint(1,5),rng.randint(1,5))) for t in c["durations"]]
    return validate(c)


def _rank_eval(c,D,cfg,budget,scope='point',seed=0,full_only=False,checkpoint=lambda _:None):
    if cfg.get('v35_revision'):budget=budget.branch(cfg['candidate_seconds'])
    n=c['n'];c=with_drivers(c,sorted(D));l=len(D);u=n; proofs=[]; upper_proof=None
    def save_rank():
        checkpoint(dict(lower=l,upper=u,drivers=sorted(D),proofs=copy.deepcopy(proofs),scope=scope,upper_proof=upper_proof))
    save_rank()
    try:
        u=screen(c,budget=budget)['rho_upper'] if scope=='point' else generic_rank_upper(c,budget,support=True)
        if scope!='point' and u>l and not cfg.get('v34_revision'):
            try:u=min(u,generic_rank_upper(c,budget.branch(cfg['candidate_seconds']),support=False))
            except ResourceLimit:pass
        upper_proof='screen' if scope=='point' else 'generic_rank'
    except ResourceLimit:return dict(lower=l,upper=n,drivers=sorted(D),proofs=[],scope=scope)
    save_rank()
    if cfg.get('v33_invariant_motifs'):
        from .v33_invariants import rank
        cert=rank(c,budget)
        if cert is not None:
            from .model import dynamic_hash
            from .analysis import classify
            r=cert['rank_lower'];ev=dict(case_sha256=dynamic_hash(c),n=n,drivers=sorted(D),rho_lower=r,rho_upper=r,necessary=dict(rho_upper=n,scope='ambient_dimension_only'),upper_proof_kind='ambient_only',certificates=[cert],failures=[],status=classify(r,r,n))
            return dict(lower=r,upper=r,drivers=sorted(D),proofs=[dict(case=c,record=ev)],scope=scope,upper_proof='ordered_invariant_motifs')
    if u<l:raise AssertionError('upper < direct inputs')
    if full_only and u<n:return dict(lower=l,upper=u,drivers=sorted(D),proofs=[],scope=scope,upper_proof=upper_proof)
    if scope!='point' and not cfg.get('v34_revision'):
        from .structural import is_static_linear
        from .oracles import static_linear_family
        if is_static_linear(c):
            try:
                r=static_linear_family(c,budget.branch(cfg['candidate_seconds']))['generic_rank']
                return dict(lower=r,upper=r,drivers=sorted(D),proofs=[],scope=scope,upper_proof='symbolic_static_Kalman')
            except ResourceLimit:pass
    if u>l:
        draws=1 if scope=='point' else cfg['parameter_draws']
        for j in range(draws):
            if cfg.get('v35_revision'):
                from .v34_resources import remaining
                try:
                    left=remaining(budget,cfg['candidate_seconds'])
                except ResourceLimit:break
                # First frozen point gets a larger share; later points divide the remainder.
                per_draw=left if draws-j==1 else left*0.65 if j==0 else left/(draws-j)
            else:per_draw=cfg['candidate_seconds']
            p=parameter_draw(c,seed,j,joint=scope=='generic');last=[]
            def retain(z):
                last[:]=[z]
                if cfg.get('v34_revision'):
                    rec=copy.deepcopy(z)
                    for cert in rec['certificates']:
                        if cert.get('dimension_exact'):rec['rho_upper']=min(rec['rho_upper'],cert['rank_lower'])
                    from .analysis import classify
                    rec['status']=classify(rec['rho_lower'],rec['rho_upper'],n)
                    checkpoint(dict(lower=max(l,rec['rho_lower']),upper=min(u,rec['rho_upper']) if scope=='point' else u,drivers=sorted(D),proofs=copy.deepcopy(proofs)+[dict(case=p,record=rec)],scope=scope,upper_proof=upper_proof))
                folder=os.environ.get('V31_PENDING_DIR')
                if folder and (z['rho_lower']>len(D) or z['rho_upper']<n):
                    payload=dict(case=p,record=z)
                    write_json(Path(folder)/(digest(payload)+'.json'),payload)
            try:
                if cfg.get('v34_revision'):
                    from .proof_refinement import bounded_call
                    import threading
                    if threading.current_thread() is threading.main_thread():bounded_call(lambda b:evaluate(p,cfg['certificate'],b,retain,persist=False),budget,per_draw)
                    else:evaluate(p,cfg['certificate'],budget.branch(per_draw),retain,persist=False)
                else:evaluate(p,cfg['certificate'],budget.branch(per_draw),retain,persist=False)
            except ResourceLimit:pass
            if last:
                rec=last[-1]
                # Producer evidence is retained immediately. Publication is
                # conditioned on the separate, independently budgeted replay.
                # A partial checkpoint may contain an exact certificate but
                # a loose upper bound; tighten only using that certificate.
                for cert in rec['certificates']:
                    if cert.get('dimension_exact'):
                        rec['rho_upper']=min(rec['rho_upper'],cert['rank_lower'])
                from .analysis import classify
                rec['status']=classify(rec['rho_lower'],rec['rho_upper'],n)
                proofs.append(dict(case=p,record=rec));l=max(l,rec['rho_lower'])
                if scope=='point':u=min(u,rec['rho_upper'])
                save_rank()
                if l==u:break
    if cfg.get('v34_revision') and scope!='point' and l<u:
        # Point rank witnesses apply to the declared family; symbolic work is last.
        from .structural import is_static_linear
        from .proof_refinement import bounded_call
        try:
            u=min(u,bounded_call(lambda b:generic_rank_upper(c,b,support=False),budget,cfg.get('v34_symbolic_seconds',2)))
            save_rank()
        except ResourceLimit:pass
        if l<u and is_static_linear(c) and n<=cfg.get('v34_symbolic_max_n',8):
            from .v34_resources import symbolic_static
            try:
                r=symbolic_static(c,budget,cfg.get('v34_symbolic_seconds',2))
                if not l<=r<=u:raise AssertionError('symbolic rank contradicts witnesses')
                l=u=r;upper_proof='symbolic_static_Kalman';save_rank()
            except ResourceLimit:pass
    if not l<=u:raise AssertionError('rank contradiction')
    return dict(lower=l,upper=u,drivers=sorted(D),proofs=proofs,scope=scope,upper_proof=upper_proof)


from collections import OrderedDict
_rank_cache=OrderedDict()
def _rank_eval_cached(c,D,cfg,budget,scope='point',seed=0,full_only=False,checkpoint=lambda _:None):
    from .model import dynamic_hash
    budget.tick()
    key=(dynamic_hash(with_drivers(c,sorted(D))),scope,seed if scope!='point' else None,digest(cfg['certificate']),cfg['parameter_draws'],bool(cfg.get('v33_invariant_motifs')),bool(cfg.get('v34_revision')),bool(full_only))
    if not os.environ.get('V31_NO_CACHE') and key in _rank_cache:
        _rank_cache.move_to_end(key);r=copy.deepcopy(_rank_cache[key]);checkpoint(r);return r
    disk=os.environ.get('V32_CACHE_DIR') if not os.environ.get('V31_NO_CACHE') else None
    path=Path(disk)/(digest(key)+'.json') if disk else None
    if path and path.exists():
        try:
            entry=read_json(path);r=entry['result']
            if entry['key_sha256']==digest(key) and r['drivers']==sorted(D) and r['scope']==scope and r['lower']==r['upper'] and entry['result_sha256']==digest(r):
                # Cached producer evidence is still replayed independently on use.
                _rank_cache[key]=copy.deepcopy(r)
                if len(_rank_cache)>128:_rank_cache.popitem(last=False)
                checkpoint(r);return r
        except (OSError,ValueError,KeyError,TypeError):pass
    if cfg.get('v34_revision') and scope!='point' and not os.environ.get('V31_NO_CACHE'):
        # Reuse only full-rank fixed-point witness, never a point-only exclusion.
        for flag in (full_only,not full_only):
            pk=(key[0],'point',None,*key[3:-1],bool(flag));q=_rank_cache.get(pk)
            pp=Path(disk)/(digest(pk)+'.json') if disk else None
            if q is None and pp and pp.exists():
                try:
                    e=read_json(pp)
                    if e['key_sha256']==digest(pk) and e['result_sha256']==digest(e['result']):q=e['result']
                except (OSError,ValueError,KeyError,TypeError):pass
            if q and q['scope']=='point' and q['drivers']==sorted(D) and q['lower']==q['upper']==c['n']:
                r=copy.deepcopy(q);r['scope']=scope;r['upper_proof']=None;checkpoint(r);return r
    r=_rank_eval(c,D,cfg,budget,scope,seed,full_only,checkpoint);checkpoint(r)
    if not os.environ.get('V31_NO_CACHE') and r['lower']==r['upper']:
        _rank_cache[key]=copy.deepcopy(r)
        if len(_rank_cache)>128:_rank_cache.popitem(last=False)
        if path:write_json(path,dict(key_sha256=digest(key),result_sha256=digest(r),result=r))
    return r


def rank_eval(c,D,cfg,budget,scope='point',seed=0,full_only=False,checkpoint=lambda _:None):
    def evaluate_drivers():
        if cfg.get('terminal_cuts',False):
            from .dynamical_cuts import rank_exclusion
            try:
                excluded=rank_exclusion(c,D,scope,budget.branch(cfg.get('terminal_cuts_seconds',1.25)))
            except ResourceLimit:
                excluded=None
            if excluded is not None:
                checkpoint(excluded)
                return excluded
        return _rank_eval_cached(c,D,cfg,budget,scope,seed,full_only,checkpoint)

    if not cfg.get('v37_revision'):
        return evaluate_drivers()
    from .v37_search import event
    from .model import dynamic_hash
    from .v34_resources import remaining
    started=time.monotonic();r=None;status='interrupted'
    try:
        available=remaining(budget,cfg['candidate_seconds'])
        event('candidate_start',drivers=sorted(D),scope=scope,case_sha256=dynamic_hash(with_drivers(c,sorted(D))),seed=seed,full_only=full_only,certificate_sha256=digest(cfg['certificate']),available_seconds=available)
        r=evaluate_drivers()
        status='full_rank' if r['lower']==c['n'] else 'strict_rejection' if r['upper']<c['n'] else 'unresolved'
        return r
    finally:
        event('candidate_end',drivers=sorted(D),scope=scope,seed=seed,lower=r['lower'] if r else None,upper=r['upper'] if r else None,upper_proof=r.get('upper_proof') if r else None,status=status,elapsed_seconds=time.monotonic()-started)


def screen_score(c,D,budget,prepared,kind):
    a=activation(c,D,budget)
    if kind=='activation':return (len(a[-1]),)
    s=screen(c,D,budget,prepared=prepared,states=a)
    return (s['rho_upper'],len(a[-1]))


def candidates(c,b,seed,budget,kind='incidence',starts=3,warm=None):
    """Multiple greedy starts and exact-budget exchanges; no target peeking."""
    n=c['n']; rng=random.Random(seed); must=mandatory(c); prep=prepare_point_columns(c,budget) if kind!='activation' else None
    used=set()
    def score(D):return screen_score(c,D,budget,prep,kind)
    pools=[]
    if warm is not None:
        D=set(warm)
        if len(D)!=b:raise ValueError('warm budget mismatch')
        pools.append((D,score(D)));used.add(tuple(sorted(D)));yield sorted(D)
        # Cheap local searches before an expensive new greedy start.
        for _ in range(min(n,32)):
            budget.tick();oldD,old=pools[0];rem=sorted(oldD-must) if len(must)<=b else sorted(oldD);add=sorted(set(range(n))-oldD)
            if not rem or not add:break
            X=oldD-{rng.choice(rem)}|{rng.choice(add)};s=score(X);key=tuple(sorted(X))
            if s>=old and key not in used:
                pools[0]=(X,s);used.add(key);yield list(key)
    for _ in range(starts):
        order=list(range(n));rng.shuffle(order);D=set(must) if len(must)<=b else set(order[:b])
        while len(D)<b:
            v=max((v for v in order if v not in D),key=lambda v:score(D|{v}));D.add(v)
        pools.append((D,score(D)));key=tuple(sorted(D))
        if key not in used:used.add(key);yield list(key)
    # Round-robin across independent starts, avoiding domination by first start.
    for _ in range(min(3*n,150)):
        for i,(D,old) in enumerate(pools):
            budget.tick();rem=sorted(D-must) if len(must)<=b else sorted(D);add=sorted(set(range(n))-D)
            if not rem or not add:continue
            X=D-{rng.choice(rem)}|{rng.choice(add)};s=score(X)
            if s>=old:
                pools[i]=(X,s);key=tuple(sorted(X))
                if key not in used:used.add(key);yield list(key)


def guided_candidates(c,seq,cfg,budget,seed):
    opt=cfg.get('v32_selection',{});batch=opt.get('batch',0)
    if not batch:
        yield from seq;return
    from .v32_sensitivity import pulse_witness,safe_score
    prep=prepare_point_columns(c,budget);seen=set()
    while True:
        rows=[];batch_rows=list(itertools.islice(seq,batch))
        if not batch_rows:return
        for D in batch_rows:
            key=tuple(D)
            if key in seen:continue
            seen.add(key);ceiling=screen_score(c,D,budget,prep,'incidence')
            rows.append((D,ceiling))
        if not rows:continue
        scored=[]
        for D,ceiling in rows:
            p=with_drivers(c,D);q=None
            if ceiling[0]==c['n'] and any(len(e['tail'])>1 for s in c['snapshots'] for e in s):
                from .v32_dynamics import matched_grid,witness_on_grid
                w=witness_on_grid(p,D,matched_grid({'candidate':c}),seed)
                q=safe_score(p,w,budget.branch(opt.get('seconds',.3)))
            score=(q['rank'],q['sigma_min'],q['logdet']) if q else (-1,0.,0.)
            scored.append((ceiling[0],score,ceiling[1],D))
        for _,_,_,D in sorted(scored,reverse=True):yield D


def choose_budget(c,b,cfg,budget,seed,scope='point',kind='incidence',checkpoint=lambda x:None,warm=None,full_only=False):
    # Direct-input bound on a frozen deterministic fallback, not claimed optimal.
    rng=random.Random(seed);n=c['n'];must=sorted(mandatory(c));order=must+rng.sample(sorted(set(range(n))-set(must)),n-len(must))
    best=dict(drivers=sorted(order[:b]),lower=b,upper=n,scope=scope,proofs=[],origin='fallback')
    ledger=[];checkpoint(dict(best=best,attempts=ledger))
    if cfg.get('v34_revision') and cfg.get('v34_two_stage',True):
        from .v34_resources import remaining
        fast=copy.deepcopy(cfg);fast['candidate_seconds']=min(1.5,cfg['candidate_seconds']);fast['parameter_draws']=1
        fast['certificate']['modules']=[]
        o=fast['certificate']['v32_high_order'];o.update(orders=[2,4,6],initial_order=4,jet_seconds=1.2,max_jet_trials=1,lift_seconds=.4,taylor_seconds=.3)
        def record(rec):
            nonlocal best
            rec=dict(rec,origin='certified_feasible' if rec['lower']==n else 'evaluated_candidate')
            ledger.append(rec)
            if len(ledger)==1 or (rec['lower'],rec['upper'])>(best['lower'],best['upper']):best=rec
            checkpoint(dict(best=best,attempts=ledger))
        def partial(rec):
            q=dict(rec,origin='certified_feasible' if rec['lower']==n else 'evaluated_candidate')
            a=q if not ledger or (q['lower'],q['upper'])>(best['lower'],best['upper']) else best
            checkpoint(dict(best=a,attempts=ledger+[q]))
        try:
            cap=remaining(budget,cfg['budget_search_seconds']);first=budget.branch(cap*.55)
            seq=candidates(c,b,seed,first,kind,cfg['starts'],warm=warm)
            first_candidate=next(seq,None)
            guided=itertools.chain([first_candidate] if first_candidate is not None else [],guided_candidates(c,seq,fast,first,seed),[best['drivers']])
            try:
                for D in guided:
                    first.tick()
                    if any(z['drivers']==D for z in ledger):continue
                    record(rank_eval(c,D,fast,first,scope,seed,full_only=full_only,checkpoint=partial))
                    if best['lower']==n or len(ledger)>=min(6,cfg['candidate_cap']):break
            except ResourceLimit:pass
            if best['lower']<n:
                # Refine promising candidates, reserving a share for each.
                ranked=sorted((z for z in ledger if z['upper']==n),key=lambda z:z['lower'],reverse=True)[:3]
                if not ranked:ranked=[best]
                for i,z in enumerate(ranked):
                    budget.tick();piece=budget.branch(remaining(budget,cfg['budget_search_seconds'])/(len(ranked)-i))
                    record(rank_eval(c,z['drivers'],cfg,piece,scope,seed_for(seed,'deep',i),full_only=full_only,checkpoint=partial))
                    if best['lower']==n:break
        except ResourceLimit:pass
        return dict(best=best,attempts=ledger)
    try:
        seq=candidates(c,b,seed,budget,kind,cfg['starts'],warm=warm)
        if warm is not None:
            # Evaluate the incumbent deletion immediately, then guide local swaps.
            # Do not spend a large batch creating a fresh start before using warm.
            first=next(seq,None);guided=itertools.chain([first] if first is not None else [],guided_candidates(c,seq,cfg,budget,seed),[best['drivers']])
        else:guided=itertools.chain(guided_candidates(c,seq,cfg,budget,seed),[best['drivers']])
        for D in guided:
            budget.tick()
            if any(z['drivers']==D for z in ledger):continue
            def partial(r):
                if cfg.get('v34_revision'):
                    q=dict(r,origin='certified_feasible' if r['lower']==n else 'evaluated_candidate')
                    a=q if not ledger or (q['lower'],q['upper'])>(best['lower'],best['upper']) else best
                    checkpoint(dict(best=a,attempts=ledger+[q]))
            rec=rank_eval(c,D,cfg,budget,scope,seed,full_only=full_only,checkpoint=partial);rec['origin']='certified_feasible' if rec['lower']==n else 'evaluated_candidate';ledger.append(rec)
            # Choose largest proven rank, then necessary ceiling, deterministic tie.
            if not ledger[:-1] or (rec['lower'],rec['upper'])>(best['lower'],best['upper']):best=rec
            checkpoint(dict(best=best,attempts=ledger))
            if best['lower']==n or len(ledger)>=cfg['candidate_cap']:break
    except ResourceLimit:pass
    return dict(best=best,attempts=ledger)


def minimum(c,cfg,budget,seed,scope,checkpoint,point_parent=None):
    n=c['n'];lo=len(mandatory(c));hi=n;best=dict(drivers=list(range(n)),lower=n,upper=n,proofs=[],scope=scope);exclusions=[];screen_min=None;trace=[];initial_proof={};start=time.monotonic()
    v35=cfg.get('v35_revision',False);v36=cfg.get('v36_revision',False);v37=cfg.get('v37_revision',False);stop_reason='search_finished';stats={'candidate_calls':0,'necessary_rejections':0,'full_rank':0,'unresolved':0,'budget_trials':0};archive={};searched=set()
    def result():
        if v37 and trace and (trace[-1]['lower'],trace[-1]['upper'],trace[-1]['drivers'])!=(lo,hi,best['drivers']):
            trace.append(dict(seconds=time.monotonic()-start,lower=lo,upper=hi,drivers=list(best['drivers']),certificate_kinds=sorted({p['kind'] for z in best.get('proofs',[]) for p in z['record']['certificates']})))
        return dict(lower=lo,upper=hi,best=best,trace=trace,exclusions=exclusions,screen_min=screen_min,scope=scope,initial_proof=initial_proof,**({'termination':'exact' if lo==hi else stop_reason,'search_stats':dict(stats)} if v35 else {}))
    def save():
        if lo>hi:raise AssertionError('minimum lower exceeds certified incumbent')
        trace.append(dict(seconds=time.monotonic()-start,lower=lo,upper=hi,drivers=best['drivers'],certificate_kinds=sorted({p['kind'] for z in best.get('proofs',[]) for p in z['record']['certificates']})))
        if v37:
            from .v37_search import event
            event('incumbent',lower=lo,upper=hi,drivers=list(best['drivers']),elapsed_seconds=time.monotonic()-start)
        checkpoint(result())
    def consider(rec):
        nonlocal hi,best
        if rec['lower']==n and len(rec['drivers'])<hi:hi=len(rec['drivers']);best=rec;save();return
        # A rank-r analytic minor and direct inputs in its missing row
        # coordinates yield a full-rank variational endpoint on the SAME
        # witness trajectory. No new numerical rank claim is needed.
        if not cfg.get('v32_coordinate_completion',False):return
        for proof in rec.get('proofs',[]):
            p=proof['case']
            for jet in proof['record']['certificates']:
                if jet.get('kind') not in ('fixed_amplitude_jet','feedback_amplitude_jet','feedback_linear_modular','mixed_zero_linear_modular') or (jet.get('kind') not in ('feedback_linear_modular','mixed_zero_linear_modular') and jet.get('rank_strategy')!='row_precision'):continue
                if v35 and jet['rank_lower']<n:
                    key=(tuple(p['drivers']),tuple(jet['pivot_rows']))
                    archive[key]=(list(p['drivers']),sorted(set(range(n))-set(jet['pivot_rows'])),jet['rank_lower'])
                    if len(archive)>32:
                        worst=max(archive,key=lambda k:(len(archive[k][0])+n-archive[k][2],-archive[k][2]));archive.pop(worst)
                D=sorted(set(p['drivers'])| (set(range(n))-set(jet['pivot_rows'])))
                if len(D)>=hi:continue
                from .model import dynamic_hash
                a=with_drivers(p,D);cert=dict(kind='jet_coordinate_completion',rank_lower=n,case_sha256=dynamic_hash(a),scope='fixed_duration_dimension_lower_bound',source_drivers=p['drivers'],source_jet=jet)
                ev=dict(case_sha256=dynamic_hash(a),n=n,drivers=D,rho_lower=n,rho_upper=n,necessary=dict(rho_upper=n,scope='ambient_dimension_only'),upper_proof_kind='ambient_only',certificates=[cert],failures=[],status='certified_accessible')
                hi=len(D);best=dict(drivers=D,lower=n,upper=n,scope=scope,proofs=[dict(case=a,record=ev)],origin='jet_coordinate_completion');save()
    from .v37_search import AttemptLedger
    attempt_ledger=AttemptLedger()
    def attempt_key(D,config,trial_seed=seed,allow_partial=False):
        return (tuple(D),digest(config['certificate']),trial_seed if scope!='point' else None,config['parameter_draws'],bool(allow_partial))
    def already_tried(D,config,local,trial_seed=seed,allow_partial=False):
        if v37:
            from .v34_resources import remaining as wall_remaining
            return not attempt_ledger.available(attempt_key(D,config,trial_seed,allow_partial),wall_remaining(local,config['candidate_seconds']))
        return ((tuple(D),digest(config['certificate'])) if v36 else tuple(D)) in searched
    def eval_candidate(D,config,local,trial_seed=seed,allow_partial=False):
        if v35:
            if v37:
                from .v34_resources import remaining as wall_remaining
                granted=wall_remaining(local,config['candidate_seconds'])
            stats['candidate_calls']+=1
            rec=rank_eval(c,D,config,local,scope,trial_seed,full_only=not allow_partial,checkpoint=consider)
            stats['necessary_rejections']+=rec['upper']<n
            stats['full_rank']+=rec['lower']==n
            stats['unresolved']+=rec['lower']<n and rec['upper']==n
            if v37:attempt_ledger.record(attempt_key(D,config,trial_seed,allow_partial),granted,rec['lower']==n or rec['upper']<n)
            searched.add((tuple(D),digest(config['certificate'])) if v36 else tuple(D));consider(rec);return rec
        return rank_eval(c,D,config,local,scope,trial_seed,full_only=True)
    def improve_incumbent(local, opt):
        """Proof-guided deletion at fixed cardinality; scores only prioritize tests."""
        from .v35_search import depth_profile,depth_score
        from .v34_resources import remaining
        while lo<hi:
            old=hi;D=set(best['drivers']);must=mandatory(c);proposals=[]
            prep=prepare_point_columns(c,local)
            for v in sorted(D-must):
                local.tick();P=sorted(D-{v})
                ceiling=screen_score(c,P,local,prep,'incidence')
                if ceiling[0]!=n:continue
                d=depth_score(depth_profile(c,P,local))
                proposals.append((d,P))
            for _,P in sorted(proposals)[:cfg.get('v36_deletion_candidates',4)]:
                if len(P)>=hi:break
                # Distinct pulse attempt is allowed even if a previous portfolio
                # left this set unresolved. An unresolved test is not a rejection.
                q=copy.deepcopy(opt);q['certificate']['v32_high_order']['witness_attempt']=1
                key=(tuple(P),digest(q['certificate']))
                if already_tried(P,q,local):continue
                eval_candidate(P,q,local.branch(min(6,remaining(local))))
            if hi==old:break

    # Execute outside rank-evaluation callbacks (no recursive solver calls).
    neighborhood_used=0.; neighborhood_seen={}
    def improve_new_incumbent():
        nonlocal neighborhood_used
        if not v37 or not cfg.get('v37_neighborhood',True) or lo>=hi:return
        from .v37_search import mixed,neighborhood,neighborhood_config,stage,event
        from .v34_resources import remaining as wall_remaining
        if not mixed(c):return
        if hi>max(lo+12,math.ceil(n*.45)):return
        # Keep the proven V36 lower-continuation lane ahead of extra upper search
        # when structural layers are unresolved and the gap is too wide.
        if screen_min and screen_min.get('trap_layers') and lo<screen_min['incidence_upper'] and hi-lo>n//10 and neighborhood_used==0:return
        allowance=cfg.get('v37_neighborhood_total_seconds',28)-neighborhood_used
        if allowance<=0:return
        try:cap=min(allowance,cfg.get('v37_neighborhood_slice_seconds',10),wall_remaining(budget)*.65)
        except ResourceLimit:return
        if cap<.2:return
        started=time.monotonic();local=budget.branch(cap)
        try:
            with stage('incumbent_neighborhood'):
                while lo<hi:
                    local.tick();D=tuple(best['drivers']);old=hi
                    visit=neighborhood_seen.get(D,0)
                    if visit>=2:break
                    neighborhood_seen[D]=visit+1
                    props=neighborhood(c,D,lo,seed_for(seed,'neighborhood',D) if visit==0 else seed_for(seed,'neighborhood',D,visit),local,
                        cap=cfg.get('v37_neighborhood_cap',160),paired=cfg.get('v37_pair_deletion',True),feedback=cfg.get('v37_feedback_score',True))
                    for j,P in enumerate(props):
                        if j>=cfg.get('v37_neighborhood_trials',12):break
                        sec=min(cfg.get('v37_neighborhood_candidate_seconds',3),wall_remaining(local))
                        opt=neighborhood_config(cfg,sec,attempt=j%2+2*visit)
                        eval_candidate(P,opt,local,trial_seed=seed_for(seed,'near',D,tuple(P)))
                        if hi<old:break
                    if hi==old:break
        except ResourceLimit:pass
        finally:
            spent=time.monotonic()-started;neighborhood_used+=spent
            event('neighborhood_slice',elapsed_seconds=spent,total_seconds=neighborhood_used,lower=lo,upper=hi)

    activation_resume_used=0.
    def resume_activation_if_useful():
        nonlocal act,lo,activation_resume_used
        if not v37 or not cfg.get('v37_activation_resume',True) or not act or exclusions:return
        # Do not repeat a solved structural problem. Focus on the binding
        # activation proof, and only after a feasible upper has been improved.
        target=min(act['upper'],hi-n//10)
        if lo>=target or act['lower']!=lo or act['lower']>=act['upper'] or hi>=n:return
        from .v37_search import continue_activation_bounds,event
        from .v34_resources import remaining as wall_remaining
        allowance=cfg.get('v37_activation_resume_seconds',20)-activation_resume_used
        if allowance<.2:return
        try:sec=min(allowance,wall_remaining(budget)*.45)
        except ResourceLimit:return
        if sec<.2:return
        started=time.monotonic();old=lo
        try:
            z=continue_activation_bounds(c,act,budget.branch(sec),cfg.get('v37_activation_resume_operations',256000000),target)
            act=z;initial_proof['activation']=z;lo=max(lo,z['lower']);save()
        except ResourceLimit:pass
        finally:
            spent=time.monotonic()-started;activation_resume_used+=spent
            event('phase_end',phase='activation_resume',elapsed_seconds=spent,lower_before=old,lower_after=lo)

    def directed_search(local):
        # Screen witnesses and partial minor rows drive proposals, not exclusions.
        from .v35_search import depth_extend,depth_profile,missing_proposals,missing_swaps,focused_config
        if screen_min is None or lo==hi:return
        D=screen_min['incidence_witness'];opt=focused_config(cfg,4)
        if v36:
            from .v36_search import focused_config as focus36
            opt=focus36(cfg,6)
        # Keep a tractable target cardinality based on the desired gap, but
        # continue optimizing after meeting it. Never change L from a score.
        goal=min(hi-1,max(len(D),lo+max(1,n//10)))
        if v36 and goal>=len(mandatory(c)) and goal<hi and any(len(e['tail'])>1 for ss in c['snapshots'] for e in ss):
            # Rebuild at equal cardinality rather than only augmenting the screen witness.
            from .v36_search import depth_candidate
            try:
                P=depth_candidate(c,goal,local.branch(cfg.get('v36_depth_seconds',5)))
                if len(P)<hi:
                    from .structural import generic_rank_upper
                    ceiling=screen(c,P,local)['rho_upper'] if scope=='point' else generic_rank_upper(with_drivers(c,P),local,support=True)
                    if len(P)+n-ceiling<hi:eval_candidate(P,opt,local,allow_partial=True)
            except ResourceLimit:pass
        if len(D)<hi:
            if any(len(e['tail'])>1 for ss in c['snapshots'] for e in ss):
                d=depth_profile(c,D,local)
                if max(d)>8 and len(D)<goal:
                    P=depth_extend(c,D,goal,local)
                    if P!=D and len(P)<hi:eval_candidate(P,opt,local)
            if len(D)<hi:eval_candidate(D,opt,local)
        if v36 and lo<hi:
            try:improve_incumbent(local.branch(cfg.get('v36_deletion_seconds',8)),opt)
            except ResourceLimit:pass
        # Work from the best partial certificates. A different pivot set can
        # yield useful different augmentations at the same budget.
        # Diversify budgets as well as pulse partitions: a larger D need
        # not be easier for a particular truncated witness. Interleave
        # nearby cardinalities, then refresh from newly proved minors.
        ranked=sorted(list(archive.values()),key=lambda x:(len(x[0])+n-x[2],-x[2],x[0]))[:3]
        cap=cfg.get('v35_minor_candidates',24)
        streams=[]
        for j,(src,missing,r) in enumerate(ranked):
            local.tick()
            b=min(hi-1,max(len(src)+1,lo+max(1,n//10)))
            for target in sorted({b,b-1}):
                if len(src)<target<hi:
                    streams.append(iter(missing_proposals(c,src,missing,target,seed_for(seed,'minor',j,target),local,cap)))
        # Round robin so a single truncated witness cannot monopolize search.
        while streams and lo<hi:
            local.tick();next_streams=[]
            for stream in streams:
                try:P=next(stream)
                except StopIteration:continue
                next_streams.append(stream)
                if len(P)>=hi or already_tried(P,opt,local):continue
                eval_candidate(P,opt,local)
                if lo==hi:break
            streams=next_streams
            # Partial minors of newly augmented candidates can suggest swaps.
            fresh=sorted(list(archive.values()),key=lambda x:(len(x[0])+n-x[2],-x[2],x[0]))
            for src,missing,r in fresh[:2]:
                if len(src)>=hi or n-r>3:continue
                for P in missing_swaps(c,src,missing,seed_for(seed,'pivot-swap',tuple(src)),local,cap=3):
                    if already_tried(P,opt,local):continue
                    eval_candidate(P,opt,local)
                    if len(P)>=hi:break
            # No proof claim from exhausting these heuristic streams.
    save()
    if point_parent is not None and scope!='point':
        rec=copy.deepcopy(point_parent['best']);rec['scope']=scope
        # Only a full-rank point witness is promoted, not its point-only upper proof.
        rec['upper_proof']=None;consider(rec)
    try:
        if cfg.get('v33_invariant_motifs'):
            from .v33_invariants import minimum as motif_min
            mm=motif_min(c,budget)
            if mm is not None:
                rec=rank_eval(c,mm['drivers'],cfg,budget,scope,seed)
                if rec['lower']==n:
                    initial_proof['ordered_invariant_motifs']=mm;lo=mm['lower'];consider(rec)
                    if lo==hi:
                        if v37:save()
                        return result()
        # A cheap nontrivial incumbent before attempting difficult low budgets.
        optional=sorted(set(range(n))-mandatory(c))
        if optional and hi==n and cfg['certificate'].get('positive_flux_incumbent'):
            D=sorted(set(range(n))-{optional[0]})
            rec=rank_eval(c,D,cfg,budget.branch(cfg['candidate_seconds']),scope,seed)
            if rec['lower']==n:hi=len(D);best=rec;save()
        # Both proofs use exact arithmetic and the same declared parameter model.
        base=driver_lower(c,budget)['m_lower'] if scope=='point' else generic_driver_lower(c,budget,support=True)
        initial_proof['base_lower']=base;lo=max(lo,base);save()
        try:
            if v36:
                from .v36_search import activation_search,activation_budget
                # Activation is parameter-independent; point lower proof is reusable
                # only for the same dynamics and will be independently replayed.
                from .model import dynamic_hash
                parent_act=(point_parent or {}).get('initial_proof',{}).get('activation')
                if scope!='point' and parent_act and parent_act['case_sha256']==dynamic_hash(c):act=copy.deepcopy(parent_act)
                else:
                    if v37:
                        from .v37_search import event
                        phase_started=time.monotonic();event('phase_start',phase='activation')
                    try:act=activation_search(c,cfg,budget.branch(activation_budget(cfg,c)))
                    finally:
                        if v37:event('phase_end',phase='activation',elapsed_seconds=time.monotonic()-phase_started)
            elif v35:
                from .v35_search import activation_search
                act=activation_search(c,cfg,budget.branch(cfg['screen_seconds']))
            else:act=activation_bounds(c,budget.branch(cfg['screen_seconds']),cfg['activation_operations'],
                                       use_ilp=cfg.get('activation_use_ilp', True))
            if not cfg.get('v33_deferred_screen_replay'):replay_activation_bounds(c,act,budget.branch(cfg['replay_seconds']))
            initial_proof['activation']=act;lo=max(lo,act['lower']);save()
        except ResourceLimit:act=None
        cut_warm=None
        if cfg.get('terminal_cuts',False) and lo<hi:
            from .dynamical_cuts import cut_budget
            from .v37_search import event
            cut_started=time.monotonic()
            cut_lower=lo
            cut_status='completed'
            try:
                local=budget.branch(cfg.get('terminal_cuts_seconds',1.25))
                while lo<hi:
                    receipt,cut_warm=cut_budget(c,scope,lo,local,activation_record=act)
                    if receipt is None:
                        cut_status='proposal' if cut_warm is not None else 'no_applicable_cut'
                        break
                    initial_proof['terminal_cut_budget']=receipt
                    lo=receipt['max_drivers']+1
                    save()
            except ResourceLimit:
                cut_status='resource_limit'
            finally:
                event('phase_end',phase='terminal_cuts',lower_before=cut_lower,lower_after=lo,upper=hi,
                      status=cut_status,elapsed_seconds=time.monotonic()-cut_started)
            if lo==hi:
                return result()
        # Prefer the full necessary-rank witness over activation-only seeds.
        try:
            from .scale_features import screen_minimum,replay_screen
            from .v35_search import screen_task
            task=screen_task(cfg,c,scope)
            sec=cfg['screen_seconds']
            if v36:
                from .v36_search import screen_budget
                sec=screen_budget(cfg,c)
            if v37:
                from .v37_search import event
                phase_started=time.monotonic();event('phase_start',phase='screen')
            try:sm=screen_minimum(c,task,budget.branch(sec),activation_record=act if v35 else None)
            finally:
                if v37:event('phase_end',phase='screen',elapsed_seconds=time.monotonic()-phase_started)
            if not cfg.get('v33_deferred_screen_replay'):replay_screen(c,task,sm,budget.branch(cfg['replay_seconds']))
            screen_min=sm;lo=max(lo,sm['incidence_lower']);save()
            D=sm['incidence_witness'];quick=copy.deepcopy(cfg)
            if cfg.get('v32_coordinate_completion'):
                quick['certificate']['v32_high_order']['completion_hint']=max(0,min(3,hi-len(D)-1))
            # Exact polynomial-time Lin-Liu-Slotine-Barabasi proposal for static pairwise linear cases.
            if all(len(e['tail'])==1 and len(e['head'])==1 for s in c['snapshots'] for e in s) and len(c['snapshots'])==1:
                try:
                    from .structural import exact_static_linear_structural_minimum
                    lin_exact=exact_static_linear_structural_minimum(c,budget.branch(cfg.get('v33_linear_seconds',3)))
                    if lin_exact is not None and len(lin_exact['drivers'])<hi:
                        consider(rank_eval(c,lin_exact['drivers'],quick,budget,scope,seed,full_only=True))
                except (ResourceLimit,ValueError,OverflowError):pass
            # Use the numerical linear subspace proposal only as a candidate.
            if cfg.get('v33_linear_greedy') and all(len(e['tail'])==1 for s in c['snapshots'] for e in s):
                try:
                    from .v33_linear import propose
                    P=propose(c,mandatory(c),budget.branch(cfg.get('v33_linear_seconds',3)))
                    if len(P)<hi:consider(rank_eval(c,P,quick,budget,scope,seed,full_only=True))
                except (ResourceLimit,ValueError,OverflowError):pass
            if lo<hi:
                # Try feedback-cycle augmentation BEFORE expensive cyclic lift.
                if cfg.get('v33_cycle_augmentation') and any(len(e['tail'])>1 for s in c['snapshots'] for e in s):
                    from .v33_feedback import acyclic,cycle_augmentation
                    if not acyclic(with_drivers(c,D)):
                        aug=cycle_augmentation(c,D,budget.branch(1))
                        if len(aug)<hi:consider(eval_candidate(aug,quick,budget))
                if lo<hi and len(D)<hi:
                    if v35:
                        from .v35_search import focused_config
                        if v36:
                            from .v36_search import focused_config as focus36
                            consider(eval_candidate(D,focus36(quick,6),budget))
                        else:consider(eval_candidate(D,focused_config(quick,4),budget))
                    else:consider(eval_candidate(D,quick,budget))
        except ResourceLimit:pass
        if v37:improve_new_incumbent()
        if v35 and lo<hi:
            try:
                from .v34_resources import remaining
                if v37:
                    from .v37_search import event,stage
                    phase_started=time.monotonic();event('phase_start',phase='directed')
                    try:
                        with stage('directed'):directed_search(budget.branch(min(cfg.get('v35_directed_seconds',30),remaining(budget,cfg['seconds']['minimum'])*.5)))
                    finally:event('phase_end',phase='directed',elapsed_seconds=time.monotonic()-phase_started)
                else:directed_search(budget.branch(min(cfg.get('v35_directed_seconds',30),remaining(budget,cfg['seconds']['minimum'])*.5)))
            except ResourceLimit:pass
        if v37:improve_new_incumbent()
        if v36 and screen_min and screen_min.get('trap_layers') and hi-lo>n//10 and lo<screen_min['incidence_upper']:
            # A productive lower search can resume after U has improved, without
            # restarting any fully excluded layers. Reserve time for U search too.
            from .v34_resources import remaining
            try:
                cap=min(cfg.get('v36_screen_resume_seconds',24),remaining(budget,cfg['seconds']['minimum'])*.5)
                target=min(screen_min['incidence_upper'],hi-n//10)
                if target>lo:
                    sm=screen_minimum(c,screen_task(cfg,c,scope),budget.branch(cap),activation_record=screen_min['activation'],prior=screen_min,stop_at=target)
                    screen_min=sm;lo=max(lo,sm['incidence_lower']);save()
            except ResourceLimit:pass
        if v37:resume_activation_if_useful()
        if act and lo<hi:
            D=sorted(v for z in act['components'] for v in z['seeds'])
            if len(D)<hi and (screen_min is None or D!=screen_min['incidence_witness']):
                rec=eval_candidate(D,cfg,budget)
                consider(rec)
        if v37:improve_new_incumbent()
        # Interleave low-budget search and high-budget feasible improvement.
        tested=set();search_lo=lo;turn=0;layer_tested=set();round_no=0
        # Keep heuristic frontier separate from mathematical lower bound.
        while lo<hi:
            if v35:budget.tick()
            remaining=[v for v in range(lo,hi) if v not in tested]
            if not remaining:
                if round_no>=cfg.get('v33_restart_rounds',0):
                    stop_reason='restart_limit';break
                round_no+=1;tested.clear();search_lo=lo;remaining=list(range(lo,hi))
            target=(hi-1 if hi<=max(lo+2,math.ceil(n*.8)) else lo) if turn==0 else (hi-1 if cfg.get('v34_revision') and turn%3==0 else lo if turn%3==1 else (max(lo,min(search_lo,hi-1))+hi)//2)
            b=min(remaining,key=lambda v:(abs(v-target),-v));tested.add(b);turn+=1
            warm=sorted(mandatory(c)|set(random.Random(seed_for(seed,b,'delete',round_no)).sample(sorted(set(best['drivers'])-mandatory(c)),b-len(mandatory(c)))))
            if v35 and screen_min is not None and len(screen_min['incidence_witness'])<=b:
                from .v35_search import depth_extend,depth_profile,depth_score
                W=set(screen_min['incidence_witness']);rng=random.Random(seed_for(seed,b,'screen-warm',round_no))
                try:
                    local=budget.branch(1);prep=prepare_point_columns(c,local)
                    P=depth_extend(c,W,b,local) if b-len(W)<=5 and any(len(e['tail'])>1 for ss in c['snapshots'] for e in ss) else sorted(W|set(rng.sample(sorted(set(range(n))-W),b-len(W))))
                    if screen_score(c,P,local,prep,'incidence')>=screen_score(c,warm,local,prep,'incidence'):warm=P
                except ResourceLimit:pass
            if v36 and round_no and any(len(e['tail'])>1 for ss in c['snapshots'] for e in ss):
                try:
                    from .v36_search import depth_candidate
                    P=depth_candidate(c,b,budget.branch(1.5))
                    local=budget.branch(1);prep=prepare_point_columns(c,local)
                    if screen_score(c,P,local,prep,'incidence')>=screen_score(c,warm,local,prep,'incidence'):warm=P
                except ResourceLimit:pass
            if b==hi-1:
                try:
                    local=budget.branch(min(1,cfg['candidate_seconds']/3));prep=prepare_point_columns(c,local)
                    warm=max((sorted(set(best['drivers'])-{v}) for v in set(best['drivers'])-mandatory(c)),key=lambda D:screen_score(c,D,local,prep,'incidence'))
                except ResourceLimit:pass
            if cut_warm is not None and len(cut_warm)==b:
                warm=cut_warm
                cut_warm=None
            def trial_checkpoint(x):
                if cfg.get('v34_revision'):
                    if x['attempts']:consider(x['attempts'][-1])
            trial_cfg=cfg
            if cfg.get('v34_revision') and round_no:
                trial_cfg=copy.deepcopy(cfg);trial_cfg['certificate']['v32_high_order']['witness_attempt']=round_no*2
            old_hi=hi
            if v35:stats['budget_trials']+=1
            from contextlib import nullcontext
            from .v37_search import stage
            with stage('budget_selection') if v37 else nullcontext():
                z=choose_budget(c,b,trial_cfg,budget.branch(min(cfg['budget_search_seconds'],cfg.get('minimum_trial_seconds',20))),seed_for(seed,b) if round_no==0 else seed_for(seed,b,'restart',round_no),scope,warm=warm,full_only=True,checkpoint=trial_checkpoint)
            consider(z['best'])
            if v35:
                stats['candidate_calls']+=len(z['attempts']);stats['necessary_rejections']+=sum(q['upper']<n for q in z['attempts']);stats['full_rank']+=sum(q['lower']==n for q in z['attempts']);stats['unresolved']+=sum(q['upper']==n and q['lower']<n for q in z['attempts'])
            # The best rank need not have the cheapest complement. Use every retained proof.
            if cfg.get('v33_revision'):
                for attempt in z['attempts']:consider(attempt)
            if v37 and hi<old_hi:
                improve_new_incumbent()
                resume_activation_if_useful()
            if hi<old_hi:search_lo=lo
            else:search_lo=max(search_lo,b+1)

            # No failed heuristic trial can raise L.
            must=mandatory(c);free=sorted(set(range(n))-must);k=lo-len(must)
            count=math.comb(len(free),k)
            if count<=(2**n if n<=cfg['census_max_n'] else cfg['family_cap']) and lo<hi and lo not in layer_tested:
                layer_tested.add(lo);layer=[]
                for rest in itertools.combinations(free,k):
                    budget.tick();D=sorted(must|set(rest));rec=rank_eval(c,D,cfg,budget,scope,seed,full_only=True)
                    layer.append(rec)
                    if rec['lower']==n:hi=lo;best=rec;save();break
                    if rec['upper']==n:break
                if len(layer)==count and all(z['upper']<n for z in layer):
                    exclusions.append(dict(size=lo,records=layer));lo+=1;save()
    except ResourceLimit as e:stop_reason='resource_limit:'+str(e)
    if v35:
        # A local branch may swallow ResourceLimit; distinguish a genuine
        # exhausted parent from a heuristic limit without using wall ratios.
        try:budget.tick()
        except ResourceLimit as e:stop_reason='resource_limit:'+str(e)
        if v37:save()
        else:checkpoint(result())
    return result()


def family(c,mres,cfg,budget,seed,checkpoint=lambda x:None):
    """Full census when affordable; otherwise certified per-node bounds.
    Uniform distribution over all true minimum sets, NOT observed solutions.
    """
    n=c['n'];scope=mres['scope'];must=mandatory(c);free=sorted(set(range(n))-must)
    if mres['lower']!=mres['upper']:
        z=dict(minimum=None,count_lower=1,count_upper=None,complete=False,marginals=[[1,1] if v in must else [0,1] for v in range(n)],records=[])
        checkpoint(z);return z
    m=mres['lower'];k=m-len(must);total=math.comb(len(free),k);yes={tuple(mres['best']['drivers'])};no=set();records=[]
    def result():
        Y=len(yes);N=len(no);p=[]
        for v in range(n):
            contain=total if v in must else math.comb(len(free)-1,k-1) if 1<=k<=len(free) else 0
            a=sum(v in D for D in yes);b=Y-a;u1=contain-a-sum(v in D for D in no);u0=total-contain-b-sum(v not in D for D in no)
            if min(u0,u1)<0:raise AssertionError('family ledger inconsistent')
            p.append([str(Q(a,Y+u0)),str(Q(a+u1,Y+u1))])
        return dict(minimum=m,count_lower=Y,count_upper=total-N,complete=Y+N==total,marginals=p,yes=[list(x) for x in sorted(yes)],records=records)
    checkpoint(result())
    try:
        if total<=(2**n if n<=cfg['census_max_n'] else cfg['family_cap']):
            seq=(sorted(must|set(rest)) for rest in itertools.combinations(free,k))
        else:
            rng=random.Random(seed);seq=(sorted(must|set(rng.sample(free,k))) for _ in range(cfg['family_cap']))
        seen=set(yes)
        for D in seq:
            budget.tick();key=tuple(D)
            if key in seen:continue
            seen.add(key);r=rank_eval(c,D,cfg,budget,scope,seed);records.append(r)
            if r['lower']==n:yes.add(key)
            elif r['upper']<n:no.add(key)
            checkpoint(result())
    except ResourceLimit:pass
    return result()


def constrained_roles(c,parent,cfg,budget,seed,checkpoint=lambda _:None,marginals=None):
    """For each node, prove impossibility of *any* feasible set of size <= U
    containing/excluding it, or return concrete witnesses. A failed search is
    never an exclusion. Maximal allowed set shortcut uses actuator monotonicity.
    """
    n=c['n'];U=parent['upper'];scope=parent['scope'];must=mandatory(c);V=set(range(n));out=[]
    incumbent=set(parent['best']['drivers'])
    order=sorted(range(n),key=lambda v:(v in must, (Q(marginals[v][1])-Q(marginals[v][0])!=1) if marginals else False, v))
    for v in order:
        if cfg.get('v34_revision') and marginals is not None and Q(marginals[v][0])==Q(marginals[v][1]):continue
        row={'node':v,'conditions':{}};out.append(row)
        for mode in (('exclude','include') if v in incumbent else ('include','exclude')):
            required=must|({v} if mode=='include' else set());allowed=V-({v} if mode=='exclude' else set());b=min(U,len(allowed));rec=dict(mode=mode,required=sorted(required),allowed=sorted(allowed),budget=b,records=[],status='unknown')
            row['conditions'][mode]=rec
            if not required<=allowed or len(required)>b:rec['status']='impossible';rec['reason']='mandatory_or_budget';continue
            D=set(parent['best']['drivers'])
            if required<=D<=allowed:rec['status']='feasible';rec['reason']='parent_witness';continue
            try:
                local=budget.branch(cfg.get('role_seconds',3));local.tick()
                if cfg.get('terminal_cuts',False):
                    from .dynamical_cuts import cut_budget
                    try:
                        proof,_=cut_budget(c,scope,b,local.branch(cfg.get('terminal_cuts_seconds',1.25)),
                                           activation_record=parent.get('initial_proof',{}).get('activation'),
                                           required=required,allowed=allowed)
                        if proof is not None:
                            rec.update(status='impossible',reason='terminal_cut_budget',terminal_cut_budget=proof)
                            continue
                    except ResourceLimit:
                        pass
                # screen maximal allowed before enumeration; a negative rank upper
                # excludes every subset even if the true optimum is not known.
                a=with_drivers(c,sorted(allowed));u=screen(a,budget=local)['rho_upper'] if scope=='point' else generic_rank_upper(a,local,support=True)
                mx=dict(drivers=sorted(allowed),scope=scope,lower=len(allowed),upper=u,proofs=[]);rec['maximal']=mx
                if mx['upper']<n:rec['status']='impossible';rec['reason']='maximal_upper';continue
                free=sorted(allowed-required);k=b-len(required);total=math.comb(len(free),k)
                if total<=cfg.get('role_cap',32):
                    seq=(sorted(required|set(a)) for a in itertools.combinations(free,k))
                else:
                    rng=random.Random(seed_for(seed,v,mode));base=(D&allowed)|required
                    if len(base)>b:base=required|set(rng.sample(sorted(base-required),b-len(required)))
                    first=sorted(base|set(rng.sample(sorted(allowed-base),b-len(base))))
                    if cfg.get('v36_revision'):
                        # Test nearby alternatives before unrelated uniform draws.
                        # Only a complete rejected layer or maximal rank bound proves impossibility.
                        rem=sorted(set(first)-required);add=sorted(allowed-set(first))
                        rng.shuffle(rem);rng.shuffle(add)
                        near=(sorted((set(first)-{old})|{new}) for old in rem for new in add)
                        cap=cfg.get('role_cap',32)
                        seq=itertools.chain([first],itertools.islice(near,max(0,cap//2-1)),(sorted(required|set(rng.sample(free,k))) for _ in range(cap//2)))
                    else:seq=itertools.chain([first],(sorted(required|set(rng.sample(free,k))) for _ in range(cfg.get('role_cap',32)-1)))
                seen=set()
                for D0 in seq:
                    local.tick();key=tuple(D0)
                    if key in seen:continue
                    seen.add(key);q=rank_eval(c,D0,cfg,local,scope,seed,full_only=True);rec['records'].append(q)
                    if q['lower']==n:rec['status']='feasible';rec['reason']='witness';break
                    if not cfg.get('v34_revision') and total<=cfg.get('role_cap',32) and q['upper']==n:break
                if len(seen)==total and all(q['upper']<n for q in rec['records']):rec['status']='impossible';rec['reason']='complete_layer'
            except ResourceLimit:pass
        checkpoint(out)
        try:budget.tick()
        except ResourceLimit:break
    return out


def family_with_roles(c,parent,cfg,budget,seed,checkpoint):
    roles=[];last=None
    # A fraction of the task budget is explicitly reserved for role queries.
    def save_family(x):
        nonlocal last
        last=x;checkpoint(dict(x,roles=roles))
    try:
        frac=cfg.get('family_census_seconds',30)
        last=family(c,parent,cfg,budget.branch(frac),seed,save_family)
    except ResourceLimit:
        if last is None:raise
    def apply(rs):
        z=copy.deepcopy(last);z['roles']=rs
        for row in rs:
            v=row['node'];a=row['conditions'].get('include',{}).get('status');b=row['conditions'].get('exclude',{}).get('status')
            if a=='impossible':z['marginals'][v]=[0,0]
            if b=='impossible':z['marginals'][v]=[1,1]
        return z
    if not last['complete']:
        roles=constrained_roles(c,parent,cfg,budget,seed,lambda rs:checkpoint(apply(rs)),last['marginals'] if cfg.get('v34_revision') else None)
    return apply(roles)
