"""Proof-carrying, shared point/declared-family minimum-family refinement.

This is a separate solver protocol, not an alteration of the frozen V27.3
benchmark or its results. Every retained decision is replayed; unknown is
never treated as no. Fixed-point and joint-family proofs have separate types.
"""
from __future__ import annotations
import itertools, math, random, copy, signal, time
from collections import Counter
from fractions import Fraction as Q
from .model import Budget, ResourceLimit, dynamic_hash, with_drivers, validate, seed_for, parent_evidence_available, read_json, resolve_path
from .algebra import mandatory, screen, driver_lower, prepare_point_columns
from .structural import generic_driver_lower, generic_rank_upper, is_static_linear, replay as replay_structural
from .oracles import static_linear_family, nilpotent_gramian_rank
from .verification import verify_evaluation, verify_search
from .story_roles import graph_record
from .analysis import evaluate
from .certificates import is_static_quadratic, static_quadratic_span
from .exact_endpoint import UnsupportedSnapshot, snapshot_order
from .proof_extensions import dag_modular, strong_lie, duration_jet, common_relation, terminal_relation


def bounded_call(fn,budget,seconds):
    """Hard wall-clock guard for symbolic calls in the Linux model worker.
    Resource exhaustion is not a mathematical exclusion.
    """
    child=budget.branch(seconds); b=child; remaining=float('inf')
    while b is not None:
        if b.seconds is not None:remaining=min(remaining,b.seconds-(time.monotonic()-b.start))
        b=getattr(b,'parent',None)
    child.tick()
    previous=signal.getsignal(signal.SIGALRM); timer=signal.getitimer(signal.ITIMER_REAL); start=time.monotonic()
    if timer[0]>0:remaining=min(remaining,timer[0])
    def alarm(signum,frame):raise ResourceLimit('symbolic_wall_time')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,max(1e-6,remaining))
    try:return fn(child)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        if timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(1e-6,timer[0]-(time.monotonic()-start)),timer[1])


def is_dag(case):
    try:
        for s in case['snapshots']:snapshot_order(s,case['n'])
        return True
    except UnsupportedSnapshot:return False


def linear_dag(case):return is_dag(case) and all(len(e['tail'])==1 for s in case['snapshots'] for e in s)


def witness(case,attempt,pieces):
    rng=random.Random(seed_for(dynamic_hash(case),'proof_refinement',attempt,pieces));m=len(case['drivers']);out=[]
    for t in case['durations']:
        # Nonuniform partitions also break equal-grid cancellations. All durations
        # are positive exact rationals and the total remains unchanged.
        weights=[rng.randint(1,4) for _ in range(pieces)] if attempt%2 else [1]*pieces
        out.append([dict(length=str(Q(t)*w/sum(weights)),amplitudes=[str(Q(rng.choice([-3,-2,-1,1,2,3]),rng.choice([1,2,3]))) for _ in range(m)]) for w in weights])
    return out


def alternate(case,attempt):
    """A fully declared positive realization, preserving fixed gains, labels and multipliers."""
    rng=random.Random(seed_for(dynamic_hash(case),'alternate_family',attempt));c=copy.deepcopy(case)
    values={k:str(Q(rng.randint(1,7),rng.randint(1,7))) for k in sorted({e['parameter'] for s in c['snapshots'] for e in s if e['free']})}
    for s in c['snapshots']:
        for e in s:
            if e['free']:e['gain']=str(Q(e.get('gain_factor','1'))*Q(values[e['parameter']]))
    c['durations']=[str(Q(t)*Q(rng.randint(1,4),rng.randint(1,4))) for t in c['durations']]
    return validate(c)


def prove(case,kind,proof,budget):
    """Return a decision only after checking the precise certificate predicate."""
    n=case['n'];typ=proof['type'];scope=kind
    if typ=='evaluation':
        if scope!='point':raise ValueError('point evaluation used as direct family proof')
        ev=proof['record'];verify_evaluation(case,ev,budget)
        return 'yes' if ev['rho_lower']==n else 'no' if ev['rho_upper']<n else 'unknown'
    if typ=='direct_all':
        if len(case['drivers'])!=n:raise ValueError('not all nodes driven')
        return 'yes'
    if typ=='linear_dag':
        if scope!='point' or not linear_dag(case):raise ValueError('invalid exact linear DAG claim')
        r=nilpotent_gramian_rank(case,budget)
        if proof['rank']!=r:raise ValueError('linear DAG rank mismatch')
        return 'yes' if r==n else 'no'
    if typ=='static_linear_family':
        if scope!='generic' or not is_static_linear(case):raise ValueError('invalid static family proof')
        r=static_linear_family(case,budget)['generic_rank']
        if r!=proof['rank']:raise ValueError('family rank mismatch')
        return 'yes' if r==n else 'no'
    if typ=='family_incidence':
        if scope!='generic' or type(proof['support']) is not bool:raise ValueError('invalid family upper')
        r=generic_rank_upper(case,budget,support=proof['support'])
        if r!=proof['rank'] or r>=n:raise ValueError('no generic exclusion')
        return 'no'
    if typ=='common_relation':
        if not common_relation(case,proof['degree'],budget,family=scope=='generic'):raise ValueError('no invariant relation')
        return 'no'
    if typ=='terminal_relation':
        options={k:proof[k] for k in ('max_target_weight','include_linear','min_target_weight','target_products') if k in proof}
        if not terminal_relation(case,proof['degree'],budget,family=scope=='generic',
                                 max_monomials=proof['max_monomials'],max_total_degree=proof['max_total_degree'],
                                 **options):raise ValueError('terminal lift has no certified constraint')
        return 'no'
    if typ=='joint_duration_jet':
        if scope!='generic':raise ValueError('duration jet is NOT a fixed-duration proof')
        cert=proof['certificate'];c=case if proof['alternate'] is None else alternate(case,proof['alternate'])
        actual=duration_jet(c,cert['witness'],cert['order'],budget)
        if cert!=actual or actual['rank_lower']!=n:raise ValueError('invalid joint-family witness')
        return 'yes'
    if typ=='alternate_point':
        if scope!='generic':raise ValueError('alternate parameter witness is NOT a fixed-point proof')
        c=case if proof['attempt'] is None else alternate(case,proof['attempt'])
        return 'yes' if prove(c,'point',proof['proof'],budget)=='yes' else _invalid('point realization is not full rank')
    raise ValueError('unrecognized refinement proof '+str(typ))


def _invalid(msg):raise ValueError(msg)


def ev_proof(case,cert,bound):
    ev=graph_record(case,bound);ev['certificates'].append(cert);ev['rho_lower']=max(ev['rho_lower'],cert['rank_lower'])
    if ev['rho_lower']>ev['rho_upper']:raise AssertionError('new lower contradicts screen')
    if cert.get('dimension_exact'):
        ev['rho_upper']=cert['rank_lower']
    from .analysis import classify
    ev['status']=classify(ev['rho_lower'],ev['rho_upper'],case['n'])
    return dict(type='evaluation',record=ev)


def _trial(cfg,budget,method,fn,seconds,success=lambda r:bool(r)):
    """A trial is a diagnostic, not an exclusion. Only exceptions explicitly
    representing resource/unsupported arithmetic are converted to Unknown."""
    started=time.monotonic();outcome='no_certificate';r=None
    try:
        r=bounded_call(fn,budget,seconds)
        outcome='certificate_found' if success(r) else 'no_certificate'
        return r
    except (ResourceLimit,UnsupportedSnapshot,OverflowError,FloatingPointError) as e:
        outcome=type(e).__name__+':'+str(e)
        budget.tick();return None
    finally:
        if cfg.get('_audit') is not None:cfg['_audit'](method,outcome,time.monotonic()-started)


def relation_proof(case, cfg, trial, family=False, degree=2):
    scope = 'family' if family else 'point'
    suffix = '' if degree == 2 else '_cubic'
    seconds = cfg['relation_seconds'] if degree == 2 else cfg['cubic_relation_seconds']
    undriven = case['n'] - len(case['drivers'])
    if degree == 3 and not 0 < undriven <= cfg['cubic_max_undriven']:
        return None
    common = trial(scope + '_common_relation' + suffix,
                   lambda b: common_relation(case, degree, b, family=family), seconds)
    if common:
        return dict(type='common_relation', degree=degree)
    variants=[dict(max_monomials=cfg['lift_monomials'],max_total_degree=cfg['lift_degree'])]
    if degree==3:
        from .linear_lift_jet import weights
        grading=weights(case,max(12,3*case['n']))
        Z=set(range(case['n']))-set(case['drivers'])
        cap=max(6,degree*max(grading[v] for v in Z))
        base=dict(max_monomials=cfg['cubic_lift_monomials'],
                  max_total_degree=cfg['cubic_lift_degree'],include_linear=True)
        products=sorted({tuple(e['tail']) for s in case['snapshots'] for e in s
                         if 2<=len(e['tail'])<=3 and set(e['tail'])<=Z})
        variants=[dict(base,max_target_weight=3),dict(base,min_target_weight=4,max_target_weight=cap),
                  dict(base,max_target_weight=cap)]
        if products:
            variants.insert(0,dict(base,target_products=[list(m) for m in products]))
    completed=True
    for options in variants:
        terminal=trial(scope+'_terminal_relation'+suffix,
                       lambda b:terminal_relation(case,degree,b,family=family,**options),
                       seconds/len(variants))
        if terminal:
            return dict(type='terminal_relation',degree=degree,**options)
        completed=completed and terminal is False
    if degree==3 and common is False and completed and cfg.get('_audit') is not None:
        cfg['_audit'](scope+'_cubic_schedule','exhausted_targets',0)
    return None


def try_early_clamp(case, cfg, budget, bound, pieces):
    options = dict(cfg['legacy_certificate'], modules=['clamp'], pieces=sorted({2, min(4, pieces)}),
                   clamp_nonuniform=True, clamp_additional_profiles=True,
                   clamp_smart_order=True, invariant_degree=0)
    options['module_seconds'] = {'clamp': cfg['fast_seconds']}
    return evaluate(case, options, budget, necessary=bound, persist=False)


def attempt_point(case,cfg,budget,attempt,stage,save,positive_only=False):
    n=case['n'];D=case['drivers'];bound=screen(case,budget=budget)
    if bound['rho_upper']<n:
        return None if positive_only else save(dict(type='evaluation',record=graph_record(case,bound)))
    if len(D)==n:return save(dict(type='direct_all'))
    if len(D)==n-1 and not (set(range(n))-set(D)) & mandatory(case):
        cert=dict(kind='one_undriven_positive_flux',rank_lower=n,case_sha256=dynamic_hash(case),scope='fixed_duration_dimension_lower_bound')
        return save(ev_proof(case,cert,bound))
    if is_static_quadratic(case):
        cert=_trial(cfg,budget,'static_quadratic_span',lambda b:static_quadratic_span(case,b),cfg['fast_seconds'])
        if cert is not None:
            return None if positive_only and cert['rank_lower']<n else save(ev_proof(case,cert,bound))
    if linear_dag(case):
        r=nilpotent_gramian_rank(case,budget)
        return None if positive_only and r<n else save(dict(type='linear_dag',rank=r))
    if stage==0:return None
    dag=is_dag(case);minimum_pieces=max(1,math.ceil(n/(max(1,len(D))*len(case['snapshots']))))
    pieces=min(n,max(2,minimum_pieces+attempt%4))
    full=lambda c:bool(c and c['rank_lower']==n)
    def trial(name,fn,seconds,success=bool):return _trial(cfg,budget,name,fn,seconds,success)
    if stage==2 and not positive_only and cfg.get('_cubic',False):
        if rel:=relation_proof(case,cfg,trial,degree=3):return save(rel)
    if dag:
        # Never route triangular dynamics to costly interval integration before
        # trying the cheaper exact amplitude witnesses at this attempt index.
        for j in range(2):
            w=witness(case,attempt*3+j,pieces+j)
            c=trial('modular_dag',lambda b:dag_modular(case,w,b,cfg['max_degree']),cfg['fast_seconds'],full)
            if full(c):return save(ev_proof(case,c,bound))
    else:
        # Strong Lie is deterministic at fixed limits; do not repeat it in
        # every expensive-stage candidate trial. Amplitude jets retain fixed T.
        if stage==1:
            c=trial('strong_lie',lambda b:strong_lie(case,b,max_depth=cfg['lie_depth']+min(attempt,4),max_fields=cfg['lie_fields']),cfg['fast_seconds'],full)
            if full(c):return save(ev_proof(case,c,bound))
            if cfg.get('early_clamp',False) and len(D)>1:
                r=trial('early_clamp',lambda b:try_early_clamp(case,cfg,b,bound,pieces),
                        cfg['fast_seconds'],lambda ev:ev and ev['rho_lower']==n)
                if r and r['rho_lower']==n:return save(dict(type='evaluation',record=r))
        from .fixed_amplitude import amplitude_jet
        w=witness(case,attempt,pieces)
        c=trial('fixed_amplitude_jet',lambda b:amplitude_jet(case,w,min(24,4+2*(attempt%10)),b,cfg['max_degree']),cfg['jet_seconds'],full)
        if full(c):return save(ev_proof(case,c,bound))
    if stage==1 and not positive_only:
        if rel:=relation_proof(case,cfg,trial):return save(rel)
    if stage<2:return None
    if not dag:
        from .linear_lift_jet import certify as lift_certify, weights
        hints=cfg.get('_hints',[])
        w=hints[attempt%len(hints)] if hints and attempt%2==0 else witness(case,attempt+17,pieces)
        limit=cfg.get('small_lift_order',10)
        order=min(limit,max(2+attempt%limit,max(weights(case,limit))))
        monomial_cap=cfg.get('small_lift_monomials',2400) if n<=12 else cfg.get('large_lift_monomials',4800)
        options=dict(max_monomials=monomial_cap,taylor_order=24,max_steps=1024,
                     adapt_depth=3 if order>=4 else 2)
        c=trial('fixed_linear_lift_jet',lambda b:lift_certify(case,w,order,b,**options),cfg.get('lift_jet_seconds',20),full)
        if full(c):return save(ev_proof(case,c,bound))
        from .guided_witness import propose,certify,perturb_amplitudes
        # Candidate pool: exact rational controls at fixed, nonuniform times.
        # Numerical scores affect priority only. Verification re-integrates
        # the complete transformed polynomial state with rigorous enclosures.
        proposals=[]
        for j in range(cfg.get('proposal_draws',2)):
            hinted=j<len(hints) and attempt%2==0
            w=copy.deepcopy(hints[j]) if hinted else witness(case,attempt*7+j+37,pieces+j%2)
            scale=Q(1) if hinted and j==0 else Q(1,2**(2+(attempt+j)%9))
            for window in w:
                for seg in window:seg['amplitudes']=[str(Q(a)*scale) for a in seg['amplitudes']]
            p=trial('numerical_proposal',lambda b:propose(case,w,b),cfg.get('proposal_seconds',3))
            if p is not None:proposals.append((p['proposal_score'],w,p))
        if hints and proposals and cfg.get('proposal_steps',0):
            start=max(proposals,key=lambda x:x[0]);best=start
            for step in range(cfg['proposal_steps']):
                w=perturb_amplitudes(best[1],seed_for(dynamic_hash(case),'proposal',attempt,step),step)
                p=trial('amplitude_conditioning',lambda b:propose(case,w,b),cfg.get('proposal_seconds',3))
                if p is not None and p['proposal_score']>best[0]:best=(p['proposal_score'],w,p)
            if best is not start:proposals.append(best)
        for _,w,p in sorted(proposals,key=lambda x:-x[0]):
            options=dict(order=5+attempt%2,steps_per_segment=2**(1+attempt%5),max_steps=16384,picard_iterations=32)
            cert=trial('scaled_projected_taylor',lambda b:certify(case,w,p,options,b),cfg.get('validated_seconds',30),full)
            if full(cert):return save(ev_proof(case,cert,bound))
    p=copy.deepcopy(cfg['legacy_certificate']);p.update(seed=seed_for(dynamic_hash(case),'validated',attempt),invariant_degree=0,
        pieces=[pieces],patterns=['rational_random','asymmetric','ones'],amplitude_scales=['1/16','1/4','1/256','1'])
    p['modules']=['zero']+(['clamp'] if len(D)>1 else [])+(['dag'] if dag else [])+['nonlinear']
    p['module_seconds']={k:min(cfg['fallback_seconds'],p['module_seconds'].get(k,cfg['fallback_seconds'])) for k in p['modules']}
    resolved=False
    def callback(ev):
        nonlocal resolved
        if ev['rho_lower']==n or (not positive_only and ev['rho_upper']<n):
            save(dict(type='evaluation',record=copy.deepcopy(ev)));resolved=True
    trial('legacy_validated',lambda b:evaluate(case,p,b,callback,necessary=bound,persist=False),cfg['fallback_seconds'],lambda _:resolved)
    return resolved


def attempt_family(case,cfg,budget,attempt,stage,save,point_status):
    n=case['n'];D=case['drivers']
    def trial(name,fn,seconds,success=bool):return _trial(cfg,budget,name,fn,seconds,success)
    if stage<2:
        support=stage==0
        r=trial('family_support' if support else 'family_declared_incidence',lambda b:generic_rank_upper(case,b,support=support),cfg['fast_seconds'],lambda r:r is not None and r<n)
        if r is not None and r<n:return save(dict(type='family_incidence',support=support,rank=r))
    if stage<2 and is_static_quadratic(case):
        cert=trial('static_quadratic_nominal',lambda b:static_quadratic_span(case,b),cfg['fast_seconds'],
                   lambda r:r is not None and r['rank_lower']==n)
        if cert is not None and cert['rank_lower']==n:
            ev=ev_proof(case,cert,screen(case,budget=budget))
            return save(dict(type='alternate_point',attempt=None,proof=ev))
    if stage==0:return None
    if stage==1 and is_static_linear(case):
        r=trial('family_static_kalman',lambda b:static_linear_family(case,b),cfg['fast_seconds'])
        if r is not None:return save(dict(type='static_linear_family',rank=r['generic_rank']))
    if stage==1 and point_status!='yes':
        if rel:=relation_proof(case,cfg,trial,family=True):return save(rel)
    if stage==1:return None
    if cfg.get('_cubic',False):
        if rel:=relation_proof(case,cfg,trial,family=True,degree=3):return save(rel)
    alt=alternate(case,attempt);got=[]
    def accept_alt(p):
        if (p['type']=='evaluation' and p['record']['rho_lower']==n) or p['type']=='direct_all' or (p['type']=='linear_dag' and p['rank']==n):
            save(dict(type='alternate_point',attempt=attempt,proof=p));got.append(True)
    try:attempt_point(alt,cfg,budget.branch(max(cfg['fast_seconds']*3,cfg['jet_seconds']+cfg['fast_seconds'])),attempt,1,accept_alt,positive_only=True)
    except ResourceLimit:budget.tick()
    if got:return True
    c=case if attempt%2==0 else alt;pieces=min(n,max(2,math.ceil(n/(max(1,len(D))*len(c['snapshots'])))+attempt%4))
    w=witness(c,attempt,pieces)
    cert=trial('joint_duration_jet',lambda b:duration_jet(c,w,min(32,cfg['jet_order']+2*(attempt//2)),b),cfg['jet_seconds'],lambda c:bool(c and c['rank_lower']==n))
    if cert and cert['rank_lower']==n:return save(dict(type='joint_duration_jet',alternate=None if c is case else attempt,certificate=cert))
    return None


def mask(D):return sum(1<<v for v in D)
def nodes(bits,n):return [v for v in range(n) if bits>>v&1]


class Knowledge:
    """Minimal positive and maximal negative antichains, two scopes.
    Actuator monotonicity and point=>generic are exact implications.
    """
    def __init__(self,n,must,lower):
        self.n=n;self.must=mask(must);self.lower=dict(lower);self.yes={s:set() for s in ('point','generic')};self.no={s:set() for s in self.yes}
        self.revision=0
        # Exact closure index for small models. It is rebuilt from replayed
        # records, never a persisted label cache. For larger models retain
        # the original sparse antichains to avoid exponential memory.
        self._index=None
        if n<=18:
            import numpy as np
            self._index={s:{v:np.zeros(1<<n,dtype=bool) for v in ('yes','no')} for s in self.yes}
        self.add('point',(1<<n)-1,'yes')
    def apply_activation_lower(self, lower):
        for scope in self.yes:
            best = min(d.bit_count() for d in self.yes[scope])
            if lower > best:
                raise AssertionError("activation lower bound exceeds verified feasible set")
        if any(lower>bound for bound in self.lower.values()):
            self.revision+=1
        for scope in self.lower:
            self.lower[scope] = max(self.lower[scope], lower)
    def status(self,s,d):
        if d&self.must!=self.must:return 'no'
        if d.bit_count()<self.lower[s]:return 'no'
        if self._index is not None:y,neg=self._index[s]['yes'][d],self._index[s]['no'][d]
        else:y,neg=any(x&d==x for x in self.yes[s]),any(x&d==d for x in self.no[s])
        if y and neg:raise AssertionError('contradictory monotone evidence')
        return 'yes' if y else 'no' if neg else 'unknown'
    def add(self,s,d,status):
        if status=='unknown':return
        old=self.status(s,d)
        if old!='unknown' and old!=status:raise AssertionError('contradictory candidate evidence')
        if old=='unknown':
            self.revision+=1
            if self._index is not None:
                # Enumerate exactly all supersets (yes) or subsets (no).
                # Only candidate masks containing mandatory coordinates are
                # needed; other masks are already excluded independently.
                import numpy as np
                if status=='yes':base=d;free=((1<<self.n)-1)^d
                else:base=self.must;free=d^self.must
                bits=np.array([0],dtype=np.int64)
                while free:
                    bit=free&-free;bits=np.concatenate((bits,bits|bit));free^=bit
                indices=bits|base;other='no' if status=='yes' else 'yes'
                if np.any(self._index[s][other][indices]):raise AssertionError('contradictory closure evidence')
                self._index[s][status][indices]=True
            target=self.yes[s] if status=='yes' else self.no[s]
            if status=='yes':
                target.difference_update({x for x in target if x&d==d});target.add(d)
            elif self._index is None:
                target.difference_update({x for x in target if x&d==x});target.add(d)
        if s=='point' and status=='yes':self.add('generic',d,'yes')
        if s=='generic' and status=='no':self.add('point',d,'no')
    def candidates(self,k):
        r=k-self.must.bit_count();free=nodes(((1<<self.n)-1)^self.must,self.n)
        if 0<=r<=len(free):
            for c in itertools.combinations(free,r):yield self.must|mask(c)
    def count(self,k):
        f=self.n-self.must.bit_count();r=k-self.must.bit_count();return math.comb(f,r) if 0<=r<=f else 0
    def bracket(self,s,cap,budget):
        hi=min(d.bit_count() for d in self.yes[s]);lo=self.lower[s]
        for k in range(lo,hi):
            if self.count(k)>cap:break
            all_no=True
            for d in self.candidates(k):
                budget.tick()
                if self.status(s,d)!='no':all_no=False;break
            if not all_no:break
            lo=k+1
        return lo,hi
    def roles(self,s,bracket,cap,budget):
        lo,hi=bracket;rows=[];n=self.n
        if lo!=hi or self.count(lo)>cap:
            return dict(m_star=lo if lo==hi else None,family_complete=False,eligible_candidates=self.count(lo) if lo==hi else None,known_accessible=None,known_inaccessible=None,nodes=[dict(node=v,role='essential' if self.must>>v&1 else 'unknown',p='1' if self.must>>v&1 else None,p_lower='1' if self.must>>v&1 else '0',p_upper='1') for v in range(n)])
        yes=no=0;yi=Counter();ni=Counter()
        for d in self.candidates(lo):
            budget.tick();s0=self.status(s,d)
            if s0=='yes':yes+=1;yi.update(nodes(d,n))
            elif s0=='no':no+=1;ni.update(nodes(d,n))
        total=self.count(lo);complete=yes+no==total
        if not yes:raise AssertionError('exact minimum lacks a known feasible set')
        for v in range(n):
            containing=total if self.must>>v&1 else math.comb(n-self.must.bit_count()-1,lo-self.must.bit_count()-1) if lo>self.must.bit_count() else 0
            a,b=yi[v],yes-yi[v];c,d=ni[v],no-ni[v];ui=containing-a-c;uo=total-containing-b-d
            if min(ui,uo)<0:raise AssertionError('negative coverage')
            low=Q(a,yes+uo);high=Q(a+ui,yes+ui)
            role='essential' if low==1 else 'excluded' if high==0 else 'interchangeable' if a and b else 'unknown'
            rows.append(dict(node=v,role=role,p=str(low) if low==high else None,p_lower=str(low),p_upper=str(high),yes_in=a,yes_out=b,no_in=c,no_out=d,unknown_in=ui,unknown_out=uo))
        lower_sum=sum((Q(r['p_lower']) for r in rows),Q(0));upper_sum=sum((Q(r['p_upper']) for r in rows),Q(0))
        if not lower_sum<=lo<=upper_sum:raise AssertionError('membership mass contradiction')
        for r in rows:
            l,u=Q(r['p_lower']),Q(r['p_upper']);l1=max(l,Q(lo)-upper_sum+u);u1=min(u,Q(lo)-lower_sum+l)
            if l1>u1:raise AssertionError('inconsistent probability bounds')
            r.update(p_lower=str(l1),p_upper=str(u1),p=str(l1) if l1==u1 else None)
            if l1==1:r['role']='essential'
            elif u1==0:r['role']='excluded'
            elif l1>0 and u1<1:r['role']='interchangeable'
        return dict(m_star=lo,family_complete=complete,eligible_candidates=total,known_accessible=yes,known_inaccessible=no,nodes=rows)


def summarize_knowledge(K,cap,budget):
    out={}
    for s in ('point','generic'):
        b=K.bracket(s,cap,budget);d=min(K.yes[s],key=lambda x:(x.bit_count(),x));out[s]=dict(lower=b[0],upper=b[1],drivers=nodes(d,K.n),roles=K.roles(s,b,cap,budget))
    return out
