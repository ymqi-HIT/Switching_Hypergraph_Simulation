"""Trajectory-guided selection: numerical scores never constitute proof.
All inputs are rational pulses on the original dwell times. The same protocol
is used for static/switching counterfactuals; a candidate has its own trajectory.
"""
import math,random,time
from fractions import Fraction as Q
import numpy as np
from .model import Budget,ResourceLimit,seed_for,dynamic_hash
from .exact_endpoint import snapshot_order,UnsupportedSnapshot


def pulse_witness(case,attempt=0,pieces=None,seed=0):
    from .proof_refinement import witness
    m=len(case['drivers']);L=len(case['snapshots']);n=case['n']
    if pieces is None:pieces=max(2,math.ceil(n/max(1,m*L)))
    return witness(case,attempt,pieces)


def trajectory(case,w,budget,rtol=1e-8,atol=1e-12):
    """Unvalidated trajectory and terminal pulse Jacobian, plus integrated |A|.
    Scores are conditional on the witness; zero rows do not imply inaccessibility.
    """
    from scipy.integrate import solve_ivp
    n=case['n'];D=case['drivers'];m=len(D);q=sum(map(len,w))*m
    if len(w)!=len(case['snapshots']):raise ValueError('witness windows')
    if n*(q+1)+2*n>2_000_000:raise ResourceLimit('numerical state cap')
    z=np.zeros(n*(q+1)+2*n);seg=0;scales=np.zeros(n)
    for snap,dt,win in zip(case['snapshots'],case['durations'],w):
        if sum((Q(s['length']) for s in win),Q(0))!=Q(dt):raise ValueError('witness duration')
        edges=[(e['tail'],e['head'],float(Q(e['gain']))) for e in snap]
        for spec in win:
            a=np.array([float(Q(x)) for x in spec['amplitudes']]);h=float(Q(spec['length']));j0=seg*m
            if len(a)!=m or not math.isfinite(h) or h<=0:raise ValueError('invalid pulse')
            def f(_,flat):
                budget.tick();v=flat[:n*(q+1)].reshape(n,1+q);x=v[:,0];J=v[:,1:];F=np.zeros_like(v);F[D,0]=a;A=np.zeros((n,n))
                for j,d in enumerate(D):F[d,1+j0+j]=1
                for tail,head,g in edges:
                    term=g*math.prod(x[t] for t in tail)
                    for k in head:F[k,0]+=term
                    for t in tail:
                        val=g*math.prod(x[s] for s in tail if s!=t)
                        for k in head:A[k,t]+=val
                F[:,1:]+=A@J;np.fill_diagonal(A,0);B=np.abs(A)
                ans=np.concatenate((F.ravel(),B.sum(axis=1),B.sum(axis=0)))
                if not np.all(np.isfinite(ans)):raise ResourceLimit('nonfinite numerical proposal')
                return ans
            with np.errstate(over='raise',invalid='raise'):
                sol=solve_ivp(f,(0,h),z,method='DOP853',rtol=rtol,atol=atol)
            if not sol.success or not np.all(np.isfinite(sol.y)):raise ResourceLimit('numerical integration unresolved')
            scales=np.maximum(scales,np.max(np.abs(sol.y[:n*(q+1)].reshape(n,1+q,-1)[:,0,:]),axis=1));z=sol.y[:,-1];seg+=1
    J=z[:n*(q+1)].reshape(n,1+q)[:,1:];T=float(sum(map(Q,case['durations'])))
    if all(len(e['tail'])==1 for snap in case['snapshots'] for e in snap):
        # Nonnegative, piecewise-constant linear Jacobian: exact time-integrated degrees.
        hi,ho=linear_degrees(case);return J,scales,np.asarray(hi,dtype=float),np.asarray(ho,dtype=float)
    return J,scales,z[-2*n:-n]/T,z[-n:]/T


def linear_degrees(case):
    n=case['n'];T=sum(map(Q,case['durations']));head=[Q(0)]*n;tail=[Q(0)]*n
    for snap,dt in zip(case['snapshots'],map(Q,case['durations'])):
        for e in snap:
            if len(e['tail'])!=1:raise ValueError('exact linear degree requires single-tail edges')
            v=e['tail'][0];g=Q(e['gain'])*dt/T
            for h in e['head']:
                if h!=v:head[h]+=g;tail[v]+=g
    return head,tail


def numerical_score(case,w,budget):
    from scipy.linalg import qr
    J,scales,head,tail=trajectory(case,w,budget)
    n=case['n'];row=np.max(np.abs(J),axis=1) if J.shape[1] else np.zeros(n)
    # No artificial nonzero directions: normalization only rescales nonzero rows/columns.
    a=J/np.where(row>0,row,1)[:,None];col=np.max(np.abs(a),axis=0) if J.shape[1] else np.zeros(0);nz=col>0
    normal=a[:,nz]/col[nz];s=np.linalg.svd(normal,compute_uv=False) if normal.size else np.zeros(0)
    rank=int(np.count_nonzero(s>1e-8*max(float(s[0]) if len(s) else 0,1)))
    sigma=float(s[n-1]) if len(s)>=n else 0.;logdet=float(np.log(s*s+1e-12).sum()+(n-len(s))*math.log(1e-12))
    proposal=None
    if normal.shape[1]>=n and np.all(row>0):
        _,_,perm=qr(normal,mode='economic',pivoting=True);ids=np.flatnonzero(nz)[perm[:n]].tolist()
        typical=max((abs(float(Q(a))) for win in w for seg in win for a in seg['amplitudes']),default=1.)
        mag=np.maximum(scales,row*typical);exps=[max(-40,min(40,int(math.frexp(float(x))[1]))) if x>0 else 0 for x in mag]
        proposal=dict(columns=ids,scale_exponents=exps,proposal_score=float(np.linalg.svd(normal[:,perm[:n]],compute_uv=False)[-1]))
    return dict(rank=rank,sigma_min=sigma,logdet=logdet,proposal=proposal,head=head.tolist(),tail=tail.tolist(),score_scope='numerical_witness_only')


def safe_score(case,w,budget):
    try:return numerical_score(case,w,budget)
    except (ResourceLimit,OverflowError,FloatingPointError,np.linalg.LinAlgError):return None


def linear_acyclic(case):
    try:
        for s in case['snapshots']:snapshot_order([e for e in s if len(e['tail'])==1],case['n'])
        return True
    except UnsupportedSnapshot:return False


def all_acyclic(case):
    try:
        for s in case['snapshots']:snapshot_order(s,case['n'])
        return True
    except UnsupportedSnapshot:return False


def certificates(case,config,budget,record,finished,lower):
    """Deterministic portfolio; all ranks have existing independent replay paths.
    Prioritize exact fixed-time jets over expensive full interval integration.
    """
    from .fixed_amplitude import amplitude_jet,degree_bound
    from .proof_extensions import dag_modular
    from .linear_lift_jet import certify as lift
    from .guided_witness import certify as taylor
    opt=config['v32_high_order'];n=case['n'];D=case['drivers']
    if not D or not any(len(e['tail'])>1 for s in case['snapshots'] for e in s):return
    cap=opt.get('max_degree',4096);dag=all_acyclic(case);lin=linear_acyclic(case)
    from .v33_feedback import acyclic as feedback_acyclic,reduced,certify as feedback_jet,wrap
    use_feedback=bool(opt.get('feedback_jet'))
    feedback=use_feedback and feedback_acyclic(case)
    use_reduced=feedback and (not lin or opt.get('prefer_feedback_dag',False))
    work=reduced(case) if use_reduced else case
    from .v37_search import event
    event('portfolio_route',drivers=list(D),case_sha256=dynamic_hash(case),dag=dag,
          linear_lift_acyclic=lin,feedback_acyclic=feedback,uses_reduced_dynamics=use_reduced)
    def jet(w,order,b):
        def compute(bb):return feedback_jet(case,w,order,bb,cap) if use_reduced else amplitude_jet(case,w,order,bb,cap,rank_strategy='row_precision')
        if opt.get('v37_portfolio'):
            from .v37_search import jet_cached
            return jet_cached(case,w,order,cap,use_reduced,b,compute)
        return compute(b)
    minor_keys=set()
    def attempt(name,fn,sec,**metadata):
        budget.tick()
        from .v37_search import event
        started=time.monotonic(); status="unresolved"; z=None
        try:
            from .proof_refinement import bounded_call
            # Worker process main thread; cooperative fallback for library use.
            import threading
            b=budget.branch(sec)
            z=bounded_call(fn,b,sec) if threading.current_thread() is threading.main_thread() else fn(b)
            if z:
                status="certified_rank"
                key=(z['rank_lower'],tuple(z.get('pivot_rows',[])))
                diverse=(opt.get('v36_retain_minors') and z.get('pivot_rows') is not None and z['rank_lower']==lower() and key not in minor_keys)
                if z['rank_lower']>lower() or diverse:record(z)
                minor_keys.add(key)
            return z
        except (ResourceLimit,UnsupportedSnapshot,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
            status=type(e).__name__+":"+str(e);return None
        except ValueError as e:
            # Known arithmetic-domain failure, never an exclusion.
            status='ValueError:'+str(e)
            if 'denominator' in str(e) or 'prime' in str(e):return None
            raise
        finally:
            if opt.get('v37_portfolio') or opt.get('v37_log'):
                event('certificate_attempt',drivers=list(D),case_sha256=dynamic_hash(case),method=name,status=status,rank_lower=z.get('rank_lower') if z else None,elapsed_seconds=time.monotonic()-started,**metadata)
    # The primary witness is exact and reproducible. A numerically poor score
    # never vetoes it: tiny high-order directions may be ill-conditioned.
    # Use the smallest number of pulses that has enough scalar columns.
    # A second, richer pulse grid is tried only if the first is unresolved.
    m=len(D);L=len(case['snapshots']);pieces=max(int(opt.get('min_pulse_pieces',1)),math.ceil(n/max(1,m*L)));attempt_id=int(opt.get('witness_attempt',0));w=pulse_witness(case,attempt_id,pieces);proposal=None
    if dag:
        attempt('dag',lambda b:dag_modular(case,w,b,min(cap,1024)),opt['dag_seconds'])
        if finished():return
    if lin or feedback:
        orders=sorted(set(int(x) for x in opt['orders'] if 1<=int(x)<=32 and degree_bound(work,int(x))<=cap))
        preferred=opt.get('initial_order',8) if n>=20 else min(4,opt.get('initial_order',8))
        orders=sorted(orders,key=lambda x:(x<preferred,abs(x-preferred)))
        # Retain the best partial certificate even when the last directions
        # cannot be proved. A new witness can be more useful than more order.
        from .v37_search import shallow
        if opt.get('v37_portfolio') and shallow(case,budget):
            from .v37_search import portfolio
            # Allow low-order rich witnesses even in focused or quick configurations.
            if degree_bound(work,4)<=cap and 4 not in orders:orders.append(4)
            for order,p,a in portfolio(case,orders,pieces,attempt_id,opt,budget):
                w0=pulse_witness(case,a,p)
                attempt('amplitude_portfolio',lambda b:jet(w0,order,b),opt['jet_seconds'],jet_order=order,pulse_pieces=p,witness_attempt=a)
                if finished():return
        elif opt.get('v36_order_first'):
            # Depth is a scheduling signal only. Advance order before spending
            # a second pulse grid on an unresolved low-order witness.
            for order in orders[:opt.get('max_jet_trials',4)]:
                attempt('amplitude',lambda b:jet(w,order,b),opt['jet_seconds'],jet_order=order,pulse_pieces=pieces,witness_attempt=attempt_id)
                if finished():return
            if orders and opt.get('alternate_jet',True):
                alt=pulse_witness(case,attempt_id+1,pieces+1)
                attempt('amplitude_alternate',lambda b:jet(alt,orders[0],b),opt['jet_seconds'],jet_order=orders[0],pulse_pieces=pieces+1,witness_attempt=attempt_id+1)
                if finished():return
        elif opt.get('v35_adaptive_witness'):
            # Alternate the partition and amplitudes before spending time on
            # high orders. Partial certificates are retained by record().
            if orders:
                o=orders[0];attempt('amplitude',lambda b:jet(w,o,b),opt['jet_seconds'],jet_order=o,pulse_pieces=pieces,witness_attempt=attempt_id)
                if finished():return
                if opt.get('alternate_jet',True):
                    alt=pulse_witness(case,attempt_id+1,pieces+1)
                    attempt('amplitude_alternate',lambda b:jet(alt,o,b),opt['jet_seconds'],jet_order=o,pulse_pieces=pieces+1,witness_attempt=attempt_id+1)
                    if finished():return
                # Near-full rank is a scheduling hint, not an exclusion. Only
                # defer expensive higher orders after the alternative witness.
                if 0<n-lower()<=opt.get('completion_hint',0):return
                for order in orders[1:opt.get('max_jet_trials',3)]:
                    attempt('amplitude',lambda b:jet(w,order,b),opt['jet_seconds'],jet_order=order,pulse_pieces=pieces,witness_attempt=attempt_id)
                    if finished():return
        else:
            for j,order in enumerate(orders[:opt.get('max_jet_trials',3)]):
                z=attempt('amplitude',lambda b:jet(w,order,b),opt['jet_seconds'],jet_order=order,pulse_pieces=pieces,witness_attempt=attempt_id)
                if finished():return
                if z and 0<n-z['rank_lower']<=opt.get('completion_hint',0):return
                if z is None:
                    if opt.get('fallback_low_order',False):
                        lower_order=next((k for k in sorted(orders,reverse=True) if k<order),None)
                        if lower_order:attempt('amplitude_lower_order',lambda b:jet(w,lower_order,b),opt['jet_seconds'],jet_order=lower_order,pulse_pieces=pieces,witness_attempt=attempt_id)
                    break
            if not finished() and opt.get('alternate_jet',True):
                alt=pulse_witness(case,attempt_id+1,pieces+1)
                order=next((x for x in orders if x>=preferred),orders[0] if orders else 0)
                if order:attempt('amplitude_alternate',lambda b:jet(alt,order,b),opt['jet_seconds'],jet_order=order,pulse_pieces=pieces+1,witness_attempt=attempt_id+1)
                if finished():return
    else:
        # Even residual cyclic systems may be cheaper after canceling driven drift.
        lc=reduced(case) if use_feedback else case
        for order in opt.get('lift_orders',[3,5]):
            def lifted(b):
                z=lift(lc,w,order,b,max_monomials=opt.get('lift_monomials',2400),taylor_order=24,max_steps=1024,adapt_depth=min(3,order))
                return wrap(case,z) if use_feedback else z
            attempt('lift',lifted,opt['lift_seconds'])
            if finished():return
    # Numerically conditioned witness for interval validation; preserve exact
    # pulse amplitudes/durations and replay the full transformed dynamics.
    for j in range(opt.get('taylor_draws',1)):
        w=pulse_witness(case,j+1);scale=Q(1,16*2**j)
        for win in w:
            for seg in win:seg['amplitudes']=[str(Q(a)*scale) for a in seg['amplitudes']]
        tc=reduced(case) if use_feedback else case
        proposal_started=time.monotonic()
        proposal=safe_score(tc,w,budget.branch(opt['proposal_seconds']))
        event('certificate_attempt',drivers=list(D),case_sha256=dynamic_hash(case),
              method='taylor_proposal',status='proposal' if proposal and proposal['proposal'] else 'no_proposal',
              rank_lower=None,elapsed_seconds=time.monotonic()-proposal_started)
        if proposal and proposal['proposal']:
            def validated(b):
                z=taylor(tc,w,proposal['proposal'],dict(order=6,steps_per_segment=4,max_steps=4096,picard_iterations=32),b)
                return wrap(case,z) if use_feedback else z
            attempt('taylor',validated,opt['taylor_seconds'])
            if finished():return
