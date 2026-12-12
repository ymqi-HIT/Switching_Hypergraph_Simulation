"""Shared candidate ledger for exact minimum-family membership.

All negative decisions require a certified upper bound or exhaustive coverage.
The finite search budget controls *coverage*, not the mathematical predicate.
No selection frequencies from heuristic runs are used as membership probabilities.
"""
from __future__ import annotations
import itertools
import math
from collections import Counter
from fractions import Fraction as Q
from .model import (Budget,ResourceLimit,with_drivers,dynamic_hash,read_json,
                    parent_evidence_available)
from .algebra import mandatory,screen,prepare_point_columns
from .analysis import evaluate
from .structural import generic_rank_upper,replay as replay_structural,is_static_linear
from .oracles import static_linear_family
from .verification import verify_search,verify_evaluation


def comb(n,k):
    return math.comb(n,k) if 0<=k<=n else 0


def parent_optima(case,task,budget):
    """Bind both point and family proof to the identical frozen dynamics."""
    parents={}
    for path in task['baseline_results']:
        budget.tick();env=read_json(path);t=env['task']
        if t['case_sha256']!=dynamic_hash(case) or t['kind'] not in ('optimize','structural_optimize') or t['kind'] in parents:
            raise ValueError('invalid role parent')
        rec=env.get('result')
        if not parent_evidence_available(env) or not isinstance(rec,dict):continue
        if t['kind']=='optimize':
            verify_search(case,rec,budget,config=t['certificate'])
            parents[t['kind']]=dict(minimum=rec['m_upper'] if rec['m_lower']==rec['m_upper'] else None,
                                    drivers=rec['drivers'],lower=rec['m_lower'],upper=rec['m_upper'])
        else:
            # Check exact linkage before accepting reused point evidence.
            if rec.get('point_source_case'):
                source=read_json(t['baseline_result'])
                if rec['point_source_case']!=source['task']['case'] or rec['point']!=source['result']:
                    raise ValueError('structural point parent mismatch')
            replay_structural(case,rec,budget,'structural_optimize')
            parents[t['kind']]=dict(minimum=rec['m_generic_upper'] if rec['m_generic_lower']==rec['m_generic_upper'] else None,
                                    drivers=rec['generic_drivers'],lower=rec['m_generic_lower'],upper=rec['m_generic_upper'])
    return {'point':parents.get('optimize'),'generic':parents.get('structural_optimize')}


def candidate_status(record,n):
    p=record.get('point')
    ps='unknown' if p is None else ('yes' if p['rho_lower']==n else 'no' if p['rho_upper']<n else 'unknown')
    g=record.get('generic')
    gs='yes' if ps=='yes' else ('unknown' if g is None else ('no' if g['upper']<n else 'yes' if g.get('exact') and g['upper']==n else 'unknown'))
    if ps=='yes' and g is not None and g['upper']<n:raise AssertionError('point/family contradiction')
    return ps,gs


def derive(case,parents,records,nodes):
    """Reconstruct all published roles and exact rational frequencies.

    Nonmandatory subsets at cardinality m are impossible by theorem. Known
    optimal incumbents from parent search are counted once, including all-n.
    """
    n=case['n'];must=mandatory(case);free=n-len(must);out={}
    for index,scope in enumerate(('point','generic')):
        parent=parents[scope];m=parent['minimum'] if parent else None
        if m is None:
            # Mandatory nodes are necessary even without certified cardinality.
            out[scope]={'m_star':None,'eligible_candidates':None,'known_accessible':None,'known_inaccessible':None,'family_complete':False,
                        'nodes':[{'node':v,'role':'essential' if v in must else 'unknown','p': '1' if v in must else None,
                                  'reason':'mandatory' if v in must else 'minimum_unresolved'} for v in nodes]}
            continue
        r=m-len(must);total=comb(free,r)
        if not total:raise AssertionError('invalid certified minimum')
        yes={tuple(parent['drivers'])};no=set()
        for key,rec in records.items():
            if len(key)!=m:continue
            status=candidate_status(rec,n)[index]
            if status=='yes':yes.add(key)
            elif status=='no':no.add(key)
        # Point witnesses also establish structural accessibility.
        if scope=='generic' and parents['point'] and parents['point']['upper']==m:
            yes.add(tuple(parents['point']['drivers']))
        if yes&no or len(yes)+len(no)>total:raise AssertionError('contradictory minimum family ledger')
        complete=len(yes)+len(no)==total
        yi=Counter(v for D in yes for v in D);ni=Counter(v for D in no for v in D)
        rows=[]
        for v in nodes:
            containing=total if v in must else comb(free-1,r-1)
            avoiding=total-containing
            a,b=yi[v],len(yes)-yi[v];c,d=ni[v],len(no)-ni[v]
            if a+c>containing or b+d>avoiding:raise AssertionError('candidate coverage contradiction')
            # A side is impossible iff every candidate on that side was excluded.
            role=('essential' if d==avoiding and a else 'excluded' if c==containing and b else
                  'interchangeable' if a and b else 'unknown')
            p=str(Q(a,len(yes))) if complete else ('1' if role=='essential' else '0' if role=='excluded' else None)
            # Exact worst-case fraction interval from unresolved candidate counts.
            # For minimum-frequency lower bound assume all unresolved avoiding
            # candidates are optimal, and no unresolved containing ones are optimal.
            u_in=containing-a-c;u_out=avoiding-b-d
            p_lo=Q(a,len(yes)+u_out);p_hi=Q(a+u_in,len(yes)+u_in)
            rows.append(dict(node=v,role=role,p=p,p_lower=str(p_lo),p_upper=str(p_hi),
                             yes_in=a,yes_out=b,no_in=c,no_out=d,unknown_in=str(u_in),unknown_out=str(u_out)))
        out[scope]={'m_star':m,'eligible_candidates':str(total),'known_accessible':len(yes),'known_inaccessible':len(no),
                    'family_complete':complete,'nodes':rows}
    return out


def generate_candidates(case,parents,nodes,limit):
    """Lazy deterministic iterator; alternate swaps and lexicographic census.

    Swaps are only a search order. No class is inferred from absence of a hit.
    If the entire cardinality family fits within the budget, enumerate it.
    For larger families, prioritize one-swap witnesses for sampled nodes.
    """
    must=mandatory(case);free=sorted(set(range(case['n']))-must)
    bysize={}
    for p in parents.values():
        if p and p['minimum'] is not None:bysize.setdefault(p['minimum'],[]).append(tuple(p['drivers']))
    if not bysize:return
    def census(m):
        for rest in itertools.combinations(free,m-len(must)):yield tuple(sorted(must|set(rest)))
    def swaps(incumbents):
        for D in incumbents:
            ds=set(D);inside=sorted(ds-must);outside=sorted(set(free)-ds)
            yield D
            # First pass: try a single exchange for each sampled node, then
            # broaden partners. Does not materialize the quadratic swap list.
            for i in range(max(len(inside),len(outside))):
                if inside and outside:
                    for v in nodes:
                        if v in inside:
                            yield tuple(sorted((ds-{v})|{outside[i%len(outside)]}))
                        elif v in outside:
                            yield tuple(sorted((ds-{inside[i%len(inside)]})|{v}))
    iterators=[]
    for m,inc in sorted(bysize.items()):
        if comb(len(free),m-len(must))<=limit:iterators.append(iter(census(m)))
        else:iterators.extend((iter(swaps(inc)),iter(census(m))))
    seen=set()
    while iterators:
        active=[]
        for it in iterators:
            try:key=next(it)
            except StopIteration:continue
            active.append(it)
            if key not in seen:
                seen.add(key);yield key
                if len(seen)>=limit:return
        iterators=active


def graph_record(case,bound):
    n=case['n'];D=case['drivers'];lo=len(D);hi=bound['rho_upper']
    return dict(case_sha256=dynamic_hash(case),n=n,drivers=D,rho_lower=lo,rho_upper=hi,necessary=bound,
                upper_proof_kind='graph_screen',certificates=[dict(kind='direct_coordinate_inputs',rank_lower=lo,case_sha256=dynamic_hash(case),scope='fixed_duration_dimension_lower_bound')],
                failures=[],status='certified_accessible' if lo==n else 'certified_inaccessible' if hi<n else 'undetermined')


def roles(case,task,budget,checkpoint):
    nodes=task['story']['nodes'];cfg=task['certificate'];limit=task['story']['role_candidate_limit'];per=task['story']['candidate_seconds']
    if not nodes or nodes!=sorted(set(nodes)) or not set(nodes)<=set(range(case['n'])):raise ValueError('invalid frozen node sample')
    parents=parent_optima(case,task,budget);records={};n=case['n']
    def snapshot(final=False):
        return dict(case_sha256=dynamic_hash(case),parents=parents,candidates=[dict(drivers=list(k),**v) for k,v in records.items()],
                    roles=derive(case,parents,records,nodes),complete=final,scope='exact_proof_based_roles_and_frequency_intervals')
    checkpoint(snapshot())
    if not any(p and p['minimum'] is not None for p in parents.values()):
        result=snapshot(True);checkpoint(result);return result
    prepared=prepare_point_columns(case,budget)
    point_parent=next((read_json(p)['result'] for p in task['baseline_results'] if read_json(p)['task']['kind']=='optimize'),None)
    for idx,D in enumerate(generate_candidates(case,parents,nodes,limit)):
        budget.tick();local=budget.branch(per);c=with_drivers(case,D);record={};records[D]=record
        # Reuse parent optimum as a positive proof; not necessary to evaluate it
        # again unless the other scope needs a decision at the same cardinality.
        point_yes=parents['point'] and list(D)==parents['point']['drivers']
        if point_yes:
            # Use verified parent's actual certificate, not an ungrounded status.
            best=point_parent['best_certificate']
            if len(D)==n:record['point']=graph_record(c,{'rho_upper':n,'scope':'fixed_realization_all_admissible_controls'})
            else:record['point']=best
        else:
            try:
                bound=screen(c,budget=local,prepared=prepared)
                record['point']=graph_record(c,bound)
                if bound['rho_upper']==n and len(D)<n:
                    # Unknown remains unknown if the certificate search times out.
                    def save(ev):record['point']=ev
                    evaluate(c,cfg,local,save,necessary=bound,persist=False)
            except ResourceLimit:budget.tick()
        if (parents['generic'] and parents['generic']['minimum']==len(D) and
                candidate_status(record,n)[0]!='yes'):
            try:
                upper=generic_rank_upper(c,budget.branch(per),support=True)
                record['generic']=dict(upper=upper,proof='support',exact=False)
                if upper==n:
                    upper=generic_rank_upper(c,budget.branch(per))
                    record['generic']=dict(upper=upper,proof='declared_incidence',exact=False)
                if upper==n and n<=cfg.get('structural_enum_max_n',8) and is_static_linear(c):
                    rank=static_linear_family(c,budget.branch(per))['generic_rank']
                    record['generic']=dict(upper=rank,proof='symbolic_static_Kalman',exact=True)
            except ResourceLimit:budget.tick()
        # Checkpoint compactly after each candidate; exact family may close early.
        if idx%8!=0:continue
        snap=snapshot();checkpoint(snap)
        # For small exact families, continue to count p; for large families
        # stop when all sampled roles are resolved, without claiming p exact.
        scopes=[r for r in snap['roles'].values() if r['m_star'] is not None]
        if scopes and all(r['family_complete'] or (int(r['eligible_candidates'])>limit and all(x['role']!='unknown' for x in r['nodes'])) for r in scopes):break
    result=snapshot(True);checkpoint(result);return result


def verify_roles(case,task,result,budget):
    if result['case_sha256']!=dynamic_hash(case):raise ValueError('role dynamics mismatch')
    parents=parent_optima(case,task,budget)
    if result['parents']!=parents:raise ValueError('role parent mismatch')
    n=case['n'];must=mandatory(case);records={}
    sizes={p['minimum'] for p in parents.values() if p and p['minimum'] is not None}
    if len(result['candidates'])>task['story']['role_candidate_limit']:raise ValueError('role candidate budget exceeded')
    for raw in result['candidates']:
        budget.tick();D=tuple(raw['drivers']);r={k:v for k,v in raw.items() if k!='drivers'}
        if D in records or D!=tuple(sorted(set(D))) or not must<=set(D)<=set(range(n)) or len(D) not in sizes:raise ValueError('invalid role ledger candidate')
        c=with_drivers(case,D);p=r.get('point');g=r.get('generic')
        if p is not None:verify_evaluation(c,p,budget)
        if g is not None:
            if g['proof']=='support':upper=generic_rank_upper(c,budget,support=True);exact=False
            elif g['proof']=='declared_incidence':upper=generic_rank_upper(c,budget);exact=False
            elif g['proof']=='symbolic_static_Kalman':upper=static_linear_family(c,budget)['generic_rank'];exact=True
            else:raise ValueError('unknown family proof')
            if g['upper']!=upper or g['exact'] is not exact:raise ValueError('invalid generic candidate proof')
        records[D]=r
    if derive(case,parents,records,task['story']['nodes'])!=result['roles']:raise ValueError('driver membership statistics do not follow from evidence')
    return {'verified':True,'kind':'story_roles'}
