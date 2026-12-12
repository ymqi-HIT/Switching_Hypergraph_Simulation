#!/usr/bin/env python3
"""V37 predeclared stratified solver gate; separate fresh process per frozen model.
Quick profile is a diagnostic, never sufficient to admit Formal.
"""
import os,sys,argparse,json,subprocess,time
from pathlib import Path
from itertools import product
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from e16.model import Budget,read_json,write_json,digest,code_fingerprint,dynamic_hash,validate


def roster(profile):
    if profile=='quick':
        return [dict(family='factorial',n=n,density=d,tail=t,head=h,seed=123,scope='point',forced_cycle=False) for n,d,t,h in [(30,'1/2','1','0'),(50,'1','1/2','1/2'),(50,'1/2','1/2','1/2'),(75,'1','1/2','1/2'),(100,'1/2','0','0')]]+[dict(family=f,n=n,seed=123,scope='point') for f in ('reverse','feedback') for n in (20,50)]
    rows=[dict(family='factorial',n=n,density=d,tail=t,head='1/2' if t=='1/2' else '0',seed=s,scope=scope,forced_cycle=False) for n,d,t,s,scope in product((20,30,50,75,100),('1/2','1'),('0','1/2','1'),(123,456,789),('point','generic'))]
    # Guaranteed cyclic stress, independent of whether random cells happen to be cyclic.
    rows += [dict(family='factorial',n=n,density='1',tail='1/2',head='1/2',seed=123,scope=scope,forced_cycle=True) for n,scope in product((20,30,50,75,100),('point','generic'))]
    rows += [dict(family=f,n=n,seed=123,scope=scope) for f,n,scope in product(('reverse','feedback'),(20,50,100),('point','generic'))]
    # Original 202 conditions retained. Static generic linear bottleneck and static mixed are now tested as well.
    rows += [dict(family='factorial',n=n,density='1/2',tail=t,head='1/2' if t=='1/2' else '0',seed=123,scope=scope,forced_cycle=False,mode='static') for n,t,scope in product((12,20,30,50,75,100),('0','1/2'),('point','generic'))]
    return rows


def model(spec):
    from e16.story_networks import controlled_case
    from e16.oracles import benchmark
    from e16.design import make_edge
    if spec['family']!='factorial':return benchmark(spec['n'],spec['family'])
    c=controlled_case(spec['n'],4,spec['density'],spec['tail'],spec['head'],'1/2',spec['seed'],'4')
    # Independent parameters, matching primary factorial design; fixed gains unchanged.
    for k,snap in enumerate(c['snapshots']):
        for j,e in enumerate(snap):e['parameter']=f'ind_{k}_{j}'
    if spec.get('forced_cycle'):
        c['snapshots'][0]+=[make_edge([0],[1],'forced_0',1),make_edge([1],[0],'forced_1',1)]
    c=validate(c)
    if spec.get('mode')=='static':
        from e16.story_networks import average
        c=average(c)
    return c


def child(a):
    from e16.v30_solver import minimum
    from e16.v30_verify import min_replay
    from e16.v32_sensitivity import linear_acyclic
    from e16.v33_feedback import acyclic
    from e16.model import with_drivers
    cfg=read_json(a.config);spec=json.loads(a.child);c=model(spec);start=time.monotonic()
    if not cfg.get('v37_revision'):raise ValueError('V37 child requires V37 configuration')
    source=code_fingerprint()['sha256'];config_hash=digest(cfg)
    os.environ.pop('V31_NO_CACHE',None)  # fresh process; allow same-run exact cache only
    os.environ.pop('V32_CACHE_DIR',None);os.environ.pop('V31_PENDING_DIR',None)
    if a.evidence_dir:
        ledger=Path(a.evidence_dir)/(digest(spec)+'.search.jsonl');ledger.parent.mkdir(parents=True,exist_ok=True);ledger.unlink(missing_ok=True);os.environ['E16_V37_LEDGER']=str(ledger)
    point=None
    if a.point_evidence:
        z=read_json(a.point_evidence);ps=dict(spec,scope='point')
        if z['spec']!=ps or dynamic_hash(z['case'])!=dynamic_hash(c) or z['minimum']['scope']!='point':raise ValueError('point evidence identity mismatch')
        point=z['minimum']
    checkpoint_path=Path(a.evidence_dir)/(digest(spec)+'.checkpoint.json') if a.evidence_dir else None
    def checkpoint(r):
        if checkpoint_path:write_json(checkpoint_path,dict(spec=spec,case=c,minimum=r,verified=False,source_sha256=source,config_sha256=config_hash))
    r=minimum(c,cfg,Budget(seconds=a.seconds),spec['seed'],spec['scope'],checkpoint,point_parent=point);solve=time.monotonic()-start;start=time.monotonic();min_replay(c,r,cfg,Budget(seconds=a.verify_seconds));replay=time.monotonic()-start
    from e16.oracles import analytical_identity
    truth=analytical_identity(c);m=truth.get('analytic_minimum') if truth else None
    if m is not None and not r['lower']<=m<=r['upper']:raise AssertionError('analytic truth conflict')
    row=dict(spec=spec,source_sha256=source,config_sha256=config_hash,solver_trace_points=len(r.get('trace',[])),termination=r.get('termination','unreported'),search_stats=r.get('search_stats',{}),point_witness_reused=point is not None,case_sha256=dynamic_hash(c),linear_acyclic=linear_acyclic(c),feedback_acyclic_incumbent=acyclic(with_drivers(c,r['best']['drivers'])),lower=r['lower'],upper=r['upper'],gap=(r['upper']-r['lower'])/spec['n'],solver_seconds=solve,replay_seconds=replay,verified=True,truth=m,certificate_kinds=[x['kind'] for z in r['best']['proofs'] for x in z['record']['certificates']])
    if code_fingerprint()['sha256']!=source or digest(read_json(a.config))!=config_hash:raise ValueError('source/config changed during child run')
    if a.evidence_dir:
        payload=dict(spec=spec,case=c,minimum=r);row['evidence_sha256']=digest(payload);write_json(Path(a.evidence_dir)/(digest(spec)+'.json'),payload)
    if a.evidence_dir:
        import hashlib
        if ledger.exists():
            from e16.v37_search import summarize_ledger
            row['search_ledger_sha256']=hashlib.sha256(ledger.read_bytes()).hexdigest()
            write_json(Path(a.evidence_dir)/(digest(spec)+'.resources.json'),summarize_ledger(ledger))
    if checkpoint_path:checkpoint_path.unlink(missing_ok=True)
    print(json.dumps(row))


def assess(rows,profile,gap_target):
    expected=roster(profile)
    if not 0<gap_target<=1 or [r.get('spec') for r in rows]!=expected:return False
    return all(r.get('verified') is True and type(r.get('lower')) is int and type(r.get('upper')) is int and 0<=r['lower']<=r['upper']<=r['spec']['n'] and (r['upper']-r['lower'])/r['spec']['n']<=gap_target+1e-12 for r in rows)


def admit(gate,config):
    g=read_json(gate)
    if not all(config.get(k) is True for k in ('v37_revision','v37_portfolio','v37_neighborhood','v37_pair_deletion','v37_feedback_score','v37_activation_resume')) or not config.get('v34_gate_full') or g.get('formal_admissible') is not True or g.get('profile')!='full' or g.get('source_sha256')!=code_fingerprint()['sha256'] or g.get('config_sha256')!=digest(config) or g.get('seconds',0)<120 or g.get('seconds',0)>config['seconds']['minimum']*.92 or g.get('verify_seconds',0)<90 or g.get('verify_seconds',0)>config['verify_seconds'] or not 0<g.get('gap_target',1)<=.1 or not assess(g.get('rows',[]),'full',g['gap_target']):
        raise ValueError('Formal gate failed, stale, incomplete, or incompatible; use Pilot until accepted')
    ev=Path(gate).resolve().parent/g['evidence_dir']
    for r in g['rows']:
        if r.get('source_sha256')!=g['source_sha256'] or r.get('config_sha256')!=g['config_sha256']:raise ValueError('gate row source/config mismatch')
        if dynamic_hash(model(r['spec']))!=r['case_sha256']:raise ValueError('gate model hash mismatch')
        z=read_json(ev/(digest(r['spec'])+'.json'))
        if digest(z)!=r.get('evidence_sha256') or z['spec']!=r['spec'] or z['minimum']['scope']!=r['spec']['scope'] or dynamic_hash(z['case'])!=r['case_sha256'] or any(z['minimum'][k]!=r[k] for k in ('lower','upper')):raise ValueError('gate evidence hash mismatch')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=('quick','full','diagnostic'),default='quick');p.add_argument('--seconds',type=float,default=15);p.add_argument('--verify-seconds',type=float,default=60);p.add_argument('--gap-target',type=float,default=.1);p.add_argument('--config',default='configs/v37_pilot.json');p.add_argument('--out',default='benchmark_v37.json');p.add_argument('--child');p.add_argument('--point-evidence');p.add_argument('--evidence-dir');p.add_argument('--resume',action='store_true');p.add_argument('--diagnose-from',help='old gate JSON; retest failed cases only; never admits Formal');p.add_argument('--retry-failed',action='store_true');a=p.parse_args()
    if a.child:child(a);return
    if not 0<a.gap_target<=1 or a.seconds<=0 or a.verify_seconds<=0:raise ValueError('invalid budgets')
    cfg=read_json(a.config)
    if not cfg.get('v37_revision'):raise ValueError('V37 benchmark requires V37 configuration')
    source=code_fingerprint()['sha256'];ev=a.evidence_dir or a.out+'.evidence'
    if a.profile=='diagnostic':
        if not a.diagnose_from:raise ValueError('diagnostic requires --diagnose-from')
        old=read_json(a.diagnose_from);specs=[r['spec'] for r in old['rows'] if not r.get('verified') or r.get('gap',1)>old['gap_target']+1e-12]
        if not specs:raise ValueError('no failed cases in supplied prior gate')
        if len({digest(s) for s in specs})!=len(specs):raise ValueError('duplicate diagnostic specs')
        for s in specs:
            if s not in roster('full'):raise ValueError('diagnostic case outside full roster')
    else:specs=roster(a.profile)
    if a.profile=='full' and cfg.get('v34_gate_full') and (a.seconds>cfg['seconds']['minimum']*.92 or a.verify_seconds>cfg['verify_seconds']):raise ValueError('gate budget exceeds production minimum/verification budget')
    header=dict(profile=a.profile,evidence_dir=os.path.relpath(Path(ev).resolve(),Path(a.out).resolve().parent),source_sha256=source,config_sha256=digest(cfg),seconds=a.seconds,verify_seconds=a.verify_seconds,gap_target=a.gap_target,roster_sha256=digest(specs))
    cached={}
    if a.resume and Path(a.out).exists():
        old=read_json(a.out)
        if any(old.get(k)!=v for k,v in header.items()):raise ValueError('resume requires identical source/config/roster/budgets/evidence path')
        for r in old['rows']:
            if r['spec'] not in specs:raise ValueError('resume roster mismatch')
            if r.get('verified'):
                if r.get('source_sha256')!=source or r.get('config_sha256')!=digest(cfg):continue
                path=Path(ev)/(digest(r['spec'])+'.json')
                try:
                    z=read_json(path)
                    if digest(z)!=r.get('evidence_sha256') or z['spec']!=r['spec'] or dynamic_hash(z['case'])!=dynamic_hash(model(r['spec'])) or any(z['minimum'][k]!=r[k] for k in ('lower','upper')):continue
                except (OSError,ValueError,KeyError):continue
            if a.retry_failed and (not r.get('verified') or r.get('gap',1)>a.gap_target+1e-12):continue
            cached[digest(r['spec'])]=r
    rows=[]
    for s in specs:
        r=cached.get(digest(s))
        if r is None:
            cmd=[sys.executable,__file__,'--child',json.dumps(s),'--config',a.config,'--seconds',str(a.seconds),'--verify-seconds',str(a.verify_seconds),'--evidence-dir',ev]
            # The same frozen point witness can supply a generic upper bound.
            # No point exclusion or lower bound is promoted. Generic replay
            # independently validates the promoted witness.
            if s['scope']=='generic':
                ps=dict(s,scope='point');pr=next((x for x in rows if x['spec']==ps and x.get('verified')),None)
                if pr is not None:
                    pp=Path(ev)/(digest(ps)+'.json');z=read_json(pp)
                    if digest(z)==pr.get('evidence_sha256'):cmd+=['--point-evidence',str(pp)]
            try:
                q=subprocess.run(cmd,text=True,capture_output=True,check=True,timeout=a.seconds+a.verify_seconds+10);r=json.loads(q.stdout.strip().splitlines()[-1])
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError,ValueError,IndexError) as e:r=dict(spec=s,verified=False,error=str(e),stderr=str(getattr(e,'stderr',''))[-4000:])
        if r.get('verified') and (r.get('source_sha256')!=source or r.get('config_sha256')!=digest(cfg)):
            r=dict(spec=s,verified=False,error='child source/config mismatch')
        rows.append(r);print(json.dumps(r),flush=True)
        complete=len(rows)==len(specs);passes=complete and all(q.get('verified') is True and type(q.get('lower')) is int and type(q.get('upper')) is int and 0<=q['lower']<=q['upper']<=q['spec']['n'] and (q['upper']-q['lower'])/q['spec']['n']<=a.gap_target+1e-12 for q in rows)
        write_json(a.out,dict(header,rows=rows,passes=passes,formal_admissible=a.profile=='full' and all(cfg.get(k) is True for k in ('v37_revision','v37_portfolio','v37_neighborhood','v37_pair_deletion','v37_feedback_score','v37_activation_resume')) and bool(cfg.get('v34_gate_full')) and passes and a.gap_target<=.1 and a.seconds>=120 and a.verify_seconds>=90))
    sys.exit(0 if passes else 2)
if __name__=='__main__':main()
