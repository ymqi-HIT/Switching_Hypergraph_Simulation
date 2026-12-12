#!/usr/bin/env python3
"""V37 scientific study. Prepare, run, report, compare; never import legacy results."""
import argparse,os,sys,subprocess,time,concurrent.futures,collections
from pathlib import Path
# Freeze BLAS thread policy before importing scientific packages.
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from e16.model import read_json,write_json,digest,code_fingerprint
from e16.v32_tasks import dependencies,dependency_hashes,phase


def load(root):
    p=read_json(root/'plan.json')
    if p['source_sha256']!=code_fingerprint()['sha256']:raise ValueError('Source differs from frozen plan; prepare a new directory')
    if (root/'plan.sha256').read_text().strip()!=digest(p):raise ValueError('Plan was modified')
    for h in p['case_ids']:
        if digest(read_json(root/'cases'/(h+'.json')))!=p['case_metadata_hashes'][h]:raise ValueError('frozen case or metadata changed: '+h)
    return p


def execute(root,plan,t,retry=False):
    f=root/'jobs'/t['id'];f.mkdir(parents=True,exist_ok=True);p=f/'result.json';cp=f/'checkpoint.json';deps=dependency_hashes(root,t)
    if p.exists():
        r=read_json(p)
        if r['plan_sha256']!=digest(plan):raise ValueError('result belongs to another plan')
        if r.get('dependencies')==deps and (not retry or r['status']=='completed'):return r['status']
        # No pooling of checkpoints from different runs; preserve prior outputs.
        arch=f/('attempt_'+str(time.time_ns()));arch.mkdir()
        for path in f.glob('*'):
            if path.is_file():path.rename(arch/path.name)
    started=time.monotonic()
    with (f/'stdout.log').open('w') as out,(f/'stderr.log').open('w') as err:
        try:
            q=subprocess.run([sys.executable,'-m','e16.v30_worker',str(root),t['id']],stdout=out,stderr=err,timeout=t['seconds'],check=False)
            if q.returncode or not p.exists():raise RuntimeError(f'worker exit {q.returncode}')
        except (subprocess.TimeoutExpired,RuntimeError) as e:
            status='timeout_unresolved' if isinstance(e,subprocess.TimeoutExpired) else 'process_unresolved'
            result=read_json(cp)['result'] if cp.exists() else None
            write_json(p,dict(task_id=t['id'],status=status,error=str(e),result=result,elapsed_seconds=time.monotonic()-started,plan_sha256=digest(plan),dependencies=deps))
    r=read_json(p);return r['status']


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('prepare');a.add_argument('--config',default='configs/v37_formal.json');a.add_argument('--out',required=True);a.add_argument('--data-root',default='dataset');a.add_argument('--cohort',choices=['discovery','confirmation'],required=True);a.add_argument('--experiments',nargs='+',choices=['E1','E2','E3','E4','E5','E6'],required=True)
    for name in ('inspect','run','report','verify'):
        a=s.add_parser(name);a.add_argument('--out',required=True)
        if name in ('run','verify'):a.add_argument('--workers',type=int,default=1)
        if name=='run':a.add_argument('--experiments',nargs='+',choices=['E1','E2','E3','E4','E5','E6']);a.add_argument('--kinds',nargs='+');a.add_argument('--retry-unresolved',action='store_true');a.add_argument('--gate',help='verified full-profile benchmark for Formal')
        if name=='report':a.add_argument('--report-dir',required=True);a.add_argument('--allow-unverified',action='store_true')
    a=s.add_parser('compare');a.add_argument('--discovery',required=True);a.add_argument('--confirmation',required=True);a.add_argument('--out',required=True)
    a=p.parse_args()
    if a.cmd=='compare':
        from e16.v30_report import compare
        print(compare(a.discovery,a.confirmation,a.out));return
    root=Path(a.out).resolve()
    if a.cmd=='prepare':
        cfg=read_json(a.config)
        if not cfg.get('v37_revision'):raise ValueError('V37 entry requires V37 configuration')
        from e16.v30_design import prepare
        print(prepare(a.config,root,a.data_root,a.experiments,a.cohort));(root/'plan.sha256').write_text(digest(read_json(root/'plan.json'))+'\n');return
    plan=load(root)
    if not plan['config'].get('v37_revision'):raise ValueError('V37 entry requires a new V37 frozen plan')
    if a.cmd=='inspect':
        counts=collections.Counter((t['experiment'],t['kind']) for t in plan['tasks']);caps=collections.Counter()
        for t in plan['tasks']:caps[t['experiment']]+=t['seconds']
        for (e,k),n in sorted(counts.items()):print(e,k,n)
        print('Sum of hard wall caps in seconds (not a prediction):',dict(caps));return
    if a.cmd=='report':
        from e16.v30_report import report
        print(report(root,plan,a.report_dir,a.allow_unverified));return
    if a.workers<1:raise ValueError('positive workers')
    if a.cmd=='verify':
        from e16.v30_verify import verify_all
        print(verify_all(root,plan,a.workers));return
    if plan['config'].get('v33_formal'):
        from run_v37_benchmark import admit
        if not a.gate:raise ValueError('Formal requires --gate from a passing full-profile benchmark')
        admit(a.gate,plan['config'])
    tasks=[t for t in plan['tasks'] if (not a.experiments or t['experiment'] in a.experiments) and (not a.kinds or t['kind'] in a.kinds)]
    if any(t['experiment']=='E2' for t in tasks) and a.workers!=1:raise ValueError('E2 timing requires exclusive serial execution')
    for stage in (0,1,2):
        jobs=[t for t in tasks if phase(t)==stage]
        for t in jobs:
            for dep in dependencies(t):
                if not (root/'jobs'/dep/'result.json').exists():raise ValueError('run dependency first: '+dep)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            fs={pool.submit(execute,root,plan,t,a.retry_unresolved):t for t in jobs};counts=collections.Counter()
            for i,f in enumerate(concurrent.futures.as_completed(fs),1):
                counts[f.result()]+=1
                if i%10==0 or i==len(fs):print(f'phase={stage} {i}/{len(fs)} {dict(counts)}',flush=True)

if __name__=='__main__':main()
