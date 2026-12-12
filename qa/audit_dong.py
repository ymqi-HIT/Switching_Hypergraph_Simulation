"""Replay the new benchmark's common-terminal certificates and check task pairing."""
import csv,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def one(job):
    root,task,row=job
    from e16.model import read_json,Budget,dynamic_hash
    from e16.v30_verify import rank_replay
    obs=read_json(root/'observations'/(task['task_id']+'.json'))
    info=task['task_id']
    assert row['status']==obs['status']
    if row['status'] not in ('verified_full','verified_nonfull','rank_unresolved'):
        return dict(task_id=info,status=row['status'],dimension_replayed=0)
    ev=read_json(root/'evidence'/(info+'.json'))
    case=read_json(root/task['case_file'])
    assert dynamic_hash(case)==task['case_sha256']
    rank=ev['rank_evidence']
    L,U=[int(row['rank_'+x]) for x in ('lower','upper')]
    assert (rank['lower'],rank['upper'])==(L,U)
    assert rank['scope']=='point' and len(rank['drivers'])==task['b']
    assert rank['drivers']==json.loads(row['drivers'])
    assert row['status']==('verified_full' if L==task['n'] else 'verified_nonfull' if U<task['n'] else 'rank_unresolved')
    rank_replay(case,rank,Budget(seconds=90))
    return dict(task_id=info,status=row['status'],dimension_replayed=1)

if __name__=='__main__':
    root,old,output=map(Path,sys.argv[1:])
    manifest=json.loads((root/'manifest.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    assert manifest['plan_sha256']==sha(root/'plan.json')
    assert plan['scope']=='point' and plan['target']=='same_original_ordered_case'
    for sub,key in [('observations','observations_sha256'),('evidence','evidence_sha256')]:
        for filename,value in manifest[key].items():
            basename=filename if filename.endswith('.json') else filename+'.json'
            assert sha(root/sub/basename)==value
    for f,v in manifest['output_sha256'].items():
        assert sha(root/f)==v
    archived={x['task_id']:x for x in json.loads((old/'plan.json').read_text())['tasks']}
    tasks=plan['tasks']
    for t in tasks:
        a=archived[t['task_id']]
        for key in ('case_sha256','case_file_sha256','seed','score_seed','b'):
            assert t[key]==a[key],(key,t['task_id'])
        assert sha(root/t['case_file'])==t['case_file_sha256']
    rows={r['task_id']:r for r in csv.DictReader((root/'dong_timing_raw.csv').open(newline=''))}
    assert len(tasks)==len(rows)==150 and set(rows)==set(archived)
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(one,[(root,t,rows[t['task_id']]) for t in tasks]))
    with output.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    print(Counter(r['status'] for r in result))
    print('common-case dimension records replayed',sum(r['dimension_replayed'] for r in result))
