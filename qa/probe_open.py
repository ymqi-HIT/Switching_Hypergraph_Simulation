"""Post hoc rank-only probe at fixed drivers, reported separately from TOP_K."""
import csv,sys,json,copy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

def one(job):
    row,archive,config,out=job
    from e16.model import Budget, ResourceLimit, read_json, digest, write_json, seed_for
    from e16.v30_solver import rank_eval
    from e16.v30_verify import rank_replay
    case=read_json(archive/'cases'/f"{row['case_metadata_sha256']}.json")
    old=read_json(archive/'rank_records'/f"{row['record_sha256']}.json")['rank_record']
    cfg=copy.deepcopy(config)
    cfg['candidate_seconds']=25.0
    best=[old]
    def retain(x):
        if x['lower']>=best[0]['lower'] and x['upper']<=best[0]['upper'] and (x['lower'],x['upper'])!=(best[0]['lower'],best[0]['upper']):
            best[0]=x
    try:
        rec=rank_eval(case,old['drivers'],cfg,Budget(seconds=37.5),'point',
               seed_for(20261209,row['case_id'],row['metric'],int(row['replicate']),'rank'),checkpoint=retain)
        retain(rec)
    except ResourceLimit:
        pass
    rank_replay(case,best[0],Budget(seconds=60))
    result=dict(case_id=row['case_id'],metric=row['metric'],replicate=row['replicate'],
       model_hash=row['case_sha256'],record_sha256=row['record_sha256'],
       original=[old['lower'],old['upper']],probed=[best[0]['lower'],best[0]['upper']])
    if best[0] is not old:
        result['new_certificate_sha256']=digest(best[0])
        write_json(out/'probe_witnesses'/f"{result['new_certificate_sha256']}.json",best[0])
    print(result,flush=True)
    return result
if __name__=='__main__':
    a,c,o=map(Path,sys.argv[1:])
    x=[r for r in csv.DictReader((a/'topk_accessibility_cases.csv').open()) if r['source_family']=='DFA' and r['exact_certified']=='0']
    x=[r for r in x if 'orientation_repair' in json.loads((a/'cases'/f"{r['case_metadata_sha256']}.json").read_text())['metadata']]
    assert len(x)==12
    cfg=json.loads(c.read_text())
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(one,[(r,a,cfg,o) for r in x]))
    (o/'probe_open.json').write_text(json.dumps(results,indent=2))
