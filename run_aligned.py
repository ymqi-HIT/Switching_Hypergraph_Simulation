"""Re-evaluate the 40 corrected cases through the original TOP_K API."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

def evaluate(job):
    case_id, path, project, out=job
    from e16.model import digest, read_json, write_json
    from paper_suite.evaluate_topk_accessibility import evaluate_case_topk
    case=read_json(path)
    cfg=read_json(project/'configs/v37_formal.json')
    def save(receipt):
        write_json(out/'corrected_rank_records'/f'{digest(receipt)}.json',receipt)
    raw=evaluate_case_topk(case,cfg,case_id=case_id,dataset=case['metadata']['dataset'],
          top_k=None,optional_fraction=.25,scope='point',candidate_seconds=10.0,replay_seconds=10.0,
          feature_seconds=60.0,seed=20261209,random_draws=8,thac_draws=64,on_record=save)
    assert len(raw)==14 and all(x['verified_replay']==1 for x in raw), (case_id,[x for x in raw if not x['verified_replay']])
    return raw

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('project',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    sys.path.insert(0,str(a.project.resolve()))
    from shutil import copytree,copy2
    dest=a.out/'corrected_cases'
    copytree(a.source/'corrected_cases',dest,dirs_exist_ok=True)
    for name in ('source_orientation_ledger.csv','source_orientation_audit.json'):
        copy2(a.source/name,a.out/name)
    from e16.model import read_json
    jobs=[(read_json(f)['metadata']['dataset'],f,a.project,a.out) for f in sorted(dest.glob('*.json'))]
    assert len(jobs)==40
    with ProcessPoolExecutor(a.workers) as pool,(a.out/'corrected_cases_rows.csv').open('w',newline='') as stream:
        pending=[pool.submit(evaluate,j) for j in jobs]
        for i,future in enumerate(as_completed(pending),1):
            rows=future.result()
            if i==1:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(i,len(jobs),rows[0]['case_id'],sum(r['exact_certified'] for r in rows),flush=True)
