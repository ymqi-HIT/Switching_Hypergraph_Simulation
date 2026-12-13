"""Replay each archived TOP_K rank receipt against its frozen case."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,csv,hashlib,json,sys,time

from audit_topk import audit, validated_rank_rows

def replay_case(job):
    archive,case_id,rows,seconds=job
    from e16.model import Budget,digest,dynamic_hash,read_json
    from e16.algebra import mandatory
    from e16.v30_verify import rank_replay
    first=rows[0]
    key=first['case_metadata_sha256']
    case=read_json(archive/'cases'/f'{key}.json')
    assert digest(case)==key and dynamic_hash(case)==first['case_sha256']
    n=case['n']
    must=set(mandatory(case))
    k=max(1,round((n-len(must))/4)) if n>len(must) else 0
    results=[]
    for row in rows:
        start=time.monotonic()
        try:
            D=json.loads(row['drivers'])
            assert D==sorted(set(D)) and set(D)<=set(range(n)) and must<=set(D)
            assert row['scope']=='point' and int(row['verified_replay'])==1
            assert int(row['n'])==n and int(row['mandatory_count'])==len(must)
            assert int(row['optional_count'])==n-len(must) and int(row['top_k'])==k
            assert len(D)==len(must)+k==int(row['driver_count'])
            assert row['case_metadata_sha256']==key and row['case_sha256']==first['case_sha256']
            receipt=read_json(archive/'rank_records'/f"{row['record_sha256']}.json")
            assert digest(receipt)==row['record_sha256']
            for name in ('case_id','case_sha256','case_metadata_sha256','metric','scope'):
                assert receipt[name]==row[name]
            assert receipt['drivers']==D and receipt['replicate']==int(row['replicate'])
            rank=receipt['rank_record']
            lo,hi=int(row['rho_lower']),int(row['rho_upper'])
            assert (lo,hi)==(rank['lower'],rank['upper']) and len(D)<=lo<=hi<=n
            assert rank['drivers']==D and rank['scope']=='point'
            assert row['upper_proof']==(rank.get('upper_proof') or 'ambient')
            assert int(row['proof_count'])==len(rank['proofs'])
            assert int(row['exact_certified'])==int(lo==hi) and int(row['full_rank_certified'])==int(lo==n)
            rank_replay(case,rank,Budget(seconds=seconds))
            status='replayed'
        except Exception as exc:
            status=f'{type(exc).__name__}: {exc}'
        results.append(dict(case_id=case_id,metric=row['metric'],replicate=row['replicate'],
                            record_sha256=row['record_sha256'],rho_lower=row['rho_lower'],rho_upper=row['rho_upper'],
                            status=status,seconds=round(time.monotonic()-start,3)))
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('project',type=Path)
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--corrected-only',action='store_true',help='Replay the 40 DFA cases replaced after source checking')
    parser.add_argument('--metric',action='append',help='Replay only this method (repeatable)')
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--output',type=Path,default=Path('replay_ledger.csv'))
    args=parser.parse_args()
    sys.path.insert(0,str(args.project.resolve()))
    report=audit(args.archive)
    assert not report['absent']
    if args.workers<1 or not (0<args.seconds<float('inf')):
        parser.error('--workers and --seconds must be positive')
    selected=set(args.metric or report['metrics'])
    if not selected<=set(report['metrics']):
        parser.error('selected methods are not present in this archive')
    rows=validated_rank_rows(args.archive,report)
    groups=defaultdict(list)
    for row in rows:
        groups[row['case_id']].append(row)
    assert len(groups)==report['built'] and all(len(g)==report['records_per_case'] for g in groups.values())
    expected={r['record_sha256']+'.json' for r in rows}
    assert len(expected)==len(rows)
    available={f.name for f in (args.archive/'rank_records').glob('*.json')}
    missing=expected-available
    assert not missing,f'missing rank records: {sorted(missing)[:10]}'
    if unused:=available-expected:
        print(f'Skipping {len(unused)} receipt files not referenced in the archive CSV',flush=True)
    assert {r['case_metadata_sha256']+'.json' for r in rows}=={f.name for f in (args.archive/'cases').glob('*.json')}
    if args.corrected_only:
        retained={}
        for key,group in groups.items():
            case=json.loads((args.archive/'cases'/f"{group[0]['case_metadata_sha256']}.json").read_text())
            if 'orientation_repair' in case['metadata']:
                retained[key]=group
        assert len(retained)==40
        groups=retained
    groups={case:[r for r in group if r['metric'] in selected] for case,group in groups.items()}
    expected_count=sum(len(g) for g in groups.values())
    jobs=[(args.archive,key,group,args.seconds) for key,group in groups.items()]
    # Largest receipt groups first, so large certificates cannot be stranded at the end.
    jobs.sort(key=lambda job:-sum((args.archive/'rank_records'/f"{r['record_sha256']}.json").stat().st_size for r in job[2]))
    all_results=[]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(min(args.workers,len(jobs))) as pool, args.output.open('w',newline='') as stream:
        import concurrent.futures as futures
        pending=[pool.submit(replay_case,job) for job in jobs]
        for count,future in enumerate(futures.as_completed(pending),1):
            group=future.result()
            all_results.extend(group)
            if count==1:
                writer=csv.DictWriter(stream,fieldnames=list(group[0]))
                writer.writeheader()
            writer.writerows(group)
            stream.flush()
            if count%10==0 or count==len(jobs):
                print(count,len(jobs),'cases done, passed',sum(x['status']=='replayed' for x in all_results),flush=True)
    failed=[x for x in all_results if x['status']!='replayed']
    for x in failed[:30]:
        print(x,flush=True)
    assert len(all_results)==expected_count and not failed,len(failed)

if __name__=='__main__':
    main()
