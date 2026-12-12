"""Identify the verified pre-solver status of the 17 planned TOP_K gaps."""
import argparse,csv,json
from pathlib import Path
from collections import Counter

def audit(coverage, build, output):
    plan=json.loads((build/'plan.json').read_text())
    cov={r['case_id']:r for r in csv.DictReader(coverage.open(newline=''))}
    roster={p['case_id']:p for p in plan['planned_cases']}
    built={r['base']:r for r in plan['groups']}
    dataset_status={(r['dataset'],int(r['n']),int(r['episode'])):r
                    for r in csv.DictReader((build/'episode_summary.csv').open(newline=''))}
    assert len(roster)==48 and len(built)==31
    assert all(key in cov for key in roster)
    out=[]
    for key,entry in roster.items():
        row=cov[key]
        detail=dataset_status[row['dataset_group'],int(row['n']),entry['episode']]
        state=detail['status']
        assert plan['data_sources'][row['dataset_group']]['native_directed']==False if 'native_directed' in plan['data_sources'][row['dataset_group']] else True
        if key in built:
            assert row['status']=='verified' and state=='built'
            assert row['case_sha256']==built[key]['models']['original'],key
        else:
            assert row['status']=='case_not_built' and state.startswith(('core_growth_','build_failed')),key
        out.append(dict(case_id=key,dataset=row['dataset_group'],n=row['n'],slot=entry['episode'],
              source_sha256=plan['data_sources'][row['dataset_group']]['sha256'],block_event_count=entry['block_events'],
              block_sha256=entry['block_event_ids_sha256'],archived_status=row['status'],rebuilt_status=state,
              dynamics_hash_matches=(row['case_sha256']==built[key]['models']['original']) if key in built else ''))
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(Counter(x['rebuilt_status'] for x in out))
    print(Counter((x['dataset'],x['rebuilt_status']) for x in out if x['rebuilt_status']!='built'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('coverage',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    audit(a.coverage,a.build,a.output)
