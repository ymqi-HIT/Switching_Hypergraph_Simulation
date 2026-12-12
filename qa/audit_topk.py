"""Validate archived Fig. 4 summaries and optionally replay full rank records."""
from collections import Counter
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
METRICS={'thac_forward','temporal_broadcast_ratio','net_exposure','union_hyperdegree','random',
         'activation_closeness','temporal_closeness'}
EPS=D('0.00005')
COUNTS=('wins','losses','ties','unresolved_pairs')

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def outer_pair(lower,upper,places='0.01'):
    return [str(lower.quantize(D(places),rounding=ROUND_FLOOR)),str(upper.quantize(D(places),rounding=ROUND_CEILING))]

def endpoints(row):
    return D(row['gain_lower_pp']),D(row['gain_upper_pp'])

def weighted(rows):
    den=sum(int(x['paired_cases']) for x in rows)
    return tuple(sum(endpoints(x)[i]*int(x['paired_cases']) for x in rows)/den for i in range(2))

def combine(rows,expect):
    for key in (*COUNTS,'planned_cases','paired_cases'):
        assert sum(int(x[key]) for x in rows)==int(expect[key]),key
    assert all(abs(a-b)<=2*EPS for a,b in zip(weighted(rows),endpoints(expect)))

def audit(directory):
    m=json.loads((directory/'topk_accessibility_manifest.json').read_text())
    assert m['scope']==m['settings']['scope']=='point' and m['settings']['optional_fraction']==0.25
    assert set(m['settings']['metrics'])==METRICS and m['settings']['random_draws']==8 and m['settings']['thac_draws']==64
    for filename,wanted in m['outputs_sha256'].items():
        path=directory/filename
        if path.exists():
            assert Path(filename).name==filename
            assert hashlib.sha256(path.read_bytes()).hexdigest()==wanted
    allcov=read(directory/'topk_accessibility_coverage.csv')
    met=read(directory/'topk_accessibility_summary.csv')
    pairs=read(directory/'topk_accessibility_paired.csv')
    verified=[r for r in allcov if r['status']=='verified']
    missing=[r for r in allcov if r['status']!='verified']
    assert len(allcov)==len({r['case_id'] for r in allcov})==m['planned_cases']==156
    assert len(verified)==m['cases_evaluated']==139
    assert all(r['verified_records']=='14' and len(r['case_sha256'])==64 and len(r['case_metadata_sha256'])==64 for r in verified)
    assert all(r['status']=='case_not_built' and r['verified_records']=='0' and r['native_direction']=='0' for r in missing)
    assert sum(map(lambda x:int(x['verified_records']),verified))==m['verified_rank_records']==1946
    assert len(met)==7 and {x['metric'] for x in met}==METRICS
    assert all(x['scope']=='point' and x['verified_cases']=='139' and x['planned_cases']=='156' for x in met)
    assert len(pairs)==120==len({(x['baseline'],x['level'],x['group']) for x in pairs})
    for r in pairs:
        assert 0<=int(r['paired_cases'])<=int(r['planned_cases'])
        assert sum(int(r[k]) for k in COUNTS)==int(r['paired_cases'])
        lo,hi=endpoints(r)
        assert -100<=lo<=hi<=100
    planned=Counter(r['dataset_group'] for r in allcov)
    built=Counter(r['dataset_group'] for r in verified)
    directions={r['dataset_group']:r['native_direction'] for r in allcov}
    assert all(r['native_direction']==directions[r['dataset_group']] for r in allcov)
    assert len(planned)==13 and len({r['source_family'] for r in allcov})==10
    bybaseline={}
    for baseline in METRICS-{'thac_forward'}:
        rows={ (r['level'],r['group']):r for r in pairs if r['baseline']==baseline }
        groups={g:rows['dataset',g] for g in planned}
        overall=rows['all','all_cases']
        native=rows['direction','source_direction']
        imposed=rows['direction','assigned_direction']
        for g,r in groups.items():
            assert (int(r['planned_cases']),int(r['paired_cases']))==(planned[g],built[g])
        combine(list(groups.values()),overall)
        combine([r for g,r in groups.items() if directions[g]=='1'],native)
        combine([r for g,r in groups.items() if directions[g]=='0'],imposed)
        for fam in {r['source_family'] for r in allcov if r['native_direction']=='1'}:
            family_groups={r['dataset_group'] for r in allcov if r['source_family']==fam}
            combine([groups[g] for g in family_groups],rows['source',fam])
        src=[x for (level,g),x in rows.items() if level=='source']
        assert all(abs(sum(endpoints(x)[i] for x in src)/len(src)-endpoints(rows['source_equal','source_direction'])[i])<=2*EPS
                   for i in range(2))
        bybaseline[baseline]=(overall,native,imposed,groups)
    main=next(x for x in met if x['metric']=='thac_forward')
    for ref in ('union_hyperdegree','random'):
        assert (D(main[f'gain_vs_{ref}_lower_pp']),D(main[f'gain_vs_{ref}_upper_pp']))==endpoints(bybaseline[ref][0])
    allrow,native,imposed,groups=bybaseline['union_hyperdegree']
    assert (int(native['paired_cases']),int(imposed['paired_cases']))==(72,67)
    lo,hi=endpoints(allrow)
    plan_bounds=((139*(lo-EPS)-17*100)/156,(139*(hi+EPS)+17*100)/156)
    no_socal=[r for g,r in groups.items() if g!='SoCal_hyperedges' and directions[g]=='1']
    lo_ns,hi_ns=weighted(no_socal)
    return dict(scope='point',verification='archive aggregate and coverage audit',planned=156,built=139,
                rank_records_reported=1946,source_count=10,group_count=13,
                absent=[x for x in ('topk_accessibility_cases.csv','cases','rank_records') if not (directory/x).exists()],
                absent_by_group={g:planned[g]-built[g] for g in planned if planned[g]>built[g]},
                full_plan_worst_case=outer_pair(*plan_bounds),
                native_without_socal=outer_pair(lo_ns-EPS,hi_ns+EPS),
                native_without_socal_approx=[float(lo_ns),float(hi_ns)],
                summary=met,all=allrow,native=native,assigned=imposed,subgroups=groups,directions=directions)

def full_replay(directory,project,seconds,report):
    sys.path.insert(0,str(project.resolve()))
    from paper_suite.evaluate_topk_accessibility import replay_output,summarize_topk_accessibility,summarize_paired_by_source
    assert not report['absent'],report['absent']
    cases=read(directory/'topk_accessibility_cases.csv')
    coverage=read(directory/'topk_accessibility_coverage.csv')
    assert {x['scope'] for x in cases}=={'point'}
    cov={x['case_id']:x for x in coverage if x['status']=='verified'}
    assert set(x['case_id'] for x in cases)==set(cov)
    seen=Counter()
    budgets={}
    for x in cases:
        case_id,metric=x['case_id'],x['metric']
        assert metric in METRICS and int(x['verified_replay'])==1
        assert all(x[k]==cov[case_id][k] for k in ('case_sha256','case_metadata_sha256'))
        seen[case_id,metric]+=1
        budget=int(x['driver_count'])
        assert budgets.setdefault(case_id,budget)==budget
    assert all(seen[c,m]==(8 if m=='random' else 1) for c in cov for m in METRICS)
    n=replay_output(directory,seconds)
    assert n==1946
    re_summary=summarize_topk_accessibility(cases,planned_cases=len(coverage),common_metrics=sorted(METRICS))
    re_pairs=summarize_paired_by_source(cases,coverage)
    def keyed(rows,keys):
        return {tuple(r[k] for k in keys):{k:'' if v is None else str(v) for k,v in r.items()} for r in rows}
    for generated,name,keys in [(re_summary,'summary',['metric']),(re_pairs,'paired',['baseline','level','group'])]:
        saved=read(directory/f'topk_accessibility_{name}.csv')
        assert keyed(generated,keys)==keyed(saved,keys),name
    report['verification']='all archived row-level records replayed and reaggregated'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=HERE/'new_topk')
    p.add_argument('--project',type=Path,help='Original project root, for optional full replay')
    p.add_argument('--seconds',type=float,default=10)
    args=p.parse_args()
    report=audit(args.archive)
    if args.project:
        full_replay(args.archive,args.project,args.seconds,report)
    (HERE/'topk_audit.json').write_text(json.dumps(report,indent=2))
    print(report['verification'],report['built'],report['rank_records_reported'],
          'missing evidence',report['absent'],'worst-case roster',report['full_plan_worst_case'])
