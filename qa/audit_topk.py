"""Validate TOP-K coverage and summaries, with optional full rank replay."""
from collections import Counter
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import sys

HERE=Path(__file__).resolve().parent
METRICS={'thac_forward','temporal_broadcast_ratio','net_exposure','union_hyperdegree','random',
         'activation_closeness','temporal_closeness'}
AVERAGED='thac_static'
BASE_REFERENCES=('union_hyperdegree','random')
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

def archive_design(directory):
    """Load either supported TOP-K design and check its table fingerprints."""
    manifest=json.loads((directory/'topk_accessibility_manifest.json').read_text())
    settings=manifest['settings']
    assert manifest['protocol']=='pnas_topk_rank_replay_v2', 'unexpected TOP-K protocol'
    assert manifest['scope']==settings['scope']=='point' and settings['optional_fraction']==0.25
    assert settings['top_k'] is None and settings['random_draws']==8 and settings['thac_draws']==64
    listed=settings['metrics']
    metrics=set(listed)
    assert len(metrics)==len(listed) and metrics in (METRICS,METRICS|{AVERAGED}), 'unsupported method roster'
    references=(*BASE_REFERENCES,AVERAGED) if AVERAGED in metrics else BASE_REFERENCES
    records_per_case=sum(settings['random_draws'] if method=='random' else 1 for method in metrics)
    assert manifest['verified_rank_records']==manifest['cases_evaluated']*records_per_case
    if manifest.get('fixture_only') is not True:
        assert (manifest['planned_cases'],manifest['cases_evaluated'])==(156,139), 'unexpected episode roster'
    hashes=manifest['outputs_sha256']
    expected={f'topk_accessibility_{table}.csv' for table in ('cases','coverage','summary','paired')}
    assert set(hashes)==expected, 'incomplete table manifest'
    for filename,wanted in hashes.items():
        path=directory/filename
        # Keep aggregate-only audit available for archives distributed without row-level evidence.
        if filename!='topk_accessibility_cases.csv' or path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest()==wanted, f'checksum mismatch: {filename}'
    return manifest,metrics,references,records_per_case


def audit(directory):
    m,metrics,references,records_per_case=archive_design(directory)
    allcov=read(directory/'topk_accessibility_coverage.csv')
    met=read(directory/'topk_accessibility_summary.csv')
    pairs=read(directory/'topk_accessibility_paired.csv')
    verified=[r for r in allcov if r['status']=='verified']
    missing=[r for r in allcov if r['status']!='verified']
    assert len(allcov)==len({r['case_id'] for r in allcov})==m['planned_cases']
    assert len(verified)==m['cases_evaluated']
    assert all(int(r['verified_records'])==records_per_case and len(r['case_sha256'])==64 and len(r['case_metadata_sha256'])==64 for r in verified)
    assert all(r['status']=='case_not_built' and r['verified_records']=='0' and r['native_direction']=='0' for r in missing)
    assert sum(map(lambda x:int(x['verified_records']),verified))==m['verified_rank_records']
    assert len(met)==len(metrics) and {x['metric'] for x in met}==metrics
    assert all(x['scope']=='point' and int(x['verified_cases'])==len(verified) and int(x['planned_cases'])==len(allcov) for x in met)
    for r in pairs:
        assert 0<=int(r['paired_cases'])<=int(r['planned_cases'])
        assert sum(int(r[k]) for k in COUNTS)==int(r['paired_cases'])
        lo,hi=endpoints(r)
        assert -100<=lo<=hi<=100
    planned=Counter(r['dataset_group'] for r in allcov)
    built=Counter(r['dataset_group'] for r in verified)
    directions={r['dataset_group']:r['native_direction'] for r in allcov}
    assert all(r['native_direction']==directions[r['dataset_group']] for r in allcov)
    native_families={r['source_family'] for r in allcov if r['native_direction']=='1'}
    source_count=len({r['source_family'] for r in allcov})
    if m.get('fixture_only') is not True:
        assert len(planned)==13 and source_count==10
    strata={('dataset',g) for g in planned} | {('source',f) for f in native_families}
    strata |= {('all','all_cases'),('direction','source_direction'),('direction','assigned_direction'),
               ('source_equal','source_direction')}
    expected={(baseline,*key) for baseline in metrics-{'thac_forward'} for key in strata}
    assert len(pairs)==len(expected) and {(r['baseline'],r['level'],r['group']) for r in pairs}==expected
    bybaseline={}
    for baseline in sorted(metrics-{'thac_forward'}):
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
        for fam in native_families:
            family_groups={r['dataset_group'] for r in allcov if r['source_family']==fam}
            combine([groups[g] for g in family_groups],rows['source',fam])
        src=[x for (level,g),x in rows.items() if level=='source']
        assert all(abs(sum(endpoints(x)[i] for x in src)/len(src)-endpoints(rows['source_equal','source_direction'])[i])<=2*EPS
                   for i in range(2))
        bybaseline[baseline]=(overall,native,imposed,groups)
    main=next(x for x in met if x['metric']=='thac_forward')
    for ref in references:
        assert (D(main[f'gain_vs_{ref}_lower_pp']),D(main[f'gain_vs_{ref}_upper_pp']))==endpoints(bybaseline[ref][0])
    allrow,native,imposed,groups=bybaseline['union_hyperdegree']
    if m.get('fixture_only') is not True:
        assert (int(native['paired_cases']),int(imposed['paired_cases']))==(72,67)
    lo,hi=endpoints(allrow)
    plan_bounds=((len(verified)*(lo-EPS)-len(missing)*100)/len(allcov),
                 (len(verified)*(hi+EPS)+len(missing)*100)/len(allcov))
    no_socal=[r for g,r in groups.items() if g!='SoCal_hyperedges' and directions[g]=='1']
    lo_ns,hi_ns=weighted(no_socal)
    report=dict(scope='point',verification='archive aggregate and coverage audit',
                planned=len(allcov),built=len(verified),metrics=sorted(metrics),
                records_per_case=records_per_case,paired_summaries=len(pairs),
                rank_records_reported=m['verified_rank_records'],source_count=source_count,group_count=len(planned),
                absent=[x for x in ('topk_accessibility_cases.csv','cases','rank_records') if not (directory/x).exists()],
                absent_by_group={g:planned[g]-built[g] for g in planned if planned[g]>built[g]},
                full_plan_worst_case=outer_pair(*plan_bounds),
                native_without_socal=outer_pair(lo_ns-EPS,hi_ns+EPS),
                native_without_socal_approx=[float(lo_ns),float(hi_ns)],
                summary=met,all=allrow,native=native,assigned=imposed,subgroups=groups,directions=directions)
    if AVERAGED in metrics:
        average_all,average_native,average_assigned,average_groups=bybaseline[AVERAGED]
        low,high=weighted([row for group,row in average_groups.items()
                           if group!='SoCal_hyperedges' and directions[group]=='1'])
        report['averaged_prefix']=dict(all=average_all,native=average_native,assigned=average_assigned,
                                       subgroups=average_groups,
                                       native_without_socal=outer_pair(low-EPS,high+EPS))
    if (directory/'topk_accessibility_cases.csv').is_file():
        validated_rank_rows(directory,report)
    return report


def validated_rank_rows(directory,report):
    """Check the per-episode method and draw roster before touching certificates."""
    rows=read(directory/'topk_accessibility_cases.csv')
    coverage=read(directory/'topk_accessibility_coverage.csv')
    ready={r['case_id']:r for r in coverage if r['status']=='verified'}
    metrics=report['metrics']
    assert len(rows)==report['rank_records_reported']
    expected={(case,method,j) for case in ready for method in metrics
              for j in range(8 if method=='random' else 1)}
    seen=set()
    budgets={}
    for row in rows:
        case,method,j=row['case_id'],row['metric'],int(row['replicate'])
        key=case,method,j
        assert key in expected and key not in seen, f'unexpected or repeated draw: {key}'
        seen.add(key)
        assert row['scope']=='point' and row['verified_replay']=='1'
        assert all(re.fullmatch(r'[0-9a-f]{64}',row[k]) for k in
                   ('case_sha256','case_metadata_sha256','record_sha256'))
        assert int(row['planned_draws'])==(8 if method=='random' else 1)
        assert all(row[k]==ready[case][k] for k in ('case_sha256','case_metadata_sha256',
                                                    'dataset_group','source_family','native_direction','n'))
        budget=tuple(row[k] for k in ('mandatory_count','optional_count','top_k','driver_count'))
        assert budgets.setdefault(case,budget)==budget, f'varying driver quota for {case}'
    assert seen==expected, 'incomplete per-case method or replicate roster'
    return rows

def full_replay(directory,project,seconds,report):
    sys.path.insert(0,str(project.resolve()))
    from paper_suite.evaluate_topk_accessibility import replay_output
    from reaggregate import verify
    assert not report['absent'],report['absent']
    verify(directory,None,report=report)
    assert replay_output(directory,seconds)==report['rank_records_reported']
    report['verification']='all archived row-level records replayed and reaggregated'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=HERE/'new_topk')
    p.add_argument('--project',type=Path,help='Original project root, for optional full replay')
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--output',type=Path,default=HERE/'topk_audit.json')
    args=p.parse_args()
    report=audit(args.archive)
    if args.project:
        full_replay(args.archive,args.project,args.seconds,report)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(report['verification'],report['built'],report['rank_records_reported'],
          'missing evidence',report['absent'],'worst-case roster',report['full_plan_worst_case'])
