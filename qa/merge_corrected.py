"""Merge independently replayable corrected DFA receipts into the original case roster."""
import argparse,csv,hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def write(path,records):
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def merge(archive,changed,output,project,link_receipts=False):
    sys.path.insert(0,str(project.resolve()))
    from paper_suite.evaluate_topk_accessibility import summarize_paired_by_source,summarize_topk_accessibility
    original=rows(archive/'topk_accessibility_cases.csv')
    corrections=rows(changed/'corrected_cases_rows.csv')
    patch={(r['case_id'],r['metric'],r['replicate']):r for r in corrections}
    updated_ids={r['case_id'] for r in corrections}
    assert len(patch)==len(corrections)==560 and len(updated_ids)==40
    untouched=[]; merged=[]; changed_budget=set(); driver_changes=0
    for old in original:
        k=(old['case_id'],old['metric'],old['replicate'])
        if old['case_id'] in updated_ids:
            new=patch[k]
            assert old['source_family']==new['source_family']=='DFA'
            assert old['case_sha256']!=new['case_sha256']
            for f in ('dataset','dataset_group','source_family','native_direction','scope','n','planned_draws','verified_replay'):
                assert old[f]==new[f],(f,old[f],new[f])
            if old['driver_count']!=new['driver_count']:
                changed_budget.add(old['case_id'])
            driver_changes+=old['drivers']!=new['drivers']
            merged.append(new)
        else:
            untouched.append(old)
            merged.append(old)
    assert len(untouched)==1386 and len(merged)==1946
    coverage=rows(archive/'topk_accessibility_coverage.csv')
    by_case={r['case_id']:r for r in corrections}
    for r in coverage:
        if r['case_id'] in updated_ids:
            for f in ('case_sha256','case_metadata_sha256'):
                r[f]=by_case[r['case_id']][f]
    output.mkdir(parents=True,exist_ok=True)
    summaries={
        'cases':merged,'coverage':coverage,
        'summary':summarize_topk_accessibility(merged,planned_cases=len(coverage),common_metrics=sorted({r['metric'] for r in merged})),
        'paired':summarize_paired_by_source(merged,coverage),
    }
    files={}
    for kind,table in summaries.items():
        name=f'topk_accessibility_{kind}.csv'
        write(output/name,table)
        files[name]=sha(output/name)
    manifest=json.loads((archive/'topk_accessibility_manifest.json').read_text())
    original_sha=sha(archive/'topk_accessibility_manifest.json')
    manifest.update(outputs_sha256=files,correction=dict(
      original_archive_manifest_sha256=original_sha,original_receipts_retained=len(untouched),
      replaced_receipts=len(corrections),corrected_cases=len(updated_ids),original_candidate_seconds=10,
      corrected_candidate_seconds=10,changed_driver_budget_cases=len(changed_budget),
      changed_driver_sets=driver_changes,correction_rule='use DFA table tails and heads without another sign reversal'))
    (output/'topk_accessibility_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if link_receipts:
        for kind,fn in [('cases','case_metadata_sha256'),('rank_records','record_sha256')]:
            directory=output/kind
            directory.mkdir(exist_ok=True)
            unique={r[fn]:r for r in merged}
            for identity,r in unique.items():
                filename=identity+'.json'
                original=(changed/f'corrected_{kind}' if r['case_id'] in updated_ids else archive/kind)/filename
                link=directory/filename
                if not link.exists():
                    os.link(original,link)
    print(json.dumps(manifest['correction'],indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['archive','changed','output','project']:
        p.add_argument(k,type=Path)
    p.add_argument('--link-receipts',action='store_true')
    a=p.parse_args()
    merge(a.archive,a.changed,a.output,a.project,a.link_receipts)
