"""Recompute TOP-K summaries and comparisons with exact arithmetic."""
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import argparse,csv,json

from audit_topk import AVERAGED, audit, validated_rank_rows

METHOD='thac_forward'
STATIC='union_hyperdegree'
RANDOM='random'

def read(root,name):
    with (root/f'topk_accessibility_{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))

def mean(x):
    x=tuple(x)
    return sum(x,F(0))/len(x)

def rounded_match(saved,real):
    # Stored values are at most four decimals. A last-place tie may round
    # either way after a decimal value passed through binary64.
    assert abs(F(saved)-real)<=F(1,20000),(saved,real)

def verify(archive,output,*,report=None):
    if report is None:
        report=audit(archive)
    raw=validated_rank_rows(archive,report)
    roster=read(archive,'coverage')
    methods=report['metrics']
    references=(STATIC,RANDOM,AVERAGED) if AVERAGED in methods else (STATIC,RANDOM)
    ready={x['case_id']:x for x in roster if x['status']=='verified'}
    sets=defaultdict(dict)
    bounds={}
    for row in raw:
        case,method,j=row['case_id'],row['metric'],int(row['replicate'])
        ds=tuple(json.loads(row['drivers']))
        n=int(row['n'])
        lo,hi=(F(100*int(row[name]),n) for name in ['rho_lower','rho_upper'])
        assert tuple(sorted(set(ds)))==ds and all(type(v) is int and 0<=v<n for v in ds)
        assert len(ds)==int(row['driver_count']) and F(100*len(ds),n)<=lo<=hi<=100
        assert j not in sets[case,method]
        sets[case,method][j]=ds
        old_lo,old_hi=bounds.get((case,ds),(F(0),F(100)))
        bounds[case,ds]=max(old_lo,lo),min(old_hi,hi)
    assert all(lo<=hi for lo,hi in bounds.values())
    assert all(set(sets[c,m])==set(range(8 if m==RANDOM else 1)) for c in ready for m in methods)
    contrasts={}
    for case in ready:
        for left in methods:
            for right in methods:
                a=Counter(sets[case,left].values())
                b=Counter(sets[case,right].values())
                terms=[(F(a[ds],a.total())-F(b[ds],b.total()),bounds[case,ds]) for ds in a.keys()|b.keys()]
                contrasts[case,left,right]=tuple(sum(min(w*l,w*h) if side==0 else max(w*l,w*h) for w,(l,h) in terms)
                                                 for side in range(2))
    def contrast_mean(pop,l,r):
        return tuple(mean(contrasts[c,l,r][i] for c in pop) for i in range(2))
    for row in read(archive,'summary'):
        m=row['metric']
        assert row['scope']=='point' and int(row['planned_cases'])==len(roster) and int(row['verified_cases'])==len(ready)
        for name,test in {
            'mean_rho_lower_pct':lambda l,h:l,'mean_rho_upper_pct':lambda l,h:h,
            'full_rank_rate_pct':lambda l,h:100*(l==100),'possible_full_rank_rate_pct':lambda l,h:100*(h==100),
            'exact_rate_pct':lambda l,h:100*(l==h),
        }.items():
            rounded_match(row[name],mean(mean(test(*bounds[c,ds]) for ds in sets[c,m].values()) for c in ready))
        for ref in references:
            assert int(row[f'paired_vs_{ref}_cases'])==len(ready)
            for field,value in zip(('lower','upper'),contrast_mean(ready,m,ref)):
                rounded_match(row[f'gain_vs_{ref}_{field}_pp'],value)
    strata=defaultdict(list)
    for t in roster:
        case=t['case_id']
        native=t['native_direction']=='1'
        strata['all','all_cases'].append(case)
        strata['dataset',t['dataset_group']].append(case)
        strata['direction','source_direction' if native else 'assigned_direction'].append(case)
        if native:
            strata['source',t['source_family']].append(case)
            strata['source_equal','source_direction'].append(case)
    output_rows=[]
    for row in read(archive,'paired'):
        level,group,ref=(row[k] for k in ('level','group','baseline'))
        roster_subset=strata[level,group]
        pop=[c for c in roster_subset if c in ready]
        assert int(row['planned_cases'])==len(roster_subset) and int(row['paired_cases'])==len(pop)
        vals=[contrasts[c,METHOD,ref] for c in pop]
        counts=Counter('wins' if l>0 else 'losses' if h<0 else 'ties' if l==h==0 else 'unresolved_pairs' for l,h in vals)
        assert all(int(row[k])==counts[k] for k in ('wins','losses','ties','unresolved_pairs'))
        if level=='source_equal':
            sources={ready[c]['source_family'] for c in pop}
            assert int(row['paired_sources'])==len(sources)
            means=[contrast_mean([c for c in pop if ready[c]['source_family']==s],METHOD,ref) for s in sources]
            l,h=(mean(m[i] for m in means) for i in range(2))
        else:
            l,h=contrast_mean(pop,METHOD,ref)
        rounded_match(row['gain_lower_pp'],l)
        rounded_match(row['gain_upper_pp'],h)
        output_rows.append({**row,'exact_lower_fraction':str(l),'exact_upper_fraction':str(h)})
    assert len(output_rows)==report['paired_summaries']
    pop=[c for c in strata['direction','source_direction'] if ready[c]['dataset_group']!='SoCal_hyperedges']
    no_socal=contrast_mean(pop,METHOD,STATIC)
    l,h=contrast_mean(ready,METHOD,STATIC)
    n_planned,n_built=len(roster),len(ready)
    missing=n_planned-n_built
    worst=((l*n_built-missing*100)/n_planned,(h*n_built+missing*100)/n_planned)
    stats={'rows_checked':len(raw),'strategy_summaries':len(methods),'paired_summaries':len(output_rows),
           'common_case_driver_sets':len(bounds),'full_planned_ledger_worst_case':[str(v) for v in worst],
           'native_excluding_SoCal':[str(v) for v in no_socal],
           'native_excluding_SoCal_decimal':[float(v) for v in no_socal]}
    if AVERAGED in methods:
        average_comparison=contrast_mean(ready,METHOD,AVERAGED)
        average_without_socal=contrast_mean(pop,METHOD,AVERAGED)
        stats['ordered_minus_averaged_prefix']=[str(v) for v in average_comparison]
        stats['ordered_minus_averaged_prefix_native_excluding_SoCal']=[str(v) for v in average_without_socal]
    if output is not None:
        with (output/'independent_paired.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)
        (output/'independent_summary.json').write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats),flush=True)
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--output',type=Path,default=Path('.'))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    verify(a.archive,a.output)
