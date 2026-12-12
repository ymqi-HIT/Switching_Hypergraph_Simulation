"""Build and replay two reduced PPP production models at fixed parameters."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import hashlib
import json
import random

from pilot import prepare, solve, model_hash
from jets import search
from pulses import make_case
from replay import arm, count_passes, verify_legacy, Budget
from e16.fixed_amplitude import amplitude_jet

HERE = Path(__file__).resolve().parent
CONDITIONS = ('prime', 'lin28+')
WEIGHTS = ('unit', 'normalized_abs_flux')
VARIANTS = ('buffered', 'nonoxidative')
ARMS = ('chronological', 'average', 'reversed')
BUFFERED = {'h2o[c]', 'h[c]', 'co2[c]'}
CARBON = {'e4p[c]', 'f6p[c]', 'g3p[c]', 'r5p[c]', 'ru5p-D[c]', 's7p[c]', 'xu5p-D[c]'}
NONOX = {'RPE', 'RPI', 'TALA', 'TKT1', 'TKT2'}

def reduced(path):
    universe, _, occurrences, _, _ = prepare(path)
    grid = {}
    for variant in VARIANTS:
        nodes = sorted(set(universe) - BUFFERED if variant == 'buffered' else CARBON)
        for condition in CONDITIONS:
            subset = [r for r in occurrences if r['condition'] == condition]
            times = sorted({(Fraction(r['t_start']),Fraction(r['t_end'])) for r in subset})
            scale = max(abs(Fraction(r['inferred_flux'])) for r in subset)
            if variant == 'nonoxidative':
                subset = [r for r in subset if r['reaction'] in NONOX]
            for weight in WEIGHTS:
                windows = []
                for a,b in times:
                    poly = defaultdict(lambda: [Fraction(0)]*len(nodes))
                    for row in subset:
                        if (Fraction(row['t_start']),Fraction(row['t_end'])) != (a,b):
                            continue
                        tail = tuple(nodes.index(v) for v in row['tail_nodes'] if v in nodes)
                        head = [nodes.index(v) for v in row['head_nodes'] if v in nodes]
                        assert tail and head
                        gain = Fraction(1) if weight == 'unit' else abs(Fraction(row['inferred_flux']))/scale
                        for j in head:
                            poly[tail][j] += gain
                    windows.append((b-a,{tail:tuple(col) for tail,col in poly.items()}))
                horizon = sum(d for d,_ in windows)
                avg = defaultdict(lambda: [Fraction(0)]*len(nodes))
                for d,poly in windows:
                    for tail,col in poly.items():
                        for i,q in enumerate(col):
                            avg[tail][i] += q*d/horizon
                for key,model in [
                    ('chronological',windows),('reversed',windows[::-1]),
                    ('average',[(horizon,{tail:tuple(col) for tail,col in avg.items()})])]:
                    grid[variant,condition,weight,key] = nodes,model
    return grid

def diagnose(windows,nodes,drivers):
    D = [nodes.index(v) for v in drivers]
    # Exact integer-coefficient terminal identity along this input set.
    covector = [0]*len(nodes)
    for name,sign in [('f6p[c]',1),('s7p[c]',1),('e4p[c]',-1),('g3p[c]',-1)]:
        covector[nodes.index(name)] = sign
    active=set(D)
    conserved = all(covector[j]==0 for j in D)
    closures=[]
    for _,model in windows:
        while True:
            nxt=active | {i for tail,col in model.items() if active.issuperset(tail) for i,x in enumerate(col) if x}
            if nxt==active:
                break
            active=nxt
        closures.append([nodes[j] for j in sorted(active)])
        conserved &= all(sum(c*x for c,x in zip(covector,col))==0
                         for tail,col in model.items() if active.issuperset(tail))
    rank,_=count_passes(windows,len(nodes),D)
    return rank,conserved,closures

def run_arms(job):
    key,nodes,windows=job
    variant,condition,weight,model=key
    row=solve(windows,nodes)
    row.update(variant=variant,condition=condition,weight=weight,model=model,scope='point',nodes=nodes)
    row=search((row,windows,len(nodes)))
    print(*key,row['lower'],row['upper'],flush=True)
    return row

def driver_sets(variant):
    common = ['6pgl[c]', 'nadp[c]'] if variant=='buffered' else []
    return {name:sorted(common+[v]) for name,v in [('xu','xu5p-D[c]'),('e4','e4p[c]')]}

def find_transfer(nodes,windows,drivers,upper):
    d=sorted(nodes.index(v) for v in drivers)
    case=make_case(windows,len(nodes),d)
    for seed in range(159,165):
        rng=random.Random(seed)
        w=[[dict(length=str(t/3),amplitudes=[str(Fraction(rng.randrange(2,11),8)) for _ in d])
            for _ in range(3)] for t,_ in windows]
        cert=amplitude_jet(case,w,9,Budget(operations=15000000),64,rank_strategy='row_precision')
        if cert['rank_lower']>=upper:
            assert cert['rank_lower']==upper
            return cert
    return cert

def fixed_witness(model, nodes, drivers, entry):
    from pilot import witness,exact_transports
    d=tuple(sorted(nodes.index(v) for v in drivers))
    cols=witness(model,len(nodes),d,22,2,exact_transports(model,len(nodes)))
    if cols:
        return dict(drivers=d,columns=cols)
    return None

def transfer(grid):
    out=[]
    for v in VARIANTS:
        for condition in CONDITIONS:
            for weight in WEIGHTS:
                for mode,drivers in driver_sets(v).items():
                    for model in ('chronological','average'):
                        nodes,w=grid[v,condition,weight,model]
                        ub,conserved,closure=diagnose(w,nodes,drivers)
                        record=dict(variant=v,condition=condition,weight=weight,set=mode,model=model,drivers=drivers,
                                    n=len(nodes),upper=ub,conserved=conserved,closure=closure,model_hash=model_hash(w,nodes))
                        exact=fixed_witness(w,nodes,drivers,record) if ub==len(nodes) else None
                        if exact:
                            record.update(lower=len(nodes),columns=exact)
                        elif model=='chronological':
                            jet=find_transfer(nodes,w,drivers,ub)
                            record.update(lower=jet['rank_lower'],jet=jet)
                        else:
                            record.update(lower=len(drivers))
                        print('transfer',v,condition,weight,mode,model,record['lower'],ub,conserved,flush=True)
                        out.append(record)
    return out

def verify(grid,data):
    from replay import verify_columns
    from pilot import exact_transports
    assert len(data['arms'])==len(grid)
    assert {(r['variant'],r['condition'],r['weight'],r['model']) for r in data['arms']}==set(grid)
    for r in data['arms']:
        assert r['scope']=='point'
        nodes,windows=grid[r['variant'],r['condition'],r['weight'],r['model']]
        assert r['nodes']==nodes
        if not r['minimum_witnesses'] and 'jet' not in r:
            d=list(range(len(nodes)))
            r=dict(r,minimum_witnesses=[dict(drivers=d,columns=[(len(windows)-1,-1,0,i) for i in d])])
            # All-driver fallback does not assert minimum. Check lower via its separate enumeration.
            from pilot import masks
            from itertools import combinations
            assert r['upper']==len(nodes) and model_hash(windows,nodes)==r['model_sha256']
            mandatory,lb,optional=masks(windows,len(nodes))
            assert lb<=r['lower']<=r['upper']
            if r['lower']>lb:
                for add in combinations(optional,r['lower']-1-len(mandatory)):
                    assert count_passes(windows,len(nodes),tuple(sorted(mandatory+add)))[0]<len(nodes)
        else:
            arm((r,windows,len(nodes),nodes))
    assert len(data['transfer'])==len(VARIANTS)*len(CONDITIONS)*len(WEIGHTS)*4
    assert {(r['variant'],r['condition'],r['weight'],r['set'],r['model']) for r in data['transfer']}=={
        (v,c,w,s,m) for v in VARIANTS for c in CONDITIONS for w in WEIGHTS for s in ('xu','e4') for m in ('chronological','average')}
    for r in data['transfer']:
        nodes,w=grid[r['variant'],r['condition'],r['weight'],r['model']]
        assert r['drivers']==driver_sets(r['variant'])[r['set']]
        d=sorted(nodes.index(v) for v in r['drivers'])
        assert r['model_hash']==model_hash(w,nodes)
        assert (r['upper'],r['conserved'],r['closure'])==diagnose(w,nodes,r['drivers'])
        if 'columns' in r:
            assert list(r['columns']['drivers'])==d and r['lower']==len(nodes)
            verify_columns(w,len(nodes),r['columns'],exact_transports(w,len(nodes)))
        elif 'jet' in r:
            assert r['jet']['rank_lower']==r['lower']
            verify_legacy(make_case(w,len(nodes),d),r['jet'],Budget(operations=25000000))
        else:
            assert r['lower']==len(d)
        assert r['lower']<=r['upper']
    print(f"Verified {len(data['arms'])} model arms, {sum(r['lower']==r['upper'] for r in data['arms'])} exact optima and {len(data['transfer'])} fixed-set tests.")

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dfa',type=Path)
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    grid=reduced(args.dfa)
    raw_hash=hashlib.sha256(args.dfa.read_bytes()).hexdigest()
    path=HERE/'sensitivity_certificates.json'
    if args.replay:
        data=json.loads(path.read_text())
    else:
        with ProcessPoolExecutor(6) as pool:
            arms=list(pool.map(run_arms,[(key,*value) for key,value in grid.items()]))
        data={'raw_sha256':raw_hash,'arms':arms,'transfer':transfer(grid)}
        path.write_text(json.dumps(data,indent=2))
    assert data['raw_sha256']==raw_hash
    verify(grid,json.loads(json.dumps(data)))
