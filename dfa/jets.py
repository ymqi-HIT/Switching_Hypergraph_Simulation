"""Search for a fixed-duration endpoint minor via the legacy amplitude jet."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import random
import sys

from pilot import ROOT, Fraction, active_columns, masks, prepare
from pulses import make_case
from e16.guided_witness import propose
from e16.model import Budget, ResourceLimit
from e16.fixed_amplitude import amplitude_jet

def search(job):
    row,windows,n = job
    if row['upper']==row['lower']:
        return row
    mandatory,_,optional=masks(windows,n)
    rng=random.Random(16202)
    for count in range(row['lower'],n+1):
        if count==row['lower']:
            candidates=row['open_at_lower']
        else:
            candidates=[tuple(sorted(mandatory+added)) for added in combinations(optional,count-len(mandatory))]
            rng.shuffle(candidates)
        for D in candidates[:240]:
            if count>row['lower'] and not active_columns(windows,n,D):
                continue
            c=make_case(windows,n,D)
            pieces=2
            w=[[dict(length=str(t/pieces),amplitudes=[str(Fraction(rng.randrange(2,11),8)) for _ in D])
                for _ in range(pieces)] for t,_ in windows]
            try:
                probe=propose(c,w,Budget(operations=50000))
            except (ResourceLimit,ValueError,OverflowError):
                continue
            if not probe or probe['proposal_score']<1e-10:
                continue
            try:
                cert=amplitude_jet(c,w,9,Budget(operations=8000000,seconds=6),64,rank_strategy='row_precision')
            except (ResourceLimit,ValueError,OverflowError) as e:
                print(type(e).__name__,str(e)[:100],flush=True)
                continue
            if cert['rank_lower']==n:
                row['upper']=count
                row['jet']=dict(drivers=c['drivers'],certificate=cert)
                print(row['condition'],row['weight'],row['model'],'verified',count,flush=True)
                return row
    return row

if __name__=='__main__':
    source=Path(sys.argv[1])
    nodes,conditions,*_=prepare(source)
    base=json.loads((ROOT/'certificates.json').read_text())
    with ProcessPoolExecutor(6) as pool:
        base['results']=list(pool.map(search,[(r,conditions[r['condition'],r['weight']][r['model']],len(nodes)) for r in base['results']]))
    (ROOT/'jet_certificates.json').write_text(json.dumps(base,indent=2))
