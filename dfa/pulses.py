"""Convert the grouped polynomial to the legacy endpoint solver format."""
from e16.model import validate

def make_case(windows,n,drivers):
    snapshots = []
    for k,(_,polynomial) in enumerate(windows):
        edges = [dict(tail=list(tail),head=[i],gain=str(value),parameter=f'{k}_{j}_{i}',free=False)
                 for j,(tail,vector) in enumerate(sorted(polynomial.items())) for i,value in enumerate(vector) if value]
        snapshots.append(edges)
    return validate(dict(n=n,snapshots=snapshots,durations=[str(t) for t,_ in windows],drivers=list(drivers)))

