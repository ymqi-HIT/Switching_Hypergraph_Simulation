"""Fixed-horizon accessibility certificates for the recorded production model."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from sympy import Matrix

ROOT = Path(__file__).resolve().parent
P = 1_000_003

def prepare(path):
    design = json.loads((ROOT / 'design.json').read_text())
    positive, negative = defaultdict(set), defaultdict(set)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    for record in records:
        record['tail_nodes'], record['head_nodes'] = [
            tuple(sorted(json.loads(record[key]))) for key in ('tail_nodes', 'head_nodes')]
        flux = Fraction(record['inferred_flux'])
        assert flux != 0
        support = record['tail_nodes'], record['head_nodes']
        (positive if flux > 0 else negative)[record['reaction']].add(support)
    reversible = sorted(positive.keys() & negative.keys())
    assert reversible and all(positive[r] == {s[::-1] for s in negative[r]} for r in reversible)
    selected = [r for r in records if r['reaction'] in design['reaction_ids']]
    nodes = sorted({v for r in selected for side in ('head_nodes', 'tail_nodes') for v in r[side]})
    conditions = {}
    occurrences = []
    for condition in design['conditions']:
        subset = [r for r in selected if r['condition'] == condition]
        intervals = sorted({(Fraction(r['t_start']), Fraction(r['t_end'])) for r in subset})
        assert len(intervals) == 3 and all(a[1] == b[0] for a,b in zip(intervals, intervals[1:]))
        scale = max(abs(Fraction(r['inferred_flux'])) for r in subset)
        for weight in design['weight_modes']:
            windows = []
            for start, end in intervals:
                polynomial = defaultdict(lambda: [Fraction(0)] * len(nodes))
                for r in subset:
                    if (Fraction(r['t_start']), Fraction(r['t_end'])) != (start, end):
                        continue
                    assert len(set(r['tail_nodes'])) == len(r['tail_nodes']) and r['tail_nodes']
                    tail = tuple(nodes.index(v) for v in r['tail_nodes'])
                    gain = Fraction(1) if weight == 'unit' else abs(Fraction(r['inferred_flux'])) / scale
                    for v in r['head_nodes']:
                        polynomial[tail][nodes.index(v)] += gain
                    if weight == 'unit':
                        occurrences.append(r)
                windows.append((end-start, {k: tuple(v) for k,v in polynomial.items()}))
            total = sum(duration for duration, _ in windows)
            average = defaultdict(lambda: [Fraction(0)] * len(nodes))
            for duration, polynomial in windows:
                for tail, direction in polynomial.items():
                    for i, gain in enumerate(direction):
                        average[tail][i] += gain * duration / total
            conditions[condition, weight] = {
                'chronological': windows, 'reversed': windows[::-1],
                'average': [(total, {t: tuple(v) for t,v in average.items()})]}
    return nodes, conditions, occurrences, len(reversible), len(records)

def reduce(q):
    return (q.numerator * pow(q.denominator, -1, P)) % P

def exact_rank(columns, n):
    return Matrix.hstack(*(Matrix(col) for col in columns)).rank() if columns else 0

def active_columns(windows, n, drivers):
    active = set(drivers)
    columns = []
    for _, polynomial in windows:
        previous = -1
        while previous != len(active):
            previous = len(active)
            for tail, direction in polynomial.items():
                if active.issuperset(tail):
                    active.update(i for i,v in enumerate(direction) if v)
        columns.extend(direction for tail,direction in polynomial.items() if active.issuperset(tail))
    complement = sorted(set(range(n)) - set(drivers))
    # Full activation is necessary. The active incidence only spans the undriven coordinates.
    return len(active) == n and exact_rank([tuple(c[i] for i in complement) for c in columns], len(complement)) == len(complement)

def exact_transports(windows, n):
    """Transport rational directions through later linearizations when nilpotent."""
    suffix = np.eye(n, dtype=np.int64)
    transports = [None] * len(windows)
    for k in reversed(range(len(windows))):
        transports[k] = suffix
        if not k:
            break
        duration, polynomial = windows[k]
        exact = Matrix.zeros(n)
        for tail, gain in polynomial.items():
            if len(tail) == 1:
                exact[:,tail[0]] = Matrix(gain) * duration
        term = exp = Matrix.eye(n)
        for order in range(1,n+1):
            term = term * exact / order
            if term.is_zero_matrix:
                break
            exp = exp + term
        else:
            raise ValueError('Later linearization is not nilpotent')
        suffix = suffix @ np.array([[reduce(v) for v in row] for row in exp.tolist()],dtype=np.int64) % P
    return transports

def add_column(space, vector):
    candidate = vector % P
    for pivot, column in space:
        candidate = (candidate - candidate[pivot] * column) % P
    nz = np.flatnonzero(candidate)
    if not len(nz):
        return False
    pivot = int(nz[0])
    space.append((pivot, candidate * pow(int(candidate[pivot]), -1, P) % P))
    return True

def pull_columns(poly, n, drivers, depth, trial):
    """Inverse flow Taylor columns, with a deterministic constant input."""
    x = np.zeros((depth+1,n),dtype=np.int64)
    W = np.zeros((depth+1,n,n),dtype=np.int64)
    W[0] = np.eye(n,dtype=np.int64)
    for v in drivers:
        x[1,v] = 1+((v+13)*(trial+37)*7919+1123*v*v*(trial+19))%(P-1)
    coefficients = [(tail, np.array([reduce(v) for v in gain],dtype=np.int64)) for tail,gain in poly.items()]
    J = np.zeros_like(W)
    def coefficients_of_product(tail, limit):
        polynomial = np.zeros(limit+1,dtype=np.int64)
        polynomial[0] = 1
        for v in tail:
            polynomial = np.convolve(polynomial,x[:limit+1,v])[:limit+1] % P
        return polynomial
    for order in range(depth):
        dx = np.zeros(n,dtype=np.int64)
        for tail,gain in coefficients:
            dx = (dx+gain*coefficients_of_product(tail,order)[order])%P
            for i,v in enumerate(tail):
                J[order,:,v] = (J[order,:,v]+gain*coefficients_of_product(tail[:i]+tail[i+1:],order)[order])%P
        if order:
            x[order+1] = dx * pow(order+1,-1,P) % P
        variation = -sum(W[j] @ J[order-j] for j in range(order+1))
        W[order+1] = variation % P * pow(order+1,-1,P) % P
        yield W[order+1][:,drivers]

def witness(windows, n, drivers, depth, trials, transports):
    basis = []
    selected = []
    for k,T in enumerate(transports):
        for v in drivers:
            if add_column(basis,T[:,v]):
                selected.append((k,-1,0,v))
    for trial in range(trials):
        for k,(_,poly) in enumerate(windows):
            for order,C in enumerate(pull_columns(poly,n,drivers,depth,trial),1):
                for v,column in zip(drivers, (transports[k] @ C % P).T):
                    if add_column(basis,column):
                        selected.append((k,trial,order,v))
                if len(basis)==n:
                    return selected
    if len(basis)==n:
        return selected

def model_hash(windows, nodes):
    serial = [(str(t), [[k,list(map(str,v))] for k,v in sorted(p.items())]) for t,p in windows]
    return hashlib.sha256(json.dumps([nodes,serial],separators=(',',':')).encode()).hexdigest()

def masks(windows,n):
    ever_produced = {i for _,p in windows for tail,v in p.items() for i,z in enumerate(v) if z and i not in tail}
    mandatory = tuple(sorted(set(range(n))-ever_produced))
    lower = max(1,len(mandatory),n-exact_rank([v for _,p in windows for v in p.values()],n))
    optional = sorted(ever_produced)
    return mandatory, lower, optional

def solve(windows, nodes):
    n = len(nodes)
    mandatory, lower, optional = masks(windows,n)
    transport = exact_transports(windows,n)
    excluded = {}
    feasible = []
    open_sets = []
    for count in range(lower,n+1):
        for added in combinations(optional,count-len(mandatory)):
            drivers = tuple(sorted(mandatory + added))
            if active_columns(windows,n,drivers):
                feasible.append(drivers)
            else:
                excluded[str(count)] = excluded.get(str(count),0)+1
        if feasible:
            lower = count
            for depth,trials in [(10,1),(22,2)]:
                open_sets = []
                verified = []
                for drivers in feasible:
                    columns = witness(windows,n,drivers,depth,trials,transport)
                    if columns:
                        verified.append(dict(drivers=drivers,columns=columns))
                    else:
                        open_sets.append(drivers)
                if not open_sets:
                    break
            return dict(lower=lower,upper=lower if verified else n,minimum_witnesses=verified,
                        open_at_lower=open_sets,excluded=excluded,mandatory=mandatory,
                        model_sha256=model_hash(windows,nodes))
    raise AssertionError('All-driver fallback should pass')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dfa',type=Path)
    args=parser.parse_args()
    nodes, conditions, occurrences, reversible, total = prepare(args.dfa)
    print(f'{total} rows, {reversible} both-sign reactions, {len(nodes)} panel nodes and {len(occurrences)} occurrences',flush=True)
    output=[]
    for (condition,weight),arms in conditions.items():
        for model,windows in arms.items():
            result = solve(windows,nodes)
            print(condition,weight,model,result['lower'],result['upper'],len(result['minimum_witnesses']),len(result['open_at_lower']),flush=True)
            output.append(dict(condition=condition,weight=weight,model=model,**result))
    (ROOT/'certificates.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(args.dfa.read_bytes()).hexdigest(),
        nodes=nodes,results=output),indent=2))

if __name__ == '__main__':
    main()
