"""Exact references independent of the production endpoint and graph screens."""
import itertools
from fractions import Fraction
import sympy as sp
from .model import validate, require_piecewise_constant

def benchmark(n, family):
    """Independent blocks with genuinely dynamic states as n grows; only the remainder is isolated."""
    if family=="connected_broadcast":
        # A connected, two-layer nonlinear family, not a direct product of
        # small blocks. Independent window/monomial slots produce the vectors
        # e_hub+e_leaf, with optional recurrent occurrences and shared labels.
        seeds=max(2,n//3);hub=seeds;leaves=list(range(hub+1,n))
        cycle=list(dict.fromkeys(tuple(sorted((i,(i+1)%seeds))) for i in range(seeds)))
        tails=cycle+[t for t in itertools.combinations(range(seeds),2) if t not in cycle]+[(i,) for i in range(seeds)]
        slots=[]
        for shift in range(4):
            slots.extend(((i+shift)%4,t) for i,t in enumerate(tails))
        snapshots=[[] for _ in range(4)];used=set(slots[:len(leaves)])
        for leaf,(k,t) in zip(leaves,slots):
            edge=dict(tail=list(t),head=[hub,leaf],gain="1",parameter=f"shared_leaf_{leaf}")
            snapshots[k].append(edge)
            for shift in range(1,4):
                slot=((k+shift)%4,t)
                if slot not in used:
                    snapshots[slot[0]].append(dict(edge));used.add(slot);break
        D=list(range(seeds))
        return validate(dict(n=n,snapshots=snapshots,durations=["1"]*4,drivers=D,
            metadata=dict(source="analytical",family=family,analytic_drivers=D,analytic_dimension=n-1,analytic_minimum=seeds+1,
                          proof="connected source-layer monomial slots; common broadcast hub; independent leaf directions")))
    if family=="chain":
        edges=[dict(tail=[i],head=[i+1],gain="1",parameter=f"c{i}") for i in range(n-1)]
        return validate(dict(n=n,snapshots=[edges],durations=["1"],drivers=[0],
            metadata=dict(source="analytical",family=family,analytic_drivers=[0],analytic_dimension=n,analytic_minimum=1)))
    if family=="shared_hub":
        edges=[];D=[0];groups=(n-1)//3
        for j in range(groups):
            b=1+3*j;D.append(b)
            edges.append(dict(tail=[0,b],head=[b+1,b+2],gain="1",parameter=f"h{j}"))
        D.extend(range(1+3*groups,n))
        return validate(dict(n=n,snapshots=[edges],durations=["1"],drivers=D,
            metadata=dict(source="analytical",family=family,analytic_drivers=D,analytic_dimension=len(D)+groups,
                          analytic_minimum=len(D)+groups)))
    width = 3 if family == "feedback" else 4
    L = {"broadcast":1,"feedback":1,"forward":2,"reverse":2,"resonance":3,"off_resonance":3}[family]
    snapshots = [[] for _ in range(L)]
    drivers = []
    dimension = minimum = 0
    def add(k, tail, head):
        label = f"b{k}_{len(snapshots[k])}"
        snapshots[k].append(dict(tail=tail,head=head,gain="1",parameter=label))
    for start in range(0, n-width+1, width):
        a,b,z = range(start,start+3)
        drivers.append(a)
        if family == "feedback":
            add(0,[a],[b]);add(0,[a,b],[z]);add(0,[z],[z])
            dimension+=3;minimum+=1
            continue
        w=start+3
        if family=="broadcast":
            drivers.append(b);add(0,[a,b],[z,w]);dimension+=3;minimum+=3
        elif family in ("forward","reverse"):
            drivers.append(b)
            f=int(family=="reverse");add(f,[a,b],[z]);add(f,[a,b,z],[w]);add(1-f,[a,b,z],[w])
            dimension+=4-f;minimum+=2+f
        else:
            add(0,[a],[z]);add(1,[a],[b]);add(1,[z],[w]);add(2,[a],[z,w])
            dimension+=4-int(family=="resonance");minimum+=1+int(family=="resonance")
    remainder=list(range(n-n%width,n))
    drivers.extend(remainder);dimension+=len(remainder);minimum+=len(remainder)
    durations=["1"]*L
    if family=="off_resonance":durations[1:]=["11/10","9/10"]
    return validate(dict(n=n,snapshots=snapshots,drivers=drivers,durations=durations,
        metadata=dict(source="analytical",family=family,analytic_dimension=dimension,
                      analytic_drivers=drivers,analytic_minimum=minimum,
                      proof="independent direct-product blocks; see ORACLES.md")))

def analytical_identity(case):
    """Reconstruct analytical family; never trust descriptive metadata as proof."""
    from .model import dynamic_hash, with_drivers
    meta=case.get("metadata",{})
    if meta.get("source")!="analytical":return None
    family=meta.get("family")
    if family=="shared_slice":
        candidates=[shared_slice(case["n"],True),shared_slice(case["n"],False)]
    elif family in {"chain","broadcast","shared_hub","feedback","forward","reverse","resonance","off_resonance","connected_broadcast"}:
        candidates=[benchmark(case["n"],family)]
    else:return None
    for expected in candidates:
        # Node identifiers are irrelevant to the coordinate-wise formula, but order is not.
        actual={k:case[k] for k in ("n","snapshots","durations","drivers")}
        candidate={k:expected[k] for k in actual}
        if dynamic_hash(with_drivers(actual,[]))==dynamic_hash(with_drivers(candidate,[])):
            return expected["metadata"]
    return None


def exact_dimension(case, drivers, budget):
    require_piecewise_constant(case, "oracles.exact_dimension")
    meta=case.get("metadata",{})
    D=set(drivers);n=case["n"]
    if not D or len(D)==n:return len(D)
    if (meta:=analytical_identity(case)) is not None:
        if meta["family"]=="connected_broadcast":
            hub=max(2,n//3)
            active={e['head'][1] for snap in case['snapshots'] for e in snap if set(e['tail'])<=D}
            # The projected e_hub+e_leaf vectors are independent for undriven
            # leaves; a driven leaf contributes only the common undriven hub.
            return len(D)+len(active-D)+int(hub not in D and bool(active&D))
        if meta["family"]=="feedback":
            return len(D)+sum(3-len(D&set(range(a,a+3))) for a in range(0,n-2,3) if a in D)
        if meta["family"] in ("forward","reverse"):
            rank=len(D)
            for a in range(0,n-3,4):
                heads={a+2,a+3}
                if {a,a+1}<=D:
                    rank += len(heads-D) if heads&D or meta["family"]=="forward" else 1
            return rank
        if meta["family"]=="chain":return n-min(D) if D else 0
        if meta["family"]=="shared_hub":
            return len(D)+sum({0,b}<=D and not {b+1,b+2}<=D for b in range(1,n-2,3))
        if meta["family"]=="broadcast":
            # Each completed pair activates a single scalar flux shared by its undriven heads.
            return len(D)+sum({a,a+1}<=D and not {a+2,a+3}<=D for a in range(0,n-3,4))
        if D==set(meta["analytic_drivers"]):return meta["analytic_dimension"]
    edges = [e for snap in case["snapshots"] for e in snap]
    # On the coordinate plane x[V-D]=0 every nonzero drift then stays in D.
    if all(not set(e["tail"]) <= D or set(e["head"]) <= D for e in edges):
        return len(D)
    if any(len(e["tail"])!=1 for s in case["snapshots"] for e in s):return None
    if not D:return 0
    if len(case["snapshots"]) == 1:
        from .independent_linear import quotient_rank
        return quotient_rank(case,D,budget)
    # Only nilpotent window matrices are accepted here. All coefficients stay rational.
    B=sp.eye(n)[:,sorted(D)];S=sp.zeros(n,0)
    for snap,t in zip(case["snapshots"],case["durations"]):
        budget.tick();A=sp.zeros(n)
        for e in snap:
            for i in e["head"]:A[i,e["tail"][0]]+=sp.Rational(e["gain"])
        power=sp.eye(n);transition=sp.zeros(n);blocks=[]
        for j in range(n):
            budget.tick();transition+=power*sp.Rational(t)**j/sp.factorial(j)
            blocks.append(power*B);power=A*power
            if power.is_zero_matrix:break
        if not power.is_zero_matrix:return None
        columns=sp.Matrix.hstack(transition*S,*blocks).columnspace()
        S=sp.Matrix.hstack(*columns) if columns else sp.zeros(n,0)
    return S.cols

def check_interval(lower,upper,truth):
    if truth is not None and not lower<=truth<=upper:
        raise AssertionError(f"independent truth {truth} outside certified interval [{lower},{upper}]")

def enumerate_truth(case,budget,checkpoint):
    require_piecewise_constant(case, "oracles.enumerate_truth")
    n=case["n"];total=2**n
    result={"total_candidates":str(total),"visited":0,"known":0,"m_lower":0,"m_upper":n,
            "complete":False,"fully_labeled":False,"unknown":0,"predicate":"independent_reference_only"}
    if checkpoint:checkpoint(result)
    for size in range(n+1):
        excluded=True
        for D in itertools.combinations(range(n),size):
            budget.tick()
            rank=exact_dimension(case,D,budget)
            result["visited"]+=1
            if rank is None:
                result["unknown"]+=1;excluded=False
            else:
                result["known"]+=1
                if rank==n:
                    result["m_upper"]=min(result["m_upper"],size);excluded=False
            if checkpoint and result["visited"]%32==0:checkpoint(result)
        if excluded and result["m_lower"]==size:result["m_lower"]=size+1
        if checkpoint:checkpoint(result)
    result.update(complete=True,fully_labeled=result["known"]==total)
    return result

def shared_slice(n, symmetric=True):
    """Seven-window recurrence using identical labels and gains on recurring edges."""
    snapshots=[[] for _ in range(7)]
    drivers=[];groups=n//4
    for j in range(groups):
        a,z,c,d=range(4*j,4*j+4);drivers.append(a)
        for k,(u,v,label) in enumerate([(a,z,"a"),(z,c,"g"),(z,d,"b"),(a,z,"a"),
                                        (z,c,"g"),(z,d,"b"),(a,z,"a")]):
            snapshots[k].append(dict(tail=[u],head=[v],parameter=f"{j}_{label}",gain="1"))
    drivers.extend(range(4*groups,n));dur=["1"]*7
    if not symmetric:dur[5]="3/2"
    return validate(dict(n=n,snapshots=snapshots,drivers=drivers,durations=dur,
                         metadata=dict(source="analytical",family="shared_slice",
                             analytic_drivers=drivers,analytic_dimension=n-groups*int(symmetric))))


def static_linear_family(case,budget):
    """Kalman dimension over the rational function field of the declared labels."""
    require_piecewise_constant(case, "oracles.static_linear_family")
    if len(case["snapshots"])!=1 or any(len(e["tail"])!=1 or "gain_polynomial" in e for e in case["snapshots"][0]):
        raise ValueError("static single-tail field required")
    n=case["n"];A=sp.zeros(n);B=sp.eye(n)[:,case["drivers"]]
    labels={}
    for e in case["snapshots"][0]:
        gain=sp.Rational(e["gain"])
        if e.get("free",True):
            gain=sp.Rational(e.get("gain_factor", "1"))*labels.setdefault(e["parameter"],sp.Symbol(e["parameter"]))
        for h in e["head"]:A[h,e["tail"][0]]+=gain
    blocks=[B]
    from .exact_rank import polynomial_rank
    from .model import ResourceLimit
    try:
        for j in range(1,n):
            budget.tick();blocks.append(A*blocks[-1])
        matrix=sp.Matrix.hstack(*blocks)
    except RecursionError as exc:
        raise ResourceLimit('symbolic_Kalman_assembly_recursion_limit') from exc
    rank=polynomial_rank(matrix,budget)
    return {"generic_rank":rank,"generic_full_rank":rank==n,"parameters":len(labels),
            "predicate":"structural_family","reference":"symbolic_static_Kalman"}


def nilpotent_gramian_rank(case, budget):
    """Fixed-time variational Gramian in the linear four-window calibration."""
    require_piecewise_constant(case, "oracles.nilpotent_gramian_rank")
    n = case["n"]
    B = sp.eye(n)[:,case["drivers"]]
    W = sp.zeros(n)
    for edges, duration in zip(case["snapshots"],case["durations"]):
        t = sp.Rational(duration)
        A = sp.zeros(n)
        for edge in edges:
            if len(edge["tail"]) != 1 or "gain_polynomial" in edge:
                raise ValueError("constant linear windows required")
            for h in edge["head"]:
                A[h,edge["tail"][0]] += sp.Rational(edge["gain"])
        power = sp.eye(n)
        E = sp.zeros(n)
        blocks = []
        for j in range(n):
            budget.tick()
            term = power / sp.factorial(j)
            E += term*t**j
            blocks.append(term*B)
            power = A*power
            if power.is_zero_matrix:
                break
        if not power.is_zero_matrix:
            raise ValueError("window drift must be nilpotent")
        W = E*W*E.T
        for i,left in enumerate(blocks):
            for j,right in enumerate(blocks):
                budget.tick()
                W += left*right.T*t**(i+j+1)/(i+j+1)
    return int(W.rank())
