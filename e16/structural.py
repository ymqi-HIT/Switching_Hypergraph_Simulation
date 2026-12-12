"""Structural rank/placement brackets over the DECLARED positive parameter family.
A fixed-point witness is a lower bound for family rank; a family lower bound on
minimum placement uses topology and symbolic incidence, never a point rank.
No completeness claim for finite witness searches.
"""
from .model import Budget,ResourceLimit,with_drivers,dynamic_hash,fixed_dynamics_hash,read_json,require_piecewise_constant
from .algebra import activation,incidence,mandatory,driver_lower,driver_topology_lower
from .analysis import evaluate,optimize
from .oracles import static_linear_family
import itertools
import copy
from .exact_rank import polynomial_rank, declared_column_generators, column_local_rank

def family_rank(matrix,budget=None):
    """Exact rank over the rational function field, split by nonzero support components.
    Shared variables across blocks do not affect block diagonal rank additivity.
    """
    budget=budget or Budget()
    rows={};cols={}
    for (i,j),v in matrix.todok().items():
        budget.tick();rows.setdefault(i,set()).add(j);cols.setdefault(j,set()).add(i)
    unseen=set(rows);rank=0
    while unseen:
        queue=[min(unseen)];R=set();C=set()
        while queue:
            i=queue.pop()
            if i in R:continue
            budget.tick();R.add(i);unseen.discard(i)
            for j in rows[i]-C:
                C.add(j);queue.extend(cols[j]-R)
        block=matrix.extract(sorted(R),sorted(C))
        rank+=polynomial_rank(block,budget);budget.tick()
    return rank

def support_rank_upper(matrix,budget):
    """Maximum matching is an upper bound on symbolic rank, never an exact rank claim."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    entries=list(matrix.todok());budget.tick(len(entries))
    if not entries:return 0
    import numpy as np
    i,j=zip(*entries);a=csr_matrix((np.ones(len(entries),dtype=np.int8),(i,j)),shape=matrix.shape)
    r=int(np.count_nonzero(maximum_bipartite_matching(a,perm_type='column')>=0));budget.tick();return r

def declared_rank(case,D,active,budget,states=None):
    require_piecewise_constant(case, "structural.declared_rank")
    from .algebra import rank_exact
    point,_=incidence(case,D,active,'point',budget,states)
    support=support_rank_upper(point,budget);fixed=rank_exact(point,budget)
    if fixed==support:return fixed
    # All free gains are positive, so this point has the full symbolic support.
    if active and states is None:states=activation(case,D,budget)
    local,groups,nrows=declared_column_generators(case,D,states,budget)
    if local:
        rank=column_local_rank(groups,nrows,budget)
    else:
        matrix,_=incidence(case,D,active,'declared',budget,states)
        rank=family_rank(matrix,budget)
    if not fixed<=rank<=support:raise AssertionError('declared rank outside exact point/support bracket')
    return rank

def generic_rank_upper(case,budget,*,support=False):
    require_piecewise_constant(case, "structural.generic_rank_upper")
    D=case['drivers'];states=activation(case,D,budget)
    if support:
        point,_=incidence(case,D,True,'point',budget,states);r=support_rank_upper(point,budget)
    else:r=declared_rank(case,D,True,budget,states)
    return min(case['n'],len(states[-1]),len(D)+r)

def generic_driver_lower(case,budget,*,support=False):
    require_piecewise_constant(case, "structural.generic_driver_lower")
    base=driver_topology_lower(case,budget);src=mandatory(case)
    if support:
        matrix,_=incidence(case,src,False,'point',budget);rank=support_rank_upper(matrix,budget)
    else:rank=declared_rank(case,src,False,budget)
    return max(base['m_lower'],case['n']-rank)

def is_static_linear(case):
    return len(case["snapshots"])==1 and all(len(e["tail"])==1 and "gain_polynomial" not in e for e in case["snapshots"][0])

def structural_evaluate(case,cfg,budget,checkpoint):
    require_piecewise_constant(case, "structural.structural_evaluate")
    outer=checkpoint
    def checkpoint(r):
        if not 0<=r["rho_generic_lower"]<=r["rho_generic_upper"]<=case["n"]:raise AssertionError("structural rank contradiction")
        r["structural_full_rank_certified"]=r["rho_generic_lower"]==case["n"]
        outer(r)
    result=None
    def point_checkpoint(point):
        nonlocal result
        result={"case_sha256":dynamic_hash(case),"n":case["n"],"drivers":case["drivers"],
                "point":point,"rho_point_lower":point["rho_lower"],"rho_point_upper":point["rho_upper"],
                "rho_generic_lower":point["rho_lower"],"rho_generic_upper":case["n"],"family_upper_proof":"ambient"}
        checkpoint(copy.deepcopy(result))
    try:
        point=evaluate(case,cfg,budget.branch(cfg.get('structural_point_seconds',120)),point_checkpoint)
        point_checkpoint(point)
    except ResourceLimit:
        budget.tick()
        if result is None:raise
    result.update(rho_generic_upper=generic_rank_upper(case,budget,support=True),family_upper_proof='declared_support_activation')
    checkpoint(copy.deepcopy(result))
    if result['rho_generic_lower']<result['rho_generic_upper']:
        result.update(rho_generic_upper=generic_rank_upper(case,budget),family_upper_proof='declared_incidence_activation')
        checkpoint(copy.deepcopy(result))
    if is_static_linear(case):
        rank=static_linear_family(case,budget)["generic_rank"]
        if not result["rho_generic_lower"]<=rank<=result["rho_generic_upper"]:raise AssertionError("structural rank contradiction")
        result.update(rho_generic_lower=rank,rho_generic_upper=rank,family_upper_proof="symbolic_static_Kalman")
    result["structural_full_rank_certified"]=result["rho_generic_lower"]==case["n"]
    checkpoint(copy.deepcopy(result));return result

def structural_optimize(case,cfg,budget,checkpoint,*,point_source=None):
    require_piecewise_constant(case, "structural.structural_optimize")
    n=case["n"]
    outer=checkpoint
    def checkpoint(r):
        if not 0<=r["m_generic_lower"]<=r["m_generic_upper"]<=n:raise AssertionError("structural minimum contradiction")
        r["point_optimality_certified"]=r["m_point_lower"]==r["m_point_upper"]
        r["structural_optimality_certified"]=r["m_generic_lower"]==r["m_generic_upper"]
        outer(r)
    topology=driver_topology_lower(case,budget)['m_lower']
    result=None
    def activation_lower(point):
        return point.get("activation_bound", {}).get("lower", 0)

    def point_checkpoint(point):
        nonlocal result
        result={"case_sha256":dynamic_hash(case),"n":n,"point":point,"m_point_lower":point["m_lower"],"m_point_upper":point["m_upper"],
                "m_generic_lower":max(topology,activation_lower(point)),"m_generic_upper":point["m_upper"],"generic_drivers":point["drivers"],"family_lower_proof":"topology",
                "generic_memberships":[],"family_optimum_proof":"point_witness"}
        checkpoint(copy.deepcopy(result))
    if point_source is not None:
        source_case,point,path=point_source
        from .verification import verify_search
        if fixed_dynamics_hash(source_case)!=fixed_dynamics_hash(case):raise ValueError('point reuse changes fixed dynamics')
        verify_search(source_case,point,budget)
        # Store original proof untouched, with its original model identity.
        result={"case_sha256":dynamic_hash(case),"n":n,"point":point,"point_source_case":path,"m_point_lower":point['m_lower'],"m_point_upper":point['m_upper'],"m_generic_lower":max(topology,activation_lower(point)),"m_generic_upper":point['m_upper'],"generic_drivers":point['drivers'],"family_lower_proof":"topology","generic_memberships":[],"family_optimum_proof":"point_witness"}
        checkpoint(copy.deepcopy(result))
    else:
        try:
            point=optimize(case,cfg,budget.branch(cfg.get('structural_point_seconds',120)),point_checkpoint)
            point_checkpoint(point)
        except ResourceLimit:
            budget.tick()
            if result is None:raise
            point=result['point']
    result.update(m_generic_lower=max(generic_driver_lower(case,budget,support=True),activation_lower(point)),family_lower_proof="declared_support_topology")
    checkpoint(copy.deepcopy(result))
    if result['m_generic_lower']<result['m_generic_upper']:
        result.update(m_generic_lower=max(generic_driver_lower(case,budget),activation_lower(point)),family_lower_proof="declared_incidence_topology")
        checkpoint(copy.deepcopy(result))
    # Complete static-linear family subset search only in the declared affordable range.
    if is_static_linear(case) and n<=cfg.get("structural_enum_max_n",8):
        must=mandatory(case)
        for size in range(result["m_generic_lower"],result["m_generic_upper"]):
            for rest in itertools.combinations(sorted(set(range(n))-must),size-len(must)):
                budget.tick();D=sorted(must|set(rest));rank=static_linear_family(with_drivers(case,D),budget)["generic_rank"]
                result["generic_memberships"].append({"drivers":D,"rank":rank})
                if rank==n:
                    result.update(m_generic_upper=size,generic_drivers=D,family_optimum_proof="symbolic_static_Kalman")
                    checkpoint(copy.deepcopy(result));break
                checkpoint(copy.deepcopy(result))
            else:
                result["m_generic_lower"]=size+1;checkpoint(copy.deepcopy(result));continue
            break
    if result["m_generic_lower"]>result["m_generic_upper"]:raise AssertionError("structural minimum contradiction")
    result["point_optimality_certified"]=point["m_lower"]==point["m_upper"]
    result["structural_optimality_certified"]=result["m_generic_lower"]==result["m_generic_upper"]
    checkpoint(copy.deepcopy(result));return result

def replay(case,record,budget,kind):
    require_piecewise_constant(case, "structural.replay")
    from .verification import verify_evaluation,verify_search
    if record["case_sha256"]!=dynamic_hash(case) or record["n"]!=case["n"]:raise ValueError("family identity mismatch")
    n=case["n"];point=record["point"]
    if kind=="structural_evaluate":
        verify_evaluation(case,point,budget)
        if record["drivers"]!=case["drivers"]:raise ValueError("family driver identity mismatch")
        if (record["rho_point_lower"],record["rho_point_upper"])!=(point["rho_lower"],point["rho_upper"]):raise ValueError("point bracket mismatch")
        proof=record["family_upper_proof"]
        lo=point["rho_lower"];hi=n
        if proof=="declared_incidence_activation":hi=generic_rank_upper(case,budget)
        elif proof=="declared_support_activation":hi=generic_rank_upper(case,budget,support=True)
        elif proof=="symbolic_static_Kalman":lo=hi=static_linear_family(case,budget)["generic_rank"]
        elif proof!="ambient":raise ValueError("unknown structural proof")
        if not point["rho_lower"]<=lo==record["rho_generic_lower"]<=record["rho_generic_upper"]==hi<=n:raise ValueError("family rank proof mismatch")
        if record.get("structural_full_rank_certified") is not (lo==n):raise ValueError("family full-rank label mismatch")
    else:
        original=read_json(record['point_source_case']) if record.get('point_source_case') else case
        if fixed_dynamics_hash(original)!=fixed_dynamics_hash(case):raise ValueError('reused point dynamics differ')
        verify_search(original,point,budget)
        if (record["m_point_lower"],record["m_point_upper"])!=(point["m_lower"],point["m_upper"]):raise ValueError("point placement mismatch")
        proof=record["family_lower_proof"]
        if proof=='declared_incidence_topology':lo=generic_driver_lower(case,budget)
        elif proof=='declared_support_topology':lo=generic_driver_lower(case,budget,support=True)
        elif proof=='topology':lo=driver_topology_lower(case,budget)['m_lower']
        elif proof=='ambient':lo=0
        else:raise ValueError('unknown family lower proof')
        lo=max(lo,point.get("activation_bound", {}).get("lower", 0))
        hi=point["m_upper"];D=point["drivers"]
        known={}
        for item in record["generic_memberships"]:
            key=tuple(item["drivers"])
            if key in known or tuple(sorted(set(key)))!=key or not set(key)<=set(range(n)) or not mandatory(case)<=set(key):raise ValueError("invalid or duplicate family membership")
            rank=static_linear_family(with_drivers(case,key),budget)["generic_rank"]
            if rank!=item["rank"]:raise ValueError("family membership mismatch")
            known[key]=rank
            if rank==n and len(key)<hi:hi=len(key);D=list(key)
        must=mandatory(case)
        for size in range(lo,record["m_generic_lower"]):
            for rest in itertools.combinations(sorted(set(range(n))-must),size-len(must)):
                if known.get(tuple(sorted(must|set(rest))),n)>=n:raise ValueError("missing family exclusion")
        if not 0<=lo<=record["m_generic_lower"]<=hi==record["m_generic_upper"]<=n or D!=record["generic_drivers"]:raise ValueError("family optimum proof mismatch")
        expected_proof="symbolic_static_Kalman" if hi<point["m_upper"] else "point_witness"
        if record.get("family_optimum_proof")!=expected_proof:raise ValueError("family witness type mismatch")
        if record.get("point_optimality_certified") is not (point["m_lower"]==point["m_upper"]):raise ValueError("point optimality label mismatch")
        if record.get("structural_optimality_certified") is not (record["m_generic_lower"]==hi):raise ValueError("structural optimality label mismatch")
    return {"verified":True,"kind":kind,"scope":"point_and_declared_family"}


def exact_static_linear_structural_minimum(case, budget=None):
    """Find a smallest dedicated driver set for independent static pairwise weights.

    First match as many heads as possible using original tails. Add one auxiliary
    tail per source SCC that can claim a head in its component. Augment from each
    auxiliary tail without unmatching any original tail. An auxiliary match
    identifies an originally unmatched head that can serve as its SCC's driver.
    """
    from collections import deque

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

    if len(case["snapshots"]) != 1:
        return None
    edges = case["snapshots"][0]
    if any(
        len(e["tail"]) != 1 or len(e["head"]) != 1
        or not e.get("free", True) or "gain_polynomial" in e
        for e in edges
    ):
        return None
    labels = [e.get("parameter", f"w_0_{i}") for i, e in enumerate(edges)]
    if len(set(labels)) != len(labels):
        return None

    n = case["n"]
    if budget is not None:
        budget.tick(1 + n + len(edges))
    pairs = sorted({(e["tail"][0], e["head"][0]) for e in edges})
    tails = [tail for tail, _ in pairs]
    heads = [head for _, head in pairs]
    adjacency = csr_matrix(([1] * len(pairs), (tails, heads)), shape=(n, n))
    # Columns are heads. This permutation returns one original tail per head.
    head_match = maximum_bipartite_matching(adjacency, perm_type="row").tolist()
    matched_count = sum(tail >= 0 for tail in head_match)

    component_count, component = connected_components(
        adjacency, directed=True, connection="strong"
    )
    members = [[] for _ in range(component_count)]
    incoming = [False] * component_count
    for vertex, label in enumerate(component):
        members[label].append(vertex)
    for tail, head in pairs:
        if component[tail] != component[head]:
            incoming[component[head]] = True
    sources = sorted(members[i] for i in range(component_count) if not incoming[i])

    neighbors = [[] for _ in range(n)]
    for tail, head in pairs:
        neighbors[tail].append(head)
    neighbors.extend(sources)
    for auxiliary in range(n, len(neighbors)):
        queue = deque([auxiliary])
        previous = {auxiliary: None}
        end = None
        while queue and end is None:
            tail = queue.popleft()
            if budget is not None:
                budget.tick(1 + len(neighbors[tail]))
            for head in neighbors[tail]:
                matched_tail = head_match[head]
                if matched_tail < 0:
                    end = (tail, head)
                    break
                if matched_tail not in previous:
                    previous[matched_tail] = (tail, head)
                    queue.append(matched_tail)
        while end is not None:
            tail, head = end
            head_match[head] = tail
            end = previous[tail]

    # Augmenting from an original unmatched tail would increase the original
    # maximum, so searching auxiliary tails suffices to maximize SCC coverage.
    drivers = {head for head, tail in enumerate(head_match) if tail < 0 or tail >= n}
    for source in sources:
        if drivers.isdisjoint(source):
            drivers.add(source[0])
    return dict(
        minimum=len(drivers),
        drivers=sorted(drivers),
        matched_count=matched_count,
        source_sccs=sources,
    )
