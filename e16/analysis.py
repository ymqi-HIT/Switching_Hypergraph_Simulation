"""Three-state evaluation and exact/budgeted driver search (strictly aligned with v17 Algorithm 1)."""
from __future__ import annotations
import copy
import itertools
import os
import random
from pathlib import Path
from .model import Budget, ResourceLimit, with_drivers, dynamic_hash, write_json, digest,resolve_path,logical_path
from .algebra import screen, driver_lower, mandatory, common_invariants
from .certificates import evaluate_lower


def classify(lower, upper, n):
    if lower > upper:
        raise AssertionError("certified dimension bounds contradict")
    if lower == n:
        return "certified_accessible"
    if upper < n:
        return "certified_inaccessible"
    return "undetermined"


def evaluate(case, config, budget=None, checkpoint=None, *, graph_screen=True, necessary=None, persist=True):
    budget = budget or Budget()
    if necessary is not None and not graph_screen:
        raise ValueError("cached graph bounds require graph screening")
    s = necessary
    if s is None and graph_screen and config.get("screen_mode")=="activation_only":
        from .algebra import activation
        states=activation(case,case["drivers"],budget)
        s={"rho_upper":len(states[-1]),"activation":[sorted(x) for x in states],"scope":"activation_only_necessary_bound"}
    if s is None:
        s = screen(case, budget=budget) if graph_screen else {"rho_upper": case["n"], "scope": "ambient_dimension_only"}
    if not graph_screen:
        upper_proof_kind = "ambient_only"
    elif s.get("scope") == "activation_only_necessary_bound":
        upper_proof_kind = "activation_only"
    else:
        upper_proof_kind = "graph_screen"
    case_id = dynamic_hash(case)
    result = {"case_sha256": case_id, "n": case["n"], "drivers": case["drivers"],
              "rho_lower": len(case["drivers"]), "rho_upper": s["rho_upper"], "necessary": s,
              "upper_proof_kind": upper_proof_kind,
              "certificates": [{"kind": "direct_coordinate_inputs", "rank_lower": len(case["drivers"]),
                                "case_sha256": case_id, "scope": "fixed_duration_dimension_lower_bound"}], "failures": []}

    def save(final=False):
        result["status"] = classify(result["rho_lower"], result["rho_upper"], case["n"])
        if final and persist and os.environ.get("E16_EVIDENCE_ROOT"):
            root = resolve_path(os.environ["E16_EVIDENCE_ROOT"])
            h = case_id
            payload = {k: v for k, v in result.items() if k != "evidence_path"}
            path = root / "evaluations" / (h + "_" + digest(config) + "_" + digest(payload) + ".json")
            result["evidence_path"] = logical_path(path)
            case_path = root / "cases" / (h + ".json")
            if not case_path.exists():
                write_json(case_path, case)
            if not path.exists():
                write_json(path, result)
        if checkpoint:
            checkpoint(copy.deepcopy(result))

    save()

    def certified(r, c):
        result["rho_lower"] = max(result["rho_lower"], r)
        result["certificates"].append(c)
        save()

    lower = evaluate_lower(case, config, budget, certified, target_upper=s["rho_upper"])
    result["rho_lower"] = max(result["rho_lower"], lower["rho_lower"])
    if persist:
        result["certificates"] = lower["certificates"]
    else:
        top=max(lower["certificates"],key=lambda c:(c["rank_lower"],bool(c.get("dimension_exact"))))
        result["certificates"]=[top]
        if config.get('v32_high_order',{}).get('v36_retain_minors') and top['rank_lower']<case['n']:
            seen={tuple(top.get('pivot_rows',[]))}
            for cert in lower['certificates']:
                key=tuple(cert.get('pivot_rows',[]))
                if key and key not in seen and cert['rank_lower']==top['rank_lower']:
                    result['certificates'].append(cert);seen.add(key)
    result["failures"] = lower["failures"]
    for cert in lower["certificates"]:
        if cert.get("dimension_exact"):
            result["rho_upper"] = min(result["rho_upper"], cert["rank_lower"])
    if config.get("invariant_degree", 0) > 0 and result["rho_lower"] < result["rho_upper"]:
        inv = common_invariants(case, case["drivers"], config["invariant_degree"], budget)
        result["invariants"] = inv
        result["rho_upper"] = min(result["rho_upper"], inv["rho_upper"])
    save(final=True)
    return result


def _best_extension(D, priority_order, score, ceiling):
    """Return the first lexicographic maximizer in tie priority order."""
    best_node = best_score = None
    for node in priority_order:
        if node in D:
            continue
        value = score(D | {node})
        if value == ceiling:
            return node
        if best_score is None or value > best_score:
            best_node, best_score = node, value
    if best_node is None:
        raise AssertionError("all-node actuation failed the extension criterion")
    return best_node


def _full_extension(D, priority_order, score, ceiling):
    """Full greedy round: evaluate every eligible node, retaining first tie."""
    candidates=[(score(D | {v}),-j,v) for j,v in enumerate(priority_order) if v not in D]
    if not candidates:raise AssertionError("no extension available")
    return max(candidates)[2]


def _graph_score(bound):
    return len(bound["activation"][-1]), bound["rho_upper"]


def optimize(case, config, budget=None, checkpoint=None, required=()):
    budget = budget or Budget()
    # Optional instrumentation for separate diagnostic runs only. The frozen
    # V23 benchmark config does not enable it.
    from time import perf_counter
    profile=bool(config.get('profile_search',False));profile_started=perf_counter() if profile else None
    stage='initial_bounds';clocks={};screen_time=certificate_time=0.0;last_stage=profile_started
    def stage_change(name):
        nonlocal stage,last_stage
        if profile:
            now=perf_counter();clocks[stage]=clocks.get(stage,0.0)+now-last_stage;last_stage=now
        stage=name
    n = case["n"]
    necessary = mandatory(case) | set(required)
    result = {"n": n, "m_lower": len(necessary), "m_upper": n,
              "drivers": list(range(n)), "best_certificate": {"kind": "all_nodes_directly_actuated"},
              "trivial_upper": True, "initial_bounds": {"mandatory": sorted(mandatory(case))}, "candidate_count": 0,
              "undetermined_candidates": 0, "completed_sizes": [], "unresolved_at_sizes": {},
              "search_task": "minimum_superset_of_required" if required else "minimum_driver_set",
              "required": sorted(required), "candidate_records": []}
    from .algebra import prepare_point_columns
    prepared = None
    screens = {}
    evaluations = {}
    # Only these internal candidate calls already have the filtered graph bound
    # and consume bounds alone. The unfiltered degree-one upper cannot improve it.
    candidate_config = config
    if config.get("invariant_degree") == 1 and not config.get("combined_exclusions",False):
        candidate_config = dict(config, invariant_degree=0)
    result.update(search_exclusion="certified_upper" if config.get("combined_exclusions",False) else "graph_upper", subset_cache_hits=0, subset_evaluations=0,
                  subset_budget=config.get("subset_budget", 500))
    tie_order = list(range(n))
    if config.get("tie_seed") is not None:
        random.Random(config["tie_seed"]).shuffle(tie_order)
    result["subset_deferred_screens"] = 0
    mode=config.get("greedy_scan","full")
    if mode not in ("full","ceiling"):raise ValueError("invalid greedy_scan")
    stage2_tie_break = config.get("stage2_tie_break", "index")
    if stage2_tie_break not in ("index", "multitail_degree", "multitail_unlock"):
        raise ValueError("invalid stage2_tie_break")
    extension=_full_extension if mode=="full" else _best_extension
    result.update(greedy_scan=mode,stage2_tie_break=stage2_tie_break,greedy_screen_count=0,greedy_certificate_count=0,certificate_evaluations=0,subset_certificate_evaluations=0,subset_visited=0)
    in_subset_search=False

    def save():
        result["exact"] = result["m_lower"] == result["m_upper"]
        result["D_suff"] = list(result["drivers"])
        if profile:
            now=perf_counter();by_stage=dict(clocks);by_stage[stage]=by_stage.get(stage,0.0)+now-last_stage
            result['search_profile']={'stage_seconds_through_checkpoint':by_stage,'screen_seconds':screen_time,'certificate_seconds':certificate_time,'elapsed_seconds_through_checkpoint':now-profile_started,'stage':stage,'scope':'diagnostic_profile_not_frozen_E2_timing'}
        if checkpoint:
            checkpoint(copy.deepcopy(result))

    def inspect(D, certify=True, local=None):
        nonlocal screen_time,certificate_time
        work=local or budget
        key = tuple(sorted(D))
        work.tick()
        if key not in screens:
            if profile:
                started=perf_counter()
                try:screens[key]=screen(case,key,work,prepared=prepared)
                finally:screen_time+=perf_counter()-started
            else:screens[key]=screen(case,key,work,prepared=prepared)
            result["candidate_count"] += 1
            if not in_subset_search:result["greedy_screen_count"] += 1
        bound = screens[key]
        if not certify:
            return bound
        if key not in evaluations:
            result["certificate_evaluations"] += 1
            if not in_subset_search:result["greedy_certificate_count"] += 1
            if profile:
                started=perf_counter()
                try:item=evaluate(with_drivers(case,key),candidate_config,work,necessary=bound,persist=False)
                finally:certificate_time+=perf_counter()-started
            else:item=evaluate(with_drivers(case,key),candidate_config,work,necessary=bound,persist=False)
            evaluations[key] = item if item["rho_lower"] == n else {
                "rho_lower": item["rho_lower"], "rho_upper": item["rho_upper"]}
            result["candidate_records"].append({
                "drivers": list(key), "rho_lower": item["rho_lower"],
                "rho_upper": item["rho_upper"], "status": item["status"],
                "evidence_path": item.get("evidence_path"),
                **({"evaluation":item} if config.get("combined_exclusions",False) and item["rho_upper"]<n else {})})
            if item["rho_lower"] == n and len(key) < result["m_upper"]:
                accept(key, item)
        return evaluations[key]

    def accept(D, item):
        if len(D) <= result["m_upper"]:
            result.update(m_upper=len(D), drivers=sorted(D), best_certificate=item,
                          trivial_upper=len(D) == n, incumbent_origin=("one_undriven_positive_flux" if any(c.get("kind")=="one_undriven_positive_flux" for c in item.get("certificates",[])) else "candidate_endpoint_certificate"))
            save()

    save()
    from .algebra import driver_topology_lower
    topo=driver_topology_lower(case,budget)
    result.update(initial_bounds=topo,m_lower=max(topo['m_lower'],len(necessary)));save()
    base = driver_lower(case, budget)
    result.update(initial_bounds=base, m_lower=max(base["m_lower"], len(necessary)))
    save()
    activation_seconds = config.get("activation_seed_seconds", 0)
    if activation_seconds and result["m_lower"] < n:
        from .activation_minimum import activation_bounds
        try:
            activation = activation_bounds(case, budget.branch(activation_seconds),
                                           config.get("activation_seed_operations", 120000),
                                           use_ilp=config.get("activation_use_ilp", True))
        except ResourceLimit:
            budget.tick()
        else:
            result["activation_bound"] = activation
            result["m_lower"] = max(result["m_lower"], activation["lower"])
            save()
    prepared = prepare_point_columns(case,budget)
    if config.get("positive_flux_incumbent",False) and result["m_lower"] < n:
        eligible=sorted(set(range(n))-necessary)
        if eligible:
            key=tuple(v for v in range(n) if v!=eligible[0])
            item=inspect(key,True)
            if item["rho_lower"]!=n:raise AssertionError("positive flux incumbent failed")
            result["incumbent_origin"]="one_undriven_positive_flux"
            save()
    if config.get("positive_flux_incumbent",False) and result["m_lower"] == result["m_upper"]:
        result["search_stop"]="initial_bounds_closed";save();return result
    # Optional enhanced search, separate from the literal algorithm comparison.
    # Each accepted deletion has a regular endpoint certificate (no positive-flux shortcut).
    if config.get('reverse_seed_seconds',0)>0 and result['m_lower']<result['m_upper']:
        stage_change('reverse_seed')
        warm=budget.branch(config['reverse_seed_seconds']);Dwarm=set(range(n));attempts=0
        try:
            for v in reversed(tie_order):
                if v in necessary or len(Dwarm)<=result['m_lower']:continue
                if attempts>=config.get('reverse_seed_attempts',n):break
                attempts+=1;test=Dwarm-{v}
                if inspect(test,False,local=warm)['rho_upper']<n:continue
                if inspect(test,True,local=warm)['rho_lower']==n:Dwarm=test
        except ResourceLimit:
            budget.tick()
        result['reverse_seed_attempts']=attempts;save()
        if result['m_lower']==result['m_upper']:
            result['search_stop']='reverse_seed_bounds_closed';save();return result
    stage_change("greedy_screen")
    D = set(necessary)
    addition_order = []
    while True:
        current = inspect(D, False)
        if current["rho_upper"] == n:
            break
        chosen = extension(D, tie_order, lambda nodes: _graph_score(inspect(nodes, False)), (n, n))
        D.add(chosen)
        addition_order.append(chosen)
    for v in reversed(addition_order):
        if inspect(D - {v}, False)["rho_upper"] == n:
            D.remove(v)
    result["D_cand"] = sorted(D)
    save()
    stage_change("greedy_certificate")
    if stage2_tie_break in ("multitail_degree", "multitail_unlock"):
        multitail_degree = [0] * n
        for snap in case["snapshots"]:
            for e in snap:
                if len(e["tail"]) >= 2:
                    for v in e["tail"]:
                        multitail_degree[v] += 1
        rank_pos = {v: idx for idx, v in enumerate(tie_order)}
        stage2_order = sorted(tie_order, key=lambda v: (-multitail_degree[v], rank_pos[v]))
    else:
        stage2_order = tie_order
    while True:
        item = inspect(D, True)
        if item["rho_lower"] == n:
            accept(D, item)
            break
        chosen = extension(D, stage2_order, lambda nodes: inspect(nodes, True)["rho_lower"], n)
        D.add(chosen)
    result["D_aug"] = sorted(D)
    save()
    in_subset_search=True
    stage_change("subset_search")
    for size in range(result["m_lower"], result["m_upper"]):
        unresolved = 0
        all_excluded = True
        free = sorted(set(range(n)) - necessary)
        if size < len(necessary):
            continue
        for rest in itertools.combinations(free, size - len(necessary)):
            candidate = necessary | set(rest)
            key = tuple(sorted(candidate))
            if key in screens:
                result["subset_cache_hits"] += 1
            elif result["subset_evaluations"] >= result["subset_budget"]:
                result["search_stop"] = "subset_budget"
                save()
                return result
            else:
                result["subset_evaluations"] += 1
            result["subset_visited"] += 1
            s = inspect(candidate, False)
            if s["rho_upper"] < n:
                continue
            if key not in evaluations:result["subset_certificate_evaluations"] += 1
            item = inspect(candidate, True)
            if item["rho_lower"] == n:
                accept(candidate, item)
                return result
            if config.get("combined_exclusions",False) and item["rho_upper"]<n:
                continue
            unresolved += 1
            all_excluded = False
            result["undetermined_candidates"] += 1
            result["unresolved_at_sizes"][str(size)] = unresolved
        result["completed_sizes"].append(size)
        if all_excluded and result["m_lower"] == size:
            result["m_lower"] = size + 1
        save()
    return result


def exhaustive(case, config, budget=None, checkpoint=None):
    """Enumerate ALL 2^n driver sets, with no node-size shortcut."""
    budget = budget or Budget()
    n = case["n"]
    result = {"n": n, "total_candidates": str(2 ** n), "visited": 0, "complete": False,
              "m_lower": 0, "m_upper": n, "best_drivers": list(range(n)), "records": [],
              "exact_dimension_count": 0}
    if checkpoint:
        checkpoint(copy.deepcopy(result))
    from .oracles import exact_dimension, check_interval
    result.update(independent_truth_count=0, exact_hits=0, truth_accessible_minimum=None, smallest_known_full_size=None)
    unknown_below = False
    last_completed_size = -1
    all_small_excluded = True
    for size in range(n + 1):
        all_excluded = True
        unknown_here = False
        for D in itertools.combinations(range(n), size):
            budget.tick()
            item = evaluate(with_drivers(case, D), config, budget)
            truth = exact_dimension(case, D, budget)
            check_interval(item["rho_lower"], item["rho_upper"], truth)
            if truth is not None:
                result["independent_truth_count"] += 1
                result["exact_hits"] += int(item["rho_lower"] == truth == item["rho_upper"])
                if truth == n and result["smallest_known_full_size"] is None:
                    result["smallest_known_full_size"] = size
                    if not unknown_below:
                        result["truth_accessible_minimum"] = size
            else:
                unknown_here = True
            result["visited"] += 1
            result["records"].append({"drivers": list(D), "oracle_dimension": truth, "rho_lower": item["rho_lower"],
                                      "rho_upper": item["rho_upper"], "status": item["status"],
                                      "evidence_path": item.get("evidence_path")})
            if item["rho_lower"] == item["rho_upper"]:
                result["exact_dimension_count"] += 1
            if item["rho_upper"] == n:
                all_excluded = False
            if item["rho_lower"] == n and size < result["m_upper"]:
                result["m_upper"] = size
                result["best_drivers"] = list(D)
            if checkpoint and result["visited"] % 16 == 0:
                checkpoint(copy.deepcopy(result))
        unknown_below |= unknown_here
        last_completed_size = size
        if all_small_excluded and all_excluded:
            result["m_lower"] = size + 1
        else:
            all_small_excluded = False
        if checkpoint:
            checkpoint(copy.deepcopy(result))
    result["complete"] = True
    result["last_completed_size"] = last_completed_size
    result["exact_optimum"] = result["m_lower"] == result["m_upper"]
    if result["independent_truth_count"] == 2 ** n:
        check_interval(result["m_lower"], result["m_upper"], result["truth_accessible_minimum"])
    return result


def optimize_allowed(case, config, allowed, budget=None, checkpoint=None, required=()):
    """Complete lazy search with unavailable actuators, never assuming a feasible upper."""
    budget = budget or Budget()
    allowed = set(allowed)
    required = set(required)
    n = case["n"]
    base = driver_lower(case, budget)
    must = set(base["mandatory"]) | required
    out = {"n": n, "allowed": sorted(allowed), "required": sorted(required), "m_lower": max(base["m_lower"], len(must)),
           "m_upper": None, "drivers": None, "complete": False, "records": [], "exact": False,
           "status": "feasibility_unresolved"}

    def save():
        out["exact"] = out["m_upper"] is not None and out["m_lower"] == out["m_upper"]
        if checkpoint:
            checkpoint(copy.deepcopy(out))

    if not must <= allowed:
        out.update(complete=True, status="certified_infeasible_available_actuators",
                   obstruction="mandatory_or_required_actuator_unavailable")
        save()
        return out
    save()
    if out["m_lower"]>len(allowed):
        out.update(complete=True,status="certified_infeasible_available_actuators",obstruction="driver_lower_exceeds_available")
        save();return out
    cache={}
    limit=config.get("restricted_subset_budget",float("inf"))
    def inspect(D):
        key=tuple(sorted(D))
        if key not in cache:
            if len(cache)>=limit:return None
            item=evaluate(with_drivers(case,key),config,budget)
            cache[key]=item
            out["records"].append({"drivers":list(key),"rho_lower":item["rho_lower"],"rho_upper":item["rho_upper"],"evidence_path":item.get("evidence_path")})
        return cache[key]
    def incumbent(D,item):
        out.update(m_upper=len(D),drivers=sorted(D),status="certified_feasible_upper",best_certificate=item)
        save()
    # Monotonicity: a negative upper bound on all allowed actuators excludes every subset.
    maximal=evaluate(with_drivers(case,allowed),config,budget)
    out["maximal_allowed_evaluation"]=maximal
    if maximal["rho_upper"]<n:
        out.update(complete=True,status="certified_infeasible_available_actuators",obstruction="maximal_allowed_upper")
        save();return out
    if maximal["rho_lower"]==n:
        incumbent(allowed,maximal)
        D=set(allowed)
        # Cheap incumbent tightening; never use unsuccessful deletions as lower-bound proof.
        for v in sorted(allowed-must,reverse=True):
            if len(D)<=out["m_lower"]:break
            item=inspect(D-{v})
            if item is None:break
            if item["rho_lower"]==n:
                D.remove(v);incumbent(D,item)
        if out["m_lower"]==out["m_upper"]:
            out["complete"]=True;save();return out
    all_preceding_excluded=True
    for size in range(out["m_lower"],out["m_upper"] if out["m_upper"] is not None else len(allowed)+1):
        all_excluded=True
        for rest in itertools.combinations(sorted(allowed-must),size-len(must)):
            budget.tick();D=must|set(rest)
            item=maximal if D==allowed else inspect(D)
            if item is None:
                out["search_stop"]="restricted_subset_budget";save();return out
            if item["rho_upper"]==n:all_excluded=False
            if item["rho_lower"]==n:
                incumbent(D,item)
                if all_preceding_excluded:out["m_lower"]=size
                save();return out
            # When maximal is not in the ordinary cache, retain its evidence for exclusion replay.
            if D==allowed and not any(r["drivers"]==sorted(D) for r in out["records"]):
                out["records"].append({"drivers":sorted(D),"rho_lower":item["rho_lower"],"rho_upper":item["rho_upper"],"evidence_path":item.get("evidence_path")})
            save()
        if all_preceding_excluded and all_excluded:out["m_lower"]=size+1
        else:all_preceding_excluded=False
        save()
    out["complete"] = True
    out["status"] = "certified_feasible_upper" if out["m_upper"] is not None else ("certified_infeasible_available_actuators" if all_preceding_excluded else "feasibility_unresolved")
    save()
    return out


def graph_search(case, budget=None):
    budget = budget or Budget()
    n = case["n"]
    from .algebra import prepare_point_columns
    prepared=prepare_point_columns(case,budget)
    D = mandatory(case)
    order = []
    while True:
        s = screen(case, D, budget, prepared=prepared)
        if s["rho_upper"] == n:
            break
        chosen = _best_extension(D, range(n),
                                 lambda nodes: _graph_score(screen(case, nodes, budget, prepared=prepared)),
                                 (n, n))
        D.add(chosen)
        order.append(chosen)
    for v in reversed(order):
        if screen(case, D - {v}, budget, prepared=prepared)["rho_upper"] == n:
            D.remove(v)
    return {"n": n, "D_cand": sorted(D), "necessary_candidate_count": len(D),
            "certified_feasible": False, "m_upper": None, "status": "necessary_conditions_passed",
            "predicate": "inclusion_minimal_necessary_candidate"}


def optimal_family(case, config, optimum, budget=None, checkpoint=None):
    import math
    budget = budget or Budget()
    n = case["n"]
    if not optimum.get("exact", False):
        return {"status": "minimum_not_certified", "optimal_driver_probabilities": None}
    m = optimum["m_upper"]
    must = mandatory(case)
    free = set(range(n)) - must
    out = {"n": n, "m_star": m, "total_eligible_candidates": str(math.comb(len(free), m - len(must))),
           "visited": 0, "family_evidence": {}, "certified_optimal_sets": [], "undetermined": 0, "complete": False,
           "optimal_driver_probabilities": None}
    for rest in itertools.combinations(sorted(free), m - len(must)):
        budget.tick()
        D = must | set(rest)
        ev = evaluate(with_drivers(case, D), config, budget)
        out["visited"] += 1
        out["family_evidence"][",".join(map(str, sorted(D)))] = ev.get("evidence_path")
        if ev["rho_lower"] == n:
            out["certified_optimal_sets"].append(sorted(D))
        elif ev["rho_upper"] == n:
            out["undetermined"] += 1
        if checkpoint:
            checkpoint(copy.deepcopy(out))
    out["complete"] = True
    if out["undetermined"] == 0:
        sets = out["certified_optimal_sets"]
        if not sets:
            raise AssertionError("certified minimum has no accessible set")
        out["optimal_driver_probabilities"] = [sum(v in D for D in sets) / len(sets) for v in range(n)]
        out["essential_nodes"] = sorted(set.intersection(*(set(D) for D in sets)))
        out["possible_nodes"] = sorted(set.union(*(set(D) for D in sets)))
    if checkpoint:
        checkpoint(copy.deepcopy(out))
    return out
