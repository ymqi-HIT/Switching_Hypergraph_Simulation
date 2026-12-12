"""Exact or certified comparisons of actuator placements under one order change."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations
from math import ceil, comb
from random import Random
from time import monotonic

from e16.algebra import mandatory
from e16.design import reorder
from e16.model import Budget, ResourceLimit, seed_for
from e16.oracles import exact_dimension
from e16.story_networks import average, integrated_terms
from e16.v30_metrics import node_features
from e16.v30_solver import choose_budget, minimum, rank_eval
from e16.v30_verify import min_replay, rank_replay


def relation(row, n):
    if row["lower"] == n:
        return "accessible"
    if row["upper"] < n:
        return "inaccessible"
    return "unresolved"


def rank_difference(a, b):
    return [a["lower"] - b["upper"], a["upper"] - b["lower"]]


def sign(bounds):
    if bounds[0] > 0:
        return "v"
    if bounds[1] < 0:
        return "w"
    if bounds == [0, 0]:
        return "tie"
    return "unresolved"


def first_census(case, evaluate):
    """Enumerate each eligible size through the first proven feasible layer."""
    must = mandatory(case)
    opt = sorted(set(range(case["n"])) - must)
    n = case["n"]
    earlier_unresolved = False
    ledgers = []
    for k in range(len(opt) + 1):
        yes, unknown = [], []
        for add in combinations(opt, k):
            drivers = sorted(must.union(add))
            r = relation(evaluate(drivers), n)
            if r == "accessible":
                yes.append(drivers)
            elif r == "unresolved":
                unknown.append(drivers)
        ledgers.append({"b": len(must) + k, "feasible": yes, "unresolved": unknown,
                        "candidates": comb(len(opt), k)})
        if yes:
            exact_minimum = not earlier_unresolved
            return {"minimum_upper": len(must) + k,
                    "minimum_exact": exact_minimum,
                    "family_complete": exact_minimum and not unknown,
                    "layers": ledgers}
        earlier_unresolved |= bool(unknown)
    raise AssertionError("all coordinates are valid inputs")


def census_comparison(left, right, n):
    """Rank phenotype over complete families, or direct witnesses when some remain unknown."""
    if not (left["minimum_exact"] and right["minimum_exact"]):
        return {"status": "minimum_unresolved"}
    if left["minimum_upper"] != right["minimum_upper"]:
        return {"status": "different_minimum"}
    a, b = (s["layers"][-1] for s in (left, right))
    a_yes, b_yes = (set(map(tuple, r["feasible"])) for r in (a, b))
    a_unknown, b_unknown = (set(map(tuple, r["unresolved"])) for r in (a, b))
    out = dict(status="equal_minimum", b=left["minimum_upper"],
               forward_only_proven=len(a_yes - b_yes - b_unknown),
               reverse_only_proven=len(b_yes - a_yes - a_unknown),
               shared_proven=len(a_yes & b_yes),
               forward_sets=len(a_yes), reverse_sets=len(b_yes),
               both_complete=left["family_complete"] and right["family_complete"])
    def membership(yes, unknown, v):
        a = sum(v in d for d in yes)
        u = sum(v in d for d in unknown)
        return Q(a, len(yes) + len(unknown) - u), Q(a + u, len(yes) + u)

    out["nodes"] = []
    for v in range(n):
        al, au = membership(a_yes, a_unknown, v)
        bl, bu = membership(b_yes, b_unknown, v)
        status = ("up" if bl > au else "down" if bu < al else
                  "equal" if al == au == bl == bu else "unresolved")
        out["nodes"].append(dict(node=v, forward=[str(al), str(au)],
                                 reverse=[str(bl), str(bu)], status=status,
                                 strict_flip=(al == 1 and bu == 0) or (au == 0 and bl == 1)))
    if out["both_complete"]:
        out["family_jaccard"] = str(Q(len(a_yes & b_yes), len(a_yes | b_yes)))
    return out


def quick_budget(case, cfg, seed, b, seconds):
    return choose_budget(case, b, cfg, Budget(seconds=seconds), seed, "point",
                         full_only=True)["best"]


def model_pair(case, cfg, seed, budgets, pairs_per_budget, census_max,
               candidate_seconds, network_seconds, exact_roles=False):
    n = case["n"]
    must = mandatory(case)
    rev = reorder(case, list(reversed(range(len(case["snapshots"])))))
    sta = average(case)
    models = {"forward": case, "reverse": rev, "static": sta}
    if any(integrated_terms(c) != integrated_terms(case) or mandatory(c) != must
           for c in models.values()):
        raise ValueError("time-order comparison changed integrated field or source nodes")
    order_changes = case["snapshots"] != rev["snapshots"] or case["durations"] != rev["durations"]
    rank_records = {m: {} for m in models}
    # Give each model its own metered compute share. A slow forward query or
    # its independent verification no longer consumes the reverse model's share.
    remaining = dict.fromkeys(models, network_seconds)

    def evaluate(mode, drivers):
        key = tuple(sorted(drivers))
        records = rank_records[mode]
        if key not in records:
            c = models[mode]
            started = monotonic()
            try:
                local = Budget(seconds=min(candidate_seconds, max(0, remaining[mode])))
                if not key or len(key) == n:
                    r = len(key)
                elif n <= census_max:
                    try:
                        r = exact_dimension(c, key, local)
                    except ResourceLimit:
                        r = None
                else:
                    r = None
                if r is not None:
                    records[key] = dict(drivers=list(key), lower=r, upper=r, evidence="exact_reference")
                else:
                    q = dict(drivers=list(key), lower=len(key), upper=n, scope="point", proofs=[])
                    try:
                        evaluated = rank_eval(c, key, cfg, local, "point", seed)
                        rank_replay(c, evaluated, Budget(seconds=cfg["verify_seconds"]))
                        q = evaluated
                        kind = "replayed_interval"
                    except ResourceLimit:
                        kind = "direct_input_and_ambient_bound"
                    records[key] = dict(q, evidence=kind)
            finally:
                remaining[mode] -= monotonic() - started
        return records[key]

    transfers, paired_swaps = [], []
    features = node_features(case, Budget())
    reverse_features = node_features(rev, Budget())
    exposure = [{
        "node": f["node"], "source": f["mandatory"], "k_in": f["union_head"],
        "k_out": f["union_tail"],
        "weighted_in": f["head_weighted"], "weighted_out": f["tail_weighted"],
        "in_active_windows": sum(a > 0 for a in f["head_profile"]),
        "out_active_windows": sum(a > 0 for a in f["tail_profile"]),
    } for f in features]
    # Pair equal static degrees before seeing any rank result.
    same_degree = defaultdict(list)
    for f in features:
        if not f["mandatory"]:
            same_degree[f["union_head"], f["union_tail"]].append(f["node"])
    choices = [p for group in same_degree.values() for p in combinations(group, 2)]
    plan_b = sorted({min(n - 1, ceil(Q(s) * n)) for s in budgets})
    free = sorted(set(range(n)) - must)
    for b in plan_b:
        if b < len(must):
            for source, target in (("forward", "reverse"), ("reverse", "forward"),
                                   ("static", "forward")):
                transfers.append(dict(b=b, source=source, target=target,
                                      status="below_mandatory_count"))
        else:
            selected = {}
            for mode, c in models.items():
                try:
                    q = quick_budget(c, cfg, seed_for(seed, "selection", b),
                                     b, min(candidate_seconds * 2, cfg["budget_search_seconds"]))
                    if q["lower"] == n:
                        rank_replay(c, q, Budget(seconds=cfg["verify_seconds"]))
                        rank_records[mode][tuple(q["drivers"])] = dict(q, evidence="replayed_interval")
                    selected[mode] = q["drivers"]
                except ResourceLimit:
                    selected[mode] = None
            for source, target in (("forward", "reverse"), ("reverse", "forward"),
                                   ("static", "forward")):
                d_source, d_target = selected[source], selected[target]
                row = dict(b=b, source=source, target=target, source_drivers=d_source,
                           target_drivers=d_target)
                if d_source is None:
                    row["status"] = "unresolved_source"
                else:
                    src = relation(evaluate(source, d_source), n)
                    dst = relation(evaluate(target, d_source), n) if src == "accessible" else None
                    alt = relation(evaluate(target, d_target), n) if d_target is not None else None
                    row.update(source_status=src, transferred_status=dst, alternate_status=alt)
                    if src != "accessible":
                        row["status"] = "source_not_certified"
                    elif dst == "accessible":
                        row["status"] = "transfers"
                    elif dst == "inaccessible" and alt == "accessible":
                        row["status"] = "placement_only"
                    elif dst == "inaccessible":
                        row["status"] = "failed_target_budget_unresolved"
                    else:
                        row["status"] = "unresolved_target"
                transfers.append(row)
        if b < len(must) + 1 or b > n - 1 or not choices:
            paired_swaps.append({"b": b, "status": "no_degree_matched_comparison"})
            continue
        rng = Random(seed_for(seed, "degree_matched_pairs", b))
        for first, second in rng.sample(choices, min(len(choices), pairs_per_budget)):
            v, w = rng.sample([first, second], 2)
            d = sorted(must | set(rng.sample([u for u in free if u not in (v, w)],
                                             b - 1 - len(must))))
            dl, dr = sorted([*d, v]), sorted([*d, w])
            diff = {m: rank_difference(evaluate(m, dl), evaluate(m, dr)) for m in models}
            lag_range = {}
            for m, fs in (("forward", features), ("reverse", reverse_features)):
                x, y = fs[v]["lag"], fs[w]["lag"]
                lag_range[m] = str(Q(x) - Q(y)) if x is not None and y is not None else None
            winner = {m: sign(z) for m, z in diff.items()}
            paired_swaps.append(dict(b=b, status="evaluated", reference=d, v=v, w=w,
                                     k_in=features[v]["union_head"], k_out=features[v]["union_tail"],
                                     delta_rank=diff, winner=winner, lag_diff=lag_range,
                                     strict_order_reversal={winner["forward"], winner["reverse"]} == {"v", "w"},
                                     static_tie_then_order_preference=winner["static"] == "tie"
                                     and winner["forward"] in {"v", "w"}))
    census = {}
    if n <= census_max:
        for mode, model in models.items():
            census[mode] = first_census(model, lambda d, mode=mode: evaluate(mode, d))
        census["order"] = census_comparison(census["forward"], census["reverse"], n)
    minima = {}
    if exact_roles and not census:
        for mode in ("forward", "reverse"):
            mseed = seed_for(seed, "optimal", mode)
            model = models[mode]
            z = minimum(model, cfg, Budget(seconds=network_seconds), mseed,
                        "point", lambda _: None)
            min_replay(model, z, cfg, Budget(seconds=cfg["verify_seconds"]))
            minima[mode] = z
        # Direct membership bounds test only once minimum sizes agree; these
        # bounds come from existential/exclusion witnesses over the optimal layer.
        a, b = (minima[m] for m in ("forward", "reverse"))
        if a["lower"] == a["upper"] == b["lower"] == b["upper"]:
            from e16.v30_solver import family_with_roles
            from e16.v30_verify import family_replay
            for mode in ("forward", "reverse"):
                optimum = minima[mode]
                fam = family_with_roles(models[mode], optimum, cfg,
                                        Budget(seconds=network_seconds), seed, lambda _: None)
                family_replay(models[mode], fam, optimum, cfg,
                              Budget(seconds=cfg["verify_seconds"]), parent_verified=True)
                minima[mode] = {"minimum": optimum, "family": fam}
    return dict(rank_seconds_used={mode: network_seconds - left for mode, left in remaining.items()},
                order_changes=order_changes, mandatory=sorted(must), transfers=transfers,
                degree_matched_swaps=paired_swaps, degree_profiles=exposure, census=census,
                optimal_role_evidence=minima,
                rank_evidence={m: list(rs.values()) for m, rs in rank_records.items()})
