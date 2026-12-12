"""Certify changes in optimal driver identity on paired switching networks.

Upgraded for PNAS revision:
- Default exact-enumerable sizes [6, 8], repeats=30, and scope="generic_fixed"
  (aligned with Fig. 4A-B and Fig. 5A-B) to maximize certified resolution.
- Parallel ProcessPoolExecutor execution (--workers) with BLAS pinned to 1 thread.
- Per-network incremental checkpointing (--resume) for interruption recovery and
  fast repeat expansion without recomputing completed networks.
- Exports certified optional-node shift intervals (explicitly tracking
  membership_unresolved) in switching_stats_summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from fractions import Fraction as Q
from math import isfinite
import os
from pathlib import Path

from scipy.stats import rankdata

from e16.algebra import mandatory
from e16.data import file_sha
from e16.design import reorder
from e16.model import Budget, ResourceLimit, dynamic_hash, identity_metadata, read_json, seed_for, write_json
from e16.story_networks import average
from e16.v30_metrics import node_features
from e16.v30_report import interval_summary, write_csv
from e16.v30_solver import family, family_with_roles, minimum
from e16.v30_verify import family_replay, min_replay
from e16.v34_statistics import family_bounds, objective_interval
from paper_suite.order_features import OrderFeatures
from paper_suite.revision_design import SYNTHETIC_PROFILES, synthetic_cases

MODES = ("forward", "reverse", "static")


def verified_membership(case, cfg, seed, scope, solve_seconds, family_seconds, verify_seconds,
                        *, census_only=False):
    """Only independently replayed results supply optimum or membership labels."""
    n = case["n"]
    must = mandatory(case)
    default = [[int(v in must), 1] for v in range(n)]
    evidence = {"minimum_status": "not_computed", "family_status": "not_applicable"}
    try:
        result = minimum(case, cfg, Budget(seconds=solve_seconds), seed, scope, lambda _: None)
        evidence["minimum"] = result
        min_replay(case, result, cfg, Budget(seconds=verify_seconds))
    except ResourceLimit as exc:
        evidence.update(minimum_status="resource_unresolved", minimum_error=str(exc))
        return evidence, None, default
    except ValueError as exc:
        evidence.update(minimum_status="verification_error", minimum_error=str(exc))
        return evidence, None, default
    evidence["minimum_status"] = "verified"
    lo, hi = result["lower"], result["upper"]
    if lo != hi:
        evidence["family_status"] = "minimum_unresolved"
        return evidence, None, default
    if family_seconds == 0:
        evidence["family_status"] = "skipped"
        return evidence, lo, default

    if census_only:
        family_cfg = cfg
        family_solver = family
    else:
        family_cfg = dict(cfg, family_census_seconds=min(
            cfg.get("family_census_seconds", 30), family_seconds / 2,
        ))
        family_solver = family_with_roles
    evidence["family_status"] = "unresolved"
    try:
        candidate = family_solver(case, result, family_cfg, Budget(seconds=family_seconds), seed, lambda _: None)
        evidence["family"] = candidate
        family_replay(case, candidate, result, family_cfg, Budget(seconds=verify_seconds), parent_verified=True)
        evidence["family_status"] = "complete" if candidate["complete"] else "partial_verified"
    except ResourceLimit as exc:
        evidence.update(family_status="resource_unresolved", family_error=str(exc))
        candidate = None
    except ValueError as exc:
        evidence.update(family_status="verification_error", family_error=str(exc))
        candidate = None
    bounds = family_bounds(n, candidate, (lo, hi), default, result["best"]["drivers"], hi)
    return evidence, lo, bounds


def equal_minimum_status(minima):
    known = set(m for m in minima if m is not None)
    if len(known) > 1:
        return "different_minimum"
    return "equal_minimum" if None not in minima else "minimum_unresolved"


def membership_change(forward, reverse):
    fl, fu = map(Q, forward)
    rl, ru = map(Q, reverse)
    lower, upper = rl - fu, ru - fl
    status = ("up" if lower > 0 else "down" if upper < 0
              else "equal" if lower == upper == 0 else "membership_unresolved")
    return dict(change=status, change_lower=str(lower), change_upper=str(upper),
                strict_flip=(fl == 1 and ru == 0) or (fu == 0 and rl == 1))


def family_comparison(forward, reverse, n):
    """Count optimal sets whose failure under the other order has evidence."""
    def states(record):
        if record["family_status"] not in ("complete", "partial_verified"):
            return set(), set(), False
        family_rec = record["family"]
        yes = {tuple(d) for d in family_rec["yes"]}
        no = {tuple(r["drivers"]) for r in family_rec["records"] if r["upper"] < n}
        return yes, no, family_rec["complete"]

    f_yes, f_no, f_complete = states(forward)
    r_yes, r_no, r_complete = states(reverse)
    result = dict(
        forward_only_proved=len(f_yes - r_yes if r_complete else f_yes & r_no),
        reverse_only_proved=len(r_yes - f_yes if f_complete else r_yes & f_no),
    )
    if f_complete and r_complete:
        result["optimal_family_jaccard"] = str(Q(len(f_yes & r_yes), len(f_yes | r_yes)))
    return result


def centered_weights(values, nodes, n):
    """Signed association contrast, with zero weight on ineligible nodes."""
    weights = [Q(0)] * n
    if values:
        mean = sum(values, Q(0)) / len(values)
        scale = sum(abs(x - mean) for x in values)
        if scale:
            for v, x in zip(nodes, values):
                weights[v] = (x - mean) / scale
    return weights


def network_effects(features, thac, bounds, m, pairs_equal, static_equal):
    n = len(features)
    nodes = [v for v, f in enumerate(features) if not f["mandatory"]]
    out = {}
    if not pairs_equal or not nodes:
        return out

    timed = [v for v in nodes if features[v]["tail_center"] is not None]
    time_w = centered_weights([Q(features[v]["tail_center"]) for v in timed], timed, n)
    if any(time_w):
        for mode in ("forward", "reverse"):
            out[f"time_{mode}"] = objective_interval(time_w, bounds[mode], m, m)
        fl, fu = out["time_forward"]
        rl, ru = out["time_reverse"]
        out["time_reverse_minus_forward"] = (rl - fu, ru - fl)
        if static_equal:
            out["time_static_matched"] = objective_interval(time_w, bounds["static"], m, m)

    if all(v in thac for v in nodes):
        for mode in ("forward", "reverse"):
            measurements = {
                "union_out": [features[v]["union_tail"] for v in nodes],
                "thac": [Q(thac[v][f"thac_{mode}"]) for v in nodes],
            }
            weights = {
                name: centered_weights([Q(str(x)) for x in rankdata(values)], nodes, n)
                for name, values in measurements.items()
            }
            for name, w in weights.items():
                out[f"{name}_{mode}"] = objective_interval(w, bounds[mode], m, m)
            diff = [a - b for a, b in zip(weights["thac"], weights["union_out"])]
            out[f"thac_minus_union_out_{mode}"] = objective_interval(diff, bounds[mode], m, m)
    return out


TEMPORAL_CONTRASTS = ("time_forward", "time_reverse", "time_reverse_minus_forward", "time_static_matched")
DESCRIPTOR_CONTRASTS = tuple(
    f"{name}_{mode}" for mode in ("forward", "reverse")
    for name in ("union_out", "thac", "thac_minus_union_out")
)


def summarize_effects(networks, effects, names, seed):
    """Network-equal endpoints with conservative treatment of missing pairs."""
    rows = []
    strata = sorted({(r["family"], r["n"]) for r in networks})
    for fam, n in strata:
        roster = [r for r in networks if (r["family"], r["n"]) == (fam, n)]
        for name in names:
            field = "static_match_status" if name == "time_static_matched" else "pair_status"
            possible = [r for r in roster if r[field] != "different_minimum"]
            observed = [(r, effects[r["network"]][name]) for r in possible if name in effects[r["network"]]]
            verified = [dict(base=r["network"], cluster=r["network"], n=n, lower=str(x), upper=str(y))
                        for r, (x, y) in observed]
            info = interval_summary(verified, seed_for(seed, fam, n, name), draws=1000) or {}
            miss = len(possible) - len(observed)
            total = len(possible)
            rows.append(dict(
                family=fam, n=n, contrast=name, planned=len(roster),
                equal_minimum=sum(r[field] == "equal_minimum" for r in roster),
                different_minimum=len(roster) - total,
                minimum_unresolved=sum(r[field] == "minimum_unresolved" for r in roster),
                analyzed=len(observed), possibly_eligible=total,
                observed_lower=info.get("lower"), observed_upper=info.get("upper"),
                possible_pool_lower=str((sum((b[0] for _, b in observed), Q(0)) - miss) / total) if total else None,
                possible_pool_upper=str((sum((b[1] for _, b in observed), Q(0)) + miss) / total) if total else None,
                covered_network_bootstrap_lower=info.get("bootstrap_lower"),
                covered_network_bootstrap_upper=info.get("bootstrap_upper"),
            ))
    return rows


def _process_one_network(args):
    """Worker entrypoint for evaluating one network pair + writing its checkpoint."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    meta, out_dir_str, plan_hash, cfg, scope, solve_seconds, family_seconds, verify_seconds, thac_seconds, thac_draws = args
    out_dir = Path(out_dir_str)
    key, n = meta["key"], meta["n"]
    net = dict(network=key, n=n, family=meta["family"], seed=meta["seed"],
               pair_status="minimum_unresolved", static_match_status="minimum_unresolved",
               descriptor_status="not_computed")
    if "models" not in meta:
        net.update(case_status="construction_unresolved", optional_nodes=None)
        cp = dict(key=key, scope=scope, case_hashes=None, net=net, nodes=[], effects={}, evidence_sha256=None)
        write_json(out_dir / "checkpoints" / f"{key}.json", cp)
        return cp

    net["case_status"] = "built"
    models = {mode: read_json(out_dir / "cases" / f"{key}__{mode}.json") for mode in MODES}
    features = node_features(models["forward"], Budget())
    evidence, m, bounds = {}, {}, {}
    for mode in MODES:
        case = models[mode]
        evidence[mode], m[mode], bounds[mode] = verified_membership(
            case, cfg, meta["seed"], scope, solve_seconds, family_seconds, verify_seconds,
        )
        net[f"{mode}_minimum_status"] = evidence[mode]["minimum_status"]
        net[f"{mode}_family_status"] = evidence[mode]["family_status"]
        if evidence[mode]["minimum_status"] == "verified":
            for k in ("lower", "upper"):
                net[f"{mode}_{k}"] = evidence[mode]["minimum"][k]
    net["pair_status"] = equal_minimum_status([m["forward"], m["reverse"]])
    net["static_match_status"] = equal_minimum_status(list(m.values()))
    descriptors = {}
    try:
        metric = OrderFeatures(models["forward"], meta["seed"], thac_seconds, permutation_samples=1)
        descriptors = {r["node"]: r for r in metric.node_thac(thac_draws)}
        net["descriptor_status"] = "computed" if descriptors else "no_optional_nodes"
    except ResourceLimit:
        net["descriptor_status"] = "resource_unresolved"

    ev_path = out_dir / "evidence" / f"{key}.json"
    write_json(ev_path, dict(plan_sha256=plan_hash, case_hashes=meta["models"], results=evidence))
    ev_sha = file_sha(ev_path)

    paired = net["pair_status"] == "equal_minimum"
    if paired:
        net.update(family_comparison(evidence["forward"], evidence["reverse"], n))
    statuses = Counter()
    node_rows = []
    for v, feat in enumerate(features):
        row = dict(network=key, n=n, family=meta["family"], node=v, mandatory=feat["mandatory"],
                   union_in=feat["union_head"], union_out=feat["union_tail"],
                   head_exposure=feat["head_weighted"], tail_exposure=feat["tail_weighted"],
                   t_tail_forward=feat["tail_center"], t_head_forward=feat["head_center"],
                   pair_status=net["pair_status"], **{k: val for k, val in descriptors.get(v, {}).items() if k != "node"})
        for mode in MODES:
            row[f"p_{mode}_lower"], row[f"p_{mode}_upper"] = map(str, bounds[mode][v])
        if paired and not feat["mandatory"]:
            row.update(membership_change(bounds["forward"][v], bounds["reverse"][v]))
            statuses[row["change"]] += 1
            statuses["strict_flip"] += row["strict_flip"]
        node_rows.append(row)
    net["optional_nodes"] = sum(not f["mandatory"] for f in features)
    for status in ("up", "down", "equal", "membership_unresolved", "strict_flip"):
        net[status] = statuses[status] if paired else None
    eff = network_effects(features, descriptors, bounds, m["forward"], paired,
                          net["static_match_status"] == "equal_minimum")
    fl, fu = eff.get("time_forward", (0, 0))
    rl, ru = eff.get("time_reverse", (0, 0))
    if "time_forward" in eff:
        net["early_forward_late_reverse"] = fu < 0 and rl > 0
        net["late_forward_early_reverse"] = fl > 0 and ru < 0
    for name, (lower, upper) in eff.items():
        net[f"{name}_lower"], net[f"{name}_upper"] = str(lower), str(upper)

    eff_serial = {k: [str(v[0]), str(v[1])] for k, v in eff.items()}
    cp = dict(key=key, scope=scope, case_hashes=meta["models"], net=net,
              nodes=node_rows, effects=eff_serial, evidence_sha256=ev_sha)
    write_json(out_dir / "checkpoints" / f"{key}.json", cp)
    return cp


def _load_checkpoint(out_dir: Path, meta: dict, scope: str):
    cp_path = out_dir / "checkpoints" / f"{meta['key']}.json"
    if not cp_path.is_file():
        return None
    try:
        cp = read_json(cp_path)
    except Exception:
        return None
    if cp.get("scope") != scope or cp.get("case_hashes") != meta.get("models"):
        return None
    return cp


def run_switching_statistics(
    sizes=(6, 8), repeats=30, thac_draws=16, solve_seconds=90.0,
    seed_root=None, cfg_path=Path("configs/v37_formal.json"), out_dir=Path("out_switching_stats"),
    *, family_seconds=90.0, verify_seconds=60.0, thac_seconds=30.0,
    scope="generic_fixed", cohort="confirmation", profiles=SYNTHETIC_PROFILES,
    workers=1, resume=False,
):
    sizes, profiles = tuple(sizes), tuple(profiles)
    if (not sizes or any(type(n) is not int or n < 4 for n in sizes) or len(set(sizes)) != len(sizes)
            or not profiles
            or len(set(profiles)) != len(profiles) or not set(profiles) <= set(SYNTHETIC_PROFILES)
            or type(repeats) is not int or repeats < 1 or type(thac_draws) is not int or thac_draws < 1
            or type(workers) is not int or workers < 1
            or any(not isfinite(x) or x <= 0 for x in (solve_seconds, family_seconds, verify_seconds, thac_seconds))):
        raise ValueError("invalid statistics design, workers, or resource limits")
    if scope not in ("point", "generic_fixed", "generic") or cohort not in ("discovery", "confirmation"):
        raise ValueError("invalid scope or cohort")
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not resume:
        raise ValueError("statistics output directory must be empty (pass --resume to reuse checkpoints)")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = read_json(cfg_path)
    cfg = dict(cfg, seed=cfg["seed"] if seed_root is None else seed_root)
    roster = []
    for item in synthetic_cases(cfg, cohort, sizes, repeats, profiles=profiles):
        case = item["case"]
        meta = {k: v for k, v in item.items() if k != "case"}
        if case is not None:
            models = dict(forward=case, reverse=reorder(case, list(reversed(range(len(case["snapshots"]))))),
                          static=average(case))
            meta["models"] = {}
            for mode, model in models.items():
                path = out_dir / "cases" / f"{item['key']}__{mode}.json"
                write_json(path, model)
                meta["models"][mode] = {"case_sha256": dynamic_hash(model), "file_sha256": file_sha(path)}
        roster.append(meta)

    sources = (Path(__file__), Path(__file__).with_name("order_features.py"),
               Path(__file__).with_name("temporal_metrics.py"), Path(__file__).with_name("revision_design.py"))
    runtime = identity_metadata()
    runtime["workers"] = workers
    plan = dict(schema="optimal_driver_identity_v1", scope=scope, cohort=cohort, config=cfg,
                roster=roster, solve_seconds=solve_seconds, family_seconds=family_seconds,
                verify_seconds_per_stage=verify_seconds, thac_seconds=thac_seconds, thac_draws=thac_draws,
                runtime=runtime, script_sha256={p.name: file_sha(p) for p in sources})
    write_json(out_dir / "plan.json", plan)
    plan_hash = file_sha(out_dir / "plan.json")

    results_by_key = {}
    pending_args = []
    reused = 0
    for meta in roster:
        cp = _load_checkpoint(out_dir, meta, scope) if resume else None
        if cp is not None:
            results_by_key[meta["key"]] = cp
            reused += 1
        else:
            pending_args.append((
                meta, str(out_dir), plan_hash, cfg, scope,
                solve_seconds, family_seconds, verify_seconds, thac_seconds, thac_draws,
            ))

    if reused:
        print(f"[switching_stats] reused {reused}/{len(roster)} checkpoints; running {len(pending_args)} pending",
              flush=True)

    if workers == 1:
        for idx, arg in enumerate(pending_args, 1):
            cp = _process_one_network(arg)
            results_by_key[cp["key"]] = cp
            if idx % 5 == 0 or idx == len(pending_args):
                print(f"[switching_stats] completed {idx}/{len(pending_args)} pending networks", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_one_network, arg) for arg in pending_args]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                cp = fut.result()
                results_by_key[cp["key"]] = cp
                if idx % 5 == 0 or idx == len(pending_args):
                    print(f"[switching_stats] completed {idx}/{len(pending_args)} pending networks (workers={workers})",
                          flush=True)

    nodes, networks, all_effects, evidence_hashes = [], [], {}, {}
    for meta in roster:
        cp = results_by_key[meta["key"]]
        networks.append(cp["net"])
        nodes.extend(cp["nodes"])
        all_effects[meta["key"]] = {k: (Q(v[0]), Q(v[1])) for k, v in cp["effects"].items()}
        if cp["evidence_sha256"] is not None:
            evidence_hashes[meta["key"]] = cp["evidence_sha256"]

    tables = {
        "node_level_statistics": nodes,
        "network_level_summary": networks,
        "temporal_position_reversal": summarize_effects(networks, all_effects, TEMPORAL_CONTRASTS, cfg["seed"]),
        "degree_vs_thac_separation": summarize_effects(networks, all_effects, DESCRIPTOR_CONTRASTS, cfg["seed"]),
    }
    for name, rows in tables.items():
        write_csv(out_dir, name, rows)

    certified_shift_intervals = {}
    for fam in profiles:
        eq_nets = [r for r in networks if r["family"] == fam and r["pair_status"] == "equal_minimum"]
        shifted = sum((r.get("up") or 0) + (r.get("down") or 0) for r in eq_nets)
        equal_cnt = sum((r.get("equal") or 0) for r in eq_nets)
        unres_cnt = sum((r.get("membership_unresolved") or 0) for r in eq_nets)
        all_opt = shifted + equal_cnt + unres_cnt
        certified_shift_intervals[fam] = dict(
            equal_minimum_networks=len(eq_nets),
            planned_networks=sum(r["family"] == fam for r in networks),
            shifted_nodes=shifted,
            equal_nodes=equal_cnt,
            unresolved_nodes=unres_cnt,
            all_optional_nodes=all_opt,
            lower_pct=round(100.0 * shifted / all_opt, 2) if all_opt else 0.0,
            upper_pct=round(100.0 * (shifted + unres_cnt) / all_opt, 2) if all_opt else 0.0,
        )

    summary = dict(
        schema=plan["schema"], scope=scope, cohort=cohort, total_networks=len(roster),
        built_networks=sum("models" in r for r in roster), pair_status=dict(Counter(r["pair_status"] for r in networks)),
        equal_minimum_with_membership_change=sum(bool((r.get("up") or 0) + (r.get("down") or 0)) for r in networks),
        equal_minimum_with_distinct_optimal_families=sum(bool(r.get("forward_only_proved", 0) + r.get("reverse_only_proved", 0))
                                                         for r in networks),
        equal_minimum_with_strict_flip=sum(bool(r.get("strict_flip")) for r in networks),
        optional_nodes_strict_flips=sum(r.get("strict_flip") or 0 for r in networks),
        explicit_verification_errors=sum(r.get(f"{mode}_{field}_status") == "verification_error"
                                         for r in networks for mode in MODES for field in ("minimum", "family")),
        certified_shift_intervals=certified_shift_intervals,
    )
    write_json(out_dir / "switching_stats_summary.json", summary)
    outputs = [*(f"{name}.csv" for name in tables), "switching_stats_summary.json"]
    write_json(out_dir / "manifest.json", dict(schema=plan["schema"], plan_sha256=plan_hash,
               evidence_sha256=evidence_hashes, output_sha256={p: file_sha(out_dir / p) for p in outputs}))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", type=int, default=[6, 8])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--thac-draws", type=int, default=16)
    ap.add_argument("--seed-root", type=int)
    ap.add_argument("--solve-seconds", type=float, default=90.0)
    ap.add_argument("--family-seconds", type=float, default=90.0)
    ap.add_argument("--verify-seconds", type=float, default=60.0)
    ap.add_argument("--thac-seconds", type=float, default=30.0)
    ap.add_argument("--config", dest="cfg_path", type=Path, default=Path("configs/v37_formal.json"))
    ap.add_argument("--out", dest="out_dir", type=Path, required=True)
    ap.add_argument("--cohort", choices=["discovery", "confirmation"], default="confirmation")
    ap.add_argument("--scope", choices=["point", "generic_fixed", "generic"], default="generic_fixed")
    ap.add_argument("--profiles", nargs="+", choices=SYNTHETIC_PROFILES, default=SYNTHETIC_PROFILES)
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    ap.add_argument("--resume", action="store_true", help="Reuse completed per-network checkpoints in --out")
    args = ap.parse_args()
    summary = run_switching_statistics(**vars(args))
    print(summary, flush=True)
    if summary["explicit_verification_errors"]:
        ap.exit(2, "Some evidence failed independent verification. See network results.\n")


if __name__ == "__main__":
    main()