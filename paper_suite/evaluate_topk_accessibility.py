#!/usr/bin/env python3
"""Score Top-K driver sets and save independently replayable rank records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from e16.algebra import mandatory
from e16.data import dataset_source_family
from e16.model import (
    Budget, ResourceLimit, code_fingerprint, digest, dynamic_hash, read_json,
    seed_for, validate, write_json,
)
from e16.v30_solver import rank_eval
from e16.v30_verify import rank_replay
from paper_suite.driver_structure_features import activation_descriptors, node_descriptors
from paper_suite.order_features import OrderFeatures


DEFAULT_METRICS: Tuple[str, ...] = (
    "activation_closeness",
    "temporal_broadcast_ratio",
    "net_exposure",
    "union_hyperdegree",
    "temporal_closeness",
    "thac_forward",
    "random",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_node_metrics(
    case: Dict[str, Any],
    metrics: Sequence[str],
    budget: Budget,
    *,
    thac_seed: int = 20261209,
    thac_draws: int = 64,
    thac_max_depth: int = 4,
) -> List[Dict[str, Optional[float]]]:
    """Compute requested structural descriptors (and optional THAC) for every node."""
    n = case["n"]
    need_closeness = "temporal_closeness" in metrics
    base_rows = node_descriptors(case, closeness=need_closeness)
    if any(m in ("activation_closeness", "activation_reachability") for m in metrics):
        act_rows = activation_descriptors(case, budget)
        for row, arow in zip(base_rows, act_rows):
            row.update(arow)
    if "thac_forward" in metrics or "thac_static" in metrics:
        features = OrderFeatures(case, thac_seed, budget.seconds, thac_max_depth)
        features.budget = budget
        if "thac_forward" in metrics:
            totals = defaultdict(Fraction)
            for draw in features.forward_thac_draws(thac_draws):
                for node, gain in draw.items():
                    totals[node] += gain
            for v in range(n):
                base_rows[v]["thac_forward"] = totals[v] / thac_draws
        if "thac_static" in metrics:
            totals_avg = defaultdict(Fraction)
            for draw in features.static_thac_draws(thac_draws):
                for node, gain in draw.items():
                    totals_avg[node] += gain
            for v in range(n):
                base_rows[v]["thac_static"] = totals_avg[v] / thac_draws
    return base_rows


def select_topk_optional(
    optional_nodes: Sequence[int],
    metric_values: Sequence[Optional[float]],
    k: int,
    *,
    metric_name: str,
    rng_seed: int = 0,
) -> List[int]:
    """Deterministically select Top-K optional nodes (or uniform random-K)."""
    opt = list(optional_nodes)
    k_eff = max(0, min(int(k), len(opt)))
    if k_eff == 0:
        return []
    if metric_name == "random":
        rng = random.Random(rng_seed)
        return sorted(rng.sample(opt, k_eff))

    def sort_key(v: int) -> Tuple[int, float, int]:
        val = metric_values[v]
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return (1, 0.0, v)
        return (0, -val, v)

    ranked = sorted(opt, key=sort_key)
    return sorted(ranked[:k_eff])


def verify_rank_record_detailed(
    rec: Dict[str, Any],
    replay_seconds: float,
    driver_count: Optional[int] = None,
    *,
    case: Optional[Dict[str, Any]] = None,
    drivers: Optional[Sequence[int]] = None,
    scope: Optional[str] = None,
) -> Tuple[bool, str, int]:
    """Replay both endpoints against the selected case, drivers and parameter scope."""
    if case is None or drivers is None or scope is None:
        return False, "missing_context", 0
    proofs = rec.get("proofs", [])
    if not isinstance(proofs, list):
        return False, "invalid_record", 0
    if (rec.get("drivers") != list(drivers) or rec.get("scope") != scope
            or (driver_count is not None and len(drivers) != driver_count)):
        return False, "identity_mismatch", len(proofs)
    try:
        rank_replay(case, rec, Budget(seconds=replay_seconds))
    except ResourceLimit:
        return False, "replay_limit", len(proofs)
    except (AssertionError, ArithmeticError, KeyError, TypeError, ValueError):
        return False, "invalid_record", len(proofs)
    return True, "replayed" if proofs else "recomputed_bounds", len(proofs)


def verify_rank_record(
    rec: Dict[str, Any], replay_seconds: float, driver_count: Optional[int] = None,
    **context: Any,
) -> bool:
    return verify_rank_record_detailed(rec, replay_seconds, driver_count, **context)[0]


def _dataset_group(dataset):
    match = re.fullmatch(r"ep_(.+)_n\d+_q\d+_.+", dataset)
    return match[1] if match else dataset


def evaluate_case_topk(
    case: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    case_id: str,
    dataset: str = "synthetic",
    top_k: Optional[int] = None,
    optional_fraction: float = 0.25,
    metrics: Sequence[str] = DEFAULT_METRICS,
    scope: str = "point",
    candidate_seconds: float = 10.0,
    replay_seconds: float = 10.0,
    seed: int = 20261209,
    random_draws: int = 8,
    thac_draws: int = 64,
    feature_seconds: Optional[float] = None,
    on_record: Optional[Callable[[Dict[str, Any]], None]] = None,
    reusable_ranks: Optional[Dict[Tuple[int, ...], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate terminal accessible dimension rho(D)/n for each metric's Top-K driver set."""
    c = validate(case)
    n = c["n"]
    group = _dataset_group(dataset)
    source_family = c.get("metadata", {}).get("source_family") or dataset_source_family(group)
    case_hash = dynamic_hash(c)
    if random_draws < 1 or thac_draws < 1:
        raise ValueError("random and feature draw counts must be positive")
    must = sorted(mandatory(c))
    opt = sorted(set(range(n)) - set(must))
    k = int(top_k) if top_k is not None else max(1, int(round(optional_fraction * len(opt)))) if opt else 0
    k = max(0, min(k, len(opt)))

    eval_cfg = dict(cfg)
    eval_cfg["candidate_seconds"] = float(candidate_seconds)

    feat_rows = compute_node_metrics(
        c, metrics, Budget(seconds=feature_seconds if feature_seconds is not None else max(n, 5.0)),
        thac_seed=seed, thac_draws=thac_draws
    )
    out_rows: List[Dict[str, Any]] = []

    for m_name in metrics:
        n_reps = max(1, int(random_draws)) if m_name == "random" else 1
        vals = [row.get(m_name) for row in feat_rows] if m_name != "random" else [0.0] * n
        for rep in range(n_reps):
            chosen_opt = select_topk_optional(
                opt, vals, k, metric_name=m_name, rng_seed=seed_for(seed, case_id, m_name, rep)
            )
            drivers = sorted(set(must) | set(chosen_opt))
            t0 = time.monotonic()
            rec = (reusable_ranks or {}).get(tuple(drivers))
            reused = rec is not None
            if not reused:
                rank_seed_metric = "thac_forward" if m_name == "thac_static" else m_name
                rec = rank_eval(
                    c,
                    drivers,
                    eval_cfg,
                    Budget(seconds=max(candidate_seconds * 1.5, candidate_seconds + 2.0)),
                    scope=scope,
                    seed=seed_for(seed, case_id, rank_seed_metric, rep, "rank"),
                )
            elapsed = 0.0 if reused else time.monotonic() - t0
            verified, replay_status, proof_count = verify_rank_record_detailed(
                rec, replay_seconds, len(drivers), case=c, drivers=drivers, scope=scope,
            )
            lo, hi = (rec["lower"], rec["upper"]) if verified else (len(drivers), n)
            receipt = {
                "case_id": case_id, "case_sha256": case_hash,
                "case_metadata_sha256": digest(c),
                "metric": m_name, "replicate": rep, "scope": scope,
                "drivers": drivers, "rank_record": rec,
            }
            receipt_sha = digest(receipt)
            if on_record is not None:
                on_record(receipt)
            out_rows.append(
                {
                    "case_id": case_id,
                    "dataset": dataset,
                    "dataset_group": group,
                    "source_family": source_family,
                    "native_direction": int(c.get("metadata", {}).get("orientation_is_observed", False)
                                            or dataset.endswith("_native_roles")),
                    "case_sha256": case_hash,
                    "case_metadata_sha256": digest(c),
                    "record_sha256": receipt_sha,
                    "n": n,
                    "mandatory_count": len(must),
                    "optional_count": len(opt),
                    "top_k": k,
                    "driver_count": len(drivers),
                    "driver_frac_pct": round(100.0 * len(drivers) / n, 4),
                    "metric": m_name,
                    "replicate": rep,
                    "planned_draws": n_reps,
                    "scope": scope,
                    "rho_lower": lo,
                    "rho_upper": hi,
                    "rho_lower_pct": round(100.0 * lo / n, 4),
                    "rho_upper_pct": round(100.0 * hi / n, 4),
                    "exact_certified": int(verified and lo == hi),
                    "full_rank_certified": int(verified and lo == n),
                    "upper_proof": rec.get("upper_proof") or "ambient",
                    "verified_replay": int(verified),
                    "replay_status": "reused_ordered" if reused and verified else replay_status,
                    "proof_count": int(proof_count),
                    "elapsed_seconds": round(elapsed, 4),
                    "drivers": json.dumps(drivers),
                }
            )
    return out_rows



def _mean(values):
    values = list(values)
    return sum(values, Fraction()) / len(values)


def _rank_groups(rows):
    cases = defaultdict(dict)
    intervals = {}
    for row in rows:
        case_id, metric = row["case_id"], row["metric"]
        cases[case_id].setdefault(metric, []).append(row)
        if not int(row.get("verified_replay", 0)):
            continue
        n = int(row["n"])
        lo, hi = int(row["rho_lower"]), int(row["rho_upper"])
        if not 0 <= lo <= hi <= n:
            raise ValueError(f"invalid rank interval for {case_id}")
        drivers = tuple(json.loads(row["drivers"]))
        key = case_id, drivers
        lo, hi = Fraction(100 * lo, n), Fraction(100 * hi, n)
        if key in intervals:
            prior_lo, prior_hi = intervals[key]
            lo, hi = max(lo, prior_lo), min(hi, prior_hi)
        if lo > hi:
            raise ValueError(f"contradictory records for the same drivers: {case_id}")
        intervals[key] = lo, hi

    groups = {}
    for case_id, metrics in cases.items():
        all_rows = [row for group in metrics.values() for row in group]
        for key in ("n", "case_sha256", "case_metadata_sha256", "dataset", "scope", "top_k", "driver_count"):
            if len({str(row.get(key)) for row in all_rows}) > 1:
                raise ValueError(f"inconsistent {key} across rankings for {case_id}")
        for metric, group in metrics.items():
            planned = {int(row.get("planned_draws", len(group))) for row in group}
            replicates = {int(row["replicate"]) for row in group}
            if len(planned) != 1 or len(replicates) != len(group):
                raise ValueError(f"duplicate or inconsistent draws for {case_id}, {metric}")
            if replicates != set(range(next(iter(planned)))):
                continue
            if not all(int(row.get("verified_replay", 0)) for row in group):
                continue
            groups[case_id, metric] = [
                (drivers, *intervals[case_id, drivers])
                for row in group
                for drivers in [tuple(json.loads(row["drivers"]))]
            ]
    return cases, groups


def _paired_difference(left, right):
    # Collect the coefficient of each distinct driver set before interval
    # subtraction, so identical selections cancel even with repeated random draws.
    coefficients = defaultdict(Fraction)
    intervals = {}
    for group, sign in ((left, 1), (right, -1)):
        for drivers, lo, hi in group:
            coefficients[drivers] += Fraction(sign, len(group))
            intervals[drivers] = lo, hi
    lower = upper = Fraction()
    for drivers, scale in coefficients.items():
        lo, hi = intervals[drivers]
        if scale < 0:
            lo, hi = hi, lo
        lower += scale * lo
        upper += scale * hi
    return lower, upper


def summarize_topk_accessibility(
    rows: Sequence[Dict[str, Any]],
    *,
    reference_metrics: Sequence[str] = ("union_hyperdegree", "random"),
    planned_cases: Optional[int] = None,
    common_metrics: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Average exact integer rank bounds by draw and case, with paired contrasts."""
    cases, groups = _rank_groups(rows)
    metrics = sorted({metric for by_metric in cases.values() for metric in by_metric})
    summary = []
    cohort = [case_id for case_id in cases
              if all((case_id, metric) in groups for metric in common_metrics)]
    if len({row["scope"] for row in rows}) > 1:
        raise ValueError("aggregate separate parameter scopes separately")
    for metric in metrics:
        population = [groups[case_id, metric] for case_id in cohort if (case_id, metric) in groups]
        if not population:
            continue

        def aggregate(fn):
            return round(float(_mean(_mean(fn(lo, hi) for _, lo, hi in group)
                                     for group in population)), 4)

        result = {
            "metric": metric,
            "scope": rows[0]["scope"],
            "planned_cases": planned_cases if planned_cases is not None else len(cases),
            "verified_cases": len(population),
            "mean_rho_lower_pct": aggregate(lambda lo, hi: lo),
            "mean_rho_upper_pct": aggregate(lambda lo, hi: hi),
            "full_rank_rate_pct": aggregate(lambda lo, hi: 100 * (lo == 100)),
            "possible_full_rank_rate_pct": aggregate(lambda lo, hi: 100 * (hi == 100)),
            "exact_rate_pct": aggregate(lambda lo, hi: 100 * (lo == hi)),
        }
        for ref in reference_metrics:
            gains = [
                _paired_difference(groups[case_id, metric], groups[case_id, ref])
                for case_id in cohort if (case_id, metric) in groups and (case_id, ref) in groups
            ]
            result[f"paired_vs_{ref}_cases"] = len(gains)
            result[f"gain_vs_{ref}_lower_pp"] = round(float(_mean(a for a, _ in gains)), 4) if gains else None
            result[f"gain_vs_{ref}_upper_pp"] = round(float(_mean(b for _, b in gains)), 4) if gains else None
        summary.append(result)
    return sorted(summary, key=lambda x: (-x["mean_rho_lower_pct"], -x["mean_rho_upper_pct"], x["metric"]))


def summarize_paired_by_source(rows, case_coverage=None):
    """Report prefix-score gains by dataset, direction group and source weighting."""
    cases, groups = _rank_groups(rows)
    meta = {case_id: next(iter(values.values()))[0] for case_id, values in cases.items()}
    if case_coverage is not None:
        meta.update({entry["case_id"]: entry for entry in case_coverage})
    output = []
    for baseline in ("thac_static", "union_hyperdegree", "random", "temporal_broadcast_ratio",
                     "net_exposure", "activation_closeness", "temporal_closeness"):
        if not any(baseline in by_metric for by_metric in cases.values()):
            continue
        strata = defaultdict(list)
        source_strata = defaultdict(list)
        for case_id, row in meta.items():
            group = row.get("dataset_group") or _dataset_group(row["dataset"])
            family = row.get("source_family") or dataset_source_family(group)
            native = bool(int(row.get("native_direction", 0)))
            keys = [("dataset", group), ("all", "all_cases"),
                    ("direction", "source_direction" if native else "assigned_direction")]
            if native:
                keys.append(("source", family))
            paired = ((case_id, "thac_forward") in groups and (case_id, baseline) in groups)
            value = (_paired_difference(groups[case_id, "thac_forward"], groups[case_id, baseline])
                     if paired else None)
            for key in keys:
                strata[key].append(value)
            if native:
                source_strata[family].append(value)

        def result(level, group, values, estimates, sources=None):
            paired = [value for value in values if value is not None]
            return {
                "baseline": baseline, "level": level, "group": group,
                "planned_cases": len(values), "paired_cases": len(paired),
                "planned_sources": len(source_strata) if level == "source_equal" else None,
                "paired_sources": sources,
                "gain_lower_pp": round(float(_mean(lo for lo, _ in estimates)), 4) if estimates else None,
                "gain_upper_pp": round(float(_mean(hi for _, hi in estimates)), 4) if estimates else None,
                "wins": sum(lo > 0 for lo, _ in paired),
                "losses": sum(hi < 0 for _, hi in paired),
                "ties": sum(lo == hi == 0 for lo, hi in paired),
                "unresolved_pairs": sum(lo <= 0 <= hi and lo != hi for lo, hi in paired),
            }

        for (level, group), values in sorted(strata.items()):
            output.append(result(level, group, values, [value for value in values if value is not None]))
        source_means = []
        for values in source_strata.values():
            valid = [value for value in values if value is not None]
            if valid:
                source_means.append(tuple(_mean(x[i] for x in valid) for i in (0, 1)))
        if source_strata:
            all_native = [value for values in source_strata.values() for value in values]
            output.append(result("source_equal", "source_direction", all_native, source_means, len(source_means)))
    return output


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def _load_cases(paths, episode_plan):
    if episode_plan is not None:
        plan = read_json(episode_plan)
        checksum = episode_plan.with_suffix(".sha256")
        if checksum.is_file() and digest(plan) != checksum.read_text(encoding="utf-8").strip():
            raise ValueError("episode plan fingerprint mismatch")
        for group in plan["groups"]:
            case_hash = group["models"]["original"]
            if metadata_hash := group.get("detail", {}).get("original_case_metadata_sha256"):
                path = episode_plan.parent / "case_records" / f"{metadata_hash}.json"
            else:
                path = episode_plan.parent / "cases" / f"{case_hash}.json"
                metadata_hash = plan["case_metadata_hashes"][case_hash]
            case = validate(read_json(path))
            if dynamic_hash(case) != case_hash or digest(case) != metadata_hash:
                raise ValueError(f"case does not match the episode plan: {case_hash}")
            yield group["base"], case
        return
    for path in paths:
        files = sorted(path.glob("*.json")) if path.is_dir() else (path,)
        for file in files:
            yield file.stem, validate(read_json(file))


def replay_output(out, seconds):
    """Check persisted CSV rows against independently replayed original rank records."""
    manifest = read_json(out / "topk_accessibility_manifest.json")
    if manifest.get("protocol") != "pnas_topk_rank_replay_v2":
        raise ValueError("this output does not carry independently replayable rank records")
    for name, sha in manifest["outputs_sha256"].items():
        if Path(name).name != name or _file_sha256(out / name) != sha:
            raise ValueError(f"output file fingerprint mismatch: {name}")
    cases = {}
    case_csv = out / "topk_accessibility_cases.csv"
    checked = 0
    with case_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            receipt_path = f"{row['record_sha256']}.json"
            receipt = read_json(out / "rank_records" / receipt_path)
            if digest(receipt) != row["record_sha256"]:
                raise ValueError("rank record fingerprint mismatch")
            expected = {key: row[key] for key in ("case_id", "case_sha256", "case_metadata_sha256", "metric", "scope")}
            expected.update(drivers=json.loads(row["drivers"]), replicate=int(row["replicate"]))
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise ValueError("rank record does not match its table row")
            case_key = receipt["case_metadata_sha256"]
            if case_key not in cases:
                c = read_json(out / "cases" / f"{case_key}.json")
                if digest(c) != case_key or dynamic_hash(c) != receipt["case_sha256"]:
                    raise ValueError("rank record case fingerprint mismatch")
                cases[case_key] = c
            if not int(row["verified_replay"]):
                continue
            rank = receipt["rank_record"]
            if (int(row["rho_lower"]), int(row["rho_upper"])) != (rank["lower"], rank["upper"]):
                raise ValueError("rank record does not support the reported endpoints")
            if not verify_rank_record(rank, seconds, int(row["driver_count"]), case=cases[case_key],
                                      drivers=expected["drivers"], scope=expected["scope"]):
                raise ValueError(f"replay failed for {row['case_id']} / {row['metric']} / {row['replicate']}")
            checked += 1
    if checked != manifest["verified_rank_records"]:
        raise ValueError("verified-rank count differs from the manifest")
    return checked


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cases", nargs="+", type=Path, help="Case JSON files or directories")
    mode.add_argument("--episode-plan", type=Path, help="Episode plan.json; use original ordered cases only")
    mode.add_argument("--verify-output", type=Path, help="Independently replay a completed output directory")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--optional-fraction", type=float, default=0.25)
    ap.add_argument("--scope", choices=("point", "generic_fixed", "generic"), default="point")
    ap.add_argument("--candidate-seconds", type=float, default=10.0)
    ap.add_argument("--replay-seconds", type=float, default=10.0)
    ap.add_argument("--feature-seconds", type=float)
    ap.add_argument("--random-draws", type=int, default=8)
    ap.add_argument("--thac-draws", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args(argv)
    if args.verify_output is not None:
        print(f"Replayed {replay_output(args.verify_output, args.replay_seconds)} rank records")
        return 0
    if args.config is None or args.out is None:
        ap.error("evaluation requires --config and --out")
    settings = {key: getattr(args, key) for key in (
        "top_k", "optional_fraction", "metrics", "scope", "candidate_seconds", "replay_seconds",
        "feature_seconds", "random_draws", "thac_draws", "seed",
    )}
    if (not 0 <= args.optional_fraction <= 1 or args.top_k is not None and args.top_k < 0
            or args.random_draws < 1 or args.thac_draws < 1
            or any(not math.isfinite(val) or val <= 0 for val in (
                args.candidate_seconds, args.replay_seconds,
                *([] if args.feature_seconds is None else [args.feature_seconds]),
            ))):
        ap.error("invalid driver budget, draw count, or time limit")
    if len(set(args.metrics)) != len(args.metrics) or any(
        metric not in (*DEFAULT_METRICS, "activation_reachability") for metric in args.metrics
    ):
        ap.error("unknown or repeated score")
    cfg = read_json(args.config)
    loaded = list(_load_cases(args.cases, args.episode_plan))
    plan = read_json(args.episode_plan) if args.episode_plan else {}
    planned = plan.get("planned_cases", [])
    loaded_ids = {case_id for case_id, _ in loaded}
    planned_ids = {entry["case_id"] for entry in planned}
    if len(loaded_ids) != len(loaded) or len(planned_ids) != len(planned):
        ap.error("duplicate case ID")
    if planned and not loaded_ids <= planned_ids:
        ap.error("the episode plan contains unexpected case IDs")
    if not (loaded or planned):
        ap.error("at least one case or planned episode is required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def save_record(receipt):
        write_json(out / "rank_records" / f"{digest(receipt)}.json", receipt)

    all_rows, coverage = [], []
    for case_id, c in loaded:
        metadata = c.get("metadata", {})
        dataset = str(metadata.get("dataset", "custom"))
        group = _dataset_group(dataset)
        data = {
            "case_id": case_id, "dataset": dataset, "dataset_group": group,
            "source_family": metadata.get("source_family") or dataset_source_family(group),
            "native_direction": int(metadata.get("orientation_is_observed", False)
                                    or dataset.endswith("_native_roles")),
            "n": c["n"], "case_sha256": dynamic_hash(c), "case_metadata_sha256": digest(c),
        }
        write_json(out / "cases" / f"{data['case_metadata_sha256']}.json", c)
        try:
            rows = evaluate_case_topk(c, cfg, case_id=case_id, dataset=dataset, on_record=save_record, **settings)
        except ResourceLimit:
            coverage.append(dict(data, status="resource_unresolved", verified_records=0))
            continue
        all_rows.extend(rows)
        verified = sum(r["verified_replay"] for r in rows)
        coverage.append(dict(data, status="verified" if verified == len(rows) else "incomplete",
                             verified_records=verified))

    for entry in planned:
        if entry["case_id"] not in loaded_ids:
            coverage.append({
                "case_id": entry["case_id"], "dataset": entry["dataset"],
                "dataset_group": entry["dataset"], "source_family": entry["source_family"],
                "native_direction": entry["native_direction"], "n": entry["n"],
                "case_sha256": None, "case_metadata_sha256": None,
                "status": "case_not_built", "verified_records": 0,
            })
    csv_tables = {
        "topk_accessibility_cases.csv": all_rows,
        "topk_accessibility_summary.csv": summarize_topk_accessibility(
            all_rows, planned_cases=len(coverage), common_metrics=args.metrics),
        "topk_accessibility_paired.csv": summarize_paired_by_source(all_rows, coverage),
        "topk_accessibility_coverage.csv": coverage,
    }
    for filename, table in csv_tables.items():
        _write_csv(out / filename, table)
    write_json(out / "topk_accessibility_manifest.json", {
        "protocol": "pnas_topk_rank_replay_v2",
        "config": str(args.config.resolve()), "config_sha256": _file_sha256(args.config),
        "source_sha256": digest({"core": code_fingerprint()["sha256"], "topk": _file_sha256(Path(__file__))}),
        "episode_plan_sha256": _file_sha256(args.episode_plan) if args.episode_plan else None,
        "fixture_only": plan.get("fixture_only"), "planned_cases": len(coverage),
        "cases_evaluated": len(loaded), "verified_rank_records": sum(row["verified_records"] for row in coverage),
        "settings": settings, "scope": args.scope,
        "outputs_sha256": {filename: _file_sha256(out / filename) for filename in csv_tables},
    })
    print(f"Evaluated {len(loaded)} cases across {len(args.metrics)} metrics -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
