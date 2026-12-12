#!/usr/bin/env python3
"""Build and compare empirical ordered, reversed, and time-averaged models.

Event-stream blocks are disjoint. Short discrete-snapshot series can reuse
events across blocks or sizes. The plan records the sampling and overlap.
Only replayed bounds enter the demand and transfer tables.
"""
from __future__ import annotations

import argparse
import json
import csv
import math
import random
import sys
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _preload_scipy() -> None:
    import scipy.integrate  # noqa: F401
    import scipy.optimize  # noqa: F401


def select_disjoint_episodes(
    ordered_events: Sequence[Dict[str, Any]],
    quantiles: Sequence[float],
    max_raw_events: int,
) -> List[Tuple[int, float, List[Dict[str, Any]]]]:
    """Partition timeline into strictly disjoint contiguous episodes anchored at quantiles."""
    total = len(ordered_events)
    if total == 0 or not quantiles:
        return []
    qs = sorted(quantiles)
    out: List[Tuple[int, float, List[Dict[str, Any]]]] = []
    for idx, q in enumerate(qs):
        start = min(max(0, int(math.floor(q * total))), total)
        next_start = min(total, int(math.floor(qs[idx + 1] * total))) if idx + 1 < len(qs) else total
        end = min(next_start, start + max_raw_events)
        out.append((idx, q, list(ordered_events[start:end])))
    return out


def grow_episode_subnetwork(
    episode_events: Sequence[Dict[str, Any]],
    n: int,
    seed: int,
    attempts: int = 48,
    min_distinct_timestamps: int = 1,
) -> Optional[Tuple[Tuple[int, ...], List[Dict[str, Any]]]]:
    """Induce a deterministic n-node interaction-connected subnetwork within an episode."""
    valid = [e for e in episode_events if 2 <= len(e["nodes"]) <= n]
    if not valid:
        return None
    groups = sorted({tuple(sorted(e["nodes"])) for e in valid})
    members = [frozenset(g) for g in groups]
    index: Dict[int, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        for v in g:
            index[v].append(i)

    rng = random.Random(seed)
    best_fallback = None
    for _ in range(attempts):
        nodes = set(members[rng.randrange(len(members))])
        adj = {i for v in nodes for i in index[v]}
        while len(nodes) < n:
            opts = [i for i in adj if 0 < len(members[i] - nodes) <= n - len(nodes)]
            if not opts:
                break
            pick = members[rng.choice(sorted(opts))] - nodes
            nodes.update(pick)
            adj.update(i for v in pick for i in index[v])
        if len(nodes) != n:
            continue
        node_tuple = tuple(sorted(nodes))
        node_set = frozenset(node_tuple)
        induced = [e for e in valid if node_set.issuperset(e["nodes"])]
        if len(induced) >= 4:
            n_ts = len({e["timestamp"] for e in induced})
            if n_ts >= min_distinct_timestamps:
                return node_tuple, induced
            if best_fallback is None or n_ts > best_fallback[0]:
                best_fallback = (n_ts, node_tuple, induced)
    return (best_fallback[1], best_fallback[2]) if best_fallback is not None else None


def main() -> None:
    _preload_scipy()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True, help="V37 root directory")
    ap.add_argument("--data-root", type=Path, required=True, help="Real dataset directory (or smoke fixture)")
    ap.add_argument("--dest", type=Path, required=True, help="Output directory (supports safe resume)")
    ap.add_argument("--config", type=Path, default=None, help="V37 formal config JSON")
    ap.add_argument("--datasets", nargs="+", default=None, help="Subset of datasets")
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 30, 50])
    ap.add_argument("--quantiles", nargs="+", type=float, default=[0.15, 0.35, 0.55, 0.75],
                    help="Legacy option; the list length sets the number of disjoint blocks")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--edges-per-node-window", type=float, default=2.0)
    ap.add_argument("--episode-multiplier", type=float, default=6.0)
    ap.add_argument("--binning", choices=["event_count_physical", "event_count", "equal_time"], default="event_count_physical")
    ap.add_argument("--solve", action="store_true", help="Run V37 exact solver + screen + transfer + verifier")
    ap.add_argument("--solver-seconds", type=float, default=60.0)
    ap.add_argument("--screen-seconds", type=float, default=20.0)
    ap.add_argument("--verify-seconds", type=float, default=60.0)
    ap.add_argument("--transfer-seconds", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    proj = args.project.resolve()
    sys.path.insert(0, str(proj))

    from e16.algebra import screen as structural_screen
    from e16.data import (
        DATASETS, build, canonical_dataset_name, dataset_source_family, file_sha,
        is_native_directed_dataset, read_events, resolve_dataset_root,
    )
    from e16.design import reorder
    from e16.model import Budget, code_fingerprint, digest, dynamic_hash, read_json, seed_for, write_json
    from e16.scale_features import replay_screen, screen_minimum
    from e16.story_networks import average
    from e16.v30_solver import minimum, rank_eval
    from e16.v30_verify import min_replay, rank_replay
    from e16.v35_search import screen_task

    cfg_path = args.config or (proj / "configs" / "v37_formal.json")
    cfg = read_json(cfg_path)
    cfg_sha = digest(cfg)
    src_sha = digest({
        "core": code_fingerprint()["sha256"], "episode_script": file_sha(__file__),
        "episode_sampling": file_sha(Path(__file__).with_name("episode_master.py")),
    })
    orient_profiles = cfg["empirical"]["p3_sampling"]["orientation_profiles"]
    args.data_root = resolve_dataset_root(args.data_root)
    ds_list = [canonical_dataset_name(d) for d in (args.datasets or list(DATASETS))]
    if len(set(ds_list)) != len(ds_list):
        ap.error("dataset identifiers must be unique after normalization")
    sources = {}

    dest = args.dest.resolve()
    (dest / "cases").mkdir(parents=True, exist_ok=True)
    (dest / "jobs").mkdir(parents=True, exist_ok=True)

    planned_cases: List[Dict[str, Any]] = []
    groups_meta: List[Dict[str, Any]] = []
    case_hashes: Dict[str, str] = {}
    case_ids: List[str] = []
    summary_rows: List[Dict[str, Any]] = []
    demand_rows: List[Dict[str, Any]] = []
    transfer_rows: List[Dict[str, Any]] = []

    for ds in ds_list:
        events, nodes, source = read_events(args.data_root, ds)
        source["dataset"] = ds
        source["source_family"] = dataset_source_family(ds)
        sources[ds] = source
        ordered = sorted(events, key=lambda e: (Q(e["timestamp"]), e["id"]))
        default_law = "native_roles" if is_native_directed_dataset(ds) else "uniform_partition"
        primary_law = orient_profiles.get(ds, {}).get("primary", default_law)
        from paper_suite.episode_master import build_disjoint_episode_blocks, cap_events_by_snapshot
        eff_windows = min(args.windows, len({e["timestamp"] for e in ordered})) if is_native_directed_dataset(ds) else args.windows
        max_raw_by_size = {
            n: max(
                int(math.ceil(args.edges_per_node_window * n * eff_windows)),
                int(math.ceil(args.edges_per_node_window * n * eff_windows * args.episode_multiplier)),
            )
            for n in args.sizes
        }
        blocks_by_size = build_disjoint_episode_blocks(
            ordered, args.sizes, len(args.quantiles), max_raw_by_size,
            min_windows=eff_windows if is_native_directed_dataset(ds) else 1,
        )
        seen_events = set()
        for n in args.sizes:
            target_induced = int(math.ceil(args.edges_per_node_window * n * eff_windows))
            for blk in blocks_by_size[n]:
                q_idx = blk["block_index"]
                quant = blk["slot_start_frac"]
                ep_events = blk["events"]
                base = f"ep_{ds}_n{n}_q{q_idx}_{primary_law}"
                block_event_ids = {event["id"] for event in ep_events}
                overlap = len(block_event_ids & seen_events)
                seen_events.update(block_event_ids)
                planned_cases.append({
                    "case_id": base, "dataset": ds, "n": n, "episode": q_idx,
                    "source_family": source["source_family"],
                    "native_direction": int(is_native_directed_dataset(ds)),
                    "block_events": len(ep_events), "block_event_ids_sha256": blk["event_ids_sha256"],
                    "events_reused_from_earlier_blocks": overlap,
                    "snapshot_block_mode": bool(blk.get("snapshot_block_mode")),
                })
                g_seed = seed_for(args.seed, ds, n, q_idx)
                snap_mode = bool(blk.get("snapshot_block_mode"))
                grown = grow_episode_subnetwork(
                    ep_events, n, g_seed,
                    min_distinct_timestamps=eff_windows if snap_mode else 1,
                )
                if grown is None:
                    summary_rows.append(
                        {"dataset": ds, "n": n, "episode": q_idx, "quantile": quant,
                         "t_start": blk["t_start"], "t_end": blk["t_end"],
                         "event_ids_sha256": blk["event_ids_sha256"],
                         "status": "core_growth_unsuccessful_48_attempts"}
                    )
                    continue
                sel_nodes, induced = grown
                induced_capped = cap_events_by_snapshot(induced, target_induced) if snap_mode else induced[:target_induced]
                try:
                    c_ori = build(
                        events=induced_capped,
                        nodes=set(sel_nodes),
                        source=source,
                        name=base,
                        L=eff_windows,
                        binning=args.binning,
                        orientation_seed=seed_for(args.seed, base, "orient"),
                        orientation_law=primary_law,
                        total_duration=Q(eff_windows),
                        exposure="integrated_occurrence_one",
                        normalize_occurrence_parameters=True,
                        noninteraction_policy="retain_observations",
                        selected_nodes=list(sel_nodes),
                    )
                except Exception as exc:
                    if snap_mode and args.binning == "event_count_physical":
                        try:
                            c_ori = build(
                                events=induced_capped,
                                nodes=set(sel_nodes),
                                source=source,
                                name=base,
                                L=eff_windows,
                                binning="equal_time",
                                orientation_seed=seed_for(args.seed, base, "orient"),
                                orientation_law=primary_law,
                                total_duration=Q(eff_windows),
                                exposure="integrated_occurrence_one",
                                normalize_occurrence_parameters=True,
                                noninteraction_policy="retain_observations",
                                selected_nodes=list(sel_nodes),
                            )
                        except Exception as exc2:
                            summary_rows.append(
                                {"dataset": ds, "n": n, "episode": q_idx, "quantile": quant, "status": f"build_failed: {exc2}"}
                            )
                            continue
                    else:
                        summary_rows.append(
                            {"dataset": ds, "n": n, "episode": q_idx, "quantile": quant, "status": f"build_failed: {exc}"}
                        )
                        continue

                c_sta = average(c_ori)
                c_rev = reorder(c_ori, list(reversed(range(len(c_ori["snapshots"])))))
                models: Dict[str, str] = {}
                for mode_name, case_obj in (("original", c_ori), ("static", c_sta), ("reverse", c_rev)):
                    h = dynamic_hash(case_obj)
                    write_json(dest / "cases" / f"{h}.json", case_obj)
                    case_hashes[h] = digest(case_obj)
                    if h not in case_ids:
                        case_ids.append(h)
                    models[mode_name] = h

                n_edges = sum(len(s) for s in c_ori["snapshots"])
                n_mt = sum(1 for s in c_ori["snapshots"] for e in s if len(e["tail"]) >= 2)
                n_mh = sum(1 for s in c_ori["snapshots"] for e in s if len(e["head"]) >= 2)

                original_metadata_hash = digest(c_ori)
                write_json(dest / "case_records" / f"{original_metadata_hash}.json", c_ori)
                groups_meta.append(
                    {
                        "experiment": "E6",
                        "family": "empirical_episode",
                        "base": base,
                        "n": n,
                        "models": models,
                        "detail": {
                            "family": "empirical_episode",
                            "dataset": ds,
                            "core": base,
                            "orientation": "primary",
                            "orientation_law": primary_law,
                            "resolution": "primary",
                            "subnetwork_scope": "episode",
                            "quantile": quant,
                            "binning": c_ori["metadata"]["binning"],
                            "requested_binning": args.binning,
                            "source_family": dataset_source_family(ds),
                            "original_case_metadata_sha256": original_metadata_hash,
                            "raw_block_events": len(ep_events),
                            "raw_block_sha256": blk["event_ids_sha256"],
                            "model_durations": c_ori["durations"],
                            "snapshot_block_mode": snap_mode,
                            "seed": args.seed,
                            "induced_events": len(induced_capped),
                        },
                    }
                )

                row_base: Dict[str, Any] = {
                    "base": base,
                    "dataset": ds,
                    "n": n,
                    "episode": q_idx,
                    "quantile": quant,
                    "orientation_law": primary_law,
                    "case_hash_original": models["original"],
                    "source_family": dataset_source_family(ds),
                    "raw_block_events": len(ep_events),
                    "raw_block_sha256": blk["event_ids_sha256"],
                    "actual_binning": c_ori["metadata"]["binning"],
                    "window_lengths": json.dumps(c_ori["durations"]),
                    "snapshot_block_mode": snap_mode,
                    "total_hyperedges": n_edges,
                    "edges_per_node_window": round(n_edges / (n * eff_windows), 3),
                    "multi_tail_frac": round(n_mt / max(1, n_edges), 3),
                    "multi_head_frac": round(n_mh / max(1, n_edges), 3),
                    "status": "built",
                }

                if args.solve:
                    sol: Dict[Tuple[str, str], Dict[str, Any]] = {}
                    all_ok = True
                    for mode_name, case_obj in (("static", c_sta), ("original", c_ori), ("reverse", c_rev)):
                        c_hash = models[mode_name]
                        # Content-addressed job ID: changing seed/case/config NEVER reuses stale receipts
                        job_id = digest(
                            {
                                "base": base,
                                "mode": mode_name,
                                "case_hash": c_hash,
                                "config_sha256": cfg_sha,
                                "source_sha256": src_sha,
                                "solver_seconds": args.solver_seconds,
                                "screen_seconds": args.screen_seconds,
                                "verify_seconds": args.verify_seconds,
                                "kind": "episode_bundle_v3_fixed_dwell",
                            }
                        )
                        job_dir = dest / "jobs" / job_id
                        res_file = job_dir / "result.json"
                        ver_file = job_dir / "verification.json"

                        if res_file.is_file() and ver_file.is_file():
                            v_prev = read_json(ver_file)
                            r_prev = read_json(res_file)
                            if (
                                v_prev.get("status") == "verified"
                                and v_prev.get("case_hash") == c_hash
                                and v_prev.get("result_sha256") == digest(r_prev)
                            ):
                                sol[(mode_name, "point")] = r_prev["point"]
                                sol[(mode_name, "generic_fixed")] = r_prev["generic_fixed"]
                                continue

                        job_dir.mkdir(parents=True, exist_ok=True)
                        pt_res = minimum(case_obj, cfg, Budget(seconds=args.solver_seconds), seed_for(args.seed, base, mode_name, "point"), "point", lambda _: None)
                        try:
                            min_replay(case_obj, pt_res, cfg, Budget(seconds=args.verify_seconds))
                            pt_ok, pt_err = True, ""
                        except Exception as exc:
                            pt_ok, pt_err = False, f"{type(exc).__name__}: {exc}"

                        gn_res = minimum(case_obj, cfg, Budget(seconds=args.solver_seconds), seed_for(args.seed, base, mode_name, "generic_fixed"), "generic_fixed", lambda _: None, point_parent=pt_res)
                        try:
                            min_replay(case_obj, gn_res, cfg, Budget(seconds=args.verify_seconds))
                            gn_ok, gn_err = True, ""
                        except Exception as exc:
                            gn_ok, gn_err = False, f"{type(exc).__name__}: {exc}"

                        scr_t = screen_task(cfg, case_obj, "point")
                        scr_res = screen_minimum(case_obj, scr_t, Budget(seconds=args.screen_seconds))
                        try:
                            replay_screen(case_obj, scr_t, scr_res, Budget(seconds=args.verify_seconds))
                            scr_ok, scr_err = True, ""
                        except Exception as exc:
                            scr_ok, scr_err = False, f"{type(exc).__name__}: {exc}"

                        bundle_ok = bool(pt_ok and gn_ok and scr_ok)
                        all_ok = all_ok and bundle_ok
                        payload = {"point": pt_res, "generic_fixed": gn_res, "screen_point": scr_res}
                        write_json(res_file, payload)
                        write_json(
                            ver_file,
                            {
                                "status": "verified" if bundle_ok else "unverified",
                                "case_hash": c_hash,
                                "result_sha256": digest(payload),
                                "point_ok": pt_ok,
                                "generic_ok": gn_ok,
                                "screen_ok": scr_ok,
                                "point_err": pt_err,
                                "generic_err": gn_err,
                                "screen_err": scr_err,
                            },
                        )
                        sol[(mode_name, "point")] = pt_res
                        sol[(mode_name, "generic_fixed")] = gn_res

                    row_base["status"] = "verified" if all_ok else "verification_failed"
                    row_base["ori_pt_L"] = sol[("original", "point")]["lower"]
                    row_base["ori_pt_U"] = sol[("original", "point")]["upper"]
                    row_base["ori_pt_gap"] = round((row_base["ori_pt_U"] - row_base["ori_pt_L"]) / n, 4)
                    row_base["sta_pt_L"] = sol[("static", "point")]["lower"]
                    row_base["sta_pt_U"] = sol[("static", "point")]["upper"]
                    row_base["rev_pt_L"] = sol[("reverse", "point")]["lower"]
                    row_base["rev_pt_U"] = sol[("reverse", "point")]["upper"]

                    # STRICT GATE: never write unverified groups into demand or transfer tables
                    if all_ok:
                        for sc in ("point", "generic_fixed"):
                            for pair_name, left_m, right_m in (("static__original", "static", "original"), ("original__reverse", "original", "reverse")):
                                L1, U1 = sol[(left_m, sc)]["lower"], sol[(left_m, sc)]["upper"]
                                L2, U2 = sol[(right_m, sc)]["lower"], sol[(right_m, sc)]["upper"]
                                demand_rows.append(
                                    {
                                        "base": base, "dataset": ds, "n": n, "orientation_law": primary_law,
                                        "pair": pair_name, "scope": sc, "verified": True,
                                        "left_lower": L1, "left_upper": U1, "right_lower": L2, "right_upper": U2,
                                        "lower": (L1 - U2) / n, "upper": (U1 - L2) / n,
                                    }
                                )

                        sta_best = sol[("static", "point")].get("best") or {}
                        sta_drivers = sta_best.get("drivers")
                        if sta_drivers is not None:
                            scr_tgt = structural_screen(c_ori, list(sta_drivers))
                            rho_u = int(scr_tgt["rho_upper"])
                            rho_l = len(sta_drivers)
                            sta_opt = (sol[("static", "point")]["lower"] == sol[("static", "point")]["upper"])
                            if rho_u < n:
                                t_status = "failure"
                                t_cause = "configuration_mismatch" if len(sta_drivers) >= row_base["ori_pt_U"] else ("budget_insufficient" if len(sta_drivers) < row_base["ori_pt_L"] else "unknown")
                            else:
                                # Test target lower-bound certificate to distinguish success vs unknown
                                try:
                                    rk = rank_eval(c_ori, list(sta_drivers), cfg, Budget(seconds=args.transfer_seconds), "point", seed_for(args.seed, base, "transfer"), full_only=True)
                                    rank_replay(c_ori, rk, Budget(seconds=args.verify_seconds))
                                    rho_l = int(rk["lower"])
                                    rho_u = int(rk["upper"])
                                except Exception:
                                    pass
                                if rho_l == n:
                                    t_status, t_cause = "success", "not_failure"
                                elif rho_u < n:
                                    t_status = "failure"
                                    t_cause = "configuration_mismatch" if len(sta_drivers) >= row_base["ori_pt_U"] else ("budget_insufficient" if len(sta_drivers) < row_base["ori_pt_L"] else "unknown")
                                else:
                                    t_status, t_cause = "unknown", "unknown"

                            transfer_rows.append(
                                {
                                    "base": base, "dataset": ds, "n": n, "source": "static", "target": "original",
                                    "verified": True, "source_optimal": sta_opt, "source_size": len(sta_drivers),
                                    "target_L": row_base["ori_pt_L"], "target_U": row_base["ori_pt_U"],
                                    "rho_lower": rho_l, "rho_upper": rho_u, "status": t_status, "cause": t_cause,
                                }
                            )

                summary_rows.append(row_base)
                print(f"  [{row_base['status']}] {base} edges={n_edges} mt={row_base['multi_tail_frac']} mh={row_base['multi_head_frac']}", flush=True)

    plan_obj = {
        "cohort": "discovery_episode",
        "experiments": ["E6"],
        "data_sources": sources,
        "demand_scopes": ["point", "generic_fixed"],
        "sampling": {
            "seed": args.seed, "sizes": args.sizes, "blocks_per_size": len(args.quantiles),
            "windows": args.windows, "binning": args.binning,
            "edges_per_node_window": args.edges_per_node_window,
            "episode_multiplier": args.episode_multiplier,
        },
        "source_sha256": src_sha,
        "config_sha256": cfg_sha,
        "config": cfg,
        "case_ids": case_ids,
        "groups": groups_meta,
        "planned_cases": planned_cases,
        "fixture_only": (args.data_root / "SYNTHETIC_FIXTURE_ONLY.txt").is_file(),
        "case_metadata_hashes": case_hashes,
        "tasks": [],
    }
    write_json(dest / "plan.json", plan_obj)
    (dest / "plan.sha256").write_text(digest(plan_obj) + "\n", encoding="utf-8")

    output_sha256 = {"plan.json": file_sha(dest / "plan.json")}
    counts = {}
    for fname, rows in (
        ("episode_summary.csv", summary_rows),
        ("episode_demand.csv", demand_rows),
        ("episode_transfer.csv", transfer_rows),
    ):
        path = dest / fname
        keys = sorted({k for r in rows for k in r.keys()})
        with path.open("w", newline="", encoding="utf-8") as f:
            if keys:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
        output_sha256[fname] = file_sha(path)
        counts[fname] = len(rows)
    write_json(dest / "manifest.json", {
        "mode": "VERIFIED_ONLY" if args.solve else "CONSTRUCTION_ONLY",
        "experiments": ["E6_episode"],
        "config_sha256": cfg_sha,
        "source_sha256": src_sha,
        "data_sources": sources,
        "demand_scopes": ["point", "generic_fixed"],
        "fixture_only": (args.data_root / "SYNTHETIC_FIXTURE_ONLY.txt").is_file(),
        "counts": counts, "output_sha256": output_sha256,
    })
    print(f"Episode suite finished: {len(groups_meta)} groups written to {dest}")


if __name__ == "__main__":
    main()
