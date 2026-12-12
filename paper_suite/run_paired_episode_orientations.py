#!/usr/bin/env python3
"""Paired Counterfactual Orientation Experiment on Non-Saturated Real-World Episodes (Fig. 5b).

Reuses the exact disjoint-episode sampling protocol from `paper_suite/empirical_episode.py`
and applies three orientation laws (`single_tail`, `uniform_partition`, `single_head`) to
the EXACT SAME induced sparse episode (identical node set, event stream, and time windows)
to compare model-generated driver demand under matched role assignments.

Binds the source fingerprint and solver/verify budgets into job IDs and always
overwrites the output CSV, including runs with no verified rows.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from random import Random
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Dict, List, Tuple


ORIENTATION_LAWS = ("single_tail", "uniform_partition", "single_head")
DEMAND_FIELDNAMES = [
    "episode_id", "episode_input_sha", "base", "dataset", "n", "episode", "quantile",
    "orientation_seed", "orientation_law", "multi_tail_frac", "multi_head_frac", "total_hyperedges",
    "pair", "scope", "verified", "left_lower", "left_upper",
    "right_lower", "right_upper", "lower", "upper",
]



def matched_roles(events, seed):
    """A common permutation for each group, with fixed pairwise directions."""
    from e16.model import seed_for

    out = {law: {} for law in ORIENTATION_LAWS}
    for e in events:
        nodes = sorted(e["nodes"])
        if len(nodes) < 2:
            continue
        rng = Random(seed_for(seed, nodes, "shared_orientation"))
        order = rng.sample(nodes, len(nodes))
        k = rng.randrange(1, 2**len(nodes) - 1).bit_count()
        sizes = {"single_tail": 1, "uniform_partition": k, "single_head": len(nodes) - 1}
        for law, b in sizes.items():
            out[law][str(e["id"])] = {"tail": order[:b], "head": order[b:]}
    return out

def summarize_orientation_seeds(demand_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate certified static-minus-switching contrasts across multiple random orientation seeds."""
    from collections import defaultdict
    import statistics

    # First average per (dataset, orientation_law, scope, orientation_seed)
    by_seed = defaultdict(list)
    for r in demand_rows:
        if not r.get("verified"):
            continue
        key = (r["dataset"], r["orientation_law"], r["scope"], int(r["orientation_seed"]))
        by_seed[key].append((100.0 * float(r["lower"]), 100.0 * float(r["upper"])))

    by_group = defaultdict(list)
    by_pooled = defaultdict(list)
    for (ds, law, scope, o_seed), intervals in sorted(by_seed.items()):
        lo = sum(a for a, _ in intervals) / len(intervals)
        hi = sum(b for _, b in intervals) / len(intervals)
        by_group[(ds, law, scope)].append((o_seed, lo, hi))
        by_pooled[(law, scope, o_seed)].append((lo, hi))

    summary: List[Dict[str, Any]] = []

    def _emit(ds_label: str, law: str, scope: str, seed_vals: List[Tuple[int, float, float]]) -> None:
        mids = [0.5 * (lo + hi) for _, lo, hi in seed_vals]
        n_pos = sum(1 for _, lo, _ in seed_vals if lo > 0.0)
        n_neg = sum(1 for _, _, hi in seed_vals if hi < 0.0)
        summary.append(
            {
                "dataset": ds_label,
                "orientation_law": law,
                "scope": scope,
                "seeds_verified": len(seed_vals),
                "mean_lower_pct": round(sum(lo for _, lo, _ in seed_vals) / len(seed_vals), 4),
                "mean_upper_pct": round(sum(hi for _, _, hi in seed_vals) / len(seed_vals), 4),
                "min_lower_pct": round(min(lo for _, lo, _ in seed_vals), 4),
                "max_upper_pct": round(max(hi for _, _, hi in seed_vals), 4),
                "std_midpoint_pct": round(statistics.stdev(mids), 4) if len(mids) >= 2 else 0.0,
                "seeds_strictly_fewer": n_pos,
                "seeds_strictly_more": n_neg,
            }
        )

    for (ds, law, scope), seed_vals in sorted(by_group.items()):
        _emit(ds, law, scope, seed_vals)

    pooled_groups = defaultdict(list)
    for (law, scope, o_seed), ds_intervals in sorted(by_pooled.items()):
        lo = sum(a for a, _ in ds_intervals) / len(ds_intervals)
        hi = sum(b for _, b in ds_intervals) / len(ds_intervals)
        pooled_groups[(law, scope)].append((o_seed, lo, hi))
    for (law, scope), seed_vals in sorted(pooled_groups.items()):
        _emit("ALL_DATASETS", law, scope, seed_vals)

    return summary


def _solve_one_job(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: solve & independently replay static + original for one (episode, law) pair."""
    import scipy.integrate  # noqa: F401
    import scipy.optimize  # noqa: F401

    proj = Path(task["project"]).resolve()
    if str(proj) not in sys.path:
        sys.path.insert(0, str(proj))

    from e16.model import Budget, digest, read_json, seed_for, write_json
    from e16.v30_solver import minimum
    from e16.v30_verify import min_replay

    cfg = read_json(Path(task["cfg_path"]))
    dest = Path(task["dest"])
    base = task["base"]
    seed = int(task["seed"])
    n = int(task["n"])

    sol: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_ok = True
    for mode_name in ("static", "original"):
        c_hash = task["models"][mode_name]
        case_obj = read_json(dest / "cases" / f"{c_hash}.json")
        job_id = digest(
            {
                "base": base,
                "mode": mode_name,
                "case_hash": c_hash,
                "config_sha256": task["cfg_sha"],
                "source_sha256": task["src_sha"],
                "solver_seconds": float(task["solver_seconds"]),
                "verify_seconds": float(task["verify_seconds"]),
                "kind": "paired_episode_orient_v3_fixed_dwell",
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
                and v_prev.get("solver_seconds") == float(task["solver_seconds"])
                and v_prev.get("verify_seconds") == float(task["verify_seconds"])
            ):
                sol[(mode_name, "point")] = r_prev["point"]
                sol[(mode_name, "generic_fixed")] = r_prev["generic_fixed"]
                continue

        job_dir.mkdir(parents=True, exist_ok=True)
        pt_res = minimum(
            case_obj, cfg, Budget(seconds=task["solver_seconds"]),
            seed_for(seed, base, mode_name, "point"), "point", lambda _: None,
        )
        try:
            min_replay(case_obj, pt_res, cfg, Budget(seconds=task["verify_seconds"]))
            pt_ok, pt_err = True, ""
        except Exception as exc:
            pt_ok, pt_err = False, f"{type(exc).__name__}: {exc}"

        gn_res = minimum(
            case_obj, cfg, Budget(seconds=task["solver_seconds"]),
            seed_for(seed, base, mode_name, "generic_fixed"), "generic_fixed", lambda _: None,
            point_parent=pt_res,
        )
        try:
            min_replay(case_obj, gn_res, cfg, Budget(seconds=task["verify_seconds"]))
            gn_ok, gn_err = True, ""
        except Exception as exc:
            gn_ok, gn_err = False, f"{type(exc).__name__}: {exc}"

        ok = bool(pt_ok and gn_ok)
        all_ok = all_ok and ok
        payload = {"point": pt_res, "generic_fixed": gn_res}
        write_json(res_file, payload)
        write_json(
            ver_file,
            {
                "status": "verified" if ok else "unverified",
                "case_hash": c_hash,
                "result_sha256": digest(payload),
                "solver_seconds": float(task["solver_seconds"]),
                "verify_seconds": float(task["verify_seconds"]),
                "point_ok": pt_ok,
                "generic_ok": gn_ok,
                "point_err": pt_err,
                "generic_err": gn_err,
            },
        )
        sol[(mode_name, "point")] = pt_res
        sol[(mode_name, "generic_fixed")] = gn_res

    demand_rows = []
    if all_ok:
        for sc in ("point", "generic_fixed"):
            L1, U1 = sol[("static", sc)]["lower"], sol[("static", sc)]["upper"]
            L2, U2 = sol[("original", sc)]["lower"], sol[("original", sc)]["upper"]
            demand_rows.append(
                {
                    "episode_id": task["episode_id"],
                    "episode_input_sha": task["episode_input_sha"],
                    "base": base,
                    "dataset": task["dataset"],
                    "n": n,
                    "episode": task["episode"],
                    "quantile": task["quantile"],
                    "orientation_seed": task["orientation_seed"],
                    "orientation_law": task["orientation_law"],
                    "multi_tail_frac": task["multi_tail_frac"],
                    "multi_head_frac": task["multi_head_frac"],
                    "total_hyperedges": task["total_hyperedges"],
                    "pair": "static__original",
                    "scope": sc,
                    "verified": True,
                    "left_lower": L1,
                    "left_upper": U1,
                    "right_lower": L2,
                    "right_upper": U2,
                    "lower": (L1 - U2) / n,
                    "upper": (U1 - L2) / n,
                }
            )
    return {
        "base": base,
        "episode_id": task["episode_id"],
        "orientation_law": task["orientation_law"],
        "verified": all_ok,
        "demand_rows": demand_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True, help="Path to Switching_Hypergraph_V37")
    ap.add_argument("--data-root", type=Path, required=True, help="Path to real Benson datasets directory")
    ap.add_argument("--dest", type=Path, required=True, help="Output directory (supports safe resume)")
    ap.add_argument("--config", type=Path, default=None, help="V37 formal config JSON")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 30], help="Resolvable sparse scales (default: 20 30)")
    ap.add_argument("--quantiles", nargs="+", type=float, default=[0.15, 0.35, 0.55, 0.75])
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--edges-per-node-window", type=float, default=2.0)
    ap.add_argument("--episode-multiplier", type=float, default=6.0)
    ap.add_argument("--binning", choices=["event_count_physical", "event_count", "equal_time"], default="event_count_physical")
    ap.add_argument("--solver-seconds", type=float, default=75.0)
    ap.add_argument("--verify-seconds", type=float, default=75.0)
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument(
        "--orientation-seeds", nargs="+", type=int, default=None,
        help="Optional list of orientation seeds for multi-seed sensitivity (defaults to [--seed])",
    )
    args = ap.parse_args()

    proj = args.project.resolve()
    sys.path.insert(0, str(proj))
    from e16.data import (
        DATASETS, build, canonical_dataset_name, dataset_source_family, file_sha,
        is_native_directed_dataset, read_events, resolve_dataset_root,
    )
    from e16.model import code_fingerprint, digest, dynamic_hash, read_json, seed_for, write_json
    from e16.story_networks import average
    from paper_suite.empirical_episode import grow_episode_subnetwork

    cfg_path = (args.config or (proj / "configs" / "v37_formal.json")).resolve()
    cfg = read_json(cfg_path)
    cfg_sha = digest(cfg)
    src_sha = digest({"core": code_fingerprint()["sha256"], "orientation_script": file_sha(__file__),
                      "episode_sampling": file_sha(Path(__file__).with_name("empirical_episode.py")),
                      "block_design": file_sha(Path(__file__).with_name("episode_master.py"))})
    args.data_root = resolve_dataset_root(args.data_root)
    ds_list = [canonical_dataset_name(d) for d in (args.datasets or list(DATASETS))]
    if len(set(ds_list)) != len(ds_list):
        ap.error("dataset identifiers must be unique after normalization")
    sources = {}

    dest = args.dest.resolve()
    (dest / "cases").mkdir(parents=True, exist_ok=True)
    (dest / "jobs").mkdir(parents=True, exist_ok=True)

    orient_seeds = args.orientation_seeds or [args.seed]
    if len(set(orient_seeds)) != len(orient_seeds):
        ap.error("orientation seeds must be unique")
    tasks: List[Dict[str, Any]] = []
    planned_episodes = []
    fixture = (args.data_root / "SYNTHETIC_FIXTURE_ONLY.txt").is_file()
    for ds in ds_list:
        events, nodes, source = read_events(args.data_root, ds)
        source["dataset"] = ds
        source["source_family"] = dataset_source_family(ds)
        sources[ds] = source
        ordered = sorted(events, key=lambda e: (Q(e["timestamp"]), e["id"]))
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
        for n in args.sizes:
            target_induced = int(math.ceil(args.edges_per_node_window * n * eff_windows))
            for blk in blocks_by_size[n]:
                q_idx = blk["block_index"]
                quant = blk["slot_start_frac"]
                ep_events = blk["events"]
                g_seed = seed_for(args.seed, ds, n, q_idx)
                episode_id = f"ep_{ds}_n{n}_q{q_idx}"
                ds_is_native = is_native_directed_dataset(ds)
                record = {
                    "episode_id": episode_id, "dataset": ds, "n": n,
                    "source_family": dataset_source_family(ds), "build_errors": {},
                    "planned_orientation_seeds": orient_seeds, "native_expected": ds_is_native,
                    "raw_block_sha256": blk["event_ids_sha256"], "raw_block_events": len(ep_events),
                }
                planned_episodes.append(record)
                snap_mode = bool(blk.get("snapshot_block_mode"))
                grown = grow_episode_subnetwork(
                    ep_events, n, g_seed,
                    min_distinct_timestamps=eff_windows if snap_mode else 1,
                )
                if grown is None:
                    record["build_errors"]["all"] = "no connected subnetwork"
                    continue
                sel_nodes, induced = grown
                induced_capped = cap_events_by_snapshot(induced, target_induced) if snap_mode else induced[:target_induced]
                episode_input_sha = digest([source, list(sel_nodes), induced_capped, eff_windows,
                                            args.binning, str(Q(eff_windows)), "integrated_occurrence_one"])
                record["episode_input_sha"] = episode_input_sha
                for o_seed in orient_seeds:
                  active_laws = tuple(ORIENTATION_LAWS)
                  if ds_is_native and o_seed == orient_seeds[0]:
                      active_laws = ("native_roles", *active_laws)
                  shared_seed = seed_for(o_seed, episode_id, "paired_roles_v2")
                  role_sets = matched_roles(induced_capped, shared_seed)
                  for law in active_laws:
                    base = f"{episode_id}_{law}" if len(orient_seeds) == 1 else f"{episode_id}_{law}_s{o_seed}"
                    try:
                        if law == "native_roles":
                            c_ori = build(
                                events=induced_capped,
                                nodes=set(sel_nodes),
                                source=source,
                                name=base,
                                L=eff_windows,
                                binning=args.binning,
                                orientation_seed=shared_seed,
                                orientation_law="native_roles",
                                total_duration=Q(eff_windows),
                                exposure="integrated_occurrence_one",
                                normalize_occurrence_parameters=True,
                                noninteraction_policy="retain_observations",
                                selected_nodes=list(sel_nodes),
                            )
                        else:
                            c_ori = build(
                                events=induced_capped,
                                nodes=set(sel_nodes),
                                source=source,
                                name=base,
                                L=eff_windows,
                                binning=args.binning,
                                orientation_seed=shared_seed,
                                orientation_law="native_roles", role_records=role_sets[law],
                                total_duration=Q(eff_windows),
                                exposure="integrated_occurrence_one",
                                normalize_occurrence_parameters=True,
                                noninteraction_policy="retain_observations",
                                selected_nodes=list(sel_nodes),
                            )
                    except ValueError as e:
                        if snap_mode and args.binning == "event_count_physical":
                            try:
                                kw = {"role_records": role_sets[law]} if law != "native_roles" else {}
                                c_ori = build(
                                    events=induced_capped,
                                    nodes=set(sel_nodes),
                                    source=source,
                                    name=base,
                                    L=eff_windows,
                                    binning="equal_time",
                                    orientation_seed=shared_seed,
                                    orientation_law="native_roles",
                                    total_duration=Q(eff_windows),
                                    exposure="integrated_occurrence_one",
                                    normalize_occurrence_parameters=True,
                                    noninteraction_policy="retain_observations",
                                    selected_nodes=list(sel_nodes),
                                    **kw,
                                )
                            except ValueError as e2:
                                record["build_errors"][f"{law}:{o_seed}"] = str(e2)
                                continue
                        else:
                            record["build_errors"][f"{law}:{o_seed}"] = str(e)
                            continue
                    if law != "native_roles":
                        c_ori["metadata"].update(orientation_law=law, orientation_is_observed=False,
                                                 role_persistence="paired_sampled_group_roles",
                                                 orientation_design="common_permutation_fixed_dyads_v2")
                    c_sta = average(c_ori)
                    models: Dict[str, str] = {}
                    for mode_name, case_obj in (("original", c_ori), ("static", c_sta)):
                        h = dynamic_hash(case_obj)
                        write_json(dest / "cases" / f"{h}.json", case_obj)
                        models[mode_name] = h

                    n_edges = sum(len(s) for s in c_ori["snapshots"])
                    n_mt = sum(1 for s in c_ori["snapshots"] for e in s if len(e["tail"]) >= 2)
                    n_mh = sum(1 for s in c_ori["snapshots"] for e in s if len(e["head"]) >= 2)
                    tasks.append(
                        {
                            "project": str(proj),
                            "cfg_path": str(cfg_path),
                            "cfg_sha": cfg_sha,
                            "src_sha": src_sha,
                            "dest": str(dest),
                            "seed": args.seed,
                            "episode_id": episode_id,
                            "episode_input_sha": episode_input_sha,
                            "base": base,
                            "dataset": ds,
                            "n": n,
                            "episode": q_idx,
                            "quantile": quant,
                            "orientation_seed": o_seed,
                            "orientation_law": law,
                            "models": models,
                            "total_hyperedges": n_edges,
                            "multi_tail_frac": round(n_mt / max(1, n_edges), 4),
                            "multi_head_frac": round(n_mh / max(1, n_edges), 4),
                            "solver_seconds": args.solver_seconds,
                            "verify_seconds": args.verify_seconds,
                        }
                    )

    print(f"Prepared {len(tasks)} paired (episode, orientation) tasks across {len(ds_list)} datasets.", flush=True)
    all_demand: List[Dict[str, Any]] = []
    verified_cnt = 0
    if args.workers <= 1:
        for t in tasks:
            res = _solve_one_job(t)
            verified_cnt += int(res["verified"])
            all_demand.extend(res["demand_rows"])
            print(f"  [{'verified' if res['verified'] else 'FAILED'}] {res['base']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_solve_one_job, t): t for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                verified_cnt += int(res["verified"])
                all_demand.extend(res["demand_rows"])
                print(f"  [{'verified' if res['verified'] else 'FAILED'}] {res['base']}", flush=True)

    # Always overwrite CSV (even with 0 rows) so stale outputs from prior runs never linger
    all_demand.sort(key=lambda r: (r["dataset"], r["n"], r["episode"], int(r["orientation_seed"]), r["orientation_law"], r["scope"]))
    out_csv = dest / "paired_orientation_demand.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DEMAND_FIELDNAMES)
        w.writeheader()
        if all_demand:
            w.writerows(all_demand)

    seed_summary = summarize_orientation_seeds(all_demand)
    seed_csv = dest / "paired_orientation_seed_summary.csv"
    if seed_summary:
        with seed_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(seed_summary[0].keys()))
            w.writeheader()
            w.writerows(seed_summary)
    else:
        seed_csv.write_text("", encoding="utf-8")

    write_json(
        dest / "manifest.json",
        {
            "mode": "VERIFIED_ONLY",
            "experiments": ["E6_paired_orientation"],
            "source_sha256": src_sha,
            "config_sha256": cfg_sha,
            "solver_seconds": float(args.solver_seconds),
            "verify_seconds": float(args.verify_seconds),
            "tasks_total": len(tasks),
            "tasks_verified": verified_cnt,
            "planned_episodes": planned_episodes,
            "planned_orientation_groups": sum(len(e["planned_orientation_seeds"]) for e in planned_episodes),
            "planned_native_episodes": sum(e["native_expected"] for e in planned_episodes),
            "data_sources": sources,
            "demand_scopes": ["point", "generic_fixed"],
            "orientation_design": "common_permutation_fixed_dyads_v2",
            "fixture_only": fixture,
            "output_sha256": {out_csv.name: file_sha(out_csv), seed_csv.name: file_sha(seed_csv)},
            "sizes": args.sizes,
            "orientation_laws": list(ORIENTATION_LAWS),
            "edges_per_node_window": args.edges_per_node_window,
        },
    )
    print(f"Done: {verified_cnt}/{len(tasks)} verified -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
