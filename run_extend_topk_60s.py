#!/usr/bin/env python3
"""Targeted 60-s rank-certification extension for unresolved empirical TOP-K records.

Design principles (strictly monotone & non-destructive):
1. Never modifies the source archive (`--source`, e.g. `updated_topk_with_avg`).
2. Keeps all frozen cases, selected driver sets, seeds, and already-exact records
   100% unchanged.
3. Identifies unresolved rows (`rho_lower < rho_upper`) among the target metrics
   (default: the 5 core Fig. 4 methods; pass `--metrics all` for all 8), and
   deduplicates by `(case_id, drivers)` so identical driver sets selected by
   multiple methods are certified only once.
4. Re-runs `rank_eval` + `verify_rank_record_detailed` at `--candidate-seconds 60`
   and takes the exact interval intersection:
       merged_lo = max(old_lo, new_lo),   merged_hi = min(old_hi, new_hi)
   preserving both old and new receipts and logging every update in
   `extension_60s_audit.csv`.
5. Recomputes `topk_accessibility_cases.csv`, `topk_accessibility_summary.csv`,
   `topk_accessibility_paired.csv`, and prints a Before (10 s) vs. After (60 s)
   exact-rational outward-rounded comparison (separating Native bio 60 vs.
   SoCal proxy 12).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

CORE_METRICS: Tuple[str, ...] = (
    "thac_forward",
    "thac_static",
    "temporal_broadcast_ratio",
    "net_exposure",
    "union_hyperdegree",
)


def _outward_floor_2dp(frac: Fraction) -> float:
    return math.floor(frac * 100) / 100.0


def _outward_ceil_2dp(frac: Fraction) -> float:
    return math.ceil(frac * 100) / 100.0


def _certify_one_job(job: Tuple[Any, ...]) -> Dict[str, Any]:
    """Worker: run 60-s rank_eval + independent replay for one unique (case_id, drivers)."""
    (
        job_key,
        case_id,
        meta_sha,
        dyn_sha,
        drivers,
        old_lo,
        old_hi,
        case_path,
        cfg_path,
        out_dir,
        settings,
    ) = job

    from e16.model import Budget, digest, read_json, seed_for, write_json
    from e16.v30_solver import rank_eval
    from paper_suite.evaluate_topk_accessibility import verify_rank_record_detailed

    ckpt_path = out_dir / "checkpoints_60s" / f"{job_key}.json"
    if ckpt_path.is_file():
        return read_json(ckpt_path)

    c = read_json(case_path)
    cfg = read_json(cfg_path)
    n = int(c["n"])
    cand_sec = float(settings["candidate_seconds"])
    replay_sec = float(settings["replay_seconds"])
    scope = str(settings["scope"])
    seed = int(settings["seed"])

    eval_cfg = dict(cfg)
    eval_cfg["candidate_seconds"] = cand_sec

    t0 = time.monotonic()
    rec = rank_eval(
        c,
        drivers,
        eval_cfg,
        Budget(seconds=max(cand_sec * 1.5, cand_sec + 5.0)),
        scope=scope,
        seed=seed_for(seed, case_id, "extend60s", tuple(drivers), "rank"),
    )
    elapsed = time.monotonic() - t0
    verified, replay_status, proof_count = verify_rank_record_detailed(
        rec, replay_sec, len(drivers), case=c, drivers=drivers, scope=scope
    )

    if verified:
        cand_lo, cand_hi = int(rec["lower"]), int(rec["upper"])
        merged_lo = max(old_lo, cand_lo)
        merged_hi = min(old_hi, cand_hi)
        if merged_lo > merged_hi:
            raise ValueError(
                f"Contradictory bounds on {case_id} drivers={drivers}: "
                f"old=[{old_lo},{old_hi}] vs new=[{cand_lo},{cand_hi}]"
            )
    else:
        cand_lo, cand_hi = len(drivers), n
        merged_lo, merged_hi = old_lo, old_hi

    receipt = {
        "case_id": case_id,
        "case_sha256": dyn_sha,
        "case_metadata_sha256": meta_sha,
        "metric": "extend60s_shared",
        "replicate": 0,
        "scope": scope,
        "drivers": drivers,
        "rank_record": rec,
    }
    new_sha = digest(receipt)
    write_json(out_dir / "rank_records" / f"{new_sha}.json", receipt)

    out_obj = {
        "job_key": job_key,
        "case_id": case_id,
        "drivers": drivers,
        "old_lo": old_lo,
        "old_hi": old_hi,
        "cand_lo": cand_lo,
        "cand_hi": cand_hi,
        "merged_lo": merged_lo,
        "merged_hi": merged_hi,
        "verified": int(verified),
        "replay_status": replay_status,
        "proof_count": int(proof_count),
        "upper_proof": rec.get("upper_proof") or "ambient",
        "elapsed_seconds": round(elapsed, 4),
        "new_record_sha256": new_sha,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(ckpt_path, out_obj)
    return out_obj


def _exact_paired_table(rows: Sequence[Dict[str, Any]], baseline: str) -> List[Tuple[str, int, float, float, int, int, int, int]]:
    """Compute exact Fraction paired bounds (strict outward rounding) across key strata."""
    by_cm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        if int(r.get("replicate", 0)) == 0:
            by_cm[(r["case_id"], r["metric"])] = r

    case_ids = sorted({cid for cid, m in by_cm if m == "thac_forward" and (cid, baseline) in by_cm})

    def _strata(r: Dict[str, Any]) -> List[str]:
        ds = str(r.get("dataset_group") or r.get("dataset") or "")
        native = int(r.get("native_direction", 0)) == 1
        out = ["All (139)"]
        if native:
            out.append("Native all (72)")
            if "SoCal" in ds or "socal" in ds.lower():
                out.append("SoCal proxy (12)")
            else:
                out.append("Native bio (60)")
        else:
            out.append("Assigned (67)")
        return out

    buckets: Dict[str, List[Tuple[Fraction, Fraction, str]]] = defaultdict(list)
    for cid in case_ids:
        rf = by_cm[(cid, "thac_forward")]
        rb = by_cm[(cid, baseline)]
        n = int(rf["n"])
        df = tuple(json.loads(rf["drivers"]))
        db = tuple(json.loads(rb["drivers"]))
        if df == db:
            dlo = Fraction(0)
            dhi = Fraction(0)
            outcome = "tie"
        else:
            flo, fhi = int(rf["rho_lower"]), int(rf["rho_upper"])
            blo, bhi = int(rb["rho_lower"]), int(rb["rho_upper"])
            dlo = Fraction(100 * (flo - bhi), n)
            dhi = Fraction(100 * (fhi - blo), n)
            if dlo > 0:
                outcome = "win"
            elif dhi < 0:
                outcome = "loss"
            elif dlo == 0 and dhi == 0:
                outcome = "tie"
            else:
                outcome = "unresolved"
        for st in _strata(rf):
            buckets[st].append((dlo, dhi, outcome))

    order = ["Native bio (60)", "SoCal proxy (12)", "Native all (72)", "Assigned (67)", "All (139)"]
    results = []
    for st in order:
        items = buckets.get(st, [])
        if not items:
            continue
        k = len(items)
        mean_lo = sum((x[0] for x in items), Fraction(0)) / k
        mean_hi = sum((x[1] for x in items), Fraction(0)) / k
        w = sum(x[2] == "win" for x in items)
        l = sum(x[2] == "loss" for x in items)
        t = sum(x[2] == "tie" for x in items)
        u = sum(x[2] == "unresolved" for x in items)
        results.append((st, k, _outward_floor_2dp(mean_lo), _outward_ceil_2dp(mean_hi), w, l, t, u))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=_ROOT / "updated_topk_with_avg",
                    help="Existing verified 8-metric archive directory (read-only)")
    ap.add_argument("--out", type=Path, default=_ROOT / "updated_topk_with_avg_60s",
                    help="New output directory for 60-s intersected archive")
    ap.add_argument("--config", type=Path, default=_ROOT / "configs/v37_formal.json",
                    help="Solver config JSON")
    ap.add_argument("--candidate-seconds", type=float, default=60.0,
                    help="Extended rank_eval candidate time limit (default: 60.0 s)")
    ap.add_argument("--replay-seconds", type=float, default=60.0,
                    help="Extended independent replay time limit (default: 60.0 s)")
    ap.add_argument("--metrics", nargs="+", default=list(CORE_METRICS),
                    help="Metrics to extend (default: 5 core Fig. 4 metrics; pass 'all' for all metrics)")
    ap.add_argument("--workers", type=int, default=6,
                    help="Parallel single-threaded worker processes")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse completed checkpoints in --out/checkpoints_60s/")
    ap.add_argument("--preflight", action="store_true",
                    help="Inspect unresolved job counts and exit without running solver")
    args = ap.parse_args()

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["V31_NO_CACHE"] = "1"
    for var in ("V32_CACHE_DIR", "V31_PENDING_DIR", "E16_V37_LEDGER"):
        os.environ.pop(var, None)

    from e16.model import digest, dynamic_hash, read_json, write_json
    from paper_suite.evaluate_topk_accessibility import (
        _file_sha256,
        _write_csv,
        summarize_paired_by_source,
        summarize_topk_accessibility,
    )

    src = args.source.resolve(strict=True)
    out = args.out.resolve()
    cfg_path = args.config.resolve(strict=True)
    if src == out or src in out.parents or out in src.parents:
        ap.error("--out must be outside --source and its ancestors")
    if not (args.resume or args.preflight) and out.exists() and any(out.iterdir()):
        ap.error("--out must be new or empty unless --resume is set")

    manifest = read_json(src / "topk_accessibility_manifest.json")
    src_settings = dict(manifest["settings"])
    with (src / "topk_accessibility_cases.csv").open(newline="", encoding="utf-8") as fh:
        orig_rows = list(csv.DictReader(fh))
    with (src / "topk_accessibility_coverage.csv").open(newline="", encoding="utf-8") as fh:
        orig_cov = list(csv.DictReader(fh))

    all_metrics = list(src_settings.get("metrics", []))
    target_metrics = set(all_metrics) if args.metrics == ["all"] else set(args.metrics)

    # Deduplicate unresolved (case_id, drivers) across target metrics
    # Also tighten old_lo/old_hi across any duplicate (case_id, drivers) already present
    best_existing: Dict[Tuple[str, Tuple[int, ...]], Tuple[int, int]] = {}
    for r in orig_rows:
        key = (r["case_id"], tuple(json.loads(r["drivers"])))
        lo, hi = int(r["rho_lower"]), int(r["rho_upper"])
        if key in best_existing:
            plo, phi = best_existing[key]
            best_existing[key] = (max(lo, plo), min(hi, phi))
        else:
            best_existing[key] = (lo, hi)

    unique_jobs: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    affected_rows = 0
    for r in orig_rows:
        if r["metric"] not in target_metrics:
            continue
        drivers_tup = tuple(json.loads(r["drivers"]))
        key = (r["case_id"], drivers_tup)
        lo, hi = best_existing[key]
        if lo < hi:
            affected_rows += 1
            if key not in unique_jobs:
                meta_sha = r["case_metadata_sha256"]
                dyn_sha = r["case_sha256"]
                cpath = src / "cases" / f"{meta_sha}.json"
                if not cpath.is_file():
                    raise FileNotFoundError(f"Missing frozen case JSON: {cpath}")
                c_obj = read_json(cpath)
                if digest(c_obj) != meta_sha or dynamic_hash(c_obj) != dyn_sha:
                    raise ValueError(f"Case hash mismatch for {r['case_id']}")
                unique_jobs[key] = {
                    "case_id": r["case_id"],
                    "meta_sha": meta_sha,
                    "dyn_sha": dyn_sha,
                    "drivers": list(drivers_tup),
                    "old_lo": lo,
                    "old_hi": hi,
                    "case_path": cpath,
                }

    print(
        f"[extend_60s] Target metrics ({len(target_metrics)}): {sorted(target_metrics)}\n"
        f"[extend_60s] Unresolved rows: {affected_rows} -> {len(unique_jobs)} unique (case_id, drivers) jobs\n"
        f"[extend_60s] Worst-case wall time at {args.workers} workers: "
        f"~{len(unique_jobs) * args.candidate_seconds / max(1, args.workers) / 60.0:.1f} min "
        f"(typically much faster)",
        flush=True,
    )
    if args.preflight:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "cases", out / "cases", dirs_exist_ok=True)
    shutil.copytree(src / "rank_records", out / "rank_records", dirs_exist_ok=True)

    run_settings = {
        "candidate_seconds": float(args.candidate_seconds),
        "replay_seconds": float(args.replay_seconds),
        "scope": str(src_settings["scope"]),
        "seed": int(src_settings["seed"]),
    }

    job_list = []
    for (cid, d_tup), info in sorted(unique_jobs.items()):
        job_key = digest({"case_id": cid, "drivers": list(d_tup), "cand_s": args.candidate_seconds})[:24]
        job_list.append(
            (
                job_key,
                cid,
                info["meta_sha"],
                info["dyn_sha"],
                info["drivers"],
                info["old_lo"],
                info["old_hi"],
                info["case_path"],
                cfg_path,
                out,
                run_settings,
            )
        )

    results_by_key: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    done = 0
    tightened_jobs = 0
    exact_newly = 0
    t_start = time.monotonic()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_certify_one_job, j): j for j in job_list}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            k = (res["case_id"], tuple(res["drivers"]))
            results_by_key[k] = res
            imp = (res["merged_lo"] > res["old_lo"]) or (res["merged_hi"] < res["old_hi"])
            if imp:
                tightened_jobs += 1
            if res["merged_lo"] == res["merged_hi"]:
                exact_newly += 1
            if done % 10 == 0 or done == len(job_list):
                print(
                    f"[extend_60s] {done}/{len(job_list)} done "
                    f"(tightened={tightened_jobs}, newly_exact={exact_newly}, "
                    f"elapsed={time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    # Apply monotone intersection back to ALL matching rows (exact same drivers on same case)
    updated_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    for r in orig_rows:
        nr = dict(r)
        key = (r["case_id"], tuple(json.loads(r["drivers"])))
        if key in results_by_key:
            res = results_by_key[key]
            n = int(r["n"])
            old_lo, old_hi = int(r["rho_lower"]), int(r["rho_upper"])
            mlo, mhi = int(res["merged_lo"]), int(res["merged_hi"])
            changed = (mlo > old_lo) or (mhi < old_hi)
            if changed:
                nr["rho_lower"] = mlo
                nr["rho_upper"] = mhi
                nr["rho_lower_pct"] = round(100.0 * mlo / n, 4)
                nr["rho_upper_pct"] = round(100.0 * mhi / n, 4)
                nr["exact_certified"] = int(mlo == mhi)
                nr["full_rank_certified"] = int(mlo == n)
                if mlo == res["cand_lo"] and mhi == res["cand_hi"] and res["verified"]:
                    nr["record_sha256"] = res["new_record_sha256"]
                    nr["upper_proof"] = res["upper_proof"]
                    nr["proof_count"] = res["proof_count"]
                    nr["replay_status"] = res["replay_status"]
                else:
                    # One bound came from the 10-s receipt and the other from the 60-s receipt
                    nr["replay_status"] = "intersected_10s_60s"
            audit_rows.append(
                {
                    "case_id": r["case_id"],
                    "metric": r["metric"],
                    "drivers": r["drivers"],
                    "old_lo": old_lo,
                    "old_hi": old_hi,
                    "cand_lo": res["cand_lo"],
                    "cand_hi": res["cand_hi"],
                    "merged_lo": mlo,
                    "merged_hi": mhi,
                    "tightened": int(changed),
                    "old_record_sha256": r["record_sha256"],
                    "new_record_sha256": res["new_record_sha256"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    "replay_status": res["replay_status"],
                }
            )
        updated_rows.append(nr)

    summary_rows = summarize_topk_accessibility(
        updated_rows,
        reference_metrics=("union_hyperdegree", "thac_static", "random"),
        planned_cases=len(orig_cov),
        common_metrics=all_metrics,
    )
    paired_rows = summarize_paired_by_source(updated_rows, orig_cov)

    csv_tables = {
        "topk_accessibility_cases.csv": updated_rows,
        "topk_accessibility_summary.csv": summary_rows,
        "topk_accessibility_paired.csv": paired_rows,
        "topk_accessibility_coverage.csv": orig_cov,
        "extension_60s_audit.csv": audit_rows,
    }
    for fname, table in csv_tables.items():
        _write_csv(out / fname, table)

    new_manifest = dict(manifest)
    new_manifest["extension_60s"] = {
        "source_dir": str(src),
        "source_manifest_sha256": _file_sha256(src / "topk_accessibility_manifest.json"),
        "candidate_seconds": args.candidate_seconds,
        "replay_seconds": args.replay_seconds,
        "target_metrics": sorted(target_metrics),
        "unique_jobs_evaluated": len(job_list),
        "jobs_tightened": tightened_jobs,
        "jobs_newly_exact": exact_newly,
    }
    new_manifest["outputs_sha256"] = {f: _file_sha256(out / f) for f in csv_tables}
    write_json(out / "topk_accessibility_manifest.json", new_manifest)

    print("\n================ BEFORE (10 s) vs AFTER (60 s) — EXACT OUTWARD-ROUNDED ================")
    for base in ("thac_static", "temporal_broadcast_ratio", "net_exposure", "union_hyperdegree"):
        before = {x[0]: x for x in _exact_paired_table(orig_rows, base)}
        after = {x[0]: x for x in _exact_paired_table(updated_rows, base)}
        print(f"\n--- Switching Lambda vs {base} ---")
        for st in ("Native bio (60)", "SoCal proxy (12)", "Native all (72)", "Assigned (67)", "All (139)"):
            if st not in after:
                continue
            _, k, blo, bhi, bw, bl, bt, bu = before[st]
            _, _, alo, ahi, aw, al, at, au = after[st]
            print(
                f"  {st:17s} | 10s: [{blo:+6.2f}, {bhi:+6.2f}] ({bw}/{bl}/{bt}/{bu}) "
                f"-> 60s: [{alo:+6.2f}, {ahi:+6.2f}] ({aw}/{al}/{at}/{au})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())