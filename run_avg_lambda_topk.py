#!/usr/bin/env python3
"""Incrementally add paired time-averaged Lambda (thac_static) to an existing updated_topk archive.

Reuses 100% of existing verified rank records (1,946 records across 139 episodes and 7 metrics)
without recomputing them. Only evaluates `thac_static` on the exact same frozen case JSONs,
with identical seeds (20261209), Monte Carlo draw count (64), optional fraction (0.25),
and 10-s candidate/replay limits. Existing receipts are retained unchanged.
Replay every merged record only when --verify-all is requested.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _eval_one_static(job) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Worker: evaluate ONLY `thac_static` on one frozen episode and return (row, receipt)."""
    ref, case_path, cfg_path, out_dir, settings = job
    case_id, dataset_name = ref['case_id'], ref['dataset']
    from e16.model import digest, read_json, write_json
    from paper_suite.evaluate_topk_accessibility import evaluate_case_topk, verify_rank_record

    case = read_json(case_path)
    cfg = read_json(cfg_path)
    ordered = read_json(out_dir / "rank_records" / f"{ref['record_sha256']}.json")
    drivers = json.loads(ref["drivers"])
    keys = ("case_id", "case_sha256", "case_metadata_sha256", "metric", "scope")
    if (digest(ordered) != ref["record_sha256"]
            or any(ordered.get(k) != ref[k] for k in keys)
            or ordered.get("replicate") != 0 or ordered.get("drivers") != drivers):
        raise ValueError(f"Ordered receipt identity mismatch for {case_id}")
    rank = ordered["rank_record"]
    if (rank["lower"], rank["upper"]) != (int(ref["rho_lower"]), int(ref["rho_upper"])):
        raise ValueError(f"Ordered receipt bounds mismatch for {case_id}")
    checkpoint = out_dir / "checkpoints" / f"{ref['case_metadata_sha256']}.json"
    if checkpoint.exists():
        stored = read_json(checkpoint)
        row = stored["row"]
        receipt = read_json(out_dir / "rank_records" / f"{row['record_sha256']}.json")
        if (digest(receipt) != row["record_sha256"] or row["case_id"] != case_id
                or row["metric"] != "thac_static" or receipt["metric"] != "thac_static"
                or any(receipt[k] != row[k] for k in keys if k != "metric")
                or receipt["case_metadata_sha256"] != ref["case_metadata_sha256"]
                or receipt["case_sha256"] != ref["case_sha256"]
                or receipt["drivers"] != json.loads(row["drivers"])
                or (receipt["rank_record"]["lower"], receipt["rank_record"]["upper"])
                   != (int(row["rho_lower"]), int(row["rho_upper"]))
                or int(row["verified_replay"]) != 1
                or not verify_rank_record(receipt["rank_record"], settings["replay_seconds"],
                                          int(row["driver_count"]), case=case,
                                          drivers=receipt["drivers"], scope=settings["scope"])):
            raise ValueError(f"Invalid checkpoint for {case_id}")
        return row, receipt
    receipts: List[Dict[str, Any]] = []

    def _capture(receipt: Dict[str, Any]) -> None:
        write_json(out_dir / "rank_records" / f"{digest(receipt)}.json", receipt)
        receipts.append(receipt)

    rows = evaluate_case_topk(
        case,
        cfg,
        case_id=case_id,
        dataset=dataset_name,
        top_k=settings["top_k"],
        optional_fraction=settings["optional_fraction"],
        metrics=("thac_static",),
        scope=settings["scope"],
        candidate_seconds=settings["candidate_seconds"],
        replay_seconds=settings["replay_seconds"],
        feature_seconds=settings["feature_seconds"],
        seed=settings["seed"],
        random_draws=settings["random_draws"],
        thac_draws=settings["thac_draws"],
        on_record=_capture,
        reusable_ranks={tuple(drivers): rank},
    )
    if len(rows) != 1 or len(receipts) != 1:
        raise RuntimeError(f"Expected 1 thac_static row/receipt for {case_id}, got {len(rows)}/{len(receipts)}")
    if int(rows[0]["verified_replay"]) != 1:
        raise RuntimeError(f"Replay verification failed for {case_id}: {rows[0]['replay_status']}")
    write_json(checkpoint, {"row": rows[0]})
    return rows[0], receipts[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True,
                    help="Existing verified updated_topk archive directory (read-only)")
    ap.add_argument("--out", type=Path, required=True,
                    help="New output directory for merged 8-metric archive (e.g. updated_topk_with_avg)")
    ap.add_argument("--config", type=Path, default=_ROOT / "configs/v37_formal.json",
                    help="Solver config JSON (default: configs/v37_formal.json)")
    ap.add_argument("--workers", type=int, default=6,
                    help="Parallel single-threaded worker processes")
    ap.add_argument("--verify-all", action="store_true",
                    help="Replay ALL merged records (2,085); by default verifies all 139 new records + SHA-256 of existing")
    ap.add_argument("--preflight", action="store_true",
                    help="Check the frozen inputs and archive roster, then exit without running the solver")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse and replay completed case checkpoints in this output directory")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["V31_NO_CACHE"] = "1"
    for var in ("V32_CACHE_DIR", "V31_PENDING_DIR", "E16_V37_LEDGER"):
        os.environ.pop(var, None)

    from e16.model import code_fingerprint, digest, dynamic_hash, read_json, write_json
    from paper_suite.evaluate_topk_accessibility import (
        _file_sha256,
        _write_csv,
        replay_output,
        summarize_paired_by_source,
        summarize_topk_accessibility,
    )

    src = args.source.resolve(strict=True)
    out = args.out.resolve()
    cfg_path = args.config.resolve(strict=True)
    if src == out or src in out.parents or out in src.parents:
        ap.error("--out must be outside the source archive and its ancestors")
    if not (args.resume or args.preflight) and out.exists() and any(out.iterdir()):
        ap.error("--out must be new or empty unless --resume is set")

    src_manifest = read_json(src / "topk_accessibility_manifest.json")
    if src_manifest.get("protocol") != "pnas_topk_rank_replay_v2" or src_manifest.get("scope") != "point":
        raise ValueError("Expected a point-scope TOP-K archive")
    if _file_sha256(cfg_path) != src_manifest["config_sha256"]:
        raise ValueError("Solver config SHA-256 differs from the source archive")
    src_settings = dict(src_manifest["settings"])
    # Ensure exact nominal settings matching the archived run
    settings = {
        "top_k": src_settings["top_k"],
        "optional_fraction": float(src_settings["optional_fraction"]),
        "scope": str(src_settings["scope"]),
        "candidate_seconds": float(src_settings["candidate_seconds"]),
        "replay_seconds": float(src_settings["replay_seconds"]),
        "feature_seconds": float(src_settings["feature_seconds"]),
        "seed": int(src_settings["seed"]),
        "random_draws": int(src_settings["random_draws"]),
        "thac_draws": int(src_settings["thac_draws"]),
    }

    # 1. Verify source manifest file checksums before reusing
    for fname, expected_sha in src_manifest["outputs_sha256"].items():
        if Path(fname).name != fname or _file_sha256(src / fname) != expected_sha:
            raise ValueError(f"Source archive checksum mismatch on {fname}; aborting reuse")

    with (src / "topk_accessibility_cases.csv").open(newline="", encoding="utf-8") as fh:
        existing_rows = list(csv.DictReader(fh))
    with (src / "topk_accessibility_coverage.csv").open(newline="", encoding="utf-8") as fh:
        existing_cov = list(csv.DictReader(fh))

    if any(r["metric"] == "thac_static" for r in existing_rows):
        ap.error("Source archive already contains thac_static rows")

    metrics = src_settings["metrics"]
    expected_draws = {(m, j) for m in metrics
                      for j in range(settings["random_draws"] if m == "random" else 1)}
    counts = Counter((r["case_id"], r["metric"], int(r["replicate"])) for r in existing_rows)
    ref_row_by_case = {r["case_id"]: r for r in existing_rows if r["metric"] == "thac_forward"}
    if (len(ref_row_by_case) != src_manifest["cases_evaluated"]
            or len(existing_rows) != src_manifest["verified_rank_records"]
            or len(existing_cov) != src_manifest["planned_cases"]
            or len({r["case_id"] for r in existing_cov}) != len(existing_cov)
            or not set(ref_row_by_case) <= {r["case_id"] for r in existing_cov}
            or set(counts) != {(cid, m, j) for cid in ref_row_by_case for m, j in expected_draws}
            or any(count != 1 for count in counts.values())):
        raise ValueError("The source archive roster does not match its manifest")
    parity_keys = ("n", "case_sha256", "case_metadata_sha256", "dataset", "scope",
                   "mandatory_count", "optional_count", "top_k", "driver_count")
    for row in existing_rows:
        ref = ref_row_by_case[row["case_id"]]
        if (int(row["verified_replay"]) != 1 or row["scope"] != "point"
                or any(row[k] != ref[k] for k in parity_keys)
                or not re.fullmatch(r"[0-9a-f]{64}", row["record_sha256"])
                or not (src / "rank_records" / f"{row['record_sha256']}.json").is_file()):
            raise ValueError(f"Invalid source rank row for {row['case_id']} / {row['metric']}")
    jobs = []
    for cid, ref in sorted(ref_row_by_case.items()):
        meta_sha, dyn_sha = ref["case_metadata_sha256"], ref["case_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", meta_sha):
            raise ValueError(f"Invalid case hash for {cid}")
        cpath = src / "cases" / f"{meta_sha}.json"
        c = read_json(cpath)
        if digest(c) != meta_sha or dynamic_hash(c) != dyn_sha:
            raise ValueError(f"Case SHA-256 mismatch for {cid}")
        jobs.append((ref, cpath, cfg_path, out, settings))
    if args.preflight:
        print(f"Preflight passed: {len(jobs)} cases, {len(existing_rows)} source rank rows and matching config")
        return 0

    import paper_suite.evaluate_topk_accessibility as eta_mod
    import paper_suite.order_features as order_mod
    runner_files = (Path(__file__), Path(eta_mod.__file__), Path(order_mod.__file__))
    provenance = {
        "source_manifest_sha256": _file_sha256(src / "topk_accessibility_manifest.json"),
        "config_sha256": _file_sha256(cfg_path),
        "core_sha256": code_fingerprint()["sha256"],
        "scripts": {f.name: _file_sha256(f) for f in runner_files},
    }
    checkpoint_manifest = out / "avg_lambda_run.json"
    if args.resume and out.exists() and any(out.iterdir()):
        if not checkpoint_manifest.is_file() or read_json(checkpoint_manifest) != provenance:
            raise ValueError("Resume inputs or code differ from the original run")
    else:
        out.mkdir(parents=True, exist_ok=True)
        write_json(checkpoint_manifest, provenance)
    shutil.copytree(src / "cases", out / "cases", dirs_exist_ok=True)
    shutil.copytree(src / "rank_records", out / "rank_records", dirs_exist_ok=True)

    print(f"[avg_lambda_topk] Reusing {len(existing_rows)} verified records across {len(jobs)} cases; "
          f"computing ONLY thac_static with {args.workers} workers...", flush=True)

    new_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_one_static, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            row, _ = fut.result()
            new_rows.append(row)
            if idx % 20 == 0 or idx == len(jobs):
                exact_cnt = sum(int(r["exact_certified"]) for r in new_rows)
                print(f"[avg_lambda_topk] {idx}/{len(jobs)} done (exact={exact_cnt}/{idx})", flush=True)

    # Assert exact CSV schema and per-case structural parity before merging
    new_rows_by_case = {r["case_id"]: r for r in new_rows}
    if len(new_rows) != len(jobs) or new_rows_by_case.keys() != ref_row_by_case.keys():
        raise ValueError("New ranking does not cover the frozen cohort exactly")
    if existing_rows and new_rows:
        if list(existing_rows[0].keys()) != list(new_rows[0].keys()):
            raise ValueError("Column schema mismatch between existing_rows and new thac_static rows")
    parity_keys = ("n", "case_sha256", "case_metadata_sha256", "dataset", "scope",
                   "mandatory_count", "optional_count", "top_k", "driver_count")
    for cid, new_r in new_rows_by_case.items():
        ref = ref_row_by_case[cid]
        for k in parity_keys:
            if str(new_r[k]) != str(ref[k]):
                raise ValueError(f"Parity mismatch on {cid}.{k}: new={new_r[k]} vs ref={ref[k]}")

    merged_rows = list(existing_rows) + [new_rows_by_case[cid] for cid in sorted(new_rows_by_case)]

    # Update coverage verified_records counts (+1 per evaluated case)
    merged_cov: List[Dict[str, Any]] = []
    for row in existing_cov:
        r = dict(row)
        if r["case_id"] in new_rows_by_case:
            r["verified_records"] = int(r["verified_records"]) + int(new_rows_by_case[r["case_id"]]["verified_replay"])
        merged_cov.append(r)

    all_metrics = list(src_settings.get("metrics", []))
    if "thac_static" not in all_metrics:
        all_metrics.append("thac_static")
    merged_settings = dict(settings, metrics=all_metrics)

    summary_rows = summarize_topk_accessibility(
        merged_rows,
        reference_metrics=("union_hyperdegree", "thac_static", "random"),
        planned_cases=len(merged_cov),
        common_metrics=all_metrics,
    )
    paired_rows = summarize_paired_by_source(merged_rows, merged_cov)

    csv_tables = {
        "topk_accessibility_cases.csv": merged_rows,
        "topk_accessibility_summary.csv": summary_rows,
        "topk_accessibility_paired.csv": paired_rows,
        "topk_accessibility_coverage.csv": merged_cov,
    }
    for filename, table in csv_tables.items():
        _write_csv(out / filename, table)

    import paper_suite.evaluate_topk_accessibility as eta_mod
    write_json(out / "topk_accessibility_manifest.json", {
        "protocol": "pnas_topk_rank_replay_v2",
        "config": str(cfg_path),
        "config_sha256": _file_sha256(cfg_path),
        "source_sha256": digest({"core": code_fingerprint()["sha256"], "topk": _file_sha256(Path(eta_mod.__file__))}),
        "episode_plan_sha256": src_manifest.get("episode_plan_sha256"),
        "reused_source_manifest_sha256": _file_sha256(src / "topk_accessibility_manifest.json"),
        "fixture_only": src_manifest.get("fixture_only"),
        "correction": src_manifest.get("correction"),
        "avg_lambda_run": provenance,
        "planned_cases": len(merged_cov),
        "cases_evaluated": len(jobs),
        "verified_rank_records": sum(int(r["verified_records"]) for r in merged_cov),
        "settings": merged_settings,
        "scope": settings["scope"],
        "outputs_sha256": {filename: _file_sha256(out / filename) for filename in csv_tables},
    })

    if args.verify_all:
        checked = replay_output(out, settings["replay_seconds"])
        print(f"[avg_lambda_topk] Full independent replay passed: {checked} records verified.", flush=True)

    print(f"\n=== Strategy Summary ({len(summary_rows)} metrics, {len(jobs)} episodes) ===")
    for s in summary_rows:
        print(f"  {s['metric']:26s}  [{s['mean_rho_lower_pct']:6.2f}, {s['mean_rho_upper_pct']:6.2f}]%  "
              f"(exact={s['exact_rate_pct']:5.1f}%, vs_avg=[{s.get('gain_vs_thac_static_lower_pp')}, "
              f"{s.get('gain_vs_thac_static_upper_pp')}] pp)")

    print("\n=== Key Paired Contrasts: thac_forward (Lambda_sw) vs thac_static (Lambda_avg) ===")
    for p in paired_rows:
        if p["baseline"] == "thac_static" and p["level"] in ("all", "direction"):
            print(f"  {p['level']:10s} | {p['group']:20s} | n={p['paired_cases']:3d} | "
                  f"[{p['gain_lower_pp']:+.2f}, {p['gain_upper_pp']:+.2f}] pp | "
                  f"W/L/T/U={p['wins']}/{p['losses']}/{p['ties']}/{p['unresolved_pairs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
