"""Production resumable runner for Fig. 4A unified point-scope rerun (120-pair pilot or 960-pair full).

Features:
  - Unified point scope: identical hyperedges, weights, dwell times, and duration-weighted time average.
  - Uses configs/v37_terminal_cuts_safe.json (joint activation + zero_entry + differential_lock cuts + sched_safe).
  - Sign-determination early stopping: stops once [L_avg - U_sw, U_avg - L_sw] excludes zero or both arms close.
  - Tiered wall-clock budgets by network size n (configurable via --budget-scale for fast servers).
  - Per-pair JSON checkpointing (--resume) and 100% independent e16.v30_verify.min_replay() verification.
  - Explicit left_status / right_status provenance columns (no silent default fallback).

Usage (from Switching_Hypergraph_Simulation_v43_PNAS root):
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    # 120-pair stratified acceptance pilot:
    python3 -m paper_suite.fig4a_point_rerun --mode pilot120 --output out_fig4a_120 --workers 8 --resume
    # Full 960-pair formal run (recommended on multi-core server):
    python3 -m paper_suite.fig4a_point_rerun --mode full960 --output out_fig4a_960 --workers 16 --budget-scale 2.0 --resume
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

from e16.model import Budget, dynamic_hash, seed_for, validate
from e16.story_networks import average, controlled_case, integrated_terms
from e16.v30_solver import minimum
from e16.v30_verify import min_replay


def sign_status(la: int, ua: int, ls: int, us: int) -> str:
    if la > us:
        return "avg_gt_sw"
    if ua < ls:
        return "sw_gt_avg"
    if la == ua == ls == us:
        return "equal_exact"
    return "unresolved"


def tiered_budgets(n: int, scale: float) -> tuple[float, float]:
    """Return (stage1_sec, stage2_sec) scaled by network size n."""
    if n <= 20:
        s1, s2 = 4.0, 10.0
    elif n <= 30:
        s1, s2 = 6.0, 15.0
    elif n <= 50:
        s1, s2 = 10.0, 25.0
    elif n <= 75:
        s1, s2 = 20.0, 45.0
    else:
        s1, s2 = 35.0, 75.0
    return s1 * scale, s2 * scale


def _solve_one(task):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    cfg, n, rep, density, tail, head, renewal, scale, ckpt_dir, save_receipts = task
    base = f"factorial_{n}_{rep}_{density}_{tail}_{head}_{renewal}"
    clean_base = base.replace("/", "-")
    ckpt_path = Path(ckpt_dir) / f"{clean_base}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text())

    cluster = f"factorial_{n}_{rep}"
    seed = seed_for(seed_for(cfg["seed"], "confirmation"), cluster)
    original = controlled_case(n, 4, density, tail, head, renewal, seed, "4")
    for k_win, window in enumerate(original["snapshots"]):
        for j_edge, edge in enumerate(window):
            edge["parameter"] = f"ind_{k_win}_{j_edge}"
    original = validate(original)
    static = average(original)
    assert integrated_terms(original) == integrated_terms(static)
    assert sum(map(Fraction, original["durations"])) == sum(map(Fraction, static["durations"]))

    s1_sec, s2_sec = tiered_budgets(n, scale)
    t_pair = time.monotonic()

    t0 = time.monotonic()
    r_avg = minimum(static, copy.deepcopy(cfg), Budget(seconds=s1_sec), seed, "point", lambda _: None)
    t_avg = time.monotonic() - t0

    t0 = time.monotonic()
    r_sw = minimum(original, copy.deepcopy(cfg), Budget(seconds=s1_sec), seed, "point", lambda _: None)
    t_sw = time.monotonic() - t0

    st = sign_status(r_avg["lower"], r_avg["upper"], r_sw["lower"], r_sw["upper"])
    stage2_used = False

    if st == "unresolved":
        stage2_used = True
        arms = [
            ("avg", static, r_avg, r_avg["upper"] - r_avg["lower"]),
            ("sw", original, r_sw, r_sw["upper"] - r_sw["lower"]),
        ]
        arms.sort(key=lambda x: x[3], reverse=True)
        for tag, c_obj, r_prev, width in arms:
            if width <= 0:
                continue
            t0 = time.monotonic()
            r_new = minimum(c_obj, copy.deepcopy(cfg), Budget(seconds=s2_sec), seed, "point", lambda _: None)
            dt = time.monotonic() - t0
            if tag == "avg":
                t_avg += dt
                if (r_new["upper"] - r_new["lower"]) < (r_avg["upper"] - r_avg["lower"]) or r_new["lower"] > r_avg["lower"] or r_new["upper"] < r_avg["upper"]:
                    r_avg = r_new
            else:
                t_sw += dt
                if (r_new["upper"] - r_new["lower"]) < (r_sw["upper"] - r_sw["lower"]) or r_new["lower"] > r_sw["lower"] or r_new["upper"] < r_sw["upper"]:
                    r_sw = r_new
            st = sign_status(r_avg["lower"], r_avg["upper"], r_sw["lower"], r_sw["upper"])
            if st != "unresolved":
                break

    left_status, right_status = "verified", "verified"
    replay_err = ""
    try:
        min_replay(static, r_avg, cfg, Budget(seconds=60))
    except Exception as exc:
        left_status = "replay_failed"
        replay_err += f"avg:{exc}; "
    try:
        min_replay(original, r_sw, cfg, Budget(seconds=60))
    except Exception as exc:
        right_status = "replay_failed"
        replay_err += f"sw:{exc}; "

    row = {
        "base": base,
        "cluster": cluster,
        "n": n,
        "replicate": rep,
        "density": density,
        "tail": tail,
        "head": head,
        "renewal": renewal,
        "scope": "point",
        "left_lower": r_avg["lower"],
        "left_upper": r_avg["upper"],
        "right_lower": r_sw["lower"],
        "right_upper": r_sw["upper"],
        "left_status": left_status,
        "right_status": right_status,
        "diff_lower": round((r_avg["lower"] - r_sw["upper"]) / n, 6),
        "diff_upper": round((r_avg["upper"] - r_sw["lower"]) / n, 6),
        "sign_status": st if (left_status == "verified" and right_status == "verified") else "replay_failed",
        "both_closed": (r_avg["lower"] == r_avg["upper"]) and (r_sw["lower"] == r_sw["upper"]),
        "stage2_used": stage2_used,
        "avg_cut_used": "terminal_cut_budget" in (r_avg.get("initial_proof") or {}),
        "sw_cut_used": "terminal_cut_budget" in (r_sw.get("initial_proof") or {}),
        "avg_sec": round(t_avg, 2),
        "sw_sec": round(t_sw, 2),
        "pair_sec": round(time.monotonic() - t_pair, 2),
        "avg_hash": dynamic_hash(static),
        "sw_hash": dynamic_hash(original),
        "replay_err": replay_err.strip(),
    }
    ckpt_path.write_text(json.dumps(row))
    if save_receipts:
        rec_dir = Path(ckpt_dir).parent / "receipts"
        rec_dir.mkdir(exist_ok=True)
        (rec_dir / f"{clean_base}.json").write_text(json.dumps({"summary": row, "avg_result": r_avg, "sw_result": r_sw}))
    return row


def main():
    ap = argparse.ArgumentParser(description="Fig. 4A unified point-scope rerun with sign-determination stopping.")
    ap.add_argument("--config", default="configs/v37_terminal_cuts_safe.json")
    ap.add_argument("--mode", choices=("smoke", "pilot120", "full960"), default="pilot120")
    ap.add_argument("--sizes", default="20,30,50,75,100")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget-scale", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-receipts", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    sizes = tuple(int(x) for x in args.sizes.split(","))
    out_dir = Path(args.output)
    ckpt_dir = out_dir / "checkpoints"
    if out_dir.exists() and not args.resume and any(ckpt_dir.glob("*.json")) if ckpt_dir.exists() else False:
        raise ValueError("Output checkpoints exist; pass --resume to reuse them.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        reps, sizes, dens, rens = (0,), (20,), ("1/2",), ("1/2",)
    elif args.mode == "pilot120":
        reps, dens, rens = (0,), ("1/2", "1"), ("1/2", "1")
    else:
        reps, dens, rens = tuple(range(8)), ("1/2", "1"), ("1/2", "1")

    jobs = [
        (cfg, n, rep, d, tail, head, ren, args.budget_scale, str(ckpt_dir), args.save_receipts)
        for n in sizes
        for rep in reps
        for tail in ("0", "1/2", "1")
        for head in ("0", "1")
        for d in dens
        for ren in rens
    ]

    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_solve_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx % max(1, len(jobs) // 10) == 0 or idx == len(jobs):
                sg = sum(r["sign_status"] not in ("unresolved", "replay_failed") for r in rows)
                print(f"[{idx}/{len(jobs)}] signed={sg}/{idx} ({100*sg/idx:.1f}%) elapsed={time.monotonic()-t0:.1f}s", flush=True)

    rows.sort(key=lambda r: (r["n"], r["replicate"], r["tail"], r["head"], r["density"], r["renewal"]))
    csv_path = out_dir / "fig4a_point_demand.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "mode": args.mode,
        "total_pairs": len(rows),
        "verified_pairs": sum(r["left_status"] == "verified" and r["right_status"] == "verified" for r in rows),
        "sign_counts": dict(Counter(r["sign_status"] for r in rows)),
        "both_closed": sum(r["both_closed"] for r in rows),
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    (out_dir / "fig4a_point_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
