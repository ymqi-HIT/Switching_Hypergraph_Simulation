#!/usr/bin/env python3
"""Run the paired experiments and completed baseline comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from e16.data import DATASETS
from e16.model import ResourceLimit, canonical, code_fingerprint, digest, read_json, write_json
from paper_suite.native_comparison import METHODS, compare
from paper_suite.paired_placement import model_pair
from paper_suite.revision_design import empirical_cases, original_efficiency_cases, synthetic_cases


def fingerprint():
    root = Path(__file__).resolve().parent
    names = ("dong_complete.py", "dong_series.py", "native_comparison.py",
             "paired_placement.py", "revision_design.py", "temporal_metrics.py",
             "empirical_episode.py")
    paper = {name: sha256((root / "paper_suite" / name).read_bytes()).hexdigest()
             for name in names}
    return digest({"core": code_fingerprint(), "paper_suite": paper})


def operation(root, key, mode, cfg, options, expected, plan_sha):
    job = root / "jobs" / key
    record = read_json(job / "input.json")
    if digest(record) != expected:
        raise ValueError(f"the input changed after planning: {key}")
    out = job / "result.json"
    if out.is_file():
        current = read_json(out)
        if current.get("result_sha256") != digest({k: v for k, v in current.items() if k != "result_sha256"}):
            raise ValueError(f"changed result: {key}")
        if (current.get("input_sha") == expected and current.get("plan_sha256") == plan_sha
                and current.get("status") in ("complete", "unavailable")):
            return key, current["status"]
    checkpoint = job / "checkpoint.json"

    def save_checkpoint(value):
        write_json(checkpoint, {"input_sha": expected, "plan_sha256": plan_sha, "checkpoint": value})

    before = read_json(checkpoint) if checkpoint.is_file() else {}
    resume = before.get("checkpoint") if before.get("input_sha") == expected and before.get("plan_sha256") == plan_sha else None
    meta = dict(input_sha=expected, plan_sha256=plan_sha)
    try:
        if record["case"] is None:
            result = dict(status="unavailable", reason=record.get("build_error", "construction did not complete"))
        elif mode == "baseline":
            r = compare(record["case"], record["method"], cfg, record["seed"], save_checkpoint,
                        resume, options["baseline_seconds"], options["terminal_seconds"],
                        degree_full_prefix=record["family"] == "small_e2")
            if r["native_complete"]:
                result = dict(status="complete", evidence=r)
            else:
                result = dict(status="pending", reason="native selection unclosed", evidence=r)
        else:
            p = model_pair(record["case"], cfg, record["seed"], options["budgets"], options["pairs"],
                           options["census_max"], options["candidate_seconds"],
                           options["network_seconds"], options["exact_roles"])
            result = dict(status="complete", evidence=p)
    except ResourceLimit as error:
        result = dict(status="pending", reason=str(error), native_finished=bool(
            checkpoint.is_file() and read_json(checkpoint)["checkpoint"].get("selection")))
    envelope = json.loads(canonical(dict(meta, **result)))
    write_json(out, dict(envelope, result_sha256=digest(envelope)))
    return key, result["status"]


def run(args):
    cfg = read_json(args.config)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    default_baseline_sizes = [4, 6, 8, 10, 12] if args.baseline_roster == "small" else cfg["sizes"]
    sizes = args.sizes or (default_baseline_sizes if args.mode == "baseline" else
                           [5, 6, 8, 20, 30, 50, 75, 100] if args.mode == "synthetic"
                           else [20, 30, 50])
    options = dict(budgets=args.budget_fractions, pairs=args.pairs, census_max=args.census_max,
                   candidate_seconds=args.candidate_seconds, network_seconds=args.network_seconds,
                   terminal_seconds=args.terminal_seconds, exact_roles=args.exact_roles)
    if args.mode == "baseline":
        repeats = args.repeats or (2 if args.baseline_roster == "small" else cfg["efficiency_repeats"])
        rows = original_efficiency_cases(cfg, sizes, repeats, args.baseline_roster)
    elif args.mode == "synthetic":
        rows = synthetic_cases(cfg, args.cohort, sizes, args.repeats or 8)
    else:
        rows = empirical_cases(cfg, args.data_root, args.datasets, sizes, args.episodes)

    plan_file = root / "plan.json"
    plan = dict(protocol="recheck_v1", source_sha256=fingerprint(), config=cfg,
                mode=args.mode, cohort=args.cohort, sizes=sizes, options=options, jobs={})
    records = {}
    # Commit one frozen input per case/selector, without using outcomes to filter.
    for row in rows:
        cases = [dict(row, key=f'{row["key"]}__{m}', method=m) for m in args.methods] if args.mode == "baseline" else [row]
        for generated in cases:
            # Validate the exact JSON representation used by the worker and
            # report. Raw event histograms can start with integer object keys.
            rec = json.loads(canonical(generated))
            key = rec["key"]
            if key in plan["jobs"]:
                raise ValueError(f"duplicate key {key}")
            records[key] = rec
            plan["jobs"][key] = digest(rec)
    plan_sha = digest(plan)
    if plan_file.exists() and digest(read_json(plan_file)) != plan_sha:
        raise ValueError("new options, source or roster require a separate run directory")
    for key, rec in records.items():
        f = root / "jobs" / key / "input.json"
        if f.is_file():
            if digest(read_json(f)) != plan["jobs"][key]:
                raise ValueError(f"frozen case mismatch: {key}")
        else:
            write_json(f, rec)
    write_json(plan_file, plan)
    options = dict(options, baseline_seconds=args.baseline_seconds)
    keys = list(plan["jobs"])
    if args.workers == 1:
        for key in keys:
            print(*operation(root, key, args.mode, cfg, options, plan["jobs"][key], plan_sha), flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for key, status in pool.map(operation, [root] * len(keys), keys, [args.mode] * len(keys),
                                        [cfg] * len(keys), [options] * len(keys),
                                        [plan["jobs"][key] for key in keys], [plan_sha] * len(keys)):
                print(key, status, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["baseline", "synthetic", "empirical"])
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/v37_formal.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--repeats", type=int)
    p.add_argument("--cohort", choices=["discovery", "confirmation"], default="discovery")
    p.add_argument("--baseline-roster", choices=["original", "small"], default="original")
    p.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    p.add_argument("--baseline-seconds", type=float, help="Optional operational pause for Dong; default runs to completion")
    p.add_argument("--terminal-seconds", type=float, default=60)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--episodes", type=int, default=9)
    p.add_argument("--budget-fractions", nargs="+", default=["1/3", "1/2", "2/3"])
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--census-max", type=int, default=8)
    p.add_argument("--candidate-seconds", type=float, default=4)
    p.add_argument("--network-seconds", type=float, default=150)
    p.add_argument("--exact-roles", action="store_true", help="Attempt optimal family certificates beyond the small census")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    from fractions import Fraction
    if a.mode == "empirical" and a.data_root is None:
        p.error("empirical requires --data-root with the original Benson files")
    if a.mode == "empirical" and (a.data_root / "SYNTHETIC_FIXTURE_ONLY.txt").exists():
        p.error("the empirical analysis requires observed events")
    if a.sizes and min(a.sizes) < 4:
        p.error("minimum n is 4")
    if (a.repeats is not None and a.repeats < 1) or min(a.workers, a.episodes, a.pairs) < 1:
        p.error("repeat counts, workers and pairs must be positive")
    if a.census_max < 0 or any(not 0 < Fraction(b) < 1 for b in a.budget_fractions):
        p.error("use a nonnegative census limit and budget fractions strictly between zero and one")
    times = [a.candidate_seconds, a.network_seconds, a.terminal_seconds]
    if a.baseline_seconds is not None:
        times.append(a.baseline_seconds)
    if any(not isfinite(t) or t <= 0 for t in times):
        p.error("explicit wall limits must be finite and positive")
    run(a)


if __name__ == "__main__":
    main()
