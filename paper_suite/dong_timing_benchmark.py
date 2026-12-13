"""Time to independently replayed terminal full dimension at fixed |D|.

Upgraded for PNAS revision:
- Default evenly spaced network sizes [10, 20, 30, 40, 50] and higher replicates.
- Optional parallel execution (--workers) with single-threaded BLAS per subprocess.
- Incremental checkpointing & data reuse (--resume, --reuse-dir) so completed
  observations are never recomputed when expanding sizes or repeats.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from fractions import Fraction
import math
import os
from pathlib import Path
from random import Random
import shutil
import signal
from statistics import median
import subprocess
import sys
import time

from e16.data import file_sha
from e16.model import Budget, ResourceLimit, dynamic_hash, identity_metadata, read_json, seed_for, write_json
from e16.story_networks import controlled_case
from e16.v30_report import write_csv
from e16.v30_solver import choose_budget, rank_eval
from collections import defaultdict as _defaultdict
from e16.algebra import mandatory
from e16.v30_verify import rank_replay
from paper_suite.dong_complete import select_complete
from paper_suite.evaluate_topk_accessibility import select_topk_optional
from paper_suite.order_features import OrderFeatures

ALL_METHODS = ("proposed", "thac_forward", "thac_static", "dong_origin", "dong_snapshot_extension")
METHODS = ALL_METHODS


def _select_lambda_budget(case, b, mode, budget, seed, draws=64):
    """Select an exact cardinality-b driver set using Lambda_sw (forward) or Lambda_avg (static)."""
    n = case["n"]
    must = sorted(mandatory(case))
    opt = sorted(set(range(n)) - set(must))
    features = OrderFeatures(case, seed, budget.seconds, 1)
    features.budget = budget
    if b >= len(must):
        k = b - len(must)
        if k == 0:
            chosen_opt = []
        elif k >= len(opt):
            chosen_opt = opt[:k]
        else:
            totals = _defaultdict(Fraction)
            draw_iter = features.static_thac_draws(draws) if mode == "static" else features.forward_thac_draws(draws)
            for draw in draw_iter:
                for node, gain in draw.items():
                    totals[node] += gain
            vals = [totals[v] / draws for v in range(n)]
            chosen_opt = select_topk_optional(opt, vals, k, metric_name=f"thac_{mode}")
        drivers = sorted(set(must) | set(chosen_opt))
    else:
        # Rare edge case when b < |D_mand|: rank mandatory nodes by singleton Lambda({v})
        metric = features.metric("static" if mode == "static" else features.forward)
        scored = sorted(must, key=lambda v: (-metric.value((v,)), v))
        drivers = sorted(scored[:b])
    return dict(drivers=drivers, origin=f"lambda_{mode}_draws{draws}")
RANK_OBSERVED = {"verified_full", "verified_nonfull", "rank_unresolved"}
OBSERVED = RANK_OBSERVED | {"resource_unresolved", "deadline_exceeded"}
REUSABLE_STATUSES = OBSERVED


def run_trial(case, task, cfg, timeout, started):
    """One cold task. Selection, common scoring, and independent replay share the deadline."""
    method, b, seed = (task[key] for key in ("method", "b", "seed"))
    n = case["n"]
    budget = Budget(seconds=max(0.0, timeout - (time.monotonic() - started)))
    selection_seconds = min(timeout * 0.60, float(cfg["budget_search_seconds"]))
    scoring_seconds = min(timeout * 0.25, float(cfg["candidate_seconds"]))
    result = dict(status="resource_unresolved")
    phase = "selection"
    try:
        t0 = time.monotonic()
        budget.tick()
        if method == "proposed":
            out = choose_budget(case, b, cfg, budget.branch(selection_seconds), seed, "point", full_only=True)
            selected = out["best"]
            result["selector_origin"] = selected.get("origin")
        elif method in ("thac_forward", "thac_static"):
            lam_mode = "static" if method == "thac_static" else "forward"
            selected = _select_lambda_budget(case, b, lam_mode, budget.branch(selection_seconds), seed)
            result["selector_origin"] = selected.get("origin")
        else:
            selected = select_complete(
                case, method, budget.branch(selection_seconds), seed, lambda _: None, driver_budget=b,
            )
            result.update(native_rank=selected["native_rank"], native_target=selected["native_target"])
        result["selection_seconds"] = time.monotonic() - t0
        result["selection_slice_overrun"] = result["selection_seconds"] > selection_seconds
        drivers = sorted(selected["drivers"])
        if len(drivers) != b or len(set(drivers)) != b:
            raise ValueError("selector did not return the exact registered driver budget")
        result["drivers"] = drivers

        phase = "common_scoring"
        budget.tick()
        t0 = time.monotonic()
        certificate = rank_eval(case, drivers, cfg, budget.branch(scoring_seconds), "point",
                                task["score_seed"])
        result["scoring_seconds"] = time.monotonic() - t0
        result["rank_evidence"] = certificate
        result["scoring_slice_overrun"] = result["scoring_seconds"] > scoring_seconds
        if certificate["scope"] != "point" or certificate["drivers"] != drivers:
            raise ValueError("common scoring evaluated another target or driver set")

        phase = "independent_replay"
        budget.tick()
        t0 = time.monotonic()
        rank_replay(case, certificate, budget)
        result["replay_seconds"] = time.monotonic() - t0
        budget.tick()
        elapsed = time.monotonic() - started
        if elapsed > timeout:
            raise ResourceLimit("shared wall time")
        status = ("verified_full" if certificate["lower"] == n else
                  "verified_nonfull" if certificate["upper"] < n else "rank_unresolved")
        result.update(status=status,
                      completion_seconds=elapsed, rank_lower=certificate["lower"], rank_upper=certificate["upper"])
    except ResourceLimit as exc:
        result.update(phase=phase, reason=str(exc))
    except (AssertionError, ValueError) as exc:
        result.update(status="verification_error" if phase == "independent_replay" else "execution_error",
                      phase=phase, reason=str(exc))
    return result


def _worker(plan_path, task_index, evidence_path, started):
    plan = read_json(plan_path)
    task = plan["tasks"][task_index]
    case_path = plan_path.parent / task["case_file"]
    case = read_json(case_path)
    if file_sha(case_path) != task["case_file_sha256"] or dynamic_hash(case) != task["case_sha256"]:
        raise ValueError("benchmark case differs from its frozen plan")
    result = run_trial(case, task, plan["config"], plan["timeout_seconds"], started)
    write_json(evidence_path, dict(plan_sha256=file_sha(plan_path), task_id=task["task_id"], **result))


def _launch(plan_path, task, out, timeout, env):
    dst = out / "evidence" / f"{task['task_id']}.json"
    began = time.monotonic()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "paper_suite.dong_timing_benchmark", "--worker",
             str(plan_path), str(task["task_index"]), str(dst), repr(began)],
            text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True, env=env,
        )
    except OSError as exc:
        return dict(status="not_started", started=False, reason=str(exc))
    deadline = False
    try:
        _, err = proc.communicate(timeout=max(0.0, timeout - (time.monotonic() - began)))
    except subprocess.TimeoutExpired:
        deadline = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _, err = proc.communicate()
    wall = time.monotonic() - began
    if dst.is_file():
        result = read_json(dst)
        if result.get("plan_sha256") != file_sha(plan_path) or result.get("task_id") != task["task_id"]:
            raise ValueError("worker evidence does not match its benchmark task")
        if result["status"] in RANK_OBSERVED and not (
            0 <= result["completion_seconds"] <= timeout
        ):
            result.update(status="deadline_exceeded", reason="terminal replay completed after horizon")
        selected = {k: v for k, v in result.items() if k not in ("rank_evidence", "plan_sha256", "task_id")}
        return dict(started=True, observed_wall_seconds=wall, hard_deadline_fired=deadline,
                    evidence_sha256=file_sha(dst), **selected)
    return dict(started=True, observed_wall_seconds=wall, hard_deadline_fired=deadline,
                status="deadline_exceeded" if deadline else "execution_error",
                reason=err.strip()[-2000:] if err else None, exit_code=proc.returncode)


def _match_reusable_observation(obs_path: Path, task: dict, timeout: float,
                                src_evidence_dir: Path | None, dst_evidence_dir: Path):
    """Return a reusable observation row if its task fingerprint and status are valid."""
    if not obs_path.is_file():
        return None
    try:
        obs = read_json(obs_path)
    except Exception:
        return None
    if obs.get("status") not in REUSABLE_STATUSES:
        return None
    match_keys = ("domain", "n", "repeat", "b", "method", "seed", "score_seed", "case_sha256")
    if any(obs.get(k) != task[k] for k in match_keys):
        return None
    if obs["status"] in RANK_OBSERVED:
        sec = obs.get("completion_seconds")
        if sec is None or not (0 <= sec <= timeout):
            return None
    # Copy matching evidence file if reusing from another directory
    ev_name = f"{task['task_id']}.json"
    dst_ev = dst_evidence_dir / ev_name
    if src_evidence_dir is not None and (src_evidence_dir / ev_name).is_file() and not dst_ev.is_file():
        dst_evidence_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_evidence_dir / ev_name, dst_ev)
    reused = {k: v for k, v in obs.items() if k not in ("plan_sha256", "task_index")}
    reused["task_index"] = task["task_index"]
    reused["case_file"] = task["case_file"]
    reused["case_file_sha256"] = task["case_file_sha256"]
    return reused


def time_interval(row, cap):
    if row["status"] == "verified_full":
        t = row["completion_seconds"]
        return t, t
    if row["status"] in OBSERVED:
        return cap, cap
    return 0.0, cap


def summarize_timings(rows, cap):
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"], row["method"], row["n"], row["b"]].append(row)
    summary = []
    for (domain, method, n, b), trials in sorted(groups.items()):
        counts = Counter(r["status"] for r in trials)
        events = [r["completion_seconds"] for r in trials if r["status"] == "verified_full"]
        completed_all = [r["completion_seconds"] for r in trials
                         if r["status"] in RANK_OBSERVED and r.get("completion_seconds") is not None]
        observed = sum(counts[s] for s in OBSERVED)
        lows, highs = zip(*(time_interval(r, cap) for r in trials))
        capped_vals = [r["completion_seconds"] if (r["status"] == "verified_full" and r["completion_seconds"] <= cap)
                       else cap for r in trials]
        summary.append(dict(
            domain=domain, method=method, n=n, b=b, planned=len(trials),
            started=sum(r["started"] for r in trials), verified_full=len(events),
            verified_nonfull=counts["verified_nonfull"], rank_unresolved=counts["rank_unresolved"],
            deadline_exceeded=counts["deadline_exceeded"],
            selection_slice_overruns=sum(bool(r.get("selection_slice_overrun")) for r in trials),
            scoring_slice_overruns=sum(bool(r.get("scoring_slice_overrun")) for r in trials),
            resource_unresolved=counts["resource_unresolved"], not_started=counts["not_started"],
            verification_error=counts["verification_error"], execution_error=counts["execution_error"],
            hit_rate_lower=len(events) / len(trials), hit_rate_upper=(len(events) + len(trials) - observed) / len(trials),
            restricted_mean_lower_s=sum(lows) / len(trials), restricted_mean_upper_s=sum(highs) / len(trials),
            hit_only_median_s=median(events) if events else None,
            completed_median_s=median(completed_all) if completed_all else None,
            capped_median_s=median(capped_vals) if capped_vals else None,
            timeout_s=cap,
        ))
    return summary


def paired_timings(rows, cap):
    trials, groups = defaultdict(dict), defaultdict(list)
    for r in rows:
        key = (r["domain"], r["n"], r["repeat"], r["b"])
        if r["method"] in trials[key]:
            raise ValueError("duplicate benchmark task")
        trials[key][r["method"]] = r
    for (domain, n, _, b), arms in trials.items():
        if "proposed" not in arms:
            continue
        p = arms["proposed"]
        for method in [m for m in arms if m != "proposed"]:
            d = arms[method]
            if any(d[k] != p[k] for k in ("case_sha256", "seed", "score_seed")):
                raise ValueError("paired methods used different cases or seeds")
            pl, pu = time_interval(p, cap)
            dl, du = time_interval(d, cap)
            groups[domain, n, b, method].append((dl - pu, du - pl,
                                                  d["status"] == p["status"] == "verified_full"))
    return [dict(domain=domain, n=n, b=b, baseline=method, planned=len(pairs),
                 both_verified_full=sum(a[2] for a in pairs),
                 baseline_minus_proposed_lower_s=sum(a[0] for a in pairs) / len(pairs),
                 baseline_minus_proposed_upper_s=sum(a[1] for a in pairs) / len(pairs))
            for (domain, n, b, method), pairs in sorted(groups.items())]


def run_dong_timing_benchmark(
    sizes=(10, 20, 30, 40, 50), repeats=15, timeout=30.0, seed_root=20261118,
    cfg_path=Path("configs/v37_formal.json"), out_dir=Path("out_dong_timing"),
    *, fractions=None, domains=("switching",), methods=None, workers=1, resume=False, reuse_dir=None,
):
    sizes, domains = tuple(sizes), tuple(domains)
    if (not sizes or any(type(n) is not int or n < 4 for n in sizes) or len(set(sizes)) != len(sizes)
            or not domains or len(set(domains)) != len(domains)
            or not set(domains) <= {"switching", "linear_switching"}
            or type(repeats) is not int or repeats < 1 or not math.isfinite(timeout) or timeout <= 0
            or type(workers) is not int or workers < 1):
        raise ValueError("invalid benchmark design, workers, or deadline")
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not resume:
        raise ValueError("benchmark output directory must be empty (pass --resume to reuse existing observations)")
    reuse_path = Path(reuse_dir).resolve() if reuse_dir is not None else None
    cfg = read_json(cfg_path)
    fractions = tuple(map(Fraction, cfg["budget_fractions"] if fractions is None else fractions))
    if not fractions or any(not 0 < f < 1 for f in fractions):
        raise ValueError("driver fractions must lie strictly between zero and one")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for domain in domains:
        for n in sizes:
            for repeat in range(repeats):
                seed = seed_for(seed_root, "common_dong_v1", domain, n, repeat)
                tail = head = "0" if domain == "linear_switching" else "1/2"
                case = controlled_case(n, 4, "1/2", tail, head, "1/2", seed, "4")
                case_file = f"cases/{domain}_n{n}_r{repeat}.json"
                write_json(out_dir / case_file, case)
                case_sha, case_file_sha = dynamic_hash(case), file_sha(out_dir / case_file)
                for b in sorted({min(n - 1, math.ceil(f * n)) for f in fractions}):
                    active_methods = tuple(METHODS if methods is None else methods)
                    if not active_methods or not set(active_methods) <= set(ALL_METHODS) or len(set(active_methods)) != len(active_methods):
                        raise ValueError(f"invalid methods: {active_methods}")
                    order = list(active_methods)
                    Random(seed_for(seed, b, "execution_order")).shuffle(order)
                    for method in order:
                        tasks.append(dict(task_index=len(tasks), task_id=f"{domain}_n{n}_r{repeat}_b{b}_{method}",
                                          domain=domain, n=n, repeat=repeat, b=b, method=method,
                                          seed=seed_for(seed, b, "selector"), score_seed=seed_for(seed, b, "common_score"),
                                          case_file=case_file, case_sha256=case_sha, case_file_sha256=case_file_sha))
    threads = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    env = dict(os.environ, **threads, V31_NO_CACHE="1")
    for key in ("V32_CACHE_DIR", "V31_PENDING_DIR", "E16_V37_LEDGER"):
        env.pop(key, None)
    runtime = identity_metadata()
    runtime["thread_policy"] = threads
    runtime["workers"] = workers
    sources = [Path(__file__), *(Path(__file__).with_name(p) for p in ("dong_complete.py", "dong_series.py",
                                                                     "order_features.py", "evaluate_topk_accessibility.py"))]
    plan = dict(schema="common_terminal_timing_v1", scope="point", target="same_original_ordered_case",
                clock="cold_process_launch_through_successful_rank_replay", timeout_seconds=timeout,
                cooperative_selection_slice_seconds=min(timeout * .60, float(cfg["budget_search_seconds"])),
                cooperative_scoring_slice_seconds=min(timeout * .25, float(cfg["candidate_seconds"])),
                fractions=[str(f) for f in fractions], tasks=tasks, config=cfg,
                seed_root=seed_root, runtime=runtime, script_sha256={p.name: file_sha(p) for p in sources})
    plan_path = out_dir / "plan.json"
    write_json(plan_path, plan)
    plan_hash = file_sha(plan_path)

    rows_by_id, observations = {}, {}
    pending = []
    reused_count = 0
    for task in tasks:
        tid = task["task_id"]
        reused = None
        if resume:
            reused = _match_reusable_observation(
                out_dir / "observations" / f"{tid}.json", task, timeout, None, out_dir / "evidence",
            )
        if reused is None and reuse_path is not None:
            reused = _match_reusable_observation(
                reuse_path / "observations" / f"{tid}.json", task, timeout,
                reuse_path / "evidence", out_dir / "evidence",
            )
        if reused is not None:
            path = out_dir / "observations" / f"{tid}.json"
            write_json(path, dict(plan_sha256=plan_hash, **reused))
            observations[tid] = file_sha(path)
            rows_by_id[tid] = reused
            reused_count += 1
        else:
            pending.append(task)

    if reused_count:
        print(f"[dong_timing] reused {reused_count}/{len(tasks)} completed tasks; running {len(pending)} pending",
              flush=True)

    def _run_one(task):
        row = dict(task, **_launch(plan_path, task, out_dir, timeout, env))
        path = out_dir / "observations" / f"{task['task_id']}.json"
        write_json(path, dict(plan_sha256=plan_hash, **row))
        return task["task_id"], row, file_sha(path)

    if workers == 1:
        for idx, task in enumerate(pending, 1):
            tid, row, sha = _run_one(task)
            rows_by_id[tid] = row
            observations[tid] = sha
            if idx % 10 == 0 or idx == len(pending):
                print(f"[dong_timing] completed {idx}/{len(pending)} pending tasks", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, task) for task in pending]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                tid, row, sha = fut.result()
                rows_by_id[tid] = row
                observations[tid] = sha
                if idx % 10 == 0 or idx == len(pending):
                    print(f"[dong_timing] completed {idx}/{len(pending)} pending tasks (workers={workers})", flush=True)

    rows = [rows_by_id[t["task_id"]] for t in tasks]
    summary = summarize_timings(rows, timeout)
    write_csv(out_dir, "dong_timing_raw", rows)
    write_csv(out_dir, "dong_timing_summary", summary)
    write_csv(out_dir, "dong_timing_paired", paired_timings(rows, timeout))
    write_json(out_dir / "manifest.json", dict(schema=plan["schema"], plan_sha256=plan_hash, observations_sha256=observations,
               output_sha256={p: file_sha(out_dir / p) for p in ("dong_timing_raw.csv", "dong_timing_summary.csv",
                                                              "dong_timing_paired.csv")},
               evidence_sha256={r["task_id"]: r["evidence_sha256"] for r in rows if "evidence_sha256" in r}))
    return summary


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5]))
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--seed-root", type=int, default=20261118)
    ap.add_argument("--config", dest="cfg_path", type=Path, default=Path("configs/v37_formal.json"))
    ap.add_argument("--out", dest="out_dir", type=Path, required=True)
    ap.add_argument("--fractions", nargs="+", help="Exact fractional budget grid, e.g. 1/2")
    ap.add_argument("--domains", nargs="+", choices=["switching", "linear_switching"], default=["switching"])
    ap.add_argument("--methods", nargs="+", choices=list(ALL_METHODS), default=list(ALL_METHODS),
                    help="Methods to run (default: all 5 including thac_forward and thac_static)")
    ap.add_argument("--workers", type=int, default=1, help="Parallel subprocess workers (1 for strict serial timing)")
    ap.add_argument("--resume", action="store_true", help="Reuse valid completed observations in --out")
    ap.add_argument("--reuse-dir", type=Path, default=None, help="Optional prior output directory to reuse observations from")
    args = ap.parse_args()
    summary = run_dong_timing_benchmark(**vars(args))
    print(f"{len(summary)} method/size/budget rows written to {args.out_dir}")
    if any(r["execution_error"] or r["verification_error"] or r["not_started"] for r in summary):
        ap.exit(2, "Some benchmark jobs could not be scored. See the raw status and evidence files.\n")


if __name__ == "__main__":
    main()