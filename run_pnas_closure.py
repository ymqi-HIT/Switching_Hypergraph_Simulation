#!/usr/bin/env python3
"""Build empirical models, replay their rank bounds, and render the PNAS ranking figure."""
import argparse
import os
import platform
from pathlib import Path
import subprocess
import sys

from e16.data import file_sha, resolve_dataset_root
from e16.model import read_json, write_json


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Dataset directory, Switching_Hypergraph_V17, or its parent")
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--config", type=Path, default=project / "configs/v37_formal.json")
    parser.add_argument("--datasets", nargs="+", help="Subset of dataset identifiers or archive names")
    parser.add_argument("--sizes", nargs="+", type=int, default=[20, 30, 50])
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--rank-seed", type=int, default=20261209)
    parser.add_argument("--solver-seconds", type=float, default=60.0)
    parser.add_argument("--verify-seconds", type=float, default=60.0)
    parser.add_argument("--rank-seconds", type=float, default=10.0)
    parser.add_argument("--orientation-seeds", type=int, nargs="+", help="Run the paired orientation analysis")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-fixture", action="store_true")
    args = parser.parse_args()

    data = resolve_dataset_root(args.data_root)
    config = args.config.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("--out must be new or empty")
    fixture = (data / "SYNTHETIC_FIXTURE_ONLY.txt").is_file()
    if fixture and not args.allow_fixture:
        parser.error("synthetic fixture data require --allow-fixture")
    if len(set(args.sizes)) != len(args.sizes) or min(args.sizes) < 2 or args.windows < 1:
        parser.error("use unique sizes of at least two nodes and a positive window count")

    out.mkdir(parents=True, exist_ok=True)
    episode, ranking, orientation, figures = (out / name for name in
                                               ("episodes", "topk", "orientation", "figures"))
    env = os.environ.copy()
    thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    for name in thread_vars:
        env[name] = "1"
    commands = []

    def run(module, *flags):
        command = [sys.executable, "-m", module, *map(str, flags)]
        commands.append(command)
        subprocess.run(command, cwd=project, env=env, check=True)

    shared = ["--project", project, "--data-root", data, "--config", config, "--sizes", *args.sizes,
              "--windows", args.windows, "--seed", args.seed, "--solver-seconds", args.solver_seconds,
              "--verify-seconds", args.verify_seconds]
    if args.datasets:
        shared.extend(("--datasets", *args.datasets))
    run("paper_suite.empirical_episode", *shared, "--dest", episode, "--solve")
    run("paper_suite.evaluate_topk_accessibility", "--episode-plan", episode / "plan.json",
        "--config", config, "--out", ranking, "--scope", "point", "--seed", args.rank_seed,
        "--random-draws", 8, "--thac-draws", 64, "--candidate-seconds", args.rank_seconds,
        "--replay-seconds", args.rank_seconds, "--feature-seconds", args.verify_seconds)
    run("paper_suite.evaluate_topk_accessibility", "--verify-output", ranking,
        "--replay-seconds", args.verify_seconds)

    reports = [episode / "manifest.json", ranking / "topk_accessibility_manifest.json"]
    plot = ["--episode-report", episode, "--topk-report", ranking, "--out", figures]
    if args.orientation_seeds:
        run("paper_suite.run_paired_episode_orientations", *shared, "--dest", orientation,
            "--workers", args.workers, "--orientation-seeds", *args.orientation_seeds)
        reports.append(orientation / "manifest.json")
        plot.extend(("--orientation-report", orientation))
    if args.allow_fixture:
        plot.append("--allow-fixture")
    run("paper_suite.paper_figures", *plot)
    reports.append(figures / "figure_manifest.json")
    rank_report = read_json(reports[1])
    write_json(out / "pnas_run_manifest.json", {
        "commands": commands, "fixture_only": fixture, "data_root": str(data),
        "runner_sha256": file_sha(Path(__file__)), "config_sha256": file_sha(config),
        "platform": platform.platform(), "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(), "thread_limits": {name: env[name] for name in thread_vars},
        "report_sha256": {p.relative_to(out).as_posix(): file_sha(p) for p in reports},
        "planned_cases": rank_report["planned_cases"], "cases_evaluated": rank_report["cases_evaluated"],
        "verified_rank_records": rank_report["verified_rank_records"],
    })


if __name__ == "__main__":
    main()
