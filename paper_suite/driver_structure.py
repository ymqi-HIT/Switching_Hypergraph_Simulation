"""Compare certified structural drivers with node descriptors on Benson hypergraphs.

case_summary.csv records minimum bounds and a verified witness in original
node IDs. nodes.csv records each feature and the verified family information.
case_associations.csv contains signed Spearman effects, AUC and tie-averaged
equal-budget overlap. dataset_associations.csv averages episodes within each
dataset and weights datasets equally in ALL_DATASETS.

THAC comparisons use optional nodes and paired reference draws. Inspect
target=thac for complete draws and target=thac_partial for budget-limited
draws that covered all optional nodes. Both compare ranks directly and
compare selections at the verified optional minimum or, when unavailable
or uninformative, at the top quarter of the THAC-scored optional nodes.

The degree_p test permutes labels only among nodes of the same union
hyperdegree. A blank degree_p means the case or group has no informative
within-degree comparison. q and degree_q use exploratory Benjamini–Hochberg
adjustments by dataset, target, and node universe by default. For minimum
driver identity, use the verified optimal family membership when available
and keep individual optimal and feasible witnesses distinct.

The source events contain undirected groups. Orientation is assigned by the
configuration or --orientation. Full mode uses equal-time windows and all
observed nodes. The episode design uses the project's sampled induced
subnetworks and physical dwell times. Large full models can leave the minimum
bounded by a verified interval after the solver budget expires.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import isfinite
import os
from pathlib import Path
import tarfile

from e16.data import BUILD_ORIENTATIONS, DATASETS, build, canonical_dataset_name, file_sha, is_native_directed_dataset, read_events
from e16.model import ResourceLimit, code_fingerprint, digest, read_json, seed_for, write_json
from paper_suite.revision_design import empirical_cases

DEFAULT_DATA_ROOT = Path("/home/qiyimeng/workspace/Switching_Hypergraph_V17/dataset")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v37_formal.json"
PROTOCOL = "driver_structure_v2"
LOCK_NAME = ".driver_structure.lock"


def full_case(cfg, root, dataset, windows):
    events, nodes, source = read_events(root, dataset)
    default_law = "native_roles" if is_native_directed_dataset(dataset) else "uniform_partition"
    law = cfg["empirical"]["p3_sampling"]["orientation_profiles"].get(dataset, {}).get("primary", default_law)
    seed = seed_for(cfg["seed"], "driver_structure_v1", dataset, "full")
    eff_windows = min(windows, len({e["timestamp"] for e in events})) if is_native_directed_dataset(dataset) else windows
    row = dict(key=f"{dataset}_full", dataset=dataset, n=len(nodes), seed=seed,
               orientation=law, windows=eff_windows, data_source=source, raw_event_range=[0, len(events)], case=None)
    try:
        row["case"] = build(events, nodes, source, dataset, eff_windows, "equal_time",
                            seed_for(seed, "orient"), law, Fraction(eff_windows),
                            "integrated_occurrence_one", "retain_observations")
    except ValueError as error:
        row["build_error"] = str(error)
    return row


def dataset_cases(cfg, options, dataset):
    root = Path(options["data_root"])
    windows = options["windows"]
    try:
        if options["design"] == "full":
            rows = [full_case(cfg, root, dataset, windows)]
        else:
            rows = list(empirical_cases(cfg, root, [dataset], options["sizes"], options["episodes"],
                                        windows=windows))
    except (OSError, tarfile.TarError, ValueError, ZeroDivisionError, RuntimeError) as error:
        # Reader failures happen before generation of any episode for a dataset.
        planned = 1 if options["design"] == "full" else options["episodes"]
        for i in range(planned):
            n = None if options["design"] == "full" else options["sizes"][i % len(options["sizes"])]
            key = f"{dataset}_full" if n is None else f"{dataset}_segment{i}_n{n}"
            yield dict(key=key, dataset=dataset, n=n, case=None, input_error=str(error))
    else:
        yield from rows


def prepare_run(root, cfg, options):
    """Freeze exact cases and reuse a run only with its original options and code."""
    paper = Path(__file__).resolve().parent
    modules = ("driver_structure.py", "driver_structure_features.py", "driver_structure_stats.py",
               "revision_design.py", "empirical_episode.py", "switching_statistics.py",
               "order_features.py", "temporal_metrics.py")
    run_design = dict(protocol=PROTOCOL, config=cfg, options=options, core_sha256=code_fingerprint(),
                      modules={name: file_sha(paper / name) for name in modules})
    design_hash = digest(run_design)
    design_file = root / "design.json"
    plan_file = root / "plan.json"
    if design_file.exists():
        if digest(read_json(design_file)) != design_hash:
            raise ValueError("options, configuration, or code changed; choose a new --out directory")
        if plan_file.exists():
            plan = read_json(plan_file)
            if plan["design_sha256"] != design_hash:
                raise ValueError("plan design hash does not match this run")
            return plan
    elif any(path.name != LOCK_NAME for path in root.iterdir()):
        raise ValueError("--out must be empty or a matching driver-structure run directory")
    else:
        write_json(design_file, run_design)

    jobs = []
    for dataset in options["datasets"]:
        for row in dataset_cases(cfg, options, dataset):
            path = root / "jobs" / row["key"] / "input.json"
            write_json(path, row)
            jobs.append(dict(key=row["key"], input_sha256=file_sha(path)))
    plan = dict(design_sha256=design_hash, jobs=jobs)
    write_json(plan_file, plan)
    return plan


def _add_activation(case, features, coverage, seconds):
    from e16.model import Budget
    from paper_suite.driver_structure_features import ACTIVATION_FEATURES, activation_descriptors

    coverage["activation_status"] = "skipped"
    for row in features:
        row.update(dict.fromkeys(ACTIVATION_FEATURES))
    if seconds == 0:
        return
    try:
        scores = activation_descriptors(case, Budget(seconds=seconds))
    except ResourceLimit as error:
        coverage.update(activation_status="resource_unresolved", activation_reason=str(error))
        return
    for row, values in zip(features, scores):
        row.update(values)
    coverage["activation_status"] = "complete"


def _add_thac(case, features, coverage, must, seed, options):
    from paper_suite.order_features import OrderFeatures

    draws = options["thac_draws"]
    coverage.update(thac_status="skipped", thac_draws_requested=draws, thac_draws_completed=0)
    if draws == 0:
        return
    for row in features:
        row.update(thac=None, thac_exact=None)
    available = case["n"] - len(must)
    if available == 0:
        coverage["thac_status"] = "no_optional_nodes"
        return
    contributions = {}
    completed = 0
    metric = OrderFeatures(case, seed, options["thac_seconds"], 1)
    try:
        for draw in metric.forward_thac_draws(draws):
            for v, value in draw.items():
                contributions[v] = contributions.get(v, 0) + value
            completed += 1
    except ResourceLimit as error:
        coverage["thac_reason"] = str(error)
    coverage["thac_draws_completed"] = completed
    if not completed:
        coverage["thac_status"] = "resource_unresolved"
        return
    coverage["thac_status"] = "complete" if completed == draws else "partial_draws"
    for v, value in contributions.items():
        score = value / completed
        features[v].update(thac=float(score), thac_exact=str(score))
    minimum = coverage["minimum"]
    optional_minimum = minimum - len(must) if minimum is not None else None
    if available < 2:
        coverage.update(thac_top_k=None, thac_budget_source="insufficient_optional_nodes")
    elif optional_minimum is not None and 0 < optional_minimum < available:
        coverage.update(thac_top_k=optional_minimum, thac_budget_source="verified_optional_minimum")
    else:
        coverage.update(thac_top_k=(available + 3) // 4, thac_budget_source="optional_quartile")


def solve_job(root, job, cfg, options, plan_hash):
    from e16.algebra import mandatory
    from paper_suite.driver_structure_features import node_descriptors
    from paper_suite.switching_statistics import verified_membership

    directory = root / "jobs" / job["key"]
    path = directory / "input.json"
    if file_sha(path) != job["input_sha256"]:
        raise ValueError(f"frozen input modified: {job['key']}")
    output = directory / "result.json"
    identity = dict(key=job["key"], plan_sha256=plan_hash, input_sha256=job["input_sha256"])
    if output.exists():
        saved = read_json(output)
        sha = saved.pop("result_sha256")
        if digest(saved) != sha or any(saved[k] != v for k, v in identity.items()):
            raise ValueError(f"saved result modified: {job['key']}")
        return saved["coverage"]

    row = read_json(path)
    case = row["case"]
    coverage = dict(key=row["key"], dataset=row["dataset"], n=row["n"], design=options["design"],
                    input_kind=options["input_kind"], orientation_law=row.get("orientation"), scope=options["scope"],
                    windows=row.get("windows", options["windows"]), status="not_built", family_status="not_applicable",
                    reason=row.get("input_error", row.get("build_error")),
                    evidence_file=str(output.relative_to(root)))
    result = dict(identity, coverage=coverage)
    if case is None:
        coverage["status"] = "input_unavailable" if "input_error" in row else "build_unavailable"
    else:
        n = case["n"]
        ids = case["node_ids"]
        coverage.update(raw_range_size=row["raw_event_range"][1] - row["raw_event_range"][0],
                        interactions=sum(map(len, case["snapshots"])),
                        orientation_seed=case["metadata"]["orientation_seed"],
                        orientation_is_observed=case["metadata"]["orientation_is_observed"])
        must = mandatory(case)
        evidence, minimum, bounds = verified_membership(
            case, cfg, row["seed"], options["scope"], options["solve_seconds"],
            options["family_seconds"], options["verify_seconds"], census_only=True,
        )
        coverage.update(status=evidence["minimum_status"], family_status=evidence["family_status"],
                        mandatory_count=len(must), minimum=minimum, minimum_lower=None,
                        minimum_upper=None, driver_raw_ids=None, witness_kind=None,
                        reason=evidence.get("minimum_error"))
        witness = None
        if coverage["status"] == "verified":
            record = evidence["minimum"]
            witness = set(record["best"]["drivers"])
            coverage.update(minimum_lower=record["lower"], minimum_upper=record["upper"],
                            driver_raw_ids=sorted(ids[v] for v in witness),
                            witness_kind="optimal" if minimum is not None else "feasible",
                            status="optimal_verified" if minimum is not None else "bounds_verified",
                            reason=record.get("termination") if minimum is None else None)
        if evidence.get("family_error"):
            coverage["family_reason"] = evidence["family_error"]

        features = node_descriptors(case, closeness=options["closeness"])
        _add_activation(case, features, coverage, options["activation_seconds"])
        _add_thac(case, features, coverage, must, row["seed"], options)

        nodes = []
        complete = evidence["family_status"] == "complete"
        family_known = evidence["family_status"] in ("complete", "partial_verified")
        for v in range(n):
            lower, upper = bounds[v] if family_known else (None, None)
            nodes.append(dict(node=v, raw_node_id=ids[v], mandatory=v in must,
                              selected=None if witness is None else v in witness,
                              optimal_member_probability=str(lower) if complete else None,
                              membership_lower=str(lower) if family_known else None,
                              membership_upper=str(upper) if family_known else None,
                              **features[v]))
        result.update(evidence=evidence, nodes=nodes)
    write_json(output, dict(result, result_sha256=digest(result)))
    return coverage


def _solve(payload):
    return solve_job(*payload)


def write_tables(root, coverage, options):
    from paper_suite.driver_structure_features import ACTIVATION_FEATURES, CLOSENESS, FEATURES, STATIC_DEGREE
    from paper_suite.driver_structure_stats import association, summarize
    from e16.v30_report import write_csv

    features = [*FEATURES, *ACTIVATION_FEATURES]
    if options["closeness"]:
        features.append(CLOSENESS)
    records, node_rows = [], []
    for case in coverage:
        if case["status"] in ("input_unavailable", "build_unavailable"):
            continue
        result = read_json(root / case["evidence_file"])
        metadata = {k: case[k] for k in ("key", "dataset", "design", "input_kind", "scope")}
        nodes = result["nodes"]
        node_rows.extend(dict(metadata, **node) for node in nodes)
        targets = []
        if case["witness_kind"]:
            targets.append((case["witness_kind"] + "_witness", "selected", True))
        if case["family_status"] == "complete":
            targets.append(("optimal_member_probability", "optimal_member_probability", False))
        thac_target = {"complete": "thac", "partial_draws": "thac_partial"}.get(case["thac_status"])
        thac_meta = {k: case[k] for k in ("thac_status", "thac_draws_completed")}
        for universe in ("all", "optional"):
            candidates = [r for r in nodes if universe == "all" or not r["mandatory"]]
            degrees = [r[STATIC_DEGREE] for r in candidates]
            ids = [r["raw_node_id"] for r in candidates]
            comparisons = list(targets)
            if universe == "optional" and thac_target:
                comparisons.append((thac_target, "thac_exact", False))
            for target, label, binary in comparisons:
                labels = [None if r[label] is None else int(r[label]) if binary else Fraction(r[label])
                          for r in candidates]
                seed = seed_for(options["stats_seed"], PROTOCOL, case["key"], target, universe)
                direct_thac = label == "thac_exact"
                descriptors = [(name, [r.get(name) for r in candidates]) for name in features]
                if thac_target and not direct_thac:
                    descriptors.append((thac_target, [None if r["thac_exact"] is None else Fraction(r["thac_exact"])
                                                     for r in candidates]))
                for name, values in descriptors:
                    row, nulls = association(values, labels, degrees, ids, binary=binary,
                                             draws=options["permutations"], seed=seed,
                                             top_k=(case["thac_top_k"] or 0) if direct_thac else None)
                    if direct_thac:
                        row["top_budget_source"] = case["thac_budget_source"]
                    records.append((dict(metadata, universe=universe, target=target, feature=name, **thac_meta, **row),
                                    nulls))

    planned = Counter(case["dataset"] for case in coverage)
    counts = []
    for dataset in options["datasets"]:
        cases = [case for case in coverage if case["dataset"] == dataset]
        counts.append(dict(dataset=dataset, design=options["design"], input_kind=options["input_kind"],
                           planned=len(cases), **{name: sum(case["status"] == name for case in cases)
                                                  for name in ("optimal_verified", "bounds_verified",
                                                               "input_unavailable", "build_unavailable",
                                                               "resource_unresolved", "verification_error")},
                           family_complete=sum(case["family_status"] == "complete" for case in cases),
                           family_verification_error=sum(case["family_status"] == "verification_error"
                                                         for case in cases),
                           thac_complete=sum(case.get("thac_status") == "complete" for case in cases),
                           thac_partial=sum(case.get("thac_status") == "partial_draws" for case in cases),
                           thac_unresolved=sum(case.get("thac_status") == "resource_unresolved" for case in cases),
                           activation_complete=sum(case.get("activation_status") == "complete" for case in cases)))
    summary = summarize(records, planned, bh_scope=options["bh_scope"])
    for row in summary:
        row.update(design=options["design"], input_kind=options["input_kind"], scope=options["scope"],
                   bh_scope=options["bh_scope"])
    tables = dict(case_summary=coverage, dataset_coverage=counts, nodes=node_rows,
                  case_associations=(row for row, _ in records), dataset_associations=summary)
    for name, rows in tables.items():
        write_csv(root, name + ".pending", rows)
        (root / (name + ".pending.csv")).replace(root / (name + ".csv"))


def execute(root, cfg, options, workers):
    plan = prepare_run(root, cfg, options)
    plan_hash = digest(plan)
    payloads = [(root, job, cfg, options, plan_hash) for job in plan["jobs"]]
    coverage = []
    if workers == 1:
        for payload in payloads:
            row = _solve(payload)
            coverage.append(row)
            print(row["key"], row["status"], flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for row in pool.map(_solve, payloads):
                coverage.append(row)
                print(row["key"], row["status"], flush=True)
    write_tables(root, coverage, options)
    if any(r["status"] in ("input_unavailable", "verification_error")
           or r["family_status"] == "verification_error" for r in coverage):
        return 2
    if not any(r.get("witness_kind") or r.get("thac_draws_completed") for r in coverage):
        return 2
    return 0


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--design", choices=("episodes", "full"), default="episodes",
                        help="Existing disjoint induced episodes, or every observed node/event")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--episodes", type=int, default=9)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--orientation", choices=sorted(BUILD_ORIENTATIONS),
                        help="Override configured orientation for a sensitivity run")
    parser.add_argument("--scope", choices=("generic", "generic_fixed"), default="generic",
                        help="Generic gains and dwells, or generic gains at the observed model dwells")
    parser.add_argument("--solve-seconds", type=float, default=30)
    parser.add_argument("--verify-seconds", type=float, default=30)
    parser.add_argument("--family-seconds", type=float,
                        help="0 skips the family census; default 25 for episodes and 0 for full")
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--stats-seed", type=int, default=20261209)
    parser.add_argument("--closeness", action=argparse.BooleanOptionalAction,
                        help="Include undirected strict temporal closeness; enabled by default for episodes")
    parser.add_argument("--activation-seconds", type=float, default=15,
                        help="Per-case budget for directed all-tail closure; 0 skips these scores")
    parser.add_argument("--thac-draws", type=int, default=32,
                        help="Number of paired forward THAC draws for optional nodes; 0 skips THAC")
    parser.add_argument("--thac-seconds", type=float, default=15)
    parser.add_argument("--bh-scope", choices=("dataset", "joint"), default="dataset",
                        help="Adjust within each dataset or jointly over all individual datasets")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--allow-fixture", action="store_true", help="Accept explicitly marked synthetic inputs")
    args = parser.parse_args(argv)
    if min(args.episodes, args.windows, args.permutations, args.workers, *args.sizes) < 1:
        parser.error("windows, episodes, sizes, permutations and workers must be positive")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("dataset names must be unique")
    if args.family_seconds is None:
        args.family_seconds = 25 if args.design == "episodes" else 0
    if args.closeness is None:
        args.closeness = args.design == "episodes"
    times = (args.solve_seconds, args.verify_seconds, args.thac_seconds, args.family_seconds, args.activation_seconds)
    if any(not isfinite(t) for t in times) or min(times[:3]) <= 0 or min(times[3:]) < 0 or args.thac_draws < 0:
        parser.error("time budgets must be finite and positive; family/activation seconds and THAC draws may be zero")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    root = args.out.resolve()
    data_root = args.data_root.resolve()
    if root == data_root:
        parser.error("--out must be separate from --data-root")
    fixture = (data_root / "SYNTHETIC_FIXTURE_ONLY.txt").is_file()
    if fixture and not args.allow_fixture:
        parser.error("this path contains synthetic inputs; use --allow-fixture for regression testing")
    cfg = read_json(args.config)
    if args.orientation:
        for dataset in args.datasets:
            cfg["empirical"]["p3_sampling"]["orientation_profiles"][dataset]["primary"] = args.orientation
    options = {k: v for k, v in vars(args).items()
               if k not in {"out", "config", "data_root", "workers", "allow_fixture"}}
    options.update(data_root=str(data_root), input_kind="synthetic_fixture" if fixture else "raw_events")
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK_NAME).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another process is writing this --out directory")
        return execute(root, cfg, options, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
