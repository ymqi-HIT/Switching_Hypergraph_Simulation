"""Build Fig. 7 selection and local switching analyses from driver_structure results."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import TextIOWrapper
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

import numpy as np

from e16.model import seed_for, write_json
from e16.v30_report import write_csv
from paper_suite.driver_structure_stats import _bh, _null, _strata, _top_selection, empirical_p

COMPARATORS = {
    "activation_closeness": "Activation closeness",
    "temporal_closeness": "Temporal closeness",
    "temporal_broadcast_ratio": "Broadcast / receive",
    "net_exposure": "Net exposure",
    "union_hyperdegree": "Static hyperdegree",
}
LOCAL = {
    "incident_persistence": "Incident persistence",
    "incident_turnover": "Incident turnover",
}
COLORS = ("#0072B2", "#CC79A7", "#D55E00", "#009E73", "#6F6479")
SUMMARY_TABLES = ("case_summary", "dataset_associations")
TARGETS = {"thac": "complete", "thac_partial": "partial_draws"}
MATCH_FIELDS = {
    "undirected": ("union_hyperdegree",),
    "directed": ("union_hyperdegree", "union_tail_degree", "union_head_degree"),
}
ALL_DATASETS = "ALL_DATASETS"


@dataclass(frozen=True)
class Run:
    label: str
    path: Path
    prefix: str | None
    has_nodes: bool

    @contextmanager
    def open(self, name):
        filename = name + ".csv"
        if self.prefix is None:
            with (self.path / filename).open(encoding="utf-8-sig", newline="") as stream:
                yield stream
        else:
            with ZipFile(self.path) as archive:
                member = f"{self.prefix}/{filename}" if self.prefix else filename
                with TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as stream:
                    yield stream


def find_runs(paths):
    """Accept run directories or ZIPs containing one or more run directories."""
    runs = []
    for path in dict.fromkeys(p.resolve() for p in paths):
        if path.is_dir():
            if any(not (path / f"{name}.csv").is_file() for name in SUMMARY_TABLES):
                raise ValueError(f"missing case_summary.csv or dataset_associations.csv in {path}")
            runs.append(Run(path.name, path, None, (path / "nodes.csv").is_file()))
            continue
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
            if len(members) != len(set(members)):
                raise ValueError(f"duplicate member in {path}")
            files = set(members)
            candidates = sorted(str(PurePosixPath(name).parent)
                                for name in files if PurePosixPath(name).name == "case_summary.csv")
            for prefix in candidates:
                prefix = "" if prefix == "." else prefix
                parent = prefix + "/" if prefix else ""
                if parent + "dataset_associations.csv" in files:
                    runs.append(Run(PurePosixPath(prefix).name if prefix else path.stem, path, prefix,
                                    parent + "nodes.csv" in files))
            if not candidates or not any(run.path == path for run in runs):
                raise ValueError(f"no Fig. 7 run tables in {path}")
    labels = [r.label for r in runs]
    if len(labels) != len(set(labels)):
        raise ValueError("run directory names must be distinct in a single report")
    return runs


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"nonfinite CSV value: {value}")
    return result


def integer(value):
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a CSV integer, received {value!r}") from exc


def table(run, name, required):
    with run.open(name) as stream:
        reader = csv.DictReader(stream)
        missing = set(required).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{run.label}/{name}.csv lacks columns: {', '.join(sorted(missing))}")
        yield from reader


def source_hash(run, table_name):
    h = sha256()
    with run.open(table_name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), ""):
            h.update(chunk.encode("utf-8"))
    return h.hexdigest()


def raw_assoc(run, target):
    required = ("dataset", "target", "universe", "feature", "spearman", "degree_q",
                "top_lift", "top_precision", "overlap_cases")
    selected = {}
    available = COMPARATORS.keys() | LOCAL.keys()
    for r in table(run, "dataset_associations", required):
        name = r["feature"]
        if r["target"] != target or r["universe"] != "optional" or name not in available:
            continue
        key = r["dataset"], name
        if key in selected:
            raise ValueError(f"{run.label}: duplicate dataset association {key}")
        values = {k: number(r.get(k)) for k in
                  ("spearman", "q", "degree_adjusted_effect", "degree_q", "top_lift", "top_lift_p", "top_lift_q", "top_precision")}
        for name in ("tested_cases", "degree_tested_cases", "overlap_cases", "overlap_datasets", "label_cases"):
            values[name] = int(r[name]) if r.get(name) not in ("", None) else None
        selected[key] = values
    return selected


def load_nodes(run, cases, match_fields):
    """Use exact THAC rationals and keep only fields used by the report."""
    features = list(dict.fromkeys([*COMPARATORS, *LOCAL]))
    by_case, members = defaultdict(list), defaultdict(set)
    fields = ("key", "dataset", "raw_node_id", "mandatory", "thac_exact", *features, *match_fields)
    for row in table(run, "nodes", fields):
        key = row["key"]
        if key not in cases:
            raise ValueError(f"{run.label}: nodes table contains unknown case {key}")
        wanted = cases[key]
        if row["dataset"] != wanted["dataset"] or any(
            row.get(field) not in (None, wanted.get(field)) for field in ("design", "scope", "input_kind")
        ):
            raise ValueError(f"{run.label}: nodes table metadata disagrees with {key}")
        raw_id_str = row["raw_node_id"].strip()
        try:
            ident = integer(raw_id_str)
        except ValueError:
            ident = raw_id_str
        if ident in members[key]:
            raise ValueError(f"{run.label}: duplicate node {ident} in {key}")
        members[key].add(ident)
        must = row["mandatory"].strip().lower()
        if must not in ("true", "false"):
            raise ValueError(f"{run.label}: invalid mandatory flag in {key}")
        if must == "true" or not row["thac_exact"]:
            continue
        roles = tuple(integer(row[name]) for name in match_fields)
        by_case[key].append(dict(raw=ident, score=Fraction(row["thac_exact"]), match=roles,
                                 **{name: number(row[name]) for name in features}))
    for case in cases.values():
        if case["thac_status"] in TARGETS.values() and len(members[case["key"]]) != integer(case["n"]):
            raise ValueError(f"{run.label}: incomplete nodes table for {case['key']}")
    for key in by_case:
        by_case[key].sort(key=lambda r: (isinstance(r["raw"], str), r["raw"]))
    return by_case


def paired_selection(nodes, k):
    """Expected Top-K overlap under independent uniform cutoff tie-breaking."""
    common = [r for r in nodes if all(r[feature] is not None for feature in COMPARATORS)]
    n = len(common)
    if not 0 < k < n:
        return n, {}
    w = _top_selection(np.array([r["score"] for r in common]), k)[3]
    stats = {}
    for feature in COMPARATORS:
        x = _top_selection(np.array([r[feature] for r in common]), k)[3]
        hits = float(w @ x)
        stats[feature] = dict(top_precision=hits/k, top_lift=hits*n/(k*k))
    return n, stats


def local_contrast(values, weights, strata, draws, seed):
    """Contrast original THAC Top-K and its complement on feature-observed nodes."""
    keep = [i for i, val in enumerate(values) if val is not None]
    y = np.array([values[i] for i in keep])
    w = weights[keep]
    mass = float(w.sum())
    rest = float((1-w).sum())
    row = dict(observed_nodes=len(keep), top_observed_mass=mass,
               status="insufficient_observed_groups",
               matched_status="not_tested")
    if not (mass > 0 and rest > 0):
        return row, (None, None)
    contrast = (w/mass) - ((1-w)/rest)
    top_mean = float((w @ y) / mass)
    other_mean = float(((1-w) @ y) / rest)
    row.update(top_mean=top_mean, other_mean=other_mean,
               raw_delta_pp=100*(top_mean-other_mean))
    if np.ptp(w) == 0 or np.ptp(y) == 0:
        mean = float(y.mean())
        row.update(status="constant_selection" if np.ptp(w) == 0 else "constant_feature",
                   top_mean=mean, other_mean=mean, raw_delta_pp=0.0)
        return row, (None, None)
    _, uniform, _ = _null(y, contrast, [np.arange(len(keep))], draws, seed)
    expected, matched, movable = _null(y, contrast, _strata([strata[i] for i in keep]), draws, seed+1)
    raw = row["raw_delta_pp"]
    row.update(status="tested", p=empirical_p(raw, 100*uniform),
               matched_null_delta_pp=100*expected, movable_nodes=movable,
               matched_status="tested" if movable else "no_within_stratum_variation")
    if matched is not None:
        effect = raw - 100*expected
        row.update(matched_delta_pp=effect, matched_p=empirical_p(effect, 100*matched))
    return row, (100*uniform, None if matched is None else 100*matched)


def case_outputs(cases, nodes, target, draws, seed):
    paired, profiles = [], []
    for key, case in sorted(cases.items()):
        if case["thac_status"] != TARGETS[target]:
            continue
        items = nodes.get(key, [])
        if len(items) != integer(case["n"]) - integer(case["mandatory_count"]):
            raise ValueError(f"THAC scores did not cover all optional nodes of {key}")
        k = integer(case["thac_top_k"]) if case["thac_top_k"] else 0
        meta = dict(key=key, dataset=case["dataset"], n=integer(case["n"]), optional_nodes=len(items),
                    top_k=k, budget_source=case["thac_budget_source"],
                    thac_draws=integer(case["thac_draws_completed"]))
        n, matches = paired_selection(items, k)
        for feature in COMPARATORS:
            paired.append(dict(meta, feature=feature, common_nodes=n,
                               status="ok" if matches else "insufficient_common_nodes",
                               **matches.get(feature, {})))
        if 0 < k < len(items):
            core, tied, slots, weights = _top_selection(np.array([r["score"] for r in items]), k)
            meta.update(thac_core_raw_ids=[r["raw"] for r, selected in zip(items, core) if selected],
                        thac_cutoff_raw_ids=[r["raw"] for r, selected in zip(items, tied) if selected],
                        thac_cutoff_slots=slots)
            for feature in LOCAL:
                values, nulls = local_contrast([r[feature] for r in items], weights,
                                               [r["match"] for r in items], draws,
                                               seed_for(seed, key, feature, "fig7_local"))
                profiles.append((dict(meta, feature=feature, **values), nulls))
        else:
            for feature in LOCAL:
                profiles.append((dict(meta, feature=feature, status="invalid_top_budget",
                                      matched_status="not_tested"), (None, None)))
    return paired, profiles


def paired_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            grouped[row["dataset"], row["feature"]].append(row)
    output = {}
    for key, group in grouped.items():
        output[key] = dict(paired_cases=len(group), paired_datasets=1,
                           **{f"paired_{field}": float(np.mean([r[field] for r in group]))
                              for field in ("top_precision", "top_lift")})
    for feature in COMPARATORS:
        group = [r for (_, name), r in output.items() if name == feature]
        if group:
            output[ALL_DATASETS, feature] = dict(paired_cases=sum(r["paired_cases"] for r in group),
                                                 paired_datasets=len(group),
                                                 **{field: float(np.mean([r[field] for r in group]))
                                                    for field in ("paired_top_precision", "paired_top_lift")})
    return output


def local_summary(records):
    groupings = defaultdict(list)
    for row, nulls in records:
        groupings[row["dataset"], row["feature"]].append((row, nulls))
    outputs, used = [], defaultdict(list)
    effects = (("raw_delta_pp", "p", "q"), ("matched_delta_pp", "matched_p", "matched_q"))
    for (dataset, feature), group in sorted(groupings.items()):
        row = dict(dataset=dataset, feature=feature, label_cases=len(group))
        nulls = []
        for index, (effect, p_key, _) in enumerate(effects):
            measured = [(r[effect], n[index]) for r, n in group if n[index] is not None]
            row["matched_tested_cases" if index else "tested_cases"] = len(measured)
            nulls.append(None)
            if measured:
                row[effect] = float(np.mean([value for value, _ in measured]))
                nulls[index] = np.mean([distribution for _, distribution in measured], axis=0)
                row[p_key] = empirical_p(row[effect], nulls[index])
        outputs.append(row)
        used[feature].append((row, nulls))
    for feature, group in sorted(used.items()):
        row = dict(dataset=ALL_DATASETS, feature=feature)
        for name in ("label_cases", "tested_cases", "matched_tested_cases"):
            row[name] = sum(r[name] for r, _ in group)
        for index, (effect, p_key, _) in enumerate(effects):
            measured = [(r[effect], n[index]) for r, n in group if n[index] is not None]
            row["matched_datasets" if index else "tested_datasets"] = len(measured)
            if measured:
                row[effect] = float(np.mean([value for value, _ in measured]))
                row[p_key] = empirical_p(row[effect], np.mean([n for _, n in measured], axis=0))
        outputs.append(row)
    for dataset in {r["dataset"] for r in outputs}:
        rows = [r for r in outputs if r["dataset"] == dataset]
        for _, p_key, q_key in effects:
            _bh(rows, p_key, q_key)
    return outputs


def make_selection(saved, paired, datasets, *, has_nodes):
    rows = []
    for dataset in [*datasets, ALL_DATASETS]:
        for feature in COMPARATORS:
            original = saved.get((dataset, feature), {})
            same_nodes = paired.get((dataset, feature), {})
            row = dict(dataset=dataset, feature=feature)
            row.update({f"saved_{k}": v for k, v in original.items()})
            row.update(same_nodes)
            if has_nodes:
                row.update(panel_top_lift=same_nodes.get("paired_top_lift"),
                           panel_cases=same_nodes.get("paired_cases", 0), panel_source="complete_case_paired")
            else:
                row.update(panel_top_lift=original.get("top_lift"), panel_cases=original.get("overlap_cases", 0),
                           panel_source="saved_run_summary")
            rows.append(row)
    return rows


def plot_run(run, datasets, selection, local, rank_rows, out, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def points(ax, rows, attributes, markers):
        lookup = {(r["dataset"], r["feature"]): r for r in rows}
        names = list(attributes)
        for i, dataset in enumerate(labels):
            for j, (feature, names_and_styles) in enumerate(attributes.items()):
                row = lookup.get((dataset, feature), {})
                pos = i + (j - (len(names)-1)/2) * .145
                for field, marker in zip(names_and_styles, markers):
                    value = row.get(field)
                    if value is not None:
                        fill = "white" if len(markers) > 1 and marker == "o" else COLORS[j]
                        ax.scatter(value, pos, marker=marker, s=39, facecolors=fill,
                                   edgecolors=COLORS[j], linewidths=1.15, zorder=3)

    labels = [ALL_DATASETS, *datasets]
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(11.4, max(4.5, len(labels)*.44+1.85)))
    a.set_title("A   Node selection", loc="left", weight="bold")
    a.set_xlabel(r"Top-$K$ overlap lift vs. random")
    a.axvline(1, color="#9C9C9C", lw=.9, ls="--")
    points(a, selection, {f: ["panel_top_lift"] for f in COMPARATORS}, ["o"])
    if not any(r["panel_top_lift"] is not None for r in selection):
        a.text(.5, .52, r"No comparable Top-$K$ sets", transform=a.transAxes, ha="center", color="#505050")
    a.legend(handles=[Line2D([0], [0], color=color, marker="o", ls="", label=label)
                      for color, label in zip(COLORS, COMPARATORS.values())],
             loc="upper left", bbox_to_anchor=(-.01, -.15), ncol=2, frameon=False, fontsize=8)
    a.set_yticks(range(len(labels)), ["Equal-weight mean" if d == ALL_DATASETS else d for d in labels])
    a.set_ylim(len(labels)-.45, -.55)
    b.set_title("B   Local switching environment", loc="left", weight="bold")
    b.axvline(0, color="#9C9C9C", lw=.9, ls="--")
    if run.has_nodes:
        points(b, local, {f: ["raw_delta_pp", "matched_delta_pp"] for f in LOCAL}, ["o", "D"])
        if not any("raw_delta_pp" in r for r in local):
            b.text(.5, .52, "No local contrasts with variation", transform=b.transAxes,
                   ha="center", color="#505050")
        b.set_xlabel(r"Top-$K$ minus others (percentage points)")
        key = [
            Line2D([0], [0], color=COLORS[i], lw=3, label=label) for i, label in enumerate(LOCAL.values())
        ] + [Line2D([0], [0], color="#454545", ls="", marker=mk, markerfacecolor=fill, label=label)
             for mk, fill, label in (("o", "white", "Raw"), ("D", "#454545", "Degree-adjusted"))]
    else:
        points(b, rank_rows, {f: ["spearman", "degree_adjusted_effect"] for f in LOCAL}, ["o", "D"])
        b.set_xlabel("Rank association (saved summaries)")
        key = [
            Line2D([0], [0], color=COLORS[i], lw=3, label=label) for i, label in enumerate(LOCAL.values())
        ] + [Line2D([0], [0], color="#454545", ls="", marker=mk, markerfacecolor=fill, label=label)
             for mk, fill, label in (("o", "white", "Spearman"), ("D", "#454545", "Degree-adjusted"))]
    b.legend(handles=key, loc="upper left", bbox_to_anchor=(-.01, -.15), ncol=2, frameon=False, fontsize=8)
    for ax in (a, b):
        ax.grid(axis="x", color="#E8E8E8", lw=.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9, length=0)
    fig.suptitle(run.label + ("" if target == "thac" else r"  |  Partial $\hat{d}_v^{\mathrm{sw}}$"), x=.13, ha="left",
                 fontsize=13, weight="bold")
    source = (r"Common $\hat{d}_v^{\mathrm{sw}}$-scored node sets for panel A." if run.has_nodes else
              "Panel A uses saved feature-specific summaries.")
    right = (r"Panel B uses original $\hat{d}_v^{\mathrm{sw}}$ selections." if run.has_nodes else
             "Node table absent. Panel B shows rank summaries.")
    fig.text(.13, .022, f"{source}  {right}", fontsize=8, color="#444444")
    fig.subplots_adjust(left=.17, right=.98, bottom=.27, top=.83, wspace=.14)
    filename = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run.label).strip("._") or "run"
    if filename != run.label:
        filename += "-" + sha256(run.label.encode()).hexdigest()[:8]
    fig.savefig(out / f"fig7_{filename}.pdf", bbox_inches="tight")
    fig.savefig(out / f"fig7_{filename}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def execute(runs, args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    hashes, selections, paired_cases, case_profiles, profiles, ranks = [], [], [], [], [], []
    for run in runs:
        keys = ("key", "dataset", "n", "thac_status", "thac_top_k", "thac_budget_source",
                "mandatory_count", "thac_draws_completed")
        cases = {}
        for row in table(run, "case_summary", keys):
            if row["key"] in cases:
                raise ValueError(f"{run.label}: duplicate case {row['key']}")
            cases[row["key"]] = row
        datasets = sorted({r["dataset"] for r in cases.values()})
        saved = raw_assoc(run, args.target)
        detail, local_cases = [], []
        if run.has_nodes:
            nodes = load_nodes(run, cases, MATCH_FIELDS[args.match])
            detail, local_cases = case_outputs(cases, nodes, args.target, args.draws, args.seed)
        paired = paired_summary(detail)
        selection = make_selection(saved, paired, datasets, has_nodes=run.has_nodes)
        local = local_summary(local_cases)
        rank = [dict(dataset=d, feature=f, **values) for (d, f), values in saved.items() if f in LOCAL]
        meta = dict(run=run.label, target=args.target, node_detail=run.has_nodes)
        selections.extend(dict(meta, saved_rank_match="undirected", **row) for row in selection)
        paired_cases.extend(dict(meta, **row) for row in detail)
        case_profiles.extend(dict(meta, degree_match=args.match, **row) for row, _ in local_cases)
        profiles.extend(dict(meta, degree_match=args.match, **row) for row in local)
        ranks.extend(dict(meta, degree_match="undirected", **row) for row in rank)
        fields = [*SUMMARY_TABLES, "nodes"] if run.has_nodes else list(SUMMARY_TABLES)
        target_cases = sum(r["thac_status"] == TARGETS[args.target] for r in cases.values())
        paired_count = len({r["key"] for r in detail if r["status"] == "ok"})
        hashes.append(dict(meta, path=str(run.path), zip_prefix=run.prefix, planned_cases=len(cases),
                           target_cases=target_cases,
                           paired_selection_cases=paired_count,
                           local_case_rows=len(local_cases),
                           normalized_utf8_sha256={name + ".csv": source_hash(run, name) for name in fields}))
        if not args.tables_only and (saved or detail or local_cases):
            plot_run(run, datasets, selection, local, rank, out, args.target)
        print(f"{run.label}: {len(cases)} planned, {paired_count} paired selection cases, "
              f"{len(local_cases)} local rows", flush=True)
    tables = dict(fig7_selection=selections, fig7_selection_cases=paired_cases,
                  fig7_local_cases=case_profiles, fig7_local_summary=profiles, fig7_local_rank=ranks)
    for name, rows in tables.items():
        if rows:
            write_csv(out, name + ".pending", rows)
        else:
            (out / (name + ".pending.csv")).write_text("run,target,dataset,feature\n", encoding="utf-8")
        (out / (name + ".pending.csv")).replace(out / (name + ".csv"))
    write_json(out / "fig7_manifest.json", dict(protocol="fig7_node_selection_v1", target=args.target,
                                               degree_match=args.match, draws=args.draws, seed=args.seed, runs=hashes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", type=Path, required=True, help="Result directories or ZIP files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, default="thac")
    parser.add_argument("--match", choices=MATCH_FIELDS, default="undirected")
    parser.add_argument("--draws", type=int, default=1999)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--require-nodes", action="store_true", help="Require node-level data for each input run")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args(argv)
    if args.draws < 1:
        parser.error("--draws must be positive")
    try:
        runs = find_runs(args.run)
        if args.require_nodes:
            missing = [run.label for run in runs if not run.has_nodes]
            if missing:
                raise ValueError("nodes.csv required for " + ", ".join(missing))
        execute(runs, args)
    except (BadZipFile, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
