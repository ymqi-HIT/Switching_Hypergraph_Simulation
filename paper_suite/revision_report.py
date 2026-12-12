"""Summarize completed selections, paired placement evidence and degree-matched swaps."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from e16.model import ResourceLimit, digest, dynamic_hash, read_json, write_json
from paper_suite.native_comparison import METHODS
from paper_suite.order_features import OrderFeatures, realized_topology

COLORS = {"navy": "#174A67", "orange": "#AD562B", "gray": "#D8DFE3", "muted": "#546973"}
LABELS = {"proposed": "Proposed", "static_proposed": "Proposed, averaged",
          "degree": "Degree", "mag": "MaG adaptation", "dong_origin": "Dong, averaged",
          "dong_snapshot_extension": "Dong, per snapshot"}
BASELINE = "baseline"


def gather(root):
    root = Path(root)
    plan = read_json(root / "plan.json")
    plan_sha = digest(plan)
    for key, expected in plan["jobs"].items():
        p = root / "jobs" / key
        raw = read_json(p / "input.json")
        if digest(raw) != expected:
            raise ValueError(f"changed input: {key}")
        result = p / "result.json"
        actual = read_json(result) if result.is_file() else {"status": "pending"}
        if result.is_file() and plan.get("protocol") == "recheck_v1":
            if actual.get("plan_sha256") != plan_sha or actual.get("result_sha256") != digest(
                    {k: v for k, v in actual.items() if k != "result_sha256"}):
                raise ValueError(f"result does not match its frozen plan: {key}")
        if actual.get("input_sha", expected) != expected:
            raise ValueError(f"result from different case: {key}")
        yield plan["mode"], plan["cohort"], raw, actual


def rows_from_runs(roots, *, descriptor_draws=4, permutation_samples=0, descriptor_seconds=45):
    placements, swaps, degrees, census, nodes, baseline, inventory = [], [], [], [], [], [], []
    degree_membership, node_metrics, descriptor_coverage = [], [], []
    seen = set()
    cohorts = defaultdict(set)
    baseline_cases = {}
    for root in roots:
        for mode, cohort, raw, result in gather(root):
            key = (mode, raw["key"])
            if key in seen:
                raise ValueError(f"duplicate registered case: {key}")
            seen.add(key)
            case = raw["case"]
            if mode == "synthetic" and case:
                cohorts[cohort].add(dynamic_hash(case))
            meta = dict(network=raw["key"], cluster=raw["cluster"], n=raw["n"], family=raw["family"],
                        cohort=cohort, dataset=raw.get("dataset", ""), domain=mode)
            if mode != BASELINE:
                meta.update(realized_topology(case))
            status = result["status"]
            inventory.append(dict(meta, status=status, reason=result.get("reason", "")))
            if mode == BASELINE:
                case_key = (raw["family"], raw["cluster"])
                model_hash = dynamic_hash(case)
                if baseline_cases.setdefault(case_key, model_hash) != model_hash:
                    raise ValueError(f"mismatched target models for baseline cluster {case_key}")
                x = result.get("evidence", {})
                complete = x.get("native_complete", False) and x.get("terminal_verified", False) and status == "complete"
                selection = x.get("selection", {})
                minimum_fields = dict(native_min_lower=selection.get("lower"), native_min_upper=selection.get("upper"))
                baseline.append(dict(meta, **minimum_fields, method=raw["method"], status=status,
                                     complete=complete, n_drivers=x.get("driver_count") if complete else None,
                                     rho_lower=x.get("rho_lower") if complete else None,
                                     rho_upper=x.get("rho_upper") if complete else None,
                                     drivers=x.get("selection", {}).get("drivers") or
                                     x.get("selection", {}).get("best", {}).get("drivers")))
                continue
            if status != "complete":
                continue
            x = result["evidence"]
            meta["order_changes"] = x["order_changes"]
            placements.extend(dict(meta, **r) for r in x["transfers"])
            degrees.extend(dict(meta, **r) for r in x["degree_profiles"])
            features_by_node = {}
            pair_features = None
            if descriptor_draws:
                pair_features = OrderFeatures(case, raw["seed"], descriptor_seconds, permutation_samples)
                refs = OrderFeatures(case, raw["seed"], descriptor_seconds, permutation_samples)
                try:
                    features_by_node = {f["node"]: f for f in refs.node_thac(descriptor_draws)}
                    node_status = "computed" if features_by_node else "no_optional_nodes"
                except ResourceLimit:
                    node_status = "resource_limit"
                descriptor_coverage.append(dict(meta, node_status=node_status,
                                                nodes_with_thac=len(features_by_node),
                                                optional_nodes=len(refs.optional)))
                node_metrics.extend(dict(meta, **f, **{k: v for k, v in features_by_node.get(f["node"], {}).items() if k != "node"})
                                    for f in x["degree_profiles"] if not f["source"])
            info = x["census"].get("order")
            if info:
                census.append(dict(meta, evidence_type="census", **{k: v for k, v in info.items() if k != "nodes"}))
                nodes.extend(dict(meta, evidence_type="census", mandatory=r["node"] in x["mandatory"], **r)
                             for r in info.get("nodes", []))
                models = {m: x["census"][m] for m in ("static", "forward", "reverse")}
                if (all(c["family_complete"] for c in models.values())
                        and len({c["minimum_upper"] for c in models.values()}) == 1):
                    families = {m: c["layers"][-1]["feasible"] for m, c in models.items()}
                    for feature in x["degree_profiles"]:
                        v = feature["node"]
                        if not feature["source"]:
                            probabilities = {m: str(Fraction(sum(v in d for d in sets), len(sets)))
                                             for m, sets in families.items()}
                            degree_membership.append(dict(meta, **feature, minimum=info["b"],
                                                          **{f"p_{m}": prob for m, prob in probabilities.items()},
                                                          **{k: value for k, value in features_by_node.get(v, {}).items() if k != "node"}))
            opt = x.get("optimal_role_evidence") or {}
            if opt and all("family" in r for r in opt.values()) and not (info and info.get("both_complete")):
                a = opt["forward"]["family"]["marginals"]
                b = opt["reverse"]["family"]["marginals"]
                counts = Counter()
                for v, (xv, yv) in enumerate(zip(a, b)):
                    al, au = map(Fraction, xv)
                    bl, bu = map(Fraction, yv)
                    label = ("up" if bl > au else "down" if bu < al else
                             "equal" if al == au == bl == bu else "unresolved")
                    flip = (al == 1 and bu == 0) or (au == 0 and bl == 1)
                    nodes.append(dict(meta, evidence_type="certificates", node=v, mandatory=v in x["mandatory"],
                                      forward=list(map(str, (al, au))), reverse=list(map(str, (bl, bu))),
                                      status=label, strict_flip=flip))
                    counts[label] += 1
                census.append(dict(meta, evidence_type="certificates", status="equal_minimum", **counts,
                                   both_complete=all(r["family"]["complete"] for r in opt.values())))
            for row in x["degree_matched_swaps"]:
                if row["status"] != "evaluated":
                    swaps.append(dict(meta, **row))
                    continue
                data = dict(meta, **{k: v for k, v in row.items()
                                     if k not in ("delta_rank", "winner", "score_diff", "lag_diff")})
                scores = row.get("score_diff", {})
                if pair_features is not None:
                    try:
                        scores = pair_features.pair(row["reference"], row["v"], row["w"])
                    except ResourceLimit:
                        scores = {}
                    data["permutation_count"] = len(pair_features.orders)
                    data["permutation_exhaustive"] = pair_features.exhaustive
                for m in ("static", "forward", "reverse"):
                    data[f"winner_{m}"] = row["winner"][m]
                    data[f"lo_{m}"], data[f"hi_{m}"] = row["delta_rank"][m]
                    for score in ("thac", "direct", "unlock", "toap"):
                        value = scores.get(m, {}).get(score)
                        data[f"{score}_{m}"] = float(Fraction(value)) if value is not None else None
                    value = row["lag_diff"].get(m)
                    data[f"lag_{m}"] = float(Fraction(value)) if value is not None else None
                swaps.append(data)
    if cohorts["discovery"] & cohorts["confirmation"]:
        raise ValueError("identical synthetic models in independent cohorts")
    return dict(placement=placements, swaps=swaps, degree_profiles=degrees, census=census,
                optimal_nodes=nodes, baseline=baseline, inventory=inventory,
                degree_membership=degree_membership, node_metrics=node_metrics,
                descriptor_coverage=descriptor_coverage)


def baseline_summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)
    keys = {r["cluster"] for r in rows}
    common = set.intersection(*(set(r["cluster"] for r in sub if r["complete"])
                                for sub in grouped.values())) if grouped else set()
    summary = []
    for method in METHODS:
        if method not in grouped:
            continue
        sub = grouped[method]
        local = [r for r in sub if r["complete"]]
        matched = [r for r in local if r["cluster"] in common]
        summary.append(dict(method=method, planned=len(sub), complete=len(local),
                            planning_union=len(keys), matched=len(matched),
                            driver_pct=100 * sum(r["n_drivers"] / r["n"] for r in matched) / len(matched) if matched else None,
                            rho_lo_pct=100 * sum(r["rho_lower"] / r["n"] for r in matched) / len(matched) if matched else None,
                            rho_hi_pct=100 * sum(r["rho_upper"] / r["n"] for r in matched) / len(matched) if matched else None))
    return summary



def paired_baselines(rows):
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["cluster"]][r["method"]] = r
    out = []
    for name in METHODS:
        if name == "proposed":
            continue
        pairs = [(v["proposed"], v[name]) for v in by_case.values()
                 if {"proposed", name} <= v.keys()]
        matched = [(a, b) for a, b in pairs if a["complete"] and b["complete"]]
        if pairs:
            row = dict(method=name, planned_pairs=len(pairs), matched_pairs=len(matched))
            for label, items in (("proposed", [a for a, _ in matched]),
                                 ("baseline", [b for _, b in matched])):
                for dest, source in (("drivers", "n_drivers"), ("rho_lower", "rho_lower"), ("rho_upper", "rho_upper")):
                    row[f"{label}_{dest}_pct"] = (100 * sum(x[source] / x["n"] for x in items) / len(items)
                                                  if items else None)
            out.append(row)
    return out

def outcome_counts(rows):
    groups = defaultdict(Counter)
    examples = defaultdict(set)
    for r in rows:
        key = (r["domain"], r["cohort"], r["family"], r["dataset"], r["source"], r["target"], r["b"])
        groups[key][r["status"]] += 1
        if r["status"] == "placement_only":
            examples[key].add(r["network"])
    return [dict(zip(("domain", "cohort", "family", "dataset", "source", "target", "b"), key),
                 comparisons=sum(v.values()), networks_with_placement_only=len(examples[key]),
                 **v) for key, v in sorted(groups.items())]


def degree_matched(rows, inventory):
    out = []
    regions = defaultdict(list)
    registered = defaultdict(Counter)
    def section(r):
        if r["domain"] == "synthetic":
            return (r["domain"], r["cohort"], "", r["family"], r["topology"])
        return (r["domain"], r["cohort"], r["dataset"], "", "")

    for r in inventory:
        if r["domain"] != BASELINE:
            key = section(r)
            registered[key][r["status"]] += 1
            regions[key]
    for r in rows:
        regions[section(r)].append(r)
    for (domain, cohort, dataset, family, topology), records in sorted(regions.items()):
        paired = [r for r in records if r["status"] == "evaluated"]
        current = Counter()
        for row in paired:
            case = (row["winner_forward"], row["winner_reverse"])
            if "unresolved" in case:
                current["unresolved"] += 1
            elif row["strict_order_reversal"]:
                current["strict_reversal"] += 1
            elif case[0] != case[1]:
                current["tie_changed"] += 1
            elif case[0] == "tie":
                current["same_tie"] += 1
            else:
                current["same_winner"] += 1
        # Compare THAC and TOAP on the shared set of decided rows. Lag has
        # two specified orientations. Missing lag is excluded and counted,
        # and lag's complete-case reference is saved separately.
        stat = defaultdict(list)
        decisive = 0
        common = 0
        for r in paired:
            for order in ("forward", "reverse"):
                y = r[f"winner_{order}"]
                if y not in {"v", "w"}:
                    continue
                decisive += 1
                target = 1 if y == "v" else -1
                scores = {key: r.get(f"{key}_{order}") for key in ("thac", "unlock", "direct", "toap")}
                if any(q is None for q in scores.values()):
                    continue
                common += 1
                scores["union_degree_tie"] = 0
                lag = r.get(f"lag_{order}")
                if lag is not None:
                    scores.update(lag_out_earlier=lag, lag_in_earlier=-lag,
                                  thac_on_lag=scores["thac"], toap_on_lag=scores["toap"])
                for feature, score in scores.items():
                    acc = 0.5 if score == 0 else float(score * target > 0)
                    stat[(feature, r["network"])].append(acc)
        performance = {}
        for feat in ("union_degree_tie", "direct", "thac", "unlock", "toap",
                     "lag_out_earlier", "lag_in_earlier", "thac_on_lag", "toap_on_lag"):
            group = [v for (f, _), v in stat.items() if f == feat]
            if group:
                rates = [sum(s) / len(s) for s in group]
                performance[feat] = dict(network_accuracy=sum(rates) / len(rates),
                                         networks=len(group), target_cases=sum(map(len, group)),
                                         missing_from_decided=decisive - sum(map(len, group)))
        cover = registered[(domain, cohort, dataset, family, topology)]
        out.append(dict(domain=domain, cohort=cohort, dataset=dataset, family=family,
                        topology=topology, decisive_ordered_pairs=decisive,
                        common_descriptor_pairs=common,
                        planned_networks=sum(cover.values()), complete_networks=cover["complete"],
                        pending_networks=cover["pending"], unavailable_networks=cover["unavailable"],
                        pairs=len(paired), no_matched_budget_rows=len(records) - len(paired),
                        outcome=dict(current), static_tie_then_order_preference=sum(
                            r["static_tie_then_order_preference"] for r in paired),
                        scores=performance))
    return out


def baseline_plot(summary, paired, out, name="Fig1a_completed_baselines"):
    by = [r for r in summary if r["matched"]]
    show = [r for r in paired if r["matched_pairs"]]
    if not by and not show:
        return False
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")
    if by:
        y = list(range(len(by)))
        axs[0].barh(y, [r["driver_pct"] for r in by], color=COLORS["orange"], label="Selected nodes")
        axs[1].barh(y, [r["rho_lo_pct"] for r in by], color=COLORS["navy"], label="Certified dimension")
        axs[1].barh(y, [r["rho_hi_pct"] - r["rho_lo_pct"] for r in by],
                    left=[r["rho_lo_pct"] for r in by], color=COLORS["gray"], label="Remaining bound")
        for a in axs:
            a.set(yticks=y, yticklabels=[LABELS[r["method"]] for r in by], xlim=(0, 103))
            a.invert_yaxis()
        axs[0].set(xlabel="Selected drivers (% of nodes)", title=f"Completed matched networks (N = {by[0]['matched']})")
        axs[1].set(xlabel="Terminal accessible dimension (% of n)", title="All sets scored on the switching target")
        axs[1].legend(fontsize=7, loc="lower right")
    else:
        for j, (ax, metric, title) in enumerate(zip(axs, ("drivers", "rho_lower"),
                                                     ("Selected drivers", "Certified terminal dimension"))):
            w = .32
            for role, shift, color in (("proposed", -.18, COLORS["navy"]),
                                       ("baseline", .18, COLORS["orange"])):
                y = [i + shift for i in range(len(show))]
                ax.barh(y, [r[f"{role}_{metric}_pct"] for r in show], height=w, color=color,
                        label="Proposed" if role == "proposed" else "Named baseline")
                if j == 1:
                    lower = [r[f"{role}_rho_lower_pct"] for r in show]
                    ax.barh(y, [r[f"{role}_rho_upper_pct"] - l for r, l in zip(show, lower)],
                            height=w, left=lower, color=COLORS["gray"])
            ax.set(yticks=range(len(show)), yticklabels=[
                f"{LABELS[r['method']]}  ({r['matched_pairs']}/{r['planned_pairs']})" for r in show],
                   xlim=(0, 103), xlabel="% of network size", title=title)
            ax.invert_yaxis()
        axs[0].legend(fontsize=7)
        fig.suptitle("Matched case sets for each comparison")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    return True


def placement_plot(rows, out, domain="synthetic"):
    styles = {
        "transfers": ("Transfers", "#256585"),
        "placement_only": ("Recovers at same budget", "#C96C39"),
        "failed_target_budget_unresolved": ("Failed, alternate uncertified", "#E3BCA9"),
        "unresolved_target": ("Target undecided", "#A4AAB1"),
        "source_not_certified": ("Source uncertified", "#CBD3D9"),
        "unresolved_source": ("Source unavailable", "#ABB9C2"),
        "below_mandatory_count": ("Budget below mandatory", "#EBEEF1"),
    }
    groups = defaultdict(Counter)
    for r in rows:
        if r["domain"] == domain:
            name = r["dataset"] if domain == "empirical" else (
                f'{r["cohort"].capitalize()} · {r["family"]} · {r["topology"]}')
            label = f'{name} · {r["source"]} → {r["target"]}'
            groups[label][r["status"]] += 1
    if not groups:
        return False
    grouped = sorted(groups.items())
    fig, ax = plt.subplots(figsize=(10.5, 2.2 + .24 * len(grouped)), layout="constrained")
    left = [0.0] * len(grouped)
    for status, (label, color) in styles.items():
        vals = [100 * counter[status] / sum(counter.values()) for _, counter in grouped]
        if any(vals):
            ax.barh(range(len(grouped)), vals, left=left, color=color, label=label)
        left = [a + b for a, b in zip(left, vals)]
    if any(abs(total - 100) > 1e-7 for total in left):
        raise ValueError("unknown placement outcome")
    ax.set(xlabel="Share of evaluated network–budget comparisons (%)", xlim=(0, 100),
           title="Same number of drivers, different placement outcome",
           yticks=range(len(grouped)), yticklabels=[f"{label} ({sum(c.values())})" for label, c in grouped])
    ax.tick_params(axis="y", labelsize=7)
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=8)
    name = "Fig3a_order_and_placement" if domain == "synthetic" else "Fig_empirical_order_and_placement"
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    return True


def matched_plot(summary, out, domain):
    rows = [x for x in summary if x["domain"] == domain]
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12.0, max(4.1, 2.5 + .30 * len(rows))), layout="constrained")
    labels = [r["dataset"] or f'{r["cohort"].capitalize()} · {r["family"]} · {r["topology"]}' for r in rows]
    categories = ("strict_reversal", "tie_changed", "same_winner", "same_tie", "unresolved")
    colors = ("#B55234", "#D88B48", "#28617B", "#92B0BE", "#D9DDE0")
    names = ("Preferred node flips", "Tie changes", "Same preferred node", "Tie in both", "Unresolved")
    axes = axs[0]
    for j, (status, color, legend) in enumerate(zip(categories, colors, names)):
        total = [max(1, x["pairs"]) for x in rows]
        axes.barh(range(len(rows)), [100 * r["outcome"].get(status, 0) / t for r, t in zip(rows, total)],
                  left=[100 * sum(r["outcome"].get(k, 0) for k in categories[:j]) / t for r, t in zip(rows, total)],
                  color=color, label=legend)
    axes.set(yticks=range(len(rows)), yticklabels=[f"{x} ({r['pairs']})" for x, r in zip(labels, rows)],
             xlim=(0, 100), xlabel="Share of sampled equal-degree pairs (%)",
             title="What changes when the windows are reversed?")
    axes.invert_yaxis()
    axes.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, fontsize=7, frameon=False)
    axes = axs[1]
    fcols = {"direct": "Direct", "thac": "THAC", "unlock": "Unlock", "toap": "TOAP"}
    for j, (k, color) in enumerate(zip(fcols, ("#7696A6", "#204D63", "#AF683C", "#5A516D"))):
        values = [100 * r["scores"][k]["network_accuracy"] if k in r["scores"] else float("nan") for r in rows]
        axes.scatter(values, [i + (j - 1.5) * .12 for i in range(len(rows))], label=fcols[k], color=color)
    axes.axvline(50, color=COLORS["muted"], linestyle="--")
    axes.set(yticks=range(len(rows)), yticklabels=[
        f"{label} ({row['scores'].get('thac',{}).get('networks',0)} networks)"
        for label, row in zip(labels, rows)],
        xlim=(0, 100), xlabel="Correctly ranks the certified winner (%)", title="What can tell equal-degree nodes apart?")
    axes.invert_yaxis()
    axes.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, fontsize=7, frameon=False)
    fig.savefig(out / ("Fig4_degree_matched_switching.pdf" if domain == "synthetic" else "Fig5c_empirical_matched_drivers.pdf"))
    plt.close(fig)



def degree_plot(nodes, members, out):
    import numpy as np

    if not any(r.get("thac_forward") is not None for r in nodes):
        return False
    frame = pd.DataFrame(nodes)
    complete = frame.dropna(subset=["thac_forward", "thac_static", "thac_reverse"]).copy()
    if complete.empty:
        return False
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 6.7), layout="constrained")
    left, right, pleft, pright = axs.flat

    def ecdf(ax, values, label, color, linestyle="-"):
        # A node step curve describes these analyzed networks.
        vals = sorted(float(Fraction(v)) for v in values)
        if vals:
            ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post",
                    label=f"{label} (N={len(vals)})", color=color, linestyle=linestyle)

    distributions = []
    for (domain, cohort), rows in complete.groupby(["domain", "cohort"], sort=True):
        color = {"synthetic": {"discovery": "#204D63", "confirmation": "#AF683C"},
                 "empirical": {"discovery": "#73638A", "confirmation": "#786246"}}[domain][cohort]
        label = cohort.capitalize() if domain == "synthetic" else f"Real events · {cohort}"
        ecdf(left, rows["k_out"], label, color)
        features = {key: rows[key].map(Fraction) for key in
                    ("k_out", "thac_static", "thac_forward", "thac_reverse")}
        for mode, style in (("forward", "-"), ("reverse", "--")):
            key = f"thac_{mode}_minus_static"
            features[key] = features[f"thac_{mode}"] - features["thac_static"]
            ecdf(right, features[key], f"{label} · {mode}", color, style)
        for key, values in features.items():
            x = values.map(float)
            distributions.append(dict(domain=domain, cohort=cohort, feature=key, nodes=len(values),
                                      networks=rows["network"].nunique(), mean=x.mean(), median=x.median(),
                                      n_above_zero=int(x.gt(0).sum()), n_below_zero=int(x.lt(0).sum())))
    pd.DataFrame(distributions).to_csv(out / "degree_distribution_summary.csv", index=False)
    left.set(xlabel="Static union out-degree", ylabel="Cumulative share", title="Same optional nodes · static degree")
    right.axvline(0, color=COLORS["gray"], linewidth=1, zorder=0)
    right.set(xlabel="Paired THAC change from static", ylabel="Cumulative share",
              title="Same optional nodes · effect of switching")
    for ax in (left, right):
        ax.legend(fontsize=7, frameon=False)
    pool = pd.DataFrame(members)
    local = pd.DataFrame()
    if not pool.empty and "thac_forward" in pool:
        local = pool.dropna(subset=["thac_forward", "thac_static", "thac_reverse"]).copy()
    export = []
    if not local.empty:
        local["thac_value"] = local["thac_forward"].map(lambda v: float(Fraction(v)))
        local["THAC quintile"] = pd.cut(local["thac_value"].rank(method="average", pct=True),
                                        np.linspace(0, 1, 6), labels=False, include_lowest=True) + 1
        for ax, feature, title in ((pleft, "k_out", "Strictly resolved optimal families · degree"),
                                   (pright, "THAC quintile", "Same nodes · quintiles of forward THAC")):
            for mode, clr in (("static", "#777777"), ("forward", "#204D63"), ("reverse", "#AF683C")):
                series = local.assign(p=local[f"p_{mode}"].map(lambda v: float(Fraction(v))))
                g = series.groupby(feature).agg(p=("p", "mean"), nodes=("p", "size"),
                                                 networks=("network", "nunique")).reset_index()
                ax.plot(g[feature], g["p"], marker="o", label=mode.capitalize(), color=clr)
                for _, row in g.iterrows():
                    export.append(dict(feature=feature, bucket=int(row[feature]), mode=mode,
                                       membership=float(row["p"]), nodes=int(row["nodes"]),
                                       networks=int(row["networks"])))
            ax.set(xlabel="Static union out-degree" if feature == "k_out" else feature,
                   ylabel="Mean optimal-set membership", ylim=(-.04, 1.04), title=title)
            ax.legend(fontsize=7, frameon=False)
    else:
        for ax in (pleft, pright):
            ax.axis("off")
            ax.text(.05, .5, "No common fully enumerated equal-minimum families with descriptors.",
                    transform=ax.transAxes, wrap=True)
    pd.DataFrame(export, columns=["feature", "bucket", "mode", "membership", "nodes", "networks"]).to_csv(
        out / "degree_membership_summary.csv", index=False)
    fig.savefig(out / "Fig4_degree_distribution.pdf")
    plt.close(fig)
    return True

def render_revision(roots, out, *, descriptor_draws=4, permutation_samples=0, descriptor_seconds=45):
    rows = rows_from_runs(roots, descriptor_draws=descriptor_draws,
                          permutation_samples=permutation_samples, descriptor_seconds=descriptor_seconds)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in rows.items():
        if data:
            pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)
    baseline_rosters = {family: (baseline_summary(sub), paired_baselines(sub))
                        for family in sorted({r["family"] for r in rows["baseline"]})
                        if (sub := [r for r in rows["baseline"] if r["family"] == family])}
    baselines, pairs = baseline_rosters.get("original_e2", ([], []))
    outcomes = outcome_counts(rows["placement"])
    swaps = degree_matched(rows["swaps"], rows["inventory"])
    write_json(out / "summary.json", dict(baselines=baselines, baseline_pairs=pairs, baseline_rosters=baseline_rosters,
                                           placement=outcomes, matched_degree=swaps))
    for family, (count, contrasts) in baseline_rosters.items():
        baseline_plot(count, contrasts, out,
                      name="Fig1a_small_common_baselines" if family == "small_e2" else "Fig1a_completed_baselines")
    for domain in ("synthetic", "empirical"):
        placement_plot(rows["placement"], out, domain)
        matched_plot(swaps, out, domain)
    degree_plot(rows["node_metrics"], rows["degree_membership"], out)
    if (out / "census.csv").is_file():
        cdf = pd.read_csv(out / "census.csv")
        if "domain" in cdf.columns:
            cdf = cdf[cdf["domain"] == "synthetic"]
        inv_df = pd.read_csv(out / "inventory.csv") if (out / "inventory.csv").is_file() else pd.DataFrame()
        if not inv_df.empty and "domain" in inv_df.columns:
            inv_df = inv_df[inv_df["domain"] == "synthetic"]
        if not cdf.empty and {"cohort", "family", "n"}.issubset(cdf.columns):
            census_scales = set(cdf["n"].astype(int).unique().tolist())
            planned_map = {}
            if not inv_df.empty and {"cohort", "family", "n"}.issubset(inv_df.columns):
                inv_small = inv_df[inv_df["n"].astype(int).isin(census_scales)]
                planned_map = inv_small.groupby(["cohort", "family", "n"]).size().to_dict()
            id_rows = []
            all_keys = sorted(set(planned_map.keys()) | set(cdf.groupby(["cohort", "family", "n"]).groups.keys()))
            for coh, fam, n_val in all_keys:
                g = cdf[(cdf["cohort"] == coh) & (cdf["family"] == fam) & (cdf["n"].astype(int) == int(n_val))]
                pl = max(int(planned_map.get((coh, fam, n_val), 0)), len(g))
                id_rows.append(dict(
                    cohort=coh, family=fam, n=int(n_val), planned=pl,
                    equal_minimum=int((g["status"] == "equal_minimum").sum()) if (not g.empty and "status" in g.columns) else 0,
                    families_complete=int(g["both_complete"].astype(str).str.strip().str.lower().eq("true").sum()) if (not g.empty and "both_complete" in g.columns) else 0,
                ))
            pd.DataFrame(id_rows).to_csv(out / "fig3a_identity_summary.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs="+", type=Path, required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--descriptor-draws", type=int, default=4)
    p.add_argument("--permutation-samples", type=int, default=0)
    p.add_argument("--descriptor-seconds", type=float, default=45)
    a = p.parse_args()
    from math import isfinite
    if min(a.descriptor_draws, a.permutation_samples) < 0 or not isfinite(a.descriptor_seconds) or a.descriptor_seconds <= 0:
        p.error("descriptor draws and permutation samples must be nonnegative, descriptor seconds positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("the figure output directory must be empty")
    render_revision(a.run, a.out, descriptor_draws=a.descriptor_draws,
                    permutation_samples=a.permutation_samples, descriptor_seconds=a.descriptor_seconds)


if __name__ == "__main__":
    main()
