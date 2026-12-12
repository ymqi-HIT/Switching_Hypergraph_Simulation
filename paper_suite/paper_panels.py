"""Remaining manuscript panels from explicitly verified, hashed report tables."""
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from e16.data import file_sha
from e16.model import read_json

BLUE, RED, GRAY = "#22617D", "#AE5637", "#CBD4DA"


def numbers(series):
    return series.map(lambda x: float(Fraction(str(x))) if pd.notna(x) else np.nan)


def truth(series):
    return series.astype(str).str.strip().str.lower().eq("true")


def verified_tables(path, names, allow_fixture=False):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if manifest.get("mode") != "VERIFIED_ONLY":
        raise ValueError(f"verified-only report required: {path}")
    if not isinstance(manifest.get("fixture_only"), bool):
        raise ValueError(f"missing fixture provenance: {path}; regenerate the report")
    if manifest["fixture_only"] and not allow_fixture:
        raise ValueError(f"smoke report requires --allow-fixture: {path}")
    out = {}
    for name in names:
        p = path / (name + ".csv")
        expected = manifest.get("output_sha256", {}).get(p.name)
        if expected is None or not p.is_file() or file_sha(p) != expected:
            raise ValueError(f"unbound or changed report table: {p}")
        out[name] = pd.read_csv(p, low_memory=False) if p.stat().st_size else pd.DataFrame()
    return manifest, out


def intervals(ax, data, labels, title, xlabel, *, start=0):
    y = np.arange(start, start + len(data))
    for i, (lo, hi) in zip(y, data):
        color = BLUE if lo > 0 else RED if hi < 0 else "#5A6870"
        if lo == hi:
            ax.plot(lo, i, "o", color=color, ms=4)
        else:
            ax.plot([lo, hi], [i, i], color=color, linewidth=2)
            ax.plot([lo, hi], [i, i], "|", color=color, ms=8)
    ax.axvline(0, color="#89969C", lw=1)
    ax.set(yticks=y, yticklabels=labels, title=title, xlabel=xlabel)
    ax.invert_yaxis()


def save(fig, out, stem, fixture):
    if fixture:
        fig.suptitle("Smoke fixture or pilot validation", color=RED, fontsize=10)
    fig.savefig(out / (stem + ".pdf"))
    plt.close(fig)
    return stem


def fig1b(anytime, efficiency, out, fixture):
    if anytime.empty or efficiency.empty:
        return None
    x = anytime[anytime["method"] == "proposed"].copy()
    x["gap"] = (numbers(x["upper"]) - numbers(x["lower"])) / numbers(x["n"])
    attempts = efficiency[efficiency["method"] == "proposed"].copy()
    if attempts.empty or x.empty:
        return None
    key = ["base", "domain", "n"]
    if attempts.duplicated(key).any():
        raise ValueError("duplicate proposed timing outcomes")
    hits = (x[x["gap"].le(0.1)].groupby(key)["seconds"].min().rename("hit_s").reset_index())
    timings = attempts[key + ["native_seconds"]].merge(hits, how="left", on=key)
    fig, axes = plt.subplots(1, timings["domain"].nunique(), figsize=(3.9 * timings["domain"].nunique(), 3.4),
                             squeeze=False, layout="constrained")
    for ax, (domain, g) in zip(axes[0], timings.groupby("domain")):
        hit = g["hit_s"].notna() & g["hit_s"].gt(0)
        elapsed = g["native_seconds"].notna() & g["native_seconds"].gt(0)
        ax.scatter(g.loc[hit, "n"], g.loc[hit, "hit_s"], color=BLUE, label="Reached 10%")
        ax.scatter(g.loc[~hit & elapsed, "n"], g.loc[~hit & elapsed, "native_seconds"],
                   facecolors="none", edgecolors=RED, marker="^", label="Stopped without hit")
        count = int((~hit & ~elapsed).sum())
        ax.set(yscale="log", xlabel="Nodes n", ylabel="Elapsed seconds",
               title=f"{domain} · {int(hit.sum())}/{len(g)} hit · {count} unavailable")
        ax.legend(frameon=False, fontsize=7)
    wt_rows = []
    for (domain, n_val), g in timings.groupby(["domain", "n"]):
        h = g["hit_s"].dropna()
        h = h[h.gt(0)]
        wt_rows.append(dict(
            domain=domain, n=int(n_val), planned=len(g), hits=len(h),
            median=float(h.median()) if len(h) else np.nan,
            q25=float(h.quantile(0.25)) if len(h) else np.nan,
            q75=float(h.quantile(0.75)) if len(h) else np.nan,
        ))
    pd.DataFrame(wt_rows).to_csv(out / "fig1b_width_timing.csv", index=False)
    return save(fig, out, "Fig1b_time_to_certified_width", fixture)


def fig1c(table, out, fixture, eff_fixed=None, eff=None, cap_seconds=32.0):
    if table.empty:
        return None
    table = table.copy()
    table["matched"] = truth(table["proposed_observed"]) & truth(table["baseline_observed"])
    gain_rows = []
    labels, bounds = [], []
    for (domain, method), group in table.groupby(["domain", "method"]):
        valid = group[group["matched"]]
        lo_s = numbers(valid["lower"]) if not valid.empty else pd.Series(dtype=float)
        hi_s = numbers(valid["upper"]) if not valid.empty else pd.Series(dtype=float)
        gain_rows.append(dict(
            domain=domain, method=method, planned=len(group), paired=len(valid),
            gain_lower=100.0 * float(lo_s.mean()) if len(lo_s) else 100.0 * float(numbers(group["lower"]).mean()),
            gain_upper=100.0 * float(hi_s.mean()) if len(hi_s) else 100.0 * float(numbers(group["upper"]).mean()),
            wins=int(lo_s.gt(0).sum()) if len(lo_s) else 0,
            losses=int(hi_s.lt(0).sum()) if len(hi_s) else 0,
        ))
        if not valid.empty:
            labels.append(f"{domain} · {method} ({len(valid)}/{len(group)})")
            bounds.append([100 * float(lo_s.mean()), 100 * float(hi_s.mean())])
    pd.DataFrame(gain_rows).to_csv(out / "fig1c_gain_summary.csv", index=False)

    # Export fig1b_common_timing.csv if eff_fixed is provided
    if eff_fixed is not None and not eff_fixed.empty:
        ef = eff_fixed.copy()
        ef["full_hit"] = numbers(ef["lower"]).eq(numbers(ef["n"]))
        has_per_budget_time = "budget_seconds" in ef.columns
        ct_rows = []
        for (domain, method), group in table.groupby(["domain", "method"]):
            planned_n = len(group)
            scored_both = int(group["matched"].sum())
            p_sub = ef[(ef["domain"] == domain) & (ef["method"] == "proposed")]
            b_sub = ef[(ef["domain"] == domain) & (ef["method"] == method)]
            if has_per_budget_time:
                def _censored_stats(sub):
                    # Unified right-censoring at cap_seconds over ALL planned (base, b) tasks:
                    # hit iff lower == n AND budget_seconds <= cap_seconds; non-hits censored at cap_seconds.
                    if sub.empty:
                        return 0, float(cap_seconds)
                    secs = numbers(sub["budget_seconds"])
                    hits_mask = sub["full_hit"] & secs.notna() & secs.le(cap_seconds)
                    hits = int(hits_mask.sum())
                    hit_time_sum = float(secs[hits_mask].sum())
                    non_hits = max(0, planned_n - hits)
                    return hits, (hit_time_sum + non_hits * float(cap_seconds)) / max(1, planned_n)
                p_hits, p_sec = _censored_stats(p_sub)
                b_hits, b_sec = _censored_stats(b_sub)
                proto = "per_budget_censored_v1"
            else:
                p_hits = int(p_sub["full_hit"].sum())
                b_hits = int(b_sub["full_hit"].sum())
                p_sec, b_sec = np.nan, np.nan
                proto = "hits_only_no_per_budget_timing"
            ct_rows.append(dict(
                domain=domain, method=method, planned=planned_n, scored_both=scored_both,
                proposed_hits=p_hits, proposed_restricted_seconds=p_sec,
                baseline_hits=b_hits, baseline_restricted_seconds=b_sec,
                timing_protocol=proto,
            ))
        pd.DataFrame(ct_rows).to_csv(out / "fig1b_common_timing.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 1.6 + .27 * max(1, len(labels)))),
                           layout="constrained")
    if not bounds:
        plt.close(fig)
        return None
    intervals(ax, bounds, labels, "Matched driver counts on the same terminal target",
              "Mean certified dimension gain (percentage points of n)")
    return save(fig, out, "Fig1c_equal_budget_dimension_gain", fixture)


CORE_COST_FAMILIES = (
    "broadcast",
    "coupling",
    "factorial",
    "heterogeneous",
    "identity_coupled",
    "product",
)


def fig2(demand, costs, out, fixture):
    """Strictly filtered factorial sign reversal and core-family decomposition.
    Refuses to plot (raises ValueError) on missing `family` column, non-factorial-only
    input, or duplicate factorial pair records.
    """
    if demand.empty or costs.empty:
        return None
    if "family" not in demand.columns or "family" not in costs.columns:
        raise ValueError("Fig. 2 requires explicit `family` column in demand and cost_decomposition")
    d_base = demand[(demand["family"] == "factorial")
                    & (demand["pair"] == "static__original")
                    & demand["tail"].notna() & demand["head"].notna()]
    c_base = costs[costs["family"].isin(CORE_COST_FAMILIES)
                   & (costs["pair"] == "static__original")]
    common_scopes = set(d_base["scope"].dropna()) & set(c_base["scope"].dropna())
    scope = next((s for s in ("generic_fixed", "point", "generic") if s in common_scopes), None)
    if scope is None:
        raise ValueError("Fig. 2 requires a shared factorial/decomposition scope; none found")
    df = d_base[d_base["scope"] == scope].copy()
    if "base" in df.columns and df.duplicated(["base", "tail", "head"]).any():
        raise ValueError("Duplicate factorial records detected in Fig. 2 demand input")
    cs = c_base[c_base["scope"] == scope].copy()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, max(4.2, 2 + .24 * cs.groupby(["family", "component"]).ngroups)),
                               layout="constrained")
    categories = ("Fewer", "More", "Same", "Unresolved")
    c = (BLUE, RED, "#8AABA8", GRAY)
    grouped, dir_rows = [], []
    for (tail, head), g in df.groupby(["tail", "head"], dropna=True):
        lo, hi = numbers(g["lower"]), numbers(g["upper"])
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()):
            raise ValueError(f"Invalid or inverted interval bounds in Fig. 2 demand for cell ({tail}, {head})")
        same = lo.eq(0) & hi.eq(0)
        fewer, more, eq = int(lo.gt(0).sum()), int(hi.lt(0).sum()), int(same.sum())
        unres = len(g) - fewer - more - eq
        grouped.append((f"tails {tail} · heads {head} ({len(g)})", (fewer, more, eq, unres)))
        dir_rows.append(dict(
            scope=scope, tail=str(tail), head=str(head), total=len(g),
            fewer=fewer, more=more, same=eq, unresolved=unres,
            net_pct=100.0 * (fewer - more) / max(1, len(g)),
            mean_lower_pp=100.0 * float(lo.mean()),
            mean_upper_pp=100.0 * float(hi.mean()),
        ))
    pd.DataFrame(dir_rows).to_csv(out / "fig2a_factorial_directions.csv", index=False)
    left = np.zeros(len(grouped))
    for i, (label, color) in enumerate(zip(categories, c)):
        w = [100 * x[i] / sum(x) for _, x in grouped]
        a.barh(range(len(grouped)), w, left=left, label=label, color=color)
        left += w
    a.set(xlim=(0, 100), yticks=range(len(grouped)), yticklabels=[x[0] for x in grouped],
          xlabel="Fraction of paired factorial networks (%)", title=f"(a) {_scope_name(scope)}: sign reversal")
    a.invert_yaxis()
    a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -0.32), frameon=False, fontsize=8)
    groups = list(cs.groupby(["family", "component"]))
    values = [[100 * numbers(g[k]).mean() for k in ("lower", "upper")] for _, g in groups]
    labels = [f"{family} · {component} ({len(g)})" for (family, component), g in groups]
    cost_rows = [
        dict(scope=scope, family=family, component=component, count=len(g), lower_pp=val[0], upper_pp=val[1])
        for ((family, component), g), val in zip(groups, values)
    ]
    pd.DataFrame(cost_rows).to_csv(out / "fig2b_cost_decomposition.csv", index=False)
    intervals(b, values, labels, "(b) Structural-screen decomposition",
              "Static − switching (% of n)")
    return save(fig, out, "Fig2_switching_mechanisms", fixture)


def fig3b(table, out, fixture):
    required = {"source", "target", "source_optimal", "status"}
    if table.empty or not required.issubset(table.columns):
        return None
    eligible = truth(table["source_optimal"])
    if not eligible.any():
        return None
    styles = {"success": ("Certifiably transfers", BLUE),
              "configuration_mismatch": ("Certified placement deficit", RED),
              "budget_insufficient": ("Certified budget deficit", "#C39642"),
              "failure_unknown": ("Fails, cause unresolved", "#A07478"),
              "unresolved": ("Transfer unresolved", GRAY)}
    groups, tr_rows = [], []
    for (s, t), cohort in table.groupby(["source", "target"]):
        g = cohort[truth(cohort["source_optimal"])]
        if g.empty:
            continue
        cnt = Counter(r.status if r.status == "success" else
                      getattr(r, "cause", None) if r.status == "failure" and getattr(r, "cause", None) in styles else
                      "failure_unknown" if r.status == "failure" else "unresolved"
                      for r in g.itertuples())
        groups.append((f"{s} → {t} ({len(g)}/{len(cohort)} source-optimal)", cnt))
        tr_rows.append(dict(
            source=s, target=t, planned=len(cohort), source_optimal=len(g),
            success=cnt["success"], configuration_mismatch=cnt["configuration_mismatch"],
            budget_insufficient=cnt["budget_insufficient"], failure_unknown=cnt["failure_unknown"],
            unresolved=cnt["unresolved"],
        ))
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    left = np.zeros(len(groups))
    for code, (label, col) in styles.items():
        w = [100 * c[code] / sum(c.values()) for _, c in groups]
        if any(w):
            ax.barh(range(len(groups)), w, left=left, color=col, label=label)
        left += w
    ax.set(xlim=(0, 100), yticks=range(len(groups)), yticklabels=[x[0] for x in groups],
           xlabel="Share of certified source-optimal sets (%)", title="Transfer of an optimal source set")
    ax.invert_yaxis()
    ax.legend(ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.22), frameon=False)
    pd.DataFrame(tr_rows).to_csv(out / "fig3b_transfer_summary.csv", index=False)
    return save(fig, out, "Fig3b_optimal_source_transfer", fixture)


def fig3c(table, out, fixture):
    required = {
        "source", "target", "source_rank_upper", "n",
        "strict_rescue", "target_rank_lower", "target_rank_upper",
    }
    if table.empty or not required.issubset(table.columns):
        return None
    df = table[(table["source"] != table["target"])
               & numbers(table["source_rank_upper"]).lt(numbers(table["n"]))].copy()
    if df.empty:
        return None
    groups = list(df.groupby(["source", "target"]))
    values, labels, rc_rows = [], [], []
    for (s, t), g in groups:
        full = int(truth(g["strict_rescue"]).sum())
        unresolved = int((numbers(g["target_rank_lower"]).lt(numbers(g["n"]))
                          & numbers(g["target_rank_upper"]).eq(numbers(g["n"]))).sum())
        values.append((100 * full / len(g), 100 * (full + unresolved) / len(g)))
        labels.append(f"{s} → {t} ({full}/{len(g)} certified recovery)")
        rc_rows.append(dict(source=s, target=t, certified_failed_transfer=len(g),
                            certified_rescue=full, alternative_unresolved=unresolved))
    fig, ax = plt.subplots(figsize=(7.8, max(3, 1.5 + .30 * len(groups))), layout="constrained")
    intervals(ax, values, labels, "Same-budget alternative after a certified failure",
              "Certified / possible recovery of the tested alternative (%)")
    ax.set_xlim(-2, 102)
    pd.DataFrame(rc_rows).to_csv(out / "fig3c_recovery_summary.csv", index=False)
    return save(fig, out, "Fig3c_conditional_same_budget_recovery", fixture)


def _empirical_comparison(table):
    """Use one scope throughout. Label legacy joint-versus-frozen reports explicitly."""
    if table.empty:
        return table, "generic_fixed"
    static = table[table["pair"] == "static__original"]
    for scope in ("generic_fixed", "point", "generic"):
        if scope in set(static["scope"]):
            return static[static["scope"] == scope], scope
    raise ValueError("no recognized empirical parameter scope")


def _scope_name(scope):
    return {
        "generic_fixed": "Fixed-length weight families",
        "point": "Observed parameter choices",
        "generic": "Archived joint-versus-frozen families",
    }[scope]


def fig5a(table, out, fixture, episode_summary=None):
    if table.empty and (episode_summary is None or episode_summary.empty):
        return None
    comparison, scope = _empirical_comparison(table)
    df = comparison[truth(comparison["verified"])] if not comparison.empty else comparison
    if not df.empty and df.duplicated(["dataset", "base"]).any():
        raise ValueError("duplicate verified empirical episode")
    if episode_summary is not None and not episode_summary.empty and "dataset" in episode_summary.columns:
        planned_by_ds = episode_summary.groupby("dataset").size().to_dict()
        all_datasets = sorted(set(planned_by_ds.keys()) | (set(df["dataset"].unique()) if not df.empty else set()))
    else:
        obs_src = comparison
        planned_by_ds = obs_src.groupby("dataset").size().to_dict() if not obs_src.empty else {}
        all_datasets = sorted(planned_by_ds.keys())
    if not all_datasets:
        return None
    values, labels, cov5a = [], [], []
    for dataset in all_datasets:
        g = df[df["dataset"] == dataset] if not df.empty else pd.DataFrame()
        pl = max(int(planned_by_ds.get(dataset, 0)), len(g))
        if len(g):
            lo_m, hi_m = [100 * float(numbers(g[k]).mean()) for k in ("lower", "upper")]
            values.append([lo_m, hi_m])
            labels.append(f"{dataset} ({len(g)}/{pl} episodes)")
        else:
            lo_m, hi_m = np.nan, np.nan
        cov5a.append(dict(dataset=dataset, scope=scope, planned=pl,
                          verified=len(g), verified_lower=lo_m, verified_upper=hi_m))
    pd.DataFrame(cov5a).to_csv(out / "fig5a_demand_coverage.csv", index=False)
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(7.3, 3.6), layout="constrained")
    intervals(ax, values, labels, _scope_name(scope) + ": driver demand",
              "Mean static − switching (percentage points of n)")
    return save(fig, out, "Fig5a_empirical_driver_demand", fixture)


def fig5b(table, out, fixture, planned_episodes=None):
    if table.empty:
        return None
    comparison, scope = _empirical_comparison(table)
    if comparison.empty:
        return None
    laws = ("single_tail", "uniform_partition", "single_head")
    if not set(comparison["orientation_law"]).issubset({*laws, "native_roles"}):
        raise ValueError("unexpected orientation law")
    group_cols = ["episode_id"]
    if "orientation_seed" in comparison.columns:
        group_cols.append("orientation_seed")
    if comparison.duplicated(group_cols + ["orientation_law"]).any():
        raise ValueError("duplicate orientation within episode")
    verified = comparison[truth(comparison["verified"])]
    assigned = verified[verified["orientation_law"].isin(laws)]
    by_episode = {}
    complete_groups = 0
    for _, group in assigned.groupby(group_cols):
        if set(group["orientation_law"]) != set(laws):
            continue
        if group["episode_input_sha"].isna().any() or group["episode_input_sha"].nunique() != 1:
            raise ValueError("orientation comparison changed the episode input")
        episode = group["episode_id"].iloc[0]
        by_law = group.set_index("orientation_law")
        by_episode.setdefault(episode, []).append([
            (Fraction(str(by_law.loc[law, "lower"])), Fraction(str(by_law.loc[law, "upper"])))
            for law in laws
        ])
        complete_groups += 1

    def average_intervals(bounds):
        bounds = list(bounds)
        return tuple(sum(v[i] for v in bounds) / len(bounds) for i in range(2))

    if isinstance(planned_episodes, list) and all(
        "planned_orientation_seeds" in record and "native_expected" in record
        for record in planned_episodes
    ):
        planned_groups = sum(len(record["planned_orientation_seeds"]) for record in planned_episodes)
        planned_native = sum(record["native_expected"] for record in planned_episodes)
        independent_planned = len(planned_episodes)
    else:
        # Earlier manifests did not record the planned seed-level denominator.
        planned_groups = planned_native = None
        independent_planned = (len(planned_episodes) if isinstance(planned_episodes, list)
                               else planned_episodes)
    output = []

    def append(label, bounds, planned, complete, episodes, unit, plan_episodes):
        output.append(dict(
            contrast=label, scope=scope, unit=unit,
            planned=planned, complete=complete, complete_episodes=episodes,
            planned_episodes=plan_episodes,
            complete_lower=float(100 * bounds[0]), complete_upper=float(100 * bounds[1]),
        ))

    if by_episode:
        means = [
            average_intervals(average_intervals(draws[i] for draws in seed_records)
                              for seed_records in by_episode.values())
            for i in range(len(laws))
        ]
        labels = ("Single tail", "Uniform partition", "Single head", "Single tail − single head")
        delta = (means[0][0] - means[2][1], means[0][1] - means[2][0])
        for label, value in zip(labels, (*means, delta)):
            append(label, value, planned_groups, complete_groups, len(by_episode),
                   "episode_orientation_seed", independent_planned)
    native = verified[verified["orientation_law"] == "native_roles"]
    if not native.empty:
        native_intervals = []
        for _, group in native.groupby("episode_id"):
            if group["episode_input_sha"].isna().any() or group["episode_input_sha"].nunique() != 1:
                raise ValueError("native comparisons use inconsistent episode inputs")
            lo = max(Fraction(str(x)) for x in group["lower"])
            hi = min(Fraction(str(x)) for x in group["upper"])
            if lo > hi:
                raise ValueError("native repeats give conflicting bounds")
            native_intervals.append((lo, hi))
        append("Native observed", average_intervals(native_intervals), planned_native,
               len(native_intervals), len(native_intervals), "episode", planned_native)
    if not output:
        return None
    pd.DataFrame(output).to_csv(out / "fig5b_orientation_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    intervals(ax, [(row["complete_lower"], row["complete_upper"]) for row in output],
              [row["contrast"] for row in output], _scope_name(scope) + ": matched roles",
              "Static − switching (percentage points of n)")
    return save(fig, out, "Fig5b_empirical_orientation_contrast", fixture)


def driver_ranking(summary, paired, coverage, out, fixture):
    """Draw the point-rank comparison from common and paired case sets."""
    if summary.empty and paired.empty:
        return None
    scores = {
        "thac_forward": "Prefix score",
        "temporal_broadcast_ratio": "Broadcast ratio",
        "net_exposure": "Net exposure",
        "union_hyperdegree": "Static hyperdegree",
        "random": "Random",
        "activation_closeness": "Activation closeness",
        "temporal_closeness": "Temporal closeness",
        "activation_reachability": "Activation reachability",
    }
    names = {
        "SoCal_hyperedges": "SoCal", "Witvliet_hyperedges": "Witvliet",
        "contact-primary-school": "Primary school", "contact-high-school": "High school",
        "congress-bills": "Congress bills", "NDC-classes": "NDC classes",
        "threads-ask-ubuntu": "Ask Ubuntu",
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.17, 3.85), layout="constrained")
    left.set_title("A  Matched driver budgets", loc="left", fontweight="bold", fontsize=9)
    left.set_xlabel("Terminal dimension (% of nodes)", fontsize=8.5)
    if summary.empty:
        left.set_yticks([])
        left.text(.5, .5, "No common replayed cases", transform=left.transAxes, ha="center")
    else:
        rows = summary.set_index("metric")
        labels = []
        for metric in (key for key in scores if key in rows.index):
            row = rows.loc[metric]
            lo, hi = row["mean_rho_lower_pct"], row["mean_rho_upper_pct"]
            color = BLUE if metric == "thac_forward" else "#5A6870"
            left.plot([lo, hi], [len(labels)] * 2, "o" if lo == hi else "|-",
                      color=color, linewidth=2, markersize=4)
            labels.append(f"{scores[metric]} ({row['full_rank_rate_pct']:.1f}%)")
        left.set_yticks(range(len(labels)), labels)
        left.invert_yaxis()
        count = int(summary["verified_cases"].iloc[0])
        left.set_xlabel(f"Terminal dimension (% of nodes)\n{count}/{len(coverage)} common cases", fontsize=8.5)

    right.set_title("B  Paired differences", loc="left", fontweight="bold", fontsize=9)
    right.set_xlabel("Prefix score − static hyperdegree\n(percentage points)", fontsize=8.5)
    rows = ({row.group: row for row in paired.itertuples()
             if row.level == "dataset" and row.baseline == "union_hyperdegree"}
            if not paired.empty else {})
    right.axvline(0, color="#89969C", linewidth=.8, linestyle="--")
    labels = []
    for group, entries in coverage.groupby("dataset_group", sort=False):
        label = names.get(group, group.replace("DFA_hyperedges_", "DFA "))
        if entries["native_direction"].astype(bool).all():
            label += " †"
        row = rows.get(group)
        count = row.paired_cases if row is not None else 0
        ypos = len(labels)
        labels.append(f"{label} ({count}/{len(entries)})")
        if count:
            lo, hi = row.gain_lower_pp, row.gain_upper_pp
            color = BLUE if lo > 0 else RED if hi < 0 else "#5A6870"
            right.plot([lo, hi], [ypos, ypos], "o" if lo == hi else "|-", color=color, linewidth=1.6)
    right.set_yticks(range(len(labels)), labels)
    right.set_ylim(len(labels) - .5, -.5)
    for axis in (left, right):
        axis.tick_params(labelsize=8)
        axis.grid(axis="x", linewidth=.5, alpha=.35)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    return save(fig, out, "driver_ranking", fixture)
