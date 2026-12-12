"""Generate the current manuscript figure set from frozen run directories."""
import argparse
from pathlib import Path

from e16.data import file_sha
from e16.model import read_json, write_json
from paper_suite import paper_panels as panels
from paper_suite.revision_report import render_revision

EXPECTED = (
    "Fig1a_completed_baselines", "Fig1b_time_to_certified_width",
    "Fig1c_equal_budget_dimension_gain", "Fig2_switching_mechanisms",
    "Fig3a_order_and_placement", "Fig3b_optimal_source_transfer",
    "Fig3c_conditional_same_budget_recovery", "Fig4_degree_matched_switching",
    "Fig4_degree_distribution", "Fig5a_empirical_driver_demand",
    "Fig5b_empirical_orientation_contrast", "Fig5c_empirical_matched_drivers",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, nargs="+", default=[])
    p.add_argument("--v37-report", type=Path)
    p.add_argument("--e2-report", type=Path)
    p.add_argument("--episode-report", type=Path)
    p.add_argument("--orientation-report", type=Path)
    p.add_argument("--topk-report", type=Path, help="Point-scope Top-K rank report")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--descriptor-draws", type=int, default=32)
    p.add_argument("--descriptor-seconds", type=float, default=45)
    p.add_argument("--permutation-samples", type=int, default=0)
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--require-all", action="store_true")
    a = p.parse_args()
    from math import isfinite
    if min(a.descriptor_draws, a.permutation_samples) < 0 or not isfinite(a.descriptor_seconds) or a.descriptor_seconds <= 0:
        p.error("invalid descriptor settings")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("the figure output directory must be empty")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.run:
        render_revision(a.run, a.out, descriptor_draws=a.descriptor_draws,
                        descriptor_seconds=a.descriptor_seconds, permutation_samples=a.permutation_samples)
    sources = {str(r / "plan.json"): file_sha(r / "plan.json") for r in a.run}
    e2_src = a.e2_report or a.v37_report
    if e2_src:
        e2_names = ("anytime", "efficiency", "efficiency_fixed_budget", "efficiency_budget_paired")
        e2_m, e2_x = panels.verified_tables(e2_src, e2_names, a.allow_fixture)
        e2_fix = e2_m.get("fixture_only", False)
        panels.fig1b(e2_x["anytime"], e2_x["efficiency"], a.out, e2_fix)
        panels.fig1c(e2_x["efficiency_budget_paired"], a.out, e2_fix,
                     eff_fixed=e2_x["efficiency_fixed_budget"], eff=e2_x["efficiency"])
        f = e2_src / "manifest.json"
        sources[str(f)] = file_sha(f)
    if a.v37_report:
        names = ("demand", "cost_decomposition", "minimum_transfer", "equal_budget")
        manifest, x = panels.verified_tables(a.v37_report, names, a.allow_fixture)
        fixture = manifest.get("fixture_only", False)
        panels.fig2(x["demand"], x["cost_decomposition"], a.out, fixture)
        panels.fig3b(x["minimum_transfer"], a.out, fixture)
        panels.fig3c(x["equal_budget"], a.out, fixture)
        f = a.v37_report / "manifest.json"
        sources[str(f)] = file_sha(f)
    if a.episode_report:
        ep_tables = ["episode_demand"]
        if (a.episode_report / "episode_summary.csv").is_file():
            ep_tables.append("episode_summary")
        m, x = panels.verified_tables(a.episode_report, ep_tables, a.allow_fixture)
        panels.fig5a(x["episode_demand"], a.out, m.get("fixture_only", False),
                     episode_summary=x.get("episode_summary"))
        f = a.episode_report / "manifest.json"
        sources[str(f)] = file_sha(f)
    if a.orientation_report:
        m, x = panels.verified_tables(a.orientation_report, ["paired_orientation_demand"], a.allow_fixture)
        if m.get("orientation_design") != "common_permutation_fixed_dyads_v2":
            raise ValueError("run the fixed-dyad paired orientation protocol")
        panels.fig5b(x["paired_orientation_demand"], a.out, m.get("fixture_only", False),
                     planned_episodes=m.get("planned_episodes"))
        f = a.orientation_report / "manifest.json"
        sources[str(f)] = file_sha(f)
    if a.topk_report:
        import pandas as pd

        manifest_path = a.topk_report / "topk_accessibility_manifest.json"
        topk = read_json(manifest_path)
        if topk.get("protocol") != "pnas_topk_rank_replay_v2" or topk.get("scope") != "point":
            raise ValueError("the ranking figure requires point-scope replayable rank records")
        fixture = topk.get("fixture_only")
        if fixture is not False and not a.allow_fixture:
            raise ValueError("the ranking figure requires empirical episode provenance or --allow-fixture")
        tables = []
        for name in ("summary", "paired", "coverage"):
            path = a.topk_report / f"topk_accessibility_{name}.csv"
            if file_sha(path) != topk["outputs_sha256"][path.name]:
                raise ValueError(f"ranking table fingerprint mismatch: {path}")
            tables.append(pd.read_csv(path) if path.stat().st_size else pd.DataFrame())
        panels.driver_ranking(*tables, a.out, fixture is not False)
        sources[str(manifest_path)] = file_sha(manifest_path)
    emitted = {x.stem for x in a.out.glob("*.pdf")}
    expected = {*EXPECTED, "driver_ranking"} if a.topk_report else set(EXPECTED)
    missing = sorted(expected - emitted)
    out_files = sorted(
        f for f in a.out.iterdir()
        if f.is_file() and f.name != "figure_manifest.json"
        and f.suffix.lower() in {".pdf", ".csv", ".json"}
    )
    write_json(a.out / "figure_manifest.json", dict(input_sha256=sources,
               outputs={f.name: file_sha(f) for f in out_files}, missing=missing))
    if a.require_all and missing:
        p.exit(2, "Missing eligible evidence for: " + ", ".join(missing) + "\n")


if __name__ == "__main__":
    main()
