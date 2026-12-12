"""Focused regression tests for v38.1 (v37-kernel-preserving surgical revision)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e16.design import reorder
from paper_suite import paper_panels as panels
from paper_suite.episode_master import build_disjoint_episode_blocks
from paper_suite.matched_transfer_recovery import (
    recover_same_budget_witness,
    summarize_same_denominator,
)
from paper_suite.pillar1_extensions import (
    make_v37_ablation_configs,
    run_minimum_ablations,
    numeric_linear_switching_heuristic_selector,
    strict_order_flip_4node,
    verify_calibration_4node,
)


class V381CleanTests(unittest.TestCase):
    def test_fig2_strict_rejects_non_factorial_and_duplicates(self):
        # 1. Non-factorial-only input MUST raise ValueError (no silent fallback)
        bad_demand = pd.DataFrame([
            {"family": "parameter_sharing", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "1/10", "upper": "2/10"},
        ])
        good_costs = pd.DataFrame([
            {"family": "broadcast", "component": "incidence_cost", "pair": "static__original",
             "scope": "generic", "lower": "1/10", "upper": "1/10"},
        ])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                panels.fig2(bad_demand, good_costs, Path(td), fixture=False)

        # 2. Duplicate factorial rows MUST raise ValueError
        dup_demand = pd.DataFrame([
            {"base": "f1", "family": "factorial", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "1/10", "upper": "2/10"},
            {"base": "f1", "family": "factorial", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "1/10", "upper": "2/10"},
        ])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                panels.fig2(dup_demand, good_costs, Path(td), fixture=False)

        # 3. Valid factorial + mixed extra rows -> strictly filters to factorial & renders IEEE_Fig2
        good_demand = pd.DataFrame([
            {"base": "f1", "family": "factorial", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "1/10", "upper": "2/10"},
            {"base": "f2", "family": "factorial", "pair": "static__original", "scope": "generic",
             "tail": "1", "head": "0", "lower": "-2/10", "upper": "-1/10"},
            {"base": "p1", "family": "parameter_sharing", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "-1/10", "upper": "-1/10"},
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            panels.fig2(good_demand, good_costs, out, fixture=False)
            f2a = pd.read_csv(out / "fig2a_factorial_directions.csv")
            self.assertEqual(int(f2a["total"].sum()), 2)

            sys.path.insert(0, str(ROOT / "tools"))
            import make_ieee_figures as mif
            m_out = {
                "fig2a_factorial_directions.csv": mif.file_sha256(out / "fig2a_factorial_directions.csv"),
                "fig2b_cost_decomposition.csv": mif.file_sha256(out / "fig2b_cost_decomposition.csv"),
            }
            info = mif.render_fig2(out, m_out, {}, out, {})
            self.assertEqual(info["factorial_total_pairs"], 2)
            self.assertTrue((out / "IEEE_Fig2_switching_mechanisms.pdf").is_file())

    def test_calibration_4node_e16_replay_and_real_v37_ablation_keys(self):
        cal = verify_calibration_4node(ROOT / "configs/v37_formal.json")
        self.assertTrue(cal["verified_by_e16_replay"])
        self.assertEqual(cal["union_tail_node0"], 2)
        self.assertEqual(cal["union_tail_node2"], 2)

        c_fwd = strict_order_flip_4node()
        c_rev = reorder(c_fwd, [2, 1, 0])
        self.assertEqual(numeric_linear_switching_heuristic_selector(c_fwd, 1)["drivers"], [0])
        self.assertEqual(numeric_linear_switching_heuristic_selector(c_rev, 1)["drivers"], [2])

        cfg = json.loads((ROOT / "configs/v37_formal.json").read_text(encoding="utf-8"))
        abls = make_v37_ablation_configs(cfg)
        self.assertFalse(abls["ablate_no_neighborhood"]["v37_neighborhood"])
        self.assertFalse(abls["ablate_no_high_order_portfolio"]["v37_portfolio"])
        self.assertIsInstance(abls["ablate_no_high_order_portfolio"]["certificate"]["v32_high_order"], dict)
        self.assertEqual(abls["ablate_no_high_order_portfolio"]["certificate"]["v32_high_order"]["orders"], [])
        # Actually execute all 4 ablation variants through minimum() + min_replay() (proves zero AttributeError)
        abl_rows = run_minimum_ablations(c_fwd, cfg, seed=0, scope="point", search_seconds=10.0, verify_seconds=20.0)
        self.assertEqual(len(abl_rows), 4)
        self.assertTrue(all(r["status"] == "verified" and r["lower"] == 1 and r["upper"] == 1 for r in abl_rows))
        self.assertFalse(abls["ablate_no_activation_resume"]["v37_activation_resume"])

    def test_same_denominator_empty_and_padded_witness_replay(self):
        # Empty failed denominator MUST return None (undefined)
        s0 = summarize_same_denominator([{"outcome": "transfers"}, {"outcome": "transfers"}])
        self.assertIsNone(s0["recovery_of_all_failed_lower_pct"])
        self.assertIsNone(s0["recovery_of_all_failed_upper_pct"])

        # Concrete padded witness replay on 4-node strict flip:
        # Source optimal forward {0} fails on reverse; target feasible {2} recovers at b=1!
        cfg = json.loads((ROOT / "configs/v37_formal.json").read_text(encoding="utf-8"))
        c_rev = reorder(strict_order_flip_4node(), [2, 1, 0])
        rec = recover_same_budget_witness(
            c_rev, [0], target_min_lower=1, cfg=cfg, seed=0,
            target_feasible_drivers=[2], search_seconds=10.0, verify_seconds=20.0,
        )
        self.assertEqual(rec["outcome"], "failed_placement_recoverable")
        self.assertEqual(rec["relocated_drivers"], [2])
        self.assertEqual(rec["witness_source"], "padded_target_feasible_replayed")

    def test_episode_master_strictly_disjoint_and_tied_timestamps(self):
        events = [
            {"id": i, "timestamp": str(i // 3), "nodes": [i % 10, (i + 1) % 10]}
            for i in range(120)
        ]
        by_size = build_disjoint_episode_blocks(events, [20, 30, 50], 4, {20: 12, 30: 12, 50: 12})
        all_ids, ts_sets = [], []
        for n in (20, 30, 50):
            self.assertEqual(len(by_size[n]), 4)
            for blk in by_size[n]:
                all_ids.extend(e["id"] for e in blk["events"])
                if blk["events"]:
                    ts_sets.append(set(e["timestamp"] for e in blk["events"]))
        self.assertEqual(len(all_ids), len(set(all_ids)))
        for i in range(len(ts_sets)):
            for j in range(i + 1, len(ts_sets)):
                self.assertFalse(ts_sets[i] & ts_sets[j])


    def test_v383_fig2_rejects_inverted_intervals(self):
        inv_demand = pd.DataFrame([
            {"base": "f1", "family": "factorial", "pair": "static__original", "scope": "generic",
             "tail": "0", "head": "1", "lower": "1/10", "upper": "-1/10"},
        ])
        good_costs = pd.DataFrame([
            {"family": "broadcast", "component": "incidence_cost", "pair": "static__original",
             "scope": "generic", "lower": "1/10", "upper": "1/10"},
        ])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                panels.fig2(inv_demand, good_costs, Path(td), fixture=False)

    def test_v383_fig1c_censored_timing_and_protocol_guard(self):
        # Test exact censoring: trial 1 hits in 3s, trial 2 non-full-dim in 7s -> (3+32)/2 = 17.5s
        # Trial 1 modified to 41s (>32s cap) -> 0 hits, 32.0s!
        ebp = pd.DataFrame([
            {"base": "b1", "domain": "switching", "method": "deg", "proposed_observed": True, "baseline_observed": True, "lower": "0", "upper": "0"},
            {"base": "b2", "domain": "switching", "method": "deg", "proposed_observed": True, "baseline_observed": True, "lower": "0", "upper": "0"},
        ])
        eff_fixed = pd.DataFrame([
            {"base": "b1", "n": 10, "domain": "switching", "method": "proposed", "b": 3, "lower": 10, "upper": 10, "budget_seconds": 3.0},
            {"base": "b2", "n": 10, "domain": "switching", "method": "proposed", "b": 5, "lower": 8, "upper": 8, "budget_seconds": 7.0},
            {"base": "b1", "n": 10, "domain": "switching", "method": "deg", "b": 3, "lower": 10, "upper": 10, "budget_seconds": 41.0},
            {"base": "b2", "n": 10, "domain": "switching", "method": "deg", "b": 5, "lower": 7, "upper": 7, "budget_seconds": 5.0},
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            panels.fig1c(ebp, out, fixture=False, eff_fixed=eff_fixed, cap_seconds=32.0)
            ct = pd.read_csv(out / "fig1b_common_timing.csv")
            r = ct.iloc[0]
            self.assertEqual(r["timing_protocol"], "per_budget_censored_v1")
            self.assertEqual(int(r["proposed_hits"]), 1)
            self.assertAlmostEqual(float(r["proposed_restricted_seconds"]), 17.5, places=4)
            self.assertEqual(int(r["baseline_hits"]), 0)
            self.assertAlmostEqual(float(r["baseline_restricted_seconds"]), 32.0, places=4)

    def test_v383_fig5_real_plan_denominators_and_zero_verified_dataset(self):
        # 2 planned slots for dsA (1 verified), 2 planned slots for dsB (0 verified)
        ep_sum = pd.DataFrame([
            {"dataset": "dsA", "n": 20, "episode": 0, "status": "built"},
            {"dataset": "dsA", "n": 20, "episode": 1, "status": "core_growth_unsuccessful_48_attempts"},
            {"dataset": "dsB", "n": 20, "episode": 0, "status": "core_growth_unsuccessful_48_attempts"},
            {"dataset": "dsB", "n": 20, "episode": 1, "status": "core_growth_unsuccessful_48_attempts"},
        ])
        ep_dem = pd.DataFrame([
            {"dataset": "dsA", "base": "ep1", "pair": "static__original", "scope": "generic",
             "verified": True, "lower": "1/20", "upper": "2/20"},
        ])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            panels.fig5a(ep_dem, out, fixture=False, episode_summary=ep_sum)
            c5a = pd.read_csv(out / "fig5a_demand_coverage.csv").set_index("dataset")
            self.assertEqual(int(c5a.loc["dsA", "planned"]), 2)
            self.assertEqual(int(c5a.loc["dsA", "verified"]), 1)
            self.assertEqual(int(c5a.loc["dsB", "planned"]), 2)
            self.assertEqual(int(c5a.loc["dsB", "verified"]), 0)

    def test_v383_high_order_ablation_zero_calls_and_focused_config_stripped(self):
        from paper_suite.pillar1_extensions import _scoped_high_order_guard
        import e16.v35_search as v35s
        import e16.v36_search as v36s
        import e16.v37_search as v37s

        cfg = json.loads((ROOT / "configs/v37_formal.json").read_text(encoding="utf-8"))
        abls = make_v37_ablation_configs(cfg)
        no_ho_cfg = abls["ablate_no_high_order_portfolio"]
        with _scoped_high_order_guard(disable_high_order=True) as counter:
            q35 = v35s.focused_config(no_ho_cfg, 3)
            q36 = v36s.focused_config(no_ho_cfg, 6)
            q37 = v37s.neighborhood_config(no_ho_cfg, 3)
            self.assertEqual(q35["certificate"]["v32_high_order"]["orders"], [])
            self.assertEqual(q36["certificate"]["v32_high_order"]["orders"], [])
            self.assertEqual(q37["certificate"]["v32_high_order"]["orders"], [])
            self.assertEqual(counter["high_order_jet_calls"], 0)


if __name__ == "__main__":
    unittest.main()
