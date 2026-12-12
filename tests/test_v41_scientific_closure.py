"""Scientific closure regression tests (v41 PNAS):
1. Complete analytical ground-truth tests for all previously untested structural descriptors
   (incident_persistence, incident_turnover, hyperdegree_sd, higher_order_share, size buckets)
   and explicit contrast between undirected temporal_closeness vs directed activation_closeness.
2. Direct Top-K forward-accessibility certification (breaking Fig. 5B proxy circularity)
   with independent certificate replay.
3. Structural boundary perturbation robustness (x(0)=eps*1 & heterogeneous multi-head weights).
4. Multi-seed orientation sensitivity aggregation.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from e16.design import make_edge
from e16.model import Budget, read_json, validate, write_json
from paper_suite.driver_structure_features import activation_descriptors, node_descriptors
from paper_suite.evaluate_topk_accessibility import (
    evaluate_case_topk,
    main as topk_main,
    summarize_topk_accessibility,
)
from paper_suite.perturbation_robustness import (
    run_heterogeneous_head_sweep,
    run_nonzero_initial_state_sweep,
)
from paper_suite.run_paired_episode_orientations import summarize_orientation_seeds

CONFIG_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "v37_smoke.json"


class TestV41ScientificClosure(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Exact analytical tests for ALL structural descriptors
    # ------------------------------------------------------------------
    def test_incident_persistence_turnover_sd_and_size_buckets(self):
        # 4 nodes, 3 equal-duration windows (weights = 1/3 each):
        # W0: {0,1} (size 2), {0,1,2} (size 3)
        # W1: {0,1} (size 2), {0,1,2,3} (size 4)
        # W2: {0,1} (size 2)
        # For node 0:
        #   distinct undirected supports across windows:
        #     {0,1} in W0, W1, W2 (count=3 > 1)
        #     {0,1,2} in W0 (count=1)
        #     {0,1,2,3} in W1 (count=1)
        #   => incident_persistence = 1/3
        #   consecutive Jaccard distances for node 0:
        #     W0 -> W1: G0={{0,1},{0,1,2}}, G1={{0,1},{0,1,2,3}} => |cap|=1, |cup|=3 => dist = 2/3
        #     W1 -> W2: G1={{0,1},{0,1,2,3}}, G2={{0,1}}         => |cap|=1, |cup|=2 => dist = 1/2
        #   => incident_turnover = (2/3 + 1/2) / 2 = 7/12
        #   hyperdegree per window for node 0: [2, 2, 1], mean = 5/3
        #   variance = ((1/3)^2 + (1/3)^2 + (-2/3)^2)/3 = (6/9)/3 = 2/9 => sd = sqrt(2)/3
        #   size buckets for node 0:
        #     size2: [1, 1, 1] => 1.0
        #     size3: [1, 0, 0] => 1/3
        #     size4plus: [0, 1, 0] => 1/3
        #   higher_order_share = (1/3 + 1/3) / (5/3) = 2/5 = 0.4
        case = validate(
            dict(
                n=4,
                durations=["1", "1", "1"],
                snapshots=[
                    [make_edge([0], [1], "e01a", 1), make_edge([0, 1], [2], "e012", 1)],
                    [make_edge([0], [1], "e01b", 1), make_edge([0, 1], [2, 3], "e0123", 1)],
                    [make_edge([0], [1], "e01c", 1)],
                ],
            )
        )
        rows = node_descriptors(case, closeness=True)
        r0 = rows[0]
        self.assertAlmostEqual(r0["incident_persistence"], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(r0["incident_turnover"], 7.0 / 12.0, places=9)
        self.assertAlmostEqual(r0["temporal_hyperdegree"], 5.0 / 3.0, places=9)
        self.assertAlmostEqual(r0["hyperdegree_sd"], math.sqrt(2.0) / 3.0, places=9)
        self.assertAlmostEqual(r0["hyperdegree_size2"], 1.0, places=9)
        self.assertAlmostEqual(r0["hyperdegree_size3"], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(r0["hyperdegree_size4plus"], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(r0["higher_order_share"], 0.4, places=9)
        # Complete 26/26 descriptor assertions: union_tail_degree, union_head_degree, head_exposure, temporal_broadcast_net
        self.assertEqual(r0["union_tail_degree"], 3)
        self.assertEqual(r0["union_head_degree"], 0)
        self.assertAlmostEqual(r0["head_exposure"], 0.0, places=9)
        self.assertAlmostEqual(rows[1]["head_exposure"], 1.0, places=9)
        self.assertAlmostEqual(r0["temporal_broadcast_net"], r0["temporal_broadcast"] - r0["temporal_receive"], places=9)

    def test_temporal_closeness_differs_from_directed_activation_closeness(self):
        # 3-node multi-tail hyperedge {0, 1} -> {2} in W0:
        # Undirected temporal_closeness treats {0,1,2} as a clique so seed {0} reaches {1,2} in W0 (score=1.0).
        # Directed multi-tail activation_closeness enforces AND-tail {0,1}, so singleton {0} activates NOTHING (score=0.0).
        case = validate(
            dict(
                n=3,
                durations=["1"],
                snapshots=[[make_edge([0, 1], [2], "and_edge", 1)]],
            )
        )
        undir = node_descriptors(case, closeness=True)
        act = activation_descriptors(case, Budget())
        self.assertAlmostEqual(undir[0]["temporal_closeness"], 1.0, places=9)
        self.assertAlmostEqual(act[0]["activation_closeness"], 0.0, places=9)
        self.assertAlmostEqual(act[0]["activation_reachability"], 0.0, places=9)

    # ------------------------------------------------------------------
    # 2. Direct Top-K accessibility certification (breaks proxy circularity)
    # ------------------------------------------------------------------
    def test_direct_topk_accessibility_evaluation_and_replay(self):
        # 6-node switching hypergraph with mandatory source 0 and 5 optional nodes.
        case = validate(
            dict(
                n=6,
                durations=["1", "1"],
                snapshots=[
                    [
                        make_edge([0], [1], "a1", 1),
                        make_edge([1], [2, 3], "a2", 1),
                        make_edge([2], [4], "a3", 1),
                    ],
                    [
                        make_edge([0], [2], "b1", 1),
                        make_edge([3], [5], "b2", 1),
                        make_edge([4], [5], "b3", 1),
                    ],
                ],
                drivers=[],
            )
        )
        cfg = read_json(CONFIG_SMOKE)
        metrics = ("activation_closeness", "temporal_broadcast_ratio", "net_exposure", "union_hyperdegree", "temporal_closeness", "thac_forward", "random")
        rows = evaluate_case_topk(
            case,
            cfg,
            case_id="toy_n6",
            top_k=1,
            metrics=metrics,
            scope="point",
            candidate_seconds=2.0,
            replay_seconds=2.0,
            random_draws=2,
            thac_draws=8,
            seed=123,
        )
        self.assertEqual(len(rows), 8)  # 6 deterministic + 2 random replicates
        for r in rows:
            self.assertEqual(r["verified_replay"], 1)
            self.assertTrue(0 <= r["rho_lower"] <= r["rho_upper"] <= 6)
            self.assertEqual(r["driver_count"], 2)  # mandatory {0} + 1 optional

        summary = summarize_topk_accessibility(rows)
        self.assertEqual(len(summary), 7)
        for s in summary:
            self.assertEqual(s["verified_cases"], 1)
            self.assertIn("gain_vs_union_hyperdegree_lower_pp", s)
            self.assertIn("gain_vs_random_lower_pp", s)

        # CLI smoke check
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            c_file = tmp_path / "toy_n6.json"
            write_json(c_file, case)
            out_dir = tmp_path / "out"
            rc = topk_main(
                [
                    "--cases", str(c_file),
                    "--config", str(CONFIG_SMOKE),
                    "--out", str(out_dir),
                    "--top-k", "1",
                    "--metrics", "activation_closeness", "union_hyperdegree",
                    "--candidate-seconds", "2",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "topk_accessibility_summary.csv").is_file())
            self.assertTrue((out_dir / "topk_accessibility_manifest.json").is_file())

    # ------------------------------------------------------------------
    # 3. Boundary perturbation robustness (x(0)=eps*1 & heterogeneous heads)
    # ------------------------------------------------------------------
    def test_nonzero_initial_state_and_heterogeneous_head_scaling(self):
        eps_rows, eps_meta = run_nonzero_initial_state_sweep()
        self.assertEqual(eps_rows[0]["epsilon"], 0.0)
        self.assertEqual(eps_rows[0]["sigma_min"], 0.0)
        self.assertIsNotNone(eps_meta["scaling_exponent_beta"])
        # Exact quadratic barrier scaling sigma_min ~ eps^2
        self.assertAlmostEqual(eps_meta["scaling_exponent_beta"], 2.0, delta=0.05)

        head_rows, head_meta = run_heterogeneous_head_sweep()
        # Switching is O(1) controllable even at delta = 0
        self.assertGreater(head_meta["switching_delta0_sigma_min"], 1e-5)
        # Static singular at delta = 0 (numerical floor < 1e-14)
        self.assertLess(head_rows[0]["static_sigma_min"], 1e-14)
        # Exact quadratic scaling sigma_min_static ~ delta^2
        self.assertAlmostEqual(head_meta["static_sigma_min_exponent_gamma"], 2.0, delta=0.05)
        # At delta = 0.01, static pays > 1000x energy penalty over equal-weight switching
        d01 = [r for r in head_rows if abs(r["delta"] - 0.01) < 1e-12][0]
        self.assertGreater(d01["energy_penalty_static_over_switching"], 1000.0)

    # ------------------------------------------------------------------
    # 4. Multi-seed orientation sensitivity aggregation
    # ------------------------------------------------------------------
    def test_multi_seed_orientation_summary(self):
        mock_rows = [
            dict(dataset="dsA", orientation_law="single_tail", scope="generic", orientation_seed=1, verified=True, lower=0.10, upper=0.12),
            dict(dataset="dsA", orientation_law="single_tail", scope="generic", orientation_seed=2, verified=True, lower=0.08, upper=0.10),
            dict(dataset="dsA", orientation_law="single_head", scope="generic", orientation_seed=1, verified=True, lower=-0.15, upper=-0.10),
            dict(dataset="dsA", orientation_law="single_head", scope="generic", orientation_seed=2, verified=True, lower=-0.13, upper=-0.09),
        ]
        summary = summarize_orientation_seeds(mock_rows)
        by_key = {(r["dataset"], r["orientation_law"]): r for r in summary}
        st = by_key[("dsA", "single_tail")]
        sh = by_key[("dsA", "single_head")]
        self.assertEqual(st["seeds_verified"], 2)
        self.assertEqual(st["seeds_strictly_fewer"], 2)
        self.assertEqual(st["seeds_strictly_more"], 0)
        self.assertAlmostEqual(st["mean_lower_pct"], 9.0, places=4)
        self.assertGreater(st["std_midpoint_pct"], 0.0)
        self.assertEqual(sh["seeds_strictly_more"], 2)
        self.assertIn(("ALL_DATASETS", "single_tail"), by_key)


if __name__ == "__main__":
    unittest.main()
