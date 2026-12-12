"""Regression and verification tests for v40 PNAS scientific & engineering upgrades."""
import json
from pathlib import Path
import tempfile
import unittest

from e16.model import Budget, validate, with_drivers
from e16.oracles import static_linear_family
from e16.structural import exact_static_linear_structural_minimum
from e16.data import read_directed_events, build_native_directed_case
from e16.v37_search import feedback_cycles
from paper_suite.order_features import realized_topology
from paper_suite.driver_structure_stats import (
    association,
    empirical_p_greater,
    summarize,
)


def _static_linear_case(n, edges, drivers=None):
    snap = [
        {"tail": [u], "head": [v], "gain": "1", "parameter": f"a_{u}_{v}", "free": True}
        for u, v in edges
    ]
    return validate(dict(n=n, snapshots=[snap], durations=["1"], drivers=drivers or []))


class TestV40PnasUpgrades(unittest.TestCase):
    # ------------------------------------------------------------------
    # Upgrade 1: Direct permutation null test for Top-K enrichment lift
    # ------------------------------------------------------------------
    def test_top_lift_permutation_p_and_q_values(self):
        # Construct 2 episodes with 12 nodes each where feat_good strongly predicts drivers.
        records = []
        ids = [f"v{v}" for v in range(12)]
        degrees = [2] * 12
        targets = [1 if v < 3 else 0 for v in range(12)]
        for ep_idx in range(2):
            feat_good = [float(12 - v) + 0.01 * ep_idx for v in range(12)]
            feat_null = [float(v % 4) for v in range(12)]
            for fname, fvals in (("feat_good", feat_good), ("feat_null", feat_null)):
                row, nulls = association(
                    fvals,
                    targets,
                    degrees,
                    ids,
                    binary=True,
                    draws=200,
                    seed=42 + ep_idx,
                )
                row.update(
                    dataset="synthetic_ds",
                    target="driver",
                    universe="all",
                    feature=fname,
                )
                records.append((row, nulls))
        rows = summarize(records, {"synthetic_ds": 2})
        by_key = {(r["dataset"], r["feature"]): r for r in rows}
        good = by_key[("synthetic_ds", "feat_good")]
        null = by_key[("synthetic_ds", "feat_null")]
        pooled_good = by_key[("ALL_DATASETS", "feat_good")]
        for rec in (good, pooled_good):
            self.assertIn("top_lift_p", rec)
            self.assertIn("top_lift_q", rec)
            self.assertGreater(rec["top_lift"], 2.5)
            self.assertIsNotNone(rec["top_lift_p"])
            self.assertLess(rec["top_lift_p"], 0.05)
            self.assertIsNotNone(rec["top_lift_q"])
            self.assertLess(rec["top_lift_q"], 0.05)
        self.assertIsNotNone(null["top_lift_p"])
        self.assertGreater(null["top_lift_p"], 0.2)

        # Direct boundary test for empirical_p_greater
        self.assertAlmostEqual(empirical_p_greater(1.0, [0.0, 0.2, 0.5]), 1.0 / 4.0)
        self.assertAlmostEqual(empirical_p_greater(0.0, [0.0, 0.2, 0.5]), 1.0)

    # ------------------------------------------------------------------
    # Upgrade 2: Exact polynomial-time static linear structural minimum
    # ------------------------------------------------------------------
    def test_exact_static_linear_structural_minimum_matches_kalman_oracle(self):
        cases = [
            # Directed path 0 -> 1 -> 2 -> 3: min = 1, driver = [0]
            (4, [(0, 1), (1, 2), (2, 3)], 1, [0]),
            # Out-star 0 -> 1, 0 -> 2, 0 -> 3: dilation requires 3 drivers
            (4, [(0, 1), (0, 2), (0, 3)], 3, None),
            # Isolated 3-cycle 0 -> 1 -> 2 -> 0: matched_count=3, source SCC needs 1 driver
            (3, [(0, 1), (1, 2), (2, 0)], 1, None),
            # Cycle 0 <-> 1 with outgoing stem 1 -> 2: Pequito-Kar-Aguiar rerouting gives 1 driver [0]
            (3, [(0, 1), (1, 0), (1, 2)], 1, [0]),
            # Two disjoint 2-cycles 0 <-> 1 and 2 <-> 3: min = 2
            (4, [(0, 1), (1, 0), (2, 3), (3, 2)], 2, None),
        ]
        for n, edges, expected_min, expected_drivers in cases:
            c = _static_linear_case(n, edges)
            res = exact_static_linear_structural_minimum(c, Budget())
            self.assertIsNotNone(res)
            self.assertEqual(res["minimum"], expected_min, msg=f"Failed on edges={edges}")
            if expected_drivers is not None:
                self.assertEqual(res["drivers"], expected_drivers)
            # Independently verify full generic Kalman rank with returned drivers
            rk = static_linear_family(with_drivers(c, res["drivers"]), Budget())["generic_rank"]
            self.assertEqual(rk, n, msg=f"Returned drivers not full rank on edges={edges}")
            # Verify no strictly smaller subset achieves full rank
            if expected_min > 1:
                for drop in res["drivers"]:
                    smaller = [d for d in res["drivers"] if d != drop]
                    rk_small = static_linear_family(with_drivers(c, smaller), Budget())["generic_rank"]
                    self.assertLess(rk_small, n)

    def test_exact_static_linear_returns_none_for_switching_or_higher_order(self):
        # Switching (L=2)
        c_sw = validate(dict(
            n=2,
            snapshots=[
                [{"tail": [0], "head": [1], "gain": "1", "parameter": "a", "free": True}],
                [{"tail": [1], "head": [0], "gain": "1", "parameter": "b", "free": True}],
            ],
            durations=["1", "1"],
            drivers=[0],
        ))
        self.assertIsNone(exact_static_linear_structural_minimum(c_sw))
        # Higher-order (|T_e|=2)
        c_ho = validate(dict(
            n=3,
            snapshots=[
                [{"tail": [0, 1], "head": [2], "gain": "1", "parameter": "a", "free": True}]
            ],
            durations=["1"],
            drivers=[0, 1],
        ))
        self.assertIsNone(exact_static_linear_structural_minimum(c_ho))

    # ------------------------------------------------------------------
    # Upgrade 3: Native directed temporal hypergraph ingestion
    # ------------------------------------------------------------------
    def test_native_directed_temporal_hypergraph_ingestion(self):
        records = [
            {"tail": ["A", "B"], "head": ["C"], "time": 10.0, "weight": 1},
            {"tail": ["C"], "head": ["D", "E"], "time": 20.0, "weight": 2},
            {"tail": ["D"], "head": ["A"], "time": 35.0, "weight": 1},
            {"tail": ["B", "E"], "head": ["C"], "time": 50.0, "weight": 1},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native_directed.jsonl"
            path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            events, sorted_nodes, prov = read_directed_events(path)
            self.assertEqual(len(events), 4)
            self.assertEqual(sorted_nodes, ["A", "B", "C", "D", "E"])
            self.assertEqual(len(prov["sha256"]), 64)

            case = build_native_directed_case(
                events=events,
                nodes=sorted_nodes,
                windows=2,
                name="native_test",
                provenance=prov,
            )
            validate(case)
            self.assertEqual(case["n"], 5)
            self.assertEqual(len(case["snapshots"]), 2)
            self.assertEqual(case["metadata"]["orientation_law"], "native_observed")
            self.assertTrue(case["metadata"]["orientation_is_observed"])
            # First event A,B -> C must be preserved verbatim as tail=[0,1], head=[2]
            all_edges = [e for snap in case["snapshots"] for e in snap]
            self.assertTrue(
                any(e["tail"] == [0, 1] and e["head"] == [2] for e in all_edges)
            )
            self.assertTrue(
                any(e["tail"] == [2] and e["head"] == [3, 4] for e in all_edges)
            )

    # ------------------------------------------------------------------
    # Upgrade 4: PNAS figure & notation cleanliness audit
    # ------------------------------------------------------------------
    def test_pnas_figure_and_notation_cleanliness(self):
        root = Path(__file__).resolve().parent.parent
        fig_py = (root / "tools" / "make_ieee_figures.py").read_text(encoding="utf-8")
        fig7_py = (root / "paper_suite" / "fig7_node_selection.py").read_text(encoding="utf-8")

        # No legacy $U= unresolved notation or lowercase (a)/(b)/(c) panel labels
        self.assertNotIn("$U=", fig_py)
        self.assertNotIn("Top-k", fig_py)
        self.assertNotIn("Top-k", fig7_py)
        self.assertIn("N_{{\\\\mathrm{{unres}}}}", fig_py)
        self.assertNotIn('title="(a)', fig_py)
        self.assertNotIn('title="(b)', fig_py)
        self.assertNotIn('title="(c)', fig_py)
        self.assertIn(r"\rho_{\theta,\tau}(D)/n", fig_py)
        self.assertIn("hatch", fig_py)
        self.assertIn("top_lift_p", fig7_py)
        self.assertIn("top_lift_q", fig7_py)

    # ------------------------------------------------------------------
    # Upgrade 5: Zero networkx runtime dependency in pure-Python graph routines
    # ------------------------------------------------------------------
    def test_no_networkx_imports_and_pure_python_graph_routines(self):
        root = Path(__file__).resolve().parent.parent
        for rel in ("e16/v37_search.py", "paper_suite/order_features.py"):
            src = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("import networkx", src)
            self.assertNotIn("from networkx", src)

        # Cyclic 3-node case: 0 -> 1 -> 2 -> 0
        c_cyc = _static_linear_case(3, [(0, 1), (1, 2), (2, 0)], drivers=[0])
        fc_cyc = feedback_cycles(c_cyc, [], Budget())
        self.assertGreater(fc_cyc, 0)
        topo_cyc = realized_topology(c_cyc)
        self.assertEqual(topo_cyc["topology"], "cyclic")
        self.assertGreater(topo_cyc["cyclic_windows"], 0)

        # Acyclic 3-node case: 0 -> 1 -> 2
        c_dag = _static_linear_case(3, [(0, 1), (1, 2)], drivers=[0])
        fc_dag = feedback_cycles(c_dag, [0], Budget())
        self.assertEqual(fc_dag, 0)
        topo_dag = realized_topology(c_dag)
        self.assertEqual(topo_dag["topology"], "acyclic")
        self.assertEqual(topo_dag["cyclic_windows"], 0)


if __name__ == "__main__":
    unittest.main()
