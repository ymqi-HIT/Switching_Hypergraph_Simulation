"""Regression tests for the empirical driver structure command and its statistics."""
from contextlib import redirect_stdout
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from e16.design import make_edge
from e16.model import Budget, ResourceLimit, validate
from paper_suite.driver_structure import main
from paper_suite.driver_structure_features import activation_descriptors, node_descriptors
from paper_suite.driver_structure_stats import association, summarize
from paper_suite.order_features import OrderFeatures

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v37_smoke.json"


def write_archive(data, dataset, events):
    streams = {
        "nverts": (len(group) for _, group in events),
        "simplices": (v for _, group in events for v in group),
        "times": (timestamp for timestamp, _ in events),
    }
    with tarfile.open(data / f"{dataset}.tar.gz", "w:gz") as archive:
        for name, values in streams.items():
            payload = "".join(f"{v}\n" for v in values).encode()
            item = tarfile.TarInfo(f"{dataset}/{dataset}-{name}.txt")
            item.size = len(payload)
            archive.addfile(item, io.BytesIO(payload))


class DriverStructureTests(unittest.TestCase):
    def test_duration_weights_and_strict_paths(self):
        case = validate(dict(n=4, durations=["1", "3"], snapshots=[
            [make_edge([0], [1], "a", 1), make_edge([0], [1], "a_repeat", 1)],
            [make_edge([1], [2], "b", 1)],
        ]))
        nodes = node_descriptors(case, closeness=True)
        self.assertEqual(nodes[0]["union_hyperdegree"], 1)
        self.assertEqual(nodes[0]["temporal_hyperdegree"], .5)
        self.assertEqual(nodes[1]["temporal_hyperdegree"], 1.25)
        self.assertEqual(nodes[1]["tail_head_lag"], -.5)
        self.assertEqual(nodes[0]["active_fraction"], .25)
        self.assertAlmostEqual(nodes[0]["temporal_closeness"], .5)
        self.assertIsNone(nodes[3]["incident_turnover"])
        case["snapshots"].reverse()
        self.assertAlmostEqual(node_descriptors(case, closeness=True)[0]["temporal_closeness"], 1 / 6)
        case["snapshots"] = [sum(case["snapshots"], [])]
        case["durations"] = ["1"]
        self.assertAlmostEqual(node_descriptors(case, closeness=True)[0]["temporal_closeness"], 1 / 3)

    def test_directed_activation_cascades_and_tail_order(self):
        case = validate(dict(n=5, durations=["1", "3"], snapshots=[
            [make_edge([0], [1], "a", 1), make_edge([1], [2], "b", 1),
             make_edge([0, 3], [4], "and", 1)],
            [make_edge([2], [3], "late", 1)],
        ]))
        activation = activation_descriptors(case, Budget())
        self.assertEqual(activation[0], dict(activation_closeness=.5625, activation_reachability=.75))
        self.assertEqual(activation[3]["activation_reachability"], 0)
        reversed_case = dict(case, snapshots=case["snapshots"][::-1], durations=["3", "1"])
        self.assertEqual(activation_descriptors(reversed_case, Budget())[0],
                         dict(activation_closeness=.375, activation_reachability=.5))
        features = node_descriptors(case)
        self.assertEqual(features[0]["single_tail_exposure"], .25)
        self.assertEqual(features[0]["multi_tail_exposure"], .25)
        self.assertEqual(features[0]["union_net_degree"], 2)
        self.assertEqual(features[3]["net_exposure"], -.5)

    def test_broadcast_matches_ordered_dense_product(self):
        snapshots = [[make_edge([0], [1], "first", 1)], [make_edge([1], [2], "second", 1)]]
        case = validate(dict(n=3, durations=["1", "1"], snapshots=snapshots))
        first = np.eye(3)
        second = np.eye(3)
        first[0, 1] = second[1, 2] = .5
        expected = first @ second
        features = node_descriptors(case)
        self.assertEqual([r["temporal_broadcast"] for r in features], list(expected.sum(axis=1)))
        self.assertEqual([r["temporal_receive"] for r in features], list(expected.sum(axis=0)))
        self.assertEqual(features[0]["temporal_broadcast_ratio"], 1.75)
        self.assertEqual(node_descriptors(dict(case, snapshots=snapshots[::-1]))[0]["temporal_broadcast"], 1.5)

    def test_forward_thac_draws_preserve_reference_estimator(self):
        case = validate(dict(n=5, durations=["2", "1"], snapshots=[
            [make_edge([0], [1], "a", 1), make_edge([1, 2], [3], "b", 1)],
            [make_edge([3], [2, 4], "c", 1), make_edge([4], [1], "d", 1)],
        ]))
        reference = OrderFeatures(case, 37, 5, 1).node_thac(7)
        draws = list(OrderFeatures(case, 37, 5, 1).forward_thac_draws(7))
        self.assertEqual(len(draws), 7)
        self.assertNotIn(0, draws[0])
        for row in reference:
            self.assertEqual(sum(draw[row["node"]] for draw in draws) / len(draws),
                             Fraction(row["thac_forward"]))

    def test_equal_budget_ties_and_unsupported_degree_match(self):
        row, _ = association([4, 2, 2, 0, None], [1, 1, 0, 0, 1], [1, 2, 3, 4, 5],
                             [101, 102, 103, 104, 105], binary=True, draws=99, seed=1)
        self.assertEqual(row["observed"], 4)
        self.assertEqual(row["observed_drivers"], 2)
        self.assertEqual(row["top_expected_overlap"], 1.5)
        self.assertEqual(row["top_tie_raw_ids"], [102, 103])
        self.assertEqual(row["top_tie_slots"], 1)
        self.assertAlmostEqual(row["auc"], .875)
        self.assertIsNone(row["degree_p"])
        tied, _ = association([1, 1, 1], [1, 0, 0], [1, 1, 1], [1, 2, 3],
                              binary=True, draws=99, seed=1)
        self.assertEqual(tied["status"], "constant_feature")
        self.assertEqual(tied["top_lift"], 1)

    def test_detectable_signal_with_degree_matching(self):
        xs, labels = list(range(14)), [0] * 7 + [1] * 7
        options = dict(binary=True, draws=999, seed=932)
        row, nulls = association(xs, labels, [2] * 14, xs, **options)
        reverse, _ = association([-x for x in xs], labels, [2] * 14, xs, **options)
        self.assertEqual(row["auc"], 1.0)
        self.assertEqual(reverse["auc"], 0.0)
        self.assertGreater(row["spearman"], .8)
        self.assertLess(row["degree_p"], .01)
        self.assertEqual(row["p"], reverse["p"])
        self.assertAlmostEqual(row["degree_adjusted_effect"], row["spearman"])
        rec = dict(row, dataset="d", target="optimal_witness", universe="optional", feature="x")
        out = summarize([(rec, nulls)], {"d": 2, "missing": 2})
        self.assertEqual(out[1]["planned_cases"], 4)
        self.assertEqual(out[1]["tested_datasets"], 1)
        self.assertEqual(out[1]["degree_q"], row["degree_p"])

    def test_direct_thac_overlap_averages_ties_on_both_rankings(self):
        labels = list(map(Fraction, ["1", "1/3", "1/3", "0"]))
        case, nulls = association([5, 4, 4, 1], labels, [2] * 4, [10, 11, 12, 13],
                                  binary=False, top_k=2, draws=99, seed=5)
        self.assertAlmostEqual(case["spearman"], 1)
        self.assertIsNotNone(case["degree_p"])
        self.assertEqual(case["top_expected_overlap"], 1.5)
        self.assertEqual(case["top_precision"], .75)
        self.assertEqual(case["top_lift"], 1.5)
        self.assertEqual(case["target_top_tie_raw_ids"], [11, 12])
        self.assertEqual(case["target_top_tie_slots"], 1)
        record = dict(case, dataset="a", target="thac", universe="optional", feature="x")
        summary = summarize([(record, nulls)], {"a": 1})
        self.assertEqual(summary[0]["top_precision"], .75)
        sparse, _ = association([5, None, None, 1], labels, [2] * 4, [10, 11, 12, 13],
                                binary=False, top_k=2, draws=99, seed=5)
        self.assertEqual(sparse["overlap_status"], "insufficient_common_nodes")
        self.assertNotIn("top_precision", sparse)

    def test_bh_can_use_dataset_or_joint_families(self):
        conditions = [("a", "x", np.zeros(99)), ("b", "x", np.ones(99)), ("b", "y", np.ones(99))]
        records = [(dict(dataset=dataset, feature=feature, spearman=.5, target="thac", universe="optional"),
                    (null, None)) for dataset, feature, null in conditions]
        counts = {"a": 1, "b": 1}
        self.assertAlmostEqual(summarize(records, counts)[0]["q"], .01)
        self.assertAlmostEqual(summarize(records, counts, bh_scope="joint")[0]["q"], .03)

    def test_full_archive_command_reports_certified_original_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "raw"
            data.mkdir()
            write_archive(data, "email-Enron", [(0, [101, 9001]), (5, [101, 9001])])
            out = root / "out"
            args = ["--data-root", str(data), "--out", str(out), "--design", "full",
                    "--config", str(CONFIG), "--datasets", "email-Enron", "email-Eu",
                    "--orientation", "single_tail", "--family-seconds", "1", "--scope", "generic_fixed",
                    "--permutations", "19"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 2)
                self.assertEqual(main(args), 2)
            with (out / "case_summary.csv").open(newline="") as f:
                good, missing = list(csv.DictReader(f))
            self.assertEqual(good["status"], "optimal_verified")
            self.assertEqual(good["scope"], "generic_fixed")
            self.assertEqual(good["minimum_lower"], good["minimum_upper"])
            self.assertEqual(good["minimum"], "1")
            self.assertIn(json.loads(good["driver_raw_ids"])[0], (101, 9001))
            self.assertEqual(missing["status"], "input_unavailable")
            with (out / "nodes.csv").open(newline="") as f:
                self.assertEqual([row["raw_node_id"] for row in csv.DictReader(f)], ["101", "9001"])

    def test_command_reports_direct_thac_and_keeps_partial_draws_distinct(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            events = [(t, [100 + v, 100 + (v + 1) % 6]) for t in range(12) for v in range(6)]
            write_archive(root, "email-Enron", events)
            args = ["--data-root", str(root), "--design", "full", "--orientation", "event_single_tail",
                    "--config", str(CONFIG), "--datasets", "email-Enron", "--permutations", "19",
                    "--family-seconds", "3"]
            out = root / "complete"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([*args, "--out", str(out)]), 0)
            with (out / "case_summary.csv").open(newline="") as f:
                coverage = next(csv.DictReader(f))
            self.assertEqual(coverage["thac_draws_completed"], "32")
            self.assertEqual(coverage["thac_budget_source"], "verified_optional_minimum")
            with (out / "case_associations.csv").open(newline="") as f:
                rows = [row for row in csv.DictReader(f) if row["target"] == "thac"]
            self.assertTrue(rows)
            self.assertTrue(all(row["universe"] == "optional" and row["feature"] != "thac" for row in rows))
            self.assertTrue(any(row["top_precision"] and row["target_top_tie_raw_ids"] for row in rows))

            def timed_draws(metric, _):
                yield {v: Fraction(v) for v in metric.optional}
                raise ResourceLimit("test cutoff")

            out = root / "partial"
            unresolved = (dict(minimum_status="resource_unresolved", family_status="not_applicable"), None, [])
            with redirect_stdout(io.StringIO()), patch.object(OrderFeatures, "forward_thac_draws", timed_draws), \
                    patch("paper_suite.switching_statistics.verified_membership", return_value=unresolved):
                self.assertEqual(main([*args, "--out", str(out)]), 0)
            with (out / "case_associations.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertIn("thac_partial", {r["target"] for r in rows})
            self.assertNotIn("thac", {r["target"] for r in rows})
            with (out / "case_summary.csv").open(newline="") as f:
                coverage = next(csv.DictReader(f))
            self.assertEqual(coverage["thac_draws_completed"], "1")
            self.assertEqual(coverage["thac_budget_source"], "optional_quartile")
            self.assertEqual(coverage["thac_top_k"], "2")

    def test_no_buildable_cases_returns_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_archive(root, "email-Enron", [(t, [101, 9001]) for t in range(8)])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--data-root", str(root), "--out", str(root / "out"),
                                       "--datasets", "email-Enron", "--episodes", "1"]), 2)


if __name__ == "__main__":
    unittest.main()
