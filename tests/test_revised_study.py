import itertools
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import sympy as sp

from e16.algebra import fields
from e16.data import file_sha
from e16.design import make_edge, reorder
from e16.model import Budget, digest, validate, write_json
from e16.v30_metrics import node_features
from e16.oracles import exact_dimension
from e16.story_networks import controlled_case
from e16.v30_baselines import dong_rank, dong_selector
from paper_suite.dong_complete import DongRankAtRest, lie_rank, select_complete
from paper_suite.dong_series import pullback_rank
from paper_suite.order_features import OrderFeatures, realized_topology
from paper_suite.paper_panels import verified_tables
from paper_suite.run_paired_episode_orientations import ORIENTATION_LAWS, matched_roles
from paper_suite.paired_placement import census_comparison, first_census, rank_difference, sign
from paper_suite.revision_design import synthetic_cases
from paper_suite.revision_report import baseline_summary, gather, placement_plot


class RevisedStudy(unittest.TestCase):
    def test_exact_ranks_agree_with_symbolic_recursion(self):
        case = controlled_case(5, 3, "1/2", "1/2", "1/2", "1", 934, "3")
        x, _, fs, t = fields(case, time_dependent=True)
        point = {**{z: 0 for z in x}, t: 1}
        evaluator = DongRankAtRest(case, Budget())
        for k in range(6):
            for d in itertools.combinations(range(5), k):
                expected = [dong_rank(f, x, t, sp.eye(5)[:, d], Budget(), 100000, point) for f in fs]
                self.assertEqual(evaluator.ranks(d), expected)

    def test_probe_cubic_and_more_than_32_adjoints(self):
        cubic = {(3, (0, 1, 2)): 1}
        self.assertEqual(pullback_rank(4, [0, 1, 2], cubic, 4, Budget(), order=2), 3)
        self.assertEqual(pullback_rank(4, [0, 1, 2], cubic, 4, Budget()), 4)
        self.assertEqual(lie_rank(4, [0, 1, 2], cubic, 3, 4, Budget()), 4)
        drift = {(i + 1, (i,)): 1 for i in range(39)}
        self.assertEqual(pullback_rank(40, [0], drift, 40, Budget(), order=32), 33)
        self.assertEqual(pullback_rank(40, [0], drift, 40, Budget()), 40)

    def test_exact_weighted_recursion_against_independent_symbolic_rank(self):
        for seed in (82, 117, 934):
            case = controlled_case(5, 2, "4/5", "3/4", "1/2", "1", seed, "3")
            x, _, fs, t = fields(case, time_dependent=True)
            point = {**{z: 0 for z in x}, t: 1}
            evaluator = DongRankAtRest(case, Budget())
            for d in itertools.combinations(range(5), 2):
                for field, (drift, upper, weights) in zip(fs, evaluator.prepare(d)):
                    value = lie_rank(5, d, drift, 4, upper, Budget(), weights=weights)
                    self.assertEqual(value, dong_rank(field, x, t, sp.eye(5)[:, d], Budget(), 100000, point))

    def test_permutation_centers_and_signed_lag(self):
        case = validate(dict(n=4, drivers=[], durations=["1", "2", "4"], snapshots=[
            [make_edge([0], [1], "a", 1)], [make_edge([1], [2], "b", 1)],
            [make_edge([2], [3], "c", 1)]]))
        rev = reorder(case, [2, 1, 0])
        x, y = (node_features(c, Budget())[1]["lag"] for c in (case, rev))
        self.assertLess(Fraction(x), 0)
        self.assertEqual(Fraction(x), -Fraction(y))
        holder = OrderFeatures(case, 2, 5, 0)
        result = holder.pair([0], 1, 2)
        self.assertEqual(len(holder.orders), 6)
        self.assertTrue(holder.exhaustive)
        a, b = result["forward"], result["reverse"]
        self.assertEqual(Fraction(a["toap"]) - Fraction(b["toap"]),
                         Fraction(a["thac"]) - Fraction(b["thac"]))
        self.assertNotIn("toap", result["static"])
        self.assertEqual(realized_topology(case)["topology"], "acyclic")
        case["snapshots"][0].append(make_edge([1], [0], "d", 1))
        self.assertEqual(realized_topology(case)["cyclic_windows"], 1)

    def test_screening_provenance_and_no_empty_placement_pdf(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            data = out / "table.csv"
            data.write_text("x\n1\n")
            manifest = {"mode": "VERIFIED_ONLY", "fixture_only": True,
                        "output_sha256": {data.name: file_sha(data)}}
            write_json(out / "manifest.json", manifest)
            with self.assertRaises(ValueError):
                verified_tables(out, ["table"])
            self.assertEqual(verified_tables(out, ["table"], True)[1]["table"].iloc[0]["x"], 1)
            data.write_text("x\n2\n")
            with self.assertRaises(ValueError):
                verified_tables(out, ["table"], True)
            self.assertFalse(placement_plot([], out))
            self.assertFalse(list(out.glob("*.pdf")))

    def test_run_receipt_detects_modified_result(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            job = root / "jobs" / "example"
            raw = {"key": "example"}
            plan = {"mode": "baseline", "cohort": "discovery", "protocol": "recheck_v1",
                    "jobs": {"example": digest(raw)}}
            result = {"input_sha": digest(raw), "plan_sha256": digest(plan), "status": "complete"}
            write_json(root / "plan.json", plan)
            write_json(job / "input.json", raw)
            write_json(job / "result.json", dict(result, result_sha256=digest(result)))
            self.assertEqual(len(list(gather(root))), 1)
            changed = dict(result, status="pending", result_sha256=digest(result))
            write_json(job / "result.json", changed)
            with self.assertRaises(ValueError):
                list(gather(root))

    def test_paired_orientation_keeps_dyads_and_nests_larger_roles(self):
        events = [{"id": 4, "nodes": [0, 1]}, {"id": 5, "nodes": [0, 1, 2, 3]}]
        roles = matched_roles(events, 400)
        self.assertEqual(roles["single_tail"]["4"], roles["single_head"]["4"])
        self.assertEqual(roles["single_tail"]["4"], roles["uniform_partition"]["4"])
        tails = [set(roles[law]["5"]["tail"]) for law in ORIENTATION_LAWS]
        self.assertTrue(tails[0] <= tails[1] <= tails[2])

    def test_resume_preserves_distinct_greedy_selection(self):
        case = controlled_case(5, 3, "1/2", "1/2", "1/2", "1", 91, "3")
        method = "dong_snapshot_extension"
        seed = 455
        checkpoints = []
        import copy
        expected = select_complete(case, method, Budget(), seed, lambda z: checkpoints.append(copy.deepcopy(z)))
        actual = select_complete(case, method, Budget(), seed, lambda z: None, resume=checkpoints[2])
        symbolic = dong_selector(case, Budget(), seed, 100000, lambda z: None, "origin", True)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["drivers"], symbolic["drivers"])

    def test_interval_cannot_create_a_win(self):
        self.assertEqual(sign(rank_difference(dict(lower=3, upper=5), dict(lower=4, upper=5))), "unresolved")
        self.assertEqual(sign([0, 0]), "tie")
        self.assertEqual(sign([1, 2]), "v")
        self.assertEqual(sign([-2, -1]), "w")

    def test_equal_minimum_different_placement(self):
        from e16.design import reorder
        cases = synthetic_cases({"seed": 2026113001}, "confirmation", [8], 1)
        case = next(row["case"] for row in cases if row["family"] == "linear_windows")
        def census(model):
            def evaluate(drivers):
                r = exact_dimension(model, drivers, Budget())
                return dict(lower=r, upper=r)
            return first_census(model, evaluate)
        reverse = reorder(case, [3, 2, 1, 0])
        result = census_comparison(census(case), census(reverse), 8)
        self.assertEqual(result["status"], "equal_minimum")
        self.assertEqual(result["b"], 2)
        self.assertEqual(result["shared_proven"], 3)
        self.assertEqual(result["forward_only_proven"], 1)
        self.assertEqual(result["reverse_only_proven"], 0)

    def test_pending_baseline_is_never_scored(self):
        one = dict(cluster="a", n=5, method="dong_origin", complete=False,
                   n_drivers=0, rho_lower=0, rho_upper=0)
        got, = baseline_summary([one])
        self.assertEqual(got["matched"], 0)
        self.assertIsNone(got["driver_pct"])

    def test_independent_connected_cohorts(self):
        from e16.model import dynamic_hash
        from paper_suite.revision_design import connected
        cfg = dict(seed=123)
        a = list(synthetic_cases(cfg, "discovery", [6], 2))
        b = list(synthetic_cases(cfg, "confirmation", [6], 2))
        self.assertTrue(all(connected(x["case"]) for x in a + b))
        self.assertFalse({dynamic_hash(x["case"]) for x in a} &
                         {dynamic_hash(x["case"]) for x in b})


if __name__ == "__main__":
    unittest.main()
