"""Regression tests for the paths repaired after the v39 audit."""
import copy
from fractions import Fraction as Q
from pathlib import Path
import subprocess
import time
import unittest
from unittest.mock import patch

from e16 import activation_minimum as activation
from e16.design import reorder
from e16.model import Budget, ResourceLimit, dynamic_hash, read_json, validate
from e16.story_networks import make_edge
from e16.v30_metrics import node_features
from e16.v37_search import continue_activation_bounds
from paper_suite.dong_complete import select_complete
from paper_suite.dong_timing_benchmark import run_trial, summarize_timings, time_interval
from paper_suite.order_features import OrderFeatures
from paper_suite.pillar1_extensions import strict_order_flip_4node
from paper_suite.switching_statistics import (
    equal_minimum_status, family_comparison, membership_change, summarize_effects, verified_membership,
)

ROOT = Path(__file__).resolve().parents[1]


def build_case(n, durations, rules):
    snapshots = [[make_edge(tail, head, f"p_{i}_{j}", 1) for j, (tail, head) in enumerate(window)]
                 for i, window in enumerate(rules)]
    return validate(dict(n=n, durations=durations, snapshots=snapshots, drivers=[]))


class ActivationProofTests(unittest.TestCase):
    def test_continue_a_cut_bound_and_replay_exactly(self):
        rules = [([2*i], [2*i+1]) for i in range(4)] + [([2*i+1], [2*i]) for i in range(4)]
        rules += [([2*i, 2*i+2], [2*i+1]) for i in range(3)]
        case = build_case(8, ["1"], [rules])
        component, = activation._components(case, Budget())
        full = component[0]

        real_cut = activation._extract_trap_cut
        attempts = 0

        def stop_after_two(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 3:
                raise ResourceLimit("test operation limit")
            return real_cut(*args, **kwargs)

        with patch.object(activation, "_extract_trap_cut", side_effect=stop_after_two):
            lower, incumbent, cuts = activation._ilp_activation_component(component, full, Budget())
        self.assertEqual((lower, incumbent.bit_count(), len(cuts)), (2, 8, 2))

        row = dict(vertices=list(range(8)), lower=lower, seeds=list(range(8)),
                   ilp_lower=lower, ilp_cuts=[activation._vertices(c) for c in cuts])
        prior = dict(kind="ordered_activation_seed_bounds", case_sha256=dynamic_hash(case),
                     lower=2, upper=8, components=[row])
        resumed = continue_activation_bounds(case, prior, Budget(), 100_000, 4)
        self.assertEqual(resumed["lower"], 4)
        self.assertEqual(resumed["components"][0]["ilp_lower"], 2)
        with patch.object(activation, "_milp_proposal", side_effect=AssertionError("replay may not use SciPy")):
            self.assertEqual(activation.replay_activation_bounds(case, resumed), 4)
            legacy = copy.deepcopy(resumed)
            legacy["components"][0].pop("ilp_lower")
            self.assertEqual(activation.replay_activation_bounds(case, legacy), 4)
            overstated = copy.deepcopy(resumed)
            overstated["components"][0]["ilp_lower"] = 4
            with self.assertRaisesRegex(ValueError, "cut-supported bound"):
                activation.replay_activation_bounds(case, overstated)

    def test_proposals_cannot_overrun_parent_or_inflate_a_proof(self):
        with patch.object(activation.subprocess, "run", side_effect=subprocess.TimeoutExpired("milp", 0.1)) as run:
            self.assertIsNone(activation._milp_proposal(7, 0, [3, 5, 6], Budget(seconds=0.1)))
            self.assertGreater(run.call_args.kwargs["timeout"], 0)
            self.assertLessEqual(run.call_args.kwargs["timeout"], 0.1)
        self.assertTrue(activation._hitting_excludes(0, [3, 5, 6], 1, Budget()))
        self.assertFalse(activation._hitting_excludes(0, [3, 5, 6], 2, Budget()))


class OptimalIdentityTests(unittest.TestCase):
    def test_replayed_strict_flip_at_same_minimum(self):
        cfg = read_json(ROOT / "configs/v37_smoke.json")
        forward = strict_order_flip_4node()
        reverse = reorder(forward, [2, 1, 0])
        evidence_f, m_f, f = verified_membership(forward, cfg, 0, "point", 3, 3, 8)
        evidence_r, m_r, r = verified_membership(reverse, cfg, 0, "point", 3, 3, 8)
        self.assertEqual((m_f, m_r), (1, 1))
        self.assertEqual(equal_minimum_status([m_f, m_r]), "equal_minimum")
        self.assertTrue(membership_change(f[0], r[0])["strict_flip"])
        self.assertEqual(membership_change(f[2], r[2])["change"], "up")
        self.assertEqual(family_comparison(evidence_f, evidence_r, 4)["forward_only_proved"], 1)
        self.assertEqual(family_comparison(evidence_f, evidence_r, 4)["reverse_only_proved"], 1)

    def test_unresolved_minimum_cannot_supply_identity_label(self):
        cfg = read_json(ROOT / "configs/v37_smoke.json")
        case = strict_order_flip_4node()
        _, cardinality, bounds = verified_membership(case, cfg, 0, "point", 1e-9, 1, 3)
        self.assertIsNone(cardinality)
        self.assertEqual(bounds, [[0, 1]] * case["n"])
        rows = [
            dict(network="done", n=4, family="test", pair_status="equal_minimum"),
            dict(network="missing", n=4, family="test", pair_status="minimum_unresolved"),
        ]
        details = {"done": {"delta": (Q(1, 2), Q(1, 2))}, "missing": {}}
        summary, = summarize_effects(rows, details, ["delta"], 2)
        self.assertEqual((summary["planned"], summary["analyzed"]), (2, 1))
        self.assertEqual((summary["possible_pool_lower"], summary["possible_pool_upper"]), ("-1/4", "3/4"))

    def test_physical_time_and_common_references(self):
        case = build_case(4, ["1", "3"], [[([0], [1, 2])], [([2], [3])]])
        f = node_features(case, Budget())[0]
        self.assertEqual(f["union_tail"], 1)
        self.assertEqual(f["tail_center"], "1/8")
        repeat = build_case(4, ["1", "1"], [[([0], [1, 2])], [([0], [1, 2])]])
        for row in OrderFeatures(repeat, 6, 3, permutation_samples=1).node_thac(4):
            self.assertEqual(row["thac_forward"], row["thac_reverse"])


class CommonTimingTests(unittest.TestCase):
    def test_native_full_rank_is_not_terminal_full_rank(self):
        cfg = read_json(ROOT / "configs/v37_smoke.json")
        case = build_case(3, ["1", "1"], [[([1], [2])], [([0], [1])]])
        task = dict(method="dong_origin", b=1, seed=0, score_seed=0)
        trial = run_trial(case, task, cfg, 5, time.monotonic())
        self.assertEqual(trial["native_rank"], 3)
        self.assertEqual(trial["rank_upper"], 2)
        self.assertEqual(trial["status"], "verified_nonfull")
        self.assertEqual(time_interval(trial, 5), (5, 5))
        native = select_complete(case, "dong_origin", Budget(seconds=2), 0, lambda _: None)
        self.assertEqual(native["drivers"], [0])
        exact = select_complete(case, "dong_origin", Budget(seconds=2), 0, lambda _: None, driver_budget=2)
        self.assertEqual(len(exact["drivers"]), 2)

    def test_rank_interval_without_full_proof_is_unresolved(self):
        cfg = read_json(ROOT / "configs/v37_smoke.json")
        case = build_case(3, ["1", "1"], [[([1], [2])], [([0], [1])]])
        task = dict(method="dong_origin", b=1, seed=0, score_seed=0)
        interval = dict(drivers=[0], scope="point", lower=1, upper=3, proofs=[])
        with patch("paper_suite.dong_timing_benchmark.rank_eval", return_value=interval):
            trial = run_trial(case, task, cfg, 5, time.monotonic())
        self.assertEqual(trial["status"], "rank_unresolved")

    def test_not_started_is_not_an_observed_timeout(self):
        task = dict(domain="switching", method="dong_origin", n=8, b=3)
        all_rows = [
            dict(task, status="verified_full", started=True, completion_seconds=2),
            dict(task, status="not_started", started=False),
            dict(task, status="deadline_exceeded", started=True),
        ]
        row, = summarize_timings(all_rows, 10)
        self.assertEqual((row["started"], row["not_started"], row["deadline_exceeded"]), (2, 1, 1))
        self.assertEqual((row["restricted_mean_lower_s"], row["restricted_mean_upper_s"]), (4, 22/3))


if __name__ == "__main__":
    unittest.main()
