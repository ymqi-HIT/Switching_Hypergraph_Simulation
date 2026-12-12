import csv
from fractions import Fraction
import gzip
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from e16.data import build, read_events
from e16.design import make_edge, reorder
from e16.model import validate
from e16.story_networks import average
from e16.structural import exact_static_linear_structural_minimum
from paper_suite.evaluate_topk_accessibility import verify_rank_record


def static_case(pairs):
    edges = [make_edge([tail], [head], f"e_{tail}_{head}") for tail, head in pairs]
    return validate(dict(n=3, durations=["1"], snapshots=[edges]))


def feasible_drivers(pairs, drivers):
    reachable = set(drivers)
    for _ in range(3):
        reachable.update(head for tail, head in pairs if tail in reachable)
    if len(reachable) != 3:
        return False
    by_head = [[tail for tail, head in pairs if head == node] for node in range(3)]
    for node in drivers:
        by_head[node].append(3 + node)
    return any(len(set(tails)) == 3 for tails in product(*by_head))


class TestPnasClosure(unittest.TestCase):
    def test_static_minimum_for_all_three_node_graphs(self):
        nodes = range(3)
        arcs = list(product(nodes, repeat=2))
        for bitmask in range(1 << len(arcs)):
            pairs = [arc for i, arc in enumerate(arcs) if (bitmask >> i) & 1]
            with self.subTest(pairs=pairs):
                result = exact_static_linear_structural_minimum(static_case(pairs))
                truth = next(k for k in range(4) if any(
                    feasible_drivers(pairs, drivers) for drivers in combinations(nodes, k)))
                self.assertEqual(result["minimum"], truth)
                self.assertTrue(feasible_drivers(pairs, result["drivers"]))
        counterexample = static_case([(1, 0), (1, 1), (2, 0), (2, 2)])
        self.assertEqual(exact_static_linear_structural_minimum(counterexample)["drivers"], [1, 2])
        counterexample["snapshots"][0][0]["parameter"] = counterexample["snapshots"][0][1]["parameter"]
        self.assertIsNone(exact_static_linear_structural_minimum(counterexample))

    def test_rank_replay_rejects_top_level_bounds_and_wrong_identity(self):
        case = static_case([])
        context = dict(case=case, drivers=[0], scope="point")
        valid = dict(drivers=[0], scope="point", lower=1, upper=1, proofs=[])
        self.assertTrue(verify_rank_record(valid, 3, **context))
        self.assertFalse(verify_rank_record(dict(valid, lower=2), 3, **context))
        self.assertFalse(verify_rank_record(dict(valid, lower=2, upper=2), 3, **context))
        self.assertFalse(verify_rank_record(dict(valid, drivers=[1]), 3, **context))
        self.assertFalse(verify_rank_record(dict(valid, scope="generic_fixed"), 3, **context))
        self.assertFalse(verify_rank_record(valid, 3, 1))
        changed = static_case([(0, 1)])
        self.assertFalse(verify_rank_record(valid, 3, case=changed, drivers=[0], scope="point"))

    def test_nested_archive_and_fixed_dwell_provenance(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "Switching_Hypergraph_V17" / "dataset"
            data.mkdir(parents=True)
            archive = data / "congress-bills.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name, raw in (
                    ("nverts", b"2\n2\n2\n2\n"), ("times", b"0\n1\n2\n8\n"),
                    ("simplices", b"10\n20\n20\n35\n10\n35\n35\n20\n"),
                ):
                    payload = gzip.compress(raw)
                    member = tarfile.TarInfo(f"nested/congress-bills-{name}.txt.gz")
                    member.size = len(payload)
                    tar.addfile(member, BytesIO(payload))
            events, nodes, source = read_events(root, archive.name)
            case = build(events, nodes, {**source, "dataset": "congress-bills"}, "example", 2,
                         "event_count_physical", 0, "single_tail", Fraction(2),
                         "integrated_occurrence_one", "retain_observations",
                         normalize_occurrence_parameters=True)
        meta = case["metadata"]
        self.assertEqual(meta["model_node_labels"], ["10", "20", "35"])
        self.assertEqual(meta["window_event_ids"], [[1, 2], [3, 4]])
        self.assertEqual(meta["source_family"], "congress-bills")
        self.assertNotEqual(*case["durations"])
        for duration, snapshot in zip(case["durations"], case["snapshots"]):
            for edge in snapshot:
                self.assertEqual(Fraction(edge["gain_factor"]) * Fraction(duration), 1)
        self.assertEqual(reorder(case, [1, 0])["metadata"]["window_event_ids"], [[3, 4], [1, 2]])
        averaged = average(case)
        averaged_ids = [edge["raw_event_id"] for edge in averaged["snapshots"][0]]
        self.assertEqual(averaged["metadata"]["window_event_ids"], [averaged_ids])
        self.assertCountEqual(averaged_ids, [1, 2, 3, 4])

    def test_dfa_flux_selection_is_exact_and_condition_local(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "DFA_hyperedges.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["condition", "tail_nodes", "head_nodes", "inferred_flux",
                                 "sigma", "reaction", "t_start", "t_end"])
                for condition, flux in (("naive", "-1e-400"), ("naive", "0"), ("prime", "-2")):
                    writer.writerow([condition, '["a"]', '["b"]', flux, 0, "r", "0.1", "0.2"])
            events, _, source = read_events(path.parent, "DFA_hyperedges_naive")
        self.assertEqual(len(events), 1)
        self.assertEqual(Fraction(events[0]["weight"]), Fraction(1, 10**400))
        self.assertEqual(events[0]["tail"], [1])
        self.assertEqual(events[0]["t_start"], "1/10")
        self.assertEqual(source["audit"]["negative_flux_reversed"], 1)
        self.assertEqual(source["audit"]["zero_flux_skipped"], 1)



    def test_v30_mechanism_design_and_fig2_prefer_generic_fixed(self):
        import pandas as pd
        from tempfile import TemporaryDirectory
        from e16.v30_design import prepare
        from paper_suite import paper_panels as panels

        with TemporaryDirectory() as folder:
            out = Path(folder)
            from e16.model import read_json
            prepare(Path("configs/v37_smoke.json"), out / "smoke", None, ("E5",), "discovery")
            plan = read_json(out / "smoke" / "plan.json")
            scopes = {t.get("scope") for t in plan["tasks"] if t["kind"] == "minimum"}
            self.assertEqual(scopes, {"point", "generic_fixed", "generic"})

            demand = pd.DataFrame([
                dict(family="factorial", pair="static__original", scope="generic",
                     tail="0", head="1", base="b1", lower=0.1, upper=0.2),
                dict(family="factorial", pair="static__original", scope="generic_fixed",
                     tail="0", head="1", base="b1", lower=0.25, upper=0.25),
            ])
            costs = pd.DataFrame([
                dict(family="factorial", pair="static__original", scope="generic",
                     component="incidence_cost", lower=0.1, upper=0.2),
                dict(family="factorial", pair="static__original", scope="generic_fixed",
                     component="incidence_cost", lower=0.25, upper=0.25),
            ])
            fig_out = out / "figs"
            fig_out.mkdir()
            panels.fig2(demand, costs, fig_out, fixture=True)
            f2a = pd.read_csv(fig_out / "fig2a_factorial_directions.csv")
            f2b = pd.read_csv(fig_out / "fig2b_cost_decomposition.csv")
            self.assertAlmostEqual(float(f2a["mean_lower_pp"].iloc[0]), 25.0)
            self.assertAlmostEqual(float(f2b["lower_pp"].iloc[0]), 25.0)


    def test_group_size_histogram_json_roundtrip_digest_stable(self):
        import tempfile
        from fractions import Fraction as Q
        from e16.data import build
        from e16.model import digest, dynamic_hash, read_json, validate, write_json
        nodes = list(range(12))
        events = [
            {"id": 1, "timestamp": 1, "nodes": [0, 1], "tail": [0], "head": [1]},
            {"id": 2, "timestamp": 2, "nodes": list(range(10)), "tail": [0, 1], "head": list(range(2, 10))},
        ]
        source = {"dataset": "synthetic_10", "source_family": "synthetic_10", "native_directed": True}
        case = build(
            events=events, nodes=set(nodes), source=source, name="rt_test",
            L=2, binning="equal_time", orientation_seed=1, orientation_law="native_roles",
            total_duration=Q(2), exposure="integrated_occurrence_one",
            normalize_occurrence_parameters=True, noninteraction_policy="retain_observations",
            selected_nodes=nodes,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            write_json(path, case)
            reloaded = validate(read_json(path))
            self.assertEqual(dynamic_hash(case), dynamic_hash(reloaded))
            self.assertEqual(digest(case), digest(reloaded))


    def test_fig3b_and_fig3c_skip_cleanly_on_unknown_only_tables(self):
        import pandas as pd
        from paper_suite import paper_panels as panels
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            unknown_transfer = pd.DataFrame([
                dict(base="b1", source="static", target="original", status="unknown"),
            ])
            unknown_equal = pd.DataFrame([
                dict(base="b1", source="static", target="original", status="unknown"),
            ])
            self.assertIsNone(panels.fig3b(unknown_transfer, out, fixture=True))
            self.assertIsNone(panels.fig3c(unknown_equal, out, fixture=True))
            # Also verify fig3b succeeds when all rows are success and no 'cause' column exists
            success_transfer = pd.DataFrame([
                dict(base="b1", source="static", target="original", source_optimal=True, status="success"),
            ])
            self.assertEqual(panels.fig3b(success_transfer, out, fixture=True), "Fig3b_optimal_source_transfer")


if __name__ == "__main__":
    unittest.main()
