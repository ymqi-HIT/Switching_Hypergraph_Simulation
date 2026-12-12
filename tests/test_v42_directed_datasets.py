"""Unit tests for v43_PNAS natively directed real-world datasets, DFA per-condition L=3 split,
fig5b native_roles + multi-seed support, and Fig. 7 temporal_closeness comparator."""
from __future__ import annotations

import csv
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

import pandas as pd

from e16.data import (
    DATASETS,
    DFA_CONDITION_DATASETS,
    DIRECTED_DATASETS,
    UNDIRECTED_DATASETS,
    build,
    canonical_dataset_name,
    is_native_directed_dataset,
    read_events,
)
from e16.empirical_design import validate_p3
from e16.model import Budget, read_json
from e16.v30_solver import minimum
from e16.v30_verify import min_replay
from e16.v33_feedback import cycle_augmentation
from paper_suite.episode_master import build_disjoint_episode_blocks, cap_events_by_snapshot
from paper_suite.fig7_node_selection import COMPARATORS
from paper_suite.paper_panels import fig5b


ROOT = Path(__file__).resolve().parents[1]
CFG = read_json(ROOT / "configs" / "v37_formal.json")


class TestV42DirectedDatasets(unittest.TestCase):
    def test_dataset_registry_all_13_and_validate_p3(self):
        self.assertEqual(len(UNDIRECTED_DATASETS), 7)
        self.assertEqual(len(DFA_CONDITION_DATASETS), 4)
        self.assertEqual(len(DIRECTED_DATASETS), 6)
        self.assertEqual(len(DATASETS), 13)
        for name in DIRECTED_DATASETS:
            self.assertTrue(is_native_directed_dataset(name))
        for name in UNDIRECTED_DATASETS:
            self.assertFalse(is_native_directed_dataset(name))
        self.assertEqual(canonical_dataset_name("Witvliet_hyperedges.txt"), "Witvliet_hyperedges")
        self.assertEqual(canonical_dataset_name("SoCal_hyperedges.txt"), "SoCal_hyperedges")
        self.assertEqual(canonical_dataset_name("DFA_hyperedges.csv"), "DFA_hyperedges")
        validate_p3(CFG["empirical"], DATASETS, 4)

    def test_witvliet_parser_autapse_and_equal_age_specimens(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "Witvliet_hyperedges.txt"
            p.write_text(
                "tail_nodes : head_nodes\tage_hours\tspecimen\tmultiplicity\n"
                '["ADAL"] : ["AIBR","RIML"]\t0\tDataset1\t2\n'
                '["AIBR"] : ["RIML"]\t5\tDataset2\t1\n'
                '["RIML"] : ["ADAL","AIBR"]\t50\tDataset7\t3\n'
                '["ADAL"] : ["ADAL","AIBR"]\t50\tDataset8\t4\n',
                encoding="utf-8",
            )
            events, nodes, source = read_events(td, "Witvliet_hyperedges")
            self.assertEqual(len(events), 4)
            self.assertEqual(len(nodes), 3)
            self.assertTrue(source["native_directed"])
            self.assertEqual(source["audit"]["autapse_hyperedges"], 1)
            ts_list = [e["timestamp"] for e in events]
            self.assertEqual(ts_list, ["0", "1", "2", "3"])
            case = build(
                events, nodes, source, "Witvliet_hyperedges", 4, "equal_time",
                0, "native_roles", Q(4), "integrated_occurrence_one", "retain_observations",
            )
            self.assertTrue(case["metadata"]["orientation_is_observed"])
            self.assertEqual([len(s) for s in case["snapshots"]], [1, 1, 1, 1])
            res = minimum(case, CFG, Budget(seconds=5), 0, "generic", lambda _: None)
            self.assertEqual(res["lower"], res["upper"])
            min_replay(case, res, CFG, Budget(seconds=5))

    def test_socal_parser_iso_timestamps_and_exact_durations(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "SoCal_hyperedges.txt"
            p.write_text(
                "tail_nodes : head_nodes\ttimestamp\tsigma\tdevice\n"
                '["bus_1"] : ["bus_2"]\t2023-08-01T00:00:00.000000\t1\tline_1\n'
                '["bus_2"] : ["bus_3"]\t2023-08-01T00:00:10.000000\t2\tline_2\n'
                '["bus_3"] : ["bus_4"]\t2023-08-01T00:00:20.000000\t3\tsw_1\n'
                '["bus_4"] : ["bus_1"]\t2023-08-01T00:00:30.000000\t4\tcb_1\n',
                encoding="utf-8",
            )
            events, nodes, source = read_events(td, "SoCal_hyperedges")
            self.assertEqual(len(events), 4)
            self.assertEqual(len(nodes), 4)
            self.assertEqual([e["timestamp"] for e in events], ["0", "10", "20", "30"])
            self.assertEqual(source["audit"]["unique_sigmas"], 4)
            case = build(
                events, nodes, source, "SoCal_hyperedges", 4, "event_count_physical",
                0, "native_roles", Q(4), "integrated_occurrence_one", "retain_observations",
            )
            self.assertTrue(case["metadata"]["orientation_is_observed"])
            self.assertEqual([len(s) for s in case["snapshots"]], [1, 1, 1, 1])

    def test_dfa_parser_bom_negative_flux_reversal_and_condition_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "DFA_hyperedges.csv"
            p.write_text(
                "\ufefftail_nodes,head_nodes,t_start,t_end,condition,sigma,reaction,inferred_flux\n"
                '"[""A"",""B""]","[""C""]",0.0,0.5,naive,1,R1,0.5\n'
                '"[""C""]","[""D""]",0.5,1.0,naive,2,R2,-0.25\n'
                '"[""D""]","[""A""]",1.0,2.0,naive,3,R3,0.0\n'
                '"[""D""]","[""A""]",1.0,2.0,naive,3,R3b,0.4\n'
                '"[""D""]","[""B""]",0.0,0.5,prime,1,R4,1.25\n'
                '"[""B""]","[""C""]",0.5,1.0,prime,2,R5,0.75\n',
                encoding="utf-8",
            )
            # Per-condition read for DFA_hyperedges_naive must contain ONLY naive (L=3)
            events, nodes, source = read_events(td, "DFA_hyperedges_naive")
            self.assertEqual(len(events), 3)  # R3 skipped (zero flux), prime excluded
            self.assertEqual(source["condition_filter"], "naive")
            self.assertEqual(source["audit"]["negative_flux_reversed"], 1)
            self.assertEqual(source["audit"]["zero_flux_skipped"], 1)
            self.assertEqual({e["condition"] for e in events}, {"naive"})
            self.assertEqual(sorted({e["timestamp"] for e in events}), ["0", "1", "2"])
            labels = {int(k): v for k, v in source["node_labels"].items()}
            r2 = [e for e in events if e["reaction"] == "R2"][0]
            self.assertTrue(r2["flux_reversed"])
            self.assertEqual([labels[i] for i in r2["tail"]], ["D"])
            self.assertEqual([labels[i] for i in r2["head"]], ["C"])
            self.assertEqual(Q(r2["weight"]), Q("0.25"))

    def test_snapshot_episode_blocking_and_stratified_cap(self):
        events = [
            {"id": s * 20 + k + 1, "timestamp": str(s), "nodes": [k % 6, (k + 1) % 6]}
            for s in range(8) for k in range(20)
        ]
        blocks = build_disjoint_episode_blocks(events, [6], 4, {6: 48}, min_windows=4)
        self.assertEqual(len(blocks[6]), 4)
        for blk in blocks[6]:
            self.assertTrue(blk.get("snapshot_block_mode"))
            self.assertGreaterEqual(blk["distinct_timestamps"], 4)
            capped = cap_events_by_snapshot(blk["events"], 16)
            self.assertEqual(len(capped), 16)
            self.assertGreaterEqual(len({e["timestamp"] for e in capped}), 4)

    def test_v33_feedback_pure_python_zero_networkx(self):
        src = (ROOT / "e16" / "v33_feedback.py").read_text(encoding="utf-8")
        self.assertNotIn("import networkx", src)
        self.assertNotIn("from networkx", src)
        case = {
            "n": 3,
            "durations": ["1"],
            "drivers": [],
            "snapshots": [[
                {"tail": [0], "head": [1], "gain": "1", "id": "e0"},
                {"tail": [1], "head": [2], "gain": "1", "id": "e1"},
                {"tail": [2], "head": [0], "gain": "1", "id": "e2"},
            ]],
        }
        aug = cycle_augmentation(case, [], Budget(seconds=5))
        self.assertEqual(len(aug), 1)

    def test_fig5b_accepts_native_roles_and_multi_seed(self):
        rows = []
        for seed in (1, 2):
            for law, lo, hi in (
                ("single_tail", "1/10", "1/10"),
                ("uniform_partition", "0", "0"),
                ("single_head", "-1/10", "-1/10"),
                ("native_roles", "1/20", "1/20"),
            ):
                rows.append(dict(
                    episode_id="ep_Witvliet_n10_q0",
                    episode_input_sha="abc123",
                    orientation_seed=seed,
                    orientation_law=law,
                    pair="static__original",
                    scope="generic",
                    verified=True,
                    lower=lo,
                    upper=hi,
                ))
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            res = fig5b(df, out, fixture=False)
            self.assertIsNotNone(res)
            with (out / "fig5b_orientation_coverage.csv").open() as fh:
                cov = list(csv.DictReader(fh))
            contrasts = [r["contrast"] for r in cov]
            self.assertIn("Native observed", contrasts)
            self.assertIn("Single tail − single head", contrasts)
            # Unknown law must still be rejected
            bad = pd.concat([df, pd.DataFrame([dict(rows[0], orientation_law="bogus_law")])], ignore_index=True)
            with self.assertRaises(ValueError):
                fig5b(bad, out, fixture=False)

    def test_fig7_comparators_include_temporal_closeness(self):
        self.assertIn("temporal_closeness", COMPARATORS)
        self.assertIn("activation_closeness", COMPARATORS)


if __name__ == "__main__":
    unittest.main()
