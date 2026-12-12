"""Regression tests for paired Fig. 7 selection and local degree-matched contrasts."""
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from paper_suite.fig7_node_selection import COMPARATORS, LOCAL, local_contrast, main


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


class Fig7NodeSelectionTests(unittest.TestCase):
    def test_weighted_delta_and_exact_degree_null(self):
        weights = np.array([1., .5, .5, 0.])
        row, nulls = local_contrast([0., .2, .4, 1.], weights, [1, 1, 2, 2], 19, 3)
        self.assertAlmostEqual(row["top_mean"], .15)
        self.assertAlmostEqual(row["other_mean"], .65)
        self.assertAlmostEqual(row["raw_delta_pp"], -50)
        self.assertAlmostEqual(row["matched_null_delta_pp"], -30)
        self.assertAlmostEqual(row["matched_delta_pp"], -20)
        self.assertEqual(row["movable_nodes"], 4)
        self.assertEqual(len(nulls[1]), 19)
        row, _ = local_contrast([None, .2, .4, 1.], weights, [1, 1, 2, 2], 19, 3)
        self.assertEqual(row["top_observed_mass"], 1)
        self.assertAlmostEqual(row["raw_delta_pp"], -35)

    def test_no_matched_variation_leaves_p_value_blank(self):
        row, nulls = local_contrast([0., .2, .4, 1.], np.array([1., 1., 0., 0.]),
                                    [1, 1, 2, 2], 19, 3)
        self.assertIn("p", row)
        self.assertNotIn("matched_p", row)
        self.assertIsNone(nulls[1])
        self.assertEqual(row["matched_status"], "no_within_stratum_variation")
        row, nulls = local_contrast([.4, .2, .7], np.array([1/3]*3), [1, 1, 1], 19, 3)
        self.assertEqual(row["status"], "constant_selection")
        self.assertEqual(nulls, (None, None))

    def test_directory_and_zip_inputs_distinguish_original_and_paired_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "node_run"
            run.mkdir()
            base = dict(dataset="d", scope="generic", design="episodes", input_kind="synthetic_fixture")
            case = dict(base, key="episode0", n=5, mandatory_count=1, thac_status="complete",
                        thac_top_k=2, thac_budget_source="optional_quartile", thac_draws_completed=32)
            associations = [dict(base, target="thac", universe="optional", feature=f, spearman=.25,
                                 degree_adjusted_effect=.1, degree_q=.02, top_lift=1.2, top_precision=.6,
                                 overlap_cases=1) for f in (*COMPARATORS, *LOCAL)]
            node_rows = []
            for i, (score, x, persistence, turnover) in enumerate([
                ("1", .9, 0., .95), ("1/3", .8, .2, .8), ("2/6", .6, .4, .6),
                ("0", .1, 1., .15), ("", 0., 1., .0),
            ]):
                node_rows.append(dict(base, key="episode0", raw_node_id=i+101, mandatory=i==4,
                                      thac_exact=score, union_tail_degree=1, union_head_degree=1,
                                      activation_closeness=x, temporal_closeness=x, temporal_broadcast_ratio=1+x,
                                      net_exposure=x, union_hyperdegree=2, incident_persistence=persistence,
                                      incident_turnover=turnover))
            tables = {"case_summary": [case], "dataset_associations": associations, "nodes": node_rows}
            for name, rows in tables.items():
                (run / f"{name}.csv").write_text(csv_text(rows), encoding="utf-8")
            archive = root / "summary.zip"
            with ZipFile(archive, "w") as z:
                for name in ("case_summary", "dataset_associations"):
                    z.writestr(f"summary_run/{name}.csv", csv_text(tables[name]))
            out = root / "out"
            args = ["--out", str(out), "--draws", "19", "--tables-only"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([*args, "--match", "directed", "--run", str(run), str(archive)]), 0)
            with (out / "fig7_selection.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            paired = next(r for r in rows if r["run"] == "node_run" and r["feature"] == "activation_closeness")
            fallback = next(r for r in rows if r["run"] == "summary_run" and r["feature"] == "activation_closeness")
            self.assertEqual(paired["panel_source"], "complete_case_paired")
            self.assertEqual(float(paired["paired_top_lift"]), 1.5)
            self.assertEqual(fallback["panel_source"], "saved_run_summary")
            self.assertEqual(float(fallback["panel_top_lift"]), 1.2)
            self.assertEqual(fallback["saved_rank_match"], "undirected")
            with (out / "fig7_local_summary.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(all(r["run"] == "node_run" and r["degree_match"] == "directed" for r in rows))
            self.assertEqual(sum(r["dataset"] == "ALL_DATASETS" for r in rows), 2)
            self.assertIn("matched_q", rows[0])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main([*args, "--require-nodes", "--run", str(archive)])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
