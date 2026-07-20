import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp7_cvr_deterministic_counterexample import (
    DIAGNOSTIC_FIELDS,
    METHODS,
    SUMMARY_FIELDS,
    run_exp7_cvr,
)


class Exp7CvrDeterministicCounterexampleTests(unittest.TestCase):
    def test_exp7_cvr_outputs_exist_and_rates_are_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            summary_path = temp_path / "cvr_summary.csv"
            diagnostic_path = temp_path / "solution_diagnostics.csv"
            figure_dir = temp_path / "figures"

            run_exp7_cvr(
                task_count=4,
                seed=71,
                test_samples=20,
                pareto_path=temp_path / "missing_pareto.csv",
                summary_path=summary_path,
                diagnostic_path=diagnostic_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(summary_path.exists())
            self.assertTrue(diagnostic_path.exists())
            self.assertTrue((figure_dir / "exp7_cvr_random.png").exists())
            self.assertTrue((figure_dir / "exp7_cvr_boundary.png").exists())

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(set(rows[0]), set(SUMMARY_FIELDS))
            self.assertEqual({row["method"] for row in rows}, set(METHODS))
            for row in rows:
                cvr = float(row["CVR"])
                self.assertGreaterEqual(cvr, 0.0)
                self.assertLessEqual(cvr, 1.0)
                if row["method"] == "Det-NSGA-II":
                    self.assertEqual(row["method_note"], "nominal-center deterministic baseline")
                if row["method"] == "SA-BLEA":
                    self.assertEqual(row["method_note"], "validation-selected robust baseline")

            with diagnostic_path.open(newline="", encoding="utf-8-sig") as handle:
                diagnostic_rows = list(csv.DictReader(handle))
            self.assertEqual(set(diagnostic_rows[0]), set(DIAGNOSTIC_FIELDS))
            self.assertEqual({row["method"] for row in diagnostic_rows}, set(METHODS))
            self.assertIn("scenario_name", diagnostic_rows[0])
            comparison = {}
            for row in diagnostic_rows:
                self.assertNotEqual(row["scenario_name"], "")
                if row["method"] == "Det-NSGA-II":
                    self.assertEqual(row["method_note"], "nominal-center deterministic baseline")
                if row["method"] == "SA-BLEA":
                    self.assertEqual(row["method_note"], "validation-selected robust baseline")
                    self.assertNotEqual(row["validation_random_CVR"], "")
                    self.assertNotEqual(row["validation_boundary_CVR"], "")
                    self.assertNotEqual(row["validation_avg_qos_violation_boundary"], "")
                    self.assertNotEqual(row["robustness_score"], "")
                    self.assertGreaterEqual(float(row["robustness_score"]), 0.0)
                local_ratio = float(row["local_ratio"])
                edge_ratio = float(row["edge_ratio"])
                cloud_ratio = float(row["cloud_ratio"])
                self.assertAlmostEqual(local_ratio + edge_ratio + cloud_ratio, 1.0)
                self.assertGreaterEqual(local_ratio, 0.0)
                self.assertGreaterEqual(edge_ratio, 0.0)
                self.assertGreaterEqual(cloud_ratio, 0.0)
                self.assertGreater(float(row["nominal_total_delay"]), 0.0)
                self.assertGreater(float(row["nominal_total_energy"]), 0.0)
                self.assertGreaterEqual(float(row["random_CVR"]), 0.0)
                self.assertLessEqual(float(row["random_CVR"]), 1.0)
                self.assertGreaterEqual(float(row["boundary_CVR"]), 0.0)
                self.assertLessEqual(float(row["boundary_CVR"]), 1.0)
                if row["method"] in {"Det-NSGA-II", "SA-BLEA"}:
                    comparison[row["method"]] = (row["random_CVR"], row["boundary_CVR"])
            print(f"Exp-7 CVR comparison: {comparison}")


if __name__ == "__main__":
    unittest.main()
