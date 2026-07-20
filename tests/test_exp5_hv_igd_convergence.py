import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp5_hv_igd_convergence import (
    FIGURE_NAMES,
    METHODS,
    RAW_FIELDS,
    SUMMARY_FIELDS,
    run_exp5_hv_igd,
)


class Exp5HvIgdConvergenceTests(unittest.TestCase):
    def test_exp5_hv_igd_outputs_exist_and_have_valid_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp5_hv_igd_raw.csv"
            summary_path = temp_path / "exp5_hv_igd_summary.csv"
            figure_dir = temp_path / "figures"

            run_exp5_hv_igd(
                seeds=[0, 1],
                population_size=8,
                generations=2,
                task_count=6,
                boundary_samples=3,
                mc_reference_samples=30,
                raw_path=raw_path,
                summary_path=summary_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(raw_path.exists())
            self.assertTrue(summary_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with raw_path.open(newline="", encoding="utf-8-sig") as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertTrue(raw_rows)
            self.assertEqual(set(raw_rows[0]), set(RAW_FIELDS))
            self.assertEqual({row["method"] for row in raw_rows}, set(METHODS))
            for row in raw_rows:
                self.assertGreaterEqual(float(row["HV"]), 0.0)
                self.assertGreaterEqual(float(row["IGD"]), 0.0)
                self.assertGreater(float(row["best_delay"]), 0.0)
                self.assertGreater(float(row["best_energy"]), 0.0)
                self.assertGreaterEqual(float(row["feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["feasible_ratio"]), 1.0)
                self.assertTrue(row["method_note"])

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertEqual({row["method"] for row in summary_rows}, set(METHODS))
            for row in summary_rows:
                self.assertGreaterEqual(float(row["HV_mean"]), 0.0)
                self.assertGreaterEqual(float(row["IGD_mean"]), 0.0)


if __name__ == "__main__":
    unittest.main()
