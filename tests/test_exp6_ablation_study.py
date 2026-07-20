import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp6_ablation_study import (
    FIGURE_NAMES,
    RAW_FIELDS,
    SUMMARY_FIELDS,
    VARIANTS,
    run_exp6_ablation,
)


class Exp6AblationStudyTests(unittest.TestCase):
    def test_exp6_ablation_outputs_exist_and_have_valid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp6_ablation_raw.csv"
            summary_path = temp_path / "exp6_ablation_summary.csv"
            figure_dir = temp_path / "figures"

            run_exp6_ablation(
                seeds=[0, 1],
                population_size=8,
                generations=2,
                task_count=6,
                boundary_samples=3,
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
            self.assertEqual({row["variant"] for row in raw_rows}, set(VARIANTS))
            for row in raw_rows:
                self.assertGreaterEqual(float(row["HV"]), 0.0)
                self.assertGreaterEqual(float(row["IGD"]), 0.0)
                self.assertGreaterEqual(float(row["CVR"]), 0.0)
                self.assertLessEqual(float(row["CVR"]), 1.0)
                self.assertGreaterEqual(float(row["online_runtime_s"]), 0.0)
                self.assertGreaterEqual(float(row["physical_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["dnn_evaluations"]), 0.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertEqual({row["variant"] for row in summary_rows}, set(VARIANTS))


if __name__ == "__main__":
    unittest.main()
