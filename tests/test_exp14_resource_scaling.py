import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp14_resource_scaling import (
    FIGURE_NAMES,
    FINAL_FIELDS,
    RAW_FIELDS,
    SUMMARY_FIELDS,
    run_exp14,
)


class Exp14ResourceScalingTests(unittest.TestCase):
    def test_exp14_writes_resource_scaling_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp14_resource_scaling_raw.csv"
            summary_path = temp_path / "exp14_resource_scaling_summary.csv"
            final_path = temp_path / "exp14_resource_scaling_final.csv"
            figure_dir = temp_path / "figures"

            run_exp14(
                runs=1,
                population_size=8,
                generations=2,
                task_count=6,
                seed=37,
                server_nums=[2, 3, 4, 5, 6],
                boundary_samples=3,
                raw_path=raw_path,
                summary_path=summary_path,
                final_path=final_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(raw_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertTrue(final_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with raw_path.open(newline="", encoding="utf-8-sig") as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertTrue(raw_rows)
            self.assertEqual(set(raw_rows[0]), set(RAW_FIELDS))
            for row in raw_rows:
                self.assertGreaterEqual(float(row["HV"]), 0.0)
                self.assertGreaterEqual(float(row["IGD"]), 0.0)
                self.assertGreaterEqual(float(row["qos_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_rate"]), 1.0)
                self.assertGreaterEqual(float(row["boundary_CVR"]), 0.0)
                self.assertLessEqual(float(row["boundary_CVR"]), 1.0)
                self.assertGreaterEqual(float(row["robust_feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["robust_feasible_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["edge_ratio"]), 0.0)
                self.assertLessEqual(float(row["edge_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["local_ratio"]), 0.0)
                self.assertLessEqual(float(row["local_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["online_time_s"]), 0.0)
                self.assertGreaterEqual(float(row["physical_eval_count"]), 0.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))

            with final_path.open(newline="", encoding="utf-8-sig") as handle:
                final_rows = list(csv.DictReader(handle))
            self.assertTrue(final_rows)
            self.assertEqual(set(final_rows[0]), set(FINAL_FIELDS))
            self.assertGreaterEqual(len({row["server_num"] for row in final_rows}), 5)


if __name__ == "__main__":
    unittest.main()
