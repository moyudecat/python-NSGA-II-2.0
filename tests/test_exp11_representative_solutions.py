import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp11_representative_solutions import (
    DETAIL_FIELDS,
    FIGURE_NAMES,
    REPRESENTATIVE_FIELDS,
    SOLUTION_TYPES,
    SUMMARY_FIELDS,
    run_exp11,
)


class Exp11RepresentativeSolutionsTests(unittest.TestCase):
    def test_exp11_writes_representative_solution_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            representative_path = temp_path / "exp11_representative_solutions.csv"
            detail_path = temp_path / "exp11_solution_task_detail.csv"
            summary_path = temp_path / "exp11_solution_summary.csv"
            figure_dir = temp_path / "figures"

            run_exp11(
                pareto_path=temp_path / "missing_pareto.csv",
                task_count=4,
                seed=77,
                representative_path=representative_path,
                detail_path=detail_path,
                summary_path=summary_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(representative_path.exists())
            self.assertTrue(detail_path.exists())
            self.assertTrue(summary_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with representative_path.open(newline="", encoding="utf-8-sig") as handle:
                representative_rows = list(csv.DictReader(handle))
            self.assertEqual(set(representative_rows[0]), set(REPRESENTATIVE_FIELDS))
            self.assertEqual({row["solution_type"] for row in representative_rows}, set(SOLUTION_TYPES))
            for row in representative_rows:
                self.assertGreater(float(row["total_delay_s"]), 0.0)
                self.assertGreater(float(row["total_energy_j"]), 0.0)
                self.assertGreaterEqual(float(row["total_qos_violation_s"]), 0.0)
                self.assertGreaterEqual(float(row["qos_satisfaction_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_satisfaction_rate"]), 1.0)
                ratio_sum = float(row["local_ratio"]) + float(row["edge_ratio"])
                self.assertAlmostEqual(ratio_sum, 1.0)

            with detail_path.open(newline="", encoding="utf-8-sig") as handle:
                detail_rows = list(csv.DictReader(handle))
            self.assertTrue(detail_rows)
            self.assertEqual(set(detail_rows[0]), set(DETAIL_FIELDS))

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))


if __name__ == "__main__":
    unittest.main()
