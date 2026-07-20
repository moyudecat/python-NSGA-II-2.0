import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp4_solution_evaluation import DETAIL_FIELDS, SUMMARY_FIELDS, run_exp4


class Exp4SolutionEvaluationTests(unittest.TestCase):
    def test_exp4_writes_solution_level_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            detail_path = Path(temp_dir) / "exp4_detail.csv"
            summary_path = Path(temp_dir) / "exp4_summary.csv"

            run_exp4(
                solution_count=6,
                task_count=4,
                seed=23,
                detail_path=detail_path,
                summary_path=summary_path,
            )

            self.assertTrue(detail_path.exists())
            self.assertTrue(summary_path.exists())

            with detail_path.open(newline="", encoding="utf-8-sig") as handle:
                detail_rows = list(csv.DictReader(handle))
            self.assertEqual(len(detail_rows), 24)
            self.assertEqual(set(detail_rows[0]), set(DETAIL_FIELDS))

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 6)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertEqual({int(row["solution_id"]) for row in summary_rows}, set(range(6)))
            for row in summary_rows:
                self.assertGreater(float(row["total_delay_s"]), 0.0)
                self.assertGreater(float(row["total_energy_j"]), 0.0)
                self.assertGreaterEqual(float(row["qos_satisfaction_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_satisfaction_rate"]), 1.0)
                self.assertGreaterEqual(float(row["total_qos_violation_s"]), 0.0)


if __name__ == "__main__":
    unittest.main()
