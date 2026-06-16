import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp3_qos_constraint_validation import DETAIL_FIELDS, SUMMARY_FIELDS, run_exp3


class Exp3QosConstraintValidationTests(unittest.TestCase):
    def test_exp3_writes_qos_constraint_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            detail_path = Path(temp_dir) / "exp3_detail.csv"
            summary_path = Path(temp_dir) / "exp3_summary.csv"

            run_exp3(
                sample_count=5,
                task_count=4,
                seed=17,
                detail_path=detail_path,
                summary_path=summary_path,
            )

            self.assertTrue(detail_path.exists())
            self.assertTrue(summary_path.exists())

            with detail_path.open(newline="", encoding="utf-8-sig") as handle:
                detail_rows = list(csv.DictReader(handle))
            self.assertEqual(len(detail_rows), 20)
            self.assertEqual(set(detail_rows[0]), set(DETAIL_FIELDS))
            for row in detail_rows:
                self.assertGreaterEqual(float(row["qos_violation_s"]), 0.0)
                self.assertGreaterEqual(float(row["qos_violation_ratio"]), 0.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            satisfaction_rate = float(summary_rows[0]["qos_satisfaction_rate"])
            self.assertGreaterEqual(satisfaction_rate, 0.0)
            self.assertLessEqual(satisfaction_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
