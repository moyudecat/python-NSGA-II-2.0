import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp2_mec_physical_evaluation import DETAIL_FIELDS, SUMMARY_FIELDS, run_exp2


class Exp2MecPhysicalEvaluationTests(unittest.TestCase):
    def test_exp2_writes_complete_mec_csv_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            details_path = Path(temp_dir) / "exp2_details.csv"
            summary_path = Path(temp_dir) / "exp2_summary.csv"

            run_exp2(
                sample_count=5,
                task_count=4,
                seed=11,
                details_path=details_path,
                summary_path=summary_path,
            )

            self.assertTrue(details_path.exists())
            self.assertTrue(summary_path.exists())

            with details_path.open(newline="", encoding="utf-8-sig") as handle:
                detail_rows = list(csv.DictReader(handle))
            self.assertEqual(len(detail_rows), 20)
            self.assertEqual(set(detail_rows[0]), set(DETAIL_FIELDS))
            for row in detail_rows:
                self.assertGreater(float(row["total_delay_s"]), 0.0)
                self.assertGreater(float(row["energy_j"]), 0.0)
                self.assertIn(row["qos_satisfied"], {"True", "False", "0", "1"})

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertGreater(float(summary_rows[0]["avg_total_delay_s"]), 0.0)
            self.assertGreater(float(summary_rows[0]["avg_energy_j"]), 0.0)


if __name__ == "__main__":
    unittest.main()
