import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp1_surrogate_accuracy import ERROR_FIELDS, METRIC_FIELDS, run_exp1


class Exp1SurrogateAccuracyTests(unittest.TestCase):
    def test_exp1_writes_complete_csv_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            errors_path = Path(temp_dir) / "prediction_errors.csv"
            metrics_path = Path(temp_dir) / "surrogate_metrics.csv"

            run_exp1(
                sample_count=10,
                task_count=4,
                seed=7,
                errors_path=errors_path,
                metrics_path=metrics_path,
            )

            self.assertTrue(errors_path.exists())
            self.assertTrue(metrics_path.exists())

            with errors_path.open(newline="", encoding="utf-8-sig") as handle:
                error_rows = list(csv.DictReader(handle))
            self.assertEqual(len(error_rows), 10)
            self.assertEqual(set(error_rows[0]), set(ERROR_FIELDS))

            with metrics_path.open(newline="", encoding="utf-8-sig") as handle:
                metric_rows = list(csv.DictReader(handle))
            self.assertEqual({row["objective"] for row in metric_rows}, {"makespan", "energy"})
            self.assertEqual(set(metric_rows[0]), set(METRIC_FIELDS))
            for row in metric_rows:
                for field in ("mae", "rmse", "r2", "wmape"):
                    float(row[field])


if __name__ == "__main__":
    unittest.main()
