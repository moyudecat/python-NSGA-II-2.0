import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp1_surrogate_accuracy import (
    ERROR_FIELDS,
    FIGURE_NAMES,
    METRIC_FIELDS,
    PERCENTILE_FIELDS,
    generate_error_percentiles,
    run_exp1,
)


class Exp1SurrogateAccuracyTests(unittest.TestCase):
    def test_exp1_writes_complete_csv_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            errors_path = Path(temp_dir) / "prediction_errors.csv"
            metrics_path = Path(temp_dir) / "surrogate_metrics.csv"
            percentiles_path = Path(temp_dir) / "error_percentiles.csv"
            figure_dir = Path(temp_dir) / "figures"

            run_exp1(
                train_samples=30,
                test_samples=12,
                task_count=4,
                seed=7,
                errors_path=errors_path,
                metrics_path=metrics_path,
                percentiles_path=percentiles_path,
                figure_dir=figure_dir,
                mlp_max_iter=80,
            )

            self.assertTrue(errors_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(percentiles_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with errors_path.open(newline="", encoding="utf-8-sig") as handle:
                error_rows = list(csv.DictReader(handle))
            self.assertEqual(len(error_rows), 12)
            self.assertEqual(set(error_rows[0]), set(ERROR_FIELDS))

            with metrics_path.open(newline="", encoding="utf-8-sig") as handle:
                metric_rows = list(csv.DictReader(handle))
            self.assertEqual({row["target"] for row in metric_rows}, {"total_delay", "total_energy"})
            self.assertEqual(set(metric_rows[0]), set(METRIC_FIELDS))
            for row in metric_rows:
                for field in ("MAE", "RMSE", "R2", "WMAPE"):
                    value = float(row[field])
                    if field != "R2":
                        self.assertGreaterEqual(value, 0.0)

            with percentiles_path.open(newline="", encoding="utf-8-sig") as handle:
                percentile_rows = list(csv.DictReader(handle))
            self.assertEqual({row["target"] for row in percentile_rows}, {"total_delay", "total_energy"})
            self.assertEqual(set(percentile_rows[0]), set(PERCENTILE_FIELDS))
            for row in percentile_rows:
                for field in ("P50", "P75", "P90", "P95", "max"):
                    self.assertGreaterEqual(float(row[field]), 0.0)

    def test_exp1_percentiles_can_be_generated_from_existing_error_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            errors_path = Path(temp_dir) / "prediction_errors.csv"
            percentiles_path = Path(temp_dir) / "error_percentiles.csv"
            with errors_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "sample_id": 0,
                            "offloading": "[0, 1]",
                            "xi": "[0.0, 0.1]",
                            "physical_total_delay": 10.0,
                            "surrogate_total_delay": 11.0,
                            "total_delay_absolute_error": 1.0,
                            "physical_total_energy": 5.0,
                            "surrogate_total_energy": 7.0,
                            "total_energy_absolute_error": 2.0,
                        },
                        {
                            "sample_id": 1,
                            "offloading": "[1, 0]",
                            "xi": "[0.1, 0.0]",
                            "physical_total_delay": 20.0,
                            "surrogate_total_delay": 23.0,
                            "total_delay_absolute_error": 3.0,
                            "physical_total_energy": 9.0,
                            "surrogate_total_energy": 10.0,
                            "total_energy_absolute_error": 1.0,
                        },
                    ]
                )

            generate_error_percentiles(errors_path, percentiles_path)

            self.assertTrue(percentiles_path.exists())
            with percentiles_path.open(newline="", encoding="utf-8-sig") as handle:
                percentile_rows = list(csv.DictReader(handle))
            self.assertEqual(set(percentile_rows[0]), set(PERCENTILE_FIELDS))
            self.assertEqual({row["target"] for row in percentile_rows}, {"total_delay", "total_energy"})


if __name__ == "__main__":
    unittest.main()
