import csv
import inspect
import tempfile
import unittest
from pathlib import Path

from experiments.exp8_dnn_surrogate_training import (
    FIGURE_NAMES,
    METRIC_FIELDS,
    TARGETS,
    TUNING_FIELDS,
    run_exp8,
)


class Exp8DnnSurrogateTrainingTests(unittest.TestCase):
    def test_exp8_writes_dnn_surrogate_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            dataset_path = temp_path / "dataset.csv"
            errors_path = temp_path / "errors.csv"
            metrics_path = temp_path / "metrics.csv"
            main_metrics_path = temp_path / "main_metrics.csv"
            tuning_path = temp_path / "tuning.csv"
            figure_dir = temp_path / "figures"

            run_exp8(
                sample_count=40,
                task_count=4,
                seed=41,
                dataset_path=dataset_path,
                prediction_errors_path=errors_path,
                metrics_path=metrics_path,
                main_metrics_path=main_metrics_path,
                tuning_summary_path=tuning_path,
                figure_dir=figure_dir,
                hidden_layer_sizes=(16,),
                max_iter=200,
            )

            self.assertTrue(dataset_path.exists())
            self.assertTrue(errors_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(main_metrics_path.exists())
            self.assertTrue(tuning_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with metrics_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(set(rows[0]), set(METRIC_FIELDS))
            self.assertEqual({row["target"] for row in rows}, set(TARGETS))
            for row in rows:
                self.assertGreaterEqual(float(row["MAE"]), 0.0)
                self.assertGreaterEqual(float(row["RMSE"]), 0.0)
                self.assertNotEqual(row["R2"], "")

            with tuning_path.open(newline="", encoding="utf-8-sig") as handle:
                tuning_rows = list(csv.DictReader(handle))
            self.assertEqual(len(tuning_rows), 1)
            self.assertEqual(set(tuning_rows[0]), set(TUNING_FIELDS))
            self.assertGreaterEqual(inspect.signature(run_exp8).parameters["sample_count"].default, 8000)
            self.assertEqual(tuning_rows[0]["model_mode"], "single_target_mlp")
            self.assertEqual(tuning_rows[0]["scaler_for_X"], "StandardScaler")
            self.assertEqual(tuning_rows[0]["scaler_for_y"], "StandardScaler")
            self.assertEqual(tuning_rows[0]["whether_log1p_penalty"], "True")
            self.assertEqual(tuning_rows[0]["whether_clip_qos_rate"], "True")

            with main_metrics_path.open(newline="", encoding="utf-8-sig") as handle:
                main_metric_rows = list(csv.DictReader(handle))
            self.assertEqual({row["target"] for row in main_metric_rows}, {"total_delay_s", "total_energy_j"})


if __name__ == "__main__":
    unittest.main()
