import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp10_interval_boundary_search import METHODS, MULTISEED_FIELDS, run_exp10, run_exp10_multiseed


class Exp10IntervalBoundarySearchTests(unittest.TestCase):
    def test_exp10_writes_boundary_search_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            results_path = temp_path / "results.csv"
            errors_path = temp_path / "errors.csv"
            summary_path = temp_path / "summary.csv"
            figure_dir = temp_path / "figures"

            run_exp10(
                task_count=4,
                seed=61,
                dense_samples=80,
                lhs_samples=40,
                ga_population=8,
                ga_generations=3,
                dnn_train_samples=40,
                dnn_hidden_layer_sizes=(10,),
                dnn_max_iter=120,
                pareto_path=temp_path / "missing_pareto.csv",
                results_path=results_path,
                errors_path=errors_path,
                summary_path=summary_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(results_path.exists())
            self.assertTrue(errors_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertTrue((figure_dir / "exp10_boundary_error_comparison.png").exists())
            self.assertTrue((figure_dir / "exp10_runtime_comparison.png").exists())

            with results_path.open(newline="", encoding="utf-8-sig") as handle:
                result_rows = list(csv.DictReader(handle))
            self.assertEqual({row["method"] for row in result_rows}, set(METHODS))
            for row in result_rows:
                self.assertLessEqual(float(row["delay_lower"]), float(row["delay_upper"]))
                self.assertLessEqual(float(row["energy_lower"]), float(row["energy_upper"]))
                self.assertGreaterEqual(float(row["offline_training_s"]), 0.0)
                self.assertGreaterEqual(float(row["online_search_s"]), 0.0)
                self.assertGreaterEqual(float(row["total_runtime_s"]), float(row["online_search_s"]))
                self.assertGreaterEqual(float(row["physical_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["dnn_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["final_physical_reevaluations"]), 0.0)

            with errors_path.open(newline="", encoding="utf-8-sig") as handle:
                error_rows = list(csv.DictReader(handle))
            for row in error_rows:
                self.assertGreaterEqual(float(row["delay_lower_error"]), 0.0)
                self.assertGreaterEqual(float(row["delay_upper_error"]), 0.0)
                self.assertGreaterEqual(float(row["energy_lower_error"]), 0.0)
                self.assertGreaterEqual(float(row["energy_upper_error"]), 0.0)
                self.assertGreaterEqual(float(row["mean_boundary_error"]), 0.0)
                self.assertGreaterEqual(float(row["offline_training_s"]), 0.0)
                self.assertGreaterEqual(float(row["online_search_s"]), 0.0)
                self.assertGreaterEqual(float(row["total_runtime_s"]), float(row["online_search_s"]))
                self.assertGreaterEqual(float(row["physical_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["dnn_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["final_physical_reevaluations"]), 0.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual({row["method"] for row in summary_rows}, set(METHODS))
            for row in summary_rows:
                self.assertGreaterEqual(float(row["avg_mean_boundary_error"]), 0.0)
                self.assertGreaterEqual(float(row["avg_offline_training_s"]), 0.0)
                self.assertGreaterEqual(float(row["avg_online_search_s"]), 0.0)
                self.assertGreaterEqual(float(row["avg_total_runtime_s"]), float(row["avg_online_search_s"]))
                self.assertGreaterEqual(float(row["avg_physical_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["avg_dnn_evaluations"]), 0.0)
                self.assertGreaterEqual(float(row["avg_final_physical_reevaluations"]), 0.0)

    def test_exp10_writes_multiseed_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            summary_path = Path(temp_dir) / "multiseed_summary.csv"

            run_exp10_multiseed(
                seeds=[0, 1],
                task_count=3,
                dense_samples=30,
                lhs_samples=20,
                ga_population=6,
                ga_generations=2,
                dnn_train_samples=20,
                dnn_hidden_layer_sizes=(8,),
                dnn_max_iter=80,
                pareto_path=Path(temp_dir) / "missing_pareto.csv",
                multiseed_summary_path=summary_path,
            )

            self.assertTrue(summary_path.exists())
            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["method"] for row in rows}, set(METHODS))
            self.assertEqual(set(rows[0]), set(MULTISEED_FIELDS))


if __name__ == "__main__":
    unittest.main()
