import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp9_belhs_sampling_effectiveness import FIGURE_NAMES, run_exp9, run_exp9_multiseed


class Exp9BelhsSamplingEffectivenessTests(unittest.TestCase):
    def test_exp9_writes_sampling_comparison_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "metrics.csv"
            global_errors_path = temp_path / "global_errors.csv"
            boundary_errors_path = temp_path / "boundary_errors.csv"
            figure_dir = temp_path / "figures"

            run_exp9(
                train_samples=45,
                test_samples=15,
                task_count=3,
                seed=53,
                metrics_path=metrics_path,
                global_errors_path=global_errors_path,
                boundary_errors_path=boundary_errors_path,
                figure_dir=figure_dir,
                hidden_layer_sizes=(12,),
                max_iter=120,
            )

            self.assertTrue(metrics_path.exists())
            self.assertTrue(global_errors_path.exists())
            self.assertTrue(boundary_errors_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with metrics_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual({row["sampling_method"] for row in rows}, {"Random", "LHS", "BELHS"})
            self.assertEqual({row["test_region"] for row in rows}, {"global", "boundary"})
            self.assertTrue({"total_delay_s", "total_energy_j"}.issubset({row["target"] for row in rows}))
            for row in rows:
                self.assertGreaterEqual(float(row["MAE"]), 0.0)
                self.assertGreaterEqual(float(row["RMSE"]), 0.0)
                self.assertGreaterEqual(float(row["WMAPE"]), 0.0)
                self.assertNotEqual(row["R2"], "")

    def test_exp9_writes_multiseed_summary_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            by_seed_path = temp_path / "by_seed.csv"
            summary_path = temp_path / "summary.csv"
            figure_dir = temp_path / "figures"

            run_exp9_multiseed(
                seeds=[0, 1],
                train_samples=36,
                test_samples=12,
                task_count=3,
                by_seed_path=by_seed_path,
                summary_path=summary_path,
                figure_dir=figure_dir,
                hidden_layer_sizes=(10,),
                max_iter=100,
            )

            self.assertTrue(by_seed_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertTrue((figure_dir / "exp9_boundary_wmape_mean_std.png").exists())

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual({row["sampling_method"] for row in rows}, {"Random", "LHS", "BELHS"})
            for row in rows:
                self.assertGreaterEqual(float(row["WMAPE_mean"]), 0.0)


if __name__ == "__main__":
    unittest.main()
