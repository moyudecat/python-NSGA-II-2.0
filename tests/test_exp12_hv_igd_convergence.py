import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp12_hv_igd_convergence import (
    ALGORITHMS,
    ENHANCED_CONFIG_FIELDS,
    FIGURE_NAMES,
    FINAL_FIELDS,
    PROPOSED_DIAGNOSTIC_FIELDS,
    RAW_FIELDS,
    STABILITY_FINAL_FIELDS,
    SUMMARY_FIELDS,
    run_exp12,
)


class Exp12HvIgdConvergenceTests(unittest.TestCase):
    def test_exp12_writes_hv_igd_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp12_hv_igd_raw.csv"
            summary_path = temp_path / "exp12_hv_igd_summary.csv"
            final_path = temp_path / "exp12_final_algorithm_comparison.csv"
            figure_dir = temp_path / "figures"

            run_exp12(
                runs=2,
                population_size=8,
                generations=3,
                task_count=4,
                seed=19,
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
            self.assertTrue(set(RAW_FIELDS).issubset(set(raw_rows[0])))
            self.assertEqual({row["algorithm"] for row in raw_rows}, set(ALGORITHMS))
            for row in raw_rows:
                self.assertGreaterEqual(float(row["HV"]), 0.0)
                self.assertGreaterEqual(float(row["IGD"]), 0.0)
                self.assertGreaterEqual(float(row["feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["feasible_ratio"]), 1.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertIn("HV_mean", summary_rows[0])
            self.assertIn("HV_std", summary_rows[0])
            self.assertIn("IGD_mean", summary_rows[0])
            self.assertIn("IGD_std", summary_rows[0])

            with final_path.open(newline="", encoding="utf-8-sig") as handle:
                final_rows = list(csv.DictReader(handle))
            self.assertEqual(set(final_rows[0]), set(FINAL_FIELDS))
            self.assertEqual({row["algorithm"] for row in final_rows}, set(ALGORITHMS))

    def test_exp12_enhanced_writes_config_and_valid_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp12_hv_igd_raw.csv"
            summary_path = temp_path / "exp12_hv_igd_summary.csv"
            final_path = temp_path / "exp12_final_algorithm_comparison.csv"
            config_path = temp_path / "exp12_enhanced_config.csv"
            diagnostics_path = temp_path / "exp12_proposed_diagnostics.csv"
            figure_dir = temp_path / "figures"

            run_exp12(
                runs=1,
                population_size=8,
                generations=2,
                task_count=6,
                seed=23,
                enhanced=True,
                boundary_samples=3,
                use_enhanced_defaults=False,
                raw_path=raw_path,
                summary_path=summary_path,
                final_path=final_path,
                figure_dir=figure_dir,
                enhanced_config_path=config_path,
                proposed_diagnostics_path=diagnostics_path,
            )

            self.assertTrue(config_path.exists())
            self.assertTrue(diagnostics_path.exists())
            with config_path.open(newline="", encoding="utf-8-sig") as handle:
                config_rows = list(csv.DictReader(handle))
            self.assertEqual(set(config_rows[0]), set(ENHANCED_CONFIG_FIELDS))
            self.assertEqual(config_rows[0]["enhanced"], "True")

            with raw_path.open(newline="", encoding="utf-8-sig") as handle:
                raw_rows = list(csv.DictReader(handle))
            for row in raw_rows:
                self.assertGreaterEqual(float(row["HV"]), 0.0)
                self.assertGreaterEqual(float(row["IGD"]), 0.0)
                self.assertGreaterEqual(float(row["feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["feasible_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["robust_feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["robust_feasible_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["unique_assignments"]), 1.0)

            with final_path.open(newline="", encoding="utf-8-sig") as handle:
                final_rows = list(csv.DictReader(handle))
            self.assertEqual({row["algorithm"] for row in final_rows}, set(ALGORITHMS))

            with diagnostics_path.open(newline="", encoding="utf-8-sig") as handle:
                diagnostic_rows = list(csv.DictReader(handle))
            self.assertTrue(diagnostic_rows)
            self.assertEqual(set(diagnostic_rows[0]), set(PROPOSED_DIAGNOSTIC_FIELDS))
            for row in diagnostic_rows:
                self.assertGreaterEqual(float(row["unique_assignments"]), 1.0)
                self.assertGreaterEqual(float(row["robust_feasible_ratio"]), 0.0)
                self.assertLessEqual(float(row["robust_feasible_ratio"]), 1.0)

    def test_exp12_stability_outputs_have_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp12_hv_igd_raw.csv"
            summary_path = temp_path / "exp12_hv_igd_summary.csv"
            final_path = temp_path / "exp12_final_algorithm_comparison.csv"
            stability_final_path = temp_path / "exp12_stability_final_comparison.csv"
            stability_summary_path = temp_path / "exp12_stability_summary.csv"
            figure_dir = temp_path / "figures"

            run_exp12(
                runs=2,
                population_size=8,
                generations=2,
                task_count=6,
                seed=29,
                enhanced=True,
                boundary_samples=3,
                use_enhanced_defaults=False,
                raw_path=raw_path,
                summary_path=summary_path,
                final_path=final_path,
                figure_dir=figure_dir,
                stability_final_path=stability_final_path,
                stability_summary_path=stability_summary_path,
            )

            self.assertTrue(stability_final_path.exists())
            self.assertTrue(stability_summary_path.exists())
            with stability_final_path.open(newline="", encoding="utf-8-sig") as handle:
                final_rows = list(csv.DictReader(handle))
            self.assertTrue(final_rows)
            self.assertEqual(set(final_rows[0]), set(STABILITY_FINAL_FIELDS))
            self.assertEqual({row["algorithm"] for row in final_rows}, set(ALGORITHMS))
            for row in final_rows:
                self.assertGreaterEqual(float(row["final_HV_mean"]), 0.0)
                self.assertGreaterEqual(float(row["final_IGD_mean"]), 0.0)
                self.assertGreaterEqual(float(row["robust_feasible_ratio_mean"]), 0.0)
                self.assertLessEqual(float(row["robust_feasible_ratio_mean"]), 1.0)
                self.assertGreaterEqual(float(row["boundary_CVR_mean"]), 0.0)
                self.assertLessEqual(float(row["boundary_CVR_mean"]), 1.0)
                self.assertGreaterEqual(float(row["unique_assignments_mean"]), 1.0)

            with stability_summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))


if __name__ == "__main__":
    unittest.main()
