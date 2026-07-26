import csv
import tempfile
import unittest
from pathlib import Path

from experiments.ordinary_lhs_formal_freeze import run_joint_smoke


class Exp5Exp6JointSmokeTests(unittest.TestCase):
    def read_rows(self, path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    def test_joint_smoke_outputs_metric_contexts_and_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            smoke_dir = Path(temp_dir) / "smoke"
            decision = run_joint_smoke(smoke_dir, "IDENTICAL_DECISIONS_CONFIRMED")
            self.assertEqual(decision, "PASS_READY_FOR_53_54_3SEED_PREVIEW")

            for group in ("exp5_algorithm_compare", "exp6_ablation_study"):
                group_dir = smoke_dir / group
                self.assertTrue((group_dir / "final_front_points.csv").exists())
                self.assertTrue((group_dir / "generation_front_points.csv").exists())
                self.assertTrue((group_dir / "final_solution_decisions.csv").exists())
                self.assertTrue((group_dir / "shared_metric_context.json").exists())
                self.assertTrue((group_dir / "feasible_2d_reference_front.csv").exists())
                self.assertTrue((group_dir / "exact_hv_crosscheck.csv").exists())

                cross_rows = self.read_rows(group_dir / "exact_hv_crosscheck.csv")
                self.assertTrue(cross_rows)
                self.assertTrue(all(row["pass_tolerance_1e-10"] == "True" for row in cross_rows))

            exp5_rows = self.read_rows(smoke_dir / "exp5_algorithm_compare" / "algorithm_by_seed.csv")
            exp6_rows = self.read_rows(smoke_dir / "exp6_ablation_study" / "ablation_by_seed.csv")
            self.assertEqual({row["source_method"] for row in exp5_rows}, {"NSGA-II", "MOEA/D", "AGE-MOEA-II", "C-TAEA", "SA-BLEA"})
            self.assertEqual(
                {row["source_method"] for row in exp6_rows},
                {"SA-BLEA", "w/o Surrogate", "w/o Adaptive Inner-GA", "w/o Robust QoS", "w/o LHS Stratification"},
            )

            qa_rows = self.read_rows(smoke_dir / "qa" / "smoke_qa.csv")
            self.assertTrue(qa_rows)
            self.assertTrue(all(row["status"] == "PASS" for row in qa_rows))


if __name__ == "__main__":
    unittest.main()
