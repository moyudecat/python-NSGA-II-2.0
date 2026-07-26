import unittest

from experiments.adaptive_inner_schedule import AdaptiveSchedule, budget_alignment, build_candidate_schedules


class TestAdaptiveBudgetAlignment(unittest.TestCase):
    def test_mild_and_medium_align_with_fixed_budget(self):
        fixed = AdaptiveSchedule("Fixed", 20, 20, "test")
        schedules = {schedule.name: schedule for schedule in build_candidate_schedules(20, 30)}
        for name in ("Fixed", "Mild", "Medium"):
            row = budget_alignment(schedules[name], fixed, 30)
            self.assertLessEqual(row["relative_budget_diff"], 0.01)
            self.assertTrue(row["budget_aligned"])

    def test_adaptive_candidates_have_real_schedule_variation(self):
        schedules = {schedule.name: schedule for schedule in build_candidate_schedules(20, 30)}
        self.assertEqual(len(schedules["Fixed"].distinct_values(30)), 1)
        self.assertGreaterEqual(len(schedules["Mild"].distinct_values(30)), 3)
        self.assertGreaterEqual(len(schedules["Medium"].distinct_values(30)), 3)


if __name__ == "__main__":
    unittest.main()
