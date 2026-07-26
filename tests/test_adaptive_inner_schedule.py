import unittest

from experiments.adaptive_inner_schedule import AdaptiveSchedule, build_candidate_schedules, resolve_g_fix


class TestAdaptiveInnerSchedule(unittest.TestCase):
    def test_linear_ceiled_schedule_values(self):
        schedule = AdaptiveSchedule("Mild", 15, 24, "test")
        values = schedule.values(30)
        self.assertEqual(values[0], 15)
        self.assertEqual(values[-1], 24)
        self.assertGreaterEqual(len(set(values)), 3)
        self.assertTrue(all(15 <= value <= 24 for value in values))

    def test_single_generation_schedule(self):
        schedule = AdaptiveSchedule("single", 3, 9, "test")
        self.assertEqual(schedule.value(0, 1), 3)

    def test_candidate_registry_contains_fixed_and_adaptive(self):
        schedules = build_candidate_schedules(20, 30)
        names = {schedule.name for schedule in schedules}
        self.assertIn("Fixed", names)
        self.assertIn("Mild", names)
        self.assertIn("Medium", names)
        self.assertIn("Wide", names)

    def test_g_fix_resolves_from_current_config(self):
        g_fix, source, candidates = resolve_g_fix(".")
        self.assertEqual(g_fix, 20)
        self.assertTrue(source)
        self.assertTrue(candidates)


if __name__ == "__main__":
    unittest.main()
