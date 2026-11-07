"""防止方向小课绕过完整考题，以及回退后相同种子造成重复训练。"""

import importlib.util
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


curriculum = load(
    "strike_curriculum_v2",
    "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/strike_curriculum.py",
)
policy = load("strike_queue_policy", "scripts/rsl_rl/strike_queue_policy.py")


def metrics(**changes):
    return {
        "task_success_rate": 0.0,
        "old_success_rate": 1.0,
        "fall_rate": 0.0,
        "invalid_initial_rate": 0.0,
        "contact_rate": 1.0,
        "angle_error_median_on_contact": 60.0,
        "time_error_median_on_contact": 0.02,
        **changes,
    }


class DirectionCurriculumTest(unittest.TestCase):
    def test_small_courses_change_only_direction_before_full_exam(self):
        original = dict(curriculum.STAGES[3])
        for step, angle in enumerate((0.0, math.radians(10), math.radians(20), 0.65)):
            spec = curriculum.course_spec(3, step)
            self.assertAlmostEqual(spec["azimuth"], angle)
            for key in ("radius", "time", "yaw", "pose"):
                self.assertEqual(spec[key], curriculum.STAGES[2][key])
            self.assertEqual(spec["speed"], (8.0, 8.0))
            self.assertEqual(spec["timing"], 0.08)
            self.assertEqual(spec["gate"], 0.60)
        self.assertEqual(curriculum.course_spec(3), original)
        self.assertNotIn("angle_reward_scale", original)

    def test_must_pass_original_direction_course_before_magnitude(self):
        stage, step = 2, -1
        path = []
        for _ in range(6):
            stage, step = curriculum.next_course(stage, step)
            path.append((stage, step))
        self.assertEqual(path, [(3, 0), (3, 1), (3, 2), (3, 3), (3, -1), (4, -1)])

    def test_small_courses_keep_safety_and_success_gates(self):
        for step in (-1, 0, 1, 2, 3):
            self.assertTrue(curriculum.passes(3, metrics(task_success_rate=0.60), step))
            self.assertFalse(curriculum.passes(3, metrics(task_success_rate=0.59), step))
            self.assertFalse(curriculum.passes(3, metrics(task_success_rate=0.9, fall_rate=0.03), step))
        with self.assertRaises(ValueError):
            curriculum.course_spec(4, 0)


class QueueContinuationTest(unittest.TestCase):
    def test_zero_success_still_preserves_continuous_improvement(self):
        state = {"best_checkpoint": "start", "best_score": -1.0}
        policy.select_checkpoint(state, "first", metrics())
        policy.select_checkpoint(state, "better_angle", metrics(angle_error_median_on_contact=32.0))
        self.assertEqual(state["checkpoint"], "better_angle")
        self.assertEqual(state["best_checkpoint"], "better_angle")
        policy.select_checkpoint(state, "next_safe", metrics(angle_error_median_on_contact=35.0))
        self.assertEqual(state["checkpoint"], "next_safe")
        self.assertEqual(state["best_checkpoint"], "better_angle")

    def test_rollback_and_retry_use_new_seeds_even_after_state_reload(self):
        state = {"seed": 43, "history": [], "best_score": -1.0, "best_checkpoint": "good"}
        first = policy.allocate_seed(state)
        result = policy.select_checkpoint(state, "fell", metrics(fall_rate=0.5))
        self.assertTrue(result["rolled_back"])
        self.assertEqual(state["checkpoint"], "good")
        restored = dict(state)
        self.assertGreater(policy.allocate_seed(restored), first)
        self.assertGreater(policy.allocate_seed(restored), first + 1)


if __name__ == "__main__":
    unittest.main()
