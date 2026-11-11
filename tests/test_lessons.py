"""课程命令数、渐进噪声、目标距离和连续课时间线。"""

import ast
import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

PATH = Path(__file__).resolve().parents[1] / "code/lessons.py"
SPEC = importlib.util.spec_from_file_location("pipeline_lessons", PATH)
LESSONS_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LESSONS_MODULE)

ENV_TREE = ast.parse((PATH.parent / "env.py").read_text())
SAMPLE_IMPULSE = next(
    node for node in ast.walk(ENV_TREE) if isinstance(node, ast.FunctionDef) and node.name == "_sample_impulse"
)
NAMESPACE = {
    "torch": torch,
    "math": math,
    "LESSONS": LESSONS_MODULE.LESSONS,
    "ballistic_valid": lambda position, delta_v: torch.zeros(len(position), dtype=torch.bool),
}
exec(compile(ast.Module(body=[SAMPLE_IMPULSE], type_ignores=[]), str(PATH.parent / "env.py"), "exec"), NAMESPACE)


class LessonsTest(unittest.TestCase):
    def test_first_movement_lesson_is_single_nontrivial_command(self):
        lesson = LESSONS_MODULE.LESSONS[2]

        self.assertEqual(lesson.name, "S1a_near")
        self.assertEqual(lesson.commands, 1)
        self.assertGreater(lesson.distance[0], 0.2)

    def test_continuous_lesson_has_three_required_hits(self):
        lesson = LESSONS_MODULE.LESSONS[-1]

        self.assertEqual(lesson.name, "S6b_continuous")
        self.assertEqual(lesson.commands, 3)
        self.assertEqual(lesson.hit_fraction, 1.0)
        self.assertEqual(lesson.noise, 1.0)

    def test_command_noise_is_introduced_gradually(self):
        lessons = LESSONS_MODULE.LESSONS

        self.assertTrue(all(lesson.noise == 0 for lesson in lessons[:5]))
        self.assertGreater(lessons[5].noise, 0)
        self.assertTrue(all(a.noise <= b.noise for a, b in zip(lessons[5:], lessons[6:])))

    def test_near_targets_respect_lower_bound_and_court(self):
        torch.manual_seed(7)
        low = torch.tensor((LESSONS_MODULE.BOUNDS[0], LESSONS_MODULE.BOUNDS[2]))
        high = torch.tensor((LESSONS_MODULE.BOUNDS[1], LESSONS_MODULE.BOUNDS[3]))
        start = low + torch.rand(2048, 2) * (high - low)

        target, recovery = LESSONS_MODULE.targets(start, 0.5, return_recovery=True, lower=0.25)
        distance = (target - start).norm(dim=-1)

        self.assertFalse(recovery.any())
        torch.testing.assert_close(distance, distance.clamp(0.25, 0.5))
        self.assertTrue(torch.all((target >= low) & (target <= high)))

    def test_failed_ballistic_sampling_becomes_non_hit_non_serve_recovery(self):
        env = SimpleNamespace(
            device="cpu",
            lesson=torch.tensor([11]),
            strike_target=torch.zeros(1, 3),
            target_delta_v=torch.ones(1, 3),
            recovery_command=torch.tensor([False]),
            require_hit=torch.tensor([True]),
            serve=torch.tensor([True]),
        )

        NAMESPACE["_sample_impulse"](env, torch.tensor([0]))

        self.assertTrue(bool(env.recovery_command[0]))
        self.assertFalse(bool(env.require_hit[0] | env.serve[0]))
        torch.testing.assert_close(env.target_delta_v, torch.zeros(1, 3))

    def test_three_worst_case_commands_fit_episode_limit(self):
        distance = torch.tensor([LESSONS_MODULE.DIAMETER])
        budget = LESSONS_MODULE.time_budget(distance, torch.tensor([2]), torch.ones(1)) + 0.6
        worst_case = 1.5 + 3 * (float(budget[0]) + 5.0 + 60.0)

        self.assertLess(worst_case, 300.0)


if __name__ == "__main__":
    unittest.main()
