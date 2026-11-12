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
    "ballistic_valid": lambda position, delta_v, **_: torch.zeros(len(position), dtype=torch.bool),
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
            lesson_table=LESSONS_MODULE.lesson_table("cpu"),
            cfg=SimpleNamespace(shuttle_mass=0.00519, shuttle_drag_k=0.00110),
            physics_dt=0.001,
            incoming_at_hit=torch.zeros(1, 3),
        )

        NAMESPACE["_sample_impulse"](env, torch.tensor([0]))

        self.assertTrue(bool(env.recovery_command[0]))
        self.assertFalse(bool(env.require_hit[0] | env.serve[0]))
        torch.testing.assert_close(env.target_delta_v, torch.zeros(1, 3))

    def test_impulse_sampling_respects_each_lesson_and_keeps_only_feasible_legal_requests(self):
        torch.manual_seed(3)
        lessons = torch.tensor([5, 8, 11, 11, 15, 15])
        calls = []

        def only_forward_up(position, delta_v, **_):
            calls.append(len(position))
            return (delta_v[:, 2] > 0) & (delta_v[:, 0] > 0)

        namespace = dict(NAMESPACE, ballistic_valid=only_forward_up)
        exec(
            compile(ast.Module(body=[SAMPLE_IMPULSE], type_ignores=[]), str(PATH.parent / "env.py"), "exec"),
            namespace,
        )
        n = len(lessons)
        env = SimpleNamespace(
            device="cpu",
            lesson=lessons,
            strike_target=torch.zeros(n, 3),
            target_delta_v=torch.zeros(n, 3),
            recovery_command=torch.zeros(n, dtype=torch.bool),
            require_hit=torch.ones(n, dtype=torch.bool),
            serve=torch.zeros(n, dtype=torch.bool),
            lesson_table=LESSONS_MODULE.lesson_table("cpu"),
            cfg=SimpleNamespace(shuttle_mass=0.00519, shuttle_drag_k=0.00110),
            physics_dt=0.001,
            incoming_at_hit=torch.zeros(n, 3),
        )

        namespace["_sample_impulse"](env, torch.arange(n))

        speed = env.target_delta_v.norm(dim=-1)
        azimuth = torch.atan2(env.target_delta_v[:, 1], env.target_delta_v[:, 0]).abs()
        self.assertFalse(env.recovery_command.any())
        self.assertTrue(env.require_hit.all())
        torch.testing.assert_close(speed[:2], torch.full((2,), 8.0))  # 初级课固定 8 m/s
        self.assertEqual(float(azimuth[0]), 0.0)
        self.assertLessEqual(float(azimuth[1]), math.radians(10) + 1e-6)
        self.assertTrue(torch.all((speed[2:4] >= 5) & (speed[2:4] <= 12 + 1e-4)))  # S4 的速度阶梯
        self.assertTrue(torch.all((speed[4:] >= 5) & (speed[4:] <= 30 + 1e-4)))
        self.assertTrue(torch.all(env.target_delta_v[2:, 2] > 0))  # 只保留筛选通过的候选
        self.assertEqual(calls[0], 4 * 16)  # 四个合法课环境、每个 16 个候选，一次调用

    def test_speed_range_widens_step_by_step_once_magnitude_is_required(self):
        lessons = [lesson for lesson in LESSONS_MODULE.LESSONS if lesson.magnitude_required]
        upper = [lesson.speeds[1] for lesson in lessons]

        self.assertEqual(lessons[0].name, "S4_impulse_legal")
        self.assertLessEqual(upper[0], 12.0)
        self.assertEqual(upper, sorted(upper))
        self.assertEqual(upper[-1], 30.0)
        self.assertTrue(all(lesson.speeds[0] == 5.0 for lesson in lessons))

    def test_skill_lessons_do_not_spend_samples_on_the_longest_holds(self):
        for lesson in LESSONS_MODULE.LESSONS[2:12]:  # S1a–S4
            self.assertEqual(lesson.windows[2], 0.0, lesson.name)
            self.assertAlmostEqual(sum(lesson.windows), 1.0)
        self.assertGreater(LESSONS_MODULE.LESSONS[1].windows[2], 0)
        self.assertGreater(LESSONS_MODULE.LESSONS[-1].windows[2], 0)

    def test_three_worst_case_commands_fit_episode_limit(self):
        distance = torch.tensor([LESSONS_MODULE.DIAMETER])
        budget = LESSONS_MODULE.time_budget(distance, torch.tensor([2]), torch.ones(1)) + 0.6
        worst_case = 1.5 + 3 * (float(budget[0]) + 5.0 + 60.0)

        self.assertLess(worst_case, 300.0)


if __name__ == "__main__":
    unittest.main()
