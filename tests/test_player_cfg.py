"""提交侧规划、reset 和命令状态转换；不启动 Isaac Sim。"""

import ast
import importlib.util
import math
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "code/player_cfg.py"
SOURCE = PATH.read_text()
TREE = ast.parse(SOURCE)
NAMES = {
    "_rollout",
    "_first_descending_crossing",
    "_hit_plan",
    "_legal_delta_v",
    "_observation_affine",
    "_heading_vector",
    "_relative_ball",
    "reset",
    "_update_command",
}
NODES = []
for node in ast.walk(TREE):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NAMES:
        node.decorator_list = []
        NODES.append(node)
MODULE = ast.Module(body=NODES, type_ignores=[])


def quat_apply_inverse(quaternion, vector):
    """单位四元数逆旋转的轻量测试实现，避免为纯张量测试启动 Isaac。"""
    w = quaternion[:, :1]
    xyz = -quaternion[:, 1:]
    twice_cross = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + w * twice_cross + torch.cross(xyz, twice_cross, dim=-1)


NAMESPACE = {
    "torch": torch,
    "math": math,
    "Sequence": Sequence,
    "quat_apply_inverse": quat_apply_inverse,
    "_FORECAST_DT": 0.02,
    "_CONTROL_DT": 0.02,
    "_FORECAST_STEPS": 150,
    "_BOUNDS": (-6.55, -1.25, -2.44, 2.44),
}
exec(compile(MODULE, str(PATH), "exec"), NAMESPACE)


class PlayerConfigTest(unittest.TestCase):
    def test_fixed_observation_scaling_matches_training(self):
        spec = importlib.util.spec_from_file_location("pipeline_commands", ROOT / "code/commands.py")
        commands = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(commands)

        actual = NAMESPACE["_observation_affine"](torch.device("cpu"))
        expected = commands.observation_affine("cpu")

        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    def test_relative_ball_matches_training_before_and_after_release(self):
        root = torch.tensor([[0.2, -0.1, 0.8]])
        root_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        root_velocity = torch.tensor([[0.2, -0.3, 0.4]])
        preview = torch.tensor([[1.0, 0.5, 1.2]])
        ball = torch.tensor([[2.0, 1.0, 1.4]])
        velocity = torch.tensor([[3.0, 4.0, -2.0]])

        position, speed = NAMESPACE["_relative_ball"](
            root, root_quat, root_velocity, preview, ball, velocity, torch.tensor([False])
        )
        torch.testing.assert_close(position, torch.tensor([[-0.8, -0.6, 0.4]]))
        torch.testing.assert_close(speed, torch.tensor([[0.2, -0.3, -0.4]]))

        position, speed = NAMESPACE["_relative_ball"](
            root, root_quat, root_velocity, preview, ball, velocity, torch.tensor([True])
        )
        torch.testing.assert_close(position, torch.tensor([[-1.8, -1.1, 0.6]]))
        torch.testing.assert_close(speed, torch.tensor([[-2.8, -4.3, -2.4]]))

    def test_serve_plan_has_a_legal_low_contact_and_finite_delta_v(self):
        strike, hit_time, incoming = NAMESPACE["_hit_plan"](
            torch.tensor([[-2.55, 0.0, 2.2]]),
            torch.zeros(1, 3),
            0.00110 / 0.00519,
            -9.81,
            serve=True,
        )
        delta_v = NAMESPACE["_legal_delta_v"](strike, incoming, 0.00110 / 0.00519, -9.81)

        self.assertGreater(float(hit_time[0]), 0.35)
        self.assertAlmostEqual(float(strike[0, 2]), 1.0, places=4)
        self.assertLess(float(incoming[0, 2]), 0)
        self.assertTrue(torch.isfinite(delta_v).all())
        # 目标 Δv 加上预测来速，才是期望出球速度。
        outgoing = incoming + delta_v
        self.assertGreater(float(outgoing[0, 0]), 0)
        positions, _ = NAMESPACE["_rollout"](strike, outgoing, 0.02, 150, 0.00110 / 0.00519, -9.81)
        crossed_net = False
        legal_landing = False
        for index in range(positions.shape[0] - 1):
            old, new = positions[index, 0], positions[index + 1, 0]
            if float(old[0]) < 0 <= float(new[0]):
                fraction = float(-old[0] / (new[0] - old[0]))
                at = old + fraction * (new - old)
                net_height = 1.524 + (1.55 - 1.524) * abs(float(at[1])) / 3.05
                crossed_net |= float(at[2]) >= net_height + 0.04
            if crossed_net and float(new[2]) <= 0.03:
                legal_landing = 0 < float(new[0]) <= 6.65 and abs(float(new[1])) <= 2.54
                break
        self.assertTrue(crossed_net)
        self.assertTrue(legal_landing)

    def test_reset_clears_frontend_and_histories_per_environment(self):
        n = 2
        fake = SimpleNamespace(
            clock=torch.ones(n),
            value=torch.ones((n, 10)),
            packet_time=torch.ones(n),
            task_id=torch.ones(n, dtype=torch.long),
            holding=torch.zeros(n, dtype=torch.bool),
            active=torch.ones(n, dtype=torch.bool),
            serve=torch.ones(n, dtype=torch.bool),
            hit_seen=torch.ones(n, dtype=torch.bool),
            own_hit_time=torch.ones(n),
            _fresh=torch.zeros(n, dtype=torch.bool),
            q_history=torch.ones(6, n, 23),
            a_history=torch.ones(6, n, 23),
        )

        NAMESPACE["reset"](fake, torch.tensor([1]))

        self.assertEqual(float(fake.clock[1]), 0)
        self.assertEqual(int(fake.task_id[1]), -1)
        self.assertTrue(bool(fake.holding[1]))
        self.assertTrue(bool(fake._fresh[1]))
        self.assertFalse(bool(fake.active[1] | fake.serve[1] | fake.hit_seen[1]))
        self.assertEqual(int(fake.task_id[0]), 1)
        torch.testing.assert_close(fake.q_history[:, 1], torch.zeros(6, 23))
        torch.testing.assert_close(fake.a_history[:, 1], torch.zeros(6, 23))

    def test_waiting_does_not_hit_but_opponent_hit_starts_incoming_command(self):
        calls = []

        def begin(_env, ids, serve):
            if len(ids):
                calls.append((ids.clone(), serve))

        fake = SimpleNamespace(
            side=0,
            holding=torch.tensor([True]),
            active=torch.tensor([False]),
            hit_seen=torch.tensor([False]),
            own_hit_time=torch.tensor([torch.inf]),
            clock=torch.tensor([1.0]),
            _begin=begin,
        )
        waiting = SimpleNamespace(next_hitter=torch.tensor([1]), last_hitter=torch.tensor([0]))
        NAMESPACE["_update_command"](fake, waiting)
        self.assertEqual(calls, [])

        incoming = SimpleNamespace(next_hitter=torch.tensor([0]), last_hitter=torch.tensor([1]))
        NAMESPACE["_update_command"](fake, incoming)
        self.assertEqual(calls, [(torch.tensor([0]), False)])

    def test_own_hit_enters_hold_only_after_contact_tail(self):
        fake = SimpleNamespace(
            side=0,
            holding=torch.tensor([False]),
            active=torch.tensor([True]),
            hit_seen=torch.tensor([False]),
            own_hit_time=torch.tensor([torch.inf]),
            clock=torch.tensor([1.0]),
            _begin=lambda *_args: self.fail("击球后不应重新发接球命令"),
        )
        env = SimpleNamespace(next_hitter=torch.tensor([1]), last_hitter=torch.tensor([0]))

        NAMESPACE["_update_command"](fake, env)
        self.assertTrue(bool(fake.hit_seen[0]))
        self.assertFalse(bool(fake.holding[0]))
        fake.clock[0] = 1.12
        NAMESPACE["_update_command"](fake, env)
        self.assertTrue(bool(fake.holding[0]))
        self.assertFalse(bool(fake.active[0]))


if __name__ == "__main__":
    unittest.main()
