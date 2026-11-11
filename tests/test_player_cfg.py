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
    "_heading_vector",
    "_relative_ball",
    "_advance_control_clock",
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

    def test_player_one_relative_ball_does_not_rotate_twice(self):
        root = torch.tensor([[-3., 0.2, 0.7]])
        preview = torch.tensor([[-2.6, -0.2, 1.]])
        ball = torch.tensor([[-2.4, 0.3, 1.3]])
        velocity = torch.tensor([[-4., 1., -2.]])
        root_velocity = torch.tensor([[.2, .1, 0.]])
        identity = torch.tensor([[1., 0., 0., 0.]])
        rotated = torch.tensor([[0., 0., 0., 1.]])
        for released in (False, True):
            expected = NAMESPACE["_relative_ball"](
                root, identity, root_velocity, preview, ball, velocity, torch.tensor([released]), 0
            )
            actual = NAMESPACE["_relative_ball"](
                root, rotated, root_velocity, preview, ball, velocity, torch.tensor([released]), 1
            )
            torch.testing.assert_close(actual, expected)

    def test_reset_clears_frontend_and_histories_per_environment(self):
        n = 2
        fake = SimpleNamespace(
            clock=torch.ones(n),
            clock_steps=torch.ones(n, dtype=torch.long),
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
        self.assertEqual(int(fake.clock_steps[1]), 0)
        self.assertEqual(int(fake.task_id[1]), -1)
        self.assertTrue(bool(fake.holding[1]))
        self.assertTrue(bool(fake._fresh[1]))
        self.assertFalse(bool(fake.active[1] | fake.serve[1] | fake.hit_seen[1]))
        self.assertEqual(int(fake.task_id[0]), 1)
        self.assertEqual(int(fake.clock_steps[0]), 1)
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
        waiting = SimpleNamespace(next_hitter=torch.tensor([1]), last_hitter=torch.tensor([0]), physics_dt=0.001)
        NAMESPACE["_update_command"](fake, waiting)
        self.assertEqual(calls, [])

        incoming = SimpleNamespace(next_hitter=torch.tensor([0]), last_hitter=torch.tensor([1]), physics_dt=0.001)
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
        env = SimpleNamespace(next_hitter=torch.tensor([1]), last_hitter=torch.tensor([0]), physics_dt=0.001)

        NAMESPACE["_update_command"](fake, env)
        self.assertTrue(bool(fake.hit_seen[0]))
        self.assertFalse(bool(fake.holding[0]))
        fake.clock[0] = 1.12
        NAMESPACE["_update_command"](fake, env)
        self.assertTrue(bool(fake.holding[0]))
        self.assertFalse(bool(fake.active[0]))


if __name__ == "__main__":
    unittest.main()


def test_all_206_columns_match_training_on_both_sides():
    """相同规范物理状态下，两侧提交观测必须与训练逐列相同。"""
    import copy

    class BaseTerm:
        def __init__(self, *_):
            pass

    def quat_apply(quaternion, vector):
        w, xyz = quaternion[:, :1], quaternion[:, 1:]
        twice_cross = 2 * torch.cross(xyz, vector, dim=-1)
        return vector + w * twice_cross + torch.cross(xyz, twice_cross, dim=-1)

    namespace = dict(NAMESPACE, ManagerTermBase=BaseTerm, ObsTerm=object, SceneEntityCfg=object,
                     quat_apply=quat_apply, _HISTORY=(0, 1, 5))
    node = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "PipelineObservation")
    exec(compile(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]), str(PATH), "exec"), namespace)
    training_namespace = {"torch": torch, "quat_apply": quat_apply, "quat_apply_inverse": quat_apply_inverse,
                          "BALL_COLUMNS": ((5, 11), (181, 183), (194, 197), (198, 202))}
    tree = ast.parse((ROOT / "code/observations.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ("heading_vector", "raw_actor_observation", "actor_observation")]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "observations.py", "exec"), training_namespace)
    spec = importlib.util.spec_from_file_location("pipeline_commands", ROOT / "code/commands.py")
    commands = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(commands)
    generator = torch.Generator().manual_seed(721)
    history_q = torch.randn(6, 2, 23, generator=generator) * .1
    history_a = torch.randn(6, 2, 23, generator=generator) * .1
    origins = torch.tensor([[10., 20., 0.], [30., 40., 0.]])
    root = torch.tensor([[-3., .2, .7], [-4., -.3, .7]])
    ball = torch.tensor([[-2.4, .3, 1.3], [-3.4, -.6, 1.1]])
    root_velocity = torch.tensor([[.2, .1, .05], [-.1, .05, 0.]])
    ball_velocity = torch.tensor([[-4., 1., -2.], [-3., -.2, -1.]])
    sweet = root + torch.tensor([[.4, -.3, .3]])
    sweet_velocity = root_velocity + torch.tensor([[.1, .2, .3]])
    packet = torch.tensor([[-3., .2, -2.6, -.2, 1., 2.1, 10., 1., 3., 1.],
                           [-4., -.3, -3.6, -.7, 1.2, 2.1, 9., -1., 4., 1.]])
    results = []
    for side in (0, 1):
        def world(value):
            converted = value.clone()
            converted[:, :2] *= 1 if side == 0 else -1
            return converted

        quaternion = torch.tensor([[math.cos(.05), math.sin(.05), 0., 0.]]) if side == 0 else torch.tensor(
            [[0., 0., math.sin(.05), math.cos(.05)]]
        )
        quaternion = quaternion.repeat(2, 1)
        data = SimpleNamespace(
            root_pos_w=world(root) + origins, root_quat_w=quaternion,
            root_lin_vel_w=world(root_velocity), root_lin_vel_b=quat_apply_inverse(quaternion, world(root_velocity)),
            root_ang_vel_b=torch.tensor([[.1, .2, .3]]).repeat(2, 1),
            projected_gravity_b=quat_apply_inverse(quaternion, torch.tensor([[0., 0., -1.]]).repeat(2, 1)),
            joint_pos=history_q[0], default_joint_pos=torch.zeros(2, 23), joint_vel=torch.ones(2, 23) * .2,
            body_pos_w=(world(sweet) + origins)[:, None], body_lin_vel_w=world(sweet_velocity)[:, None],
            body_quat_w=quaternion[:, None],
        )
        robot = SimpleNamespace(data=data, find_bodies=lambda _: ([0], ["racket_sweet_spot"]))
        shuttle = SimpleNamespace(data=SimpleNamespace(root_pos_w=world(ball) + origins,
                                                       root_lin_vel_w=world(ball_velocity)))

        class Scene(dict):
            env_origins = origins

        scene = Scene({f"robot_{side}": robot, "shuttle": shuttle})
        action = torch.zeros(2, 46)
        action[:, side * 23:(side + 1) * 23] = history_a[0]
        env = SimpleNamespace(
            num_envs=2, device="cpu", scene=scene, _sim_step_counter=42,
            physics_dt=0.001,
            next_hitter=torch.full((2,), side), last_hitter=torch.full((2,), 1 - side),
            action_manager=SimpleNamespace(action=action, get_term=lambda _: SimpleNamespace(action_dim=23)),
        )
        provider = namespace["PipelineObservation"](SimpleNamespace(params={"side": side}), env)
        provider.q_history = history_q.clone()
        provider.a_history = history_a.clone()
        provider._fresh[:] = False
        provider._step = 42
        provider.clock[:] = 2.
        provider.value[:] = packet
        provider.packet_time[:] = 1.9
        provider.task_id[:] = 1
        provider.active[:] = True
        provider.holding[:] = False
        actual = provider(env, SimpleNamespace(name=f"robot_{side}"), side)
        results.append(actual)
        if side == 0:
            training = SimpleNamespace(
                robot=robot, ball=shuttle, scene=scene, frontend=SimpleNamespace(value=packet, packet_time=provider.packet_time,
                                                                               task_id=provider.task_id),
                q_history=history_q, a_history=history_a, sweet_id=0, clock=provider.clock,
                released=torch.ones(2, dtype=torch.bool), require_hit=torch.ones(2, dtype=torch.bool),
                holding=provider.holding, serve=provider.serve, hit_seen=provider.hit_seen,
                observation_affine=commands.observation_affine("cpu"),
            )
            expected = training_namespace["actor_observation"](training)
            scaled = actual.clone()
            scale, bias = commands.observation_affine("cpu")
            scaled[:, :202] = actual[:, :202] * scale + bias
            torch.testing.assert_close(scaled, expected)
    torch.testing.assert_close(results[0], results[1], atol=3e-6, rtol=1e-6)
