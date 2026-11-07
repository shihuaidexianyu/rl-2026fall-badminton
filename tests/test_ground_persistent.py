"""持续保持接口、每秒奖励、事件与采样截断关键回归。"""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"


def functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_hold_actor_has_no_window_end_and_mode_disambiguates_overdue_move():
    f = functions(TASK / "ground_command_persistent_terms.py", ("encode_actor", "hold_rate"), {"torch": torch})
    raw = torch.randn(3, 202)
    raw[:, 197] = torch.tensor([60., -3., -3.])
    holding = torch.tensor([True, True, False])
    encoded = f["encode_actor"](raw, holding)
    assert encoded.shape == (3, 203)
    assert encoded[:, 197].tolist() == [0., 0., -3.]
    assert encoded[:, 202].tolist() == [1., 1., 0.]
    changed = raw.clone()
    changed[:2, 197] += 250
    torch.testing.assert_close(f["encode_actor"](changed, holding), encoded)
    assert torch.equal(encoded[:, 192:194], raw[:, 192:194])
    assert encoded[:, 194:197].count_nonzero() == 0
    good = f["hold_rate"](torch.ones(1), torch.ones(1, dtype=torch.bool), torch.zeros(1), torch.zeros(1, dtype=torch.bool))
    bad = f["hold_rate"](torch.zeros(1), torch.zeros(1, dtype=torch.bool), torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert good.item() == 2 and bad.item() < 0


def test_hold_rate_is_independent_of_window_and_move_bonus_is_once():
    helpers = functions(TASK / "ground_command_persistent_terms.py", ("hold_rate",), {"torch": torch})
    def sensor(value):
        return SimpleNamespace(data=SimpleNamespace(**value))
    env = SimpleNamespace(
        robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(2, 3), root_lin_vel_w=torch.zeros(2, 3),
            root_ang_vel_w=torch.zeros(2, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(2, 1))),
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3), sensors={
            "feet_contact": sensor({"net_forces_w": torch.tensor([[[0., 0., 10.]]]).repeat(2, 1, 1)}),
            "racket_ground_contact_0": sensor({"force_matrix_w": torch.zeros(2, 1, 1, 3)})}),
        frontend=SimpleNamespace(value=torch.zeros(2, 10)), stable_time=torch.zeros(2), step_dt=.02,
        clock=torch.tensor([1., 1.]), deadline=torch.tensor([2., 60.]), task_kind=torch.zeros(2, dtype=torch.long),
        command_scored=torch.ones(2, dtype=torch.bool), ready_seen=torch.zeros(2, dtype=torch.bool),
        holding=torch.ones(2, dtype=torch.bool), initial_distance=torch.zeros(2), previous_potential=torch.zeros(2),
        deadline_scored=torch.zeros(2, dtype=torch.bool), deadline_ready=torch.zeros(2, dtype=torch.bool),
        successful_commands=torch.zeros(2, dtype=torch.long), cfg=SimpleNamespace(evaluation=False, task_scale=1.),
        hold_good_steps=torch.zeros(2), hold_total_steps=torch.zeros(2), bad_condition_steps=torch.zeros(2, 6),
        bad_streak=torch.zeros(2), max_bad_streak=torch.zeros(2), max_hold_error=torch.zeros(2),
        task_reward_integral=torch.zeros(2), task_done=torch.zeros(2, dtype=torch.bool), planned_commands=torch.zeros(2, dtype=torch.long))
    f = functions(TASK / "ground_command_persistent.py", ("_update_task",), {
        "torch": torch, "terms": SimpleNamespace(hold_rate=helpers["hold_rate"]),
        "legacy": SimpleNamespace(fallen=lambda _: torch.zeros(2, dtype=torch.bool))})
    f["_update_task"](env)
    torch.testing.assert_close(env.task_reward_integral, torch.full((2,), .04))
    assert not env.task_done.any()
    env.task_kind[:] = 1
    env.command_scored[:] = False
    env.stable_time[:] = 1.
    env.deadline[:] = .7
    env.planned_commands[:] = 1
    f["_update_task"](env)
    assert env.successful_commands.tolist() == [1, 1]
    assert (env.task_reward_integral > 7).all()
    f["_update_task"](env)
    assert env.successful_commands.tolist() == [1, 1]
    torch.testing.assert_close(env.task_reward_integral, torch.full((2,), .04))
    assert not env.task_done.any()


def test_persistent_normalizers_new_dimensions_and_no_legacy_load():
    spec = importlib.util.spec_from_file_location("persistent_policy", TASK / "ground_command_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from tensordict import TensorDict

    obs = TensorDict({"policy": torch.zeros(2, 203), "critic": torch.zeros(2, 238)}, [2])
    policy = module.PersistentGroundActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, 23,
        actor_hidden_dims=[16], critic_hidden_dims=[16], noise_std_type="log")
    assert policy.act_inference(obs).shape == (2, 23)
    assert policy.actor_obs_normalizer._mean.shape[-1] == 203
    assert policy.critic_obs_normalizer._mean.shape[-1] == 238


def test_gate_rejects_functional_only_or_incomplete_windows_and_preserves_budget():
    spec = importlib.util.spec_from_file_location("persistent_gate", ROOT / "scripts/rsl_rl/ground_persistent_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert sum(lesson["cap"] for lesson in gate.LESSONS) == 24
    assert gate.MAX_STEPS == 4718616576
    data = {"checks": {"function_checks_passed": True}, "functional_only": False, "zero_action_diagnostic": False,
            "metrics": {"trials": 1024, "success_rate": .995, "fall_rate": 0., "unfinished_rate": 0.},
            "groups": {"start_cell": {str(i): {"trials": 20, "success_rate": 1.} for i in range(36)}}}
    assert gate.passes(data)
    assert not gate.passes({**data, "functional_only": True})
    data["metrics"]["unfinished_rate"] = .001
    assert not gate.passes(data)


def test_sampler_cutoff_is_timeout_and_never_hold_success_termination():
    f = functions(TASK / "ground_command_persistent_terms.py", ("sampling_timeout",), {})
    env = SimpleNamespace(clock=torch.tensor([2., 1., 5.]), window_end=torch.tensor([2., 6., 60.]),
                          episode_length_buf=torch.tensor([100, 50, 15000]), max_episode_length=15000)
    assert f["sampling_timeout"](env).tolist() == [True, False, True]
