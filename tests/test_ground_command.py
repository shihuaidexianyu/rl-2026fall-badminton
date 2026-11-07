"""地面指令接口的离线回归：边界、因果性、迁移及截断语义。"""

import ast
import importlib.util
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"


def load(name):
    spec = importlib.util.spec_from_file_location(name, TASK / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


curriculum = load("ground_command_curriculum")
interface = load("ground_command_interface")
sampling = load("ground_command_sampling")
policy_module = load("ground_command_policy")


def make_policy(critic_dim=237):
    obs = TensorDict({"policy": torch.zeros(2, 202), "critic": torch.zeros(2, critic_dim)}, [2])
    cls = policy_module.GroundActorCritic if critic_dim == 237 else policy_module.ActorCritic
    return cls(obs, {"policy": ["policy"], "critic": ["critic"]}, 23,
               actor_hidden_dims=[32, 16], critic_hidden_dims=[32, 16],
               actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log")


def test_budget_knots_and_empty_intervals():
    distance = torch.tensor(curriculum.DISTANCE_KNOTS).repeat(3)
    categories = torch.arange(3).repeat_interleave(9)
    actual = curriculum.bootstrap_budget(distance, categories)
    torch.testing.assert_close(actual, torch.tensor(curriculum.BOOTSTRAP_BUDGETS).flatten())
    mid = curriculum.bootstrap_budget(torch.tensor([.375]), torch.tensor([0]))
    torch.testing.assert_close(mid, torch.tensor([.9]))
    assert math.isnan(curriculum.calibrated_intervals(19.8)[2][0])
    assert curriculum.calibrated_intervals(8.)[2] == (16., 20.)
    torch.testing.assert_close(curriculum.motion_time(torch.tensor([0., 1.5, 3.])), torch.tensor([0., 1., 1.5]))


def test_sampling_preserves_distance_and_covers_court():
    generator = torch.Generator().manual_seed(921)
    start, cells = sampling.court_points(12000, "cpu", generator)
    assert cells.unique().numel() == 36
    assert bool(((start[:, 0] >= -6.35) & (start[:, 0] <= -.35) & (start[:, 1].abs() <= 2.24)).all())
    start = torch.cat((start, torch.tensor([[-6.35, -2.24], [-.35, 2.24]])))
    targets, _ = sampling.target_from_start(start, .49, .51, generator)
    distances = (targets - start).norm(dim=-1)
    assert float(distances.min()) >= .49 - 1e-6
    assert float(distances.max()) <= .51 + 1e-6
    assert bool(((targets[:, 0] >= -6.35) & (targets[:, 0] <= -.35) & (targets[:, 1].abs() <= 2.24)).all())
    with pytest.raises(RuntimeError):
        sampling.target_from_start(torch.tensor([[-3., 0.]]), 10., 11., generator)


def test_mixed_distance_sampler_keeps_both_declared_ranges_and_ratio():
    start = torch.tensor([[-3., 0.]]).repeat(12000, 1)
    generator = torch.Generator().manual_seed(777)
    target, _ = sampling.target_from_start_mixed(start, .5, 1., .5, generator=generator)
    distance = (target - start).norm(dim=-1)
    short = (distance >= .25) & (distance <= .5)
    main = (distance > .5) & (distance <= 1.)
    assert abs(float(short.float().mean()) - .5) < .02
    assert bool((short | main).all())
    assert float(distance.min()) >= .25 - 1e-6 and float(distance.max()) <= 1. + 1e-6
    with pytest.raises(ValueError, match="混合概率"):
        sampling.target_from_start_mixed(start[:1], 0., 1., 1.5)


def test_frontend_rejects_stale_packets_and_resets_new_task():
    frontend = interface.CommandFrontend(1, "cpu")
    ids = torch.tensor([0])
    packet = torch.ones(1, 10)
    assert frontend.receive(ids, packet, torch.tensor([4]), torch.tensor([1.])).all()
    assert not frontend.receive(ids, packet * 100, torch.tensor([3]), torch.tensor([2.])).any()
    assert not frontend.receive(ids, packet * 100, torch.tensor([4]), torch.tensor([.5])).any()
    torch.testing.assert_close(frontend.value, packet)
    frontend.receive(ids, packet * 2, torch.tensor([4]), torch.tensor([2.]))
    frontend.advance(.02)
    assert 1 < float(frontend.value[0, 0]) < 2
    frontend.receive(ids, packet * 3, torch.tensor([5]), torch.tensor([0.]))
    torch.testing.assert_close(frontend.value, packet * 3)
    frontend.reset(ids)
    assert frontend.task_id.item() == -1 and not frontend.value.any()


def test_fixed_scale_and_real_checkpoint_equivalent_transfer():
    torch.manual_seed(891)
    old, new = make_policy(207), make_policy()
    with torch.no_grad():
        for normalizer in (old.actor_obs_normalizer, old.critic_obs_normalizer):
            normalizer._mean.uniform_(-3, 3)
            normalizer._std.uniform_(.02, 3)
    scale, bias = interface.observation_affine()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "old.pt"
        torch.save({"model_state_dict": old.state_dict(), "iter": 5728}, path)
        original = path.read_bytes()
        report = policy_module.transfer_checkpoint(new, path, scale, bias)
        assert original == path.read_bytes()
    assert report["actor_max_abs_error_cpu"] <= 1e-5
    raw = torch.randn(128, 202)
    with torch.no_grad():
        expected = old.act_inference(TensorDict({"policy": raw}, [128]))
        actual = new.act_inference(TensorDict({"policy": raw * scale + bias}, [128]))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert not new.critic[0].weight[:, 207:].any()
    normalizer = policy_module.FixedChannelNormalization(202)
    normalizer.update(torch.ones(10, 202))
    torch.testing.assert_close(normalizer(raw), raw)
    assert float(scale[197]) == pytest.approx(1 / 15)


def test_timeout_uses_terminal_critic_and_does_not_double_bootstrap():
    policy = make_policy()
    algorithm = policy_module.GroundPPO(policy, gamma=.9, learning_rate=3e-4)
    algorithm.learning_rate = 1.
    assert algorithm.learning_rate == 1e-3
    algorithm.learning_rate = 0.
    assert algorithm.learning_rate == 1e-5
    policy.evaluate = lambda obs: obs["critic"][:, :1]
    obs = TensorDict({"policy": torch.zeros(2, 202), "critic": torch.ones(2, 237) * -500}, [2])
    extras = {"time_outs": torch.tensor([True, False]), "ground_terminal_ids": torch.tensor([0]),
              "ground_terminal_critic": torch.ones(1, 237) * 7}
    with patch.object(PPO, "process_env_step") as parent:
        algorithm.process_env_step(obs, torch.tensor([1., 2.]), torch.tensor([True, True]), extras)
    torch.testing.assert_close(parent.call_args.args[1], torch.tensor([7.3, 2.]))
    assert "time_outs" not in parent.call_args.args[3]
    assert "time_outs" in extras


def test_move_recovery_and_timeout_cannot_claim_success():
    # 直接执行生产计分函数，输入独立构造的三条传感器/时间快照。
    tree = ast.parse((TASK / "ground_command_env.py").read_text())
    method = next(node for node in next(node for node in tree.body if isinstance(node, ast.ClassDef)).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_update_task")
    namespace = {"torch": torch, "gt": SimpleNamespace(fallen=lambda env: torch.zeros(3, dtype=torch.bool))}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "ground_reward", "exec"), namespace)
    def sensor(force):
        values = torch.tensor(force).float()
        return SimpleNamespace(data=SimpleNamespace(net_forces_w=values, force_matrix_w=values.unsqueeze(2).clone()))
    env = SimpleNamespace(
        robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(3, 3), root_lin_vel_w=torch.zeros(3, 3),
              root_ang_vel_w=torch.zeros(3, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(3, 1))),
        frontend=SimpleNamespace(value=torch.zeros(3, 10)), scene=None,
        stable_time=torch.tensor([.58, 0., .58]), step_dt=.02, task_kind=torch.ones(3, dtype=torch.long),
        clock=torch.full((3,), 1.3), deadline=torch.ones(3), initial_distance=torch.ones(3),
        previous_potential=torch.ones(3), ready_seen=torch.ones(3, dtype=torch.bool),
        hold_good_steps=torch.ones(3), hold_total_steps=torch.ones(3), deadline_scored=torch.ones(3, dtype=torch.bool),
        bad_condition_steps=torch.zeros(3, 6),
        deadline_ready=torch.ones(3, dtype=torch.bool), episode_length_buf=torch.tensor([65, 65, 1500]),
        max_episode_length=1500, task_done=torch.zeros(3, dtype=torch.bool), task_reward_integral=torch.zeros(3),
        cfg=SimpleNamespace(task_scale=1., s0_start_angular_weight=0.))
    class Scene:
        env_origins = torch.zeros(3, 3)
        sensors = {"feet_contact": sensor([[[0, 0, 10]]] * 3),
                   "racket_ground_contact_0": sensor([[[0, 0, 0]]] * 3)}
    env.scene = Scene()
    # 非地面接触即使很大，也不能被标作撑地。
    env.scene.sensors["racket_ground_contact_0"].data.net_forces_w[:] = 100
    success, *_ = namespace["_update_task"](env)
    assert success.tolist() == [True, False, False]
    torch.testing.assert_close(env.task_reward_integral, torch.tensor([8., -4., -4.]))
    env.stable_time[:] = .58
    env.scene.sensors["racket_ground_contact_0"].data.force_matrix_w[1, 0, 0, 2] = 5
    success, *_ = namespace["_update_task"](env)
    assert success.tolist() == [True, False, False]
    # 99/100过关，98/100仍失败；恢复后的合格步仍获连续反馈。
    env.scene.sensors["racket_ground_contact_0"].data.force_matrix_w[:] = 0
    env.task_kind[:] = 0
    env.clock[:] = 2
    env.deadline[:] = 2
    env.hold_good_steps[:] = torch.tensor([98., 97., 99.])
    env.hold_total_steps[:] = 99
    env.deadline_scored[:] = False
    success, *_ = namespace["_update_task"](env)
    assert success.tolist() == [True, False, False]
    assert float(env.task_reward_integral[0]) > 5
    # 起步奖励只改变连续反馈，不改变严格成功判据；控制组权重为0。
    env.clock[:] = .02
    env.deadline[:] = 2.
    env.deadline_scored[:] = False
    env.robot.data.root_ang_vel_w[:, 0] = .6
    env.cfg.s0_start_angular_weight = .25
    env.hold_good_steps[:] = 0
    env.hold_total_steps[:] = 0
    namespace["_update_task"](env)
    shaped = env.task_reward_integral.clone()
    env.cfg.s0_start_angular_weight = 0.
    env.hold_good_steps[:] = 0
    env.hold_total_steps[:] = 0
    namespace["_update_task"](env)
    plain = env.task_reward_integral.clone()
    torch.testing.assert_close(plain - shaped, torch.full((3,), .02 / .1 * .25 * ((.6 - .35) / .15) ** 2))
    env.robot.data.root_ang_vel_w[:, 0] = 0
    assert float(env.task_reward_integral[1]) < .08
    env.clock[:] = 1
    env.hold_good_steps[:] = 0
    env.hold_total_steps[:] = 50
    namespace["_update_task"](env)
    assert bool((env.task_reward_integral > 0).all())


def test_hold_semantic_migration_preserves_actor_and_resets_exploration_after_load():
    policy = make_policy()
    algorithm = policy_module.GroundPPO(policy)
    cfg = SimpleNamespace(action_std_min=.02, action_std_max=.10, critic_interface_version="hold_history_v1")
    obs = TensorDict({"policy": torch.randn(2, 202)}, [2])
    with torch.no_grad():
        before = policy.act_inference(obs).clone()
        policy.log_std.fill_(math.log(.602))
    with pytest.raises(ValueError, match="语义不兼容"):
        policy_module.prepare_hold_revision(algorithm, cfg, "legacy_zero_history")
    report = policy_module.prepare_hold_revision(algorithm, cfg, "legacy_zero_history", True, .06)
    torch.testing.assert_close(policy.act_inference(obs), before, atol=0, rtol=0)
    assert not policy.critic[0].weight[:, [224, 232]].any()
    assert report["migrated_columns"] == [224, 232]
    torch.testing.assert_close(policy.log_std.exp(), torch.full((23,), .06))
    with torch.no_grad():
        policy.log_std[:2] = torch.tensor([-100., 100.])
    policy_module.clamp_action_std(policy)
    torch.testing.assert_close(policy.log_std.exp()[:2], torch.tensor([.02, .10]))
    with pytest.raises(ValueError, match="重复清零"):
        policy_module.prepare_hold_revision(algorithm, cfg, "hold_history_v1", True)
