"""Real PPO updates: reward direction, actor/critic separation and GAE boundaries."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

SPEC = importlib.util.spec_from_file_location("pipeline_update_policy", Path(__file__).resolve().parents[1] / "code/policy.py")
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


def algorithm():
    torch.manual_seed(44124)
    obs = TensorDict({"policy": torch.zeros(2, 3), "critic": torch.zeros(2, 4)}, batch_size=[2])
    network = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 1,
        actor_hidden_dims=[8], critic_hidden_dims=[8], activation="elu", init_noise_std=.2,
        noise_std_type="log", actor_obs_normalization=False, critic_obs_normalization=False,
    )
    with torch.no_grad():
        network.critic[-1].weight.zero_()
        network.critic[-1].bias.zero_()
    alg = POLICY.PipelinePPO(
        network, action_std_min=.02, action_std_max=1.2, max_learning_rate=1e-3,
        num_learning_epochs=1, num_mini_batches=1, learning_rate=1e-4,
        entropy_coef=0., desired_kl=None, schedule="fixed", gamma=.9, lam=.8,
    )
    alg.init_storage("rl", 2, 1, obs, [1])
    return alg, obs


def enable_teacher(alg):
    alg.teacher = SimpleNamespace(
        action=torch.tensor([[.25], [-.25]]),
        mask=torch.ones(2, dtype=torch.bool),
        joint_weight=torch.ones(1),
    )
    alg.teacher_learning_rate = 1e-3
    alg.teacher_iterations = 3
    alg.teacher_optimizer = torch.optim.Adam(alg.policy.actor.parameters(), lr=alg.teacher_learning_rate)


def populate(alg, obs, reward_sign=1.):
    with torch.inference_mode():
        alg.act(obs)
        actions = alg.policy.action_mean + torch.tensor([[.2], [-.2]])
        alg.transition.actions = actions
        alg.transition.actions_log_prob = alg.policy.get_actions_log_prob(actions).detach()
        alg.process_env_step(obs, reward_sign * torch.tensor([2., -1.]), torch.ones(2),
                             {"terminal_ids": torch.empty(0, dtype=torch.long)})
        alg.compute_returns(obs)


def test_real_ppo_increases_probability_of_rewarded_action_and_updates_critic():
    for sign in (1., -1.):
        alg, obs = algorithm()
        populate(alg, obs, reward_sign=sign)
        before = alg.policy.act_inference(obs).detach().clone()
        value_before = alg.policy.evaluate(obs).detach().clone()
        losses = alg.update()
        after = alg.policy.act_inference(obs).detach()
        value_after = alg.policy.evaluate(obs).detach()
        # Same observation, opposite actions: reversing rewards must reverse
        # the policy update, with no entropy contribution or shared critic layers.
        assert ((after - before) * sign > 0).all()
        assert ((value_after - value_before) * sign > 0).all()
        assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
        assert all(int(state["step"]) == 1 for state in alg.optimizer.state.values())


def test_zero_advantage_leaves_actor_and_std_unchanged_while_critic_learns():
    alg, obs = algorithm()
    populate(alg, obs)
    with torch.inference_mode():
        alg.storage.advantages.zero_()
    before = {name: parameter.detach().clone() for name, parameter in alg.policy.named_parameters()}
    alg.update()
    critic_changed = False
    for name, parameter in alg.policy.named_parameters():
        if name.startswith("critic."):
            critic_changed |= not torch.equal(parameter, before[name])
        else:
            assert torch.equal(parameter, before[name]), name
    assert critic_changed


def test_critic_warmup_freezes_actor_and_std_then_releases_them():
    alg, obs = algorithm()
    alg.critic_warmup_iterations = 2
    rate = alg.learning_rate
    for update in range(3):
        populate(alg, obs)
        before = {name: parameter.detach().clone() for name, parameter in alg.policy.named_parameters()}
        losses = alg.update()
        actor_changed = critic_changed = False
        for name, parameter in alg.policy.named_parameters():
            changed = not torch.equal(parameter, before[name])
            if name.startswith("critic."):
                critic_changed |= changed
            else:
                actor_changed |= changed
            assert parameter.requires_grad, name
        assert critic_changed
        # 前两次只训 critic：actor、标准差和学习率都不动；第三次恢复正常 PPO
        assert actor_changed == (update == 2)
        assert losses["critic_warmup"] == float(update < 2)
        assert alg.learning_rate == rate
    # 冻结期间 actor 参数没有梯度，Adam 不为它们建状态，预热结束时动量从零开始
    actor_steps = [int(alg.optimizer.state[p]["step"]) for n, p in alg.policy.named_parameters() if not n.startswith("critic.")]
    assert actor_steps and all(step == 1 for step in actor_steps)


def test_critic_warmup_freezes_bc_and_does_not_consume_its_schedule():
    alg, obs = algorithm()
    enable_teacher(alg)
    alg.critic_warmup_iterations = 1
    populate(alg, obs)
    before = {name: parameter.detach().clone() for name, parameter in alg.policy.named_parameters()}
    losses = alg.update()
    assert losses["critic_warmup"] == 1.0
    assert "teacher_learning_rate" not in losses
    assert alg.ppo_updates == 1
    assert alg.teacher_updates == 0
    assert not alg.teacher_optimizer.state
    for name, parameter in alg.policy.named_parameters():
        if not name.startswith("critic."):
            assert torch.equal(parameter, before[name]), name
    populate(alg, obs)
    losses = alg.update()
    assert losses["critic_warmup"] == 0.0
    assert alg.ppo_updates == 2
    assert alg.teacher_updates == 1
    assert alg.teacher_optimizer.state


def test_training_state_round_trip_restores_progress_and_teacher_optimizer():
    alg, obs = algorithm()
    enable_teacher(alg)
    populate(alg, obs)
    alg.update()
    state = copy.deepcopy(alg.training_state_dict())
    restored, _ = algorithm()
    enable_teacher(restored)
    restored.load_training_state_dict(state)
    assert restored.ppo_updates == alg.ppo_updates == 1
    assert restored.teacher_updates == alg.teacher_updates == 1
    original_state = next(iter(alg.teacher_optimizer.state.values()))
    restored_state = next(iter(restored.teacher_optimizer.state.values()))
    torch.testing.assert_close(restored_state["step"], original_state["step"])
    torch.testing.assert_close(restored_state["exp_avg"], original_state["exp_avg"])
    restored.reset_training_state()
    assert restored.ppo_updates == restored.teacher_updates == 0
    assert not restored.teacher_optimizer.state


def test_runner_places_algorithm_state_in_checkpoint_infos(tmp_path, monkeypatch):
    alg, obs = algorithm()
    enable_teacher(alg)
    alg.sampler = None
    populate(alg, obs)
    alg.update()
    runner = object.__new__(POLICY.PipelineRunner)
    runner.alg = alg
    monkeypatch.setattr(
        POLICY.OnPolicyRunner, "save", lambda self, path, infos: Path(path).write_bytes(b"checkpoint")
    )
    runner.save(tmp_path / "model_1.pt")
    assert (tmp_path / "model_1.pt").read_bytes() == b"checkpoint"
    saved_infos = None

    def capture_save(self, path, infos):
        nonlocal saved_infos
        saved_infos = infos
        Path(path).write_bytes(b"checkpoint")

    monkeypatch.setattr(POLICY.OnPolicyRunner, "save", capture_save)
    runner.save(tmp_path / "model_2.pt")
    assert saved_infos["algorithm_state"]["ppo_updates"] == 1
    assert saved_infos["algorithm_state"]["teacher_updates"] == 1
    assert saved_infos["algorithm_state"]["teacher_optimizer_state_dict"] is not None

    restored, _ = algorithm()
    enable_teacher(restored)
    restored.sampler = None
    resumed = object.__new__(POLICY.PipelineRunner)
    resumed.alg = restored
    monkeypatch.setattr(POLICY.OnPolicyRunner, "load", lambda self, *args, **kwargs: saved_infos)
    resumed.load("unused", restore_rng=False)
    assert restored.ppo_updates == restored.teacher_updates == 1
    assert restored.teacher_optimizer.state


def test_reward_diagnostics_are_averaged_per_rollout_without_changing_rewards():
    alg, obs = algorithm()
    diagnostics = {
        "raw": torch.tensor([1.0, -2.0]),
        "used": torch.tensor([1.0, 0.0]),
        "clip_delta": torch.tensor([0.0, 2.0]),
        "clip_active": torch.tensor([False, True]),
    }
    extras = {"reward_diagnostics": diagnostics, "terminal_ids": torch.empty(0, dtype=torch.long)}
    rewards = torch.tensor([1.0, 0.0])
    with patch.object(POLICY.PPO, "process_env_step") as parent:
        alg.process_env_step(obs, rewards, torch.zeros(2), extras)
    forwarded = parent.call_args.args
    torch.testing.assert_close(forwarded[1], rewards)
    assert "reward_diagnostics" not in forwarded[3]
    assert "reward_diagnostics" in extras  # 环境持有的字典不被就地修改
    populate(alg, obs)
    losses = alg.update()
    assert losses["reward/raw"] == -0.5
    assert losses["reward/used"] == 0.5
    assert losses["reward/clip_delta"] == 1.0
    assert losses["reward/clip_active"] == 0.5
    populate(alg, obs)
    losses = alg.update()
    assert not any(name.startswith("reward/") for name in losses)


def test_gae_stops_at_done_and_keeps_rollout_end_bootstrap():
    alg, obs = algorithm()
    alg.init_storage("rl", 2, 3, obs, [1])
    storage = alg.storage
    storage.rewards[:, :, 0] = torch.tensor([[1., 1.], [2., 2.], [999., 3.]])
    storage.values[:, :, 0] = torch.tensor([[10., 0.], [20., 0.], [30., 0.]])
    storage.dones[:, :, 0] = torch.tensor([[0, 0], [1, 0], [0, 0]])
    storage.compute_returns(torch.tensor([[40.], [4.]]), .9, .8, normalize_advantage=False)
    # The 999 reward belongs to the next episode, so the preceding terminal
    # return is exactly 2; the other environment continues across the rollout.
    expected = torch.tensor([[6.04, 5.86144], [2., 6.752], [1035., 6.6]])
    torch.testing.assert_close(storage.returns[:, :, 0], expected)


def test_each_ppo_update_advances_the_lesson_sampler_once():
    alg, obs = algorithm()
    calls = []
    alg.sampler = type("Sampler", (), {"advance": lambda self: calls.append(1)})()
    populate(alg, obs)
    alg.update()
    assert calls == [1]


def test_training_entry_point_uses_the_runner_that_owns_the_sampler_and_checkpoints():
    import ast

    source = (Path(__file__).resolve().parents[1] / "code/train.py").read_text()
    called = {
        node.func.id for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    # 普通 OnPolicyRunner 不会推进选课器，也不保存选课状态和随机流
    assert "PipelineRunner" in called and "install_saved_config" in called
    assert "OnPolicyRunner" not in called
