"""Real PPO updates: reward direction, actor/critic separation and GAE boundaries."""

import importlib.util
from pathlib import Path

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
