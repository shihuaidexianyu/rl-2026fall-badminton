"""New-data motion reward and discriminator must survive real PPO updates and resume."""

import copy
from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.motion_prior import MotionPriorPPO
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict


def make_algorithm(attach=True, **kwargs):
    torch.manual_seed(1632)
    obs = TensorDict({"policy": torch.zeros(2, 3), "critic": torch.zeros(2, 4)}, batch_size=[2])
    policy = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 1,
        actor_hidden_dims=[8], critic_hidden_dims=[8], activation="elu", init_noise_std=.2,
        noise_std_type="log", actor_obs_normalization=False, critic_obs_normalization=False,
    )
    algorithm = MotionPriorPPO(
        policy, action_std_min=.02, action_std_max=1.2, max_learning_rate=1e-3,
        num_learning_epochs=1, num_mini_batches=1, learning_rate=1e-4,
        entropy_coef=0., desired_kl=None, schedule="fixed", gamma=.9, lam=.8,
        motion_prior_epochs=1, motion_prior_mini_batches=2, motion_prior_batch_size=4,
        **kwargs,
    )
    algorithm.init_storage("rl", 2, 1, obs, [1])
    if attach:
        algorithm.attach_motion_prior(torch.tensor([[0., 0.], [.1, .2], [.2, .3], [.3, .4]]))
    current = torch.tensor([[0., 0.], [.5, -.5]])
    algorithm.motion_prior_env = SimpleNamespace(motion_prior_features=lambda: current)
    return algorithm, obs, current


def rollout(algorithm, obs, active=None, terminal=False):
    if active is None:
        active = torch.tensor([True, True])
    following = torch.tensor([[.1, .2], [.6, -.4]])
    extras = {
        "terminal_ids": torch.empty(0, dtype=torch.long),
        "motion_prior_next": following,
        "motion_prior_active": active,
    }
    with torch.inference_mode():
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.tensor([1., -1.]), torch.full((2,), terminal), extras)
        algorithm.compute_returns(obs)
    return following, extras


def test_bounded_reward_is_gated_and_scaled_once_by_control_dt():
    algorithm, _, _ = make_algorithm(motion_prior_reward_weight=.5, motion_prior_dt=.02)
    for parameter in algorithm.motion_prior_discriminator.parameters():
        parameter.data.zero_()
    algorithm.motion_prior_discriminator[-1].bias.data.fill_(1.)
    pairs = algorithm.motion_prior_expert_pairs[:2]
    reward = algorithm.motion_prior_reward(pairs, torch.tensor([True, False]))
    torch.testing.assert_close(reward, torch.tensor([.01, 0.]))
    reward = algorithm.motion_prior_reward(pairs, torch.tensor([.5, .25]))
    torch.testing.assert_close(reward, torch.tensor([.005, .0025]))
    algorithm.motion_prior_discriminator[-1].bias.data.fill_(-2.)
    assert algorithm.motion_prior_reward(pairs, torch.ones(2, dtype=torch.bool)).eq(0).all()


def test_terminal_transition_uses_explicit_reset_before_feature_not_new_observation():
    algorithm, obs, current = make_algorithm()
    previous = current.clone()
    following, extras = rollout(algorithm, obs, active=torch.tensor([True, False]), terminal=True)
    pair = algorithm._motion_prior_pairs[0]
    torch.testing.assert_close(pair[:, :2], previous)
    torch.testing.assert_close(pair[:, 2:], following)
    # Simulate the environment's reset cache changing after process_env_step.
    current.fill_(99.)
    following.fill_(88.)
    torch.testing.assert_close(pair, torch.tensor([[0., 0., .1, .2], [.5, -.5, .6, -.4]]))
    assert "motion_prior_next" in extras and "motion_prior_active" in extras
    assert algorithm.storage.dones[0, :, 0].all()
    assert algorithm.storage.rewards[0, 1, 0] == -1.  # Holding transition receives no prior reward.


def test_real_discriminator_and_actor_update_with_regular_rollout_tensors():
    algorithm, obs, _ = make_algorithm()
    rollout(algorithm, obs)
    before = [parameter.detach().clone() for parameter in algorithm.motion_prior_discriminator.parameters()]
    actor_before = [parameter.detach().clone() for parameter in algorithm.policy.actor.parameters()]
    losses = algorithm.update()
    assert any(not torch.equal(a, b) for a, b in zip(before, algorithm.motion_prior_discriminator.parameters(), strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, algorithm.policy.actor.parameters(), strict=True))
    assert losses["motion_prior_active_fraction"] == 1.
    assert losses["motion_prior_reward_per_step"] > 0
    assert losses["motion_prior_gradient_penalty"] >= 0
    assert algorithm.motion_prior_updates == algorithm.ppo_updates == 1
    assert algorithm.teacher is None and algorithm.teacher_optimizer is None and algorithm.teacher_updates == 0
    assert not algorithm._motion_prior_pairs
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())


def test_no_motion_prior_training_or_reward_on_standing_rollout():
    algorithm, obs, _ = make_algorithm()
    rollout(algorithm, obs, active=torch.zeros(2, dtype=torch.bool))
    before = copy.deepcopy(algorithm.motion_prior_discriminator.state_dict())
    losses = algorithm.update()
    assert losses["motion_prior_active_fraction"] == losses["motion_prior_reward_per_step"] == 0.
    assert algorithm.motion_prior_updates == 0
    assert not algorithm.motion_prior_optimizer.state
    for name, parameter in algorithm.motion_prior_discriminator.state_dict().items():
        torch.testing.assert_close(parameter, before[name])


def test_fractional_stop_gate_trains_only_positive_transitions_and_scales_reward():
    algorithm, obs, _ = make_algorithm()
    for parameter in algorithm.motion_prior_discriminator.parameters():
        parameter.data.zero_()
    algorithm.motion_prior_discriminator[-1].bias.data.fill_(1.)
    rollout(algorithm, obs, active=torch.tensor([.25, 0.]))
    torch.testing.assert_close(algorithm.storage.rewards[0, :, 0], torch.tensor([1.0025, -1.]))
    losses = algorithm.update()
    assert losses["motion_prior_active_fraction"] == .5
    assert losses["motion_prior_gate_mean"] == .125
    assert algorithm.motion_prior_updates == 1


def test_prior_training_state_round_trip_and_reset_keep_resume_semantics():
    original, obs, _ = make_algorithm()
    rollout(original, obs)
    original.update()
    state = copy.deepcopy(original.training_state_dict())
    restored, _, _ = make_algorithm()
    restored.load_training_state_dict(state)
    assert restored.motion_prior_updates == original.motion_prior_updates == 1
    assert restored.ppo_updates == 1 and restored.teacher_updates == 0
    for name, value in original.motion_prior_discriminator.state_dict().items():
        torch.testing.assert_close(restored.motion_prior_discriminator.state_dict()[name], value)
    first = next(iter(original.motion_prior_optimizer.state.values()))
    second = next(iter(restored.motion_prior_optimizer.state.values()))
    torch.testing.assert_close(first["step"], second["step"])
    torch.testing.assert_close(first["exp_avg"], second["exp_avg"])
    parameters = copy.deepcopy(restored.motion_prior_discriminator.state_dict())
    restored.reset_training_state()
    assert restored.motion_prior_updates == restored.ppo_updates == restored.teacher_updates == 0
    assert not restored.motion_prior_optimizer.state
    for name, value in restored.motion_prior_discriminator.state_dict().items():
        torch.testing.assert_close(value, parameters[name])
    no_optimizer, _, _ = make_algorithm()
    no_optimizer.load_training_state_dict(state, load_optimizer=False)
    assert no_optimizer.motion_prior_updates == 1 and not no_optimizer.motion_prior_optimizer.state


def test_invalid_or_different_reference_and_old_teacher_are_rejected():
    algorithm, obs, _ = make_algorithm(attach=False)
    with pytest.raises(RuntimeError, match="attach_motion_prior"):
        algorithm.act(obs)
    with pytest.raises(ValueError, match="finite"):
        algorithm.attach_motion_prior(torch.tensor([[float("nan"), 0.], [0., 0.]]))
    with pytest.raises(ValueError, match="old-policy"):
        make_algorithm(teacher_learning_rate=1e-4)
    original, obs, _ = make_algorithm()
    rollout(original, obs)
    original.update()
    state = copy.deepcopy(original.training_state_dict())
    state["motion_prior"]["expert_pairs"][0, 0] = 100.
    restored, _, _ = make_algorithm()
    with pytest.raises(ValueError, match="differs"):
        restored.load_training_state_dict(state)


def test_missing_reset_before_feature_fails_instead_of_using_reset_observation():
    algorithm, obs, _ = make_algorithm()
    with torch.inference_mode():
        algorithm.act(obs)
        with pytest.raises(KeyError, match="motion_prior_next"):
            algorithm.process_env_step(obs, torch.zeros(2), torch.ones(2), {
                "terminal_ids": torch.empty(0, dtype=torch.long), "motion_prior_active": torch.ones(2, dtype=torch.bool),
            })
