"""Stage changes must keep learned prior weights through the real runner load path."""

import copy
from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.motion_prior import MotionPriorPPO
from badmintonlab_game.policy import PipelineRunner
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict


def make_runner(seed):
    torch.manual_seed(seed)
    obs = TensorDict({"policy": torch.zeros(2, 3), "critic": torch.zeros(2, 4)}, batch_size=[2])
    policy = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 1,
        actor_hidden_dims=[8], critic_hidden_dims=[8], activation="elu", init_noise_std=.2,
        noise_std_type="log", actor_obs_normalization=False, critic_obs_normalization=False,
    )
    algorithm = MotionPriorPPO(
        policy, action_std_min=.02, action_std_max=1.2, max_learning_rate=1e-3,
        num_learning_epochs=1, num_mini_batches=1, learning_rate=2e-4,
        entropy_coef=0., desired_kl=None, schedule="fixed", gamma=.9, lam=.8,
        motion_prior_epochs=1, motion_prior_mini_batches=1, motion_prior_batch_size=4,
    )
    algorithm.init_storage("rl", 2, 1, obs, [1])
    algorithm.attach_motion_prior(torch.tensor([[0., 0.], [.1, .2], [.2, .3], [.3, .4]]))
    algorithm.motion_prior_env = SimpleNamespace(
        motion_prior_features=lambda: torch.tensor([[0., 0.], [.5, -.5]]),
    )
    algorithm.sampler = None
    runner = object.__new__(PipelineRunner)
    runner.alg = algorithm
    runner.current_learning_iteration = 4
    runner.logger_type = "tensorboard"
    runner.disable_logs = True
    runner.tot_timesteps = 64
    runner.tot_time = 2.
    return runner, obs


def train_once(runner, obs):
    algorithm = runner.alg
    with torch.inference_mode():
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.tensor([1., -1.]), torch.zeros(2), {
            "terminal_ids": torch.empty(0, dtype=torch.long),
            "motion_prior_next": torch.tensor([[.1, .2], [.6, -.4]]),
            "motion_prior_active": torch.ones(2, dtype=torch.bool),
        })
        algorithm.compute_returns(obs)
    algorithm.update()


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_nested_equal(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("reset_training_state", [False, True])
@pytest.mark.parametrize("load_optimizer", [False, True])
def test_runner_restores_learned_motion_prior_before_optional_stage_reset(
    tmp_path, reset_training_state, load_optimizer,
):
    original, obs = make_runner(1632)
    prior_before = copy.deepcopy(original.alg.motion_prior_discriminator.state_dict())
    train_once(original, obs)
    assert any(not torch.equal(value, prior_before[name])
               for name, value in original.alg.motion_prior_discriminator.state_dict().items())
    assert original.alg.optimizer.state and original.alg.motion_prior_optimizer.state
    original.alg.learning_rate = .000123
    for group in original.alg.optimizer.param_groups:
        group["lr"] = original.alg.learning_rate
    checkpoint = tmp_path / "trained.pt"
    original.save(checkpoint)

    restored, _ = make_runner(4711)
    configured_rate = restored.alg.learning_rate
    restored.load(checkpoint, load_optimizer=load_optimizer, restore_rng=False,
                  reset_training_state=reset_training_state)

    assert_nested_equal(restored.alg.policy.state_dict(), original.alg.policy.state_dict())
    assert_nested_equal(restored.alg.motion_prior_discriminator.state_dict(),
                        original.alg.motion_prior_discriminator.state_dict())
    for name in ("mean", "std", "expert_pairs"):
        assert_nested_equal(getattr(restored.alg, f"motion_prior_{name}"),
                            getattr(original.alg, f"motion_prior_{name}"))
    assert restored.alg.ppo_updates == restored.alg.motion_prior_updates == (0 if reset_training_state else 1)
    assert restored.alg.teacher_updates == 0
    assert restored.current_learning_iteration == original.current_learning_iteration
    assert restored.tot_timesteps == original.tot_timesteps
    assert restored.tot_time == original.tot_time
    if load_optimizer:
        # PPO Adam is restored even when the auxiliary schedule/Adam restarts.
        assert_nested_equal(restored.alg.optimizer.state_dict(), original.alg.optimizer.state_dict())
        assert restored.alg.learning_rate == original.alg.learning_rate
    else:
        assert not restored.alg.optimizer.state
        assert restored.alg.learning_rate == configured_rate
    if load_optimizer and not reset_training_state:
        assert_nested_equal(restored.alg.motion_prior_optimizer.state_dict(),
                            original.alg.motion_prior_optimizer.state_dict())
    else:
        assert not restored.alg.motion_prior_optimizer.state


@pytest.mark.parametrize("load_optimizer", [False, True])
def test_legacy_runner_checkpoint_without_algorithm_state_can_start_new_stage(tmp_path, load_optimizer):
    original, obs = make_runner(1632)
    train_once(original, obs)
    checkpoint = tmp_path / "legacy.pt"
    original.save(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved["infos"].pop("algorithm_state")
    torch.save(saved, checkpoint)

    restored, _ = make_runner(4711)
    initial_prior = copy.deepcopy(restored.alg.motion_prior_discriminator.state_dict())
    restored.load(checkpoint, load_optimizer=load_optimizer, restore_rng=False, reset_training_state=True)
    assert_nested_equal(restored.alg.policy.state_dict(), original.alg.policy.state_dict())
    assert_nested_equal(restored.alg.motion_prior_discriminator.state_dict(), initial_prior)
    assert restored.alg.ppo_updates == restored.alg.motion_prior_updates == 0
    assert not restored.alg.motion_prior_optimizer.state
    assert bool(restored.alg.optimizer.state) == load_optimizer
