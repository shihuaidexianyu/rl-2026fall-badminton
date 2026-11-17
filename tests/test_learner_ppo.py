"""LearnerPPO time-out bootstrap, LearnerRunner log aggregation and learning-rate sync (doc/21 R2, R3, R8). CPU only."""

from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import (
    LearnerPPO,
    LearnerRunner,
    LearnerVecEnvWrapper,
    load_actor_initialization,
    set_leg_action_std,
)
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

N, DIM, PRIVILEGED, ACTIONS = 6, 103, 6, 23
GROUPS = {"policy": ["policy"], "critic": ["policy", "privileged"]}


def batch(seed):
    generator = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "policy": torch.randn(N, DIM, generator=generator),
            "privileged": torch.randn(N, PRIVILEGED, generator=generator),
        },
        batch_size=[N],
    )


def make_policy():
    return ActorCritic(
        batch(0),
        GROUPS,
        ACTIONS,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )


@pytest.fixture
def alg():
    torch.manual_seed(0)
    algorithm = LearnerPPO(make_policy(), num_learning_epochs=1, num_mini_batches=1, gamma=0.9, device="cpu")
    algorithm.init_storage("rl", N, 4, batch(0), [ACTIONS])
    return algorithm


def test_time_out_bootstraps_with_the_final_observation(alg):
    obs, after, final = batch(1), batch(2), batch(3)  # after: next rally's observation; final: the truncated one's
    alg.act(obs)
    before_value = alg.transition.values.clone().squeeze(-1)
    rewards = torch.arange(N, dtype=torch.float)
    time_outs = torch.tensor([True, False, True, False, False, False])
    dones = torch.tensor([1, 1, 1, 0, 0, 0])
    # process_env_step updates the normalisers with the returned observation first, then values the final one.
    reference = make_policy()
    reference.load_state_dict(alg.policy.state_dict())
    reference.update_normalization(after)
    with torch.no_grad():
        expected_value = reference.evaluate(final).squeeze(-1)

    alg.process_env_step(after, rewards, dones, {"time_outs": time_outs, "final_obs": final})

    stored = alg.storage.rewards[0].squeeze(-1)
    want = rewards + 0.9 * torch.where(time_outs, expected_value, torch.zeros(N))
    assert torch.allclose(stored, want, atol=1e-5)
    # RSL-RL's own PPO would have added gamma * V(s_t), the value before the action.
    assert not torch.allclose(stored, rewards + 0.9 * torch.where(time_outs, before_value, torch.zeros(N)), atol=1e-5)
    assert torch.equal(stored[~time_outs], rewards[~time_outs])


def test_without_time_outs_it_falls_back_to_the_parent(alg):
    rewards = torch.arange(N, dtype=torch.float)
    alg.act(batch(1))
    alg.process_env_step(batch(2), rewards, torch.ones(N), {"time_outs": torch.zeros(N, dtype=torch.bool)})
    assert torch.equal(alg.storage.rewards[0].squeeze(-1), rewards)


class _CapturedLog:
    """Stands in for RSL-RL's ``OnPolicyRunner.log`` and keeps the ``ep_infos`` it was handed."""

    def __init__(self, monkeypatch):
        self.ep_infos = None
        monkeypatch.setattr(LearnerRunner.__bases__[0], "log", lambda runner, locs, *_: self._take(locs))

    def _take(self, locs):
        self.ep_infos = locs["ep_infos"]


@pytest.fixture
def logger(monkeypatch):
    runner = LearnerRunner.__new__(LearnerRunner)
    runner.device = "cpu"
    runner.writer = SimpleNamespace()
    runner.alg = SimpleNamespace(pop_bootstrap=lambda: (0.0, 0))
    return runner, _CapturedLog(monkeypatch)


def test_log_skips_keys_without_samples_and_counts_the_rest(logger):
    runner, captured = logger
    empty = torch.tensor([])
    steps = [
        {"Rally/feed_hit": empty, "Cmd/dv_relative_error": empty, "Rally/length_s": torch.tensor([1.0, 3.0])},
        {"Rally/feed_hit": torch.tensor([1.0, 0.0, 1.0]), "Cmd/dv_relative_error": empty, "Rally/length_s": empty},
        {
            "Rally/feed_hit": empty,
            "Cmd/dv_relative_error": empty,
            "Rally/length_s": torch.tensor([2.0]),
            "Late/key": torch.tensor([5.0]),
        },
    ]
    runner.log({"ep_infos": steps, "it": 0})
    merged = captured.ep_infos[0]
    assert torch.allclose(merged["Rally/feed_hit"], torch.tensor([1.0, 0.0, 1.0]))
    assert "Cmd/dv_relative_error" not in merged  # an empty key would average to NaN
    assert float(merged["Count/Cmd/dv_relative_error"]) == 0.0
    assert float(merged["Count/Rally/feed_hit"]) == 3.0
    assert "Late/key" in merged  # RSL-RL would drop a key that is absent from the first step
    assert float(merged["Rally/length_s"].mean()) == 2.0  # averaged over every step


def test_log_without_any_info_still_reports_the_bootstrap_count(logger):
    runner, captured = logger
    runner.log({"ep_infos": [], "it": 1})
    assert list(captured.ep_infos[0]) == ["Count/Bootstrap/timeouts"]
    assert float(captured.ep_infos[0]["Count/Bootstrap/timeouts"]) == 0.0


def test_episode_event_counts_are_summed_over_all_rollout_steps(logger):
    runner, captured = logger
    steps = [
        {
            "EpisodeCount/movement_ended": torch.tensor([3.0]),
            "EpisodeCount/movement_natural": torch.tensor([1.0]),
            "EpisodeCount/movement_fall": torch.tensor([2.0]),
            "EpisodeCount/movement_final_hold_paid": torch.tensor([1.0]),
            "EpisodeCount/forward_natural": torch.tensor([1.0]),
        },
        {
            "EpisodeCount/movement_ended": torch.tensor([0.0]),
            "EpisodeCount/movement_natural": torch.tensor([0.0]),
            "EpisodeCount/movement_fall": torch.tensor([0.0]),
            "EpisodeCount/movement_final_hold_paid": torch.tensor([0.0]),
            "EpisodeCount/forward_natural": torch.tensor([0.0]),
        },
        {
            "EpisodeCount/movement_ended": torch.tensor([2.0]),
            "EpisodeCount/movement_natural": torch.tensor([2.0]),
            "EpisodeCount/movement_fall": torch.tensor([0.0]),
            "EpisodeCount/movement_final_hold_paid": torch.tensor([1.0]),
            "EpisodeCount/forward_natural": torch.tensor([0.0]),
        },
    ]
    runner.log({"ep_infos": steps, "it": 0})
    merged = captured.ep_infos[0]
    expected = {
        "movement_ended": 5.0,
        "movement_natural": 3.0,
        "movement_fall": 2.0,
        "movement_final_hold_paid": 2.0,
        "forward_natural": 1.0,
    }
    for name, total in expected.items():
        assert torch.equal(merged[f"EpisodeCount/{name}"], torch.tensor([total]))
        assert f"Count/EpisodeCount/{name}" not in merged


def test_bootstrap_is_logged_apart_from_the_reward(alg, logger):
    """The value added to truncated rallies is accumulated by LearnerPPO and reported once per iteration."""
    runner, captured = logger
    runner.alg = alg
    after, final = batch(2), batch(3)
    alg.act(batch(1))
    time_outs = torch.tensor([True, False, True, False, False, False])
    alg.process_env_step(after, torch.zeros(N), torch.ones(N), {"time_outs": time_outs, "final_obs": final})
    stored = alg.storage.rewards[0].squeeze(-1)  # rewards were zero, so this is the bootstrap alone
    assert torch.equal(stored[~time_outs], torch.zeros(int((~time_outs).sum())))
    runner.log({"ep_infos": [], "it": 0})
    merged = captured.ep_infos[0]
    assert float(merged["Count/Bootstrap/timeouts"]) == 2.0
    assert float(merged["Bootstrap/value_per_timeout"]) == pytest.approx(float(stored[time_outs].mean()), abs=1e-5)
    runner.log({"ep_infos": [], "it": 1})  # the accumulator is emptied by every report
    assert float(captured.ep_infos[0]["Count/Bootstrap/timeouts"]) == 0.0


def test_actor_critic_have_103_and_109_inputs(alg):
    assert alg.policy.actor[0].in_features == 103
    assert alg.policy.critic[0].in_features == 109
    obs = batch(123)
    with torch.no_grad():
        assert alg.policy.act_inference(obs).shape == (N, ACTIONS)
        assert alg.policy.evaluate(obs).shape == (N, 1)


def test_stage_initialization_copies_only_actor_and_restores_exact_mean(tmp_path):
    from types import SimpleNamespace

    torch.manual_seed(10)
    source_policy = make_policy()
    source_policy.update_normalization(batch(88))
    source_policy.log_std.data.copy_(torch.linspace(-1.2, -0.4, 23))
    source_policy.eval()
    torch.manual_seed(11)
    destination_policy = make_policy()
    destination = LearnerPPO(destination_policy, learning_rate=3e-4, device="cpu")
    destination_optimizer_state = destination.optimizer.state_dict()["state"].copy()
    critic_before = {key: value.clone() for key, value in destination_policy.critic.state_dict().items()}
    critic_norm_before = destination_policy.critic_obs_normalizer._mean.clone()
    runner = SimpleNamespace(alg=destination, current_learning_iteration=0)
    path = tmp_path / "source.pt"
    torch.save({"model_state_dict": source_policy.state_dict(), "iter": 149}, path)

    info = load_actor_initialization(runner, str(path))
    obs = batch(89)
    with torch.no_grad():
        expected = source_policy.act_inference(obs)
        actual = destination_policy.act_inference(obs)
    assert torch.equal(actual, expected)
    assert torch.equal(destination_policy.log_std, source_policy.log_std)
    assert torch.equal(destination_policy.actor_obs_normalizer._mean, source_policy.actor_obs_normalizer._mean)
    for key, value in destination_policy.critic.state_dict().items():
        assert torch.equal(value, critic_before[key])
    assert torch.equal(destination_policy.critic_obs_normalizer._mean, critic_norm_before)
    assert destination_optimizer_state == {}
    assert destination.optimizer.state_dict()["state"] == {}
    assert destination.learning_rate == pytest.approx(3e-4)
    assert runner.current_learning_iteration == 0
    assert info["source_iteration"] == 149
    assert info["actor_mean_check_samples"] == 8
    assert info["actor_mean_max_abs_error"] == pytest.approx(0.0, abs=1e-7)
    assert info["action_log_std_preservation_max_abs_error"] == 0.0
    assert info["migrated_action_std"] == pytest.approx(source_policy.log_std.exp().tolist())
    assert all("critic" not in key for key in info["transferred"])


def test_r33_leg_std_override_uses_joint_names_preserves_mean_and_other_dimensions():
    parts = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
    leg_names = [f"{part}_{side}" for side in ("Left", "Right") for part in parts]
    joint_names = []
    for index, name in enumerate(leg_names):
        joint_names.append(name)
        if index < 11:
            joint_names.append(f"other_{index}")
    policy = make_policy()
    policy.log_std.data.copy_(torch.linspace(-1.2, -0.4, 23))
    runner = SimpleNamespace(alg=SimpleNamespace(policy=policy))
    observations = batch(202)
    with torch.no_grad():
        mean_before = policy.act_inference(observations)
    source_std = policy.log_std.detach().exp().clone()

    info = set_leg_action_std(runner, joint_names, target_std=0.50)

    after_std = policy.log_std.detach().exp()
    leg = info["leg_joint_indices"]
    non_leg = [index for index in range(23) if index not in leg]
    assert len(leg) == 12
    assert [joint_names[index] for index in leg] == leg_names
    assert torch.allclose(after_std[leg], torch.full((12,), 0.50))
    assert torch.equal(after_std[non_leg], source_std[non_leg])
    with torch.no_grad():
        assert torch.equal(policy.act_inference(observations), mean_before)
    assert info["actor_mean_before_after_max_abs_error"] == 0.0
    assert info["non_leg_std_unchanged"]


def test_r33_gaussian_sampling_log_prob_matches_the_overridden_distribution():
    parts = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
    joint_names = [f"other_{index}" for index in range(11)] + [
        f"{part}_{side}" for side in ("Left", "Right") for part in parts
    ]
    policy = make_policy()
    runner = SimpleNamespace(alg=SimpleNamespace(policy=policy))
    set_leg_action_std(runner, joint_names)
    observations = batch(203)
    with torch.no_grad():
        actions = policy.act(observations)
        actual = policy.get_actions_log_prob(actions)
        mean = policy.act_inference(observations)
        expected = torch.distributions.Normal(mean, policy.log_std.exp()).log_prob(actions).sum(dim=-1)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_full_resume_restores_curriculum_iteration_without_restarting_mixture():
    base = SimpleNamespace(curriculum_iteration=0)
    wrapper = LearnerVecEnvWrapper.__new__(LearnerVecEnvWrapper)
    wrapper.env = SimpleNamespace(unwrapped=base)
    wrapper.curriculum_iteration = 0
    wrapper.rollout_step = 0

    wrapper.set_learning_iteration(50)
    assert wrapper.curriculum_iteration == 50
    assert base.curriculum_iteration == 50
    assert wrapper.rollout_step == 0

    # A later same-stage resume monotonically advances the same curriculum;
    # constructing the new process does not put A1 back into its initial mix.
    wrapper.set_learning_iteration(75)
    assert wrapper.curriculum_iteration == 75
    assert base.curriculum_iteration == 75

    # The next rollout advances from the restored update, rather than from an
    # episode counter in the new process.
    base.reward_buf = torch.zeros(1)
    base.learner_ball_obs = lambda: torch.zeros(1, 6)
    wrapper.num_envs = 1
    wrapper.num_actions = 23
    wrapper.clip_actions = None
    wrapper.obs_columns = torch.arange(103)
    wrapper.num_steps_per_env = 24
    wrapper.rollout_step = 23
    wrapper.env.step = lambda _: (
        {"player_0": torch.zeros(1, 103)},
        {"rally_resolved": torch.zeros(1, dtype=torch.bool), "time_out": torch.zeros(1, dtype=torch.bool)},
    )
    wrapper.step(torch.zeros(1, 23))
    assert wrapper.curriculum_iteration == 76
    assert base.curriculum_iteration == 76
    assert wrapper.rollout_step == 0


def test_load_keeps_the_saved_learning_rate(alg, tmp_path):
    class Probe(LearnerRunner):
        def __init__(self):
            self.alg = alg

    alg.optimizer.param_groups[0]["lr"] = 3.3e-4
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": alg.policy.state_dict(),
            "optimizer_state_dict": alg.optimizer.state_dict(),
            "iter": 7,
            "infos": None,
        },
        path,
    )
    alg.learning_rate = alg.optimizer.param_groups[0]["lr"] = 1e-3  # a fresh run starts from the constructor value
    probe = Probe()
    probe.load(str(path))
    assert alg.optimizer.param_groups[0]["lr"] == pytest.approx(3.3e-4, rel=1e-9)
    assert alg.learning_rate == pytest.approx(3.3e-4, rel=1e-9)  # the adaptive schedule starts from this attribute
    assert probe.current_learning_iteration == 7
