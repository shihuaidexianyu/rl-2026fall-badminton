"""LearnerPPO time-out bootstrap, LearnerRunner log aggregation and learning-rate sync (doc/21 R2, R3, R8). CPU only."""

from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerPPO, LearnerRunner
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

N, DIM, ACTIONS = 6, 103, 23
GROUPS = {"policy": ["policy"], "critic": ["policy"]}


def batch(seed):
    generator = torch.Generator().manual_seed(seed)
    return TensorDict({"policy": torch.randn(N, DIM, generator=generator)}, batch_size=[N])


def make_policy():
    return ActorCritic(
        batch(0),
        GROUPS,
        ACTIONS,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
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
