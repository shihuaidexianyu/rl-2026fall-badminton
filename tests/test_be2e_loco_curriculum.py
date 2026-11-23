"""Regression coverage for Stage 1's per-environment curriculum boundaries."""

import pytest
import torch
from badmintonlab_game.be2e.loco_curriculum import LocoCurriculum
from badmintonlab_game.be2e.rewards import directional_cap
from badmintonlab_game.be2e.telemetry import aggregate_rollout_logs


def settle(ladder, ids, evidence, *, moving=None, clean=None):
    ids = torch.tensor(ids)
    reliable = torch.ones(len(ids), dtype=torch.bool)
    return ladder.settle(
        ids,
        torch.tensor(evidence),
        moving=reliable if moving is None else torch.tensor(moving),
        clean=reliable if clean is None else torch.tensor(clean),
    )


def test_promotion_uses_a_full_local_window_and_both_categories():
    ladder = LocoCurriculum(3, "cpu", 0, 2, replay_prob=0.0)
    for goal_evidence in (1, 2, 1, 2, 1, 0, 0):
        settle(ladder, [0, 1], [goal_evidence, 1])
    assert ladder.level.tolist() == [0, 0, 0]

    metrics = settle(ladder, [0, 1], [0, 1])
    assert metrics["LocoCurriculum/L0_promoted_count"] == 1
    assert metrics["LocoCurriculum/L0_frontier_samples"] == 2
    assert ladder.level.tolist() == [1, 0, 0]
    assert ladder.highest_passed.tolist() == [0, -1, -1]
    assert ladder.ep_level.tolist() == [0, 0, 0]
    ladder.sample(torch.tensor([0]))
    assert ladder.ep_level.tolist() == [1, 0, 0]
    assert (ladder.window[0] == -1).all()
    assert (ladder.window[1] == 1).all()


def test_fallback_never_drops_l1_to_l0_and_drops_l2_to_l1_only_on_frontier():
    ladder = LocoCurriculum(3, "cpu", 0, 2, replay_prob=1.0)
    ladder.seed_levels(torch.tensor([2, 1, 2]), torch.tensor([-1, 0, 1]))
    ladder.sample(torch.tensor([0, 1]))
    assert ladder.is_replay.tolist() == [False, True, False]
    for _ in range(4):
        metrics = settle(ladder, [0, 1, 2], [1, 1, 0], moving=[True, True, False], clean=[False] * 3)
    assert ladder.level.tolist() == [1, 1, 2]
    assert ladder.ep_level.tolist() == [2, 0, 2]
    assert metrics["LocoCurriculum/L2_fallback_count"] == 1
    assert metrics["LocoCurriculum/L2_frontier_pass"] == 0
    assert metrics["LocoCurriculum/L0_replay_samples"] == 1
    assert metrics["LocoCurriculum/L0_replay_pass"] == 0
    assert metrics["LocoCurriculum/L2_idle_samples"] == 1
    assert metrics["LocoCurriculum/L2_idle_pass"] == 0
    assert (ladder.window == -1).all()


def test_l1_never_falls_back_to_l0_even_after_repeated_frontier_failures():
    ladder = LocoCurriculum(1, "cpu", 1, 2, replay_prob=0.0)
    for _ in range(10):
        metrics = settle(ladder, [0], [0])
    assert ladder.level.item() == 1
    assert metrics["LocoCurriculum/L1_fallback_count"] == 0


def test_fallback_on_low_pass_rate_from_l2_without_four_consecutive_failures():
    ladder = LocoCurriculum(1, "cpu", 2, 2, replay_prob=0.0)
    for evidence in (0, 0, 1, 0, 0, 2, 0):
        settle(ladder, [0], [evidence])
    assert ladder.level.item() == 2
    settle(ladder, [0], [0])
    assert ladder.level.item() == 1


def test_resume_preserves_evidence_and_transfer_resamples_the_level_mix():
    ladder = LocoCurriculum(4, "cpu", 0, 2, replay_prob=0.0)
    ladder.seed_levels(torch.tensor([1, 2, 1, 2]), torch.tensor([0, 1, 0, 1]))
    for evidence in (1, 2, 1, 2, 0, 0, 1):
        settle(ladder, [0], [evidence])
    state = ladder.state_dict()

    resumed = LocoCurriculum(4, "cpu", 0, 2, replay_prob=0.0)
    resumed.load_state_dict(state)
    settle(resumed, [0], [2])
    assert resumed.level.tolist() == [2, 2, 1, 2]
    assert resumed.highest_passed.tolist() == [1, 1, 0, 1]
    assert ladder.level.tolist() == [1, 2, 1, 2]

    resized = LocoCurriculum(2, "cpu", 0, 2, replay_prob=0.0)
    with pytest.raises(ValueError, match="--reset_curriculum_on_resize"):
        resized.load_state_dict(state)
    resized.load_state_dict(state, allow_resize=True)
    assert resized.level.tolist() == [0, 0]
    resized.load_state_dict(state, transfer=True)
    assert resized.level.tolist() == [1, 2]
    assert resized.highest_passed.tolist() == [0, 1]
    assert (resized.window == -1).all()


def test_per_level_rollout_rates_and_counts_use_sample_denominators():
    ladder = LocoCurriculum(4, "cpu", 0, 2, replay_prob=0.0)
    metrics = aggregate_rollout_logs([settle(ladder, [0], [1]), settle(ladder, [1, 2, 3], [0, 0, 0])], "cpu")
    assert metrics["LocoCurriculum/L0_frontier_samples"] == 4
    assert metrics["LocoCurriculum/L0_frontier_pass"] == 0.25
    assert "LocoCurriculum/L1_frontier_pass" not in metrics


def test_directional_cap_broadcasts_per_environment_limits():
    directions = torch.tensor([[1.0, 0], [0, 1.0], [-1.0, 0]])
    caps = torch.tensor([[0.85, 0.55, 0.45], [2.0, 1.5, 1.3], [2.8, 2.2, 2.0]])
    torch.testing.assert_close(directional_cap(directions, caps), torch.tensor([0.85, 1.5, 2.0]))
    torch.testing.assert_close(directional_cap(directions, caps[0]), caps[0])
