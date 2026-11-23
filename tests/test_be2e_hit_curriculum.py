"""Stage 2A/2B curriculum evidence, episode boundaries and checkpoint regressions."""

import pytest
import torch
from badmintonlab_game.be2e.hit_curriculum import RALLY, RECEIVE, SERVE, HitCurriculum
from badmintonlab_game.be2e.telemetry import aggregate_rollout_logs


def finish(ladder, env_id, task, passed=True, fallen=False, steps=10):
    return ladder.settle(
        torch.tensor([env_id]),
        torch.tensor([task]),
        torch.tensor([passed]),
        torch.tensor([fallen]),
        torch.tensor([steps]),
    )


def test_2a_requires_distinct_serve_and_receive_evidence_and_no_recent_fall():
    ladder = HitCurriculum(3, "cpu", 0, 8, 400)
    for _ in range(8):
        for env_id in (0, 1, 2):
            finish(ladder, env_id, RECEIVE)
    finish(ladder, 2, RECEIVE, fallen=True)
    for _ in range(3):
        for env_id in (0, 1, 2):
            finish(ladder, env_id, SERVE)
    assert ladder.level.tolist() == [0, 0, 0]
    finish(ladder, 1, SERVE, passed=False)
    finish(ladder, 2, SERVE)
    metrics = finish(ladder, 0, SERVE)
    assert metrics["Hit2ABCurriculum/L0_promoted_count"] == 1
    assert ladder.level.tolist() == [1, 0, 0]
    assert ladder.highest_passed.tolist() == [0, -1, -1]
    assert ladder.ep_level.tolist() == [0, 0, 0]
    assert (ladder.returns[0] == -1).all() and (ladder.serves[0] == -1).all()


def test_2b_expands_after_full_window_with_single_and_rally_passes():
    ladder = HitCurriculum(2, "cpu", 1, 8, 400)
    for _ in range(8):
        finish(ladder, 0, RECEIVE)
    assert ladder.level.tolist() == [1, 1]
    metrics = finish(ladder, 0, RALLY)
    assert metrics["Hit2ABCurriculum/L1_frontier_rally_pass"] == 1
    assert ladder.level.tolist() == [2, 1]
    assert ladder.ep_level.tolist() == [1, 1]


def test_replay_is_reported_and_fallback_and_bridge_updates_are_per_environment(monkeypatch):
    ladder = HitCurriculum(2, "cpu", 0, 8, 400)
    ladder.seed(torch.tensor([2, 2]), torch.tensor([0, 0]), 100)
    draws = iter((torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.0])))
    monkeypatch.setattr(torch, "rand", lambda *_args, **_kwargs: next(draws))
    ladder.sample(torch.arange(2))
    assert ladder.ep_level.tolist() == [0, 2]
    torch.testing.assert_close(ladder.ep_bridge, torch.tensor([1.0, 0.75]))
    for _ in range(4):
        replay = finish(ladder, 0, RECEIVE, passed=False)
        failure = finish(ladder, 1, RALLY, passed=False)
    assert replay["Hit2ABCurriculum/L0_replay_receive_pass"] == 0
    assert failure["Hit2ABCurriculum/L2_fallback_count"] == 1
    assert ladder.level.tolist() == [2, 1]
    assert ladder.highest_passed.tolist() == [0, 0]
    assert ladder.ep_level.tolist() == [0, 2]
    assert ladder.bridge_elapsed.tolist() == [100, 140]
    torch.testing.assert_close(ladder.ep_bridge, torch.tensor([1.0, 0.75]))


def test_resume_keeps_partial_evidence_and_rollout_rates_are_sample_weighted():
    source = HitCurriculum(3, "cpu", 0, 8, 400)
    for _ in range(4):
        finish(source, 0, SERVE)
    for _ in range(7):
        finish(source, 0, RECEIVE)
    restored = HitCurriculum(3, "cpu", 0, 8, 400)
    restored.load_state_dict(source.state_dict())
    good = finish(restored, 0, RECEIVE)
    bad = restored.settle(
        torch.tensor([1, 2]),
        torch.tensor([RECEIVE] * 2),
        torch.tensor([False] * 2),
        torch.tensor([False] * 2),
        torch.tensor([10] * 2),
    )
    metrics = aggregate_rollout_logs([good, bad], "cpu")
    assert restored.level.tolist() == [1, 0, 0]
    assert metrics["Hit2ABCurriculum/L0_frontier_receive_samples"] == 3
    assert metrics["Hit2ABCurriculum/L0_frontier_receive_pass"].item() == pytest.approx(1 / 3)
    resized = HitCurriculum(1, "cpu", 0, 8, 400)
    with pytest.raises(ValueError, match="reset_curriculum_on_resize"):
        resized.load_state_dict(source.state_dict())
    resized.load_state_dict(source.state_dict(), allow_resize=True)
    assert resized.level.item() == 0 and (resized.returns == -1).all()
