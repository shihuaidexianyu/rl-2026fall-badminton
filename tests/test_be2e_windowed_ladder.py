"""Regression tests for per-environment decisions and mid-window checkpoint restores."""

import pytest
import torch
from badmintonlab_game.be2e.ball_feeder import sample_incoming_feed
from badmintonlab_game.be2e.skill_ladder import PerEnvSkillLadder, SkillLadderCfg, skill_level_sample_metrics
from badmintonlab_game.be2e.telemetry import aggregate_rollout_logs


def _attempt(ladder, env_id=0, *, success=True, second=False, rally=False, fallen=False, replay=False):
    ids = torch.tensor([env_id])
    ladder.sample_episode_levels(ids)
    if replay:
        assert ladder.is_replay[env_id]
    ladder.episode_drill[ids] = int(second)
    sign = 1.0 if second else -1.0
    data = dict(
        net_clear=True,
        missed=not success,
        fault=False,
        fallen=fallen,
        land_err=0.5,
        peak_speed=2.40,
        contact_y_h=0.30 * sign,
        contact_yaw_abs=0.30,
        contact_face_nx=-0.85 * sign,
        arc_command=0.8 * sign,
        actual_net_z=2.60 + 0.84 * sign,
        flight_s=0.90 + 0.36 * sign,
        chase_initial_dist=3.4,
        chase_progress=1.5,
        rally_complete=True,
        rally=rally,
    )
    return bool(
        ladder.update(ids, uses_tempo_arc=True, **{key: torch.tensor([value]) for key, value in data.items()})[0]
    )


def test_promotion_requires_recent_coverage_and_only_advances_the_settling_environment():
    ladder = PerEnvSkillLadder(2, "cpu", SkillLadderCfg(mode="windowed", replay_prob=0.0))
    for _ in range(8):
        assert _attempt(ladder)
    assert ladder.level.tolist() == [0, 0]
    assert _attempt(ladder, second=True)
    assert ladder.level.tolist() == [1, 0]
    assert ladder.highest_passed.tolist() == [0, -1]
    assert ladder.ep_level.tolist() == [0, 0]
    assert ladder.window_size.tolist() == [0, 0]
    for i in range(8):
        assert _attempt(ladder, second=bool(i % 2))
    assert ladder.level.tolist() == [2, 0]


@pytest.mark.parametrize(
    "results, next_level", [([False, True] * 3 + [True, True], 2), ([False, True] * 2 + [True] * 4, 3)]
)
def test_promotion_threshold_uses_the_full_window(results, next_level):
    ladder = PerEnvSkillLadder(1, "cpu", SkillLadderCfg(mode="windowed", replay_prob=0.0), init_level=2)
    for success in results[:-1]:
        _attempt(ladder, success=success)
        assert ladder.level.item() == 2
    _attempt(ladder, success=results[-1])
    assert ladder.level.item() == next_level


@pytest.mark.parametrize("results", [[False] * 4, [False, False, True, False, False, True, False, False]])
def test_fallback_preserves_mastery_but_clears_evidence(results):
    ladder = PerEnvSkillLadder(1, "cpu", SkillLadderCfg(mode="windowed", replay_prob=0.0), init_level=2)
    for result in results:
        assert _attempt(ladder, success=result) == result
    assert ladder.level.item() == 1
    assert ladder.highest_passed.item() == 1
    assert not ladder.window_pass.any()
    assert ladder.fail_streak.item() == 0


def test_replay_isolated_and_l4_mastery_requires_multi_rally_passes():
    ladder = PerEnvSkillLadder(1, "cpu", SkillLadderCfg(mode="windowed", replay_prob=1.0), init_level=4)
    assert not _attempt(ladder, success=False, fallen=True, replay=True)
    assert ladder.ep_level.item() < 4
    assert ladder.catastrophic_failures.item() == 1
    assert ladder.window_size.item() == ladder.fail_streak.item() == 0
    ladder.cfg = SkillLadderCfg(mode="windowed", replay_prob=0.0)
    for _ in range(8):
        assert _attempt(ladder)
    assert ladder.highest_passed.item() == 3
    assert _attempt(ladder, rally=True)
    assert ladder.highest_passed.item() == 3
    assert _attempt(ladder, rally=True)
    assert ladder.highest_passed.item() == 4


def test_checkpoint_restores_partial_window_and_migrates_legacy_levels():
    cfg = SkillLadderCfg(mode="windowed", replay_prob=0.0)
    ladder = PerEnvSkillLadder(1, "cpu", cfg)
    for i in range(7):
        _attempt(ladder, second=bool(i % 2))
    state = ladder.state_dict()
    restored = PerEnvSkillLadder(1, "cpu", cfg)
    assert restored.load_state_dict(state)
    assert restored.window_size.item() == 7
    assert _attempt(restored) and restored.level.item() == 1
    assert state["window_size"].item() == 7
    legacy = PerEnvSkillLadder(1, "cpu", init_level=3)
    assert restored.load_state_dict(legacy.state_dict())
    assert restored.level.item() == 3 and restored.highest_passed.item() == 2
    assert restored.window_size.item() == 0 and not restored.window_pass.any()


def test_lateral_feeder_and_transition_count_aggregation():
    robot_xy = torch.tensor([[-3.5, 0.0]]).repeat(32, 1)
    side = torch.tensor([-1, 1]).repeat(16)
    heading = torch.linspace(-0.18, 0.18, 32)
    feed = sample_incoming_feed(
        robot_xy,
        (0.25, 1.30),
        (0.90, 1.95),
        (0.55, 1.72),
        dist_min_per_env=torch.full((32,), 0.25),
        dist_max_per_env=torch.full((32,), 1.30),
        lateral_heading=heading,
        lateral_side=side,
        generator=torch.Generator().manual_seed(17),
    )
    dx, dy = (feed["target"][:, :2] - robot_xy).T
    assert ((dy * heading.cos() - dx * heading.sin()) * side >= 0.12).all()

    metrics = skill_level_sample_metrics(
        torch.tensor([0, 1, 1]),
        passed=torch.tensor([False, False, True]),
        is_replay=torch.tensor([False, False, True]),
        events={"fallback": torch.tensor([False, True, False])},
    )
    summed = aggregate_rollout_logs([metrics, metrics], "cpu")
    assert summed["Skill/L1_fallback_count"] == 2
    assert summed["Skill/L1_frontier_pass"] == 0.0 and summed["Skill/L1_replay_pass"] == 1.0
