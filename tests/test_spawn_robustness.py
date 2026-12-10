from __future__ import annotations

import math

import pytest
import torch
from badmintonlab_game.be2e_v2.spawn_robustness import (
    ROBUST_RECEIVE_SPAWN_X,
    ROBUST_RECEIVE_SPAWN_Y,
    ROBUST_SERVE_SPAWN_X,
    ROBUST_SERVE_SPAWN_Y,
    sample_role_aware_spawn,
)


def test_role_aware_spawn_separates_server_and_receiver() -> None:
    initial_hitter = torch.tensor([0, 1, 0, 1])
    x, y, yaw = sample_role_aware_spawn(initial_hitter, 0)

    server = initial_hitter == 0
    receiver = ~server
    assert x[server].min() >= ROBUST_SERVE_SPAWN_X[0]
    assert x[server].max() <= ROBUST_SERVE_SPAWN_X[1]
    assert x[receiver].min() >= ROBUST_RECEIVE_SPAWN_X[0]
    assert x[receiver].max() <= ROBUST_RECEIVE_SPAWN_X[1]
    assert y[server].min() >= ROBUST_SERVE_SPAWN_Y[0]
    assert y[server].max() <= ROBUST_SERVE_SPAWN_Y[1]
    assert y[receiver].min() >= ROBUST_RECEIVE_SPAWN_Y[0]
    assert y[receiver].max() <= ROBUST_RECEIVE_SPAWN_Y[1]
    assert yaw.shape == initial_hitter.shape


def test_side_one_is_exact_180_degree_mirror_with_same_random_stream() -> None:
    initial_hitter = torch.tensor([0, 1, 0, 1])
    torch.manual_seed(91)
    left = sample_role_aware_spawn(initial_hitter, 0)
    torch.manual_seed(91)
    right = sample_role_aware_spawn(1 - initial_hitter, 1)

    torch.testing.assert_close(right[0], -left[0])
    torch.testing.assert_close(right[1], -left[1])
    torch.testing.assert_close(right[2], left[2] + math.pi)


def test_empty_spawn_and_invalid_inputs_are_explicit() -> None:
    empty = sample_role_aware_spawn(torch.zeros(0, dtype=torch.long), 0)
    assert all(value.shape == (0,) for value in empty)
    with pytest.raises(ValueError, match="side"):
        sample_role_aware_spawn(torch.zeros(1, dtype=torch.long), 2)
    with pytest.raises(ValueError, match="Invalid spawn bounds"):
        sample_role_aware_spawn(torch.zeros(1, dtype=torch.long), 0, serve_x=(1.0, -1.0))


def test_curriculum_reaches_full_serve_box_monotonically() -> None:
    from badmintonlab_game.be2e_v2.spawn_robustness import (
        ROBUST_SERVE_SPAWN_YAW,
        SERVE_CURRICULUM_LAST_STAGE,
        curriculum_serve_bounds,
    )

    previous = curriculum_serve_bounds(0)
    assert previous == ((-2.74, -2.66), (0.54, 0.62), (-0.03, 0.03))
    for stage in range(1, SERVE_CURRICULUM_LAST_STAGE + 1):
        current = curriculum_serve_bounds(stage)
        for (lo, hi), (prev_lo, prev_hi) in zip(current, previous, strict=True):
            assert 0 <= prev_lo - lo <= 0.100001
            assert 0 <= hi - prev_hi <= 0.100001
        previous = current
    assert previous == (ROBUST_SERVE_SPAWN_X, ROBUST_SERVE_SPAWN_Y, ROBUST_SERVE_SPAWN_YAW)


def test_promotion_requires_64_completed_serves_and_strictly_above_95_percent() -> None:
    from badmintonlab_game.be2e_v2.spawn_robustness import ServeSpawnCurriculum

    curriculum = ServeSpawnCurriculum()
    curriculum.observe(50, 48)
    assert curriculum.stage == 0 and curriculum.attempts == 50
    curriculum.observe(30, 28)
    assert curriculum.stage == 0 and curriculum.attempts == 0
    curriculum.observe(64, 61)
    assert curriculum.stage == 1 and curriculum.attempts == curriculum.clean == 0
