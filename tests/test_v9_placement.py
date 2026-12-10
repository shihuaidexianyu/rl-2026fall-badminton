"""Simulator-free tests for V9 dynamic outgoing-shot placement rewards."""

from __future__ import annotations

import pytest
import torch
from badmintonlab_game.be2e_v3.rewards import dynamic_placement_reward, outgoing_shot_quality_reward


def _placement(
    land_xy: list[list[float]],
    opponent_xy: list[list[float]],
    *,
    opponent_vel_xy: list[list[float]] | None = None,
    t_land: list[float] | None = None,
    contact_z: float = 1.30,
    tilt_rad: list[float] | float = 0.0,
    eligible: list[bool] | None = None,
    clean_legal: list[bool] | None = None,
    landed: list[bool] | None = None,
    net_clearance: list[float] | float = 0.20,
    placement_bonus: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    land = torch.tensor(land_xy, dtype=torch.float32).reshape(-1, 2)
    opponent = torch.tensor(opponent_xy, dtype=torch.float32).reshape(-1, 2)
    n = land.shape[0]
    velocity = torch.zeros_like(opponent) if opponent_vel_xy is None else torch.tensor(opponent_vel_xy).float()
    flight_time = torch.ones(n) if t_land is None else torch.tensor(t_land).float()
    contact = torch.full((n,), contact_z, dtype=torch.float32)
    tilt = torch.as_tensor(tilt_rad).float().expand(n)
    is_eligible = torch.ones(n, dtype=torch.bool) if eligible is None else torch.tensor(eligible).bool()
    is_clean = torch.ones(n, dtype=torch.bool) if clean_legal is None else torch.tensor(clean_legal).bool()
    has_landed = torch.ones(n, dtype=torch.bool) if landed is None else torch.tensor(landed).bool()
    clearance = torch.as_tensor(net_clearance).float().expand(n)
    shot_info = {
        "land_xy": land,
        "t_land": flight_time,
        "landed": has_landed,
        "clean_legal": is_clean,
        "net_clearance": clearance,
    }
    return dynamic_placement_reward(
        shot_info,
        opponent,
        velocity,
        contact,
        tilt,
        is_eligible,
        placement_bonus=placement_bonus,
    )


def test_dynamic_placement_prefers_far_against_front_and_near_against_back() -> None:
    land_xy = [[1.0, 0.0], [6.0, 0.0]]

    front_reward, front_info = _placement(land_xy, [[0.8, 0.0], [0.8, 0.0]])
    back_reward, back_info = _placement(land_xy, [[6.0, 0.0], [6.0, 0.0]])

    assert front_reward[1] > front_reward[0]
    assert back_reward[0] > back_reward[1]
    assert front_info["d_open"][1] > front_info["d_open"][0]
    assert back_info["d_open"][0] > back_info["d_open"][1]
    assert front_info["near_mask"].tolist() == [True, False]
    assert front_info["far_mask"].tolist() == [False, True]
    assert front_info["near_rate"].item() == pytest.approx(0.5)
    assert front_info["far_rate"].item() == pytest.approx(0.5)


def test_dynamic_placement_prefers_opposite_lateral_side_and_mirrors() -> None:
    reward, info = _placement(
        [[2.8, 1.8], [2.8, -1.8]],
        [[4.0, 1.2], [4.0, 1.2]],
        t_land=[1.2, 1.2],
    )
    mirrored_reward, mirrored_info = _placement(
        [[2.8, -1.8], [2.8, 1.8]],
        [[4.0, -1.2], [4.0, -1.2]],
        t_land=[1.2, 1.2],
    )

    assert reward[1] > reward[0]
    assert info["lateral_mask"].tolist() == [False, True]
    assert info["lateral_rate"].item() == pytest.approx(0.5)
    torch.testing.assert_close(reward, mirrored_reward)
    torch.testing.assert_close(info["d_open"], mirrored_info["d_open"])
    torch.testing.assert_close(info["placement_score"], mirrored_info["placement_score"])


def test_dynamic_placement_values_shorter_flight_through_required_speed() -> None:
    reward, info = _placement(
        [[4.0, 0.0], [4.0, 0.0]],
        [[1.0, 0.0], [1.0, 0.0]],
        t_land=[1.6, 0.7],
    )

    assert info["v_req"][1] > info["v_req"][0]
    assert info["placement_score"][1] > info["placement_score"][0]
    assert reward[1] > reward[0]
    expected_slow = max(float(info["d_open"][0]) - 0.85, 0.0) / (1.6 - 0.15)
    assert info["v_req"][0].item() == pytest.approx(expected_slow, rel=1e-6)


def test_dynamic_placement_zeroes_illegal_serve_fallen_and_ineligible_samples() -> None:
    reward, info = _placement(
        [[3.0, 0.0]] * 7,
        [[5.0, 1.0]] * 7,
        clean_legal=[False, True, True, True, True, True, True],
        landed=[True, False, True, True, True, True, True],
        eligible=[True, True, False, False, False, True, True],
        tilt_rad=[0.0, 0.0, 0.0, 0.0, 0.0, 1.05, 0.0],
    )

    # Samples: illegal, unlanded, serve, fallen, otherwise ineligible, excessive tilt, legal control.
    assert reward[:6].tolist() == pytest.approx([0.0] * 6)
    assert reward[6] > 0.0
    assert info["eligible"].tolist() == [False, False, False, False, False, True, True]


def test_dynamic_placement_defensive_contact_and_boundary_gates() -> None:
    reward, _ = _placement(
        [[3.0, 0.0]] * 5,
        [[5.0, 1.0]] * 5,
        contact_z=0.60,
    )
    assert reward.count_nonzero().item() == 0

    # Vary contact height directly to check the continuous 0.75--1.30 m gate.
    land = torch.tensor([[3.0, 0.0]] * 4)
    shot_info = {
        "land_xy": land,
        "t_land": torch.ones(4),
        "landed": torch.ones(4, dtype=torch.bool),
        "clean_legal": torch.ones(4, dtype=torch.bool),
        "net_clearance": torch.full((4,), 0.20),
    }
    contact_reward, _ = dynamic_placement_reward(
        shot_info,
        torch.tensor([[5.0, 1.0]] * 4),
        torch.zeros((4, 2)),
        torch.tensor([0.75, 1.00, 1.30, 1.60]),
        torch.zeros(4),
        torch.ones(4, dtype=torch.bool),
        placement_bonus=1.0,
    )
    assert contact_reward[0] == 0.0
    assert 0.0 < contact_reward[1] < contact_reward[2]
    assert contact_reward[2].item() == pytest.approx(contact_reward[3].item())

    edge_reward, _ = _placement([[6.60, 0.0], [3.0, 2.50]], [[5.0, 1.0], [5.0, -1.0]])
    net_reward, _ = _placement([[3.0, 0.0], [3.0, 0.0]], [[5.0, 1.0]] * 2, net_clearance=[0.0, 0.12])
    assert edge_reward.max().item() > 0.0
    assert net_reward[0] == 0.0 and net_reward[1] > 0.0


def test_dynamic_placement_empty_zero_time_default_and_invalid_bonus() -> None:
    empty_reward, empty_info = _placement([], [])
    assert empty_reward.shape == (0,)
    assert empty_info["d_open"].shape == (0,)
    for key in ("near_rate", "far_rate", "lateral_rate"):
        assert empty_info[key].shape == ()
        assert empty_info[key].item() == 0.0

    reward, info = _placement(
        [[0.4, -2.45], [3.0, 0.0]],
        [[0.4, -2.45], [1.0, 0.0]],
        t_land=[0.0, 0.0],
        placement_bonus=0.0,
    )
    assert reward.count_nonzero().item() == 0
    for key in ("d_open", "v_req", "placement_score"):
        assert torch.isfinite(info[key]).all()
    assert info["d_open"][0] == 0.0 and info["v_req"][0] == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        _placement([[3.0, 0.0]], [[5.0, 1.0]], placement_bonus=-0.1)


def test_outgoing_rollout_info_preserves_legacy_rewards_and_flags() -> None:
    pos = torch.tensor(
        [
            [-2.8, 0.2, 1.0],
            [-2.8, 0.0, 0.9],
            [-2.5, 1.4, 1.1],
            [-2.8, 0.0, 1.0],
        ]
    )
    vel = torch.tensor([[11.0, -0.3, 7.5], [12.0, 0.0, 0.5], [9.5, 8.5, 5.5], [1.0, 0.0, 1.0]])
    reward, info = outgoing_shot_quality_reward(
        pos,
        vel,
        clean_shot_bonus=0.06,
        net_margin_m=0.16,
        net_margin_coef=-0.10,
        side_margin_m=0.30,
        base_margin_m=0.30,
        out_margin_coef=-0.10,
        own_side_coef=-0.10,
    )

    # Values captured before adding diagnostics; rollout and all legacy outputs must remain unchanged.
    assert reward.tolist() == pytest.approx([0.06, -0.225, -0.1295833737, -0.10], abs=1e-6)
    assert info["clean_legal"].tolist() == [True, False, False, False]
    assert info["will_net_fault"].tolist() == [False, True, False, False]
    assert info["will_out_fault"].tolist() == [False, False, True, False]
    assert info["will_own_side"].tolist() == [False, False, False, True]
    assert info["land_xy"].shape == (4, 2)
    assert info["t_land"].shape == (4,)
    assert info["landed"].tolist() == [True, False, False, True]
    assert info["t_land"][0] > 0.0 and info["t_land"][3] > 0.0
    assert info["land_xy"][0, 0] > 0.15 and info["land_xy"][3, 0] <= 0.0
    assert info["net_clearance"][0] > 0.0 and info["net_clearance"][1] < 0.0

    empty_reward, empty_info = outgoing_shot_quality_reward(torch.empty((0, 3)), torch.empty((0, 3)))
    assert empty_reward.shape == (0,)
    assert empty_info["land_xy"].shape == (0, 2)
    for key in ("t_land", "landed", "net_clearance"):
        assert empty_info[key].shape == (0,)
