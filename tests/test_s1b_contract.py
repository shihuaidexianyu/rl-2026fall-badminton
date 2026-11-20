"""Unit tests for frozen S1b rules, shared contract transforms, and ProprioHistory (no Isaac Sim required)."""

from __future__ import annotations

import math

import pytest
import torch
from badmintonlab_game.be2e.obs_layout import ProprioHistory
from badmintonlab_game.skill import contract as C
from badmintonlab_game.skill import s1b


def test_clock_and_delay_steps():
    assert C.PHYSICS_DT * C.DECIMATION == pytest.approx(C.POLICY_DT)
    assert C.delay_steps(0.001) == (10, 40)
    assert C.delay_steps(0.005) == (2, 8)


def test_heading_frame_round_trip():
    yaw = torch.tensor([0.3, -2.0])
    v = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.1, 0.0]])
    h = C.world_to_heading(v, yaw)
    assert torch.allclose(C.heading_to_world(h, yaw), v, atol=1e-6)
    assert torch.allclose(h[:, 2], v[:, 2])
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
    assert torch.allclose(C.world_to_heading(fwd, yaw), torch.tensor([[1.0, 0.0], [1.0, 0.0]]), atol=1e-6)


def test_yaw_from_quat():
    yaw = torch.tensor([0.7])
    quat = torch.stack((torch.cos(yaw / 2), torch.zeros(1), torch.zeros(1), torch.sin(yaw / 2)), -1)
    assert C.yaw_from_quat(quat) == pytest.approx(0.7, abs=1e-6)


def test_serve_height_fault_applies_to_the_serve_only():
    z = torch.tensor([1.10, 1.20, 1.20, 1.29])
    is_serve = torch.tensor([True, True, False, False])
    assert C.serve_height_fault(z, is_serve).tolist() == [False, True, False, False]


def test_history_reset_fill_and_order():
    h = ProprioHistory(2, "cpu")
    q0 = torch.full((2, 23), 0.1)
    h.reset(torch.tensor([0, 1]), q0, torch.zeros(2, 23))
    assert torch.allclose(h.q, q0.expand(2, 2, 23))
    h.push(torch.full((2, 23), 0.2), torch.full((2, 23), 1.0))
    f = h.fields()
    assert torch.allclose(f["hist1_q_rel"], torch.full((2, 23), 0.2))
    assert torch.allclose(f["hist2_q_rel"], q0)
    h.reset(torch.tensor([1]), torch.full((1, 23), -0.3), torch.zeros(1, 23))
    assert torch.allclose(h.q[0, 0], torch.full((23,), 0.2))
    assert torch.allclose(h.q[:, 1], torch.full((2, 23), -0.3))


def test_s1b_time_budget_matches_original_formula():
    d = torch.tensor([0.3, 1.0, 2.0])
    ref = s1b.motion_reference(d)
    expected = torch.where(d <= 1.5, 2 * torch.sqrt(d / 6), d / 3 + 0.5) + 0.34
    assert torch.allclose(ref, expected)
    tight = s1b.time_budget(d, torch.zeros(3, dtype=torch.long), torch.zeros(3))
    assert torch.allclose(tight, torch.ceil(expected * 1.05 / 0.02) * 0.02)


def test_s1b_points_and_targets_stay_in_half_court():
    torch.manual_seed(0)
    start, _ = s1b.points(4096, "cpu")
    lo = torch.tensor((s1b.BOUNDS[0], s1b.BOUNDS[2]))
    hi = torch.tensor((s1b.BOUNDS[1], s1b.BOUNDS[3]))
    assert torch.all(start >= lo) and torch.all(start <= hi)
    target, recovery = s1b.targets(start, s1b.DISTANCE[1], lower=s1b.DISTANCE[0])
    assert not recovery.any()
    assert torch.all(target >= lo - 1e-6) and torch.all(target <= hi + 1e-6)
    dist = (target - start).norm(dim=-1)
    assert dist.min() >= 0.1 - 1e-6 and dist.max() <= 2.0 + 1e-5


def test_s1b_stability_rule():
    ok = s1b.stable_now(
        torch.tensor([0.1, 0.3, 0.1]),
        torch.tensor([0.1, 0.1, 0.1]),
        torch.tensor([0.1, 0.1, 0.1]),
        torch.tensor([-1.0, -1.0, -math.cos(math.radians(20))]),
        torch.tensor([True, True, True]),
        torch.tensor([False, False, False]),
    )
    assert ok.tolist() == [True, False, False]


def test_s1b_summary_and_gate():
    nan = float("nan")
    rows = torch.tensor(
        [
            [1.0, 0.1, 0.1, 2.0, 0.5, 4, 0.5, 1, 0, 1, 0, 0.7, 1.5],
            [1.5, 0.1, 0.1, 2.5, 0.5, 5, 0.6, 1, 0, 1, 90, 0.8, 1.9],
            [0.2, 0.1, 0.2, 1.0, 0.0, 0, 0.0, 1, 0, nan, 0, 0.0, 0.02],
        ]
    )
    out = s1b.summarize(rows)
    assert out["commands"] == 3
    assert out["travel_speed"] == pytest.approx(0.75)
    assert out["deadline_stable_denominator"] == 2
    assert out["acceptance"]["passed"]
