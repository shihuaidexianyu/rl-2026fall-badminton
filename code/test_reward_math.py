"""Reward objectives and physics boundaries, without the simulator."""

import math

import pytest
import torch
from reward_math import (
    command_potential,
    outgoing_net_crossing,
    potential_progress,
    racket_reference,
    stability_cost,
    velocity_change_score,
)


def test_discounted_potential_cannot_pay_for_different_paths_or_delays():
    gamma, alpha = 0.995, 0.5
    returns = []
    for path in ((-0.6, -0.1, -0.8, 0.0), (-0.6, -0.9, -0.9, -0.8, -0.2, 0.0), (-0.6, -0.6, 0.0)):
        phi = torch.tensor(path, dtype=torch.float64)
        done = torch.zeros(len(path) - 1, dtype=torch.bool)
        done[-1] = True
        rewards = potential_progress(phi[:-1], phi[1:], done, gamma, alpha)
        returns.append(sum(gamma**i * r for i, r in enumerate(rewards)))
    assert torch.allclose(torch.stack(returns), torch.full((3,), 0.3, dtype=torch.float64))


def test_timeout_preserves_potential_while_true_terminal_zeros_it():
    before, after = torch.tensor([-0.6, -0.6]), torch.tensor([-0.4, -0.4])
    reward = potential_progress(before, after, torch.tensor([False, True]), 0.995, 0.5)
    assert reward.tolist() == pytest.approx([0.101, 0.3])


def test_swing_reference_intercepts_at_correct_box_center_and_has_consistent_velocity():
    ball = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
    normal = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    speed = torch.tensor([3.0], dtype=torch.float64)
    p, v = racket_reference(ball, normal, speed, torch.zeros(1, dtype=torch.float64))
    assert torch.allclose(p, ball - 0.03 * normal)
    assert torch.allclose(v, 3 * normal)
    for t in (0.3, 0.15, 0.05, 0.0, -0.01):
        tau = torch.tensor([t], dtype=torch.float64)
        p1, _ = racket_reference(ball, normal, speed, tau - 1e-6)
        p0, _ = racket_reference(ball, normal, speed, tau + 1e-6)
        _, reference_v = racket_reference(ball, normal, speed, tau)
        assert torch.allclose((p1 - p0) / 2e-6, reference_v, atol=1e-5)


def test_potential_is_bounded_and_drops_hidden_racket_goal_after_contact():
    root = torch.zeros(3, 2)
    stand = torch.zeros_like(root)
    sweet = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [100.0, 100.0, 100.0]])
    reference = torch.zeros_like(sweet)
    normal = torch.tensor([[1.0, 0.0, 0.0]]).expand(3, -1)
    phi = command_potential(root, stand, sweet, reference, normal, torch.tensor([True] * 3))
    assert -1 <= phi.min() <= phi.max() <= 0
    assert phi[0] > phi[1] > phi[2]
    inactive = command_potential(root, stand, sweet, reference, normal, torch.tensor([False] * 3))
    assert torch.equal(inactive, torch.zeros(3))


def test_stability_allows_normal_lean_and_crouch_but_costs_falls():
    angles = torch.deg2rad(torch.tensor([0.0, 15.0, 40.0, 100.0]))
    gravity = torch.stack((angles.sin(), torch.zeros(4), -angles.cos()), -1)
    cost = stability_cost(gravity, torch.tensor([0.7, 0.5, 0.4, 0.3]))
    assert torch.equal(cost[:2], torch.zeros(2))
    assert cost[3] > cost[2] > 0


def test_crossing_direction_height_width_and_exact_plane():
    previous = torch.tensor(
        [[-0.01, 0.0, 2.0], [-0.01, 0.0, 1.0], [0.01, 0.0, 2.0], [-0.01, 4.0, 2.0], [-0.01, 0.0, 2.0]]
    )
    current = previous.clone()
    current[:, 0] *= -1
    current[-1, 0] = 0
    got = outgoing_net_crossing(previous, current, 0.0, 1.524, 1.55, 3.05)
    assert got.tolist() == [True, False, False, False, True]


def test_event_rewards_prefer_legal_return_over_matching_but_outgoing_failure():
    target = torch.tensor([[14.0, 0.0, 0.0]])
    quality, error = velocity_change_score(target, target, 0.5)
    assert quality.item() == pytest.approx(1.0)
    assert error.item() == 0
    legal_return = 1 + quality.item() + 1 + 10
    over_net_then_out = 1 + quality.item() + 1 - 10
    untouched_loss = -10
    assert legal_return > over_net_then_out > untouched_loss
    assert over_net_then_out < 0
    zero_score, error = velocity_change_score(torch.zeros_like(target), target, 0.5)
    assert zero_score.item() == pytest.approx(math.exp(-4))
