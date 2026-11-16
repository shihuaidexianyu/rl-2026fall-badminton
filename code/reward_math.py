"""Tensor-only reward calculations shared by the training environment and CPU checks."""

from __future__ import annotations

import math

import torch


def racket_reference(ball_target, normal, speed, time_left, swing_s=0.2):
    """A deterministic constant-acceleration swing, continued through the intercept.

    The command's strike point is the ball center. The racket box center must be
    3 cm behind it. Position and velocity agree, including either side of t*=0.
    All vectors use the same court/heading frame; speed and time have shape (N,).
    """
    velocity = speed[:, None] * normal
    target = ball_target - 0.03 * normal
    phase = (1 - time_left / swing_s).clamp(0, 1)
    position = target + 0.5 * swing_s * (phase.square() - 1)[:, None] * velocity
    position = position + (-time_left).clamp_min(0)[:, None] * velocity
    return position, phase[:, None] * velocity


def command_potential(root_xy, stand_xy, sweet, reference, normal, active):
    """Bounded [-1, 0] potential; inactive commands have no racket-tracking term."""
    walk_error = ((root_xy - stand_xy) / 0.4).square().sum(-1)
    error = sweet - reference
    normal_error = (error * normal).sum(-1)
    tangent_error = (error - normal_error[:, None] * normal).square().sum(-1)
    strike_error = (normal_error / 0.025).square() + tangent_error / 0.05**2
    return -0.3 * walk_error / (1 + walk_error) - 0.7 * active.float() * strike_error / (1 + strike_error)


def potential_progress(before, after, terminated, gamma, weight):
    """A timeout is NOT a terminal here; after must still be its real final state."""
    return weight * (gamma * torch.where(terminated, torch.zeros_like(after), after) - before)


def stability_cost(projected_gravity, height, angle_tolerance_deg=20.0, min_height=0.45):
    """Allow normal lean/crouch. Return a bounded cost, without an alive bonus."""
    angle = torch.acos((-projected_gravity[..., 2]).clamp(-1, 1))
    tolerance = math.radians(angle_tolerance_deg)
    lean = ((angle - tolerance) / (math.pi / 2 - tolerance)).clamp(0, 1).square()
    crouch = ((min_height - height) / 0.10).clamp(0, 1).square()
    return lean + crouch


def velocity_change_score(measured, target, scale):
    error = (measured - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1.0)
    return torch.exp(-(error / scale).square()), error


def outgoing_net_crossing(previous, current, net_x, center_height, edge_height, doubles_half_width):
    """Player 0 outgoing crossing; use the same interpolated net profile as the rules."""
    dx = current[:, 0] - previous[:, 0]
    forward = (previous[:, 0] < net_x) & (current[:, 0] >= net_x)
    fraction = ((net_x - previous[:, 0]) / dx.clamp_min(1e-8)).clamp(0, 1)
    point = previous + fraction[:, None] * (current - previous)
    height = center_height + (edge_height - center_height) * (point[:, 1].abs() / doubles_half_width).clamp(0, 1)
    return forward & (point[:, 1].abs() <= doubles_half_width) & (point[:, 2] >= height)
