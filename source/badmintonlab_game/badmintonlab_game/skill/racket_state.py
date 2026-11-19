"""Terminal racket-state errors for the ball-free stationary-return task.

The task is specified by a known contact time/position and a desired racket velocity and face normal.
These functions are pure torch and contain no ball simulation, contact or ball-outcome reward.
"""

from __future__ import annotations

import math

import torch


def racket_state_errors(
    position: torch.Tensor,
    velocity: torch.Tensor,
    normal: torch.Tensor,
    target_position: torch.Tensor,
    target_velocity: torch.Tensor,
    target_normal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Position (m), velocity-vector (m/s), and unsigned face-angle (rad) errors.

    Either racket face is legal, hence ``abs(dot)`` for the orientation error.
    """
    pos_err = (position - target_position).norm(dim=-1)
    vel_err = (velocity - target_velocity).norm(dim=-1)
    cos = (normal * target_normal).sum(-1).abs().clamp(0.0, 1.0)
    return pos_err, vel_err, torch.acos(cos)


def racket_state_success(
    pos_err: torch.Tensor,
    vel_err: torch.Tensor,
    angle_err: torch.Tensor,
    pos_tol: float,
    vel_tol: float,
    angle_tol_deg: float,
) -> torch.Tensor:
    """Whether all three specified terminal-state tolerances are met at the designated step."""
    return (pos_err <= pos_tol) & (vel_err <= vel_tol) & (angle_err <= math.radians(angle_tol_deg))
