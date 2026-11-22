"""Pure-torch task-event predicates shared by the low-level environment and tests."""

from __future__ import annotations

import torch


def update_chase_peak_speed(
    current_peak: torch.Tensor, speed_xy: torch.Tensor, chase_active: torch.Tensor
) -> torch.Tensor:
    """Update a per-shot speed peak only during active, pre-contact incoming-ball chase steps."""
    return torch.where(chase_active.bool(), torch.maximum(current_peak, speed_xy), current_peak)


def early_arrival_event(
    *,
    moving: torch.Tensor,
    arrive_paid: torch.Tensor,
    before_deadline: torch.Tensor,
    stable_time: torch.Tensor,
    required_hold_s: float,
    fallen: torch.Tensor,
    command_racket_failed: torch.Tensor,
) -> torch.Tensor:
    """Return a one-shot stable arrival only when the hold completes before the command deadline."""
    return (
        moving.bool()
        & (~arrive_paid.bool())
        & before_deadline.bool()
        & (stable_time >= float(required_hold_s) - 1e-6)
        & (~fallen.bool())
        & (~command_racket_failed.bool())
    )
