"""Event-based reward terms for V3 self-play."""

from __future__ import annotations

import torch


def own_side_landing_loss(
    shuttle_landed: torch.Tensor,
    rally_loser: torch.Tensor,
    last_hitter: torch.Tensor,
    has_called_fault: torch.Tensor,
) -> torch.Tensor:
    """Identify shots that land on the hitter's own half without an explicit fault call."""
    return shuttle_landed & (last_hitter >= 0) & (last_hitter == rally_loser) & ~has_called_fault
