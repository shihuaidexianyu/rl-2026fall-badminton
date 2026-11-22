"""Pure-torch episode termination semantics shared by the low-level be2e environment and tests."""

from __future__ import annotations

import torch


def episode_end_flags(
    fallen: torch.Tensor,
    task_done: torch.Tensor,
    external_timeout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(terminated, time_outs)`` with task completion excluded from timeout bootstrapping.

    A fall or a completed task is a true terminal transition. Only the external episode-length limit
    is a truncation whose terminal observation may be bootstrapped by the critic. If several conditions
    coincide, terminal task completion/falling takes precedence over the external timeout.
    """
    terminated = fallen.bool() | task_done.bool()
    time_outs = external_timeout.bool() & (~terminated)
    return terminated, time_outs
