"""Pure-torch episode termination semantics shared by the low-level be2e environment and tests."""

from __future__ import annotations

import torch


def episode_end_flags(
    fallen: torch.Tensor,
    task_done: torch.Tensor,
    external_timeout: torch.Tensor,
    *,
    task_done_is_terminal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(terminated, time_outs)`` with configurable task-completion bootstrap semantics.

    A fall is always a true terminal transition. When ``task_done_is_terminal=True`` (the
    default, used for finite-horizon Stage 2 shot/rally episodes), ``task_done`` terminates
    without bootstrapping. When ``task_done_is_terminal=False`` (used for continuing Stage 1
    locomotion episodes ended by an unobservable random hold window), ``task_done`` is treated
    as a horizon truncation whose terminal observation bootstraps unless the robot fell.
    """
    fell = fallen.bool()
    done = task_done.bool()
    ext = external_timeout.bool()
    if task_done_is_terminal:
        terminated = fell | done
        time_outs = ext & (~terminated)
    else:
        terminated = fell
        time_outs = (ext | done) & (~terminated)
    return terminated, time_outs
