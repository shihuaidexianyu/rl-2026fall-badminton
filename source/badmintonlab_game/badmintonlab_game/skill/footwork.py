"""M2 footwork reward gating and the racket-ground failure rule (doc/reward_design_review.md §1.2).

Pure torch (no Isaac imports) so ``tests/`` can check it without the simulator.  Training-side only:
the frozen S1b judge (``skill.s1b``: scene, ``stable_now``, gates) is not involved.

Rule: during a footwork command (velocity tracking, cruise-stop, S1b schedule) the first racket-ground
contact fails that command.  It pays one failure event, and from then on the command's goto / stillness /
arrive rewards are masked.  The flag is cleared when the next command is issued.  A fall is a separate
outcome (terminal, own penalty, own statistic), so a racket contact on a falling step is left to the fall.
"""

from __future__ import annotations

import torch


def racket_failure(
    racket_on_ground: torch.Tensor, footwork_task: torch.Tensor, fallen: torch.Tensor, failed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(event, failed)``: ``event`` marks the first racket contact of the current command."""
    event = racket_on_ground & footwork_task & ~fallen & ~failed
    return event, failed | event


def goto_gate(
    velocity_like: torch.Tensor,
    command_scored: torch.Tensor,
    max_speed: torch.Tensor,
    qualify_speed: torch.Tensor,
    foot: torch.Tensor,
    failed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gate of the goto terms (goto_pos, stop_*): open once a live command met its speed qualification,
    or between commands (hold in place); closed for velocity-style commands, the serve, and failed commands.
    ``failed=None`` is the rule switched off."""
    unlocked = ~velocity_like & ~command_scored & (max_speed >= qualify_speed)
    holding = ~velocity_like & command_scored
    gate = (unlocked.float() + holding.float()) * foot
    return gate if failed is None else gate * (~failed).float()


def stand_still_mask(
    footwork_task: torch.Tensor,
    zero_velocity_command: torch.Tensor,
    velocity_like: torch.Tensor,
    command_scored: torch.Tensor,
    any_foot_support: torch.Tensor,
    non_foot_support: torch.Tensor,
    failed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit standing practice: a zero velocity/yaw command, or the hold before/between goto commands.

    No extra standing samples are introduced.  One foot is enough (S1b does not require double support), but
    non-foot support and a racket-failed command are excluded.  Strike tasks are excluded by the caller.
    """
    holding = ~velocity_like & command_scored
    mask = footwork_task & (zero_velocity_command | holding) & any_foot_support & ~non_foot_support
    return mask if failed is None else mask & ~failed


def arrive_event(
    moving: torch.Tensor,
    arrive_paid: torch.Tensor,
    arrive_hold: torch.Tensor,
    hold_s: float,
    max_speed: torch.Tensor,
    qualify_speed: torch.Tensor,
    fallen: torch.Tensor,
    failed: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-shot arrive success (TODO 1A-2): held ``hold_s`` at the goal after qualifying, not paid twice;
    never for a failed command (``failed=None`` is the rule switched off)."""
    event = moving & ~arrive_paid & (arrive_hold >= hold_s - 1e-6) & (max_speed >= qualify_speed) & ~fallen
    return event if failed is None else event & ~failed
