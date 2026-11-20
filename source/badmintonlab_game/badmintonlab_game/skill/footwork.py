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


def time_constrained_speed(
    distance: torch.Tensor, time_left: torch.Tensor, brake_s: float, cap: torch.Tensor | float
) -> torch.Tensor:
    """Reference speed backed out of a time constraint: cover ``distance`` in ``time_left``.

    A goto command with a deadline carries no speed of its own (the observation has the target offset and the time
    left only), so the speed the reward asks for is ``distance / time_left``.  ``brake_s`` floors the time, which
    makes the reference fall linearly with the remaining distance once the deadline is near or past (gain
    ``1 / brake_s``) instead of demanding an unbounded speed.  ``cap`` is the speed the policy is known to reach
    along that direction; a robot that is late is asked for at most that, never for more.
    """
    return torch.minimum(distance / time_left.clamp_min(brake_s), torch.as_tensor(cap, device=distance.device))


def walking_racket_blend(clock: torch.Tensor, deadline: torch.Tensor, blend_s: float) -> torch.Tensor:
    """0 while the robot is still travelling, 1 once it should stand at its stance, ramping over the last ``blend_s``
    before the footwork deadline."""
    return ((clock - (deadline - blend_s)) / max(blend_s, 1e-6)).clamp(0.0, 1.0)


def carry_with_body(
    pos: torch.Tensor,
    vel: torch.Tensor,
    normal: torch.Tensor,
    stance_xy: torch.Tensor,
    root_xy: torch.Tensor,
    root_vel_xy: torch.Tensor,
    yaw: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Racket target that follows the robot while it is still walking to its stance.

    The swing trajectory is planned in the court frame for a robot that stands at ``stance_xy`` facing the net.  Before
    it gets there, the same trajectory is rigidly attached to the body: rotated about the stance by the current heading
    and translated by ``root_xy - stance_xy`` (velocity: rotated, plus the body's own velocity).  ``weight`` is 0 for
    the fully carried target and 1 for the court-frame trajectory (see :func:`walking_racket_blend`), so the arm can
    start preparing its backswing during the approach and the target settles into the court frame at the stance.

    All inputs are ``(N, 3)`` except ``stance_xy``/``root_xy``/``root_vel_xy`` ``(N, 2)`` and ``yaw``/``weight`` ``(N,)``.
    """
    cos, sin = yaw.cos(), yaw.sin()

    def rotate(v: torch.Tensor) -> torch.Tensor:
        return torch.stack((cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1], v[:, 2]), dim=-1)

    zero = torch.zeros_like(yaw)
    shift = torch.cat((root_xy - stance_xy, zero.unsqueeze(-1)), dim=-1)
    about_stance = torch.cat((stance_xy, zero.unsqueeze(-1)), dim=-1)
    carried_pos = about_stance + shift + rotate(pos - about_stance)
    carried_vel = rotate(vel) + torch.cat((root_vel_xy, zero.unsqueeze(-1)), dim=-1)
    w = weight.unsqueeze(-1)
    out_pos = (1 - w) * carried_pos + w * pos
    out_vel = (1 - w) * carried_vel + w * vel
    out_normal = (1 - w) * rotate(normal) + w * normal
    return out_pos, out_vel, out_normal / out_normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
