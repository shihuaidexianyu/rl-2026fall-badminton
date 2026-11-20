"""Which teacher labels which sample when a footwork policy and a swing policy are merged by behaviour cloning.

Pure torch (no Isaac imports).  Each teacher was trained on a restricted observation: the footwork policy never saw the
strike command group (it is exactly 0 for it, ``cmd_mode`` = MOVE), the swing policy never saw the move command group
(0, ``cmd_mode`` = STRIKE).  Feeding either teacher a field it has no statistics for saturates the +-5 clip, so each
teacher is given its own masked copy of the observation, while the student is trained on the real one.

Groups: footwork tasks (velocity / cruise-stop / S1b), planned receive before the footwork deadline, planned receive from
the deadline to the end of the swing trajectory, the stationary return, and the planned receive after the swing
trajectory (recovery).  The swing teacher was only trained up to the end of the trajectory (0.55 s after contact), so
the recovery is labelled by the footwork teacher, which holds position.
"""

from __future__ import annotations

import torch

GROUP_FOOTWORK, GROUP_RECEIVE_MOVE, GROUP_RECEIVE_SWING, GROUP_STATIC, GROUP_RECOVER = 0, 1, 2, 3, 4
GROUP_NAMES = ("footwork", "receive_move", "receive_swing", "static_return", "receive_recover")
SWING_GROUPS = (GROUP_RECEIVE_SWING, GROUP_STATIC)
MODE_ONE_HOT_MOVE = (1.0, 0.0, 0.0)
MODE_ONE_HOT_STRIKE = (0.0, 1.0, 0.0)


def route_groups(
    task: torch.Tensor,
    clock: torch.Tensor,
    deadline: torch.Tensor,
    strike_time: torch.Tensor,
    receive_id: int,
    static_id: int,
    recovery_s: float = 0.55,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(group, use_swing)`` per env.  A receive hands over at its footwork deadline (``clock >= deadline``) and hands
    back ``recovery_s`` after the contact time."""
    receive = task == receive_id
    before = receive & (clock < deadline - eps)
    after = receive & (clock > strike_time + recovery_s + eps)
    group = torch.full_like(task, GROUP_FOOTWORK)
    group = torch.where(before, torch.full_like(group, GROUP_RECEIVE_MOVE), group)
    group = torch.where(receive & ~before & ~after, torch.full_like(group, GROUP_RECEIVE_SWING), group)
    group = torch.where(after, torch.full_like(group, GROUP_RECOVER), group)
    group = torch.where(task == static_id, torch.full_like(group, GROUP_STATIC), group)
    return group, (group == GROUP_RECEIVE_SWING) | (group == GROUP_STATIC)


def _set(obs: torch.Tensor, columns: list[int], mode_columns: list[int], mode: tuple[float, ...]) -> torch.Tensor:
    out = obs.clone()
    out[:, columns] = 0.0
    out[:, mode_columns] = torch.tensor(mode, dtype=obs.dtype, device=obs.device)
    return out


def footwork_view(obs: torch.Tensor, strike_columns: list[int], mode_columns: list[int]) -> torch.Tensor:
    """What the footwork teacher saw in training: strike group 0, mode MOVE."""
    return _set(obs, strike_columns, mode_columns, MODE_ONE_HOT_MOVE)


def swing_view(obs: torch.Tensor, move_columns: list[int], mode_columns: list[int]) -> torch.Tensor:
    """What the swing teacher saw in training: move group 0, mode STRIKE."""
    return _set(obs, move_columns, mode_columns, MODE_ONE_HOT_STRIKE)


def widen_factors(
    student_std: torch.Tensor, other_std: torch.Tensor, eps: float = 1e-2, minimum: float = 1.05
) -> torch.Tensor:
    """Per-input factor that raises the student's ``std + eps`` to the other teacher's where that one is larger.

    Only inputs that both normalisers actually use (std > 0) are touched, the others get factor 1.  Scaling a
    denominator and its first-layer column together leaves the student's function on its old range unchanged and
    moves the +-5 clip edge out, so the other teacher's larger excursions (arm joints in a swing) are not clipped."""
    used = (student_std > 1e-6) & (other_std > 1e-6)
    factor = ((other_std + eps) / (student_std + eps)).clamp_min(1.0)
    return torch.where(used & (factor > minimum), factor, torch.ones_like(factor))
