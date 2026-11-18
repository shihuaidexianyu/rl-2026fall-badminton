"""Fixed 203-dim actor / 222-dim critic observation layout (TODO §3).

Every stage uses this exact layout, so footwork and striking policies can be merged
by behaviour cloning into one network.  Builders are pure torch; the training env
and the deployment ``player_cfg.py`` both call them.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from .contract import NUM_JOINTS

J = NUM_JOINTS

ACTOR_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        # current proprioception (79)
        ("root_height", 1),
        ("gravity_b", 3),
        ("lin_vel_h", 3),
        ("ang_vel_b", 3),
        ("q_rel", J),
        ("qd", J),
        ("last_a_sent", J),
        # short history at t-20 ms and t-40 ms (92)
        ("hist1_q_rel", J),
        ("hist1_a_sent", J),
        ("hist2_q_rel", J),
        ("hist2_a_sent", J),
        # racket and ball (15)
        ("racket_pos_h", 3),
        ("racket_vel_h", 3),
        ("racket_normal_h", 3),
        ("ball_pos_h", 3),
        ("ball_vel_h", 3),
        # task command (17)
        ("cmd_target_pos_h", 2),
        ("cmd_heading_err", 2),
        ("cmd_vel_h", 2),
        ("cmd_time_left", 1),
        ("cmd_intercept_h", 3),
        ("cmd_out_dir_h", 3),
        ("cmd_tau_hit", 1),
        ("cmd_mode", 3),
    ]
)
CRITIC_EXTRA_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("true_lin_vel_h", 3),
        ("foot_contact", 2),
        ("foot_force", 2),
        ("racket_ang_vel_h", 3),
        ("landing_pred_h", 3),
        ("env_params", 6),
    ]
)
ACTOR_DIM = sum(ACTOR_FIELDS.values())
CRITIC_DIM = ACTOR_DIM + sum(CRITIC_EXTRA_FIELDS.values())
BALL_FIELDS = ("ball_pos_h", "ball_vel_h")
"""Zeroed for pure movement tasks (Stage 1A)."""

MODE_MOVE, MODE_STRIKE, MODE_RECOVER = 0, 1, 2
TAU_HIT_RANGE = (-0.3, 2.0)

# Fixed physical scales applied to command fields before the running normaliser.
POS_SCALE = 2.0  # m
VEL_SCALE = 1.0  # m/s
TIME_SCALE = 1.0  # s
TIME_LEFT_MAX = 8.0  # s


def _slices(fields: OrderedDict[str, int], start: int = 0) -> dict[str, slice]:
    out, offset = {}, start
    for name, width in fields.items():
        out[name] = slice(offset, offset + width)
        offset += width
    return out


ACTOR_SLICES = _slices(ACTOR_FIELDS)
CRITIC_SLICES = {**ACTOR_SLICES, **_slices(CRITIC_EXTRA_FIELDS, ACTOR_DIM)}

assert ACTOR_DIM == 203, ACTOR_DIM
assert CRITIC_DIM == 222, CRITIC_DIM


def pack(fields: OrderedDict[str, int], parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate ``parts`` in layout order, checking every width."""
    missing = set(fields) - set(parts)
    extra = set(parts) - set(fields)
    if missing or extra:
        raise KeyError(f"observation parts mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    tensors = []
    for name, width in fields.items():
        value = parts[name]
        if value.dim() == 1:
            value = value.unsqueeze(-1)
        if value.shape[-1] != width:
            raise ValueError(f"{name}: expected width {width}, got {tuple(value.shape)}")
        tensors.append(value)
    return torch.cat(tensors, dim=-1)


def pack_actor(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    return pack(ACTOR_FIELDS, parts)


def pack_critic(actor_obs: torch.Tensor, extra: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat((actor_obs, pack(CRITIC_EXTRA_FIELDS, extra)), dim=-1)


def subcommand_masks(mode: torch.Tensor, has_stand_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Which command groups are live (TODO §3.1: zero a group only when there is no such task).

    The move group is live whenever the task has a stand target or velocity command: footwork tasks,
    and the receive, which moves to its stance while preparing the stroke.  Only the serve, a fixed
    stance, has none.  The strike group is live in strike mode (serve and receive).  ``cmd_mode`` stays
    a one-hot of ``mode``.
    """
    return has_stand_target, mode == MODE_STRIKE


def command_fields(
    target_pos_h: torch.Tensor,
    heading_err: torch.Tensor,
    vel_h: torch.Tensor,
    time_left: torch.Tensor,
    intercept_h: torch.Tensor,
    out_dir_h: torch.Tensor,
    tau_hit: torch.Tensor,
    mode: torch.Tensor,
    move_active: torch.Tensor,
    strike_active: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Scale the 17 command dims; fields of inactive sub-commands are zero (TODO §3.1)."""
    move = move_active.float().unsqueeze(-1)
    strike = strike_active.float().unsqueeze(-1)
    sin_cos = torch.stack((torch.sin(heading_err), torch.cos(heading_err)), dim=-1)
    tau = tau_hit.clamp(*TAU_HIT_RANGE)
    return {
        "cmd_target_pos_h": move * target_pos_h / POS_SCALE,
        "cmd_heading_err": move * sin_cos,
        "cmd_vel_h": move * vel_h / VEL_SCALE,
        "cmd_time_left": move * (time_left.clamp(0.0, TIME_LEFT_MAX) / TIME_SCALE).unsqueeze(-1),
        "cmd_intercept_h": strike * intercept_h / POS_SCALE,
        "cmd_out_dir_h": strike * out_dir_h,
        "cmd_tau_hit": strike * (tau / TIME_SCALE).unsqueeze(-1),
        "cmd_mode": torch.nn.functional.one_hot(mode.long(), 3).float(),
    }


class ProprioHistory:
    """Ring of the last two ``(q - q_default, a_sent)`` frames, one per policy step."""

    def __init__(self, num_envs: int, device, length: int = 2):
        self.length = length
        self.q = torch.zeros((length, num_envs, J), device=device)
        self.a = torch.zeros((length, num_envs, J), device=device)

    def push(self, q_rel: torch.Tensor, a_sent: torch.Tensor) -> None:
        """Record the current frame of the observation just returned (newest first).

        The next observation then sees it as its t-20 ms frame.
        """
        self.q = torch.roll(self.q, 1, dims=0)
        self.a = torch.roll(self.a, 1, dims=0)
        self.q[0] = q_rel
        self.a[0] = a_sent

    def reset(self, env_ids: torch.Tensor, q_rel: torch.Tensor, a_sent: torch.Tensor) -> None:
        """Fill every slot of ``env_ids`` with the initial state (TODO §3.1)."""
        self.q[:, env_ids] = q_rel.unsqueeze(0)
        self.a[:, env_ids] = a_sent.unsqueeze(0)

    def fields(self) -> dict[str, torch.Tensor]:
        return {
            "hist1_q_rel": self.q[0],
            "hist1_a_sent": self.a[0],
            "hist2_q_rel": self.q[1],
            "hist2_a_sent": self.a[1],
        }
