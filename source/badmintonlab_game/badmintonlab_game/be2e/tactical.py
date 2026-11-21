"""Stage 3 tactical action contract, 76-dim stateless history, and 180-deg canonical transforms (plan_ac.md §6.1).

Pure PyTorch (zero Isaac Sim dependency) so every coordinate symmetry, 20 ms history shift,
action bound, and frozen Stage 2 Actor loader can be unit-tested offline and reused identically
during Stage 4 TorchScript export.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import obs_layout as OL
from .network import build_ln_mlp

# Bounded 5D tactical command ranges in canonical court frame (own half x < 0, opponent half x > 0)
TARGET_X_RANGE: tuple[float, float] = (0.8, 6.2)
TARGET_Y_RANGE: tuple[float, float] = (-2.3, 2.3)
SHOT_ARC_RANGE: tuple[float, float] = (-1.0, 1.0)
HOME_X_RANGE: tuple[float, float] = (-5.2, -1.5)
HOME_Y_RANGE: tuple[float, float] = (-1.6, 1.6)

# Official BWF short service line (matching assets/court.py) and default safe serve target lower bound
SHORT_SERVICE_LINE_X: float = 1.98
DEFAULT_SERVE_MIN_X: float = 2.30

# Affine centers & half-spans for smooth tanh mapping: val = center + half_span * tanh(a_raw)
_CENTER = (
    0.5 * (TARGET_X_RANGE[0] + TARGET_X_RANGE[1]),  # 3.50
    0.5 * (TARGET_Y_RANGE[0] + TARGET_Y_RANGE[1]),  # 0.00
    0.5 * (SHOT_ARC_RANGE[0] + SHOT_ARC_RANGE[1]),  # 0.00
    0.5 * (HOME_X_RANGE[0] + HOME_X_RANGE[1]),  # -3.35
    0.5 * (HOME_Y_RANGE[0] + HOME_Y_RANGE[1]),  # 0.00
)
_HALF_SPAN = (
    0.5 * (TARGET_X_RANGE[1] - TARGET_X_RANGE[0]),  # 2.70
    0.5 * (TARGET_Y_RANGE[1] - TARGET_Y_RANGE[0]),  # 2.30
    0.5 * (SHOT_ARC_RANGE[1] - SHOT_ARC_RANGE[0]),  # 1.00
    0.5 * (HOME_X_RANGE[1] - HOME_X_RANGE[0]),  # 1.85
    0.5 * (HOME_Y_RANGE[1] - HOME_Y_RANGE[0]),  # 1.60
)

# Per-dimension tactical exploration std bounds (in pre-tanh Gaussian action units)
HL_INIT_STD: tuple[float, ...] = (0.45, 0.45, 0.45, 0.35, 0.35)
HL_MIN_STD: tuple[float, ...] = (0.05, 0.05, 0.05, 0.05, 0.05)
HL_MAX_STD: tuple[float, ...] = (1.00, 1.00, 1.00, 0.85, 0.85)


def decode_tactical_action(
    a_raw: torch.Tensor,
    *,
    is_serve: torch.Tensor | None = None,
    serve_min_x: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map raw unbounded 5D tactical actions ``a_raw (N, 5)`` through ``tanh`` into legal court commands.

    Returns ``(target_landing_xy (N, 2), shot_arc (N,), home_pos_xy (N, 2), u_tanh (N, 5))``.
    At ``a_raw == 0``, defaults cleanly to center-court ``target=(3.5, 0)``, ``arc=0``, ``home=(-3.35, 0)``.
    When ``serve_min_x`` and ``is_serve`` are provided, opening serves smoothly remap ``target_x``
    into ``[serve_min_x, TARGET_X_RANGE[1]]`` while normal rally shots keep the full ``[0.8, 6.2]`` range.
    """
    u = torch.tanh(a_raw)
    tx = _CENTER[0] + _HALF_SPAN[0] * u[:, 0]
    if serve_min_x is not None and is_serve is not None:
        srv_lo = float(serve_min_x)
        if srv_lo >= TARGET_X_RANGE[1]:
            raise ValueError(f"serve_min_x ({srv_lo}) must be < TARGET_X_RANGE[1] ({TARGET_X_RANGE[1]})")
        c_srv = 0.5 * (srv_lo + TARGET_X_RANGE[1])
        h_srv = 0.5 * (TARGET_X_RANGE[1] - srv_lo)
        tx = torch.where(is_serve.bool(), c_srv + h_srv * u[:, 0], tx)
    ty = _CENTER[1] + _HALF_SPAN[1] * u[:, 1]
    arc = _CENTER[2] + _HALF_SPAN[2] * u[:, 2]
    hx = _CENTER[3] + _HALF_SPAN[3] * u[:, 3]
    hy = _CENTER[4] + _HALF_SPAN[4] * u[:, 4]
    return torch.stack((tx, ty), dim=-1), arc, torch.stack((hx, hy), dim=-1), u


def encode_tactical_action(
    target_landing_xy: torch.Tensor,
    shot_arc: torch.Tensor,
    home_pos_xy: torch.Tensor,
    *,
    is_serve: torch.Tensor | None = None,
    serve_min_x: float | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Inverse of :func:`decode_tactical_action` returning pre-tanh ``a_raw (N, 5)``."""
    lim = 1.0 - eps
    u0 = ((target_landing_xy[:, 0] - _CENTER[0]) / _HALF_SPAN[0]).clamp(-lim, lim)
    if serve_min_x is not None and is_serve is not None:
        srv_lo = float(serve_min_x)
        if srv_lo >= TARGET_X_RANGE[1]:
            raise ValueError(f"serve_min_x ({srv_lo}) must be < TARGET_X_RANGE[1] ({TARGET_X_RANGE[1]})")
        c_srv = 0.5 * (srv_lo + TARGET_X_RANGE[1])
        h_srv = 0.5 * (TARGET_X_RANGE[1] - srv_lo)
        u0_srv = ((target_landing_xy[:, 0] - c_srv) / h_srv).clamp(-lim, lim)
        u0 = torch.where(is_serve.bool(), u0_srv, u0)
    u1 = ((target_landing_xy[:, 1] - _CENTER[1]) / _HALF_SPAN[1]).clamp(-lim, lim)
    u2 = ((shot_arc - _CENTER[2]) / _HALF_SPAN[2]).clamp(-lim, lim)
    u3 = ((home_pos_xy[:, 0] - _CENTER[3]) / _HALF_SPAN[3]).clamp(-lim, lim)
    u4 = ((home_pos_xy[:, 1] - _CENTER[4]) / _HALF_SPAN[4]).clamp(-lim, lim)
    return torch.atanh(torch.stack((u0, u1, u2, u3, u4), dim=-1))


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def canonicalize_pos(pos_local: torch.Tensor, side: int) -> torch.Tensor:
    """Rotate court-local 3D position into player ``side``'s canonical frame (180-deg Z rotation for side 1)."""
    if side == 0:
        return pos_local
    return torch.stack((-pos_local[:, 0], -pos_local[:, 1], pos_local[:, 2]), dim=-1)


def canonicalize_vel(vel_w: torch.Tensor, side: int) -> torch.Tensor:
    """Rotate world 3D velocity into player ``side``'s canonical frame."""
    if side == 0:
        return vel_w
    return torch.stack((-vel_w[:, 0], -vel_w[:, 1], vel_w[:, 2]), dim=-1)


def canonicalize_yaw(yaw_w: torch.Tensor, side: int) -> torch.Tensor:
    """Rotate world yaw into player ``side``'s canonical frame (net direction is always yaw = 0)."""
    if side == 0:
        return wrap_to_pi(yaw_w)
    return wrap_to_pi(yaw_w - math.pi)


def pack_agent_frame_7d(
    pos_canon: torch.Tensor,
    vel_canon: torch.Tensor,
    yaw_canon: torch.Tensor,
    projected_gravity_b: torch.Tensor,
) -> torch.Tensor:
    """Pack one 20 ms frame of normalized 7D player state ``(x/6.7, y/2.6, cos_y, sin_y, vx/3, vy/3, tilt)``."""
    tilt = torch.acos((-projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    return torch.stack(
        (
            pos_canon[:, 0] / 6.7,
            pos_canon[:, 1] / 2.6,
            torch.cos(yaw_canon),
            torch.sin(yaw_canon),
            vel_canon[:, 0] / 3.0,
            vel_canon[:, 1] / 3.0,
            tilt,
        ),
        dim=-1,
    )


def pack_ball_frame_6d(ball_pos_canon: torch.Tensor, ball_vel_canon: torch.Tensor) -> torch.Tensor:
    """Pack one 20 ms frame of normalized 6D shuttle state ``(x/6.7, y/2.6, z/4.0, vx/15, vy/15, vz/15)``."""
    return torch.stack(
        (
            ball_pos_canon[:, 0] / 6.7,
            ball_pos_canon[:, 1] / 2.6,
            ball_pos_canon[:, 2] / 4.0,
            ball_vel_canon[:, 0] / 15.0,
            ball_vel_canon[:, 1] / 15.0,
            ball_vel_canon[:, 2] / 15.0,
        ),
        dim=-1,
    )


class TacticalHistory:
    """20 ms (50 Hz) short-history ring buffers for one player side (newest-first ordering).

    Always updated on EVERY 50 Hz low-level physics step — never at 5 Hz — so Stage 3 training
    and Stage 4 50 Hz TorchScript deployment observe identical temporal frame spacing.
    """

    SELF_LEN: int = 2
    OPP_LEN: int = 2
    BALL_LEN: int = 5

    def __init__(self, num_envs: int, device: torch.device | str):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.self_buf = torch.zeros((self.SELF_LEN, num_envs, 7), device=self.device)
        self.opp_buf = torch.zeros((self.OPP_LEN, num_envs, 7), device=self.device)
        self.ball_buf = torch.zeros((self.BALL_LEN, num_envs, 6), device=self.device)

    def reset(
        self,
        env_ids: torch.Tensor,
        self_f: torch.Tensor,
        opp_f: torch.Tensor,
        ball_f: torch.Tensor,
    ) -> None:
        if len(env_ids) == 0:
            return
        self.self_buf[:, env_ids] = self_f.unsqueeze(0)
        self.opp_buf[:, env_ids] = opp_f.unsqueeze(0)
        self.ball_buf[:, env_ids] = ball_f.unsqueeze(0)

    def push(
        self,
        self_f: torch.Tensor,
        opp_f: torch.Tensor,
        ball_f: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> None:
        """Shift newest frame into slot 0 for all (or ``active_mask``) environments."""
        if active_mask is None:
            self.self_buf[1:].copy_(self.self_buf[:-1].clone())
            self.self_buf[0].copy_(self_f)
            self.opp_buf[1:].copy_(self.opp_buf[:-1].clone())
            self.opp_buf[0].copy_(opp_f)
            self.ball_buf[1:].copy_(self.ball_buf[:-1].clone())
            self.ball_buf[0].copy_(ball_f)
            return
        m = active_mask.unsqueeze(-1)
        # Shift old frames strictly on active rows (inactive latched courts stay frozen until reset)
        new_self = torch.cat((self_f.unsqueeze(0), self.self_buf[:-1]), dim=0)
        new_opp = torch.cat((opp_f.unsqueeze(0), self.opp_buf[:-1]), dim=0)
        new_ball = torch.cat((ball_f.unsqueeze(0), self.ball_buf[:-1]), dim=0)
        self.self_buf = torch.where(m.unsqueeze(0), new_self, self.self_buf)
        self.opp_buf = torch.where(m.unsqueeze(0), new_opp, self.opp_buf)
        self.ball_buf = torch.where(m.unsqueeze(0), new_ball, self.ball_buf)

    def flat(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return flattened ``(self_hist (N, 14), opp_hist (N, 14), ball_hist (N, 30))`` newest-first."""
        s = self.self_buf.permute(1, 0, 2).reshape(self.num_envs, -1)
        o = self.opp_buf.permute(1, 0, 2).reshape(self.num_envs, -1)
        b = self.ball_buf.permute(1, 0, 2).reshape(self.num_envs, -1)
        return s, o, b


def build_stage3_hl_obs(
    history: TacticalHistory,
    preview: dict[str, torch.Tensor],
    ball_incoming: torch.Tensor,
    is_serve: torch.Tensor,
    opp_is_serve: torch.Tensor,
    ball_outgoing: torch.Tensor,
) -> torch.Tensor:
    """Assemble the exact 76-dim stateless tactical observation via :func:`obs_layout.build_hl_obs`."""
    self_h, opp_h, ball_h = history.flat()
    return OL.build_hl_obs(
        self_hist=self_h,
        opp_hist=opp_h,
        ball_hist=ball_h,
        preview=preview,
        ball_incoming=ball_incoming,
        is_serve=is_serve,
        opp_is_serve=opp_is_serve,
        ball_outgoing=ball_outgoing,
    )


def infer_ln_mlp_hidden_dims(state_dict: dict[str, torch.Tensor], prefix: str = "actor.") -> tuple[int, ...]:
    """Infer hidden layer widths from a ``build_ln_mlp`` state dict (Linear, LayerNorm, Act repeating)."""
    linear_indices = sorted(
        int(k[len(prefix) :].split(".")[0])
        for k in state_dict
        if k.startswith(prefix) and k.endswith(".weight") and state_dict[k].ndim == 2
    )
    if len(linear_indices) < 2:
        raise ValueError(f"Cannot infer MLP hidden dims from prefix {prefix!r}")
    return tuple(int(state_dict[f"{prefix}{idx}.weight"].shape[0]) for idx in linear_indices[:-1])


def load_frozen_actor_mlp(
    checkpoint_path: str,
    device: torch.device | str,
    *,
    expected_in_dim: int | None = None,
    expected_out_dim: int | None = None,
    activation: str = "elu",
) -> nn.Sequential:
    """Load and freeze an ``actor.*`` LayerNorm MLP directly from an RSL-RL ``model_*.pt`` checkpoint."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    actor_sd = {k[len("actor.") :]: v for k, v in model_sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError(f"No 'actor.*' weights found in checkpoint: {checkpoint_path}")

    hidden_dims = infer_ln_mlp_hidden_dims(model_sd, prefix="actor.")
    in_dim = int(actor_sd["0.weight"].shape[1])
    last_idx = max(int(k.split(".")[0]) for k in actor_sd if k.endswith(".weight") and actor_sd[k].ndim == 2)
    out_dim = int(actor_sd[f"{last_idx}.weight"].shape[0])
    if expected_in_dim is not None and in_dim != expected_in_dim:
        raise ValueError(f"Expected actor input dim {expected_in_dim}, got {in_dim} in {checkpoint_path}")
    if expected_out_dim is not None and out_dim != expected_out_dim:
        raise ValueError(f"Expected actor output dim {expected_out_dim}, got {out_dim} in {checkpoint_path}")

    mlp = build_ln_mlp(in_dim, out_dim, hidden_dims, activation=activation).to(device)
    mlp.load_state_dict(actor_sd, strict=True)
    mlp.eval()
    for p in mlp.parameters():
        p.requires_grad_(False)
    return mlp
