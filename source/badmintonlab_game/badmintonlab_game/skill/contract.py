"""Hardware clock, coordinate frames and the 23-joint action contract (TODO §1).

Pure torch: importable and testable without Isaac Sim.

Action chain (TODO §1.3)::

    q_raw    = q_default + S * a_raw
    q_target = clip(q_raw, q_soft_lo, q_soft_hi)
    a_sent   = (q_target - q_default) / S

``a_raw`` is what PPO samples and scores (log-prob and ratio); ``a_sent`` is what
the delay queue, the observation history and the official play interface see.
"""

from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- clock (TODO §1.1)
POLICY_DT = 0.02
"""Policy period (50 Hz)."""
PHYSICS_DT = 0.001
"""Physics step for all ball training and every acceptance run."""
DECIMATION = 20
"""Physics steps per policy step at ``PHYSICS_DT``."""
DEBUG_PHYSICS_DT = 0.005
"""Allowed only for ball-free footwork debugging (``5 ms x 4``)."""
ACTUATOR_DELAY_S = (0.010, 0.040)
"""Actuator command delay range in seconds; converted to physics steps per clock."""

NUM_JOINTS = 23
SOLE_OFFSET = 0.0432
"""Height of a T1 foot link origin above its sole (collision box -0.0214 - 0.0437/2)."""
MAX_SERVE_HEIGHT = 1.15
"""Official serve rule: shuttle centre height at racket contact must not exceed this."""


def serve_height_fault(contact_z: torch.Tensor, is_serve: torch.Tensor) -> torch.Tensor:
    """Official high-serve fault, for the serve only.

    The play env (eval-play ``dual_agent_env.py``) applies the limit to the rally's first stroke only:
    ``hit & (last_hitter < 0) & (height > max_serve_height)``.  Returns of a fed shuttle are never
    high-serve faults, however high the contact.
    """
    return is_serve & (contact_z > MAX_SERVE_HEIGHT)


def delay_steps(physics_dt: float, delay_s: tuple[float, float] = ACTUATOR_DELAY_S) -> tuple[int, int]:
    """Delay bounds in physics steps that preserve ``delay_s`` seconds."""
    low, high = (int(round(value / physics_dt)) for value in delay_s)
    if low < 0 or high < low:
        raise ValueError(f"Invalid delay bounds {delay_s} at dt={physics_dt}")
    return low, high


# ---------------------------------------------------------------- frames (TODO §1.2)
def yaw_from_quat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Heading angle of a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def world_to_heading(vec_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors (..., 2 or 3) into the yaw-only heading frame ``H``: R_H^T v."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = vec_w[..., 0], vec_w[..., 1]
    out = torch.stack((c * x + s * y, -s * x + c * y), dim=-1)
    if vec_w.shape[-1] == 3:
        out = torch.cat((out, vec_w[..., 2:3]), dim=-1)
    return out


def heading_to_world(vec_h: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`world_to_heading`: R_H v."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = vec_h[..., 0], vec_h[..., 1]
    out = torch.stack((c * x - s * y, s * x + c * y), dim=-1)
    if vec_h.shape[-1] == 3:
        out = torch.cat((out, vec_h[..., 2:3]), dim=-1)
    return out


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def mirror_court(vec: torch.Tensor, side: int) -> torch.Tensor:
    """Map player-1 court vectors into the canonical player-0 half by negating x and y."""
    if side == 0:
        return vec
    out = vec.clone()
    out[..., :2] = -out[..., :2]
    return out


# ---------------------------------------------------------------- action contract (TODO §1.3)
class ActionContract:
    """Maps sampled latent actions to clipped joint targets and the actually-sent action."""

    def __init__(
        self,
        default_q: torch.Tensor,
        scale: torch.Tensor,
        soft_lower: torch.Tensor,
        soft_upper: torch.Tensor,
    ):
        for name, value in (("default_q", default_q), ("scale", scale), ("soft_lower", soft_lower)):
            if value.shape != soft_upper.shape:
                raise ValueError(f"{name} shape {tuple(value.shape)} != {tuple(soft_upper.shape)}")
        if torch.any(scale <= 0):
            raise ValueError("Action scale must be strictly positive")
        if torch.any(soft_lower > soft_upper):
            raise ValueError("Soft lower limit above upper limit")
        self.default_q = default_q
        self.scale = scale
        self.soft_lower = soft_lower
        self.soft_upper = soft_upper

    def to(self, device) -> ActionContract:
        return ActionContract(*(t.to(device) for t in (self.default_q, self.scale, self.soft_lower, self.soft_upper)))

    def joint_target(self, a_raw: torch.Tensor) -> torch.Tensor:
        """``q_target`` for raw actions (N, 23)."""
        q_raw = self.default_q + self.scale * a_raw
        return torch.maximum(torch.minimum(q_raw, self.soft_upper), self.soft_lower)

    def sent_action(self, q_target: torch.Tensor) -> torch.Tensor:
        """``a_sent`` whose official mapping ``q_default + S * a_sent`` reproduces ``q_target``."""
        return (q_target - self.default_q) / self.scale

    def __call__(self, a_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_target = self.joint_target(a_raw)
        return q_target, self.sent_action(q_target)

    def soft_limit_excess(self, q_actual: torch.Tensor) -> torch.Tensor:
        """Normalised soft-limit violation of the *measured* joint angles (TODO §1.3.4)."""
        span = (self.soft_upper - self.soft_lower).clamp_min(1e-6)
        excess = (q_actual - self.soft_upper).clamp_min(0.0) + (self.soft_lower - q_actual).clamp_min(0.0)
        return excess / span
