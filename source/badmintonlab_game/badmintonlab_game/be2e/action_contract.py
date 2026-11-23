"""Option 1 action contract: uniform 0.5 rad physical scaling + official a_sent conversion + OOB pullback.

Training policies output raw Gaussian samples in uniform physical radian units
(``scale = 0.5 rad`` for all 23 joints), avoiding the 1.77 rad/unit ankle scaling
distortion of ``T1_ACTION_SCALE``. Before sending to the actuators and when exporting
to ``eval-play``, clipped joint targets are converted back to official ``a_sent``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

TRAIN_ACTION_SCALE: float = 0.5
"""Uniform physical radian increment per action unit during training."""

# Per-joint-group exploration stds in training action units (multiply by 0.5 for rad).
# Matched to the working Booster T1 physical exploration envelope while capping runaway noise:
# Hip / Knee / Waist:    0.55 (= 0.275 rad ~ 16 deg), cap 0.65 (= 0.325 rad ~ 19 deg).
# Ankles:                0.35 (= 0.175 rad ~ 10 deg), cap 0.45 (= 0.225 rad ~ 13 deg).
# Shoulders / Elbows:    0.35 (= 0.175 rad ~ 10 deg), cap 0.60 (= 0.300 rad ~ 17 deg).
# Head:                  0.12 (= 0.06 rad ~ 3.4 deg), cap 0.20 (= 0.100 rad ~ 5.7 deg).
STD_MIN: float = 0.03

# Named per-joint exploration profiles: (hip_knee_waist, ankle, arm, head) -> (init_std, max_std).
# Single source of truth used by train.py (--std_profile) and all eval/record scripts.
STD_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "default": {
        "leg": (0.55, 0.65),
        "ankle": (0.35, 0.45),
        "arm": (0.35, 0.60),
        "head": (0.12, 0.20),
    },
    "finetune": {
        "leg": (0.28, 0.55),
        "ankle": (0.20, 0.40),
        "arm": (0.15, 0.35),
        "head": (0.10, 0.16),
    },
    "precision": {
        "leg": (0.18, 0.38),
        "ankle": (0.15, 0.28),
        "arm": (0.14, 0.28),
        "head": (0.06, 0.10),
    },
    "athletic": {
        "leg": (0.28, 0.45),
        "ankle": (0.20, 0.32),
        "arm": (0.15, 0.28),
        "head": (0.06, 0.10),
    },
    "stroke": {
        "leg": (0.24, 0.45),
        "ankle": (0.18, 0.32),
        "arm": (0.30, 0.60),
        "head": (0.06, 0.10),
    },
}


def per_joint_std_bounds(
    joint_names: Sequence[str], profile: str = "default"
) -> tuple[list[float], list[float], list[float]]:
    """Return ``(init_std, min_std, max_std)`` lists in training action units for ``profile``."""
    if profile not in STD_PROFILES:
        raise ValueError(f"Unknown std profile {profile!r}; expected one of {sorted(STD_PROFILES)}")
    cfg = STD_PROFILES[profile]
    init_std: list[float] = []
    min_std: list[float] = []
    max_std: list[float] = []
    for name in joint_names:
        if "Shoulder" in name or "Elbow" in name:
            i_s, m_s = cfg["arm"]
        elif "Head" in name:
            i_s, m_s = cfg["head"]
        elif "Ankle" in name:
            i_s, m_s = cfg["ankle"]
        else:
            i_s, m_s = cfg["leg"]
        init_std.append(i_s)
        max_std.append(m_s)
        min_std.append(STD_MIN)
    return init_std, min_std, max_std


def action_overshoot_mask(joint_names: Sequence[str]) -> list[bool]:
    """Return per-joint mask enabling PD torque-overshoot targets (all non-Head joints)."""
    return ["Head" not in name for name in joint_names]


class Be2eActionContract:
    """Maps uniform-radian policy actions to joint targets and official ``a_sent``.

    Official ``eval-play`` uses ``JointPositionActionCfg(clip=None, scale=T1_ACTION_SCALE)`` where
    ``T1_ACTION_SCALE = 0.5 * effort_limit / stiffness`` so policies can command ``q_target``
    past physical joint limits to drive Booster T1's soft 4 Hz over-damped PD actuators at full
    rated motor torque (e.g. knee extension push-off ``q_target < 0`` and ankle toe-off ``> 0.35``).
    Setting ``target_overshoot_scale > 0`` expands the target clamp to
    ``[soft_lower - margin, soft_upper + margin]`` with ``margin = scale * official_scale`` on
    enabled joints while preserving ``soft_lower``/``soft_upper`` for physical ``q_actual`` checks.
    """

    def __init__(
        self,
        default_q: torch.Tensor,
        official_scale: torch.Tensor,
        soft_lower: torch.Tensor,
        soft_upper: torch.Tensor,
        train_scale: float = TRAIN_ACTION_SCALE,
        target_overshoot_scale: float = 0.0,
        overshoot_mask: torch.Tensor | Sequence[bool] | None = None,
    ):
        for name, val in (
            ("default_q", default_q),
            ("official_scale", official_scale),
            ("soft_lower", soft_lower),
        ):
            if val.shape != soft_upper.shape:
                raise ValueError(f"{name} shape {tuple(val.shape)} != {tuple(soft_upper.shape)}")
        if train_scale <= 0.0 or torch.any(official_scale <= 0.0):
            raise ValueError("Action scales must be strictly positive")
        if torch.any(soft_lower > soft_upper):
            raise ValueError("Soft lower limit above upper limit")
        self.default_q = default_q
        self.official_scale = official_scale
        self.soft_lower = soft_lower
        self.soft_upper = soft_upper
        self.train_scale = float(train_scale)
        self.target_overshoot_scale = float(max(0.0, target_overshoot_scale))
        if overshoot_mask is None:
            self.overshoot_mask = torch.ones_like(soft_lower, dtype=torch.bool)
        else:
            self.overshoot_mask = torch.as_tensor(overshoot_mask, device=soft_lower.device, dtype=torch.bool)
            if self.overshoot_mask.shape != soft_lower.shape:
                raise ValueError(
                    f"overshoot_mask shape {tuple(self.overshoot_mask.shape)} != {tuple(soft_lower.shape)}"
                )
        margin = self.target_overshoot_scale * self.official_scale * self.overshoot_mask.to(dtype=soft_lower.dtype)
        self.target_lower = self.soft_lower - margin
        self.target_upper = self.soft_upper + margin

    def to(self, device) -> Be2eActionContract:
        return Be2eActionContract(
            self.default_q.to(device),
            self.official_scale.to(device),
            self.soft_lower.to(device),
            self.soft_upper.to(device),
            train_scale=self.train_scale,
            target_overshoot_scale=self.target_overshoot_scale,
            overshoot_mask=self.overshoot_mask.to(device),
        )

    def raw_joint_target(self, a_raw: torch.Tensor) -> torch.Tensor:
        return self.default_q + self.train_scale * a_raw

    def clip_joint_target(self, q_raw: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(q_raw, self.target_upper), self.target_lower)

    def official_sent_action(self, q_target: torch.Tensor) -> torch.Tensor:
        """``a_sent`` such that ``q_default + T1_ACTION_SCALE * a_sent == q_target``."""
        return (q_target - self.default_q) / self.official_scale

    def __call__(self, a_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(q_target, a_sent, q_raw)``."""
        q_raw = self.raw_joint_target(a_raw)
        q_target = self.clip_joint_target(q_raw)
        return q_target, self.official_sent_action(q_target), q_raw

    @staticmethod
    def oob_penalty(q_raw: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
        """Sum of squared joint overshoot (rad^2); strictly zero inside soft limits."""
        return (q_raw - q_target).square().sum(dim=-1)

    def soft_limit_excess(self, q_actual: torch.Tensor) -> torch.Tensor:
        """Normalized soft-limit violation of measured joint angles."""
        span = (self.soft_upper - self.soft_lower).clamp_min(1e-6)
        excess = (q_actual - self.soft_upper).clamp_min(0.0) + (self.soft_lower - q_actual).clamp_min(0.0)
        return excess / span
