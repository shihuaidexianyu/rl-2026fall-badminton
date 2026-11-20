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
# Matched to the working Booster T1 physical exploration envelope (~0.25-0.45 rad on hips/knees):
# Hip / Knee / Waist:    0.55 (= 0.275 rad ~ 16 deg), cap 0.90 (= 0.45 rad ~ 26 deg).
# Ankles:                0.35 (= 0.175 rad ~ 10 deg), cap 0.65 (= 0.325 rad ~ 19 deg).
# Shoulders / Elbows:    0.35 (= 0.175 rad ~ 10 deg), cap 0.80 (= 0.40 rad ~ 23 deg).
# Head:                  0.12 (= 0.06 rad ~ 3.4 deg), cap 0.25 (= 0.125 rad ~ 7 deg).
STD_MIN: float = 0.03


def per_joint_std_bounds(joint_names: Sequence[str]) -> tuple[list[float], list[float], list[float]]:
    """Return ``(init_std, min_std, max_std)`` lists in training action units."""
    init_std: list[float] = []
    min_std: list[float] = []
    max_std: list[float] = []
    for name in joint_names:
        if "Shoulder" in name or "Elbow" in name:
            init_std.append(0.35)
            max_std.append(0.80)
        elif "Head" in name:
            init_std.append(0.12)
            max_std.append(0.25)
        elif "Ankle" in name:
            init_std.append(0.35)
            max_std.append(0.65)
        else:
            init_std.append(0.55)
            max_std.append(0.90)
        min_std.append(STD_MIN)
    return init_std, min_std, max_std


class Be2eActionContract:
    """Maps uniform-radian policy actions to clipped joint targets and official ``a_sent``."""

    def __init__(
        self,
        default_q: torch.Tensor,
        official_scale: torch.Tensor,
        soft_lower: torch.Tensor,
        soft_upper: torch.Tensor,
        train_scale: float = TRAIN_ACTION_SCALE,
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

    def to(self, device) -> Be2eActionContract:
        return Be2eActionContract(
            self.default_q.to(device),
            self.official_scale.to(device),
            self.soft_lower.to(device),
            self.soft_upper.to(device),
            train_scale=self.train_scale,
        )

    def raw_joint_target(self, a_raw: torch.Tensor) -> torch.Tensor:
        return self.default_q + self.train_scale * a_raw

    def clip_joint_target(self, q_raw: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(q_raw, self.soft_upper), self.soft_lower)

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
