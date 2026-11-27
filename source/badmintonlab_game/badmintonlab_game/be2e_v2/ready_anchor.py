"""Phase 0 calibrated ready-stance constants and full-torque decoupled action contract."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from badmintonlab_game.be2e.obs_layout import OFFICIAL_T1_JOINT_NAMES
from badmintonlab_game.skill.contract import NUM_JOINTS

# Disjoint joint partitions ordered in OFFICIAL_T1_JOINT_NAMES articulation order.
HEAD_JOINT_NAMES: tuple[str, ...] = ("AAHead_yaw", "Head_pitch")
UPPER_JOINT_NAMES: tuple[str, ...] = (
    "Left_Shoulder_Pitch",
    "Right_Shoulder_Pitch",
    "Waist",
    "Left_Shoulder_Roll",
    "Right_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Right_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Right_Elbow_Yaw",
)
LEG_JOINT_NAMES: tuple[str, ...] = (
    "Left_Hip_Pitch",
    "Right_Hip_Pitch",
    "Left_Hip_Roll",
    "Right_Hip_Roll",
    "Left_Hip_Yaw",
    "Right_Hip_Yaw",
    "Left_Knee_Pitch",
    "Right_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Right_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Ankle_Roll",
)

HEAD_JOINT_INDICES: tuple[int, ...] = tuple(OFFICIAL_T1_JOINT_NAMES.index(n) for n in HEAD_JOINT_NAMES)
UPPER_JOINT_INDICES: tuple[int, ...] = tuple(OFFICIAL_T1_JOINT_NAMES.index(n) for n in UPPER_JOINT_NAMES)
LEG_JOINT_INDICES: tuple[int, ...] = tuple(OFFICIAL_T1_JOINT_NAMES.index(n) for n in LEG_JOINT_NAMES)

NUM_HEAD_JOINTS: int = len(HEAD_JOINT_NAMES)
NUM_UPPER_JOINTS: int = len(UPPER_JOINT_NAMES)
NUM_LEG_JOINTS: int = len(LEG_JOINT_NAMES)

assert NUM_HEAD_JOINTS == 2 and NUM_UPPER_JOINTS == 9 and NUM_LEG_JOINTS == 12
assert sorted(HEAD_JOINT_INDICES + UPPER_JOINT_INDICES + LEG_JOINT_INDICES) == list(range(NUM_JOINTS))

READY_ROOT_Z: float = 0.654816
"""Exact 3D flat-sole pelvis/root height for ``squat_45deg`` at 5 deg forward lean (Phase 0 audit)."""

READY_PITCH_RAD: float = math.radians(5.0)
"""Forward trunk pitch lean (rad) for the athletic ready stance."""

DEFAULT_ROOT_Z: float = 0.70
"""Official URDF/BOOSTER_T1_CFG fallback spawn height."""

# Calibrated forehand-serve spawn zone for right-handed Booster T1 (shuttle drops at (-2.55, 0.0, 2.20)).
# Spawning pelvis at y in [+0.20, +0.45] places y=0 directly inside the right-hand forehand sweet zone (-0.32 m).
V2_SERVE_SPAWN_X: tuple[float, float] = (-2.95, -2.75)
V2_SERVE_SPAWN_Y: tuple[float, float] = (0.20, 0.45)
V2_SERVE_SPAWN_YAW: tuple[float, float] = (-0.08, 0.08)
# Pelvis offset from shuttle drop XY (-2.55, 0.0) so torso/head stay 44 cm clear of the vertical drop line
# while the right-hand forehand sweet zone sits directly on (-2.55, 0.0).
V2_SERVE_PELVIS_OFFSET_XY: tuple[float, float] = (-0.28, 0.34)

DEFAULT_Q_DICT: dict[str, float] = {
    "AAHead_yaw": 0.0,
    "Head_pitch": 0.0,
    "Waist": 0.0,
    "Left_Shoulder_Pitch": 0.2,
    "Right_Shoulder_Pitch": 0.2,
    "Left_Shoulder_Roll": -1.3,
    "Right_Shoulder_Roll": 1.3,
    "Left_Elbow_Pitch": 0.0,
    "Right_Elbow_Pitch": 0.0,
    "Left_Elbow_Yaw": -0.5,
    "Right_Elbow_Yaw": 0.5,
    "Left_Hip_Pitch": -0.2,
    "Right_Hip_Pitch": -0.2,
    "Left_Hip_Roll": 0.0,
    "Right_Hip_Roll": 0.0,
    "Left_Hip_Yaw": 0.0,
    "Right_Hip_Yaw": 0.0,
    "Left_Knee_Pitch": 0.4,
    "Right_Knee_Pitch": 0.4,
    "Left_Ankle_Pitch": -0.2,
    "Right_Ankle_Pitch": -0.2,
    "Left_Ankle_Roll": 0.0,
    "Right_Ankle_Roll": 0.0,
}

# Phase 0 verified: squat_45deg + upper_sym_neutral (5 deg forward lean, flat soles, 0 cliff across 4 strokes).
Q_READY_DICT: dict[str, float] = {
    "AAHead_yaw": 0.0,
    "Head_pitch": 0.0,
    "Waist": 0.0,
    "Left_Shoulder_Pitch": -0.5857,
    "Right_Shoulder_Pitch": -0.5857,
    "Left_Shoulder_Roll": -1.1362,
    "Right_Shoulder_Roll": 1.1362,
    "Left_Elbow_Pitch": -0.6583,
    "Right_Elbow_Pitch": -0.6583,
    "Left_Elbow_Yaw": -1.4425,
    "Right_Elbow_Yaw": 1.4425,
    "Left_Hip_Pitch": -0.5825,
    "Right_Hip_Pitch": -0.5825,
    "Left_Hip_Roll": 0.1200,
    "Right_Hip_Roll": -0.1200,
    "Left_Hip_Yaw": -0.0646,
    "Right_Hip_Yaw": 0.0646,
    "Left_Knee_Pitch": 0.7854,
    "Right_Knee_Pitch": 0.7854,
    "Left_Ankle_Pitch": -0.2940,
    "Right_Ankle_Pitch": -0.2940,
    "Left_Ankle_Roll": -0.1362,
    "Right_Ankle_Roll": 0.1362,
}

# Closed-chain 4 Hz gravity-compensation anchor from Phase 0 audit (Head forced to 0.0).
Q_ANCHOR_DICT: dict[str, float] = {
    "AAHead_yaw": 0.0,
    "Head_pitch": 0.0,
    "Waist": 0.00081,
    "Left_Shoulder_Pitch": -0.65169,
    "Right_Shoulder_Pitch": -0.66469,
    "Left_Shoulder_Roll": -1.08112,
    "Right_Shoulder_Roll": 1.07007,
    "Left_Elbow_Pitch": -0.65810,
    "Right_Elbow_Pitch": -0.65788,
    "Left_Elbow_Yaw": -1.45937,
    "Right_Elbow_Yaw": 1.47127,
    "Left_Hip_Pitch": -0.50866,
    "Right_Hip_Pitch": -0.50662,
    "Left_Hip_Roll": 0.12950,
    "Right_Hip_Roll": -0.12549,
    "Left_Hip_Yaw": -0.03672,
    "Right_Hip_Yaw": 0.03440,
    "Left_Knee_Pitch": 0.57129,
    "Right_Knee_Pitch": 0.56817,
    "Left_Ankle_Pitch": -0.23859,
    "Right_Ankle_Pitch": -0.23713,
    "Left_Ankle_Roll": -0.11835,
    "Right_Ankle_Roll": 0.11946,
}

# Per-joint action scale calibrated to actual URDF tau_eff / Kp so |a| ~ 1.0 saturates peak motor torque.
V2_ACTION_SCALE_DICT: dict[str, float] = {
    "AAHead_yaw": 0.0,
    "Head_pitch": 0.0,
    "Waist": 0.85,
    "Left_Shoulder_Pitch": 0.85,
    "Right_Shoulder_Pitch": 0.85,
    "Left_Shoulder_Roll": 0.85,
    "Right_Shoulder_Roll": 0.85,
    "Left_Elbow_Pitch": 0.85,
    "Right_Elbow_Pitch": 0.85,
    "Left_Elbow_Yaw": 0.85,
    "Right_Elbow_Yaw": 0.85,
    "Left_Hip_Pitch": 1.10,
    "Right_Hip_Pitch": 1.10,
    "Left_Hip_Roll": 0.85,
    "Right_Hip_Roll": 0.85,
    "Left_Hip_Yaw": 0.85,
    "Right_Hip_Yaw": 0.85,
    "Left_Knee_Pitch": 1.20,
    "Right_Knee_Pitch": 1.20,
    "Left_Ankle_Pitch": 0.55,
    "Right_Ankle_Pitch": 0.55,
    "Left_Ankle_Roll": 0.80,
    "Right_Ankle_Roll": 0.80,
}

# Official eval-play T1_ACTION_SCALE = 0.5 * effort_limit_sim / Kp (Phase 0 verified).
OFFICIAL_SCALE_DICT: dict[str, float] = {
    "AAHead_yaw": 3.07833,
    "Head_pitch": 3.07833,
    "Waist": 1.12579,
    "Left_Shoulder_Pitch": 1.07307,
    "Right_Shoulder_Pitch": 1.07307,
    "Left_Shoulder_Roll": 1.07307,
    "Right_Shoulder_Roll": 1.07307,
    "Left_Elbow_Pitch": 1.07307,
    "Right_Elbow_Pitch": 1.07307,
    "Left_Elbow_Yaw": 1.07307,
    "Right_Elbow_Yaw": 1.07307,
    "Left_Hip_Pitch": 1.49277,
    "Right_Hip_Pitch": 1.49277,
    "Left_Hip_Roll": 1.12579,
    "Right_Hip_Roll": 1.12579,
    "Left_Hip_Yaw": 1.12579,
    "Right_Hip_Yaw": 1.12579,
    "Left_Knee_Pitch": 1.62418,
    "Right_Knee_Pitch": 1.62418,
    "Left_Ankle_Pitch": 1.50597,
    "Right_Ankle_Pitch": 1.50597,
    "Left_Ankle_Roll": 1.18115,
    "Right_Ankle_Roll": 1.18115,
}

# Exact URDF revolute limits from robots/T1/T1_23dof.urdf.
URDF_HARD_LIMITS_DICT: dict[str, tuple[float, float]] = {
    "AAHead_yaw": (-1.0472, 1.0472),
    "Head_pitch": (-0.3491, 0.8552),
    "Waist": (-1.5700, 1.5700),
    "Left_Shoulder_Pitch": (-3.2900, 1.1800),
    "Right_Shoulder_Pitch": (-3.2900, 1.1868),
    "Left_Shoulder_Roll": (-1.5770, 0.0000),
    "Right_Shoulder_Roll": (0.0000, 1.5770),
    "Left_Elbow_Pitch": (-2.2340, 2.2340),
    "Right_Elbow_Pitch": (-2.2340, 2.2340),
    "Left_Elbow_Yaw": (-2.1402, 1.6844),
    "Right_Elbow_Yaw": (-1.6844, 2.1402),
    "Left_Hip_Pitch": (-3.0020, 2.2166),
    "Right_Hip_Pitch": (-3.0020, 2.2166),
    "Left_Hip_Roll": (-0.2000, 1.5700),
    "Right_Hip_Roll": (-1.5700, 0.2000),
    "Left_Hip_Yaw": (-1.0000, 1.0000),
    "Right_Hip_Yaw": (-1.0000, 1.0000),
    "Left_Knee_Pitch": (0.0000, 2.1817),
    "Right_Knee_Pitch": (0.0000, 2.1817),
    "Left_Ankle_Pitch": (-0.8700, 0.3500),
    "Right_Ankle_Pitch": (-0.8700, 0.3500),
    "Left_Ankle_Roll": (-0.4400, 0.4400),
    "Right_Ankle_Roll": (-0.4400, 0.4400),
}


def ordered_joint_tensor(mapping: dict[str, float], joint_names: Sequence[str] = OFFICIAL_T1_JOINT_NAMES) -> torch.Tensor:
    """Pack a per-joint dict into a float32 tensor in ``joint_names`` order."""
    return torch.tensor([float(mapping[name]) for name in joint_names], dtype=torch.float32)


def per_leg_std_bounds(profile: str = "default") -> tuple[list[float], list[float], list[float]]:
    """Return ``(init_std, min_std, max_std)`` lists in ``LEG_JOINT_NAMES`` order (12 DoF)."""
    profiles = {
        "default": {"hip_knee": (0.32, 0.03, 0.65), "ankle": (0.22, 0.03, 0.45)},
        "polish": {"hip_knee": (0.18, 0.03, 0.45), "ankle": (0.14, 0.03, 0.35)},
        "unleash": {"hip_knee": (0.24, 0.03, 0.55), "ankle": (0.18, 0.03, 0.40)},
    }
    if profile not in profiles:
        raise ValueError(f"Unknown leg std profile {profile!r}; expected one of {sorted(profiles)}")
    cfg = profiles[profile]
    init_s: list[float] = []
    min_s: list[float] = []
    max_s: list[float] = []
    for name in LEG_JOINT_NAMES:
        i_val, lo_val, hi_val = cfg["ankle"] if "Ankle" in name else cfg["hip_knee"]
        init_s.append(i_val)
        min_s.append(lo_val)
        max_s.append(hi_val)
    return init_s, min_s, max_s


class V2ActionContract:
    """Decoupled ``q_anchor + action_scale * a_policy`` contract with legal PD overshoot headroom."""

    def __init__(
        self,
        *,
        q_ready: torch.Tensor | None = None,
        q_anchor: torch.Tensor | None = None,
        default_q: torch.Tensor | None = None,
        action_scale: torch.Tensor | None = None,
        official_scale: torch.Tensor | None = None,
        hard_lower: torch.Tensor | None = None,
        hard_upper: torch.Tensor | None = None,
        target_overshoot_scale: float = 2.2,
    ) -> None:
        provided = [t for t in (q_ready, q_anchor, default_q, action_scale, official_scale, hard_lower, hard_upper) if t is not None]
        target_dev = next((t.device for t in provided if t.device.type != "cpu"), provided[0].device if provided else torch.device("cpu"))
        self.q_ready = (ordered_joint_tensor(Q_READY_DICT) if q_ready is None else q_ready.detach().clone()).to(
            device=target_dev, dtype=torch.float32
        )
        self.q_anchor = (ordered_joint_tensor(Q_ANCHOR_DICT) if q_anchor is None else q_anchor.detach().clone()).to(
            device=target_dev, dtype=torch.float32
        )
        self.default_q = (
            ordered_joint_tensor(DEFAULT_Q_DICT) if default_q is None else default_q.detach().clone()
        ).to(device=target_dev, dtype=torch.float32)
        self.action_scale = (
            ordered_joint_tensor(V2_ACTION_SCALE_DICT) if action_scale is None else action_scale.detach().clone()
        ).to(device=target_dev, dtype=torch.float32)
        self.official_scale = (
            ordered_joint_tensor(OFFICIAL_SCALE_DICT) if official_scale is None else official_scale.detach().clone()
        ).to(device=target_dev, dtype=torch.float32)
        if hard_lower is None or hard_upper is None:
            hard_lower = torch.tensor([URDF_HARD_LIMITS_DICT[n][0] for n in OFFICIAL_T1_JOINT_NAMES], dtype=torch.float32)
            hard_upper = torch.tensor([URDF_HARD_LIMITS_DICT[n][1] for n in OFFICIAL_T1_JOINT_NAMES], dtype=torch.float32)
        self.hard_lower = hard_lower.detach().clone().to(device=target_dev, dtype=torch.float32)
        self.hard_upper = hard_upper.detach().clone().to(device=target_dev, dtype=torch.float32)
        self.target_overshoot_scale = float(max(0.0, target_overshoot_scale))

        for name, val in (
            ("q_ready", self.q_ready),
            ("q_anchor", self.q_anchor),
            ("default_q", self.default_q),
            ("action_scale", self.action_scale),
            ("official_scale", self.official_scale),
            ("hard_lower", self.hard_lower),
            ("hard_upper", self.hard_upper),
        ):
            if val.shape != (NUM_JOINTS,):
                raise ValueError(f"{name} shape {tuple(val.shape)} != ({NUM_JOINTS},)")
        if torch.any(self.official_scale <= 0.0):
            raise ValueError("official_scale must be strictly positive")
        if torch.any(self.hard_lower > self.hard_upper):
            raise ValueError("hard_lower exceeds hard_upper")

        self.leg_idx = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long, device=self.q_anchor.device)
        self.upper_idx = torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long, device=self.q_anchor.device)
        self.head_idx = torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long, device=self.q_anchor.device)

        head_mask = torch.zeros(NUM_JOINTS, dtype=torch.bool, device=self.q_anchor.device)
        head_mask[self.head_idx] = True
        self.head_mask = head_mask
        # Lock Head q_anchor to 0.0 cleanly and allow overshoot everywhere else.
        self.q_anchor[self.head_idx] = 0.0
        self.q_ready[self.head_idx] = 0.0
        overshoot_margin = self.target_overshoot_scale * self.official_scale * (~head_mask).to(dtype=torch.float32)
        self.target_lower = torch.where(head_mask, torch.zeros_like(self.hard_lower), self.hard_lower - overshoot_margin)
        self.target_upper = torch.where(head_mask, torch.zeros_like(self.hard_upper), self.hard_upper + overshoot_margin)

    def to(self, device: torch.device | str) -> V2ActionContract:
        return V2ActionContract(
            q_ready=self.q_ready.to(device),
            q_anchor=self.q_anchor.to(device),
            default_q=self.default_q.to(device),
            action_scale=self.action_scale.to(device),
            official_scale=self.official_scale.to(device),
            hard_lower=self.hard_lower.to(device),
            hard_upper=self.hard_upper.to(device),
            target_overshoot_scale=self.target_overshoot_scale,
        )

    def leg_action_to_target(self, a_leg: torch.Tensor) -> torch.Tensor:
        """Convert 12-DoF leg policy action to target joint angles around ``q_anchor``."""
        q_raw = self.q_anchor[self.leg_idx] + self.action_scale[self.leg_idx] * a_leg
        return torch.clamp(q_raw, self.target_lower[self.leg_idx], self.target_upper[self.leg_idx])

    def upper_action_to_target(self, a_upper: torch.Tensor) -> torch.Tensor:
        """Convert 9-DoF upper policy action to target joint angles around ``q_anchor``."""
        q_raw = self.q_anchor[self.upper_idx] + self.action_scale[self.upper_idx] * a_upper
        return torch.clamp(q_raw, self.target_lower[self.upper_idx], self.target_upper[self.upper_idx])

    def compose_full_targets(self, q_leg_target: torch.Tensor, q_upper_target: torch.Tensor | None = None) -> torch.Tensor:
        """Scatter leg (12) + upper (9, defaults to ``q_anchor``) into 23-joint order with Head locked at 0."""
        batch_shape = q_leg_target.shape[:-1]
        full = self.q_anchor.expand(*batch_shape, NUM_JOINTS).clone()
        full[..., self.leg_idx] = q_leg_target
        if q_upper_target is not None:
            full[..., self.upper_idx] = q_upper_target
        full[..., self.head_idx] = 0.0
        return full

    def to_official_action(self, q_target_23: torch.Tensor) -> torch.Tensor:
        """Inverse map from 23-joint ``q_target`` to ``eval-play`` action ``(q_target - default_q) / official_scale``."""
        return (q_target_23 - self.default_q) / self.official_scale

    def from_official_action(self, a_eval_23: torch.Tensor) -> torch.Tensor:
        """Forward map from ``eval-play`` action to physical ``q_target``."""
        return self.default_q + self.official_scale * a_eval_23

    def hard_limit_excess(
        self,
        q_actual: torch.Tensor,
        *,
        joint_indices: torch.Tensor | Sequence[int] | None = None,
        margin_frac: float = 0.04,
    ) -> torch.Tensor:
        """Normalized excess when measured ``q_actual`` approaches URDF hard stops.

        Returns 0 inside ``[lo + margin, hi - margin]`` where ``margin = margin_frac * (hi - lo)``,
        rising linearly to 1.0 when ``q_actual`` reaches a hard limit. Never apply to ``q_target``.
        """
        idx = slice(None) if joint_indices is None else joint_indices
        lo = self.hard_lower[idx]
        hi = self.hard_upper[idx]
        margin = (float(margin_frac) * (hi - lo)).clamp_min(1e-6)
        safe_lo = lo + margin
        safe_hi = hi - margin
        excess = (q_actual - safe_hi).clamp_min(0.0) + (safe_lo - q_actual).clamp_min(0.0)
        return excess / margin
