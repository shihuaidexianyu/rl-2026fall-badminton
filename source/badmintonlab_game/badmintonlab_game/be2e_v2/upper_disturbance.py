"""Vectorized GPU upper-body disturbance generator for Stage 2A lower-body training."""

from __future__ import annotations

import torch

from .ready_anchor import NUM_UPPER_JOINTS, Q_ANCHOR_DICT, UPPER_JOINT_NAMES, URDF_HARD_LIMITS_DICT

MODE_READY: int = 0
MODE_EXPLOSIVE_SWING: int = 1
MODE_RANDOM_POSE: int = 2

# Presets in UPPER_JOINT_NAMES order:
# [Left_Shoulder_Pitch, Right_Shoulder_Pitch, Waist,
#  Left_Shoulder_Roll, Right_Shoulder_Roll,
#  Left_Elbow_Pitch, Right_Elbow_Pitch,
#  Left_Elbow_Yaw, Right_Elbow_Yaw]
_COCKED_PRESETS = (
    # Forehand backswing: Waist +1.05, arm pulled back
    (-0.85, 0.45, 1.05, -0.95, 1.35, -0.35, -1.25, -0.45, 0.25),
    # High forehand backswing: Waist +0.90, arm cocked behind shoulder
    (-0.75, -1.65, 0.90, -0.85, 0.85, -0.45, -1.55, -0.35, 0.80),
    # Backhand load: Waist -1.05, right arm folded left across chest
    (0.35, 0.25, -1.05, -1.05, 1.40, -0.25, -0.20, -0.50, 1.75),
    # Low defense load: Waist +1.15
    (-0.30, -0.40, 1.15, -1.10, 1.25, -0.80, -0.95, -1.00, 1.20),
)

_STRIKE_PRESETS = (
    # Forehand mid strike: Waist -1.10, right arm whip forward/right
    (0.45, -1.35, -1.10, -1.15, 0.95, -0.75, -1.85, -0.95, 1.55),
    # Forehand high smash/clear: Waist -0.95, overhead full extension
    (0.65, -2.55, -0.95, -1.20, 0.20, -0.55, -0.30, -0.80, 0.90),
    # Backhand mid whip: Waist +1.15, left arm counter-whip back
    (-0.75, -1.15, 1.15, -0.95, 1.15, -0.60, -0.15, -1.25, 1.85),
    # Backhand high clear: Waist +1.10, high extended arm
    (-0.65, -1.85, 1.10, -1.00, 1.30, -0.45, 0.20, -1.10, 1.15),
)


class UpperDisturbanceGenerator:
    """Drives the 9 upper-body DoFs (``Waist`` + L/R arms) with realistic explosive swing impulses.

    During ``MODE_EXPLOSIVE_SWING``, alternates sharply between cocked backswing and full-torque
    follow-through targets with overshoot amplification so the 4 Hz actuators hit rated URDF
    torque (25 Nm Waist, 18 Nm arms) and peak angular velocity.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        target_overshoot_lower_upper: tuple[torch.Tensor, torch.Tensor] | None = None,
        swing_interval_s: tuple[float, float] = (0.45, 1.35),
        random_interval_s: tuple[float, float] = (0.60, 1.60),
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = device
        self.swing_interval_s = swing_interval_s
        self.random_interval_s = random_interval_s

        self.q_anchor_upper = torch.tensor(
            [float(Q_ANCHOR_DICT[n]) for n in UPPER_JOINT_NAMES], dtype=torch.float32, device=device
        )
        hard_lo = torch.tensor(
            [float(URDF_HARD_LIMITS_DICT[n][0]) for n in UPPER_JOINT_NAMES], dtype=torch.float32, device=device
        )
        hard_hi = torch.tensor(
            [float(URDF_HARD_LIMITS_DICT[n][1]) for n in UPPER_JOINT_NAMES], dtype=torch.float32, device=device
        )
        margin = 0.12 * (hard_hi - hard_lo)
        self.safe_lo = hard_lo + margin
        self.safe_hi = hard_hi - margin

        if target_overshoot_lower_upper is not None:
            self.cmd_lo = target_overshoot_lower_upper[0].to(device=device, dtype=torch.float32)
            self.cmd_hi = target_overshoot_lower_upper[1].to(device=device, dtype=torch.float32)
        else:
            # Allow overshoot targets past hard stops to saturate 4 Hz PD torque cleanly.
            self.cmd_lo = hard_lo - 1.5
            self.cmd_hi = hard_hi + 1.5

        self.cocked_bank = torch.tensor(_COCKED_PRESETS, dtype=torch.float32, device=device)
        self.strike_bank = torch.tensor(_STRIKE_PRESETS, dtype=torch.float32, device=device)

        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.phase_idx = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.preset_idx = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.next_switch_t = torch.full((self.num_envs,), float("inf"), dtype=torch.float32, device=device)
        self.q_upper_target = self.q_anchor_upper.unsqueeze(0).expand(self.num_envs, NUM_UPPER_JOINTS).clone()
        self.burst_active = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.burst_end_t = torch.zeros(self.num_envs, dtype=torch.float32, device=device)

    def reset(self, env_ids: torch.Tensor, modes: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        m = len(env_ids)
        self.mode[env_ids] = modes.to(dtype=torch.long)
        self.phase_idx[env_ids] = 0
        self.preset_idx[env_ids] = torch.randint(0, self.cocked_bank.shape[0], (m,), device=self.device)
        self.q_upper_target[env_ids] = self.q_anchor_upper
        self.burst_active[env_ids] = False
        self.burst_end_t[env_ids] = 0.0

        # Schedule initial transition for non-ready modes
        gap = self.swing_interval_s[0] + torch.rand(m, device=self.device) * (
            self.swing_interval_s[1] - self.swing_interval_s[0]
        )
        active = modes != MODE_READY
        self.next_switch_t[env_ids] = torch.where(active, 0.25 + gap * 0.6, torch.full_like(gap, float("inf")))

    def step(self, clock: torch.Tensor) -> torch.Tensor:
        """Advance state machine by one 50 Hz step and return ``q_upper_target (N, 9)``."""
        due = clock >= self.next_switch_t
        if due.any():
            ids = due.nonzero(as_tuple=False).squeeze(-1)
            modes = self.mode[ids]

            is_swing = modes == MODE_EXPLOSIVE_SWING
            if is_swing.any():
                s_ids = ids[is_swing]
                sk = len(s_ids)
                phase = (self.phase_idx[s_ids] + 1) % 3
                self.phase_idx[s_ids] = phase
                # Phase 1: cocked backswing; Phase 2: explosive strike w/ overshoot; Phase 0: snap back to anchor
                new_preset = torch.randint(0, self.cocked_bank.shape[0], (sk,), device=self.device)
                self.preset_idx[s_ids] = torch.where(phase == 1, new_preset, self.preset_idx[s_ids])

                cocked = self.cocked_bank[self.preset_idx[s_ids]]
                strike = self.strike_bank[self.preset_idx[s_ids]]
                anchor = self.q_anchor_upper.unsqueeze(0).expand(sk, NUM_UPPER_JOINTS)

                # Overshoot strike delta by 1.8x so 4 Hz PD saturates 25 Nm Waist & 18 Nm Arms immediately
                over_strike = (anchor + 1.8 * (strike - anchor)).clamp(self.cmd_lo, self.cmd_hi)
                target = torch.where(
                    (phase == 1).unsqueeze(-1),
                    cocked,
                    torch.where((phase == 2).unsqueeze(-1), over_strike, anchor),
                )
                self.q_upper_target[s_ids] = target
                # Fast turn-around from backswing -> strike (0.20..0.32 s); longer between rallies
                dt_next = torch.where(
                    phase == 1,
                    0.20 + torch.rand(sk, device=self.device) * 0.14,
                    torch.where(
                        phase == 2,
                        0.28 + torch.rand(sk, device=self.device) * 0.18,
                        self.swing_interval_s[0]
                        + torch.rand(sk, device=self.device) * (self.swing_interval_s[1] - self.swing_interval_s[0]),
                    ),
                )
                self.next_switch_t[s_ids] = clock[s_ids] + dt_next
                self.burst_end_t[s_ids] = clock[s_ids] + 0.35

            is_rand = modes == MODE_RANDOM_POSE
            if is_rand.any():
                r_ids = ids[is_rand]
                rk = len(r_ids)
                u = torch.rand((rk, NUM_UPPER_JOINTS), device=self.device)
                self.q_upper_target[r_ids] = self.safe_lo + u * (self.safe_hi - self.safe_lo)
                r_gap = self.random_interval_s[0] + torch.rand(rk, device=self.device) * (
                    self.random_interval_s[1] - self.random_interval_s[0]
                )
                self.next_switch_t[r_ids] = clock[r_ids] + r_gap
                self.burst_end_t[r_ids] = clock[r_ids] + 0.30

            # Force unused modes (if any) back to anchor
            other = (~is_swing) & (~is_rand)
            if other.any():
                o_ids = ids[other]
                self.q_upper_target[o_ids] = self.q_anchor_upper
                self.next_switch_t[o_ids] = float("inf")

        self.burst_active = (self.mode != MODE_READY) & (clock < self.burst_end_t)
        return self.q_upper_target
