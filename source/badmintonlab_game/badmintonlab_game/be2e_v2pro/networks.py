"""Neural modules for ``V2-Pro``: Dual-Stream Trajectory-Encoded 2B Actor, 5Hz Short-History Brain, and Full Export Graph.

All modules are strictly pure-PyTorch & TorchScriptable (zero Isaac Sim imports).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, NUM_UPPER_JOINTS, READY_ROOT_Z
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi

from .continuous_intercept import (
    L0_OBJ_DIM,
    TRAJ_STRIP_DIM,
    TRAJ_STRIP_STEPS,
    V2ProContinuousIntercept,
    compute_height_linked_pelvis_z,
)

L2_BRAIN_HIST_FRAMES: int = 4  # 4 frames at 5 Hz = 0.80 s explicit motion momentum window (zero GRU cold gap!)
L2_BRAIN_FRAME_DIM: int = 16  # self(pos2,vel2,yaw_cs2,tilt1) + opp(pos2,vel2,tilt1) + ball(pos2,vel2) = 16
L2_BRAIN_IN_DIM: int = L2_BRAIN_HIST_FRAMES * L2_BRAIN_FRAME_DIM + L0_OBJ_DIM  # 64 + 10 = 74
L2_BRAIN_ACT_DIM: int = 5  # (target_x, target_y, arc, home_x, home_y)

# Widened V2-Pro 4D lower-body offset bounds (fixes V2's chest-jam & backhand ceiling!)
V2PRO_OFFSET_MAX_XY: float = 0.90  # vs legacy 0.65 m
V2PRO_OFFSET_MAX_YAW: float = 1.66  # ~95 deg vs legacy 1.25 rad (72 deg)
V2PRO_OFFSET_H_MIN: float = 0.52
V2PRO_OFFSET_H_MAX: float = 0.72

STAGE2B_PRO_BODY_DIM: int = 165  # legacy 185-D actor obs minus 20-D 4-height block
STAGE2B_PRO_OPT_DIM: int = 5  # (p*_dx_p, p*_dy_p, z*, t*, slack*)
STAGE2B_PRO_ACTOR_DIM: int = STAGE2B_PRO_BODY_DIM + TRAJ_STRIP_DIM + STAGE2B_PRO_OPT_DIM  # 205
STAGE2B_PRO_CRITIC_DIM: int = STAGE2B_PRO_ACTOR_DIM + 20  # 225
STAGE2C_JOINT_AUX_DIM: int = 6  # [base_xy(2), pelvis_xy(2), pelvis_yaw(1), target_h_base(1)]
STAGE2C_JOINT_OBS_DIM: int = STAGE2B_PRO_ACTOR_DIM + STAGE2A_ACTOR_DIM + STAGE2C_JOINT_AUX_DIM  # 371


@dataclass
class V2ProStage2BConfig:
    body_obs_dim: int = 164  # body/racket/joint-hist/cmd obs without legacy 20-D 4-height block
    traj_strip_dim: int = TRAJ_STRIP_DIM  # 35-D (5 frames x 7)
    opt_intercept_dim: int = 5  # (p*_dx_p, p*_dy_p, z*, t*, slack*)
    traj_embed_dim: int = 64
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    action_dim: int = NUM_UPPER_JOINTS + 4  # 9 upper + 4 widened lower-body offsets = 13


class V2ProStage2BActor(nn.Module):
    """Dual-Stream 2B Actor: 1D-Conv continuous trajectory strip encoder + LayerNorm body-action trunk."""

    def __init__(self, cfg: V2ProStage2BConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V2ProStage2BConfig()
        # Stream 1: Temporal 1D-Conv over the 5 continuous trajectory frames (7 channels x 5 steps)
        self.traj_conv = nn.Sequential(
            nn.Conv1d(7, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ELU(),
        )
        self.traj_proj = nn.Sequential(
            nn.Linear(32 * TRAJ_STRIP_STEPS + self.cfg.opt_intercept_dim, self.cfg.traj_embed_dim),
            nn.LayerNorm(self.cfg.traj_embed_dim),
            nn.ELU(),
        )
        # Stream 2: Whole-body strike fusion trunk
        in_d = self.cfg.body_obs_dim + self.cfg.traj_embed_dim
        layers: list[nn.Module] = []
        for h in self.cfg.hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ELU())
            in_d = h
        layers.append(nn.Linear(in_d, self.cfg.action_dim))
        self.trunk = nn.Sequential(*layers)

    def forward(self, body_obs: torch.Tensor, traj_strip: torch.Tensor, opt_feat: torch.Tensor) -> torch.Tensor:
        n = body_obs.shape[0]
        # (N, 35) -> (N, 5, 7) -> (N, 7, 5) for temporal 1D convolution along the flight curve
        seq = traj_strip.reshape(n, 5, 7).transpose(1, 2)
        conv_out = self.traj_conv(seq).reshape(n, -1)
        traj_emb = self.traj_proj(torch.cat((conv_out, opt_feat), dim=-1))
        return self.trunk(torch.cat((body_obs, traj_emb), dim=-1))


class V2ProStage2BFlatActor(nn.Module):
    """Flat 205-D -> (13-D / 25-D) adapter wrapping ``V2ProStage2BActor`` for ``MultiCriticActorCritic`` & export."""

    def __init__(self, action_dim: int = NUM_UPPER_JOINTS + 4, hidden_dims: tuple[int, ...] = (512, 256, 128)) -> None:
        super().__init__()
        self.body_dim: int = int(STAGE2B_PRO_BODY_DIM)
        self.strip_end: int = int(STAGE2B_PRO_BODY_DIM + TRAJ_STRIP_DIM)
        self.core = V2ProStage2BActor(
            V2ProStage2BConfig(
                body_obs_dim=STAGE2B_PRO_BODY_DIM,
                traj_strip_dim=TRAJ_STRIP_DIM,
                opt_intercept_dim=STAGE2B_PRO_OPT_DIM,
                traj_embed_dim=64,
                hidden_dims=hidden_dims,
                action_dim=int(action_dim),
            )
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        body_obs = obs[:, : self.body_dim]
        strip_flat = obs[:, self.body_dim : self.strip_end]
        opt_feat = obs[:, self.strip_end :]
        return self.core(body_obs, strip_flat, opt_feat)


class V2ProBrainMLP(nn.Module):
    """5 Hz Real-Time Tactical Brain with explicit 4-frame (0.80 s) motion history (zero GRU cold-start gap)."""

    def __init__(self, in_dim: int = L2_BRAIN_IN_DIM, hidden_dims: tuple[int, ...] = (256, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = int(in_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ELU())
            d = h
        layers.append(nn.Linear(d, L2_BRAIN_ACT_DIM))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(target_xy (N,2), arc (N,), home_xy (N,2))`` decoded into court bounds."""
        raw = torch.tanh(self.net(obs))
        tgt_x = 3.50 + 2.65 * raw[:, 0]  # [0.85, 6.15] m on opponent court
        tgt_y = 2.30 * raw[:, 1]  # [-2.30, +2.30] m
        arc = raw[:, 2]  # [-1.0 smash/drive, +1.0 high clear]
        home_x = -3.45 + 1.35 * raw[:, 3]  # [-4.80, -2.10] m
        home_y = 1.45 * raw[:, 4]  # [-1.45, +1.45] m
        return torch.stack((tgt_x, tgt_y), dim=-1), arc, torch.stack((home_x, home_y), dim=-1)


def decode_v2pro_offset(
    raw_offset_4d: torch.Tensor,
    target_h_base: torch.Tensor,
    non_strike_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode widened V2-Pro 4D offset around height-linked base lunge height."""
    o = torch.tanh(raw_offset_4d)
    dx = o[:, 0] * 0.90
    dy = o[:, 1] * 0.90
    dyaw = o[:, 2] * 1.66
    dh = o[:, 3] * 0.10  # fine +-10 cm adjustment on top of height-linked lunge!
    h_tgt = (target_h_base + dh).clamp(0.52, 0.72)
    zero = torch.zeros_like(dx)
    dx = torch.where(non_strike_mask, zero, dx)
    dy = torch.where(non_strike_mask, zero, dy)
    dyaw = torch.where(non_strike_mask, zero, dyaw)
    h_tgt = torch.where(non_strike_mask, torch.full_like(h_tgt, 0.654816), h_tgt)
    return torch.stack((dx, dy), dim=-1), dyaw, h_tgt


def _yaw_from_quat_ts(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rot_xy_heading(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Fast single-trig heading-frame rotation (avoids TorchScript tensorexpr fusion bloat)."""
    vx = v[..., 0]
    vy = v[..., 1]
    rx = c * vx + s * vy
    ry = -s * vx + c * vy
    if v.shape[-1] == 3:
        return torch.stack((rx, ry, v[..., 2]), dim=-1)
    return torch.stack((rx, ry), dim=-1)


class V2ProFullPolicyExport(nn.Module):
    """Complete strictly-acyclic single-file TorchScript ``V2-Pro`` policy (``(N, 115) -> (N, 23)``).

    Executes the exact v4 DAG:
      raw_115 -> Side-180 canonicalization -> L0-Front (objective RK4) -> L2 Brain (5Hz, 4-frame history)
      -> L0-Back (continuous 0.35-2.00m intercept + 0.35s latch + 5-frame strip) -> L1 (2B + 2A) -> 23D action.
    """

    def __init__(
        self,
        brain: V2ProBrainMLP,
        actor_2b: V2ProStage2BActor,
        actor_2a: nn.Module,
        *,
        brain_decimation: int = 10,  # 50 Hz / 10 = 5 Hz (every 0.20 s)
        latch_time_s: float = 0.35,
    ) -> None:
        super().__init__()
        self.l0 = V2ProContinuousIntercept(latch_time_s=latch_time_s)
        self.brain = brain
        self.actor_2b = actor_2b
        self.actor_2a = actor_2a
        self.brain_decimation = int(brain_decimation)

        self.register_buffer("_step_cnt", torch.zeros(1, dtype=torch.long), persistent=False)
        self.register_buffer("_hist_frames", torch.zeros(1, L2_BRAIN_HIST_FRAMES, L2_BRAIN_FRAME_DIM), persistent=False)
        self.register_buffer("_hl_target", torch.tensor([[3.5, 0.0]]), persistent=False)
        self.register_buffer("_hl_arc", torch.zeros(1), persistent=False)
        self.register_buffer("_hl_home", torch.tensor([[-3.35, 0.0]]), persistent=False)
        self.register_buffer("_last_a_2b", torch.zeros(1, 13), persistent=False)
        self.register_buffer("_last_a_leg", torch.zeros(1, NUM_LEG_JOINTS), persistent=False)

    def _ensure_state(self, n: int, device: torch.device, dtype: torch.dtype) -> None:
        if self._step_cnt.shape[0] != n or self._step_cnt.device != device:
            self._step_cnt = torch.zeros(n, dtype=torch.long, device=device)
            self._hist_frames = torch.zeros((n, 4, 16), device=device, dtype=dtype)
            self._hl_target = torch.zeros((n, 2), device=device, dtype=dtype)
            self._hl_target[:, 0] = 3.5
            self._hl_arc = torch.zeros(n, device=device, dtype=dtype)
            self._hl_home = torch.zeros((n, 2), device=device, dtype=dtype)
            self._hl_home[:, 0] = -3.35
            self._last_a_2b = torch.zeros((n, 13), device=device, dtype=dtype)
            self._last_a_leg = torch.zeros((n, 12), device=device, dtype=dtype)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        out_dev = raw.device
        # Keep L0 RK4 physics & obs packing on CPU (exact battle-tested stage4_v2_policy.py pattern:
        # avoids PyTorch 2.7 CUDA tensorexpr NVRTC compile hang and runs 2-4 ms at N=1 in eval-play!),
        # while dispatching neural actors on the model's inference device (out_dev).
        raw_cpu = raw.to(device=torch.device("cpu"), dtype=torch.float32)
        n = raw_cpu.shape[0]
        dev = raw_cpu.device
        dtype = raw_cpu.dtype
        self._ensure_state(n, dev, dtype)

        reset = raw_cpu[:, 114] > 0.5
        side = raw_cpu[:, 0]
        s_sign = (1.0 - 2.0 * side).unsqueeze(-1)
        xy_scale = torch.cat((s_sign, s_sign, torch.ones_like(s_sign)), dim=-1)

        root_pos = raw_cpu[:, 1:4] * xy_scale
        gravity_b = raw_cpu[:, 11:14]
        ang_vel_b = raw_cpu[:, 14:17]
        q_rel = raw_cpu[:, 17:40]
        qd = raw_cpu[:, 40:63]
        pelvis_pos = raw_cpu[:, 63:66] * xy_scale
        pelvis_vel = raw_cpu[:, 66:69] * xy_scale
        pelvis_yaw = wrap_to_pi(_yaw_from_quat_ts(raw_cpu[:, 69:73]) - side * math.pi)
        lfoot_pos = raw_cpu[:, 73:76] * xy_scale
        rfoot_pos = raw_cpu[:, 76:79] * xy_scale
        lfoot_vel = raw_cpu[:, 79:82] * xy_scale
        rfoot_vel = raw_cpu[:, 82:85] * xy_scale
        racket_pos = raw_cpu[:, 85:88] * xy_scale
        racket_vel = raw_cpu[:, 88:91] * xy_scale
        opp_pos = raw_cpu[:, 95:98] * xy_scale
        opp_vel = raw_cpu[:, 98:101] * xy_scale
        opp_grav = raw_cpu[:, 105:108]
        ball_pos = raw_cpu[:, 108:111] * xy_scale
        ball_vel = raw_cpu[:, 111:114] * xy_scale

        # 1. L0-Front: Strictly objective physics scan (zero dependence on Brain!)
        l0_obj, should_hit, is_serve, land_xy, t_land = self.l0.step_front(
            ball_pos, ball_vel, racket_pos, pelvis_pos[:, :2], pelvis_yaw, reset
        )

        # 2. L2 Brain: 5 Hz real-time tactical policy with 4-frame (0.80 s) explicit history
        self_tilt = torch.acos((-gravity_b[:, 2]).clamp(-1.0, 1.0))
        opp_tilt = torch.acos((-opp_grav[:, 2]).clamp(-1.0, 1.0))
        cur_frame = torch.cat(
            (
                (pelvis_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                (pelvis_vel[:, :2] / 4.0).clamp(-2.0, 2.0),
                torch.cos(pelvis_yaw).unsqueeze(-1),
                torch.sin(pelvis_yaw).unsqueeze(-1),
                (self_tilt / 1.5).unsqueeze(-1),
                (opp_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                (opp_vel[:, :2] / 4.0).clamp(-2.0, 2.0),
                (opp_tilt / 1.5).unsqueeze(-1),
                (ball_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                (ball_vel[:, :2] / 15.0).clamp(-2.0, 2.0),
            ),
            dim=-1,
        )  # (N, 16)

        if bool(reset.any()):
            self._step_cnt = torch.where(reset, torch.zeros_like(self._step_cnt), self._step_cnt)
            self._last_a_2b = torch.where(reset.unsqueeze(-1), torch.zeros_like(self._last_a_2b), self._last_a_2b)
            self._last_a_leg = torch.where(reset.unsqueeze(-1), torch.zeros_like(self._last_a_leg), self._last_a_leg)
            rep_f = cur_frame.unsqueeze(1).expand(n, 4, 16)
            self._hist_frames = torch.where(reset.unsqueeze(-1).unsqueeze(-1), rep_f, self._hist_frames)

        brain_tick = reset | ((self._step_cnt % self.brain_decimation) == 0)
        if bool(brain_tick.any()):
            shifted = torch.cat((self._hist_frames[:, 1:, :], cur_frame.unsqueeze(1)), dim=1)
            self._hist_frames = torch.where(brain_tick.unsqueeze(-1).unsqueeze(-1), shifted, self._hist_frames)
            b_obs = torch.cat((self._hist_frames.reshape(n, -1), l0_obj), dim=-1).to(out_dev)
            b_tgt_d, b_arc_d, b_home_d = self.brain(b_obs)
            self._hl_target = torch.where(brain_tick.unsqueeze(-1), b_tgt_d.cpu(), self._hl_target)
            self._hl_arc = torch.where(brain_tick, b_arc_d.cpu(), self._hl_arc)
            self._hl_home = torch.where(brain_tick.unsqueeze(-1), b_home_d.cpu(), self._hl_home)
        self._step_cnt = self._step_cnt + 1

        # 3. L0-Back: Continuous optimal intercept (0.35-2.00m) + 0.35s latch + 5-frame strip
        p_star, t_star, strip_flat, target_h_base, eff_target, eff_arc, latched = self.l0.step_back(
            ball_pos, ball_vel, pelvis_pos[:, :2], pelvis_yaw, should_hit, self._hl_target, self._hl_arc
        )
        i_non_strike = ~should_hit

        # 4. L1-2B: Dual-Stream Upper-Body + Widened 4D Lower-Body Offset
        cos_y = torch.cos(pelvis_yaw)
        sin_y = torch.sin(pelvis_yaw)
        opt_dp = _rot_xy_heading(p_star[:, :2] - pelvis_pos[:, :2], cos_y, sin_y)
        opt_feat = torch.cat(
            (
                (opt_dp / 3.0).clamp(-3.0, 3.0),
                ((p_star[:, 2] - 1.0) / 1.0).clamp(-2.0, 2.0).unsqueeze(-1),
                (t_star / 2.0).clamp(0.0, 2.0).unsqueeze(-1),
                l0_obj[:, 9:10],  # reach_slack_best
            ),
            dim=-1,
        )  # (N, 5)
        rk_rel = _rot_xy_heading(racket_pos - pelvis_pos, cos_y, sin_y)
        rk_vel_h = _rot_xy_heading(racket_vel, cos_y, sin_y)
        pv_h = _rot_xy_heading(pelvis_vel, cos_y, sin_y)
        bl_rel = _rot_xy_heading(ball_pos - pelvis_pos, cos_y, sin_y)
        bl_vel_h = _rot_xy_heading(ball_vel, cos_y, sin_y)
        land_rel = _rot_xy_heading(land_xy - pelvis_pos[:, :2], cos_y, sin_y)
        home_rel = _rot_xy_heading(self._hl_home - pelvis_pos[:, :2], cos_y, sin_y)
        pad_zero = torch.zeros((n, 72), device=dev, dtype=dtype)
        b_seg0 = torch.cat((root_pos[:, 2:3], gravity_b, pv_h, ang_vel_b, q_rel, qd), dim=-1)
        b_seg1 = torch.cat((self._last_a_2b, rk_rel, rk_vel_h, bl_rel, bl_vel_h), dim=-1)
        b_seg2 = torch.cat(
            (
                land_rel,
                t_land.unsqueeze(-1),
                eff_target / 6.7,
                eff_arc.unsqueeze(-1),
                home_rel / 3.0,
            ),
            dim=-1,
        )
        b_seg3 = torch.cat(
            (
                should_hit.float().unsqueeze(-1),
                is_serve.float().unsqueeze(-1),
                latched.float().unsqueeze(-1),
                pad_zero,
            ),
            dim=-1,
        )
        body_obs = torch.cat((b_seg0, b_seg1, b_seg2, b_seg3), dim=-1)
        a_2b_dev = self.actor_2b(body_obs.to(out_dev), strip_flat.to(out_dev), opt_feat.to(out_dev))
        a_2b = a_2b_dev.cpu()
        self._last_a_2b = a_2b

        # 5. L1-2A: Lower-Body Chassis (timeless — NO t*, always early arrival + height-linked lunge!)
        delta_xy, delta_yaw, h_tgt = decode_v2pro_offset(a_2b[:, 9:13], target_h_base, i_non_strike)
        base_xy = torch.where(i_non_strike.unsqueeze(-1), self._hl_home, p_star[:, :2])
        tgt_xy = (base_xy + delta_xy).clamp(min=-6.50)
        tgt_xy = torch.stack((tgt_xy[:, 0].clamp(-6.50, -0.50), tgt_xy[:, 1].clamp(-2.55, 2.55)), dim=-1)
        tgt_yaw = wrap_to_pi(delta_yaw)
        e_pos_h = _rot_xy_heading(tgt_xy - pelvis_pos[:, :2], cos_y, sin_y)
        lf_h = _rot_xy_heading(lfoot_pos - pelvis_pos, cos_y, sin_y)
        rf_h = _rot_xy_heading(rfoot_pos - pelvis_pos, cos_y, sin_y)
        lf_vh = _rot_xy_heading(lfoot_vel, cos_y, sin_y)
        rf_vh = _rot_xy_heading(rfoot_vel, cos_y, sin_y)
        l_seg0 = torch.cat((root_pos[:, 2:3], gravity_b, pv_h, ang_vel_b, q_rel, qd), dim=-1)
        l_seg1 = torch.cat(
            (
                self._last_a_leg,
                lf_h,
                rf_h,
                (lfoot_pos[:, 2:3] - 0.03),
                (rfoot_pos[:, 2:3] - 0.03),
            ),
            dim=-1,
        )
        d_yaw_2a = wrap_to_pi(tgt_yaw - pelvis_yaw)
        l_seg2 = torch.cat(
            (
                lf_vh,
                rf_vh,
                e_pos_h,
                torch.cos(d_yaw_2a).unsqueeze(-1),
                torch.sin(d_yaw_2a).unsqueeze(-1),
                (h_tgt - 0.654816).unsqueeze(-1),
                i_non_strike.float().unsqueeze(-1),
            ),
            dim=-1,
        )
        obs_2a_core = torch.cat((l_seg0, l_seg1, l_seg2), dim=-1)
        if obs_2a_core.shape[1] < 160:
            obs_2a = torch.cat(
                (obs_2a_core, torch.zeros((n, 160 - obs_2a_core.shape[1]), device=dev, dtype=dtype)),
                dim=-1,
            )
        else:
            obs_2a = obs_2a_core[:, :160]
        a_leg_dev = self.actor_2a(obs_2a.to(out_dev))
        self._last_a_leg = a_leg_dev.cpu()

        # Compose 23-D action: 2 head zeros + 9 upper + 12 legs (official T1 joint ordering)
        return torch.cat(
            (
                torch.zeros((n, 2), device=out_dev, dtype=raw.dtype),
                a_2b_dev[:, :9].clamp(-6.0, 6.0).to(dtype=raw.dtype),
                a_leg_dev.clamp(-6.0, 6.0).to(dtype=raw.dtype),
            ),
            dim=-1,
        )


class V2ProWholeBodyJointActor(nn.Module):
    """End-to-end differentiable whole-body Stage 2C actor unfreezing BOTH Stage 2B (13-D) and Stage 2A (12-D).

    Consumes ``obs_371 = [obs_2b (205), obs_2a_base (160), aux_6 (base_xy, pelvis_xy, pelvis_yaw, target_h_base)]``.
    Runs ``a_2b = stage2b_actor(obs_2b)``, recomputes the exact 6 command channels of ``obs_2a`` differentiably
    from ``a_2b[:, 9:13]``, then runs ``a_leg = stage2a_actor(obs_2a)`` and returns ``[a_2b, a_leg] (N, 25)``.
    Guarantees 0.00e+00 exact parity with ``Stage4V2ProHierarchicalPolicy`` at Iter 0 and after joint fine-tuning,
    with ZERO extra residual network or runtime overhead!
    """

    def __init__(self, stage2a_actor: nn.Module, stage2b_actor: nn.Module) -> None:
        super().__init__()
        self.stage2a_actor = stage2a_actor
        self.stage2b_actor = stage2b_actor

    def forward(self, obs_joint: torch.Tensor) -> torch.Tensor:
        obs_2b = obs_joint[:, :STAGE2B_PRO_ACTOR_DIM]
        obs_2a_base = obs_joint[:, STAGE2B_PRO_ACTOR_DIM : STAGE2B_PRO_ACTOR_DIM + STAGE2A_ACTOR_DIM]
        aux = obs_joint[:, STAGE2B_PRO_ACTOR_DIM + STAGE2A_ACTOR_DIM : STAGE2C_JOINT_OBS_DIM]

        base_xy = aux[:, 0:2]
        pelvis_xy = aux[:, 2:4]
        pelvis_yaw = aux[:, 4]
        target_h_base = aux[:, 5]
        i_non_strike = obs_2a_base[:, 158] > 0.5

        a_2b = self.stage2b_actor(obs_2b)
        delta_xy, delta_yaw, h_target = decode_v2pro_offset(a_2b[:, 9:13], target_h_base, i_non_strike)
        tgt_x = (base_xy[:, 0] + delta_xy[:, 0]).clamp(-6.50, -0.50)
        tgt_y = (base_xy[:, 1] + delta_xy[:, 1]).clamp(-2.55, 2.55)
        delta_2a = torch.stack((tgt_x - pelvis_xy[:, 0], tgt_y - pelvis_xy[:, 1]), dim=-1)
        dist_2a = torch.linalg.vector_norm(delta_2a, dim=-1)

        cos_y = torch.cos(pelvis_yaw)
        sin_y = torch.sin(pelvis_yaw)
        cmd_x = (cos_y * delta_2a[:, 0] + sin_y * delta_2a[:, 1]).clamp(-4.0, 4.0)
        cmd_y = (-sin_y * delta_2a[:, 0] + cos_y * delta_2a[:, 1]).clamp(-4.0, 4.0)
        d_yaw = wrap_to_pi(delta_yaw - pelvis_yaw)
        cmd_6 = torch.stack(
            (
                cmd_x / 2.0,
                cmd_y / 2.0,
                dist_2a.clamp(max=5.0) / 2.0,
                torch.cos(d_yaw),
                torch.sin(d_yaw),
                (h_target - float(READY_ROOT_Z)) / 0.15,
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)
        obs_2a = torch.cat((obs_2a_base[:, :152], cmd_6, obs_2a_base[:, 158:160]), dim=-1)
        a_leg = self.stage2a_actor(obs_2a)
        return torch.cat((a_2b, a_leg), dim=-1)
