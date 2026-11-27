"""Stateful, canonical 50 Hz hierarchical ``be2e_v2`` policy for single-file TorchScript ``eval-play``.

Wraps all three ``be2e_v2`` levels into one self-contained ``torch.jit.script`` module:
  1. High-level tactical actor (5 Hz / 50 Hz, 76-D -> 6-D) — either learned Stage 3 or TorchScriptable rule baseline.
  2. Exact built-in RK4 ballistic solver (4-height intercepts ``0.75/1.05/1.40/1.65 m``, ``should_hit`` OOB & net-fault
     let-go gate, ``0.28 s`` end-phase command latch, post-hit / non-strike ball masking).
  3. Frozen Stage 2B upper-body + 4D lower-offset actor (185-D -> 13-D) driving frozen Stage 2A lower-body chassis
     (160-D -> 12-D), mapped through ``V2ActionContract`` to official ``eval-play`` 23-D actions.

Zero Isaac Sim imports so compilation, numerical parity, 180-deg symmetry, and OOB gating are unit-testable on CPU.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.tactical import (
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .obs_2b import STAGE2B_ACTION_DIM
from .ready_anchor import (
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    NUM_LEG_JOINTS,
    NUM_UPPER_JOINTS,
    OFFICIAL_T1_JOINT_NAMES,
    READY_ROOT_Z,
    UPPER_JOINT_INDICES,
    V2ActionContract,
)

RAW_V2_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("side", 1),
        ("root_pos", 3),
        ("root_vel", 3),
        ("root_quat", 4),
        ("gravity_b", 3),
        ("ang_vel_b", 3),
        ("q_rel_default", 23),
        ("qd", 23),
        ("pelvis_pos", 3),
        ("pelvis_vel", 3),
        ("pelvis_quat", 4),
        ("left_foot_pos", 3),
        ("right_foot_pos", 3),
        ("left_foot_vel", 3),
        ("right_foot_vel", 3),
        ("racket_pos", 3),
        ("racket_vel", 3),
        ("racket_quat", 4),
        ("opp_pos", 3),
        ("opp_vel", 3),
        ("opp_quat", 4),
        ("opp_gravity_b", 3),
        ("ball_pos", 3),
        ("ball_vel", 3),
        ("reset", 1),
    ]
)
RAW_V2_OBS_DIM: int = sum(RAW_V2_FIELDS.values())
assert RAW_V2_OBS_DIM == 115, RAW_V2_OBS_DIM


def _quat_rotate_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)


def _rk4_step_ts(pos: torch.Tensor, vel: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    drag_over_m = 0.00110 / 0.00519
    g_z = -9.81
    k1v = -drag_over_m * torch.linalg.vector_norm(vel, dim=-1, keepdim=True) * vel
    k1v = torch.stack((k1v[:, 0], k1v[:, 1], k1v[:, 2] + g_z), dim=-1)
    v2 = vel + 0.5 * dt * k1v
    k2v = -drag_over_m * torch.linalg.vector_norm(v2, dim=-1, keepdim=True) * v2
    k2v = torch.stack((k2v[:, 0], k2v[:, 1], k2v[:, 2] + g_z), dim=-1)
    v3 = vel + 0.5 * dt * k2v
    k3v = -drag_over_m * torch.linalg.vector_norm(v3, dim=-1, keepdim=True) * v3
    k3v = torch.stack((k3v[:, 0], k3v[:, 1], k3v[:, 2] + g_z), dim=-1)
    v4 = vel + dt * k3v
    k4v = -drag_over_m * torch.linalg.vector_norm(v4, dim=-1, keepdim=True) * v4
    k4v = torch.stack((k4v[:, 0], k4v[:, 1], k4v[:, 2] + g_z), dim=-1)
    new_vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    new_pos = pos + (dt / 6.0) * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    return new_pos, new_vel


def _v2_rk4_ball_bundle(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    out_margin_m: float = 0.025,
    net_margin_m: float = 0.015,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """TorchScriptable RK4 ballistic rollout for Stage 2B 4-height intercepts & exact ``should_hit`` gate.

    Returns ``(p_imp_4h (N, 4, 3), t_imp_4h (N, 4), reached_4h (N, 4), anchor_xy (N, 2), anchor_t (N,),
    land_xy (N, 2), t_land (N,), should_hit (N,), is_serve (N,))``.
    """
    n = ball_pos.shape[0]
    dev = ball_pos.device
    dtype = ball_pos.dtype
    dt = 0.02
    max_steps = 125
    landing_z = 0.03
    half_len = 6.70
    singles_w = 2.59
    doubles_w = 3.05

    p = ball_pos.clone()
    v = ball_vel.clone()
    landed = p[:, 2] <= landing_z
    land_p = p.clone()
    t_land = torch.zeros((n,), device=dev, dtype=dtype)

    will_net_fault = torch.zeros((n,), dtype=torch.bool, device=dev)
    will_out_fault = (~landed) & (
        (p[:, 0].abs() > half_len + out_margin_m) | (p[:, 1].abs() > singles_w + out_margin_m)
    )
    net_checked = torch.zeros((n,), dtype=torch.bool, device=dev)

    # 4 intercept heights: 0.75, 1.05, 1.40, 1.65 m (already_below matches ball_state.predict_intercept_at_height!)
    h0, h1, h2, h3 = 0.75, 1.05, 1.40, 1.65
    p_imp_0 = p.clone()
    p_imp_1 = p.clone()
    p_imp_2 = p.clone()
    p_imp_3 = p.clone()
    t_imp_0 = torch.zeros((n,), device=dev, dtype=dtype)
    t_imp_1 = torch.zeros((n,), device=dev, dtype=dtype)
    t_imp_2 = torch.zeros((n,), device=dev, dtype=dtype)
    t_imp_3 = torch.zeros((n,), device=dev, dtype=dtype)
    descending_0 = v[:, 2] <= 0.0
    hit_0 = (p[:, 2] <= h0) & descending_0
    hit_1 = (p[:, 2] <= h1) & descending_0
    hit_2 = (p[:, 2] <= h2) & descending_0
    hit_3 = (p[:, 2] <= h3) & descending_0

    t_now = 0.0
    for step_idx in range(max_steps):
        if step_idx % 4 == 0 and bool(landed.all()):
            break
        live = ~landed
        p_new, v_new = _rk4_step_ts(p, v, dt)

        # Incoming net crossing (+x -> -x at x=0)
        cross_in = live & (~net_checked) & (p[:, 0] > 0.0) & (p_new[:, 0] <= 0.0)
        if bool(cross_in.any()):
            dx = (p[:, 0] - p_new[:, 0]).clamp_min(1e-9)
            f_n = (p[:, 0] / dx).clamp(0.0, 1.0)
            y_c = p[:, 1] + f_n * (p_new[:, 1] - p[:, 1])
            z_c = p[:, 2] + f_n * (p_new[:, 2] - p[:, 2])
            net_h = BS.net_height_at_y(y_c)
            will_net_fault = will_net_fault | (cross_in & (y_c.abs() <= doubles_w) & (z_c < net_h - net_margin_m))
            net_checked = net_checked | cross_in

        # Descending height crossings (exact linear interpolation matching ball_state.predict_intercept_at_height)
        dz_down = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
        desc_new = v_new[:, 2] <= 0.0

        c0 = live & (~hit_0) & (p[:, 2] >= h0) & (p_new[:, 2] <= h0) & desc_new
        if bool(c0.any()):
            f0 = ((p[:, 2] - h0) / dz_down).clamp(0.0, 1.0)
            p_imp_0 = torch.where(c0.unsqueeze(-1), p + f0.unsqueeze(-1) * (p_new - p), p_imp_0)
            t_imp_0 = torch.where(c0, t_now + f0 * dt, t_imp_0)
            hit_0 = hit_0 | c0

        c1 = live & (~hit_1) & (p[:, 2] >= h1) & (p_new[:, 2] <= h1) & desc_new
        if bool(c1.any()):
            f1 = ((p[:, 2] - h1) / dz_down).clamp(0.0, 1.0)
            p_imp_1 = torch.where(c1.unsqueeze(-1), p + f1.unsqueeze(-1) * (p_new - p), p_imp_1)
            t_imp_1 = torch.where(c1, t_now + f1 * dt, t_imp_1)
            hit_1 = hit_1 | c1

        c2 = live & (~hit_2) & (p[:, 2] >= h2) & (p_new[:, 2] <= h2) & desc_new
        if bool(c2.any()):
            f2 = ((p[:, 2] - h2) / dz_down).clamp(0.0, 1.0)
            p_imp_2 = torch.where(c2.unsqueeze(-1), p + f2.unsqueeze(-1) * (p_new - p), p_imp_2)
            t_imp_2 = torch.where(c2, t_now + f2 * dt, t_imp_2)
            hit_2 = hit_2 | c2

        c3 = live & (~hit_3) & (p[:, 2] >= h3) & (p_new[:, 2] <= h3) & desc_new
        if bool(c3.any()):
            f3 = ((p[:, 2] - h3) / dz_down).clamp(0.0, 1.0)
            p_imp_3 = torch.where(c3.unsqueeze(-1), p + f3.unsqueeze(-1) * (p_new - p), p_imp_3)
            t_imp_3 = torch.where(c3, t_now + f3 * dt, t_imp_3)
            hit_3 = hit_3 | c3

        # Ground crossing (z <= 0.03 m)
        hit_g = live & (p_new[:, 2] <= landing_z)
        if bool(hit_g.any()):
            fg = ((p[:, 2] - landing_z) / dz_down).clamp(0.0, 1.0)
            p_g = p + fg.unsqueeze(-1) * (p_new - p)
            land_p = torch.where(hit_g.unsqueeze(-1), p_g, land_p)
            t_land = torch.where(hit_g, t_now + fg * dt, t_land)
            oob_g = hit_g & (
                (p_g[:, 0].abs() > half_len + out_margin_m) | (p_g[:, 1].abs() > singles_w + out_margin_m)
            )
            will_out_fault = will_out_fault | oob_g
            landed = landed | hit_g

        still_live = ~landed
        oob_step = still_live & (
            (p_new[:, 0].abs() > half_len + out_margin_m) | (p_new[:, 1].abs() > singles_w + out_margin_m)
        )
        will_out_fault = will_out_fault | oob_step

        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)
        t_now += dt

    horizon = dt * float(max_steps)
    land_p = torch.where(landed.unsqueeze(-1), land_p, p)
    t_land = torch.where(landed, t_land, torch.full_like(t_land, horizon))
    land_xy = land_p[:, :2]

    in_air = ball_pos[:, 2] > 0.04
    speed_xy = torch.linalg.vector_norm(ball_vel[:, :2], dim=-1)
    in_my_half_court = (
        (land_xy[:, 0] >= -(half_len + out_margin_m))
        & (land_xy[:, 0] <= 0.05)
        & (land_xy[:, 1].abs() <= singles_w + out_margin_m)
    )
    is_serve = (
        in_air
        & (ball_pos[:, 0] < -0.2)
        & (speed_xy < 0.25)
        & (ball_vel[:, 2] <= 0.2)
        & (land_xy[:, 0] >= -half_len)
        & (land_xy[:, 0] <= 0.0)
        & (land_xy[:, 1].abs() <= singles_w)
    )
    incoming = in_air & (~is_serve) & ((ball_vel[:, 0] < -0.15) | ((ball_pos[:, 0] < 0.0) & (ball_vel[:, 0] < 0.35)))
    should_hit = is_serve | (incoming & (~will_net_fault) & (~will_out_fault) & in_my_half_court)

    # Priority anchor matches stage2b_env.py: 1.05 m -> 1.40 m -> 0.75 m -> land_p
    anchor_xy = land_xy.clone()
    anchor_t = t_land.clone()
    anchor_xy = torch.where(hit_0.unsqueeze(-1), p_imp_0[:, :2], anchor_xy)
    anchor_t = torch.where(hit_0, t_imp_0, anchor_t)
    anchor_xy = torch.where(hit_2.unsqueeze(-1), p_imp_2[:, :2], anchor_xy)
    anchor_t = torch.where(hit_2, t_imp_2, anchor_t)
    anchor_xy = torch.where(hit_1.unsqueeze(-1), p_imp_1[:, :2], anchor_xy)
    anchor_t = torch.where(hit_1, t_imp_1, anchor_t)

    p_imp_4h = torch.stack((p_imp_0, p_imp_1, p_imp_2, p_imp_3), dim=1)
    t_imp_4h = torch.stack((t_imp_0, t_imp_1, t_imp_2, t_imp_3), dim=1)
    reached_4h = torch.stack((hit_0, hit_1, hit_2, hit_3), dim=1)
    return p_imp_4h, t_imp_4h, reached_4h, anchor_xy, anchor_t, land_xy, t_land, should_hit, is_serve


class RuleTacticalActorV2(nn.Module):
    """TorchScriptable four-corner rule tactical actor (76-D -> 6-D pre-tanh action) for Stage 2A+2B baselines."""

    def forward(self, hl_obs: torch.Tensor) -> torch.Tensor:
        # HL_FIELDS slices: self_hist [0:14], opp_hist [14:28], ball_hist [28:58], preview [58:72], sem [72:76]
        opp_x = hl_obs[:, 14] * 6.7
        opp_y = hl_obs[:, 15] * 2.6
        ball_y = hl_obs[:, 29] * 2.6
        is_serve = hl_obs[:, 73] > 0.5
        opp_is_serve = hl_obs[:, 74] > 0.5

        tie = torch.where((opp_x + ball_y) >= 0.0, torch.ones_like(opp_x), -torch.ones_like(opp_x))
        open_side = torch.where(opp_y.abs() > 0.25, -torch.sign(opp_y), tie)

        opp_front = opp_x < 3.40
        tx = torch.where(opp_front, torch.full_like(opp_x, 5.40), torch.full_like(opp_x, 1.75))
        ty = open_side * 1.90
        arc = torch.where(opp_front, torch.full_like(opp_x, 0.60), torch.full_like(opp_x, -0.50))
        hx = torch.full_like(opp_x, -3.45)
        hy = (0.22 * ball_y).clamp(-0.65, 0.65)

        tx = torch.where(is_serve, torch.full_like(opp_x, 4.85), tx).clamp(0.8, 6.2)
        ty = torch.where(is_serve, tie * 1.15, ty).clamp(-2.3, 2.3)
        arc = torch.where(is_serve, torch.full_like(opp_x, 0.45), arc).clamp(-1.0, 1.0)
        hx = torch.where(opp_is_serve, torch.full_like(opp_x, -2.75), hx).clamp(-5.2, -1.5)
        hy = torch.where(opp_is_serve, torch.zeros_like(opp_x), hy).clamp(-1.6, 1.6)

        lim = 1.0 - 1e-4
        u0 = ((tx - 3.50) / 2.70).clamp(-lim, lim)
        u1 = (ty / 2.30).clamp(-lim, lim)
        u2 = arc.clamp(-lim, lim)
        u3 = ((hx - (-3.35)) / 1.85).clamp(-lim, lim)
        u4 = (hy / 1.60).clamp(-lim, lim)
        u5 = torch.full_like(u0, 0.85)
        return torch.atanh(torch.stack((u0, u1, u2, u3, u4, u5), dim=-1))


class ZeroResidualActorV2(nn.Module):
    """TorchScriptable no-op residual adapter used when Stage 2C dual-frozen residual is disabled."""

    def forward(self, obs_2b: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs_2b.shape[0], 25), device=obs_2b.device, dtype=obs_2b.dtype)


class Stage4V2HierarchicalPolicy(nn.Module):
    """Single-file TorchScript ``be2e_v2`` policy (Stage 3 + ballistic_solver + Stage 2B [+ 2C residual] + Stage 2A)."""

    def __init__(
        self,
        stage2a_actor: nn.Module,
        stage2b_actor: nn.Module,
        high_level_actor: nn.Module,
        *,
        contract: V2ActionContract,
        residual_actor: nn.Module | None = None,
        high_level_period: int = 10,
        latch_time_s: float = 0.28,
        offset_max_xy: float = 0.65,
        offset_max_yaw: float = 1.25,
        offset_h_min: float = 0.54,
        offset_h_max: float = 0.70,
        upper_residual_scale: float = 0.0,
        offset_residual_scale: float = 0.0,
        leg_residual_scale: float = 0.0,
        out_margin_m: float = 0.025,
        net_margin_m: float = 0.015,
    ) -> None:
        super().__init__()
        if high_level_period < 1:
            raise ValueError(f"high_level_period must be positive, got {high_level_period}")
        self.stage2a_actor = stage2a_actor
        self.stage2b_actor = stage2b_actor
        self.high_level_actor = high_level_actor
        self.use_dual_residual = residual_actor is not None
        self.residual_actor: nn.Module = residual_actor if residual_actor is not None else ZeroResidualActorV2()
        self.high_level_period = int(high_level_period)
        self.latch_time_s = float(latch_time_s)
        self.offset_max_xy = float(offset_max_xy)
        self.offset_max_yaw = float(offset_max_yaw)
        self.offset_h_min = float(offset_h_min)
        self.offset_h_max = float(offset_h_max)
        self.upper_residual_scale = float(upper_residual_scale)
        self.offset_residual_scale = float(offset_residual_scale)
        self.leg_residual_scale = float(leg_residual_scale)
        self.out_margin_m = float(out_margin_m)
        self.net_margin_m = float(net_margin_m)
        self.ready_root_z = float(READY_ROOT_Z)
        self.sole_offset = float(SOLE_OFFSET)

        self.register_buffer("q_ready", contract.q_ready.detach().clone().float())
        self.register_buffer("q_anchor", contract.q_anchor.detach().clone().float())
        self.register_buffer("default_q", contract.default_q.detach().clone().float())
        self.register_buffer("action_scale", contract.action_scale.detach().clone().float())
        self.register_buffer("official_scale", contract.official_scale.detach().clone().float())
        self.register_buffer("target_lower", contract.target_lower.detach().clone().float())
        self.register_buffer("target_upper", contract.target_upper.detach().clone().float())
        self.register_buffer("leg_idx", torch.tensor(LEG_JOINT_INDICES, dtype=torch.long))
        self.register_buffer("upper_idx", torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long))
        self.register_buffer("head_idx", torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long))

        # Per-batch stateful buffers (allocated lazily on first forward or batch size change)
        self.register_buffer("leg_q_hist", torch.zeros(3, 0, NUM_LEG_JOINTS))
        self.register_buffer("leg_a_hist", torch.zeros(3, 0, NUM_LEG_JOINTS))
        self.register_buffer("last_a_leg", torch.zeros(0, NUM_LEG_JOINTS))
        self.register_buffer("upper_q_hist", torch.zeros(3, 0, NUM_UPPER_JOINTS))
        self.register_buffer("upper_a_hist", torch.zeros(3, 0, STAGE2B_ACTION_DIM))
        self.register_buffer("last_a_2b", torch.zeros(0, STAGE2B_ACTION_DIM))

        self.register_buffer("self_hist", torch.zeros(0, 2, 7))
        self.register_buffer("opp_hist", torch.zeros(0, 2, 7))
        self.register_buffer("ball_hist", torch.zeros(0, 5, 6))
        self.register_buffer("high_action", torch.zeros(0, 6))
        self.register_buffer("high_tick", torch.zeros((), dtype=torch.long))

        # Shot lifecycle & 0.28 s end-phase command latch state
        self.register_buffer("shot_was_active", torch.zeros(0, dtype=torch.bool))
        self.register_buffer("shot_has_contact", torch.zeros(0, dtype=torch.bool))
        self.register_buffer("shot_latched", torch.zeros(0, dtype=torch.bool))
        self.register_buffer("shot_req_face", torch.zeros(0, dtype=torch.int8))
        self.register_buffer("latched_target", torch.zeros(0, 2))
        self.register_buffer("latched_arc", torch.zeros(0))
        self.register_buffer("prev_ball_vel", torch.zeros(0, 3))
        self.batch_size = 0

    def _allocate(self, batch_size: int, ref: torch.Tensor) -> None:
        dev = ref.device
        dt = ref.dtype
        self.leg_q_hist = torch.zeros((3, batch_size, 12), device=dev, dtype=dt)
        self.leg_a_hist = torch.zeros((3, batch_size, 12), device=dev, dtype=dt)
        self.last_a_leg = torch.zeros((batch_size, 12), device=dev, dtype=dt)
        self.upper_q_hist = torch.zeros((3, batch_size, 9), device=dev, dtype=dt)
        self.upper_a_hist = torch.zeros((3, batch_size, 13), device=dev, dtype=dt)
        self.last_a_2b = torch.zeros((batch_size, 13), device=dev, dtype=dt)
        self.self_hist = torch.zeros((batch_size, 2, 7), device=dev, dtype=dt)
        self.opp_hist = torch.zeros((batch_size, 2, 7), device=dev, dtype=dt)
        self.ball_hist = torch.zeros((batch_size, 5, 6), device=dev, dtype=dt)
        self.high_action = torch.zeros((batch_size, 6), device=dev, dtype=dt)
        self.high_tick = torch.zeros((), device=dev, dtype=torch.long)
        self.shot_was_active = torch.zeros((batch_size,), device=dev, dtype=torch.bool)
        self.shot_has_contact = torch.zeros((batch_size,), device=dev, dtype=torch.bool)
        self.shot_latched = torch.zeros((batch_size,), device=dev, dtype=torch.bool)
        self.shot_req_face = torch.zeros((batch_size,), device=dev, dtype=torch.int8)
        self.latched_target = torch.zeros((batch_size, 2), device=dev, dtype=dt)
        self.latched_target[:, 0] = 3.5
        self.latched_arc = torch.zeros((batch_size,), device=dev, dtype=dt)
        self.prev_ball_vel = torch.zeros((batch_size, 3), device=dev, dtype=dt)
        self.batch_size = batch_size

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != 115:
            raise ValueError("Expected Stage 4 v2 raw observations with shape (N, 115)")
        inference_device = raw.device
        # Host-side feature assembly avoids per-op CUDA launch overhead on small eval-play batches.
        raw_cpu = raw.cpu()
        n = raw_cpu.shape[0]
        fresh = n != self.batch_size
        if fresh:
            self._allocate(n, raw_cpu)
        reset = raw_cpu[:, 114] > 0.5
        if fresh:
            reset = torch.ones_like(reset)

        side = raw_cpu[:, 0]
        root_pos_w = raw_cpu[:, 1:4]
        root_vel_w = raw_cpu[:, 4:7]
        root_quat_w = raw_cpu[:, 7:11]
        gravity_b = raw_cpu[:, 11:14]
        ang_vel_b = raw_cpu[:, 14:17]
        q_rel_default = raw_cpu[:, 17:40]
        qd = raw_cpu[:, 40:63]
        pelvis_pos_w = raw_cpu[:, 63:66]
        pelvis_vel_w = raw_cpu[:, 66:69]
        pelvis_quat_w = raw_cpu[:, 69:73]
        lfoot_pos_w = raw_cpu[:, 73:76]
        rfoot_pos_w = raw_cpu[:, 76:79]
        lfoot_vel_w = raw_cpu[:, 79:82]
        rfoot_vel_w = raw_cpu[:, 82:85]
        racket_pos_w = raw_cpu[:, 85:88]
        racket_vel_w = raw_cpu[:, 88:91]
        racket_quat_w = raw_cpu[:, 91:95]
        opp_pos_w = raw_cpu[:, 95:98]
        opp_vel_w = raw_cpu[:, 98:101]
        opp_quat_w = raw_cpu[:, 101:105]
        opp_gravity_b = raw_cpu[:, 105:108]
        ball_pos_w = raw_cpu[:, 108:111]
        ball_vel_w = raw_cpu[:, 111:114]

        # 180-deg canonical Z-rotation for side == 1 (own half x < 0, opponent half x > 0)
        s_sign = (1.0 - 2.0 * side).unsqueeze(-1)
        xy_scale = torch.cat((s_sign, s_sign, torch.ones_like(s_sign)), dim=-1)
        root_pos = root_pos_w * xy_scale
        root_vel = root_vel_w * xy_scale
        pelvis_pos = pelvis_pos_w * xy_scale
        pelvis_vel = pelvis_vel_w * xy_scale
        lfoot_pos = lfoot_pos_w * xy_scale
        rfoot_pos = rfoot_pos_w * xy_scale
        lfoot_vel = lfoot_vel_w * xy_scale
        rfoot_vel = rfoot_vel_w * xy_scale
        racket_pos = racket_pos_w * xy_scale
        racket_vel = racket_vel_w * xy_scale
        racket_face_x = _quat_rotate_x(racket_quat_w) * xy_scale
        opp_pos = opp_pos_w * xy_scale
        opp_vel = opp_vel_w * xy_scale
        ball_pos = ball_pos_w * xy_scale
        ball_vel = ball_vel_w * xy_scale

        yaw_trio = yaw_from_quat(torch.stack((root_quat_w, pelvis_quat_w, opp_quat_w), dim=1).reshape(3 * n, 4)).reshape(
            n, 3
        )
        yaw_canon = wrap_to_pi(yaw_trio - side.unsqueeze(-1) * math.pi)
        root_yaw = yaw_canon[:, 0]
        pelvis_yaw = yaw_canon[:, 1]
        opp_yaw = yaw_canon[:, 2]

        # 1. Update 50 Hz tactical history & run Stage 3 high-level tactical actor
        self_f = pack_agent_frame_7d(root_pos, root_vel, root_yaw, gravity_b)
        opp_f = pack_agent_frame_7d(opp_pos, opp_vel, opp_yaw, opp_gravity_b)
        ball_f = pack_ball_frame_6d(ball_pos, ball_vel)
        reset_3 = reset[:, None, None]
        self.self_hist = torch.where(
            reset_3, self_f.unsqueeze(1).expand(-1, 2, -1), torch.cat((self_f.unsqueeze(1), self.self_hist[:, :-1]), dim=1)
        )
        self.opp_hist = torch.where(
            reset_3, opp_f.unsqueeze(1).expand(-1, 2, -1), torch.cat((opp_f.unsqueeze(1), self.opp_hist[:, :-1]), dim=1)
        )
        self.ball_hist = torch.where(
            reset_3, ball_f.unsqueeze(1).expand(-1, 5, -1), torch.cat((ball_f.unsqueeze(1), self.ball_hist[:, :-1]), dim=1)
        )

        hl_flags = BS.compute_ball_flags(ball_pos, ball_vel)
        hl_preview = BS.preview_ball_trajectory_export(ball_pos, ball_vel)
        hl_obs = OL.build_hl_obs(
            self_hist=self.self_hist.reshape(n, -1),
            opp_hist=self.opp_hist.reshape(n, -1),
            ball_hist=self.ball_hist.reshape(n, -1),
            preview=hl_preview,
            ball_incoming=hl_flags[0],
            is_serve=hl_flags[1],
            opp_is_serve=hl_flags[2],
            ball_outgoing=hl_flags[3],
        )

        if self.high_level_period > 1:
            refresh_hl = ((self.high_tick % self.high_level_period) == 0) | reset
            if bool(refresh_hl.any()):
                hl_new = self.high_level_actor(hl_obs.to(inference_device)).cpu()
                if hl_new.shape[1] == 5:
                    hl_new = torch.cat((hl_new, torch.full((n, 1), 0.85, dtype=hl_new.dtype)), dim=-1)
                self.high_action = torch.where(refresh_hl.unsqueeze(-1), hl_new, self.high_action)
            hl_raw = self.high_action
            self.high_tick += 1
        else:
            hl_raw = self.high_level_actor(hl_obs.to(inference_device)).cpu()
            if hl_raw.shape[1] == 5:
                hl_raw = torch.cat((hl_raw, torch.full((n, 1), 0.85, dtype=hl_raw.dtype)), dim=-1)
        hl_target, hl_arc, home_xy, _, _ = decode_tactical_action(hl_raw)

        # 2. Exact built-in RK4 4-height intercepts + should_hit OOB/net-fault gate
        p_imp_4h, t_imp_4h, reached_4h, anchor_xy, anchor_t, land_xy, t_land, should_hit_raw, is_serve = (
            _v2_rk4_ball_bundle(ball_pos, ball_vel, self.out_margin_m, self.net_margin_m)
        )

        # Clear per-shot state on reset
        self.shot_was_active = torch.where(reset, torch.zeros_like(self.shot_was_active), self.shot_was_active)
        self.shot_has_contact = torch.where(reset, torch.zeros_like(self.shot_has_contact), self.shot_has_contact)
        self.shot_latched = torch.where(reset, torch.zeros_like(self.shot_latched), self.shot_latched)
        self.shot_req_face = torch.where(reset, torch.zeros_like(self.shot_req_face), self.shot_req_face)
        self.prev_ball_vel = torch.where(reset.unsqueeze(-1), ball_vel, self.prev_ball_vel)

        # Detect own contact purely from shuttle kinematics (outgoing vx > 0.35 or impulse near racket)
        rb_dist = torch.linalg.vector_norm(ball_pos - racket_pos, dim=-1)
        dv_mag = torch.linalg.vector_norm(ball_vel - self.prev_ball_vel, dim=-1)
        impulse_hit = self.shot_was_active & (~self.shot_has_contact) & (rb_dist < 0.55) & (dv_mag > 2.5)
        outgoing_hit = self.shot_was_active & (~self.shot_has_contact) & (ball_vel[:, 0] > 0.35) & (ball_pos[:, 0] < 0.5)
        new_contact = (~reset) & (impulse_hit | outgoing_hit)
        self.shot_has_contact = self.shot_has_contact | new_contact

        # Reset shot_has_contact once opponent sends a fresh incoming ball (crossed back from x > 0 with vx < -0.5)
        fresh_from_opp = self.shot_has_contact & (ball_vel[:, 0] < -0.5) & (ball_pos[:, 0] > -0.2)
        self.shot_has_contact = torch.where(fresh_from_opp, torch.zeros_like(self.shot_has_contact), self.shot_has_contact)
        self.shot_latched = torch.where(fresh_from_opp, torch.zeros_like(self.shot_latched), self.shot_latched)
        self.prev_ball_vel = ball_vel

        should_hit = should_hit_raw & (~self.shot_has_contact)
        i_non_strike = ~should_hit

        # Assign required FH/BH face once on start of each new shot (serve -> FOREHAND +1, matches stage2b_env.py)
        newly_active = should_hit & (~self.shot_was_active)
        anchor_rel_p = world_to_heading(anchor_xy - pelvis_pos[:, :2], pelvis_yaw)
        face_auto = torch.where(
            anchor_rel_p[:, 1] <= 0.0,
            torch.ones((n,), dtype=torch.int8),
            -torch.ones((n,), dtype=torch.int8),
        )
        face_new = torch.where(is_serve, torch.ones((n,), dtype=torch.int8), face_auto)
        self.shot_req_face = torch.where(newly_active, face_new, self.shot_req_face)
        self.shot_req_face = torch.where(i_non_strike, torch.zeros_like(self.shot_req_face), self.shot_req_face)

        # End-phase 0.28 s command latch: freezes target_xy & shot_arc until contact/non-strike
        entering_latch = should_hit & (~self.shot_latched) & (anchor_t <= self.latch_time_s)
        self.latched_target = torch.where(entering_latch.unsqueeze(-1), hl_target, self.latched_target)
        self.latched_arc = torch.where(entering_latch, hl_arc, self.latched_arc)
        self.shot_latched = (self.shot_latched | entering_latch) & should_hit
        self.shot_was_active = should_hit

        eff_target = torch.where(self.shot_latched.unsqueeze(-1), self.latched_target, hl_target)
        eff_arc = torch.where(self.shot_latched, self.latched_arc, hl_arc)

        # 3. Compute exact speed-gated g_ready funnel (matches obs_v2.compute_ready_gate)
        pos_err_home = torch.linalg.vector_norm(home_xy - pelvis_pos[:, :2], dim=-1)
        yaw_err_home = wrap_to_pi(-pelvis_yaw).abs()
        speed_xy = torch.linalg.vector_norm(pelvis_vel[:, :2], dim=-1)
        g_ready = (
            i_non_strike.to(dtype=raw_cpu.dtype)
            * torch.exp(-(pos_err_home / 0.25).square())
            * torch.exp(-(yaw_err_home / 0.25).square())
            * torch.exp(-(speed_xy / 0.55).square())
        )

        # 4. Prepare joint states & reset history buffers cleanly
        default_q_cpu = self.default_q.cpu()
        q_ready_cpu = self.q_ready.cpu()
        leg_idx_cpu = self.leg_idx.cpu()
        upper_idx_cpu = self.upper_idx.cpu()

        q_actual = q_rel_default + default_q_cpu
        q_rel_ready = q_actual - q_ready_cpu
        q_leg_rel = q_rel_ready.index_select(1, leg_idx_cpu)
        q_upper_rel = q_rel_ready.index_select(1, upper_idx_cpu)

        reset_1 = reset.unsqueeze(-1)
        reset_h = reset.unsqueeze(0).unsqueeze(-1)
        self.last_a_2b = torch.where(reset_1, torch.zeros_like(self.last_a_2b), self.last_a_2b)
        self.last_a_leg = torch.where(reset_1, torch.zeros_like(self.last_a_leg), self.last_a_leg)
        self.upper_q_hist = torch.where(reset_h, q_upper_rel.unsqueeze(0).expand(3, -1, -1), self.upper_q_hist)
        self.upper_a_hist = torch.where(reset_h, torch.zeros_like(self.upper_a_hist), self.upper_a_hist)
        self.leg_q_hist = torch.where(reset_h, q_leg_rel.unsqueeze(0).expand(3, -1, -1), self.leg_q_hist)
        self.leg_a_hist = torch.where(reset_h, torch.zeros_like(self.leg_a_hist), self.leg_a_hist)

        # 5. Assemble exact 185-D Stage 2B actor observation (bit-for-bit match to obs_2b.build_stage2b_actor_obs)
        pelvis_vel_p = world_to_heading(pelvis_vel, pelvis_yaw)
        racket_pos_p = world_to_heading(racket_pos - pelvis_pos, pelvis_yaw)
        racket_vel_p = world_to_heading(racket_vel, pelvis_yaw)
        racket_face_x_p = world_to_heading(racket_face_x, pelvis_yaw)

        # Unified post-hit / non-strike ball mask: act_f = should_hit
        act_f = should_hit.to(dtype=raw_cpu.dtype)
        act_3 = act_f.unsqueeze(-1)
        ball_pos_p = world_to_heading(ball_pos - pelvis_pos, pelvis_yaw) * act_3
        ball_vel_p = world_to_heading(ball_vel, pelvis_yaw) * act_3

        # Pack 4-height intercepts (N, 20)
        rel_4h = world_to_heading(p_imp_4h - pelvis_pos.unsqueeze(1), pelvis_yaw.unsqueeze(1))
        val_4h = reached_4h.to(dtype=raw_cpu.dtype)
        t_4h = t_imp_4h.clamp(0.0, 2.5)
        intercepts_4h = (
            torch.stack(
                (
                    (rel_4h[:, :, 0] / 3.0) * val_4h,
                    (rel_4h[:, :, 1] / 3.0) * val_4h,
                    (rel_4h[:, :, 2] / 1.0) * val_4h,
                    (t_4h / 1.5) * val_4h,
                    val_4h,
                ),
                dim=-1,
            ).reshape(n, 20)
            * act_3
        )

        land_rel_xy = world_to_heading(land_xy - pelvis_pos[:, :2], pelvis_yaw) * act_3
        ball_land_p = torch.cat((land_rel_xy / 3.0, (t_land.clamp(0.0, 2.5) / 1.5 * act_f).unsqueeze(-1)), dim=-1)
        home_xy_p = world_to_heading(home_xy - pelvis_pos[:, :2], pelvis_yaw)
        cmd_target_norm = torch.stack(((eff_target[:, 0] - 3.5) / 3.5, eff_target[:, 1] / 2.6), dim=-1)

        obs_2b = torch.cat(
            (
                ((root_pos[:, 2] - self.ready_root_z) / 0.20).unsqueeze(-1),
                gravity_b,
                pelvis_vel_p / 3.0,
                ang_vel_b / 4.0,
                q_rel_ready,
                qd / 10.0,
                self.last_a_2b / 2.0,
                self.upper_q_hist[0],
                self.upper_a_hist[0] / 2.0,
                self.upper_q_hist[1],
                self.upper_a_hist[1] / 2.0,
                self.upper_q_hist[2],
                self.upper_a_hist[2] / 2.0,
                racket_pos_p,
                racket_vel_p / 10.0,
                racket_face_x_p,
                ball_pos_p / 3.0,
                ball_vel_p / 15.0,
                act_f.unsqueeze(-1),
                intercepts_4h,
                ball_land_p,
                cmd_target_norm,
                eff_arc.unsqueeze(-1),
                home_xy_p / 3.0,
                is_serve.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                i_non_strike.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                g_ready.unsqueeze(-1),
                self.shot_latched.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                self.shot_has_contact.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                self.shot_req_face.to(dtype=raw_cpu.dtype).unsqueeze(-1),
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)

        obs_2b_dev = obs_2b.to(inference_device)
        a_2b_dev = self.stage2b_actor(obs_2b_dev)
        delta_leg_dual = torch.zeros((n, 12), device=inference_device, dtype=a_2b_dev.dtype)
        if self.use_dual_residual:
            res_dev = self.residual_actor(obs_2b_dev)
            act_dev = act_3.to(inference_device)
            delta_up = torch.tanh(res_dev[:, 0:9]) * self.upper_residual_scale * act_dev
            delta_off = torch.tanh(res_dev[:, 9:13]) * self.offset_residual_scale * act_dev
            delta_leg_dual = torch.tanh(res_dev[:, 13:25]) * self.leg_residual_scale * act_dev
            a_2b_dev = a_2b_dev + torch.cat((delta_up, delta_off), dim=-1)
        a_2b_cpu = a_2b_dev.cpu()

        # Push pre-action (q_upper_t, a_2b_{t-1}) for next tick -> exact stage2b_env.py timing
        self.upper_q_hist = torch.cat((q_upper_rel.unsqueeze(0), self.upper_q_hist[0:2]), dim=0)
        self.upper_a_hist = torch.cat((self.last_a_2b.unsqueeze(0), self.upper_a_hist[0:2]), dim=0)
        self.last_a_2b = a_2b_cpu[:, :13]

        # 6. Decode Stage 2B 4D lower-body synergy offsets -> Stage 2A target commands
        squashed = torch.tanh(a_2b_cpu[:, 9:13])
        delta_xy = squashed[:, 0:2] * self.offset_max_xy
        delta_yaw = squashed[:, 2] * self.offset_max_yaw
        dh_raw = squashed[:, 3]
        h_span_lo = self.ready_root_z - self.offset_h_min
        h_span_hi = self.offset_h_max - self.ready_root_z
        dh = torch.where(dh_raw >= 0.0, dh_raw * h_span_hi, dh_raw * h_span_lo)
        h_target = (self.ready_root_z + dh).clamp(self.offset_h_min, self.offset_h_max)

        delta_xy = delta_xy * act_3
        delta_yaw = delta_yaw * act_f
        h_target = self.ready_root_z + (h_target - self.ready_root_z) * act_f

        base_xy = torch.where(i_non_strike.unsqueeze(-1), home_xy, anchor_xy)
        tgt_xy_raw = base_xy + delta_xy
        target_xy_2a = torch.stack((tgt_xy_raw[:, 0].clamp(-6.50, -0.50), tgt_xy_raw[:, 1].clamp(-2.55, 2.55)), dim=-1)
        target_yaw_2a = wrap_to_pi(delta_yaw)

        # 7. Assemble exact 160-D Stage 2A actor observation (bit-for-bit match to obs_v2.build_stage2a_actor_obs)
        l_rel_xy_p = world_to_heading((lfoot_pos - pelvis_pos)[:, :2], pelvis_yaw)
        r_rel_xy_p = world_to_heading((rfoot_pos - pelvis_pos)[:, :2], pelvis_yaw)
        l_pos_p = torch.cat((l_rel_xy_p, (lfoot_pos[:, 2] - self.sole_offset).unsqueeze(-1)), dim=-1)
        r_pos_p = torch.cat((r_rel_xy_p, (rfoot_pos[:, 2] - self.sole_offset).unsqueeze(-1)), dim=-1)
        l_vel_p = world_to_heading(lfoot_vel, pelvis_yaw)
        r_vel_p = world_to_heading(rfoot_vel, pelvis_yaw)

        delta_2a = target_xy_2a - pelvis_pos[:, :2]
        dist_2a = torch.linalg.vector_norm(delta_2a, dim=-1)
        cmd_pos_p = world_to_heading(delta_2a, pelvis_yaw).clamp(-4.0, 4.0)
        d_yaw_2a = wrap_to_pi(target_yaw_2a - pelvis_yaw)

        obs_2a = torch.cat(
            (
                ((root_pos[:, 2] - self.ready_root_z) / 0.20).unsqueeze(-1),
                gravity_b,
                pelvis_vel_p / 3.0,
                ang_vel_b / 4.0,
                q_rel_ready,
                qd / 10.0,
                self.last_a_leg / 2.0,
                self.leg_q_hist[0],
                self.leg_a_hist[0] / 2.0,
                self.leg_q_hist[1],
                self.leg_a_hist[1] / 2.0,
                self.leg_q_hist[2],
                self.leg_a_hist[2] / 2.0,
                l_pos_p / 0.5,
                r_pos_p / 0.5,
                l_vel_p / 3.0,
                r_vel_p / 3.0,
                cmd_pos_p / 2.0,
                (dist_2a.clamp(max=5.0) / 2.0).unsqueeze(-1),
                torch.cos(d_yaw_2a).unsqueeze(-1),
                torch.sin(d_yaw_2a).unsqueeze(-1),
                ((h_target - self.ready_root_z) / 0.15).unsqueeze(-1),
                i_non_strike.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                g_ready.unsqueeze(-1),
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)

        a_leg_dev = self.stage2a_actor(obs_2a.to(inference_device))
        if self.use_dual_residual:
            a_leg_dev = a_leg_dev + delta_leg_dual
        elif self.leg_residual_scale > 0.0 and a_2b_dev.shape[1] >= 25:
            delta_a_leg_dev = torch.tanh(a_2b_dev[:, 13:25]) * self.leg_residual_scale * act_3.to(inference_device)
            a_leg_dev = a_leg_dev + delta_a_leg_dev
        a_leg_cpu = a_leg_dev.cpu()

        # Push pre-action (q_leg_t, a_leg_{t-1}) for next tick -> exact stage2a_env.py timing
        self.leg_q_hist = torch.cat((q_leg_rel.unsqueeze(0), self.leg_q_hist[0:2]), dim=0)
        self.leg_a_hist = torch.cat((self.last_a_leg.unsqueeze(0), self.leg_a_hist[0:2]), dim=0)
        self.last_a_leg = a_leg_cpu

        # 8. Compose 23-joint physical q_target on inference_device -> official eval-play action
        q_target = self.q_anchor.unsqueeze(0).expand(n, -1).clone()
        q_leg_raw = self.q_anchor.index_select(0, self.leg_idx) + self.action_scale.index_select(0, self.leg_idx) * a_leg_dev
        q_leg = torch.maximum(
            torch.minimum(q_leg_raw, self.target_upper.index_select(0, self.leg_idx)),
            self.target_lower.index_select(0, self.leg_idx),
        )
        q_up_raw = self.q_anchor.index_select(0, self.upper_idx) + self.action_scale.index_select(0, self.upper_idx) * a_2b_dev[:, :9]
        q_up = torch.maximum(
            torch.minimum(q_up_raw, self.target_upper.index_select(0, self.upper_idx)),
            self.target_lower.index_select(0, self.upper_idx),
        )
        q_target.index_copy_(1, self.leg_idx, q_leg)
        q_target.index_copy_(1, self.upper_idx, q_up)
        q_target.index_fill_(1, self.head_idx, 0.0)
        return (q_target - self.default_q) / self.official_scale


__all__ = [
    "OFFICIAL_T1_JOINT_NAMES",
    "RAW_V2_FIELDS",
    "RAW_V2_OBS_DIM",
    "RuleTacticalActorV2",
    "Stage4V2HierarchicalPolicy",
    "_v2_rk4_ball_bundle",
]
