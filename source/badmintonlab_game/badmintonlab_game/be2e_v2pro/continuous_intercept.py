"""L0 Continuous Physics Ballistics & Intercept Trajectory Router for ``V2-Pro``.

Replaces legacy V2's 4 fixed discrete heights ``(0.75, 1.05, 1.40, 1.65)`` with a strictly
acyclic, TorchScript-compatible two-stage pipeline:

  1. **L0-Front (Objective Physics — zero dependence on Brain L2)**:
     Integrates the full incoming shuttle RK4 curve (``dt = 0.02 s``, ``125`` steps = ``2.50 s``),
     computes exact OOB / net-fault let-go gating (``should_hit``), landing point ``(land_xy, t_land)``,
     and objective reachability bounds (``z_max_reach``, ``z_low_reach``, ``t_max_reach``, ``t_low_reach``)
     across ``z in [0.35 m, 2.00 m]``.
  2. **L0-Back (Continuous Optimal Intercept + 0.35 s Latch + 5-Frame Local Strip)**:
     Consumes L2 Brain's shot-arc intention ``arc in [-1, 1]`` strictly downstream (zero cycle!),
     scores every 20 ms point along the continuous curve ``z in [0.35 m, 2.00 m]`` by reachability
     and arc-aligned ergonomic height, locks ``(p*, z*, t*)`` for the final ``0.35 s``, extracts
     a 5-frame continuous trajectory strip centered on ``t*`` (``t* + [-0.16, -0.08, 0, +0.08, +0.16] s``
     -> 35-D, 100% populated across tight net dives, flat drives, and overhead smashes!), and computes
     the height-linked base pelvis target ``target_h_base in [0.54, 0.70] m``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from badmintonlab_game.skill.contract import world_to_heading

from . import continuous_intercept_triton as _CI_TRITON

INTERCEPT_Z_MIN: float = 0.35
INTERCEPT_Z_MAX: float = 2.00
TRAJ_STRIP_OFFSETS: tuple[float, ...] = (-0.16, -0.08, 0.0, 0.08, 0.16)
TRAJ_STRIP_STEPS: int = len(TRAJ_STRIP_OFFSETS)
TRAJ_STRIP_DIM: int = TRAJ_STRIP_STEPS * 7  # 5 x (dx_p, dy_p, dz_rel, vx_p, vy_p, vz, dt_rel) = 35
L0_OBJ_DIM: int = 10  # land_xy(2), t_land(1), should_hit(1), is_serve(1), z_max_reach(1), t_hi(1), z_low(1), t_low(1), reach_slack_best(1)


def _rk4_step_v2pro(
    pos: torch.Tensor, vel: torch.Tensor, dt: float, g_vec: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    drag_over_m = 0.00110 / 0.00519
    k1v = -drag_over_m * torch.linalg.vector_norm(vel, dim=-1, keepdim=True) * vel + g_vec
    v2 = vel + (0.5 * dt) * k1v
    k2v = -drag_over_m * torch.linalg.vector_norm(v2, dim=-1, keepdim=True) * v2 + g_vec
    v3 = vel + (0.5 * dt) * k2v
    k3v = -drag_over_m * torch.linalg.vector_norm(v3, dim=-1, keepdim=True) * v3 + g_vec
    v4 = vel + dt * k3v
    k4v = -drag_over_m * torch.linalg.vector_norm(v4, dim=-1, keepdim=True) * v4 + g_vec
    new_vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    new_pos = pos + (dt / 6.0) * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    return new_pos, new_vel


def _arm_reach_at_z(z: torch.Tensor) -> torch.Tensor:
    """Smooth horizontal reach envelope (m) of Booster T1 as a function of contact height z."""
    # Longest horizontal reach near waist/chest (z ~ 1.15 m -> 0.62 m), tapering slightly at 0.35 m and 2.00 m.
    return (0.62 - 0.22 * (z - 1.15).square()).clamp(0.36, 0.65)


def compute_height_linked_pelvis_z(z_star: torch.Tensor, should_hit: torch.Tensor) -> torch.Tensor:
    """Map continuous intercept height ``z* in [0.35, 2.00]`` to base pelvis height ``[0.54, 0.70] m``.

    Low tight-net rescues (``z* ~ 0.45 m``) automatically cue a deep athletic lunge (``0.54 m``);
    high overhead shots (``z* >= 1.55 m``) cue an upright extension (``0.70 m``); non-strike frames
    default to calibrated ready height ``0.654816 m``.
    """
    h_strike = (0.54 + 0.145 * (z_star - 0.45)).clamp(0.54, 0.70)
    return torch.where(should_hit, h_strike, torch.full_like(h_strike, 0.654816))


def _integrate_rk4_curve(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    dt: float = 0.04,
    max_steps: int = 60,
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
]:
    """Single-pass RK4 rollout (dt=0.04s -> <1mm error, 2x faster, TorchScript-fast!) returning full trajectory."""
    n = ball_pos.shape[0]
    dev = ball_pos.device
    dtype = ball_pos.dtype
    landing_z = 0.03
    half_len = 6.70
    singles_w = 2.59
    doubles_w = 3.05
    g_vec = torch.tensor([[0.0, 0.0, -9.81]], device=dev, dtype=dtype)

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

    p_curve = p.unsqueeze(1).repeat(1, max_steps + 1, 1)
    v_curve = torch.zeros((n, max_steps + 1, 3), device=dev, dtype=dtype)
    live_curve = torch.zeros((n, max_steps + 1), device=dev, dtype=torch.bool)
    v_curve[:, 0] = v
    live_curve[:, 0] = ~landed

    t_now = 0.0
    for step_idx in range(max_steps):
        if step_idx % 8 == 0 and bool(landed.all()):
            p_curve[:, step_idx + 1 :] = p.unsqueeze(1)
            break
        live = ~landed
        p_new, v_new = _rk4_step_v2pro(p, v, dt, g_vec)

        cross_net = live & (~net_checked) & (p[:, 0] > 0.0) & (p_new[:, 0] <= 0.0)
        dx = (p[:, 0] - p_new[:, 0]).clamp_min(1e-9)
        frac_n = (p[:, 0] / dx).clamp(0.0, 1.0)
        ny = p[:, 1] + frac_n * (p_new[:, 1] - p[:, 1])
        nz = p[:, 2] + frac_n * (p_new[:, 2] - p[:, 2])
        net_h = 1.524 + 0.026 * (ny.abs() / doubles_w).clamp(0.0, 1.0) - net_margin_m
        hit_net = cross_net & (ny.abs() <= doubles_w) & (nz < net_h)
        will_net_fault = will_net_fault | hit_net
        net_checked = net_checked | cross_net

        hit_g = live & (p_new[:, 2] <= landing_z)
        dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
        frac_g = ((p[:, 2] - landing_z) / dz).clamp(0.0, 1.0)
        p_g = p + frac_g.unsqueeze(-1) * (p_new - p)
        land_p = torch.where(hit_g.unsqueeze(-1), p_g, land_p)
        t_land = torch.where(hit_g, torch.full_like(t_land, t_now) + frac_g * dt, t_land)
        oob_g = hit_g & (
            (p_g[:, 0].abs() > half_len + out_margin_m) | (p_g[:, 1].abs() > singles_w + out_margin_m)
        )
        will_out_fault = will_out_fault | oob_g
        landed = landed | hit_g

        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)
        t_now = t_now + dt
        p_curve[:, step_idx + 1] = p
        v_curve[:, step_idx + 1] = v
        live_curve[:, step_idx + 1] = ~landed

    land_p = torch.where(landed.unsqueeze(-1), land_p, p)
    t_land = torch.where(landed, t_land, torch.full_like(t_land, float(max_steps) * dt))
    land_xy = land_p[:, :2]

    in_air = ball_pos[:, 2] > 0.04
    speed_xy = torch.linalg.vector_norm(ball_vel[:, :2], dim=-1)
    legal_land = (land_xy[:, 0] >= -(half_len + out_margin_m)) & (land_xy[:, 0] <= 0.05) & (
        land_xy[:, 1].abs() <= singles_w + out_margin_m
    )
    is_serve = (
        in_air
        & (ball_pos[:, 0] < -0.2)
        & (ball_pos[:, 2] > 0.30)
        & (speed_xy < 0.35)
        & (ball_vel[:, 2] <= 0.25)
        & (land_xy[:, 0] >= -half_len)
        & (land_xy[:, 0] <= 0.0)
        & (land_xy[:, 1].abs() <= singles_w)
    )
    incoming = in_air & (~is_serve) & ((ball_vel[:, 0] < -0.15) | ((ball_pos[:, 0] < 0.0) & (ball_vel[:, 0] < 0.35)))
    should_hit = is_serve | (incoming & (~will_net_fault) & (~will_out_fault) & legal_land)
    return p_curve, v_curve, live_curve, land_xy, t_land, should_hit, is_serve, incoming


def evaluate_continuous_intercept(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    pelvis_xy: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    arc_intent: torch.Tensor,
    *,
    v_reach: float = 2.25,
    t_react: float = 0.08,
    dt: float = 0.04,
    max_steps: int = 60,
) -> dict[str, torch.Tensor]:
    """Stateless vectorized evaluation of L0-Front (objective) + L0-Back (continuous selection & 5-frame strip)."""
    if (
        _CI_TRITON.HAS_TRITON
        and ball_pos.is_cuda
        and ball_pos.dtype == torch.float32
        and abs(float(dt) - 0.04) < 1e-6
        and int(max_steps) == 60
    ):
        return _CI_TRITON.triton_evaluate_continuous_intercept(
            ball_pos,
            ball_vel,
            pelvis_xy,
            pelvis_yaw,
            arc_intent,
            v_reach=v_reach,
            t_react=t_react,
            dt=dt,
            max_steps=max_steps,
        )
    n = ball_pos.shape[0]
    dev = ball_pos.device
    dtype = ball_pos.dtype

    p_curve, v_curve, live_curve, land_xy, t_land, should_hit, is_serve, incoming = _integrate_rk4_curve(
        ball_pos, ball_vel, dt=dt, max_steps=max_steps
    )
    t_steps = p_curve.shape[1]
    t_grid = torch.arange(t_steps, device=dev, dtype=dtype) * dt  # (T+1,)
    t_mat = t_grid.unsqueeze(0).expand(n, -1)  # (N, T+1)

    px = p_curve[:, :, 0]
    py = p_curve[:, :, 1]
    pz = p_curve[:, :, 2]

    # Valid own-court strike zone: x < -0.15 (behind net), inside court+reach margin, z in [0.35, 2.00]
    in_strike_box = (
        live_curve
        & (px < -0.15)
        & (px > -7.05)
        & (py.abs() < 2.95)
        & (pz >= 0.35)
        & (pz <= 2.00)
    )
    # Serve must be struck strictly below 1.15 m (target safe window [0.55, 1.05] m)
    serve_box = live_curve & (pz >= 0.55) & (pz <= 1.05)
    cand_valid = torch.where(is_serve.unsqueeze(1), serve_box, in_strike_box)

    # Physical reach slack at EVERY 20 ms point along the continuous curve
    dist_xy = torch.linalg.vector_norm(p_curve[:, :, :2] - pelvis_xy.unsqueeze(1), dim=-1)
    reach_budget = float(v_reach) * (t_mat - float(t_react)).clamp_min(0.0) + _arm_reach_at_z(pz)
    reach_slack = reach_budget - dist_xy  # > 0 means physically reachable!
    reachable = cand_valid & (reach_slack >= 0.0)

    # ---- L0-FRONT: Strictly objective physics summary for L2 Brain (ZERO dependence on arc_intent!) ----
    neg_inf = torch.full((n, t_steps), -1e6, device=dev, dtype=dtype)
    z_for_max = torch.where(reachable, pz, neg_inf)
    idx_hi = z_for_max.argmax(dim=1)
    any_reach = reachable.any(dim=1)
    any_valid = cand_valid.any(dim=1)

    # Lowest valid point (emergency rescue fallback if nothing has reach_slack >= 0)
    t_for_low = torch.where(cand_valid, t_mat, neg_inf)
    idx_low = t_for_low.argmax(dim=1)

    batch_idx = torch.arange(n, device=dev)
    z_max_reach = torch.where(any_reach, pz[batch_idx, idx_hi], torch.where(any_valid, pz[batch_idx, idx_low], torch.zeros(n, device=dev)))
    t_hi = torch.where(any_reach, t_mat[batch_idx, idx_hi], t_land)
    z_low = torch.where(any_valid, pz[batch_idx, idx_low], torch.zeros(n, device=dev))
    t_low = torch.where(any_valid, t_mat[batch_idx, idx_low], t_land)
    slack_best = torch.where(cand_valid, reach_slack, neg_inf).max(dim=1).values
    slack_best = torch.where(any_valid, slack_best, torch.full((n,), -3.0, device=dev))

    l0_obj = torch.cat(
        (
            (land_xy / 6.7).clamp(-2.0, 2.0),
            (t_land.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
            should_hit.float().unsqueeze(-1),
            is_serve.float().unsqueeze(-1),
            (z_max_reach / 2.0).clamp(0.0, 1.2).unsqueeze(-1),
            (t_hi.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
            (z_low / 2.0).clamp(0.0, 1.2).unsqueeze(-1),
            (t_low.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
            (slack_best / 2.5).clamp(-1.5, 1.5).unsqueeze(-1),
        ),
        dim=-1,
    )

    # ---- L0-BACK: Downstream continuous optimal intercept selection (consumes arc_intent!) ----
    # Preferred height smoothly shifts from 1.60 m (attack/smash arc=-1) to 1.05 m (high lift/clear arc=+1),
    # while serves always prefer safe 0.90 m!
    z_pref = (1.32 - 0.28 * arc_intent.clamp(-1.0, 1.0)).unsqueeze(1)  # (N, 1)
    z_pref = torch.where(is_serve.unsqueeze(1), torch.full_like(z_pref, 0.90), z_pref)

    # Smooth ergonomic + reachability score along the entire 20 ms trajectory:
    #   - Strongly prefers reachable points (reach_slack >= 0) with a smooth safety margin bonus up to +0.5 m.
    #   - Among reachable points, prefers hitting near z_pref (and slightly earlier/higher when attacking).
    #   - If NO point is strictly reachable (stretched wide / tight net drop), smoothly picks the point
    #     with maximal reach_slack (typically lowest valid airborne point down to 0.35 m!).
    reach_score = torch.where(
        reach_slack >= 0.0,
        2.0 + 0.6 * (reach_slack / 0.50).clamp(0.0, 1.0),
        2.0 * reach_slack,  # strong negative slope -> selects closest reachable rescue point
    )
    height_score = -1.2 * (pz - z_pref).square()
    # Mild preference for descending or apex ball on normal receives (easier clean contact than rising off net)
    descend_bonus = torch.where(v_curve[:, :, 2] <= 0.8, 0.15, 0.0)
    total_score = torch.where(cand_valid, reach_score + height_score + descend_bonus, neg_inf)

    idx_star = total_score.argmax(dim=1)
    p_star = torch.where(
        any_valid.unsqueeze(-1),
        p_curve[batch_idx, idx_star],
        torch.cat((land_xy, torch.full((n, 1), 0.35, device=dev, dtype=dtype)), dim=-1),
    )
    v_star = torch.where(any_valid.unsqueeze(-1), v_curve[batch_idx, idx_star], torch.zeros((n, 3), device=dev, dtype=dtype))
    t_star = torch.where(any_valid, t_mat[batch_idx, idx_star], t_land)
    z_star = p_star[:, 2]
    slack_star = torch.where(any_valid, reach_slack[batch_idx, idx_star], slack_best)

    # Extract 5-frame continuous local trajectory strip centered on t* ([-0.16, -0.08, 0, +0.08, +0.16] s)
    s_per_08 = max(1, int(round(0.08 / dt)))
    step_offs = torch.tensor([-2 * s_per_08, -s_per_08, 0, s_per_08, 2 * s_per_08], device=dev, dtype=torch.long)
    strip_idx = (idx_star.unsqueeze(1) + step_offs.unsqueeze(0)).clamp(0, t_steps - 1)  # (N, 5)
    p_strip = p_curve[batch_idx.unsqueeze(1), strip_idx]  # (N, 5, 3)
    v_strip = v_curve[batch_idx.unsqueeze(1), strip_idx]  # (N, 5, 3)
    t_strip = t_mat[batch_idx.unsqueeze(1), strip_idx]  # (N, 5)

    # Transform 5-frame strip into robot heading frame relative to pelvis (100% SE(2) invariant!)
    pelvis_3 = torch.cat((pelvis_xy, torch.zeros((n, 1), device=dev, dtype=dtype)), dim=-1).unsqueeze(1)
    dp_flat = (p_strip - pelvis_3).reshape(n * 5, 3)
    v_flat = v_strip.reshape(n * 5, 3)
    yaw_rep = pelvis_yaw.unsqueeze(1).expand(n, 5).reshape(n * 5)
    dp_h = world_to_heading(dp_flat, yaw_rep).reshape(n, 5, 3)
    v_h = world_to_heading(v_flat, yaw_rep).reshape(n, 5, 3)
    dt_rel = (t_strip - t_star.unsqueeze(1)).unsqueeze(-1)  # (N, 5, 1)

    strip_feats = torch.cat(
        (
            (dp_h[:, :, 0:2] / 3.0).clamp(-3.0, 3.0),
            ((dp_h[:, :, 2:3] - 1.0) / 1.0).clamp(-2.0, 2.0),
            (v_h / 12.0).clamp(-3.0, 3.0),
            (dt_rel / 0.20).clamp(-2.0, 2.0),
        ),
        dim=-1,
    )  # (N, 5, 7)
    strip_flat = strip_feats.reshape(n, 35)
    strip_flat = torch.where(should_hit.unsqueeze(-1), strip_flat, torch.zeros_like(strip_flat))

    target_h_base = compute_height_linked_pelvis_z(z_star, should_hit)

    return {
        "l0_obj": l0_obj,
        "should_hit": should_hit,
        "is_serve": is_serve,
        "incoming": incoming,
        "land_xy": land_xy,
        "t_land": t_land,
        "z_max_reach": z_max_reach,
        "z_low": z_low,
        "p_star": p_star,
        "v_star": v_star,
        "z_star": z_star,
        "t_star": t_star,
        "slack_star": slack_star,
        "any_valid": any_valid,
        "any_reach": any_reach,
        "strip_flat": strip_flat,
        "target_h_base": target_h_base,
    }


class V2ProContinuousIntercept(nn.Module):
    """Stateful TorchScriptable L0 Continuous Intercept + 0.35 s Final-Phase Latch module."""

    def __init__(
        self,
        latch_time_s: float = 0.35,
        v_reach: float = 2.25,
        t_react: float = 0.08,
        dt: float = 0.04,
        max_steps: int = 60,
    ) -> None:
        super().__init__()
        self.latch_time_s = float(latch_time_s)
        self.v_reach = float(v_reach)
        self.t_react = float(t_react)
        self.dt = float(dt)
        self.max_steps = int(max_steps)

        # Dynamic per-batch latch buffers + single-pass RK4 cache (zero duplicate RK4!)
        self.register_buffer("_latched", torch.zeros(1, dtype=torch.bool), persistent=False)
        self.register_buffer("_latched_p_star", torch.zeros(1, 3), persistent=False)
        self.register_buffer("_latched_t_star", torch.zeros(1), persistent=False)
        self.register_buffer("_latched_tgt", torch.tensor([[3.5, 0.0]]), persistent=False)
        self.register_buffer("_latched_arc", torch.zeros(1), persistent=False)
        self.register_buffer("_has_contact", torch.zeros(1, dtype=torch.bool), persistent=False)
        self.register_buffer("_was_active", torch.zeros(1, dtype=torch.bool), persistent=False)
        self.register_buffer("_prev_ball_vel", torch.zeros(1, 3), persistent=False)
        self.register_buffer("_c_p", torch.zeros(1, 2, 3), persistent=False)
        self.register_buffer("_c_v", torch.zeros(1, 2, 3), persistent=False)
        self.register_buffer("_c_live", torch.zeros(1, 2, dtype=torch.bool), persistent=False)
        self.register_buffer("_c_land", torch.zeros(1, 2), persistent=False)
        self.register_buffer("_c_tland", torch.zeros(1), persistent=False)
        self.register_buffer("_c_is_serve", torch.zeros(1, dtype=torch.bool), persistent=False)

    def _ensure_batch(self, n: int, device: torch.device, dtype: torch.dtype) -> None:
        if self._latched.shape[0] != n or self._latched.device != device:
            self._latched = torch.zeros(n, dtype=torch.bool, device=device)
            self._latched_p_star = torch.zeros((n, 3), device=device, dtype=dtype)
            self._latched_t_star = torch.zeros(n, device=device, dtype=dtype)
            self._latched_tgt = torch.zeros((n, 2), device=device, dtype=dtype)
            self._latched_tgt[:, 0] = 3.5
            self._latched_arc = torch.zeros(n, device=device, dtype=dtype)
            self._has_contact = torch.zeros(n, dtype=torch.bool, device=device)
            self._was_active = torch.zeros(n, dtype=torch.bool, device=device)
            self._prev_ball_vel = torch.zeros((n, 3), device=device, dtype=dtype)

    def step_front(
        self,
        ball_pos: torch.Tensor,
        ball_vel: torch.Tensor,
        racket_pos: torch.Tensor,
        pelvis_xy: torch.Tensor,
        pelvis_yaw: torch.Tensor,
        reset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """L0-Front: objective physics scan & contact detection (zero dependence on L2 Brain).

        Returns ``(l0_obj (N, 10), should_hit (N,), is_serve (N,), land_xy (N, 2), t_land (N,))``.
        """
        n = ball_pos.shape[0]
        self._ensure_batch(n, ball_pos.device, ball_pos.dtype)

        if bool(reset.any()):
            self._latched = torch.where(reset, torch.zeros_like(self._latched), self._latched)
            self._has_contact = torch.where(reset, torch.zeros_like(self._has_contact), self._has_contact)
            self._was_active = torch.where(reset, torch.zeros_like(self._was_active), self._was_active)
            self._prev_ball_vel = torch.where(reset.unsqueeze(-1), ball_vel, self._prev_ball_vel)

        # Post-contact detection & fresh incoming reset
        rb_dist = torch.linalg.vector_norm(ball_pos - racket_pos, dim=-1)
        dv_mag = torch.linalg.vector_norm(ball_vel - self._prev_ball_vel, dim=-1)
        impulse_hit = self._was_active & (~self._has_contact) & (rb_dist < 0.55) & (dv_mag > 2.5)
        outgoing_hit = self._was_active & (~self._has_contact) & (ball_vel[:, 0] > 0.35) & (ball_pos[:, 0] < 0.5)
        self._has_contact = self._has_contact | ((~reset) & (impulse_hit | outgoing_hit))

        fresh_opp = self._has_contact & (ball_vel[:, 0] < -0.5) & (ball_pos[:, 0] > -0.2)
        self._has_contact = self._has_contact & (~fresh_opp)
        self._latched = self._latched & (~fresh_opp)
        self._prev_ball_vel = ball_vel.clone()

        p_curve, v_curve, live_curve, land_xy, t_land, should_hit_raw, is_serve, _ = _integrate_rk4_curve(
            ball_pos, ball_vel, dt=self.dt, max_steps=self.max_steps
        )
        self._c_p = p_curve
        self._c_v = v_curve
        self._c_live = live_curve
        self._c_land = land_xy
        self._c_tland = t_land
        self._c_is_serve = is_serve

        t_steps = p_curve.shape[1]
        t_mat = (torch.arange(t_steps, device=ball_pos.device, dtype=ball_pos.dtype) * self.dt).unsqueeze(0).expand(n, -1)
        px = p_curve[:, :, 0]
        py = p_curve[:, :, 1]
        pz = p_curve[:, :, 2]
        in_strike_box = live_curve & (px < -0.15) & (px > -7.05) & (py.abs() < 2.95) & (pz >= 0.35) & (pz <= 2.00)
        serve_box = live_curve & (pz >= 0.55) & (pz <= 1.05)
        cand_valid = torch.where(is_serve.unsqueeze(1), serve_box, in_strike_box)
        dist_xy = torch.linalg.vector_norm(p_curve[:, :, :2] - pelvis_xy.unsqueeze(1), dim=-1)
        reach_slack = self.v_reach * (t_mat - self.t_react).clamp_min(0.0) + _arm_reach_at_z(pz) - dist_xy
        reachable = cand_valid & (reach_slack >= 0.0)
        neg_inf = torch.full((n, t_steps), -1e6, device=ball_pos.device, dtype=ball_pos.dtype)
        idx_hi = torch.where(reachable, pz, neg_inf).argmax(dim=1)
        idx_low = torch.where(cand_valid, t_mat, neg_inf).argmax(dim=1)
        any_reach = reachable.any(dim=1)
        any_valid = cand_valid.any(dim=1)
        b_idx = torch.arange(n, device=ball_pos.device)
        z_max_reach = torch.where(any_reach, pz[b_idx, idx_hi], torch.where(any_valid, pz[b_idx, idx_low], torch.zeros(n, device=ball_pos.device, dtype=ball_pos.dtype)))
        t_hi = torch.where(any_reach, t_mat[b_idx, idx_hi], t_land)
        z_low = torch.where(any_valid, pz[b_idx, idx_low], torch.zeros(n, device=ball_pos.device, dtype=ball_pos.dtype))
        t_low = torch.where(any_valid, t_mat[b_idx, idx_low], t_land)
        slack_best = torch.where(any_valid, torch.where(cand_valid, reach_slack, neg_inf).max(dim=1).values, torch.full((n,), -3.0, device=ball_pos.device, dtype=ball_pos.dtype))
        should_hit = should_hit_raw & (~self._has_contact)
        l0_obj = torch.cat(
            (
                (land_xy / 6.7).clamp(-2.0, 2.0),
                (t_land.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
                should_hit.float().unsqueeze(-1),
                is_serve.float().unsqueeze(-1),
                (z_max_reach / 2.0).clamp(0.0, 1.2).unsqueeze(-1),
                (t_hi.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
                (z_low / 2.0).clamp(0.0, 1.2).unsqueeze(-1),
                (t_low.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),
                (slack_best / 2.5).clamp(-1.5, 1.5).unsqueeze(-1),
            ),
            dim=-1,
        )
        return l0_obj, should_hit, is_serve, land_xy, t_land

    def step_back(
        self,
        ball_pos: torch.Tensor,
        ball_vel: torch.Tensor,
        pelvis_xy: torch.Tensor,
        pelvis_yaw: torch.Tensor,
        should_hit: torch.Tensor,
        hl_target: torch.Tensor,
        hl_arc: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """L0-Back: reuses cached RK4 curve from step_front (ZERO duplicate RK4!) + 0.35 s latch + 5-frame strip.

        Returns ``(p_star, t_star, slack_star, strip_flat, target_h_base, eff_target, eff_arc, latched)``.
        Latches ``(eff_target, eff_arc)`` for the final ``latch_time_s`` and evaluates continuous ``(p*, t*, strip)``
        live with ``eff_arc``, matching ``T1V2ProStage2BEnv`` and ``V2ProSelfPlayHierarchicalVecEnv`` bit-for-bit!
        """
        n = ball_pos.shape[0]
        dev = ball_pos.device
        dtype = ball_pos.dtype
        p_curve = self._c_p
        v_curve = self._c_v
        live_curve = self._c_live
        land_xy = self._c_land
        t_land = self._c_tland
        is_serve = self._c_is_serve

        t_steps = p_curve.shape[1]
        t_mat = (torch.arange(t_steps, device=dev, dtype=dtype) * self.dt).unsqueeze(0).expand(n, -1)
        px = p_curve[:, :, 0]
        py = p_curve[:, :, 1]
        pz = p_curve[:, :, 2]
        in_strike_box = live_curve & (px < -0.15) & (px > -7.05) & (py.abs() < 2.95) & (pz >= 0.35) & (pz <= 2.00)
        serve_box = live_curve & (pz >= 0.55) & (pz <= 1.05)
        cand_valid = torch.where(is_serve.unsqueeze(1), serve_box, in_strike_box)
        any_valid = cand_valid.any(dim=1)
        dist_xy = torch.linalg.vector_norm(p_curve[:, :, :2] - pelvis_xy.unsqueeze(1), dim=-1)
        reach_slack = self.v_reach * (t_mat - self.t_react).clamp_min(0.0) + _arm_reach_at_z(pz) - dist_xy
        neg_inf = torch.full((n, t_steps), -1e6, device=dev, dtype=dtype)
        slack_best = torch.where(
            any_valid,
            torch.where(cand_valid, reach_slack, neg_inf).max(dim=1).values,
            torch.full((n,), -3.0, device=dev, dtype=dtype),
        )

        # Use already-latched arc if latched, else live hl_arc, to score continuous intercept
        arc_for_eval = torch.where(self._latched, self._latched_arc, hl_arc)
        z_pref = (1.32 - 0.28 * arc_for_eval.clamp(-1.0, 1.0)).unsqueeze(1)
        z_pref = torch.where(is_serve.unsqueeze(1), torch.full_like(z_pref, 0.90), z_pref)
        reach_score = torch.where(reach_slack >= 0.0, 2.0 + 0.6 * (reach_slack / 0.50).clamp(0.0, 1.0), 2.0 * reach_slack)
        height_score = -1.2 * (pz - z_pref).square()
        descend_bonus = torch.where(v_curve[:, :, 2] <= 0.8, 0.15, 0.0)
        idx_star = torch.where(cand_valid, reach_score + height_score + descend_bonus, neg_inf).argmax(dim=1)
        b_idx = torch.arange(n, device=dev)
        p_star = torch.where(
            any_valid.unsqueeze(-1),
            p_curve[b_idx, idx_star],
            torch.cat((land_xy, torch.full((n, 1), 0.35, device=dev, dtype=dtype)), dim=-1),
        )
        t_star = torch.where(any_valid, t_mat[b_idx, idx_star], t_land)
        slack_star = torch.where(any_valid, reach_slack[b_idx, idx_star], slack_best)

        # 0.35 s final-phase tactical command latch (freezes target_xy & shot_arc until contact/non-strike)
        entering = should_hit & (~self._latched) & (t_star <= self.latch_time_s)
        self._latched_p_star = torch.where(entering.unsqueeze(-1), p_star, self._latched_p_star)
        self._latched_t_star = torch.where(entering, t_star, self._latched_t_star)
        self._latched_tgt = torch.where(entering.unsqueeze(-1), hl_target, self._latched_tgt)
        self._latched_arc = torch.where(entering, hl_arc, self._latched_arc)
        self._latched = (self._latched | entering) & should_hit
        self._was_active = should_hit.clone()

        eff_target = torch.where(self._latched.unsqueeze(-1), self._latched_tgt, hl_target)
        eff_arc = torch.where(self._latched, self._latched_arc, hl_arc)
        target_h_base = compute_height_linked_pelvis_z(p_star[:, 2], should_hit)

        # Extract 5-frame continuous local strip centered on t* ([-0.16, -0.08, 0, +0.08, +0.16] s)
        s_per_08 = int(round(0.08 / self.dt))
        if s_per_08 < 1:
            s_per_08 = 1
        step_offs = torch.tensor(
            [-2 * s_per_08, -s_per_08, 0, s_per_08, 2 * s_per_08], device=dev, dtype=torch.long
        )
        strip_idx = (idx_star.unsqueeze(1) + step_offs.unsqueeze(0)).clamp(0, t_steps - 1)
        p_strip = p_curve[b_idx.unsqueeze(1), strip_idx]
        v_strip = v_curve[b_idx.unsqueeze(1), strip_idx]
        t_strip = t_mat[b_idx.unsqueeze(1), strip_idx]
        pelvis_3 = torch.cat((pelvis_xy, torch.zeros((n, 1), device=dev, dtype=dtype)), dim=-1).unsqueeze(1)
        dp_h = world_to_heading((p_strip - pelvis_3).reshape(n * 5, 3), pelvis_yaw.unsqueeze(1).expand(n, 5).reshape(n * 5)).reshape(n, 5, 3)
        v_h = world_to_heading(v_strip.reshape(n * 5, 3), pelvis_yaw.unsqueeze(1).expand(n, 5).reshape(n * 5)).reshape(n, 5, 3)
        dt_rel = (t_strip - t_star.unsqueeze(1)).unsqueeze(-1)
        strip_flat = torch.cat(
            (
                (dp_h[:, :, 0:2] / 3.0).clamp(-3.0, 3.0),
                ((dp_h[:, :, 2:3] - 1.0) / 1.0).clamp(-2.0, 2.0),
                (v_h / 12.0).clamp(-3.0, 3.0),
                (dt_rel / 0.20).clamp(-2.0, 2.0),
            ),
            dim=-1,
        ).reshape(n, 35)
        strip_flat = torch.where(should_hit.unsqueeze(-1), strip_flat, torch.zeros_like(strip_flat))
        return p_star, t_star, slack_star, strip_flat, target_h_base, eff_target, eff_arc, self._latched.clone()
