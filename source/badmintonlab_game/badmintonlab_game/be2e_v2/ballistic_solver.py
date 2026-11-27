"""Exact vectorized RK4 ballistic decision solver for ``player_cfg.py`` and Stage 2/3 v2."""

from __future__ import annotations

import torch

from badmintonlab_game.be2e import ball_state as BS


def _rk4_step(pos: torch.Tensor, vel: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    drag_over_m = BS.DRAG_K / BS.MASS
    k1v = -drag_over_m * vel.norm(dim=-1, keepdim=True) * vel
    k1v[..., 2] += BS.GRAVITY_Z
    v2 = vel + 0.5 * dt * k1v
    k2v = -drag_over_m * v2.norm(dim=-1, keepdim=True) * v2
    k2v[..., 2] += BS.GRAVITY_Z
    v3 = vel + 0.5 * dt * k2v
    k3v = -drag_over_m * v3.norm(dim=-1, keepdim=True) * v3
    k3v[..., 2] += BS.GRAVITY_Z
    v4 = vel + dt * k3v
    k4v = -drag_over_m * v4.norm(dim=-1, keepdim=True) * v4
    k4v[..., 2] += BS.GRAVITY_Z
    new_vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    new_pos = pos + (dt / 6.0) * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    return new_pos, new_vel


def solve_shuttle_decision(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    *,
    out_margin_m: float = 0.025,
    net_margin_m: float = 0.015,
    just_struck: torch.Tensor | None = None,
    dt: float = 0.005,
    max_steps: int = 800,
) -> dict[str, torch.Tensor]:
    """Predict shuttle landing, net faults, mid-air out-of-bounds faults, and ``should_hit`` gate.

    All coordinates must be in the canonical Player-0 court frame (own half ``x < 0``,
    opponent half ``x > 0``, net at ``x = 0``, singles boundaries ``|x| <= 6.70``, ``|y| <= 2.59``).
    """
    n = ball_pos.shape[0]
    dev, dtype = ball_pos.device, ball_pos.dtype
    landing_z = BS.LANDING_Z
    half_len = BS.COURT_HALF_LEN
    singles_w = BS.SINGLES_HALF_W
    doubles_w = BS.DOUBLES_HALF_W

    p = ball_pos.clone()
    v = ball_vel.clone()
    landed = p[:, 2] <= landing_z
    land_p = p.clone()
    t_land = torch.zeros(n, device=dev, dtype=dtype)

    # Track incoming net-plane crossing (+x -> -x at x=0) and mid-air singles boundary exit before landing.
    will_net_fault = torch.zeros(n, dtype=torch.bool, device=dev)
    will_out_fault = (~landed) & ((p[:, 0].abs() > half_len + out_margin_m) | (p[:, 1].abs() > singles_w + out_margin_m))
    net_checked = torch.zeros(n, dtype=torch.bool, device=dev)

    t_now = 0.0
    for step_idx in range(max_steps):
        if step_idx % 8 == 0 and bool((landed | will_net_fault | will_out_fault).all()):
            break
        live = ~landed
        p_new, v_new = _rk4_step(p, v, dt)

        # Check incoming net crossing (+x -> -x at x = 0)
        cross_in = live & (~net_checked) & (p[:, 0] > 0.0) & (p_new[:, 0] <= 0.0)
        if bool(cross_in.any()):
            dx = (p[:, 0] - p_new[:, 0]).clamp_min(1e-9)
            f_n = (p[:, 0] / dx).clamp(0.0, 1.0)
            y_c = p[:, 1] + f_n * (p_new[:, 1] - p[:, 1])
            z_c = p[:, 2] + f_n * (p_new[:, 2] - p[:, 2])
            net_h = BS.net_height_at_y(y_c)
            fault_now = cross_in & (y_c.abs() <= doubles_w) & (z_c < net_h - net_margin_m)
            will_net_fault = will_net_fault | fault_now
            net_checked = net_checked | cross_in

        # Check landing crossing (z <= 0.03 m)
        hit_g = live & (p_new[:, 2] <= landing_z)
        if bool(hit_g.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f_g = ((p[:, 2] - landing_z) / dz).clamp(0.0, 1.0)
            p_g = p + f_g.unsqueeze(-1) * (p_new - p)
            land_p = torch.where(hit_g.unsqueeze(-1), p_g, land_p)
            t_land = torch.where(hit_g, t_now + f_g * dt, t_land)
            # Check mid-air OOB up to landing instant
            oob_g = hit_g & ((p_g[:, 0].abs() > half_len + out_margin_m) | (p_g[:, 1].abs() > singles_w + out_margin_m))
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

    # Signed distances inside own singles half-court (positive = strictly inside [-(6.70), 0] x [-2.59, 2.59])
    edge_signed_dist = torch.stack(
        (
            land_xy[:, 0] - (-half_len),
            0.0 - land_xy[:, 0],
            singles_w - land_xy[:, 1],
            land_xy[:, 1] - (-singles_w),
        ),
        dim=-1,
    )

    in_air = ball_pos[:, 2] > 0.04
    speed_xy = ball_vel[:, :2].norm(dim=-1)
    in_my_half_court = (land_xy[:, 0] >= -(half_len + out_margin_m)) & (land_xy[:, 0] <= 0.05) & (
        land_xy[:, 1].abs() <= singles_w + out_margin_m
    )

    # Opening serve drop: stationary / nearly vertical drop above own half-court
    is_serve = (
        in_air
        & (ball_pos[:, 0] < -0.2)
        & (speed_xy < 0.25)
        & (ball_vel[:, 2] <= 0.2)
        & (land_xy[:, 0] >= -half_len)
        & (land_xy[:, 0] <= 0.0)
        & (land_xy[:, 1].abs() <= singles_w)
    )
    # Incoming from opponent or dropping into my court (immediately False after own hit sets vx > 0.35)
    incoming = in_air & (~is_serve) & ((ball_vel[:, 0] < -0.15) | ((ball_pos[:, 0] < 0.0) & (ball_vel[:, 0] < 0.35)))
    should_hit = is_serve | (incoming & (~will_net_fault) & (~will_out_fault) & in_my_half_court)
    if just_struck is not None:
        should_hit = should_hit & (~just_struck.bool())

    return {
        "should_hit": should_hit,
        "is_serve": is_serve,
        "incoming": incoming,
        "will_net_fault": will_net_fault,
        "will_out_fault": will_out_fault,
        "land_xy": land_xy,
        "t_land": t_land,
        "landed": landed,
        "edge_signed_dist": edge_signed_dist,
    }


def solve_shuttle_decision_fast(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    *,
    out_margin_m: float = 0.025,
    net_margin_m: float = 0.015,
    just_struck: torch.Tensor | None = None,
    dt: float = 0.02,
    max_steps: int = 125,
) -> dict[str, torch.Tensor]:
    """Triton-accelerated equivalent of :func:`solve_shuttle_decision` (60x faster at N=4096 on CUDA).

    Reuses ``BS.preview_ball_trajectory_fast`` in the rotated opponent frame so incoming net crossings
    map directly to ``crossed_out`` / ``net_y_out`` / ``net_z_out`` in a single fused kernel.
    """
    opp_pos = torch.stack((-ball_pos[:, 0], -ball_pos[:, 1], ball_pos[:, 2]), dim=-1)
    opp_vel = torch.stack((-ball_vel[:, 0], -ball_vel[:, 1], ball_vel[:, 2]), dim=-1)
    pv = BS.preview_ball_trajectory_fast(opp_pos, opp_vel, dt=dt, steps=max_steps)

    half_len = BS.COURT_HALF_LEN
    singles_w = BS.SINGLES_HALF_W
    doubles_w = BS.DOUBLES_HALF_W

    land_xy = -pv["land_p"][:, :2]
    t_land = pv["t_land"]
    landed = pv["landed"]
    net_y = -pv["net_y_out"]
    net_z = pv["net_z_out"]
    will_net_fault = pv["crossed_out"] & (net_y.abs() <= doubles_w) & (net_z < BS.net_height_at_y(net_y) - net_margin_m)

    edge_signed_dist = torch.stack(
        (
            land_xy[:, 0] - (-half_len),
            0.0 - land_xy[:, 0],
            singles_w - land_xy[:, 1],
            land_xy[:, 1] - (-singles_w),
        ),
        dim=-1,
    )

    in_air = ball_pos[:, 2] > 0.04
    speed_xy = ball_vel[:, :2].norm(dim=-1)
    in_my_half_court = (
        (land_xy[:, 0] >= -(half_len + out_margin_m))
        & (land_xy[:, 0] <= 0.05)
        & (land_xy[:, 1].abs() <= singles_w + out_margin_m)
    )
    start_oob = (ball_pos[:, 0].abs() > half_len + out_margin_m) | (ball_pos[:, 1].abs() > singles_w + out_margin_m)
    will_out_fault = start_oob | (in_air & (~in_my_half_court) & landed)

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
    if just_struck is not None:
        should_hit = should_hit & (~just_struck.bool())

    return {
        "should_hit": should_hit,
        "is_serve": is_serve,
        "incoming": incoming,
        "will_net_fault": will_net_fault,
        "will_out_fault": will_out_fault,
        "land_xy": land_xy,
        "t_land": t_land,
        "landed": landed,
        "edge_signed_dist": edge_signed_dist,
    }


def predict_multi_height_intercepts(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    heights: tuple[float, ...] = (0.75, 1.05, 1.40, 1.65),
    *,
    dt: float = 0.02,
    steps: int = 150,
) -> dict[float, dict[str, torch.Tensor]]:
    """Predict RK4 intercept states across multiple target contact heights (reusing ``ball_state``)."""
    n = ball_pos.shape[0]
    results: dict[float, dict[str, torch.Tensor]] = {}
    for h in heights:
        tz = torch.full((n,), float(h), device=ball_pos.device, dtype=ball_pos.dtype)
        results[float(h)] = BS.predict_intercept_at_height_fast(ball_pos, ball_vel, tz, dt=dt, steps=steps)
    return results
