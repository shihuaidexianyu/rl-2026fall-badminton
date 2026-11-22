"""Shared pure-physical stateless ball predicates and 3.0 s RK4 ballistic preview.

Used identically across Stage 2 training, Stage 3 self-play and Stage 4 TorchScript
deployment (``eval-play``) so there is zero train-deploy mismatch and zero reliance
on private referee state or cross-episode memory.

All positions/velocities here are expressed in the player's canonical court frame
(own half ``x < 0``, opponent half ``x > 0``, net at ``x = 0``, ``z`` up; Player 1
is mapped by a proper 180-deg rotation ``(x, y, z) -> (-x, -y, z)`` preserving
right-handed racket chirality).
"""

from __future__ import annotations

import torch

# Official shuttle aerodynamics and court geometry constants (pure floats for TorchScript).
MASS: float = 0.00519
DRAG_K: float = 0.00110
DRAG_OVER_M: float = DRAG_K / MASS
GRAVITY_Z: float = -9.81
LANDING_Z: float = 0.03

COURT_HALF_LEN: float = 6.70
SINGLES_HALF_W: float = 2.59
DOUBLES_HALF_W: float = 3.05
NET_CENTER_H: float = 1.524
NET_EDGE_H: float = 1.55

SERVE_DROP_X: float = -2.55
SERVE_DROP_Y: float = 0.0

PREVIEW_DT: float = 0.03
PREVIEW_STEPS: int = 100
PREVIEW_HORIZON: float = PREVIEW_DT * PREVIEW_STEPS  # 3.0 s
HEIGHT_HIGH: float = 1.40
HEIGHT_MID: float = 1.05
HEIGHT_LOW: float = 0.75


def net_height_at_y(y: torch.Tensor) -> torch.Tensor:
    """Official net top height (m) at lateral coordinate ``y``."""
    frac = (y.abs() / 3.05).clamp(0.0, 1.0)
    return 1.524 + (1.55 - 1.524) * frac


def compute_ball_flags(
    ball_pos_court: torch.Tensor,
    ball_vel_court: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-physical stateless predicates ``(ball_incoming, is_serve, opp_is_serve, ball_outgoing)``.

    Every predicate depends strictly on the instantaneous canonical court-frame shuttle
    position and velocity. Immediately after own hit (``vx >= 0.5``), ``ball_incoming``
    flips to ``False`` within 1 control step (20 ms), preventing double-hit chasing.
    """
    px = ball_pos_court[:, 0]
    py = ball_pos_court[:, 1]
    pz = ball_pos_court[:, 2]
    vx = ball_vel_court[:, 0]
    vy = ball_vel_court[:, 1]
    vz = ball_vel_court[:, 2]

    in_air = pz > 0.05
    ball_incoming = in_air & (((px < 0.0) & (vx < 0.5)) | (vx < -0.5))
    ball_outgoing = in_air & (vx >= 0.5)

    still_xy = (vx.abs() < 0.15) & (vy.abs() < 0.15) & (vz <= 0.05) & (pz > 0.30)
    is_serve = still_xy & ((px + 2.55).abs() < 0.08) & (py.abs() < 0.08)
    opp_is_serve = still_xy & ((px - 2.55).abs() < 0.08) & (py.abs() < 0.08)
    return ball_incoming, is_serve, opp_is_serve, ball_outgoing


def _accel(vel: torch.Tensor) -> torch.Tensor:
    drag_over_m = 0.00110 / 0.00519
    speed = torch.linalg.norm(vel, dim=-1, keepdim=True)
    acc = -drag_over_m * speed * vel
    gz = torch.zeros_like(acc)
    gz[:, 2] = -9.81
    return acc + gz


def _rk4_step(pos: torch.Tensor, vel: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    k1v = _accel(vel)
    v2 = vel + 0.5 * dt * k1v
    k2v = _accel(v2)
    v3 = vel + 0.5 * dt * k2v
    k3v = _accel(v3)
    v4 = vel + dt * k3v
    k4v = _accel(v4)
    new_vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    new_pos = pos + (dt / 6.0) * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    return new_pos, new_vel


def _update_height_crossing(
    h: float,
    p: torch.Tensor,
    p_new: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    t_now: float,
    dt: float,
    live: torch.Tensor,
    found: torch.Tensor,
    out_p: torch.Tensor,
    out_v: torch.Tensor,
    out_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cross = live & (~found) & (p[:, 2] >= h) & (p_new[:, 2] <= h) & (v_new[:, 2] <= 0.0)
    denom = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
    frac = ((p[:, 2] - h) / denom).clamp(0.0, 1.0)
    frac3 = frac.unsqueeze(-1)
    pt = p + frac3 * (p_new - p)
    vt = v + frac3 * (v_new - v)
    tt = t_now + frac * dt
    out_p = torch.where(cross.unsqueeze(-1), pt, out_p)
    out_v = torch.where(cross.unsqueeze(-1), vt, out_v)
    out_t = torch.where(cross, tt, out_t)
    found = found | cross
    return found, out_p, out_v, out_t


def _finalize_height(
    h: float,
    found: torch.Tensor,
    already_below: torch.Tensor,
    peak_p: torch.Tensor,
    peak_v: torch.Tensor,
    end_p: torch.Tensor,
    end_v: torch.Tensor,
    horizon: float,
    out_p: torch.Tensor,
    out_v: torch.Tensor,
    out_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bilateral boundary handling: below-peak fallback to apex (t=0); uncrossed high ball to horizon (t=3.0)."""
    unresolved = (~found) & (~already_below)
    below_peak = unresolved & (peak_p[:, 2] < h)
    beyond_horizon = unresolved & (~below_peak)
    out_p = torch.where(below_peak.unsqueeze(-1), peak_p, out_p)
    out_v = torch.where(below_peak.unsqueeze(-1), peak_v, out_v)
    out_t = torch.where(below_peak, torch.zeros_like(out_t), out_t)
    out_p = torch.where(beyond_horizon.unsqueeze(-1), end_p, out_p)
    out_v = torch.where(beyond_horizon.unsqueeze(-1), end_v, out_v)
    out_t = torch.where(beyond_horizon, torch.full_like(out_t, horizon), out_t)
    return out_p, out_v, out_t


def preview_ball_trajectory(
    pos: torch.Tensor,
    vel: torch.Tensor,
    dt: float = 0.03,
    steps: int = 100,
) -> dict[str, torch.Tensor]:
    """Fixed-step (zero-sync, TorchScript-safe) 3.0 s RK4 ballistic preview in canonical court frame.

    Computes descending height crossings at ``(1.40, 1.05, 0.75) m``, landing point/time
    at ``z = 0.03 m``, outgoing net clearance at ``x = 0``, and court-bounds flags in a
    single forward rollout.
    """
    h_high = 1.40
    h_mid = 1.05
    h_low = 0.75
    landing_z = 0.03
    court_half_len = 6.70
    singles_half_w = 2.59
    doubles_half_w = 3.05

    n = pos.shape[0]
    dev = pos.device
    dtype = pos.dtype
    horizon = dt * float(steps)

    p = pos.clone()
    v = vel.clone()

    peak_p = p.clone()
    peak_v = v.clone()

    # Initial descending/already-below states (strictly exclude rising balls with vz > 0!)
    below14 = (p[:, 2] <= h_high) & (v[:, 2] <= 0.0)
    below105 = (p[:, 2] <= h_mid) & (v[:, 2] <= 0.0)
    below075 = (p[:, 2] <= h_low) & (v[:, 2] <= 0.0)
    found14 = below14.clone()
    found105 = below105.clone()
    found075 = below075.clone()

    p14, v14, t14 = p.clone(), v.clone(), torch.zeros(n, device=dev, dtype=dtype)
    p105, v105, t105 = p.clone(), v.clone(), torch.zeros(n, device=dev, dtype=dtype)
    p075, v075, t075 = p.clone(), v.clone(), torch.zeros(n, device=dev, dtype=dtype)

    landed = p[:, 2] <= landing_z
    land_p = p.clone()
    t_land = torch.zeros(n, device=dev, dtype=dtype)

    crossed_out = torch.zeros(n, device=dev, dtype=torch.bool)
    net_y_out = torch.zeros(n, device=dev, dtype=dtype)
    net_z_out = torch.zeros(n, device=dev, dtype=dtype)

    for i in range(steps):
        t_now = float(i) * dt
        p_new, v_new = _rk4_step(p, v, dt)
        live = ~landed

        higher = live & (p_new[:, 2] > peak_p[:, 2])
        peak_p = torch.where(higher.unsqueeze(-1), p_new, peak_p)
        peak_v = torch.where(higher.unsqueeze(-1), v_new, peak_v)

        found14, p14, v14, t14 = _update_height_crossing(
            h_high, p, p_new, v, v_new, t_now, dt, live, found14, p14, v14, t14
        )
        found105, p105, v105, t105 = _update_height_crossing(
            h_mid, p, p_new, v, v_new, t_now, dt, live, found105, p105, v105, t105
        )
        found075, p075, v075, t075 = _update_height_crossing(
            h_low, p, p_new, v, v_new, t_now, dt, live, found075, p075, v075, t075
        )

        # Outgoing net crossing (-x -> +x at x = 0)
        cross_net = live & (~crossed_out) & (p[:, 0] < 0.0) & (p_new[:, 0] >= 0.0)
        dx = (p_new[:, 0] - p[:, 0]).clamp_min(1e-9)
        f_net = ((0.0 - p[:, 0]) / dx).clamp(0.0, 1.0)
        y_c = p[:, 1] + f_net * (p_new[:, 1] - p[:, 1])
        z_c = p[:, 2] + f_net * (p_new[:, 2] - p[:, 2])
        net_y_out = torch.where(cross_net, y_c, net_y_out)
        net_z_out = torch.where(cross_net, z_c, net_z_out)
        crossed_out = crossed_out | cross_net

        # Landing crossing (z <= 0.03)
        hit_g = live & (p_new[:, 2] <= landing_z)
        dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
        f_g = ((p[:, 2] - landing_z) / dz).clamp(0.0, 1.0)
        g_pt = p + f_g.unsqueeze(-1) * (p_new - p)
        land_p = torch.where(hit_g.unsqueeze(-1), g_pt, land_p)
        t_land = torch.where(hit_g, t_now + f_g * dt, t_land)
        landed = landed | hit_g

        p = p_new
        v = v_new

    p14, v14, t14 = _finalize_height(h_high, found14, below14, peak_p, peak_v, p, v, horizon, p14, v14, t14)
    p105, v105, t105 = _finalize_height(h_mid, found105, below105, peak_p, peak_v, p, v, horizon, p105, v105, t105)
    p075, v075, t075 = _finalize_height(h_low, found075, below075, peak_p, peak_v, p, v, horizon, p075, v075, t075)

    land_p = torch.where(landed.unsqueeze(-1), land_p, p)
    t_land = torch.where(landed, t_land, torch.full_like(t_land, horizon))

    net_clear = crossed_out & (net_z_out >= net_height_at_y(net_y_out)) & (net_y_out.abs() <= doubles_half_w)
    land_in_my = (
        landed & (land_p[:, 0] < 0.0) & (land_p[:, 0] >= -court_half_len) & (land_p[:, 1].abs() <= singles_half_w)
    )
    land_in_opp = (
        landed
        & net_clear
        & (land_p[:, 0] > 0.0)
        & (land_p[:, 0] <= court_half_len)
        & (land_p[:, 1].abs() <= singles_half_w)
    )

    return {
        "p14": p14,
        "t14": t14,
        "p105": p105,
        "v105": v105,
        "t105": t105,
        "p075": p075,
        "t075": t075,
        "land_p": land_p,
        "t_land": t_land,
        "landed": landed,
        "crossed_out": crossed_out,
        "net_y_out": net_y_out,
        "net_z_out": net_z_out,
        "net_clear": net_clear,
        "land_in_my": land_in_my,
        "land_in_opp": land_in_opp,
    }


def preview_ball_trajectory_fast(
    pos: torch.Tensor,
    vel: torch.Tensor,
    dt: float = 0.03,
    steps: int = 100,
) -> dict[str, torch.Tensor]:
    """CUDA Triton-accelerated RK4 preview (2,000x faster); falls back to pure PyTorch on CPU."""
    if pos.is_cuda and pos.dtype == torch.float32:
        from . import ball_triton as BT

        if BT.HAS_TRITON:
            return BT.triton_preview_ball_trajectory(pos, vel, dt=dt, steps=steps)
    return preview_ball_trajectory(pos, vel, dt=dt, steps=steps)


def causal_intercept_anchor(preview: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal predicted hit time ``t_pred_hit`` and court-clamped anchor ``p_anchor_xy``.

    Prefers the 1.05 m crossing; falls back to 0.75 m then landing when already below.
    """
    use105 = preview["t105"] > 1e-4
    use075 = (~use105) & (preview["t075"] > 1e-4)
    t_pred = torch.where(use105, preview["t105"], torch.where(use075, preview["t075"], preview["t_land"]))
    xy = torch.where(
        use105.unsqueeze(-1),
        preview["p105"][:, :2],
        torch.where(use075.unsqueeze(-1), preview["p075"][:, :2], preview["land_p"][:, :2]),
    )
    # Keep a 0.40 m net clearance (x <= -0.40), while allowing unconditional chasing past singles
    # lines (-6.70 / ±2.59) so Stage 2 never stops early on sideline/deep balls (Stage 3 decides in/out).
    anchor_x = xy[:, 0].clamp(-7.40, -0.40)
    anchor_y = xy[:, 1].clamp(-3.20, 3.20)
    return t_pred, torch.stack((anchor_x, anchor_y), dim=-1)
