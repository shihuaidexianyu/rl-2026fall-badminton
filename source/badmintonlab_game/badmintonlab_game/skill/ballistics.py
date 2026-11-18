"""Shuttle flight model shared by the env, the critic landing estimate and the feeder.

Exactly the official dynamics: gravity plus quadratic drag ``F = -k |v| v`` with
k = 0.00110 and m = 0.00519, integrated with RK4.  Pure torch.
"""

from __future__ import annotations

import torch

MASS = 0.00519
DRAG_K = 0.00110
GRAVITY_Z = -9.81
LANDING_Z = 0.03


def _accel(vel: torch.Tensor) -> torch.Tensor:
    acc = -DRAG_K / MASS * vel.norm(dim=-1, keepdim=True) * vel
    acc[..., 2] += GRAVITY_Z
    return acc


def rk4_step(pos: torch.Tensor, vel: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    k1v = _accel(vel)
    k2v = _accel(vel + 0.5 * dt * k1v)
    k3v = _accel(vel + 0.5 * dt * k2v)
    k4v = _accel(vel + dt * k3v)
    new_vel = vel + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    new_pos = pos + dt / 6.0 * (vel + 2 * (vel + 0.5 * dt * k1v) + 2 * (vel + 0.5 * dt * k2v) + (vel + dt * k3v))
    return new_pos, new_vel


def predict_landing(
    pos: torch.Tensor, vel: torch.Tensor, dt: float = 0.01, horizon: float = 4.0, landing_z: float = LANDING_Z
) -> tuple[torch.Tensor, torch.Tensor]:
    """Landing point (N, 3) and time-to-land (N,) of shuttles at ``pos``/``vel`` (court-local).

    Shuttles already at or below ``landing_z`` return their own position and time 0;
    shuttles that do not land within ``horizon`` return the last integrated point.
    """
    p, v = pos.clone(), vel.clone()
    landed = p[:, 2] <= landing_z
    land = p.clone()
    t_land = torch.zeros(p.shape[0], device=p.device)
    steps = int(round(horizon / dt))
    for i in range(steps):
        p_new, v_new = rk4_step(p, v, dt)
        hit = ~landed & (p_new[:, 2] <= landing_z)
        if hit.any():
            frac = ((p[:, 2] - landing_z) / (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)).clamp(0, 1).unsqueeze(-1)
            point = p + frac * (p_new - p)
            land = torch.where(hit.unsqueeze(-1), point, land)
            t_land = torch.where(hit, (i + frac.squeeze(-1)) * dt, t_land)
            landed |= hit
        p, v = p_new, v_new
        if bool(landed.all()):
            break
    land = torch.where(landed.unsqueeze(-1), land, p)
    t_land = torch.where(landed, t_land, torch.full_like(t_land, horizon))
    return land, t_land


def time_to_height(
    pos: torch.Tensor, vel: torch.Tensor, height: float, dt: float = 0.005, horizon: float = 3.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """First descending crossing of ``height``: (point (N, 3), time (N,)); falls back to the landing."""
    p, v = pos.clone(), vel.clone()
    found = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    point = p.clone()
    t_hit = torch.full((p.shape[0],), horizon, device=p.device)
    for i in range(int(round(horizon / dt))):
        p_new, v_new = rk4_step(p, v, dt)
        cross = ~found & (p[:, 2] > height) & (p_new[:, 2] <= height) & (v_new[:, 2] < 0)
        if cross.any():
            frac = ((p[:, 2] - height) / (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)).clamp(0, 1).unsqueeze(-1)
            point = torch.where(cross.unsqueeze(-1), p + frac * (p_new - p), point)
            t_hit = torch.where(cross, (i + frac.squeeze(-1)) * dt, t_hit)
            found |= cross
        p, v = p_new, v_new
        if bool(found.all()):
            break
    return point, t_hit


def predict_flight(
    pos: torch.Tensor,
    vel: torch.Tensor,
    net_x: float = 0.0,
    dt: float = 0.01,
    horizon: float = 4.0,
    sync: bool = True,
) -> dict[str, torch.Tensor]:
    """Landing point/time plus the (y, z) where the flight first crosses ``x = net_x`` going +x.

    ``net_y``/``net_z`` are NaN when the predicted flight never crosses the net plane.
    ``sync=False`` avoids host synchronisation (fixed iteration count, for per-step use).
    """
    p, v = pos.clone(), vel.clone()
    n = p.shape[0]
    landed = p[:, 2] <= LANDING_Z
    land = p.clone()
    t_land = torch.zeros(n, device=p.device)
    crossed = torch.zeros(n, dtype=torch.bool, device=p.device)
    net_yz = torch.full((n, 2), float("nan"), device=p.device)
    for i in range(int(round(horizon / dt))):
        p_new, v_new = rk4_step(p, v, dt)
        live = ~landed
        cross = live & ~crossed & (p[:, 0] < net_x) & (p_new[:, 0] >= net_x)
        frac = ((net_x - p[:, 0]) / (p_new[:, 0] - p[:, 0]).clamp_min(1e-9)).clamp(0, 1).unsqueeze(-1)
        net_yz = torch.where(cross.unsqueeze(-1), (p + frac * (p_new - p))[:, 1:], net_yz)
        crossed |= cross
        hit = live & (p_new[:, 2] <= LANDING_Z)
        frac = ((p[:, 2] - LANDING_Z) / (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)).clamp(0, 1).unsqueeze(-1)
        land = torch.where(hit.unsqueeze(-1), p + frac * (p_new - p), land)
        t_land = torch.where(hit, (i + frac.squeeze(-1)) * dt, t_land)
        landed |= hit
        p, v = p_new, v_new
        if sync and i % 25 == 24 and bool(landed.all()):
            break
    land = torch.where(landed.unsqueeze(-1), land, p)
    return {"land": land, "t_land": t_land, "landed": landed, "net_y": net_yz[:, 0], "net_z": net_yz[:, 1]}
