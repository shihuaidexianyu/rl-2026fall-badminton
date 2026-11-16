"""Feed bank for training: shuttles launched from the opponent's half toward the learner.

Pure torch, no simulator imports. A candidate launch (position, speed, elevation, heading) is rolled out with the
same force law as ``DualAgentBadmintonEnv._apply_shuttle_forces`` (a = -(k/m)|v|v + g). Candidates that clear the
net, stay inside the singles sidelines and land inside the target rectangle go into a bank built once at start-up;
the environment then draws from the bank on every reset.

``cfg`` is duck-typed: it needs the ``feed_*`` fields of the training cfg plus ``shuttle_drag_k``, ``shuttle_mass``,
``gravity_z``, ``shuttle_landing_detection_height`` and ``court`` (``net_x``, ``half_length``, ``singles_half_width``).
The opponent stands still at x = half_length / 2 (its reset pose), so a feed must pass over it with room to spare.
"""

from __future__ import annotations

import math

import torch

_DT = 0.005
_STEPS = 900
_SIDELINE_MARGIN = 0.15
_MAX_CHUNKS = 50


def rollout(pos, vel, drag_over_mass, gravity, planes, landing_z, dt=_DT, steps=_STEPS):
    """Integrate every candidate until it lands (or ``steps`` run out).

    ``planes`` are x positions the shuttle should pass going toward negative x (net, opponent). Returns
    ``crossed`` and ``cross_z`` (shape ``(..., len(planes))``: passed the plane before landing, and the height there),
    ``landed``, ``land_xy`` and ``max_abs_y`` (largest sideways excursion before landing).
    """
    pos, vel = pos.clone(), vel.clone()
    shape = pos.shape[:-1]
    planes = torch.tensor(planes, device=pos.device)
    crossed = torch.zeros(*shape, len(planes), dtype=torch.bool, device=pos.device)
    landed = torch.zeros(shape, dtype=torch.bool, device=pos.device)
    cross_z = torch.zeros(*shape, len(planes), device=pos.device)
    max_abs_y = torch.zeros(shape, device=pos.device)
    land_xy = torch.zeros(*shape, 2, device=pos.device)
    for step in range(steps):
        speed = vel.norm(dim=-1, keepdim=True)
        accel = -drag_over_mass * speed * vel
        accel[..., 2] += gravity
        vel = vel + accel * dt
        new = pos + vel * dt
        before, after = pos[..., 0:1], new[..., 0:1]
        cross = ~crossed & ~landed[..., None] & (before > planes) & (after <= planes)
        frac = (before - planes) / (before - after).clamp_min(1e-9)
        cross_z = torch.where(cross, pos[..., 2:3] + frac * (new[..., 2:3] - pos[..., 2:3]), cross_z)
        crossed |= cross
        ground = ~landed & (new[..., 2] <= landing_z)
        land_xy = torch.where(ground[..., None], new[..., :2], land_xy)
        max_abs_y = torch.where(landed, max_abs_y, torch.maximum(max_abs_y, new[..., 1].abs()))
        landed |= ground
        pos = new
        if step % 50 == 49 and bool(landed.all()):
            break
    return crossed, cross_z, landed, land_xy, max_abs_y


def _candidates(count: int, cfg, device):
    def uniform(bounds):
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(count, device=device)

    x0, y0, z0 = uniform(cfg.feed_launch_x), uniform(cfg.feed_launch_y), uniform(cfg.feed_launch_z)
    heading = torch.atan2(uniform(cfg.feed_target_y) - y0, uniform(cfg.feed_target_x) - x0)
    elevation = uniform((math.radians(cfg.feed_elevation_deg[0]), math.radians(cfg.feed_elevation_deg[1])))
    speed = uniform(cfg.feed_speed)
    horizontal = speed * elevation.cos()
    pos = torch.stack((x0, y0, z0), dim=-1)
    vel = torch.stack((horizontal * heading.cos(), horizontal * heading.sin(), speed * elevation.sin()), dim=-1)

    crossed, cross_z, landed, land_xy, max_abs_y = rollout(
        pos,
        vel,
        cfg.shuttle_drag_k / cfg.shuttle_mass,
        cfg.gravity_z,
        (cfg.court.net_x, 0.5 * cfg.court.half_length),
        cfg.shuttle_landing_detection_height,
    )
    inside = (
        (land_xy[:, 0] >= cfg.feed_target_x[0])
        & (land_xy[:, 0] <= cfg.feed_target_x[1])
        & (land_xy[:, 1] >= cfg.feed_target_y[0])
        & (land_xy[:, 1] <= cfg.feed_target_y[1])
    )
    ok = (
        crossed.all(dim=-1)
        & landed
        & inside
        & (cross_z[:, 0] >= cfg.feed_net_clearance)
        & (cross_z[:, 1] >= cfg.feed_opponent_clearance)
        & (max_abs_y <= cfg.court.singles_half_width - _SIDELINE_MARGIN)
    )
    return pos, vel, land_xy, ok


def build_feed_bank(cfg, size: int, device, chunk: int = 100_000):
    """Return ``(position, velocity, landing_xy, acceptance_rate)`` for ``size`` accepted feeds (court-local)."""
    kept, total, tried = [], 0, 0
    for _ in range(_MAX_CHUNKS):
        pos, vel, land_xy, ok = _candidates(chunk, cfg, device)
        kept.append((pos[ok], vel[ok], land_xy[ok]))
        total += int(ok.sum())
        tried += chunk
        if total >= size:
            break
    if total < size:
        raise ValueError(
            f"Feed bank: only {total} of {size} feeds accepted from {tried} candidates; "
            "widen the launch, speed or elevation ranges or shrink the target rectangle."
        )
    pos, vel, land_xy = (torch.cat(part)[:size] for part in zip(*kept))
    return pos, vel, land_xy, total / tried
