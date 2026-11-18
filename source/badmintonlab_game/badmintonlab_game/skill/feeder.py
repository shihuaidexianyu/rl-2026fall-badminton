"""Stage 2 ball feeder: launch velocities that pass the shuttle through an intercept point at a set time.

The receive curriculum (TODO Stage 2: 2a/2b/2c) picks an intercept point near the robot and a
flight time; this module solves, under the official drag model, the launch velocity from a
point on the opponent half.  Pure torch, batched Newton iteration on the RK4 flight.
"""

from __future__ import annotations

import torch

from .ballistics import rk4_step

# Opponent-side launch region in the canonical court frame (robot on x < 0): (x_lo, x_hi, |y|_max, z)
LAUNCH_REGION = (2.0, 5.0, 2.0, 1.2)

# TODO Stage 2 receive curriculum: (distance from robot m, flight time s)
RECEIVE_LEVELS = {
    "2a": ((0.2, 0.5), (1.2, 1.8)),
    "2b": ((0.8, 1.2), (0.8, 1.2)),
    "2c": ((0.8, 1.2), (0.8, 1.2)),  # plus a 0.1-0.2 m/s terminal-velocity command
}


def flight_position(start: torch.Tensor, vel: torch.Tensor, time: torch.Tensor, dt: float = 0.005) -> torch.Tensor:
    """Position after ``time`` seconds (per row) under gravity + quadratic drag."""
    p, v = start.clone(), vel.clone()
    steps = int(torch.ceil(time.max() / dt).item()) if time.numel() else 0
    out = p.clone()
    for i in range(steps):
        h = (time - i * dt).clamp(0.0, dt)
        p_new, v_new = rk4_step(p, v, dt)
        frac = (h / dt).unsqueeze(-1)
        out = torch.where((h > 0).unsqueeze(-1), p + frac * (p_new - p), out)
        p, v = p_new, v_new
    return out


def solve_launch(
    start: torch.Tensor, target: torch.Tensor, time: torch.Tensor, iters: int = 8, eps: float = 1e-3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch velocity (N, 3) so the shuttle from ``start`` reaches ``target`` after ``time``.

    Returns (velocity, residual distance m).  Starts from the drag-free solution and applies
    Newton steps with a finite-difference Jacobian.
    """
    g = torch.tensor((0.0, 0.0, -9.81), device=start.device)
    t = time.unsqueeze(-1)
    vel = (target - start - 0.5 * g * t * t) / t
    for _ in range(iters):
        pos = flight_position(start, vel, time)
        err = pos - target
        jac = torch.empty((start.shape[0], 3, 3), device=start.device)
        for k in range(3):
            dv = torch.zeros_like(vel)
            dv[:, k] = eps
            jac[:, :, k] = (flight_position(start, vel + dv, time) - pos) / eps
        vel = vel - torch.linalg.solve(jac, err.unsqueeze(-1)).squeeze(-1)
    residual = (flight_position(start, vel, time) - target).norm(dim=-1)
    return vel, residual


def sample_feed(
    robot_xy: torch.Tensor, level: str, hit_height: tuple[float, float] = (0.9, 1.3), generator=None
) -> dict[str, torch.Tensor]:
    """Sample a receive task: intercept point near the robot, flight time, launch point and velocity."""
    n, dev = robot_xy.shape[0], robot_xy.device

    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=dev, generator=generator)

    (d_lo, d_hi), (t_lo, t_hi) = RECEIVE_LEVELS[level]
    angle = uniform(-torch.pi, torch.pi)
    dist = uniform(d_lo, d_hi)
    target = torch.stack(
        (
            robot_xy[:, 0] + dist * torch.cos(angle),
            robot_xy[:, 1] + dist * torch.sin(angle),
            uniform(*hit_height),
        ),
        dim=-1,
    )
    target[:, 0] = target[:, 0].clamp(-6.4, -0.6)
    target[:, 1] = target[:, 1].clamp(-2.4, 2.4)
    x_lo, x_hi, y_max, z0 = LAUNCH_REGION
    start = torch.stack((uniform(x_lo, x_hi), uniform(-y_max, y_max), torch.full((n,), z0, device=dev)), dim=-1)
    flight = uniform(t_lo, t_hi)
    vel, residual = solve_launch(start, target, flight)
    return {"target": target, "flight_time": flight, "start": start, "velocity": vel, "residual": residual}
