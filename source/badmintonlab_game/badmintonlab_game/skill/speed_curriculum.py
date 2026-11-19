"""Speed-limit probe for footwork: velocity commands up to per-direction caps that grow while tracked.

Pure torch (no Isaac imports) so ``tests/`` can check it.  Training-side only: the S1b judge and its gates
are untouched.  The env owns the state; this module holds the sampling, redirect and promotion rules.

Directions are the heading-frame sectors ``forward`` (|x| >= |y|, x >= 0), ``lateral`` (|y| > |x|) and
``backward`` (|x| >= |y|, x < 0).  The cap along an arbitrary heading is the ellipse through the axis caps
(forward or backward cap on x, lateral cap on y), so a command at a given fraction of its cap is comparably hard
in every direction.  A share of commands is drawn in the top band of the cap (the frontier).  Only those are
scored, after a settle window, by the relative tracking error ``|v - c| / |c|`` and by falls.  Each sector keeps
a window of ``min_commands`` scored commands: when the window is full the cap steps up if the window mean error
and fall rate are good enough, and the window restarts either way.
"""

from __future__ import annotations

import math

import torch

SECTORS = ("forward", "lateral", "backward")


def sector_of(direction_h: torch.Tensor) -> torch.Tensor:
    """Sector index (0 forward, 1 lateral, 2 backward) of heading-frame directions ``(n, 2)``."""
    x, y = direction_h[:, 0], direction_h[:, 1]
    lateral = y.abs() > x.abs()
    return torch.where(lateral, 1, torch.where(x >= 0, 0, 2)).long()


def cap_along(direction_h: torch.Tensor, caps: torch.Tensor) -> torch.Tensor:
    """Speed cap along each direction ``(n, 2)``: ellipse with x semi-axis forward/backward cap, y lateral cap."""
    u = direction_h / direction_h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    cx = torch.where(u[:, 0] >= 0, caps[0], caps[2])
    return 1.0 / ((u[:, 0] / cx).square() + (u[:, 1] / caps[1]).square()).sqrt().clamp_min(1e-9)


def sample_commands(
    n: int, caps: torch.Tensor, frontier_fraction: float, frontier_band: tuple[float, float], device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Heading-frame velocity commands ``(n, 2)``, frontier mask ``(n,)`` and sector ``(n,)``.

    Direction is uniform on the circle.  Frontier commands take a magnitude uniform in ``frontier_band`` x cap,
    the others uniform in [0, cap]."""
    angle = torch.rand(n, device=device) * 2 * math.pi
    u = torch.stack((angle.cos(), angle.sin()), -1)
    frontier = torch.rand(n, device=device) < frontier_fraction
    lo = torch.where(frontier, frontier_band[0], 0.0)
    hi = torch.where(frontier, frontier_band[1], 1.0)
    magnitude = cap_along(u, caps) * (lo + torch.rand(n, device=device) * (hi - lo))
    return u * magnitude.unsqueeze(-1), frontier, sector_of(u)


def outward(pos_xy: torch.Tensor, vel_w: torch.Tensor, box: tuple[float, float, float]) -> torch.Tensor:
    """True where the robot is outside the box ``(x_min, x_max, |y|_max)`` and the world velocity points further
    out on a violated side."""
    x_min, x_max, y_max = box
    x, y = pos_xy[:, 0], pos_xy[:, 1]
    return (
        ((x > x_max) & (vel_w[:, 0] > 0))
        | ((x < x_min) & (vel_w[:, 0] < 0))
        | ((y > y_max) & (vel_w[:, 1] > 0))
        | ((y < -y_max) & (vel_w[:, 1] < 0))
    )


def redirect(vel_h: torch.Tensor, direction_h: torch.Tensor, caps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Point commands along ``direction_h`` (e.g. toward the box centre), keeping their fraction of the cap.

    Returns the new commands and their sectors.  Aiming at the centre is inward on every violated side at once,
    so a redirected command cannot be flagged as outward again."""
    fraction = vel_h.norm(dim=-1) / cap_along(vel_h, caps)
    u = direction_h / direction_h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return u * (fraction * cap_along(u, caps)).unsqueeze(-1), sector_of(u)


def window_step(
    caps: list[float],
    err_sum: list[float],
    fall_sum: list[float],
    count: list[float],
    max_caps: tuple[float, ...],
    step: float,
    max_rel_err: float,
    max_fall: float,
    min_commands: int,
) -> list[tuple[int, float, float, bool]]:
    """Close full windows.  Returns ``(sector, mean_err, fall_rate, promoted)`` per closed window.

    Mutates the inputs: a closed window resets ``err_sum``/``fall_sum``/``count`` of its sector; a promoted sector
    raises its cap by ``step`` (clamped to ``max_caps``).  A sector already at its max cap still closes windows so
    its statistics stay fresh, but never promotes."""
    closed = []
    for s in range(len(caps)):
        if count[s] < min_commands:
            continue
        err = err_sum[s] / count[s]
        fall = fall_sum[s] / count[s]
        promoted = err <= max_rel_err and fall <= max_fall and caps[s] < max_caps[s] - 1e-9
        if promoted:
            caps[s] = min(caps[s] + step, max_caps[s])
        err_sum[s] = fall_sum[s] = count[s] = 0.0
        closed.append((s, err, fall, promoted))
    return closed
