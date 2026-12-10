"""Role-aware serve/receive spawn distributions for robust full-rally evaluation.

The official shuttle is dropped at canonical ``(-2.55, 0, 2.20)``.  The serve
range below deliberately covers a reachable neighborhood of that drop rather
than pretending that every court position is a physically reasonable serve
start.  Receiver bounds match the established Stage-2B receive distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

ROBUST_SERVE_SPAWN_X = (-3.35, -1.75)
ROBUST_SERVE_SPAWN_Y = (-0.90, 0.90)
ROBUST_SERVE_SPAWN_YAW = (-0.35, 0.35)
ROBUST_RECEIVE_SPAWN_X = (-5.00, -1.60)
ROBUST_RECEIVE_SPAWN_Y = (-1.70, 1.70)
ROBUST_RECEIVE_SPAWN_YAW = (-0.35, 0.35)

Bounds = tuple[float, float]


# V8 submission box. Each stage widens each planar edge by at most 10 cm.
SERVE_CURRICULUM_LAST_STAGE = 15


def curriculum_serve_bounds(stage: int) -> tuple[Bounds, Bounds, Bounds]:
    if not 0 <= stage <= SERVE_CURRICULUM_LAST_STAGE:
        raise ValueError(f"Invalid serve curriculum stage: {stage}")
    margin = stage * 0.10
    yaw = min(ROBUST_SERVE_SPAWN_YAW[1], 0.03 + stage * 0.03)
    return (
        (max(ROBUST_SERVE_SPAWN_X[0], -2.74 - margin), min(ROBUST_SERVE_SPAWN_X[1], -2.66 + margin)),
        (max(ROBUST_SERVE_SPAWN_Y[0], 0.54 - margin), min(ROBUST_SERVE_SPAWN_Y[1], 0.62 + margin)),
        (-yaw, yaw),
    )


@dataclass
class ServeSpawnCurriculum:
    stage: int = 0
    attempts: int = 0
    clean: int = 0

    def observe(self, attempts: int, clean: int) -> None:
        if not 0 <= clean <= attempts:
            raise ValueError("Invalid clean serve counts")
        self.attempts += attempts
        self.clean += clean
        if self.attempts >= 64:
            if self.clean > 0.95 * self.attempts:
                self.stage = min(self.stage + 1, SERVE_CURRICULUM_LAST_STAGE)
            self.attempts = self.clean = 0

    def metrics(self) -> dict[str, int]:
        return {
            "Curriculum/stage": self.stage,
            "Curriculum/pending_attempts": self.attempts,
            "Curriculum/pending_clean": self.clean,
        }


def _mirror(bounds: Bounds, *, yaw: bool = False) -> Bounds:
    lo, hi = (float(value) for value in bounds)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError(f"Invalid spawn bounds: {bounds}")
    if yaw:
        return math.pi + lo, math.pi + hi
    return -hi, -lo


def _sample(bounds: Bounds, count: int, device: torch.device, *, reverse: bool = False) -> torch.Tensor:
    lo, hi = (float(value) for value in bounds)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError(f"Invalid spawn bounds: {bounds}")
    unit = torch.rand(count, device=device)
    if reverse:
        unit = 1.0 - unit
    return lo + unit * (hi - lo)


@torch.no_grad()
def sample_role_aware_spawn(
    initial_hitter: torch.Tensor,
    side: int,
    *,
    serve_x: Bounds = ROBUST_SERVE_SPAWN_X,
    serve_y: Bounds = ROBUST_SERVE_SPAWN_Y,
    serve_yaw: Bounds = ROBUST_SERVE_SPAWN_YAW,
    receive_x: Bounds = ROBUST_RECEIVE_SPAWN_X,
    receive_y: Bounds = ROBUST_RECEIVE_SPAWN_Y,
    receive_yaw: Bounds = ROBUST_RECEIVE_SPAWN_YAW,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample canonical role-specific poses, mirrored exactly for physical side 1.

    ``initial_hitter`` is already indexed to the reset courts.  The current rally's
    server flag must therefore be assigned before this function is called.
    """
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    initial_hitter = initial_hitter.reshape(-1)
    count = int(initial_hitter.numel())
    device = initial_hitter.device
    is_server = initial_hitter == side
    if side == 1:
        serve_x = _mirror(serve_x)
        serve_y = _mirror(serve_y)
        serve_yaw = _mirror(serve_yaw, yaw=True)
        receive_x = _mirror(receive_x)
        receive_y = _mirror(receive_y)
        receive_yaw = _mirror(receive_yaw, yaw=True)

    def _role_values(serve: Bounds, receive: Bounds, *, reverse: bool = False) -> torch.Tensor:
        serve_values = _sample(serve, count, device, reverse=reverse)
        receive_values = _sample(receive, count, device, reverse=reverse)
        return torch.where(is_server, serve_values, receive_values)

    return (
        _role_values(serve_x, receive_x, reverse=side == 1),
        _role_values(serve_y, receive_y, reverse=side == 1),
        _role_values(serve_yaw, receive_yaw),
    )
