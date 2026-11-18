"""Frozen S1b footwork scenario and acceptance gate (TODO Stage 1A).

Ported verbatim (logic, constants and random-draw order) from the original
evaluator in ``rl-2026fall-badminton`` commit ``4b509d6``: ``code/lessons.py``
(``points``, ``targets``, ``motion_reference``, ``time_budget``; lesson
``S1b_medium``), ``code/env.py`` (reset/command schedule), ``code/rewards.py``
(``update_task`` stability rule) and ``code/diagnose_s1b.py`` (statistics).
Do not change any number here: the TODO forbids altering S1b's scene, seed or
denominators.  Pure torch, no Isaac Sim dependency.
"""

from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- frozen scene
BOUNDS = (-6.55, -1.25, -2.44, 2.44)
"""Player-0 half in court-local metres: (x_min, x_max, y_min, y_max)."""
DISTANCE = (0.1, 2.0)
"""S1b_medium target distance range (m)."""
YAW_RANGE = math.pi
"""Initial yaw drawn uniformly in [-pi, pi]."""
POSE_SCALE = 1.0
COMMANDS_PER_EPISODE = 2
INACTIVE_FRACTION = 0.2
"""Fraction of episodes that only hold (no command)."""
FIRST_COMMAND_DELAY = (0.5, 1.5)
BUDGET_CATEGORY_WEIGHTS = (0.2, 0.4, 0.4)
HOLD_WINDOW_WEIGHTS = (0.9, 0.1, 0.0)
HOLD_BOUNDS = ((2.0, 6.0), (6.0, 20.0), (20.0, 60.0))
SCORE_TAIL = 0.3
"""A non-hit command is scored 0.3 s after its deadline."""
EVAL_SEED = 42
EVAL_NUM_ENVS = 256
EVAL_STEPS = 750
EPISODE_LENGTH_S = 300.0

# ---------------------------------------------------------------- frozen stability rule
STABLE_RADIUS = 0.2
STABLE_SPEED = 0.25
STABLE_ANG_SPEED = 0.5
STABLE_TILT = math.pi / 12
STABLE_HOLD = 0.3
FOOT_FORCE_THRESHOLD = 3.0
TRAVEL_ELAPSED_MIN = 0.05

# ---------------------------------------------------------------- acceptance gate
MIN_TRAVEL_SPEED = 0.55
MIN_ARRIVAL_RATE = 0.60
MIN_DEADLINE_STABLE_RATE = 0.60
MAX_FALL_RATE = 0.02


def reset_joint_spread(joint_names: list[str]) -> list[float]:
    """Uniform reset noise per joint: shoulders/elbows 0.03 rad, others 0.015 rad."""
    return [0.03 if "Shoulder" in name or "Elbow" in name else 0.015 for name in joint_names]


def motion_reference(distance: torch.Tensor) -> torch.Tensor:
    d = torch.as_tensor(distance)
    t = torch.where(d <= 1.5, 2 * torch.sqrt(d / 6), d / 3 + 0.5)
    return t + 0.34


def time_budget(distance: torch.Tensor, category: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
    lower = torch.tensor((1.05, 1.35, 3.0), device=distance.device)[category]
    upper = torch.tensor((1.35, 3.0, 8.0), device=distance.device)[category]
    return torch.ceil(motion_reference(distance) * (lower + fraction * (upper - lower)) / 0.02) * 0.02


def hold_duration(count: int, device) -> torch.Tensor:
    if count == 0:
        return torch.zeros(0, device=device)
    group = torch.multinomial(torch.tensor(HOLD_WINDOW_WEIGHTS, device=device), count, True)
    bounds = torch.tensor(HOLD_BOUNDS, device=device)[group]
    duration = bounds[:, 0] + torch.rand(count, device=device) * (bounds[:, 1] - bounds[:, 0])
    return torch.ceil(duration / 0.02) * 0.02


def points(count: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Stratified 6x6 court-cell start positions: interior/edge/corner = 50/30/20 %."""
    kinds = torch.multinomial(torch.tensor((0.5, 0.3, 0.2), device=device), count, True)
    groups = [[], [], []]
    for x in range(6):
        for y in range(6):
            groups[int(x in (0, 5)) + int(y in (0, 5))].append(x * 6 + y)
    cell = torch.empty(count, device=device, dtype=torch.long)
    for k, group in enumerate(groups):
        ids = (kinds == k).nonzero().flatten()
        cell[ids] = torch.tensor(group, device=device)[torch.randint(len(group), (len(ids),), device=device)]
    unit = (torch.stack((cell // 6, cell % 6), -1) + torch.rand(count, 2, device=device)) / 6
    lo = torch.tensor((BOUNDS[0], BOUNDS[2]), device=device)
    width = torch.tensor((BOUNDS[1] - BOUNDS[0], BOUNDS[3] - BOUNDS[2]), device=device)
    return lo + unit * width, cell


def targets(start: torch.Tensor, upper: float, lower: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Feasible in-court stand targets at a stratified distance from ``start``.

    Returns ``(target, recovery)``; ``recovery`` marks starts outside the half whose
    target is the nearest in-court point.
    """
    n = len(start)
    dev = start.device
    corners = torch.tensor([(x, y) for x in BOUNDS[:2] for y in BOUNDS[2:]], device=dev)
    far = (start[:, None] - corners).norm(dim=-1).amax(-1) - 0.015
    upper_t = torch.minimum(torch.full_like(far, float(upper)), far)
    nearest = start.clone()
    nearest[:, 0] = nearest[:, 0].clamp(BOUNDS[0] + 0.002, BOUNDS[1] - 0.002)
    nearest[:, 1] = nearest[:, 1].clamp(BOUNDS[2] + 0.002, BOUNDS[3] - 0.002)
    minimum = (nearest - start).norm(dim=-1)
    recovery = (minimum > upper_t) | (upper_t < lower)

    group = torch.multinomial(torch.tensor((0.3, 0.35, 0.35), device=dev), n, True)
    lo = torch.where(
        group == 0,
        0.1,
        torch.where(group == 1, torch.minimum(upper_t * 0.4, torch.ones_like(upper_t) * 0.5), upper_t * 0.65),
    )
    hi = torch.where(
        group == 0,
        torch.minimum(upper_t, torch.ones_like(upper_t) * 0.5),
        torch.where(group == 1, torch.maximum(lo, upper_t * 0.65), upper_t),
    )
    lo = torch.maximum(lo, minimum + 0.001)
    lo = torch.maximum(lo, torch.full_like(lo, float(lower)))
    hi = torch.maximum(lo, hi)
    radius = lo + (hi - lo) * torch.rand(n, device=dev)
    result = torch.empty_like(start)
    result[recovery] = nearest[recovery]
    pending = ~recovery
    for _ in range(32):
        ids = pending.nonzero().flatten()
        a = torch.rand(len(ids), device=dev) * 2 * math.pi
        p = start[ids] + radius[ids, None] * torch.stack((a.cos(), a.sin()), -1)
        good = (p[:, 0] >= BOUNDS[0]) & (p[:, 0] <= BOUNDS[1]) & (p[:, 1] >= BOUNDS[2]) & (p[:, 1] <= BOUNDS[3])
        result[ids[good]] = p[good]
        pending[ids[good]] = False
    ids = pending.nonzero().flatten()
    if len(ids):
        a = torch.arange(1024, device=dev) * 2 * math.pi / 1024
        p = start[ids, None] + radius[ids, None, None] * torch.stack((a.cos(), a.sin()), -1)
        good = (
            (p[:, :, 0] >= BOUNDS[0])
            & (p[:, :, 0] <= BOUNDS[1])
            & (p[:, :, 1] >= BOUNDS[2])
            & (p[:, :, 1] <= BOUNDS[3])
        )
        possible = good.any(-1)
        failed = ids[~possible]
        result[failed] = nearest[failed]
        recovery[failed] = True
        ids = ids[possible]
        good = good[possible]
        p = p[possible]
        if len(ids):
            pick = torch.multinomial(good.float(), 1).flatten()
            result[ids] = p[torch.arange(len(ids), device=dev), pick]
    return result, recovery


def stable_now(
    distance: torch.Tensor,
    speed_xy: torch.Tensor,
    ang_speed: torch.Tensor,
    gravity_b_z: torch.Tensor,
    any_foot_support: torch.Tensor,
    racket_on_ground: torch.Tensor,
) -> torch.Tensor:
    """Per-step stability predicate of the original ``update_task``."""
    upright = gravity_b_z <= -math.cos(STABLE_TILT)
    return (
        (distance <= STABLE_RADIUS + 1e-6)
        & (speed_xy <= STABLE_SPEED + 1e-6)
        & (ang_speed <= STABLE_ANG_SPEED + 1e-6)
        & upright
        & any_foot_support
        & ~racket_on_ground
    )


def acceptance(travel_speed: float, arrival_rate: float, deadline_stable_rate: float, fall_rate: float) -> dict:
    checks = {
        "travel_speed": float(travel_speed) >= MIN_TRAVEL_SPEED,
        "arrival_rate": float(arrival_rate) >= MIN_ARRIVAL_RATE,
        "deadline_stable_rate": float(deadline_stable_rate) >= MIN_DEADLINE_STABLE_RATE,
        "fall_rate": float(fall_rate) <= MAX_FALL_RATE,
    }
    checks["passed"] = all(checks.values())
    return checks


def summarize(rows: torch.Tensor) -> dict:
    """Aggregate per-command rows exactly like the original ``diagnose_s1b``.

    Row columns: 0 initial distance, 1 min distance, 2 deadline distance, 3 budget,
    4 mean airborne feet, 5 landings, 6 mean speed, 7 arrived, 8 fell,
    9 deadline stable (nan if the deadline was not reached), 10 bearing deg,
    11 travel speed, 12 time to first arrival (nan if never).
    """
    if rows.numel() == 0:
        raise RuntimeError("no movement commands in the evaluation window")
    elapsed = rows[:, 12]
    travel_mask = torch.isnan(elapsed) | (elapsed > TRAVEL_ELAPSED_MIN)
    travel_speed = rows[travel_mask, 11].mean() if travel_mask.any() else torch.tensor(float("nan"))
    arrival = rows[:, 7].mean()
    stable = torch.nanmean(rows[:, 9])
    fall = rows[:, 8].mean()
    result = {
        "commands": int(rows.shape[0]),
        "travel_speed": float(travel_speed),
        "arrival_rate": float(arrival),
        "deadline_stable_rate": float(stable),
        "fall_rate": float(fall),
        "deadline_stable_denominator": int((~torch.isnan(rows[:, 9])).sum()),
    }
    result["acceptance"] = acceptance(travel_speed, arrival, stable, fall)
    return result
