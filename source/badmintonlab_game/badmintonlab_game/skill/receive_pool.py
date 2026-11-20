"""Pre-planned receive scenarios for joint footwork + swing training; pure torch, no Isaac imports.

``shot_planner.plan_shot`` costs about 12-14 s per call whatever the batch size, so the env cannot plan at
reset time.  This module plans once: it draws robot start positions and shuttle feeds on the opponent half,
solves the planner for every feed, keeps the feasible ones and stores the complete terminal command
(stance, hit time, sweet-spot pose and velocity, outgoing shot).  The env then samples rows from the pool.

Contact times lie on the 20 ms control grid: the planner candidate grid starts at 0.36 s with a 20 ms step and
the env launches on the same grid, so the designated hit step coincides with the real contact step.

Rows are sorted by the distance the robot has to move, so a curriculum is a prefix of the sorted pool.  A fixed
share of every training/evaluation split is disjoint (random permutation with a fixed seed), so evaluation
scenarios are never drawn while training.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass

import torch

from . import racket_trajectory
from .feeder import LAUNCH_REGION, solve_launch
from .shot_planner import ShotPlannerCfg, plan_shot

POOL_KEYS = (
    "robot_xy",
    "start",
    "vel",
    "hit_time",
    "hit_point",
    "move_target",
    "racket_position",
    "racket_velocity",
    "racket_normal",
    "racket_speed",
    "outgoing_velocity",
    "predicted_landing",
    "required_move_speed",
    "move_dist",
    "traj_swing",
    "traj_back",
    "traj_follow",
    "traj_follow_dist",
    "traj_cost",
)


@dataclass
class PoolSpec:
    """Scenario distribution and planner limits of the receive pool."""

    enabled: bool = False
    candidates: int = 131072
    """Feeds tried; roughly a quarter survive the planner."""
    seed: int = 7
    eval_fraction: float = 0.1
    robot_x: tuple[float, float] = (-5.8, -1.8)
    robot_abs_y: float = 1.8
    feed_dist: tuple[float, float] = (0.0, 2.2)
    """Planar distance of the feed's pass-through point from the nominal contact point of the start position."""
    flight_s: tuple[float, float] = (1.0, 1.8)
    landing_x: tuple[float, float] = (2.5, 5.5)
    landing_abs_y: float = 2.0
    hit_height: tuple[float, float] = (0.9, 1.1)
    hit_x: tuple[float, float] = (-6.2, -1.3)
    hit_abs_y: float = 2.3
    hit_time_s: tuple[float, float] = (0.36, 2.0)
    move_lead_s: float = 0.3
    walking_prep_s: float = 0.7
    """The racket trajectory starts this long before the footwork deadline (while the robot is still walking), so it
    spans ``walking_prep_s + move_lead_s`` up to the contact."""
    max_move_speed: float = 1.0
    max_racket_speed: float = 10.5
    max_residual: float = 0.02
    """Feeds whose launch solve misses the pass-through point by more than this (m) are dropped."""
    ready: tuple[float, ...] = (0.0,) * 7
    """Ready pose at the stance: sweet-spot offset from the root (x, y, z), face normal (x, y, z), root height.
    The env fills it from forward kinematics of the default pose; it anchors the racket trajectory start."""
    recovery_s: float = 0.55
    """Racket trajectory recovery time (``RacketTrajectoryCfg.recovery_s``)."""


def planner_cfg(spec: PoolSpec) -> ShotPlannerCfg:
    return ShotPlannerCfg(
        hit_time_s=spec.hit_time_s,
        hit_height=spec.hit_height,
        hit_x=spec.hit_x,
        hit_abs_y=spec.hit_abs_y,
        move_lead_s=spec.move_lead_s,
        max_move_speed=spec.max_move_speed,
        max_racket_speed=spec.max_racket_speed,
    )


def spec_key(spec: PoolSpec) -> str:
    """Stable short hash of every field that changes the pool contents."""
    fields = asdict(spec)
    fields.pop("enabled")
    return hashlib.sha1(json.dumps(fields, sort_keys=True, default=list).encode()).hexdigest()[:10]


def sample_inputs(spec: PoolSpec, device: str | torch.device) -> tuple[torch.Tensor, ...]:
    """Draw receive requests before applying any planner feasibility filter."""
    cfg = planner_cfg(spec)
    n = spec.candidates
    gen = torch.Generator(device=device)
    gen.manual_seed(spec.seed)

    def uniform(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=device, generator=gen)

    offset = torch.tensor(cfg.stance_offset_xy, device=device)
    robot = torch.stack((uniform(*spec.robot_x), uniform(-spec.robot_abs_y, spec.robot_abs_y)), dim=-1)
    angle, dist = uniform(-math.pi, math.pi), uniform(*spec.feed_dist)
    target_xy = robot - offset + dist.unsqueeze(-1) * torch.stack((angle.cos(), angle.sin()), dim=-1)
    target_xy[:, 0] = target_xy[:, 0].clamp(*spec.hit_x)
    target_xy[:, 1] = target_xy[:, 1].clamp(-spec.hit_abs_y, spec.hit_abs_y)
    target = torch.cat((target_xy, uniform(*spec.hit_height).unsqueeze(-1)), dim=-1)
    x_lo, x_hi, y_max, z0 = LAUNCH_REGION
    start = torch.stack((uniform(x_lo, x_hi), uniform(-y_max, y_max), torch.full((n,), z0, device=device)), dim=-1)
    velocity, residual = solve_launch(start, target, uniform(*spec.flight_s))
    landing = torch.stack((uniform(*spec.landing_x), uniform(-spec.landing_abs_y, spec.landing_abs_y)), dim=-1)
    return robot, start, velocity, landing, residual


def build_pool(spec: PoolSpec, device: str | torch.device = "cuda", chunk: int = 16384) -> dict[str, torch.Tensor]:
    """Plan random feeds and return the feasible ones (unsorted, all keys of POOL_KEYS).

    The planner scores every request against every candidate contact time, so its memory grows with the batch;
    requests are planned ``chunk`` at a time."""
    cfg = planner_cfg(spec)
    robot, start, velocity, landing, residual = sample_inputs(spec, device)
    parts: list[dict[str, torch.Tensor]] = []
    for lo in range(0, robot.shape[0], chunk):
        rows = slice(lo, lo + chunk)
        plan = plan_shot(start[rows], velocity[rows], robot[rows], landing[rows], cfg)
        keep = plan["feasible"] & (residual[rows] < spec.max_residual) & torch.isfinite(velocity[rows]).all(dim=-1)
        part = {
            "robot_xy": robot[rows],
            "start": start[rows],
            "vel": velocity[rows],
            "hit_time": plan["hit_time"],
            "hit_point": plan["hit_point"],
            "move_target": plan["move_target"],
            "racket_position": plan["racket_position"],
            "racket_velocity": plan["racket_velocity"],
            "racket_normal": plan["racket_normal"],
            "racket_speed": plan["racket_speed"],
            "outgoing_velocity": plan["outgoing_velocity"],
            "predicted_landing": plan["predicted_landing"][:, :2],
            "required_move_speed": plan["required_move_speed"],
            "move_dist": (plan["move_target"] - robot[rows]).norm(dim=-1),
        }
        parts.append({key: value[keep].contiguous() for key, value in part.items()})
    pool = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    pool.update(trajectory_parameters(pool, spec))
    return pool


def trajectory_parameters(pool: dict[str, torch.Tensor], spec: PoolSpec, chunk: int = 8192) -> dict[str, torch.Tensor]:
    """Contact-anchored racket trajectory (``racket_trajectory.optimize``) for every row.

    The trajectory runs in the court frame from the ready pose at the stance (``move_target``, yaw 0) to the planned
    contact.  It spans the last ``spec.walking_prep_s + spec.move_lead_s`` seconds before contact: time zero is
    ``walking_prep_s`` before the footwork deadline, the contact is at ``walking_prep_s + move_lead_s``.  While the robot
    is still walking the env carries the trajectory with the body (``footwork.carry_with_body``), so the backswing is
    prepared during the approach.  The solve depends on the row only (translation invariant), so it is done here once
    rather than at every launch in the env.
    """
    sweet, normal0, root_z = (torch.tensor(spec.ready[i : i + 3], device=pool["move_target"].device) for i in (0, 3, 6))
    names = {
        "swing_duration": "traj_swing",
        "backswing_distance": "traj_back",
        "follow_duration": "traj_follow",
        "follow_distance": "traj_follow_dist",
        "cost": "traj_cost",
    }
    out = {name: [] for name in names.values()}
    count = pool["move_target"].shape[0]
    for lo in range(0, count, chunk):
        rows = slice(lo, min(lo + chunk, count))
        root = torch.cat((pool["move_target"][rows], root_z[:1].expand(pool["move_target"][rows].shape[0], 1)), dim=-1)
        params = racket_trajectory.optimize(
            root,
            torch.full_like(pool["hit_time"][rows], spec.walking_prep_s + spec.move_lead_s),
            root + sweet,
            normal0.expand_as(root),
            pool["racket_position"][rows],
            pool["racket_velocity"][rows],
            pool["racket_normal"][rows],
            spec.recovery_s,
        )
        for key, name in names.items():
            out[name].append(params[key])
    return {name: torch.cat(parts) if parts else torch.zeros(0, device=sweet.device) for name, parts in out.items()}


def split_sorted(
    pool: dict[str, torch.Tensor], eval_fraction: float, seed: int, key: str = "move_dist"
) -> dict[str, dict[str, torch.Tensor]]:
    """Disjoint ``train`` / ``eval`` splits, each sorted ascending by ``key``.

    ``move_dist`` sorts by how far the robot must go; ``required_move_speed`` sorts by how fast it must go to
    arrive by the deadline (distance over the time the planner leaves), which is the difficulty a curriculum
    should follow."""
    count = pool[key].shape[0]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).to(pool[key].device)
    n_eval = int(round(count * eval_fraction))
    out = {}
    for name, rows in (("eval", order[:n_eval]), ("train", order[n_eval:])):
        rows = rows[pool[key][rows].argsort()]
        out[name] = {k: value[rows] for k, value in pool.items()}
    return out


def draw(
    split: dict[str, torch.Tensor],
    count: int,
    limit: float,
    full_fraction: float,
    generator: torch.Generator | None = None,
    key: str = "move_dist",
) -> torch.Tensor:
    """Row indices into a split sorted by ``key``: uniform over rows with ``key <= limit``, with ``full_fraction`` of
    the draws taken from the whole split so the harder rows keep a gradient while the curriculum is still narrow."""
    dist = split[key]
    device = dist.device
    total = dist.shape[0]
    below = int(torch.searchsorted(dist, torch.tensor(float(limit), device=device), right=True).clamp(1, total))
    u = torch.rand(count, device=device, generator=generator)
    full = torch.rand(count, device=device, generator=generator) < full_fraction
    rows = (u * below).long().clamp(max=below - 1)
    return torch.where(full, (u * total).long().clamp(max=total - 1), rows)


def load_or_build(
    spec: PoolSpec,
    device: str | torch.device,
    cache_dir: str = "tmp/receive_pool",
    verbose: bool = True,
    sort_key: str = "move_dist",
) -> dict[str, dict[str, torch.Tensor]]:
    """Cached ``split_sorted`` of the pool; the cache key hashes the spec and the sort key, so a change rebuilds."""
    path = os.path.join(cache_dir, f"pool_{spec_key(spec)}_{sort_key}.pt")
    if os.path.exists(path):
        data = torch.load(path, map_location=device)
        if verbose:
            print(
                f"[pool] loaded {path}: train={data['train']['move_dist'].shape[0]} eval={data['eval']['move_dist'].shape[0]}"
            )
        return data
    if verbose:
        print(f"[pool] planning {spec.candidates} feeds (about 30-60 s) ...", flush=True)
    pool = build_pool(spec, device)
    data = split_sorted(pool, spec.eval_fraction, spec.seed, sort_key)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp"
    torch.save({k: {a: b.cpu() for a, b in v.items()} for k, v in data.items()}, tmp)
    os.replace(tmp, path)  # atomic: two processes building at once cannot leave a torn file
    if verbose:
        feasible = pool["move_dist"].shape[0]
        print(f"[pool] kept {feasible}/{spec.candidates} ({feasible / spec.candidates:.1%}) -> {path}", flush=True)
    return {k: {a: b.to(device) for a, b in v.items()} for k, v in data.items()}
