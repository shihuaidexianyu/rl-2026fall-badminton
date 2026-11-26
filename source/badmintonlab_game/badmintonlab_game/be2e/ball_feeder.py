"""Stage 2 ballistic ball feeder, EventsCfg serve spawn, and 2C stratified shot pool (plan_ac.md §5).

Pure PyTorch (zero Isaac Sim dependency) so every ballistic solve, net-clearance check,
serve spawn bound, and 3x3x3 stratified resampling invariant can be unit-tested directly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from . import ball_triton as BT
from .ball_state import (
    COURT_HALF_LEN,
    LANDING_Z,
    SINGLES_HALF_W,
    _rk4_step,
    net_height_at_y,
    preview_ball_trajectory_fast,
)

# Official static-drop serve coordinates in canonical court frame (eval-play exact match)
SERVE_RELEASE_LOCAL: tuple[float, float, float] = (-2.55, 0.0, 2.20)

# Optimized EventsCfg golden serve/defense-compatible spawn zone (User Decision #3 & plan_ac.md §5.1)
EVENTS_CFG_SPAWN_X: tuple[float, float] = (-2.95, -2.75)
EVENTS_CFG_SPAWN_Y: tuple[float, float] = (-0.65, -0.45)
EVENTS_CFG_SPAWN_YAW: tuple[float, float] = (-0.08, 0.08)

# Opponent launch region for synthetic incoming feeds: (x_lo, x_hi, |y|_max, z_lo, z_hi)
DEFAULT_LAUNCH_REGION: tuple[float, float, float, float, float] = (1.8, 5.2, 2.1, 1.1, 2.2)


def flight_position(start: torch.Tensor, vel: torch.Tensor, time: torch.Tensor, dt: float = 0.01) -> torch.Tensor:
    """Shuttle position ``(N, 3)`` after per-row ``time (N,)`` under exact official drag + gravity."""
    if time.numel() == 0:
        return start.clone()
    if start.is_cuda and start.dtype == torch.float32 and BT.HAS_TRITON and dt >= 0.039:
        # Covers up to 64 * dt (>= 2.56 s) in a single fused Triton kernel with zero CPU-GPU sync.
        return BT.triton_flight_position(start, vel, time, dt=dt, max_steps=64)
    p = start.clone()
    v = vel.clone()
    steps = int(math.ceil(float(time.max().item()) / dt))
    out = p.clone()
    for i in range(steps):
        rem = (time - float(i) * dt).clamp(0.0, dt)
        p_new, v_new = _rk4_step(p, v, dt)
        frac = (rem / dt).unsqueeze(-1)
        out = torch.where((rem > 0.0).unsqueeze(-1), p + frac * (p_new - p), out)
        p, v = p_new, v_new
    return out


def solve_launch(
    start: torch.Tensor,
    target: torch.Tensor,
    time: torch.Tensor,
    iters: int = 4,
    eps: float = 1e-3,
    dt: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Newton inverse-ballistics solver (single 4x-stacked Jacobian rollout per iter)."""
    n = start.shape[0]
    if n == 0:
        return torch.zeros_like(start), torch.zeros(0, device=start.device, dtype=start.dtype)
    dev, dtype = start.device, start.dtype
    g = torch.tensor((0.0, 0.0, -9.81), device=dev, dtype=dtype)
    t = time.unsqueeze(-1).clamp_min(0.15)
    # Initial guess: drag-free parabola scaled slightly upward to help Newton converge smoothly
    vel = (target - start - 0.5 * g * t * t) / t
    vel = vel * 1.15

    # Pre-build 4x stacked start/time and basis perturbations so all 4 RK4 rollouts run in 1 batch
    start4 = start.repeat(4, 1)
    time4 = time.repeat(4)
    delta = torch.zeros((4 * n, 3), device=dev, dtype=dtype)
    delta[n : 2 * n, 0] = eps
    delta[2 * n : 3 * n, 1] = eps
    delta[3 * n : 4 * n, 2] = eps
    eye = torch.eye(3, device=dev, dtype=dtype).unsqueeze(0)

    for _ in range(iters):
        vel4 = vel.repeat(4, 1) + delta
        pos4 = flight_position(start4, vel4, time4, dt=dt).view(4, n, 3)
        pos = pos4[0]
        err = pos - target
        jac = ((pos4[1:] - pos.unsqueeze(0)) / eps).permute(1, 2, 0)  # (N, 3, 3)
        step = torch.linalg.solve(jac + 1e-6 * eye, err.unsqueeze(-1)).squeeze(-1)
        vel = vel - step.clamp(-25.0, 25.0)
    residual = (flight_position(start, vel, time, dt=dt) - target).norm(dim=-1)
    return vel, residual


# Candidate flight times (s) for the ideal return; solve_launch's fused Triton rollout covers up to 2.56 s.
IDEAL_FLIGHT_TIMES: tuple[float, ...] = (0.55, 0.75, 0.95, 1.20, 1.45, 1.75, 2.10)


def ideal_return_velocity(
    hit_pos: torch.Tensor,
    target_xy: torch.Tensor,
    net_z_target: torch.Tensor | None = None,
    flight_times: Sequence[float] = IDEAL_FLIGHT_TIMES,
    max_residual: float = 0.10,
) -> torch.Tensor:
    """Outgoing shuttle velocity ``(N, 3)`` of the ideal return from ``hit_pos`` to land on ``target_xy``.

    One drag-exact launch per candidate flight time. Without an arc command (``net_z_target`` None or NaN in
    that row) the slowest launch wins: it reaches the same landing point with the least racket speed, so the
    face normal derived from it never asks for a harder swing than the shot needs. With an arc command the
    launch whose net crossing height is closest to ``net_z_target`` wins. Mirror-equivariant in ``y``.
    """
    m, k = hit_pos.shape[0], len(flight_times)
    if m == 0:
        return torch.zeros_like(hit_pos)
    dev, dtype = hit_pos.device, hit_pos.dtype
    start = hit_pos.repeat(k, 1)
    land = torch.cat((target_xy, torch.full((m, 1), LANDING_Z, device=dev, dtype=dtype)), dim=-1).repeat(k, 1)
    times = torch.tensor(tuple(flight_times), device=dev, dtype=dtype).repeat_interleave(m)
    vel, res = solve_launch(start, land, times, iters=5)
    vel_k = vel.view(k, m, 3)
    cost = vel_k.norm(dim=-1)
    if net_z_target is not None:
        pv = preview_ball_trajectory_fast(start, vel)
        z_err = (pv["net_z_out"].view(k, m) - net_z_target.unsqueeze(0)).abs()
        z_err = torch.where(pv["crossed_out"].view(k, m), z_err, torch.full_like(z_err, math.inf))
        cost = torch.where(torch.isnan(net_z_target).unsqueeze(0), cost, z_err)
    res_k = torch.nan_to_num(res.view(k, m), nan=math.inf)
    ok = (res_k <= max_residual) & torch.isfinite(cost) & torch.isfinite(vel_k).all(dim=-1)
    best = torch.where(
        ok.any(dim=0),
        torch.where(ok, cost, torch.full_like(cost, math.inf)).argmin(dim=0),
        res_k.argmin(dim=0),
    )
    return vel_k[best, torch.arange(m, device=dev)]


def _net_clear_incoming(
    start: torch.Tensor, vel: torch.Tensor, dt: float = 0.04, steps: int = 50
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check whether incoming shots (+x -> -x) clear the net plane ``x = 0`` above ``h_net(y)``."""
    if start.is_cuda and start.dtype == torch.float32 and BT.HAS_TRITON:
        return BT.triton_net_clear_incoming(start, vel, dt=dt, steps=steps)
    p = start.clone()
    v = vel.clone()
    n = p.shape[0]
    crossed = torch.zeros(n, device=p.device, dtype=torch.bool)
    net_y = torch.zeros(n, device=p.device, dtype=p.dtype)
    net_z = torch.zeros(n, device=p.device, dtype=p.dtype)
    for _ in range(steps):
        p_new, v_new = _rk4_step(p, v, dt)
        hit = (~crossed) & (p[:, 0] > 0.0) & (p_new[:, 0] <= 0.0)
        dx = (p[:, 0] - p_new[:, 0]).clamp_min(1e-9)
        frac = (p[:, 0] / dx).clamp(0.0, 1.0)
        net_y = torch.where(hit, p[:, 1] + frac * (p_new[:, 1] - p[:, 1]), net_y)
        net_z = torch.where(hit, p[:, 2] + frac * (p_new[:, 2] - p[:, 2]), net_z)
        crossed = crossed | hit
        p, v = p_new, v_new
    ok = crossed & (net_z >= net_height_at_y(net_y) + 0.05) & (net_y.abs() <= 3.0)
    return ok, net_z


def sample_incoming_feed(
    robot_xy: torch.Tensor,
    dist_range: tuple[float, float],
    flight_time_range: tuple[float, float],
    hit_height_range: tuple[float, float],
    launch_region: tuple[float, float, float, float, float] = DEFAULT_LAUNCH_REGION,
    target_bounds: tuple[float, float, float, float] = (-6.2, -0.6, -2.35, 2.35),
    max_req_move_speed: float = 2.6,
    min_time_margin: float = 0.35,
    dist_min_per_env: torch.Tensor | None = None,
    dist_max_per_env: torch.Tensor | None = None,
    dist_buckets: Sequence[tuple[float, float, float]] | None = None,
    high_intercept_prob: float = 0.0,
    high_intercept_height: tuple[float, float] = (1.65, 1.95),
    jump_smash_drill_mask: torch.Tensor | None = None,
    jump_smash_dist_range: tuple[float, float] = (0.15, 1.05),
    jump_smash_flight_range: tuple[float, float] = (1.05, 1.55),
    generator: torch.Generator | None = None,
    lateral_heading: torch.Tensor | None = None,
    lateral_side: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Sample physically valid, net-clearing incoming shuttles arriving near ``robot_xy``.

    * When ``dist_buckets`` is provided as ``((d_lo, d_max, prob), ...)``, each env samples a
      distance stratum according to ``prob`` and selects an in-court landing target matching
      that exact distance bucket (eliminating court-boundary clamping collapse of far shots).
    * Otherwise, when ``dist_max_per_env (N,)`` is provided, radial distance is sampled
      uniformly in ``[dist_range[0], dist_max_per_env[i]]``.
    * With per-env distance bounds, ``lateral_heading`` (world yaw) and ``lateral_side`` (-1, 0, +1)
      bias the intercept toward the requested side in the robot's heading frame.
    Returns dict with ``start (N, 3)``, ``velocity (N, 3)``, ``target (N, 3)``,
    ``flight_time (N,)``, ``residual (N,)``.
    """
    n, dev = robot_xy.shape[0], robot_xy.device
    if n == 0:
        z3 = torch.zeros((0, 3), device=dev)
        z1 = torch.zeros(0, device=dev)
        return {"start": z3, "velocity": z3, "target": z3, "flight_time": z1, "residual": z1}

    def uni(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=dev, generator=generator)

    angle = uni(-math.pi, math.pi)
    if lateral_heading is not None and lateral_side is not None:
        # Nonzero sign requests a side relative to the robot heading. Zero keeps the usual draw.
        side_angle = lateral_heading + lateral_side * (math.pi / 2.0) + angle / 6.0
        angle = torch.where(lateral_side != 0, side_angle, angle)
    if dist_min_per_env is not None and dist_max_per_env is not None:
        lo_d = dist_min_per_env.to(device=dev, dtype=robot_xy.dtype).clamp_min(0.0)
        hi_d = dist_max_per_env.to(device=dev, dtype=robot_xy.dtype).clamp_min(0.0)
        hi_d = torch.maximum(hi_d, lo_d)
        dist = lo_d + (hi_d - lo_d) * torch.rand(n, device=dev, generator=generator)

        k_cand = 24
        cx = target_bounds[0] + (target_bounds[1] - target_bounds[0]) * torch.rand(
            (n, k_cand), device=dev, generator=generator, dtype=robot_xy.dtype
        )
        cy = target_bounds[2] + (target_bounds[3] - target_bounds[2]) * torch.rand(
            (n, k_cand), device=dev, generator=generator, dtype=robot_xy.dtype
        )
        px = (robot_xy[:, 0] + dist * angle.cos()).clamp(target_bounds[0], target_bounds[1]).unsqueeze(1)
        py = (robot_xy[:, 1] + dist * angle.sin()).clamp(target_bounds[2], target_bounds[3]).unsqueeze(1)
        cand_x = torch.cat((px, cx), dim=1)
        cand_y = torch.cat((py, cy), dim=1)
        dx = cand_x - robot_xy[:, 0:1]
        dy = cand_y - robot_xy[:, 1:2]
        cand_d = (dx.square() + dy.square()).sqrt()
        cost = (cand_d - dist.unsqueeze(1)).abs()
        if lateral_heading is not None and lateral_side is not None:
            side = lateral_side.unsqueeze(1)
            local_y = dy * lateral_heading.cos().unsqueeze(1) - dx * lateral_heading.sin().unsqueeze(1)
            wrong_side = (side != 0) & (local_y * side < 0.12)
            cost = cost.masked_fill(wrong_side & (~wrong_side).any(dim=1, keepdim=True), float("inf"))
        best = cost.argmin(dim=1, keepdim=True)
        tx = cand_x.gather(1, best).squeeze(1)
        ty = cand_y.gather(1, best).squeeze(1)
    elif dist_buckets is not None and len(dist_buckets) > 0:
        b_tensor = torch.tensor(dist_buckets, device=dev, dtype=robot_xy.dtype)
        probs = b_tensor[:, 2].clamp_min(0.0)
        probs = probs / probs.sum().clamp_min(1e-8)
        b_idx = torch.multinomial(probs, n, replacement=True, generator=generator)
        b_lo = b_tensor[b_idx, 0]
        b_hi = b_tensor[b_idx, 1]
        dist = b_lo + (b_hi - b_lo) * torch.rand(n, device=dev, generator=generator)

        # In-court distance-matched target selection (K=24 court candidates + 1 polar candidate)
        # prevents .clamp(target_bounds) from collapsing 3.5-4.5 m shots into 1.0 m near-wall shots.
        k_cand = 24
        cx = target_bounds[0] + (target_bounds[1] - target_bounds[0]) * torch.rand(
            (n, k_cand), device=dev, generator=generator, dtype=robot_xy.dtype
        )
        cy = target_bounds[2] + (target_bounds[3] - target_bounds[2]) * torch.rand(
            (n, k_cand), device=dev, generator=generator, dtype=robot_xy.dtype
        )
        px = (robot_xy[:, 0] + dist * angle.cos()).clamp(target_bounds[0], target_bounds[1]).unsqueeze(1)
        py = (robot_xy[:, 1] + dist * angle.sin()).clamp(target_bounds[2], target_bounds[3]).unsqueeze(1)
        cand_x = torch.cat((px, cx), dim=1)
        cand_y = torch.cat((py, cy), dim=1)
        cand_d = ((cand_x - robot_xy[:, 0:1]).square() + (cand_y - robot_xy[:, 1:2]).square()).sqrt()
        best = (cand_d - dist.unsqueeze(1)).abs().argmin(dim=1, keepdim=True)
        tx = cand_x.gather(1, best).squeeze(1)
        ty = cand_y.gather(1, best).squeeze(1)
    else:
        if dist_max_per_env is not None:
            lo_d = float(dist_range[0])
            hi_d = dist_max_per_env.to(device=dev, dtype=robot_xy.dtype).clamp_min(lo_d)
            dist = lo_d + (hi_d - lo_d) * torch.rand(n, device=dev, generator=generator)
        else:
            dist = uni(dist_range[0], dist_range[1])
        tx = (robot_xy[:, 0] + dist * angle.cos()).clamp(target_bounds[0], target_bounds[1])
        ty = (robot_xy[:, 1] + dist * angle.sin()).clamp(target_bounds[2], target_bounds[3])
    tz = uni(hit_height_range[0], hit_height_range[1])
    if high_intercept_prob > 0.0:
        is_hi = torch.rand(n, device=dev, generator=generator) < float(high_intercept_prob)
        tz_hi = uni(high_intercept_height[0], high_intercept_height[1])
        tz = torch.where(is_hi, tz_hi, tz)

    # Dedicated near-range overhead jump-smash drills: 0.15-1.05 m horizontal step + 1.65-1.95 m
    # golden jump-smash zone (exact T1 URDF reach: 1.79 m standing -> 1.94-1.99 m with +15-20 cm jump).
    if jump_smash_drill_mask is not None and jump_smash_drill_mask.any():
        jm = jump_smash_drill_mask.to(device=dev, dtype=torch.bool)
        jd = uni(jump_smash_dist_range[0], jump_smash_dist_range[1])
        j_ang = uni(-math.pi, math.pi)
        j_tx = (robot_xy[:, 0] + jd * j_ang.cos()).clamp(-6.2, -0.8)
        j_ty = (robot_xy[:, 1] + jd * j_ang.sin()).clamp(-2.35, 2.35)
        j_tz = uni(high_intercept_height[0], high_intercept_height[1])
        tx = torch.where(jm, j_tx, tx)
        ty = torch.where(jm, j_ty, ty)
        tz = torch.where(jm, j_tz, tz)
    target = torch.stack((tx, ty, tz), dim=-1)

    actual_dist = (target[:, :2] - robot_xy).norm(dim=-1)
    t_flight = uni(flight_time_range[0], flight_time_range[1])
    if max_req_move_speed > 0.0:
        min_t = actual_dist / max_req_move_speed + float(min_time_margin)
        t_flight = torch.maximum(t_flight, min_t).clamp(flight_time_range[0], max(flight_time_range[1], 2.35))
    if jump_smash_drill_mask is not None and jump_smash_drill_mask.any():
        jm = jump_smash_drill_mask.to(device=dev, dtype=torch.bool)
        j_tf = uni(jump_smash_flight_range[0], jump_smash_flight_range[1])
        t_flight = torch.where(jm, j_tf, t_flight)

    x_lo, x_hi, y_max, z_lo, z_hi = launch_region
    start = torch.stack((uni(x_lo, x_hi), uni(-y_max, y_max), uni(z_lo, z_hi)), dim=-1)
    vel, res = solve_launch(start, target, t_flight)

    # Single vectorized repair pass for rare low/flat trajectories that clip the net or exceed 55 m/s
    clear, _ = _net_clear_incoming(start, vel)
    bad = (~clear) | (vel.norm(dim=-1) > 55.0) | (res > 0.05) | (~torch.isfinite(vel).all(dim=-1))
    if bad.any():
        b_ids = bad.nonzero(as_tuple=False).squeeze(-1)
        s_fix = start[b_ids].clone()
        s_fix[:, 2] = 2.0
        t_fix = (t_flight[b_ids] + 0.30).clamp(max=2.45)
        v_fix, r_fix = solve_launch(s_fix, target[b_ids], t_fix)
        start[b_ids] = s_fix
        t_flight[b_ids] = t_fix
        vel[b_ids] = v_fix
        res[b_ids] = r_fix

    return {"start": start, "velocity": vel, "target": target, "flight_time": t_flight, "residual": res}


def sample_serve_spawn(
    n: int,
    device: torch.device | str,
    jitter_xy: float = 0.20,
    jitter_yaw: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample robot ``(xy (N, 2), yaw (N,))`` around the optimized EventsCfg serve/defense zone."""

    def uni(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=device, generator=generator)

    x = (uni(*EVENTS_CFG_SPAWN_X) + uni(-jitter_xy, jitter_xy)).clamp(-6.4, -0.8)
    y = (uni(*EVENTS_CFG_SPAWN_Y) + uni(-jitter_xy, jitter_xy)).clamp(-2.35, 2.35)
    yaw = uni(*EVENTS_CFG_SPAWN_YAW) + uni(-jitter_yaw, jitter_yaw)
    return torch.stack((x, y), dim=-1), yaw


def sample_target_command(
    n: int,
    device: torch.device | str,
    x_range: tuple[float, float] = (0.8, 6.2),
    y_abs_max: float = 2.3,
    arc_range: tuple[float, float] = (-1.0, 1.0),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample opponent-court target landing ``(N, 2)`` and desired ``shot_arc (N,)``."""

    def uni(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=device, generator=generator)

    tx = uni(x_range[0], x_range[1])
    ty = uni(-y_abs_max, y_abs_max)
    arc = uni(arc_range[0], arc_range[1])
    return torch.stack((tx, ty), dim=-1), arc


class StratifiedBallPool:
    """Stage 2C 3x3 court-grid x 3 speed/height stratified real-match incoming ball pool (plan_ac.md §5.1).

    Prevents narrow-distribution collapse when replaying real shots collected from 2B mirror self-play.
    """

    def __init__(self, start_pos: torch.Tensor, start_vel: torch.Tensor, device: torch.device | str):
        pos = start_pos.to(device=device, dtype=torch.float32).clone()
        vel = start_vel.to(device=device, dtype=torch.float32).clone()
        # Canonicalize into incoming direction (opponent x > 0 -> own half x < 0)
        flip = pos[:, 0] < 0.0
        if flip.any():
            pos[flip, 0] = -pos[flip, 0]
            pos[flip, 1] = -pos[flip, 1]
            vel[flip, 0] = -vel[flip, 0]
            vel[flip, 1] = -vel[flip, 1]

        # Preview incoming trajectories to filter legal own-half landings & build 3x3x3 strata
        prev = preview_ball_trajectory_fast(pos, vel)
        valid = prev["land_in_my"] & (prev["t_land"] >= 0.45) & (prev["t_land"] <= 2.8)
        if not valid.any():
            raise ValueError("StratifiedBallPool received zero valid own-half incoming shots.")

        self.start_pos = pos[valid].contiguous()
        self.start_vel = vel[valid].contiguous()
        land_xy = prev["land_p"][valid, :2]
        v105_mag = prev["v105"][valid].norm(dim=-1)

        # 3x3 own-court landing grid: x in [-6.7, 0] (3 bins), y in [-2.59, 2.59] (3 bins)
        gx = (((-land_xy[:, 0]) / COURT_HALF_LEN) * 3.0).long().clamp(0, 2)
        gy = (((land_xy[:, 1] + SINGLES_HALF_W) / (2.0 * SINGLES_HALF_W)) * 3.0).long().clamp(0, 2)
        # 3 arrival speed/tempo tertiles via quantiles
        q33 = torch.quantile(v105_mag, 1.0 / 3.0)
        q66 = torch.quantile(v105_mag, 2.0 / 3.0)
        gs = torch.where(v105_mag < q33, 0, torch.where(v105_mag < q66, 1, 2)).long()
        stratum_id = gx * 9 + gy * 3 + gs  # 0..26

        self.strata: list[torch.Tensor] = []
        for s in range(27):
            idx = (stratum_id == s).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                self.strata.append(idx)
        self.device = self.start_pos.device

    @classmethod
    def load(cls, path: str, device: torch.device | str) -> StratifiedBallPool:
        data = torch.load(path, map_location=device, weights_only=True)
        return cls(data["start_pos"], data["start_vel"], device=device)

    @property
    def size(self) -> int:
        return int(self.start_pos.shape[0])

    @property
    def num_active_strata(self) -> int:
        return len(self.strata)

    def sample(self, n: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniformly sample across active strata, then uniformly within each chosen stratum."""
        k = len(self.strata)
        chosen_s = torch.randint(0, k, (n,), device=self.device, generator=generator)
        chosen_idx = torch.empty(n, dtype=torch.long, device=self.device)
        for s_idx, pool_ids in enumerate(self.strata):
            mask = chosen_s == s_idx
            cnt = int(mask.sum().item())
            if cnt > 0:
                pick = torch.randint(0, pool_ids.numel(), (cnt,), device=self.device, generator=generator)
                chosen_idx[mask] = pool_ids[pick]
        return self.start_pos[chosen_idx], self.start_vel[chosen_idx]
