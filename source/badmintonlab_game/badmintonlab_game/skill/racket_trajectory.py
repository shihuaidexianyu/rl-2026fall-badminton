"""Constrained, contact-anchored racket trajectories shared by serve and stationary return.

The sweet spot is a posed object, not a point-only target.  A trajectory specifies its position, velocity
and face normal throughout preparation, acceleration, contact, follow-through and recovery.  Contact state
is a boundary condition.  A small batched candidate search minimizes integrated acceleration, orientation
rate and workspace violations; robot joint/torque constraints remain in the policy's physical rewards.

Pure torch, no Isaac imports.  All positions/normals are world-frame quantities and time is episode time.
"""

from __future__ import annotations

import torch


def varied_targets(base_normal: torch.Tensor, base_height: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep one quarter of draws nominal; sample court-frame azimuth, elevation and height independently."""
    nominal = torch.rand_like(base_height) < 0.25
    yaw = torch.deg2rad(torch.empty_like(base_height).uniform_(-25, 25))
    elevation = torch.deg2rad(torch.empty_like(base_height).uniform_(20, 65))
    horizontal = elevation.cos()
    normal = torch.stack((horizontal * yaw.cos(), horizontal * yaw.sin(), elevation.sin()), dim=-1)
    height = torch.empty_like(base_height).uniform_(0.80, 1.25)
    return torch.where(nominal[:, None], base_normal, normal), torch.where(nominal, base_height, height)


def smoothstep(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quintic 0->1 and its derivative with respect to normalized time."""
    value = s**3 * (10 + s * (-15 + 6 * s))
    derivative = 30 * s.square() * (1 - 2 * s + s.square())
    return value, derivative


def hermite(
    p0: torch.Tensor,
    v0: torch.Tensor,
    p1: torch.Tensor,
    v1: torch.Tensor,
    elapsed: torch.Tensor,
    duration: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cubic Hermite position/velocity with both endpoint velocities prescribed."""
    d = torch.as_tensor(duration, device=p0.device).clamp_min(1e-5)
    s = (elapsed / d).clamp(0, 1)
    s2, s3 = s.square(), s**3
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    p = h00.unsqueeze(-1) * p0 + h10.unsqueeze(-1) * d.unsqueeze(-1) * v0
    p = p + h01.unsqueeze(-1) * p1 + h11.unsqueeze(-1) * d.unsqueeze(-1) * v1
    dh00, dh10 = 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1
    dh01, dh11 = -6 * s2 + 6 * s, 3 * s2 - 2 * s
    v = dh00.unsqueeze(-1) * p0 / d.unsqueeze(-1) + dh10.unsqueeze(-1) * v0
    v = v + dh01.unsqueeze(-1) * p1 / d.unsqueeze(-1) + dh11.unsqueeze(-1) * v1
    return p, v


def evaluate(
    time: torch.Tensor,
    hit_time: torch.Tensor,
    start_pos: torch.Tensor,
    start_normal: torch.Tensor,
    hit_pos: torch.Tensor,
    hit_vel: torch.Tensor,
    hit_normal: torch.Tensor,
    swing_duration: torch.Tensor,
    backswing_distance: torch.Tensor,
    follow_duration: torch.Tensor,
    follow_distance: torch.Tensor,
    recovery_s: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the full pose trajectory; contact position/velocity/face match exactly at ``hit_time``."""
    direction = hit_vel / hit_vel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    back = hit_pos - backswing_distance.unsqueeze(-1) * direction
    follow = hit_pos + follow_distance.unsqueeze(-1) * direction
    prep_end = (hit_time - swing_duration).clamp_min(1e-4)
    follow_end = hit_time + follow_duration
    recovery_end = torch.maximum(hit_time + recovery_s, follow_end + 1e-4)

    # Choose the physically equivalent face nearest the ready face, avoiding a needless 180-degree turn.
    sign = torch.where((start_normal * hit_normal).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
    face = hit_normal * sign

    s = (time / prep_end).clamp(0, 1)
    w, dw = smoothstep(s)
    p = start_pos + w.unsqueeze(-1) * (back - start_pos)
    v = dw.unsqueeze(-1) * (back - start_pos) / prep_end.unsqueeze(-1)
    n = start_normal + s.unsqueeze(-1) * (face - start_normal)

    swing = (time >= prep_end) & (time < hit_time)
    ps, vs = hermite(
        back,
        torch.zeros_like(hit_vel),
        hit_pos,
        hit_vel,
        (time - prep_end).clamp_min(0),
        swing_duration,
    )
    p, v = torch.where(swing.unsqueeze(-1), ps, p), torch.where(swing.unsqueeze(-1), vs, v)
    n = torch.where(swing.unsqueeze(-1), face, n)

    following = (time >= hit_time) & (time < follow_end)
    pf, vf = hermite(
        hit_pos,
        hit_vel,
        follow,
        torch.zeros_like(hit_vel),
        (time - hit_time).clamp_min(0),
        follow_duration,
    )
    p, v = torch.where(following.unsqueeze(-1), pf, p), torch.where(following.unsqueeze(-1), vf, v)
    n = torch.where(following.unsqueeze(-1), face, n)

    recovering = time >= follow_end
    sr = ((time - follow_end) / (recovery_end - follow_end)).clamp(0, 1)
    wr, dwr = smoothstep(sr)
    pr = follow + wr.unsqueeze(-1) * (start_pos - follow)
    vr = dwr.unsqueeze(-1) * (start_pos - follow) / (recovery_end - follow_end).unsqueeze(-1)
    nr = face + sr.unsqueeze(-1) * (start_normal - face)
    p = torch.where(recovering.unsqueeze(-1), pr, p)
    v = torch.where(recovering.unsqueeze(-1), vr, v)
    n = torch.where(recovering.unsqueeze(-1), nr, n)
    return p, v, n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def trajectory_cost(
    root_pos: torch.Tensor,
    hit_time: torch.Tensor,
    start_pos: torch.Tensor,
    start_normal: torch.Tensor,
    hit_pos: torch.Tensor,
    hit_vel: torch.Tensor,
    hit_normal: torch.Tensor,
    swing_duration: torch.Tensor,
    backswing_distance: torch.Tensor,
    follow_duration: torch.Tensor,
    follow_distance: torch.Tensor,
    recovery_s: float = 0.55,
    samples_per_phase: int = 5,
) -> torch.Tensor:
    """Integrated smoothness + face-rate cost with soft sweet-spot workspace constraints."""
    fraction = torch.linspace(0, 1, samples_per_phase, device=root_pos.device)
    prep_end = (hit_time - swing_duration).clamp_min(1e-4)
    follow_end = hit_time + follow_duration
    recovery_end = torch.maximum(hit_time + recovery_s, follow_end + 1e-4)
    zero = torch.zeros_like(hit_time)
    bounds = ((zero, prep_end), (prep_end, hit_time), (hit_time, follow_end), (follow_end, recovery_end))
    phases = []
    for k, (lo, hi) in enumerate(bounds):
        times = lo.unsqueeze(0) + fraction.unsqueeze(-1) * (hi - lo).unsqueeze(0)
        phases.append(times if k == 0 else times[1:])
    times = torch.cat(phases, dim=0)
    states = [
        evaluate(
            times[k],
            hit_time,
            start_pos,
            start_normal,
            hit_pos,
            hit_vel,
            hit_normal,
            swing_duration,
            backswing_distance,
            follow_duration,
            follow_distance,
            recovery_s,
        )
        for k in range(times.shape[0])
    ]
    p = torch.stack([s[0] for s in states])
    v = torch.stack([s[1] for s in states])
    n = torch.stack([s[2] for s in states])
    dt = (times[1:] - times[:-1]).clamp_min(1e-5)
    acc = (v[1:] - v[:-1]) / dt.unsqueeze(-1)
    face_cos = (n[1:] * n[:-1]).sum(-1).clamp(-1, 1)
    face_rate = torch.acos(face_cos) / dt

    rel = p - root_pos.unsqueeze(0)
    radial = rel[..., :2].norm(dim=-1)
    # Conservative T1 arm workspace about the trunk; violations guide the search, not a hard kinematic IK claim.
    violation = (radial - 0.95).clamp_min(0).square()
    violation += (-0.35 - rel[..., 2]).clamp_min(0).square()
    violation += (rel[..., 2] - 1.00).clamp_min(0).square()
    return 0.002 * acc.square().mean(dim=(0, 2)) + 0.02 * face_rate.square().mean(dim=0) + 20 * violation.mean(dim=0)


def optimize(
    root_pos: torch.Tensor,
    hit_time: torch.Tensor,
    start_pos: torch.Tensor,
    start_normal: torch.Tensor,
    hit_pos: torch.Tensor,
    hit_vel: torch.Tensor,
    hit_normal: torch.Tensor,
    recovery_s: float = 0.55,
) -> dict[str, torch.Tensor]:
    """Batched discrete trajectory-cost solve; returns the best parameters for every environment."""
    n = root_pos.shape[0]
    best = None
    best_cost = torch.full((n,), torch.inf, device=root_pos.device)
    for swing in (0.16, 0.20, 0.24, 0.28):
        for back in (0.30, 0.45, 0.60):
            for follow_time in (0.16, 0.24):
                params = {
                    "swing_duration": torch.full((n,), swing, device=root_pos.device),
                    "backswing_distance": torch.full((n,), back, device=root_pos.device),
                    "follow_duration": torch.full((n,), follow_time, device=root_pos.device),
                    "follow_distance": torch.full((n,), 0.30, device=root_pos.device),
                }
                cost = trajectory_cost(
                    root_pos,
                    hit_time,
                    start_pos,
                    start_normal,
                    hit_pos,
                    hit_vel,
                    hit_normal,
                    **params,
                    recovery_s=recovery_s,
                )
                choose = cost < best_cost
                best_cost = torch.where(choose, cost, best_cost)
                if best is None:
                    best = {key: value.clone() for key, value in params.items()}
                else:
                    for key in best:
                        best[key] = torch.where(choose, params[key], best[key])
    best["cost"] = best_cost
    return best
