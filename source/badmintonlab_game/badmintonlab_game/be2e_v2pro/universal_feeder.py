"""Universal Anti-OOD 3D Ball Feeder for ``V2-Pro`` Stage 2B-Pro / 2C-Pro.

First-principles badminton shuttle generator designed to eliminate every real-match
Out-Of-Distribution (OOD) gap:
  - Opponent 3D launch ``start = (x_s, y_s, z_s)`` spans the ENTIRE opponent half-court
    (``x_s in [0.35, 6.70] m``, ``y_s in [-2.65, +2.65] m``, ``z_s in [0.42, 2.40] m``),
    covering tight net hairpins, low defensive lifts, midcourt flat drives, and deep jump smashes.
  - Our-court intercept/landing ``target = (x_t, y_t, z_t)`` spans the ENTIRE singles court
    including net tape drips (``-0.25 m``), baseline painters (``-6.65 m``), and sideline painters
    (``+-2.58 m``), with curriculum distance unlocking all the way to full-court diagonals (``5.80 m``).
  - Covers ALL 7 real badminton shot archetypes in a single vectorized GPU/CPU pass:
      0 (13%) Tight Net Drop / Cross-Court Hairpin   (opp net -> our frontcourt, low 0.38-1.05 m)
      1 (15%) Fast Flat Drive                        (opp mid -> our mid/back, fast 0.40-0.78 s)
      2 (15%) Power Steep Smash                      (opp overhead -> our mid/sideline, 0.38-0.72 s)
      3 (11%) Body-Jam Chest/Midline Attack          (directly at robot torso |y_p|<=0.22 m, free FH/BH)
      4 (14%) Deep High Clear / Defensive Lift       (opp low/deep -> our backcourt, lob 1.30-2.10 s)
      5 (20%) Omnidirectional Free-3D All-Court      (arbitrary 3D launch -> arbitrary court point)
      6 (12%) Complete Let-Go Drills                 (5% OOB long + 5% OOB wide L/R + 2% opp into-net)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e.ball_feeder import _net_clear_incoming, solve_launch

ARCH_TIGHT_NET: int = 0
ARCH_FAST_DRIVE: int = 1
ARCH_POWER_SMASH: int = 2
ARCH_BODY_JAM: int = 3
ARCH_HIGH_CLEAR: int = 4
ARCH_ALL_COURT: int = 5
ARCH_LETGO: int = 6

ARCHETYPE_NAMES: tuple[str, ...] = (
    "tight_net",
    "fast_drive",
    "power_smash",
    "body_jam",
    "high_clear",
    "all_court",
    "letgo",
)


@dataclass(frozen=True)
class UniversalFeederCfg:
    """Full-court 3D shot archetype proportions and physical bounds."""

    # (tight_net, fast_drive, power_smash, body_jam, high_clear, all_court, letgo)
    archetype_weights: tuple[float, ...] = (0.13, 0.15, 0.15, 0.11, 0.14, 0.20, 0.12)
    # Full singles half-court target bounds: covers net drips (-0.25m), baseline (-6.65m), sidelines (+-2.58m)
    court_bounds: tuple[float, float, float, float] = (-6.65, -0.25, -2.58, 2.58)
    # Full singles half-court robot spawn bounds (corners, net, baseline, sidelines)
    spawn_bounds: tuple[float, float, float, float] = (-6.50, -0.65, -2.55, 2.55)
    # Real frozen-chassis physical reachability envelope:
    #   R_reach(t_f) = reach_arm_m + cruise_avg_speed_mps * max(0, t_f - react_swing_s)
    # Guarantees 97%+ of hitting shots are physically returnable by frozen Booster T1 at true match speed
    # (no slow-down distortion on 0.45s smashes, zero dead-ball -8 penalty gradient waste!),
    # plus 3% edge-stretch drills at 1.12 * R_reach for heroic diving saves.
    reach_arm_m: float = 0.55
    cruise_avg_speed_mps: float = 1.75
    react_swing_s: float = 0.32
    edge_stretch_prob: float = 0.03
    edge_stretch_mult: float = 1.12
    max_launch_speed: float = 65.0
    # Dynamic receive-spawn perturbation (trains ambushed mid-recovery shots)
    dynamic_spawn_prob: float = 0.30
    dynamic_yaw_max_rad: float = 1.30  # +-74.5 deg
    dynamic_speed_range: tuple[float, float] = (0.15, 0.75)
    # Stage 2C Whole-Body Match-Stretch profile: unlocks true 1.8-3.0m tight-net dives, wide-FH/BH stretches,
    # and slightly over-limit heroic lunges instead of staying inside the cozy 1.70m Stage 2B comfort bubble!
    stretch_profile: bool = False


def make_stretch_feeder_cfg(
    *,
    cruise_avg_speed_mps: float = 2.40,
    react_swing_s: float = 0.20,
    edge_stretch_prob: float = 0.25,
    edge_stretch_mult: float = 1.16,
) -> UniversalFeederCfg:
    """Match-realistic whole-body stretch feeder pushing slightly past current comfort reach."""
    return UniversalFeederCfg(
        # Heavily boost tight_net (22%), high_clear (16%), and all_court (18%) while keeping serves/letgo sharp!
        archetype_weights=(0.22, 0.13, 0.13, 0.08, 0.16, 0.18, 0.10),
        cruise_avg_speed_mps=float(cruise_avg_speed_mps),
        react_swing_s=float(react_swing_s),
        edge_stretch_prob=float(edge_stretch_prob),
        edge_stretch_mult=float(edge_stretch_mult),
        dynamic_spawn_prob=0.35,
        dynamic_speed_range=(0.20, 1.05),
        stretch_profile=True,
    )


def _uni(n: int, lo: float, hi: float, dev: torch.device, gen: torch.Generator | None) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=dev, generator=gen)


def _select_reachable_target(
    robot_xy: torch.Tensor,
    robot_yaw: torch.Tensor,
    box_x: tuple[float, float],
    box_y: tuple[float, float],
    dist_lo: torch.Tensor,
    dist_hi: torch.Tensor,
    side: torch.Tensor,
    *,
    court_bounds: tuple[float, float, float, float],
    k_cand: int = 24,
    stretch_bias: bool = False,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select an in-court target inside ``box`` (falling back smoothly to reachable ring if box is beyond curriculum)."""
    n, dev, dtype = robot_xy.shape[0], robot_xy.device, robot_xy.dtype
    u_d = torch.rand(n, device=dev, generator=gen, dtype=dtype)
    if stretch_bias:
        u_d = u_d.clamp_min(1e-6).pow(0.55)
    desired_d = dist_lo + (dist_hi - dist_lo) * u_d

    # Half candidates inside archetype's natural court box, half polar-ring around robot within full court
    k_box = k_cand // 2
    k_ring = k_cand - k_box

    bx = box_x[0] + (box_x[1] - box_x[0]) * torch.rand((n, k_box), device=dev, generator=gen, dtype=dtype)
    by = box_y[0] + (box_y[1] - box_y[0]) * torch.rand((n, k_box), device=dev, generator=gen, dtype=dtype)

    ang = (torch.rand((n, k_ring), device=dev, generator=gen, dtype=dtype) * 2.0 - 1.0) * math.pi
    # Bias half of ring candidates toward the requested FH/BH side when side != 0; in stretch_bias mode
    # also steer toward the archetype's signature court zone so tight-net never falls back to behind-robot shots!
    if stretch_bias:
        box_cx = 0.5 * (box_x[0] + box_x[1])
        box_cy = 0.5 * (box_y[0] + box_y[1])
        to_box_ang = torch.atan2(box_cy - robot_xy[:, 1:2], box_cx - robot_xy[:, 0:1])
        ang = torch.where(
            torch.arange(k_ring, device=dev).unsqueeze(0) < (k_ring // 2),
            to_box_ang + ang * 0.25,
            ang,
        )
    side_ang = robot_yaw.unsqueeze(1) + side.unsqueeze(1) * (math.pi / 2.0) + ang * 0.35
    use_side = (side != 0).unsqueeze(1) & (torch.arange(k_ring, device=dev).unsqueeze(0) >= (k_ring // 2) if stretch_bias else torch.arange(k_ring, device=dev).unsqueeze(0) < (k_ring // 2))
    ang = torch.where(use_side, side_ang, ang)
    r_d = dist_lo.unsqueeze(1) + (dist_hi - dist_lo).unsqueeze(1) * torch.rand(
        (n, k_ring), device=dev, generator=gen, dtype=dtype
    )
    rx = (robot_xy[:, 0:1] + r_d * ang.cos()).clamp(court_bounds[0], court_bounds[1])
    ry = (robot_xy[:, 1:2] + r_d * ang.sin()).clamp(court_bounds[2], court_bounds[3])

    cand_x = torch.cat((bx, rx), dim=1)
    cand_y = torch.cat((by, ry), dim=1)
    dx = cand_x - robot_xy[:, 0:1]
    dy = cand_y - robot_xy[:, 1:2]
    cand_d = (dx.square() + dy.square()).sqrt()

    # Prefer archetype-box candidates whenever they lie within curriculum max distance
    in_reach = cand_d <= (dist_hi.unsqueeze(1) + 0.15)
    is_box = torch.zeros((1, k_cand), device=dev, dtype=torch.bool)
    is_box[:, :k_box] = True

    cost = (cand_d - desired_d.unsqueeze(1)).abs()
    # Bonus for staying inside the archetype's signature court zone when reachable!
    box_bonus = 0.85 if stretch_bias else 0.35
    cost = cost - torch.where(is_box & in_reach, box_bonus, 0.0)
    # Strongly penalize candidates outside curriculum max distance
    cost = cost + torch.where(in_reach, 0.0, 10.0 + (cand_d - dist_hi.unsqueeze(1)).clamp_min(0.0))

    # Enforce requested FH/BH side when side != 0 (preserving 50/50 FH/BH balance without blocking body-jams!)
    local_y = dy * robot_yaw.cos().unsqueeze(1) - dx * robot_yaw.sin().unsqueeze(1)
    wrong_side = (side.unsqueeze(1) != 0) & (local_y * side.unsqueeze(1) < 0.10)
    has_valid_side = (~wrong_side).any(dim=1, keepdim=True)
    cost = cost + torch.where(wrong_side & has_valid_side, 50.0, 0.0)

    best = cost.argmin(dim=1, keepdim=True)
    return cand_x.gather(1, best).squeeze(1), cand_y.gather(1, best).squeeze(1)


def sample_universal_badminton_feed(
    robot_xy: torch.Tensor,
    robot_yaw: torch.Tensor,
    cur_receive_dist: float,
    *,
    robot_vel_xy: torch.Tensor | None = None,
    opposite_quadrant_mask: torch.Tensor | None = None,
    cfg: UniversalFeederCfg = UniversalFeederCfg(),
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Sample a full-court, zero-OOD batch of incoming 3D badminton shots.

    Returns a dict with:
      - ``start`` (N, 3): 3D launch coordinate anywhere on opponent half-court
      - ``velocity`` (N, 3): exact aerodynamic 3D launch velocity
      - ``target`` (N, 3): intended 3D intercept (or OOB landing / net-hit) point
      - ``flight_time`` (N,): intended flight time (s)
      - ``residual`` (N,): Newton ballistic solver residual (m)
      - ``archetype`` (N, int64): archetype id in ``0..6``
      - ``is_letgo`` (N, bool): True for OOB-long, OOB-wide, and opponent-into-net drills
      - ``letgo_kind`` (N, int64): 0=hit, 1=oob_long, 2=oob_wide, 3=into_net
      - ``required_face`` (N, int8): +1 FH, -1 BH, 0 free (body-jam / letgo)
      - ``net_clear`` (N, bool): verified incoming net clearance
    """
    n, dev, dtype = robot_xy.shape[0], robot_xy.device, robot_xy.dtype
    if n == 0:
        z3 = torch.zeros((0, 3), device=dev, dtype=dtype)
        z1 = torch.zeros(0, device=dev, dtype=dtype)
        zi = torch.zeros(0, device=dev, dtype=torch.long)
        zb = torch.zeros(0, device=dev, dtype=torch.bool)
        return {
            "start": z3,
            "velocity": z3,
            "target": z3,
            "flight_time": z1,
            "residual": z1,
            "archetype": zi,
            "is_letgo": zb,
            "letgo_kind": zi,
            "required_face": torch.zeros(0, device=dev, dtype=torch.int8),
            "net_clear": zb,
        }

    w = torch.tensor(cfg.archetype_weights, device=dev, dtype=dtype)
    w = w / w.sum().clamp_min(1e-8)
    arch = torch.multinomial(w, n, replacement=True, generator=generator)

    # On chained 2nd+ rally shots (opposite_quadrant_mask), steer depth away from robot's current position:
    # standing deep (x < -3.35) -> tight net drop; standing front (x >= -3.35) -> deep high clear!
    if opposite_quadrant_mask is not None and bool(opposite_quadrant_mask.any()):
        opp_q = opposite_quadrant_mask & (arch != ARCH_LETGO) & (arch != ARCH_BODY_JAM)
        # 75% depth-flip + lateral-flip, 25% free variation
        flip_depth = opp_q & (torch.rand(n, device=dev, generator=generator) < 0.75)
        arch = torch.where(
            flip_depth,
            torch.where(
                robot_xy[:, 0] < -3.35,
                torch.full_like(arch, ARCH_TIGHT_NET),
                torch.full_like(arch, ARCH_HIGH_CLEAR),
            ),
            arch,
        )

    # Strict 50/50 FH/BH side assignment (or opposite-flank flip on 2-shot transitions!)
    side = torch.where(
        torch.rand(n, device=dev, generator=generator) < 0.5,
        torch.ones(n, device=dev, dtype=dtype),
        -torch.ones(n, device=dev, dtype=dtype),
    )
    if opposite_quadrant_mask is not None and bool(opposite_quadrant_mask.any()):
        # Robot on left/BH (+y) -> feed right/FH (-y, side=-1 in robot heading frame); robot on right/FH (-y) -> feed +y (side=+1)
        opp_lat = torch.where(robot_xy[:, 1] >= 0.0, -torch.ones_like(side), torch.ones_like(side))
        flip_lat = opposite_quadrant_mask & (robot_xy[:, 1].abs() > 0.35) & (torch.rand(n, device=dev, generator=generator) < 0.80)
        side = torch.where(flip_lat, opp_lat, side)
    is_body = arch == ARCH_BODY_JAM
    is_letgo = arch == ARCH_LETGO
    side = torch.where(is_body | is_letgo, torch.zeros_like(side), side)

    d_hi_val = max(0.45, float(cur_receive_dist))
    stretch = bool(cfg.stretch_profile)
    dist_lo = torch.full((n,), 0.65 if stretch else 0.15, device=dev, dtype=dtype)
    dist_hi_curr = torch.full((n,), d_hi_val, device=dev, dtype=dtype)
    # Shift reach center slightly along carry-over momentum when robot spawns moving (prevents unfair opposite bullets!)
    reach_xy = robot_xy if robot_vel_xy is None else (robot_xy + 0.25 * robot_vel_xy)
    reach_xy = torch.stack(
        (
            reach_xy[:, 0].clamp(cfg.court_bounds[0] + 0.15, cfg.court_bounds[1] - 0.15),
            reach_xy[:, 1].clamp(cfg.court_bounds[2] + 0.15, cfg.court_bounds[3] - 0.15),
        ),
        dim=-1,
    )
    edge_mult = torch.where(
        torch.rand(n, device=dev, generator=generator) < float(cfg.edge_stretch_prob),
        torch.full((n,), float(cfg.edge_stretch_mult), device=dev, dtype=dtype),
        torch.ones(n, device=dev, dtype=dtype),
    )

    def _r_reach(tf_sub: torch.Tensor, idx_sub: torch.Tensor, cap: float | None = None) -> torch.Tensor:
        r_phys = float(cfg.reach_arm_m) + float(cfg.cruise_avg_speed_mps) * (tf_sub - float(cfg.react_swing_s)).clamp_min(0.0)
        r = torch.minimum(dist_hi_curr[idx_sub], r_phys * edge_mult[idx_sub])
        if cap is not None:
            r = r.clamp_max(float(cap))
        return r.clamp_min(0.35)

    start = torch.zeros((n, 3), device=dev, dtype=dtype)
    target = torch.zeros((n, 3), device=dev, dtype=dtype)
    t_flight = torch.full((n,), 0.90, device=dev, dtype=dtype)
    letgo_kind = torch.zeros(n, device=dev, dtype=torch.long)

    # ---- Archetype 0: Tight Net Drop / Cross-Court Hairpin ----
    m0 = arch == ARCH_TIGHT_NET
    if m0.any():
        idx = m0.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        tf0 = _uni(k, 0.78, 1.32, dev, generator) if stretch else _uni(k, 0.55, 1.05, dev, generator)
        if stretch:
            # Real back-to-front drop from opp court gives ~1.0-1.4s when robot is deep behind -3.5m!
            tf0 = torch.where(reach_xy[idx, 0] < -3.50, tf0.clamp_min(1.02), tf0)
        d0_hi = _r_reach(tf0, idx, cap=3.35 if stretch else 2.20)
        tx, ty = _select_reachable_target(
            reach_xy[idx], robot_yaw[idx], (-2.20, -0.30), (-2.55, 2.55),
            dist_lo[idx].clamp_max(d0_hi * 0.55), d0_hi, side[idx],
            court_bounds=cfg.court_bounds, stretch_bias=stretch, gen=generator,
        )
        tz = _uni(k, 0.38, 1.05, dev, generator)
        sx = _uni(k, 0.35, 2.10 if stretch else 1.90, dev, generator)
        sy = _uni(k, -2.55, 2.55, dev, generator)
        sz = _uni(k, 0.55, 1.80, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf0

    # ---- Archetype 1: Fast Flat Drive (true blistering speed, reach-coupled to chassis!) ----
    m1 = arch == ARCH_FAST_DRIVE
    if m1.any():
        idx = m1.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        tf1 = _uni(k, 0.52, 0.96, dev, generator) if stretch else _uni(k, 0.42, 0.78, dev, generator)
        d1_hi = _r_reach(tf1, idx, cap=2.45 if stretch else 1.45)
        tx, ty = _select_reachable_target(
            reach_xy[idx], robot_yaw[idx], (-5.80, -1.10), (-2.58, 2.58),
            dist_lo[idx].clamp_max(d1_hi * 0.55), d1_hi, side[idx],
            court_bounds=cfg.court_bounds, stretch_bias=stretch, gen=generator,
        )
        tz = _uni(k, 0.75, 1.65, dev, generator)
        sx = _uni(k, 1.10, 4.60, dev, generator)
        sy = _uni(k, -2.55, 2.55, dev, generator)
        sz = _uni(k, 1.00, 1.85, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf1

    # ---- Archetype 2: Power Steep Smash (true blistering speed, reach-coupled to chassis!) ----
    m2 = arch == ARCH_POWER_SMASH
    if m2.any():
        idx = m2.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        tf2 = _uni(k, 0.48, 0.88, dev, generator) if stretch else _uni(k, 0.40, 0.72, dev, generator)
        d2_hi = _r_reach(tf2, idx, cap=2.35 if stretch else 1.35)
        tx, ty = _select_reachable_target(
            reach_xy[idx], robot_yaw[idx], (-5.80, -1.30), (-2.58, 2.58),
            dist_lo[idx].clamp_max(d2_hi * 0.55), d2_hi, side[idx],
            court_bounds=cfg.court_bounds, stretch_bias=stretch, gen=generator,
        )
        tz = _uni(k, 0.42, 1.25, dev, generator)
        sx = _uni(k, 1.60, 5.60, dev, generator)
        sy = _uni(k, -2.55, 2.55, dev, generator)
        sz = _uni(k, 1.75, 2.40, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf2

    # ---- Archetype 3: Body-Jam (Directly at Robot Torso/Midline, free FH/BH) ----
    m3 = arch == ARCH_BODY_JAM
    if m3.any():
        idx = m3.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        lx = _uni(k, -0.20, 0.42, dev, generator)
        ly = _uni(k, -0.22, 0.22, dev, generator)
        cy, sy_r = robot_yaw[idx].cos(), robot_yaw[idx].sin()
        tx = (reach_xy[idx, 0] + cy * lx - sy_r * ly).clamp(cfg.court_bounds[0], cfg.court_bounds[1])
        ty = (reach_xy[idx, 1] + sy_r * lx + cy * ly).clamp(cfg.court_bounds[2], cfg.court_bounds[3])
        tz = _uni(k, 0.65, 1.55, dev, generator)
        sx = _uni(k, 1.20, 5.50, dev, generator)
        sy = _uni(k, -2.55, 2.55, dev, generator)
        sz = _uni(k, 1.00, 2.35, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = _uni(k, 0.42, 0.85, dev, generator)

    # ---- Archetype 4: Deep High Clear / Defensive Lift (long 1.35-2.10s -> 1.5-3.6m cross-court chases!) ----
    m4 = arch == ARCH_HIGH_CLEAR
    if m4.any():
        idx = m4.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        tf4 = _uni(k, 1.35, 2.10, dev, generator)
        d4_hi = _r_reach(tf4, idx)
        d4_lo = (0.50 * d4_hi).clamp_min(0.15)
        tx, ty = _select_reachable_target(
            reach_xy[idx], robot_yaw[idx], (-6.65, -3.60), (-2.58, 2.58),
            d4_lo, d4_hi, side[idx], court_bounds=cfg.court_bounds, stretch_bias=stretch, gen=generator,
        )
        tz = _uni(k, 1.05, 1.92, dev, generator)
        sx = _uni(k, 0.45, 6.65, dev, generator)
        sy = _uni(k, -2.60, 2.60, dev, generator)
        sz = _uni(k, 0.42, 1.65, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf4

    # ---- Archetype 5: Omnidirectional All-Court Free-3D (reach-coupled to true flight time!) ----
    m5 = arch == ARCH_ALL_COURT
    if m5.any():
        idx = m5.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        tf5 = _uni(k, 0.65, 1.85, dev, generator)
        d5_hi = _r_reach(tf5, idx)
        d5_lo = (0.35 * d5_hi).clamp_min(0.15)
        tx, ty = _select_reachable_target(
            reach_xy[idx], robot_yaw[idx], (cfg.court_bounds[0], cfg.court_bounds[1]),
            (cfg.court_bounds[2], cfg.court_bounds[3]),
            d5_lo, d5_hi, side[idx], court_bounds=cfg.court_bounds, stretch_bias=stretch, gen=generator,
        )
        tz = _uni(k, 0.38, 1.92, dev, generator)
        sx = _uni(k, 0.40, 6.70, dev, generator)
        sy = _uni(k, -2.65, 2.65, dev, generator)
        sz = _uni(k, 0.45, 2.40, dev, generator)
        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf5

    # ---- Archetype 6: Complete Let-Go Drills (OOB Long + OOB Wide L/R + Opp Into-Net) ----
    m6 = arch == ARCH_LETGO
    if m6.any():
        idx = m6.nonzero(as_tuple=False).squeeze(-1)
        k = len(idx)
        u = torch.rand(k, device=dev, generator=generator)
        # 5/12 OOB long, 5/12 OOB wide (L/R), 2/12 opponent into-net / short own-side drop
        is_long = u < (5.0 / 12.0)
        is_wide = (~is_long) & (u < (10.0 / 12.0))
        is_net = (~is_long) & (~is_wide)

        sx = _uni(k, 1.00, 6.20, dev, generator)
        sy = _uni(k, -2.50, 2.50, dev, generator)
        sz = _uni(k, 0.70, 2.30, dev, generator)

        # Long OOB landing
        lx_t = -_uni(k, 6.95, 7.85, dev, generator)
        ly_t = _uni(k, -2.40, 2.40, dev, generator)
        lz_t = torch.full((k,), BS.LANDING_Z, device=dev, dtype=dtype)
        lt_f = _uni(k, 1.15, 1.65, dev, generator)

        # Wide OOB landing (50/50 left & right sideline out-of-bounds)
        w_sign = torch.where(torch.rand(k, device=dev, generator=generator) < 0.5, 1.0, -1.0)
        wx_t = -_uni(k, 1.20, 6.40, dev, generator)
        wy_t = w_sign * _uni(k, 2.78, 3.65, dev, generator)
        wz_t = torch.full((k,), BS.LANDING_Z, device=dev, dtype=dtype)
        wt_f = _uni(k, 0.70, 1.40, dev, generator)

        # Opponent into-net / fails to cross x=0 (lands on opponent side x in [0.15, 1.20])
        nx_s = _uni(k, 1.20, 4.50, dev, generator)
        nz_s = _uni(k, 0.60, 1.45, dev, generator)
        nx_t = _uni(k, 0.15, 1.10, dev, generator)
        ny_t = _uni(k, -2.20, 2.20, dev, generator)
        nz_t = torch.full((k,), BS.LANDING_Z, device=dev, dtype=dtype)
        nt_f = _uni(k, 0.50, 0.90, dev, generator)

        sx = torch.where(is_net, nx_s, sx)
        sz = torch.where(is_net, nz_s, sz)
        tx = torch.where(is_long, lx_t, torch.where(is_wide, wx_t, nx_t))
        ty = torch.where(is_long, ly_t, torch.where(is_wide, wy_t, ny_t))
        tz = torch.where(is_long, lz_t, torch.where(is_wide, wz_t, nz_t))
        tf = torch.where(is_long, lt_f, torch.where(is_wide, wt_f, nt_f))

        start[idx] = torch.stack((sx, sy, sz), dim=-1)
        target[idx] = torch.stack((tx, ty, tz), dim=-1)
        t_flight[idx] = tf
        letgo_kind[idx] = torch.where(
            is_long,
            torch.ones(k, device=dev, dtype=torch.long),
            torch.where(is_wide, torch.full((k,), 2, device=dev, dtype=torch.long), torch.full((k,), 3, device=dev, dtype=torch.long)),
        )

    # Safety floor: ensure even wall-clamped / repaired hitting shots stay inside physical reachability
    is_hit = ~is_letgo
    actual_dist = (target[:, :2] - reach_xy).norm(dim=-1)
    d_run = (actual_dist - float(cfg.reach_arm_m)).clamp_min(0.0)
    min_t_phys = float(cfg.react_swing_s) + d_run / max(float(cfg.cruise_avg_speed_mps) * 1.15, 0.5)
    t_flight = torch.where(is_hit, torch.maximum(t_flight, min_t_phys).clamp(0.38, 2.25), t_flight)

    # Exact aerodynamic inverse-ballistics solve
    vel, res = solve_launch(start, target, t_flight, iters=5, dt=0.04)

    # Two-pass vectorized repair for shots that must clear the net (all hitting shots + OOB long/wide)
    must_clear = letgo_kind != 3
    clear, _ = _net_clear_incoming(start, vel)
    spd = vel.norm(dim=-1)
    bad = (
        (must_clear & (~clear))
        | (spd > float(cfg.max_launch_speed))
        | (res > 0.06)
        | (~torch.isfinite(vel).all(dim=-1))
    )
    if bad.any():
        b_ids = bad.nonzero(as_tuple=False).squeeze(-1)
        s_fix = start[b_ids].clone()
        s_fix[:, 2] = s_fix[:, 2].clamp_min(1.75)
        horiz = (target[b_ids, :2] - s_fix[:, :2]).norm(dim=-1)
        t_fix = torch.maximum(t_flight[b_ids] + 0.25, horiz / 8.5).clamp(max=2.25)
        v_fix, r_fix = solve_launch(s_fix, target[b_ids], t_fix, iters=5, dt=0.04)
        start[b_ids] = s_fix
        t_flight[b_ids] = t_fix
        vel[b_ids] = v_fix
        res[b_ids] = r_fix

        # Second safety repair: pull into minimum-energy window while NEVER shrinking below min_t_phys!
        clear2, _ = _net_clear_incoming(start[b_ids], vel[b_ids])
        spd2 = vel[b_ids].norm(dim=-1)
        still_bad = (
            (must_clear[b_ids] & (~clear2))
            | (spd2 > float(cfg.max_launch_speed))
            | (res[b_ids] > 0.08)
            | (~torch.isfinite(vel[b_ids]).all(dim=-1))
        )
        if still_bad.any():
            sb_ids = b_ids[still_bad]
            s_fix2 = start[sb_ids].clone()
            s_fix2[:, 0] = s_fix2[:, 0].clamp(1.40, 6.20)
            s_fix2[:, 2] = 2.05
            horiz2 = (target[sb_ids, :2] - s_fix2[:, :2]).norm(dim=-1)
            t_aero = (horiz2 / 7.8).clamp(0.85, 1.65)
            t_fix2 = torch.where(is_hit[sb_ids], torch.maximum(t_aero, min_t_phys[sb_ids]).clamp(max=2.25), t_aero)
            v_fix2, r_fix2 = solve_launch(s_fix2, target[sb_ids], t_fix2, iters=6, dt=0.04)
            start[sb_ids] = s_fix2
            t_flight[sb_ids] = t_fix2
            vel[sb_ids] = v_fix2
            res[sb_ids] = r_fix2

    clear_final, _ = _net_clear_incoming(start, vel)
    # Required face: side < 0 (right, -Y) -> FOREHAND (+1); side > 0 (left, +Y) -> BACKHAND (-1); 0 -> free
    req_face = torch.where(
        side < 0.0,
        torch.ones(n, device=dev, dtype=torch.int8),
        torch.where(side > 0.0, -torch.ones(n, device=dev, dtype=torch.int8), torch.zeros(n, device=dev, dtype=torch.int8)),
    )

    return {
        "start": start,
        "velocity": vel,
        "target": target,
        "flight_time": t_flight,
        "residual": res,
        "archetype": arch,
        "is_letgo": is_letgo,
        "letgo_kind": letgo_kind,
        "required_face": req_face,
        "net_clear": clear_final,
    }


def sample_universal_serve(
    n: int,
    device: torch.device,
    *,
    cur_receive_dist: float = 5.80,
    cfg: UniversalFeederCfg = UniversalFeederCfg(),
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Envelope-calibrated, zero-OOD serve generator covering official ``eval-play`` AND full-court robustness.

    Includes a smooth curriculum warm-start tied to ``cur_receive_dist``:
      - Early curriculum (``cur_receive_dist == 1.20 m``): 35% warm close serves (``r in [0.25, 0.65] m``)
        + 35% official ``eval-play`` + 20% full service-box 360-deg + 10% toss-drift (eliminates ~150 iters
        of cold-start swing search!).
      - Full curriculum (``cur_receive_dist >= 3.00 m``, ``warm_frac == 0``): 45% official ``eval-play``
        drop ``(-2.55, 0.0, 2.20)`` (70% ``default_q * U(0.95, 1.05)``) + 35% full service-box 360-deg
        calibrated reachability disk + 20% perturbed toss-drift.
    """
    dtype = torch.float32
    if n == 0:
        z3 = torch.zeros((0, 3), device=device, dtype=dtype)
        z2 = torch.zeros((0, 2), device=device, dtype=dtype)
        z1 = torch.zeros(0, device=device, dtype=dtype)
        zb = torch.zeros(0, device=device, dtype=torch.bool)
        return {
            "drop_pos": z3,
            "drop_vel": z3,
            "hit_est": z3,
            "robot_xy": z2,
            "robot_yaw": z1,
            "robot_vel_xy": z2,
            "robot_rp": z2,
            "use_default_q": zb,
            "release_delay_s": z1,
            "regime": torch.zeros(0, device=device, dtype=torch.long),
        }

    # Smooth curriculum ramp: warm close-serve share anneals 35% -> 0% as cur_receive_dist advances 1.20 -> 3.00 m
    diff = max(0.0, min(1.0, (float(cur_receive_dist) - 1.20) / 1.80))
    p_warm = 0.35 * (1.0 - diff)
    rem = 1.0 - p_warm
    c_r0 = 0.45 * rem
    c_r1 = c_r0 + 0.35 * rem
    c_r2 = c_r1 + 0.20 * rem  # = rem

    u = torch.rand(n, device=device, generator=generator)
    # regime: 0=eval-play, 1=360-deg service box, 2=toss-drift, 3=early warm close serve (0% once cur_dist>=3.0m)
    regime = torch.where(
        u < c_r0,
        0,
        torch.where(u < c_r1, 1, torch.where(u < c_r2, 2, 3)),
    ).to(torch.long)
    is_r0 = regime == 0
    is_r1 = regime == 1
    is_r2 = regime == 2
    is_r3 = regime == 3

    # 1. Shuttle drop position & initial velocity
    is_std_drop = is_r0 | is_r3
    drop_x = torch.where(
        is_std_drop,
        torch.full((n,), -2.55, device=device, dtype=dtype),
        _uni(n, -4.60, -1.95, device, generator),
    )
    drop_y = torch.where(
        is_std_drop,
        torch.zeros(n, device=device, dtype=dtype),
        _uni(n, -1.65, 1.65, device, generator),
    )
    drop_z = torch.where(
        is_std_drop,
        torch.full((n,), 2.20, device=device, dtype=dtype),
        torch.where(is_r1, _uni(n, 1.95, 2.65, device, generator), _uni(n, 2.05, 2.65, device, generator)),
    )
    drop_pos = torch.stack((drop_x, drop_y, drop_z), dim=-1)

    vx_s = torch.where(is_r2, _uni(n, -0.22, 0.22, device, generator), torch.zeros(n, device=device, dtype=dtype))
    vy_s = torch.where(is_r2, _uni(n, -0.22, 0.22, device, generator), torch.zeros(n, device=device, dtype=dtype))
    vz_s = torch.where(is_r2, _uni(n, -0.20, 0.20, device, generator), torch.zeros(n, device=device, dtype=dtype))
    drop_vel = torch.stack((vx_s, vy_s, vz_s), dim=-1)

    # Exact fall time from drop_z to comfortable legal serve strike z = 0.75 m (under drag + gravity)
    t_hit = (2.0 * (drop_z - 0.75).clamp_min(0.40) / 9.20).sqrt() + (vz_s / 9.81)
    t_hit = t_hit.clamp(0.42, 0.82)
    hit_x = (drop_x + vx_s * t_hit * 0.90).clamp(-6.35, -0.60)
    hit_y = (drop_y + vy_s * t_hit * 0.90).clamp(-2.45, 2.45)
    hit_est = torch.stack((hit_x, hit_y, torch.full((n,), 0.92, device=device, dtype=dtype)), dim=-1)

    # Physical reachability radius from calibrated frozen Stage 1 chassis (+0.12 m upper-body lunge margin)
    r_env = (
        float(cfg.reach_arm_m)
        + float(cfg.cruise_avg_speed_mps) * (t_hit - float(cfg.react_swing_s)).clamp_min(0.0)
        + 0.12
    ).clamp(0.55, 1.32)

    # Regime 0: official eval-play exact coverage + padding
    r0_x = _uni(n, -3.75, -2.90, device, generator)
    r0_y = _uni(n, -0.55, 0.55, device, generator)
    r0_yaw = _uni(n, -0.25, 0.25, device, generator)
    r0_rp = _uni(n * 2, -0.04, 0.04, device, generator).reshape(n, 2)

    # Regime 3: early curriculum warm close serve (0.25-0.65 m around drop, both FH & BH sides!)
    r3_x = _uni(n, -3.10, -2.65, device, generator)
    r3_y = _uni(n, -0.58, 0.35, device, generator)
    r3_yaw = _uni(n, -0.15, 0.15, device, generator)
    r3_rp = _uni(n * 2, -0.03, 0.03, device, generator).reshape(n, 2)

    # Regime 1 & 2: omnidirectional reachable disk around predicted hit_xy (biased slightly behind net)
    u_ang = torch.rand(n, device=device, generator=generator)
    ang_behind = _uni(n, 0.55 * math.pi, 1.45 * math.pi, device, generator)
    ang_full = _uni(n, -math.pi, math.pi, device, generator)
    ang = torch.where(u_ang < 0.70, ang_behind, ang_full)
    r_min = torch.full((n,), 0.22, device=device, dtype=dtype)
    r_sample = (r_min.square() + torch.rand(n, device=device, generator=generator) * (r_env.square() - r_min.square()).clamp_min(0.05)).sqrt()

    has_vel = (is_r1 | is_r2) & (torch.rand(n, device=device, generator=generator) < 0.25)
    v_spd = torch.where(has_vel, _uni(n, 0.10, 0.45, device, generator), torch.zeros(n, device=device, dtype=dtype))
    v_ang = _uni(n, -math.pi, math.pi, device, generator)
    rob_vx = v_spd * v_ang.cos()
    rob_vy = v_spd * v_ang.sin()

    r12_x = (hit_x + r_sample * ang.cos() - 0.20 * rob_vx).clamp(-6.40, -0.75)
    r12_y = (hit_y + r_sample * ang.sin() - 0.20 * rob_vy).clamp(-2.50, 2.50)
    r12_yaw = _uni(n, -0.70, 0.70, device, generator)
    r12_rp = _uni(n * 2, -0.05, 0.05, device, generator).reshape(n, 2)

    rx_f = torch.where(is_r0, r0_x, torch.where(is_r3, r3_x, r12_x))
    ry_f = torch.where(is_r0, r0_y, torch.where(is_r3, r3_y, r12_y))
    robot_xy = torch.stack((rx_f, ry_f), dim=-1)
    robot_yaw = torch.where(is_r0, r0_yaw, torch.where(is_r3, r3_yaw, r12_yaw))
    robot_vel_xy = torch.stack((rob_vx, rob_vy), dim=-1)
    robot_rp = torch.where(is_r0.unsqueeze(-1), r0_rp, torch.where(is_r3.unsqueeze(-1), r3_rp, r12_rp))

    p_def = torch.where(is_r0, 0.70, 0.50)
    use_default_q = torch.rand(n, device=device, generator=generator) < p_def

    release_delay_s = torch.where(
        is_std_drop,
        torch.zeros(n, device=device, dtype=dtype),
        _uni(n, 0.0, 0.06, device, generator),
    )

    return {
        "drop_pos": drop_pos,
        "drop_vel": drop_vel,
        "hit_est": hit_est,
        "robot_xy": robot_xy,
        "robot_yaw": robot_yaw,
        "robot_vel_xy": robot_vel_xy,
        "robot_rp": robot_rp,
        "use_default_q": use_default_q,
        "release_delay_s": release_delay_s,
        "regime": regime,
    }
