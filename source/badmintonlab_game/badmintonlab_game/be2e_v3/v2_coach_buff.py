"""Training-only 4-layer "Super-V2" adaptive weakness-targeting sparring coach.

This module is **strictly training-only** and is NEVER imported by ``e2e_gru_policy.py``,
``export_v3.py``, or ``be2e_v3/__init__.py`` so the exported ``policy.pt`` stays a 100% pure
single-GRU graph. It is also pure PyTorch (zero Isaac Sim imports) so every layer — capped
smooth kinematic assist, exact vectorized inverse-RK4 post-contact aiming, the 3x5 weakness
heatmap with ``SaveabilityCritic`` regret targeting, and the auto-difficulty governor — can be
unit-tested offline without starting the simulator.

Layers
------
1. **Gentle movement buff**: :func:`compute_lead_target_xy` (target lead) and
   :func:`compute_coach_kinematic_assist` (bounded smooth horizontal velocity nudge, never a
   position teleport) keep the coach reaching balls at a human-pro speed cap.
2. **Post-contact exact aiming**: :func:`solve_ballistic_launch_vel` bisects the exact
   aerodynamic RK4 ODE so the shuttle launched on the true contact frame lands within
   centimetres of the requested target while clearing the net tape.
3. **Weakness targeting**: :class:`WeaknessTargetingCoach` maintains a 3x5 learner-side miss
   heatmap and scores *exact* candidate trajectories with the online
   ``ThreeHeadSaveabilityCritic`` so only reachable high-regret zones are selected, with a
   uniform exploration floor.
4. **Auto-difficulty governor**: ``coach_level`` in ``[0, 1]`` tracks the learner's win rate
   versus the coach and holds it inside the optimal challenge band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e_v3.saveability_critic import (
    ThreeHeadSaveabilityCritic,
    extract_saveability_features_batch,
)

try:  # pragma: no cover - exercised implicitly by the CUDA fast path
    from badmintonlab_game.be2e import ball_triton as _BT

    _HAS_TRITON: bool = bool(_BT.HAS_TRITON)
except Exception:  # pragma: no cover
    _HAS_TRITON = False


# 3x5 learner-side court grid in the LEARNER canonical frame (learner owns ``x < 0``).
# ``cell = depth_idx * 5 + lat_idx`` with ``depth_idx`` 0=front, 1=mid, 2=back.
DEPTH_BOUNDS: tuple[tuple[float, float], ...] = ((-2.40, -1.20), (-4.40, -2.40), (-6.20, -4.40))
LAT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-2.44, -1.55),
    (-1.55, -0.55),
    (-0.55, 0.55),
    (0.55, 1.55),
    (1.55, 2.44),
)
NUM_DEPTH = len(DEPTH_BOUNDS)
NUM_LAT = len(LAT_BOUNDS)
NUM_CELLS = NUM_DEPTH * NUM_LAT
# 6 coarse learner stance states (2 depth x 3 lateral) in learner canonical frame (x < 0):
# depth 0 = front (x > -3.10), depth 1 = back (x <= -3.10);
# lat 0 = forehand (y < -0.65), lat 1 = center (|y| <= 0.65), lat 2 = backhand (y > 0.65).
NUM_LEARNER_STATES = 6
_LEARNER_DEPTH_SPLIT_X = -3.10
_LEARNER_LAT_SPLIT_Y = 0.65


def learner_pos_to_state(xy_learner_canon: torch.Tensor) -> torch.Tensor:
    """Map ``[N, 2+]`` learner-canonical pelvis coordinates to ``[N]`` state ids in ``0..5``."""
    if xy_learner_canon.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=xy_learner_canon.device)
    xy = xy_learner_canon.float()
    depth_s = (xy[:, 0] <= _LEARNER_DEPTH_SPLIT_X).long()
    lat_s = torch.where(
        xy[:, 1] < -_LEARNER_LAT_SPLIT_Y,
        torch.zeros_like(depth_s),
        torch.where(xy[:, 1] > _LEARNER_LAT_SPLIT_Y, torch.full_like(depth_s, 2), torch.ones_like(depth_s)),
    )
    return depth_s * 3 + lat_s


def _apply_ema_updates(
    ema_flat: torch.Tensor,
    count_flat: torch.Tensor,
    idx_cpu: torch.Tensor,
    fails_cpu: torch.Tensor,
    decay: float,
) -> None:
    """Apply exact per-sample EMA recurrence ``e <- decay * e + (1 - decay) * fail`` in closed form."""
    n = int(idx_cpu.numel())
    if n == 0:
        return
    order = torch.argsort(idx_cpu, stable=True)
    i_sorted = idx_cpu[order]
    f_sorted = fails_cpu[order]
    same = torch.ones(n, dtype=torch.bool)
    same[1:] = i_sorted[1:] != i_sorted[:-1]
    starts = same.nonzero(as_tuple=False).squeeze(-1)
    grp = torch.cumsum(same.long(), dim=0) - 1
    n_groups = int(starts.numel())
    counts = torch.bincount(grp, minlength=n_groups)
    n_c = counts[grp]
    rank = torch.arange(n) - starts[grp]
    weights = decay ** (n_c - 1 - rank).to(torch.float32)
    sum_wf = torch.zeros(n_groups, dtype=torch.float32).scatter_add_(0, grp, weights * f_sorted)
    uniq_ids = i_sorted[starts]
    e0 = ema_flat[uniq_ids]
    ema_flat[uniq_ids] = (decay ** counts.to(torch.float32)) * e0 + (1.0 - decay) * sum_wf
    count_flat[uniq_ids] += counts

# Split points in ascending order so ``torch.bucketize`` returns the lateral band index
# directly and the *reversed* depth index.
_DEPTH_SPLITS = torch.tensor([-4.40, -2.40], dtype=torch.float32)
_LAT_SPLITS = torch.tensor([-1.55, -0.55, 0.55, 1.55], dtype=torch.float32)

# Rough flight-time estimates (s) per depth row, used only by the reachability pre-filter.
_T_EST_BY_DEPTH: tuple[float, ...] = (0.55, 0.85, 1.15)

_DEG2RAD = math.pi / 180.0


@dataclass
class CoachBuffConfig:
    """Configuration for the 4-layer Super-V2 coach."""

    init_level: float = 0.50  # Initial difficulty level in [0.0, 1.0]
    min_level: float = 0.0
    max_level: float = 1.0
    target_win_lo: float = 0.32  # Decrease level if ema_win_coach < target_win_lo
    target_win_hi: float = 0.58  # Increase level if ema_win_coach > target_win_hi
    level_step: float = 0.04  # Step size per iter when adjusting coach_level
    min_rallies_for_update: int = 8

    # Layer 1: Gentle Movement & Anti-Stumble Buff
    target_lead_min_dist: float = 0.55
    target_lead_gain: float = 0.45
    target_lead_max_m: float = 0.45
    v_cap_min: float = 1.95  # Horizontal speed cap at level=0.0 (m/s)
    v_cap_max: float = 2.55  # Horizontal speed cap at level=1.0 (m/s)
    assist_min_dist: float = 0.35  # No boost within 0.35 m of target
    assist_beta: float = 0.20  # First-order lerp rate per 50 Hz step
    assist_max_dv: float = 0.12  # Max speed increment per 20 ms step (6 m/s^2)
    assist_min_height: float = 0.52  # Must be upright (h_rel > 0.52 m)
    assist_max_tilt: float = 0.70  # Must be stable (tilt < 0.70 rad)
    anti_stumble_tilt: float = 0.65  # Mild ang-vel damping above this tilt
    anti_stumble_damping: float = 0.85

    # Layer 2: Post-Contact Exact Inverse-RK4 Ballistic Aiming
    aim_alpha: float = 1.0  # Blend between raw hit vel and aimed vel [0, 1]
    aim_jitter_m: float = 0.15  # Uniform +-jitter on target XY to prevent pixel memorization
    min_net_clearance_m: float = 0.12  # Minimum clearance over net top at x=0
    low_hit_max_speed: float = 20.0  # Speed cap when hit height z0 < 1.2 m (m/s)
    high_hit_max_speed: float = 26.0  # Speed cap when hit height z0 >= 1.2 m (m/s)
    serve_max_speed: float = 18.0  # Legal serve cap
    min_hit_z_for_aim: float = 0.25  # Below this z0, do not override raw physics

    # Layer 3: 3x5 Weakness Heatmap + Anti-Positioning + Regret Targeting
    margin_max_m: float = 0.45  # Sideline/baseline inset at level=0.0
    margin_min_m: float = 0.15  # Sideline/baseline inset at level=1.0
    v_req_cap_min: float = 1.80  # Max required learner speed at level=0.0 (m/s)
    v_req_cap_max: float = 2.50  # Max required learner speed at level=1.0 (m/s)
    anti_pos_prob: float = 0.30  # Base fraction of shots biasing away from learner at level=0.0
    anti_pos_prob_max: float = 0.65  # Upper anti-pos fraction at level=1.0 (0 when anti_pos_prob <= 0)
    min_p_feas: float = 0.20  # Regret feasibility floor when SaveabilityCritic is warm
    regret_gamma: float = 1.5  # Exponent on (1 - p_pi)
    miss_ema_boost: float = 2.0  # Multiplier on cell_miss_ema
    explore_eps: float = 0.15  # Uniform exploration floor across all 15 cells
    miss_ema_decay: float = 0.95

    # Exact candidate trajectories solved per coach hit (batched into one solver call).
    num_candidates: int = 4
    # Probability of choosing a random valid candidate instead of the highest-regret one.
    explore_pick_prob: float = 0.15
    # Chance of converting an eligible mid/front candidate into a flat overhead smash (ramps to max).
    smash_prob: float = 0.35
    smash_prob_max: float = 0.55
    # Wrong-foot bonus weight rewarding shots directed behind the learner's horizontal velocity.
    wrong_foot_weight: float = 0.45
    # Opening serve mix: fraction of deep flick serves vs tight short serves (both strictly legal).
    flick_serve_prob: float = 0.45
    # Integration settings for the inverse-RK4 solver.
    solve_dt: float = 0.01
    solve_max_steps: int = 260
    solve_bisect_iters: int = 10

    # Natural post-contact polish bounds (0.0 disables the bound for legacy/unbounded tests).
    max_aim_angle_deg: float = 0.0  # Max 3D launch deflection from raw physics (e.g. 14.0 deg)
    max_aim_speed_rel: float = 0.0  # Max relative launch speed change vs raw (e.g. 0.22)
    min_raw_forward_vx: float = 0.5  # Raw hit must travel forward toward opponent half when bounded
    # Hierarchical conditional weakness memory decays (6 learner states x 15 target cells).
    court_cond_decay: float = 0.85
    global_cond_decay: float = 0.96


def compute_lead_target_xy(
    pelvis_xy: torch.Tensor,
    target_xy: torch.Tensor,
    should_hit: torch.Tensor,
    *,
    lead_mask: torch.Tensor | None = None,
    anchor_t: torch.Tensor | None = None,
    min_dist: float = 0.55,
    gain: float = 0.45,
    max_lead: float = 0.45,
    taper_end_s: float = 0.12,
    taper_span_s: float = 0.35,
) -> torch.Tensor:
    """Extend the movement target away from the pelvis so the coach starts chasing earlier.

    Operates in the coach canonical frame (own half ``x < 0``). Rows where ``should_hit`` (and
    ``lead_mask`` when supplied) is False are returned **bit-identical** to ``target_xy`` so
    ordinary V2 opponent slots are never perturbed. When ``anchor_t`` (seconds to intercept) is
    provided, the lead tapers smoothly to zero near contact so the coach settles onto the exact
    strike point without overshooting.
    """
    delta = target_xy - pelvis_xy
    dist = delta.norm(dim=-1)
    extra = ((dist - min_dist) * gain).clamp(0.0, max_lead)
    if anchor_t is not None:
        t_scale = ((anchor_t.to(dtype=extra.dtype) - float(taper_end_s)) / max(float(taper_span_s), 1e-4)).clamp(
            0.0, 1.0
        )
        extra = extra * t_scale
    led = target_xy + extra.unsqueeze(-1) * delta / dist.clamp_min(1e-6).unsqueeze(-1)
    led = led.clone()
    led[:, 0] = led[:, 0].clamp(-6.45, -0.55)
    led[:, 1] = led[:, 1].clamp(-2.50, 2.50)
    active = should_hit.bool()
    if lead_mask is not None:
        active = active & lead_mask.bool()
    return torch.where(active.unsqueeze(-1), led, target_xy)


@torch.no_grad()
def compute_tactical_home_xy(
    last_target_xy_coach: torch.Tensor,
    ball_pos_coach: torch.Tensor,
    should_hit: torch.Tensor,
    *,
    default_home_xy: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute textbook badminton tactical base recovery ``home_xy`` in the coach canonical frame.

    Shades forward after tight front drops (cutting off net replies), deeper after rear clears
    (buying time against smashes), and ~24% laterally toward the straight-line reply side.
    Rows where ``mask`` is False return ``default_home_xy`` bit-identically.
    """
    ref_xy = last_target_xy_coach.float().clone()
    ref_xy[:, 0] = ref_xy[:, 0].clamp(0.80, 6.20)
    ref_xy[:, 1] = ref_xy[:, 1].clamp(-2.30, 2.30)

    # While shuttle is travelling on the opponent side, blend with its live court projection so
    # base recovery adapts even if raw contact drifted slightly from the planned target.
    ball_opp = (~should_hit.bool()) & (ball_pos_coach[:, 0] > 0.35)
    ball_ref = torch.stack(
        (ball_pos_coach[:, 0].clamp(0.80, 6.20), ball_pos_coach[:, 1].clamp(-2.30, 2.30)),
        dim=-1,
    )
    eff_ref = torch.where(ball_opp.unsqueeze(-1), 0.5 * ref_xy + 0.5 * ball_ref, ref_xy)

    hx = (-2.35 - 0.25 * eff_ref[:, 0]).clamp(-3.95, -2.55)
    hy = (0.24 * eff_ref[:, 1]).clamp(-0.65, 0.65)
    tactical = torch.stack((hx, hy), dim=-1)
    if default_home_xy is not None and mask is not None:
        return torch.where(mask.bool().unsqueeze(-1), tactical.to(dtype=default_home_xy.dtype), default_home_xy)
    return tactical


@torch.no_grad()
def select_adaptive_intercept_anchor(
    preds_4h: dict[float, dict[str, torch.Tensor]],
    pelvis_xy: torch.Tensor,
    land_xy: torch.Tensor,
    t_land: torch.Tensor,
    *,
    v_reach: float = 2.35,
    reach_margin_m: float = 0.55,
    reaction_s: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the highest physically reachable intercept among ``(0.75, 1.05, 1.40, 1.65)`` m.

    Takes early overhead attacks (``1.40/1.65 m``) when the coach is already close, and drops
    to the ``0.75 m`` low-rescue anchor when stretched wide so far-corner shots remain saveable.
    """
    anc = land_xy.clone()
    at = t_land.clone()
    heights_asc = (0.75, 1.05, 1.40, 1.65)
    # 1. Fallback: lowest valid airborne height (0.75 m preferred) when nothing fits the speed budget.
    for h in reversed(heights_asc):
        if h not in preds_4h:
            continue
        ph = preds_4h[h]
        vh = ph["reached_target"]
        anc = torch.where(vh.unsqueeze(-1), ph["p_imp"][:, :2], anc)
        at = torch.where(vh, ph["t_imp"], at)

    # 2. Upgrade pass: take the HIGHEST valid height reachable within the coach's speed budget.
    v_r = float(v_reach)
    margin = float(reach_margin_m)
    react = float(reaction_s)
    for h in heights_asc:
        if h not in preds_4h:
            continue
        ph = preds_4h[h]
        p_xy = ph["p_imp"][:, :2]
        t_h = ph["t_imp"]
        dist = (p_xy - pelvis_xy).norm(dim=-1)
        budget = v_r * (t_h - react).clamp_min(0.05) + margin
        ok = ph["reached_target"] & (dist <= budget)
        anc = torch.where(ok.unsqueeze(-1), p_xy, anc)
        at = torch.where(ok, t_h, at)
    return anc, at


@torch.no_grad()
def compute_coach_kinematic_assist(
    root_pos_local: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    target_xy_canon: torch.Tensor,
    coach_side: torch.Tensor,
    active_mask: torch.Tensor,
    coach_level: float,
    cfg: CoachBuffConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded, smooth horizontal velocity assist toward the coach's movement target.

    Only velocities are produced (never a position), the per-step speed increment is capped by
    ``cfg.assist_max_dv``, the total horizontal speed on boosted rows is capped by the
    level-dependent ``v_cap``, and vertical velocity is always preserved.

    Returns:
        ``(new_vel_6d [K, 6], modified_mask [K])`` — write the 6-D velocity only on rows where
        ``modified_mask`` is True so untouched rows keep their exact physical state.
    """
    sgn = torch.where(coach_side == 0, 1.0, -1.0).unsqueeze(-1).to(dtype=root_pos_local.dtype)
    tgt_local = target_xy_canon.to(dtype=root_pos_local.dtype) * sgn

    h_rel = root_pos_local[:, 2]
    tilt = torch.acos((-projected_gravity_b[:, 2]).clamp(-1.0, 1.0))

    delta = tgt_local - root_pos_local[:, :2]
    dist = delta.norm(dim=-1)
    level = min(1.0, max(0.0, float(coach_level)))
    v_cap = cfg.v_cap_min + (cfg.v_cap_max - cfg.v_cap_min) * level

    can_boost = active_mask.bool() & (h_rel > cfg.assist_min_height) & (tilt < cfg.assist_max_tilt)
    can_boost = can_boost & (dist > cfg.assist_min_dist)

    u = delta / dist.clamp_min(1e-6).unsqueeze(-1)
    v_des_mag = (1.5 * dist).clamp(max=v_cap)
    v_des_xy = u * v_des_mag.unsqueeze(-1)

    v_cur_xy = root_lin_vel_w[:, :2]
    v_along = (v_cur_xy * u).sum(dim=-1)
    need_boost = can_boost & (v_along < v_des_mag)

    raw_dv = cfg.assist_beta * (v_des_xy - v_cur_xy)
    dv_norm = raw_dv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dv = raw_dv * (cfg.assist_max_dv / dv_norm).clamp(max=1.0)

    # Cap total horizontal speed against max(v_cap, cur_speed) so an already-fast turning robot
    # is never abruptly braked, and enforce ||new_v_xy - v_cur_xy|| <= assist_max_dv strictly.
    cur_speed = v_cur_xy.norm(dim=-1, keepdim=True)
    eff_cap = cur_speed.clamp(min=v_cap)
    cand_v_xy = v_cur_xy + dv
    cand_speed = cand_v_xy.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    recapped = cand_v_xy * (eff_cap / cand_speed).clamp(max=1.0)
    step_dv = recapped - v_cur_xy
    step_dv_norm = step_dv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    step_dv = step_dv * (cfg.assist_max_dv / step_dv_norm).clamp(max=1.0)
    new_v_xy = torch.where(need_boost.unsqueeze(-1), v_cur_xy + step_dv, v_cur_xy)

    new_lin_vel = torch.cat((new_v_xy, root_lin_vel_w[:, 2:3]), dim=-1)

    stumble = active_mask.bool() & (h_rel > 0.45) & (tilt > cfg.anti_stumble_tilt)
    damped_ang = torch.cat(
        (root_ang_vel_w[:, :2] * cfg.anti_stumble_damping, root_ang_vel_w[:, 2:3]),
        dim=-1,
    )
    new_ang_vel = torch.where(stumble.unsqueeze(-1), damped_ang, root_ang_vel_w)

    modified_mask = need_boost | stumble
    return torch.cat((new_lin_vel, new_ang_vel), dim=-1), modified_mask


@torch.jit.script
def _plane_sim_torch(
    p0: torch.Tensor,
    u_xy: torch.Tensor,
    elev_rad: torch.Tensor,
    v0: torch.Tensor,
    dt: float,
    max_steps: int,
    drag_over_m: float,
    grav_z: float,
    landing_z: float,
    net_center_h: float,
    net_edge_h: float,
    doubles_half_w: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimal exact-RK4 rollout of a launch confined to the vertical plane along ``u_xy``.

    Returns ``(r_land, landed, crossed_net, net_clearance)`` where ``r_land`` is the signed
    horizontal distance travelled along ``u_xy`` before touching ``landing_z``.
    """
    k = p0.shape[0]
    cos_e = torch.cos(elev_rad)
    sin_e = torch.sin(elev_rad)
    vx = v0 * cos_e * u_xy[:, 0]
    vy = v0 * cos_e * u_xy[:, 1]
    vz = v0 * sin_e
    px = p0[:, 0].clone()
    py = p0[:, 1].clone()
    pz = p0[:, 2].clone()

    landed = pz <= landing_z
    crossed = torch.zeros(k, dtype=torch.bool, device=p0.device)
    net_clear = torch.full((k,), -1.0, dtype=p0.dtype, device=p0.device)
    land_x = px.clone()
    land_y = py.clone()

    for i in range(max_steps):
        if i % 10 == 0 and bool(torch.all(landed)):
            break
        live = ~landed

        s1 = torch.sqrt(vx * vx + vy * vy + vz * vz)
        k1x = -drag_over_m * s1 * vx
        k1y = -drag_over_m * s1 * vy
        k1z = -drag_over_m * s1 * vz + grav_z

        v2x = vx + 0.5 * dt * k1x
        v2y = vy + 0.5 * dt * k1y
        v2z = vz + 0.5 * dt * k1z
        s2 = torch.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
        k2x = -drag_over_m * s2 * v2x
        k2y = -drag_over_m * s2 * v2y
        k2z = -drag_over_m * s2 * v2z + grav_z

        v3x = vx + 0.5 * dt * k2x
        v3y = vy + 0.5 * dt * k2y
        v3z = vz + 0.5 * dt * k2z
        s3 = torch.sqrt(v3x * v3x + v3y * v3y + v3z * v3z)
        k3x = -drag_over_m * s3 * v3x
        k3y = -drag_over_m * s3 * v3y
        k3z = -drag_over_m * s3 * v3z + grav_z

        v4x = vx + dt * k3x
        v4y = vy + dt * k3y
        v4z = vz + dt * k3z
        s4 = torch.sqrt(v4x * v4x + v4y * v4y + v4z * v4z)
        k4x = -drag_over_m * s4 * v4x
        k4y = -drag_over_m * s4 * v4y
        k4z = -drag_over_m * s4 * v4z + grav_z

        nvx = vx + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        nvy = vy + (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        nvz = vz + (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        npx = px + (dt / 6.0) * (vx + 2.0 * v2x + 2.0 * v3x + v4x)
        npy = py + (dt / 6.0) * (vy + 2.0 * v2y + 2.0 * v3y + v4y)
        npz = pz + (dt / 6.0) * (vz + 2.0 * v2z + 2.0 * v3z + v4z)

        cross = live & (~crossed) & (px <= 0.0) & (npx > 0.0)
        if bool(torch.any(cross)):
            dx = torch.clamp(npx - px, min=1e-9)
            f_n = torch.clamp((-px) / dx, 0.0, 1.0)
            y_c = py + f_n * (npy - py)
            z_c = pz + f_n * (npz - pz)
            net_h = net_center_h + (net_edge_h - net_center_h) * torch.clamp(torch.abs(y_c) / doubles_half_w, 0.0, 1.0)
            net_clear = torch.where(cross, z_c - net_h, net_clear)
            crossed = crossed | cross

        hit = live & (npz <= landing_z)
        if bool(torch.any(hit)):
            dz = torch.clamp(pz - npz, min=1e-9)
            f_g = torch.clamp((pz - landing_z) / dz, 0.0, 1.0)
            land_x = torch.where(hit, px + f_g * (npx - px), land_x)
            land_y = torch.where(hit, py + f_g * (npy - py), land_y)
            landed = landed | hit

        px = torch.where(live, npx, px)
        py = torch.where(live, npy, py)
        pz = torch.where(live, npz, pz)
        vx = torch.where(live, nvx, vx)
        vy = torch.where(live, nvy, vy)
        vz = torch.where(live, nvz, vz)

    land_x = torch.where(landed, land_x, px)
    land_y = torch.where(landed, land_y, py)
    r_land = (land_x - p0[:, 0]) * u_xy[:, 0] + (land_y - p0[:, 1]) * u_xy[:, 1]
    return r_land, landed, crossed, net_clear


@torch.no_grad()
def _sim_plane_range_and_net(
    p0: torch.Tensor,
    u_xy: torch.Tensor,
    elev_rad: torch.Tensor,
    v0: torch.Tensor,
    dt: float,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact RK4 flight of a launch confined to the vertical plane along ``u_xy``.

    Because quadratic drag ``-(DRAG_K/MASS)*||v||*v`` is collinear with ``v``, the trajectory
    never leaves that plane, so a single rollout yields the signed horizontal range, the exact
    net-tape clearance at ``x = 0``, and the landing flag. On CUDA the fused Triton kernel is
    used (bit-identical RK4 math); otherwise the TorchScript loop runs.
    """
    if p0.is_cuda and p0.dtype == torch.float32 and _HAS_TRITON:
        cos_e = torch.cos(elev_rad)
        sin_e = torch.sin(elev_rad)
        v_init = torch.stack((v0 * cos_e * u_xy[:, 0], v0 * cos_e * u_xy[:, 1], v0 * sin_e), dim=-1)
        pv = BS.preview_ball_trajectory_fast(p0, v_init, dt=dt, steps=max_steps)
        r_land = ((pv["land_p"][:, :2] - p0[:, :2]) * u_xy).sum(dim=-1)
        net_clear = pv["net_z_out"] - BS.net_height_at_y(pv["net_y_out"])
        return r_land, pv["landed"], pv["crossed_out"], net_clear
    return _plane_sim_torch(
        p0,
        u_xy,
        elev_rad,
        v0,
        float(dt),
        int(max_steps),
        float(BS.DRAG_OVER_M),
        float(BS.GRAVITY_Z),
        float(BS.LANDING_Z),
        float(BS.NET_CENTER_H),
        float(BS.NET_EDGE_H),
        float(BS.DOUBLES_HALF_W),
    )


@torch.no_grad()
def _bisect_launch_speed(
    p0: torch.Tensor,
    u_xy: torch.Tensor,
    r_target: torch.Tensor,
    elev_rad: torch.Tensor,
    v_hi: torch.Tensor,
    dt: float,
    max_steps: int,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bisect the launch speed so the exact RK4 landing range matches ``r_target``."""
    v_lo = torch.minimum(torch.full_like(r_target, 4.0), v_hi)
    for _ in range(int(iters)):
        v_mid = 0.5 * (v_lo + v_hi)
        r_mid, _, _, _ = _sim_plane_range_and_net(p0, u_xy, elev_rad, v_mid, dt, max_steps)
        below = r_mid < r_target
        v_lo = torch.where(below, v_mid, v_lo)
        v_hi = torch.where(below, v_hi, v_mid)
    v_best = 0.5 * (v_lo + v_hi)
    r_best, landed, crossed, net_clear = _sim_plane_range_and_net(p0, u_xy, elev_rad, v_best, dt, max_steps)
    return v_best, r_best, landed, crossed, net_clear


@torch.no_grad()
def solve_ballistic_launch_vel(
    p0_canon: torch.Tensor,
    target_xy_canon: torch.Tensor,
    elev_deg: torch.Tensor,
    *,
    max_speed: torch.Tensor,
    min_net_clearance: float = 0.12,
    dt: float = 0.01,
    max_steps: int = 260,
    bisect_iters: int = 10,
    max_elev_retries: int = 2,
    elev_retry_step_deg: float = 8.0,
    min_hit_z: float = 0.25,
    max_elev_deg: float = 58.0,
    range_tol_m: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized inverse-RK4 launch velocity for a requested landing point.

    Args:
        p0_canon: ``[K, 3]`` hit point in the hitter's canonical frame (``x0 < 0``).
        target_xy_canon: ``[K, 2]`` desired landing point in the hitter's canonical frame.
        elev_deg: ``[K]`` initial elevation angle in degrees.
        max_speed: ``[K]`` per-shot physical launch speed cap (m/s).
        min_hit_z: hits below this contact height are never overridden.

    Returns:
        ``(vel_canon [K, 3], valid [K] bool)``. Rows with ``valid == False`` must keep their
        raw physical launch velocity.
    """
    k = int(p0_canon.shape[0])
    dev = p0_canon.device
    if k == 0:
        return torch.zeros((0, 3), device=dev, dtype=torch.float32), torch.zeros(0, dtype=torch.bool, device=dev)

    p0 = p0_canon.float()
    dxy = target_xy_canon.float() - p0[:, :2]
    r_target = dxy.norm(dim=-1).clamp_min(1e-4)
    u_xy = dxy / r_target.unsqueeze(-1)

    speed_cap = max_speed.float().reshape(-1)
    if int(speed_cap.numel()) != k:
        raise ValueError(f"max_speed must have {k} entries, got {int(speed_cap.numel())}")

    elev_try = elev_deg.float().reshape(-1).clone()
    elev_used = elev_try.clone()
    v_best = torch.zeros(k, device=dev, dtype=torch.float32)
    valid = torch.zeros(k, dtype=torch.bool, device=dev)
    geom_ok = (p0[:, 2] >= float(min_hit_z)) & (p0[:, 0] < -0.05)

    for _attempt in range(int(max_elev_retries) + 1):
        pending = geom_ok & (~valid)
        if not bool(pending.any().item()):
            break
        ids = pending.nonzero(as_tuple=False).squeeze(-1)
        vb, rb, landed, crossed, net_clear = _bisect_launch_speed(
            p0[ids],
            u_xy[ids],
            r_target[ids],
            elev_try[ids] * _DEG2RAD,
            speed_cap[ids],
            float(dt),
            int(max_steps),
            int(bisect_iters),
        )
        ok = (
            landed
            & crossed
            & (net_clear >= float(min_net_clearance))
            & ((rb - r_target[ids]).abs() <= float(range_tol_m))
            & (vb <= speed_cap[ids] + 1e-4)
        )
        v_best[ids] = vb
        elev_used[ids] = elev_try[ids]
        valid[ids] = ok
        elev_try[ids] = (elev_try[ids] + float(elev_retry_step_deg)).clamp(max=float(max_elev_deg))

    elev_rad = elev_used * _DEG2RAD
    cos_e = torch.cos(elev_rad)
    sin_e = torch.sin(elev_rad)
    vel = torch.stack((v_best * cos_e * u_xy[:, 0], v_best * cos_e * u_xy[:, 1], v_best * sin_e), dim=-1)
    vel = torch.where(valid.unsqueeze(-1), vel, torch.zeros_like(vel))
    return vel, valid


def partition_5way_courts(
    num_courts: int,
    frac_self: float,
    frac_hist: float,
    frac_v2: float,
    frac_coach: float,
    frac_v1: float,
) -> tuple[int, int, int, int, int]:
    """Partition ``num_courts`` into ``(n_self, n_hist, n_v2, n_coach, n_v1)``.

    Uses the same largest-remainder rule as ``rewards.partition_opponent_courts`` (whose
    4-tuple signature is left untouched). With ``frac_coach == 0`` the result is exactly the
    4-way partition with ``n_coach == 0``.
    """
    fracs = (float(frac_self), float(frac_hist), float(frac_v2), float(frac_coach), float(frac_v1))
    if num_courts <= 0:
        raise ValueError("num_courts must be positive")
    if any(f < 0.0 for f in fracs):
        raise ValueError(f"Opponent fractions must be non-negative, got {fracs}")
    total = sum(fracs)
    if total <= 0.0:
        raise ValueError("At least one opponent fraction must be positive")
    norm = [f / total for f in fracs]
    exact = [p * num_courts for p in norm]
    counts = [int(x) for x in exact]
    remainder = num_courts - sum(counts)
    if remainder > 0:
        order = sorted(range(5), key=lambda i: (exact[i] - counts[i], norm[i]), reverse=True)
        for i in order[:remainder]:
            counts[i] += 1
    return counts[0], counts[1], counts[2], counts[3], counts[4]


class WeaknessTargetingCoach:
    """3x5 learner-side miss heatmap + ``SaveabilityCritic`` regret targeting + difficulty governor."""

    def __init__(
        self,
        cfg: CoachBuffConfig | None = None,
        device: torch.device | str = "cpu",
        *,
        num_courts: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else CoachBuffConfig()
        self.device = torch.device(device)
        self.num_courts = max(0, int(num_courts))
        self.coach_level = float(min(self.cfg.max_level, max(self.cfg.min_level, self.cfg.init_level)))
        self.ema_win_coach: float | None = None
        self.cell_miss_ema = torch.full((NUM_CELLS,), 0.30, dtype=torch.float32)
        self.cell_counts = torch.zeros((NUM_CELLS,), dtype=torch.long)
        self.cond_miss_ema = torch.full((NUM_LEARNER_STATES, NUM_CELLS), 0.30, dtype=torch.float32)
        self.cond_counts = torch.zeros((NUM_LEARNER_STATES, NUM_CELLS), dtype=torch.long)
        self.court_cond_miss_ema = torch.full(
            (self.num_courts, NUM_LEARNER_STATES, NUM_CELLS), 0.30, dtype=torch.float32
        )
        self.court_cond_counts = torch.zeros((self.num_courts, NUM_LEARNER_STATES, NUM_CELLS), dtype=torch.long)
        self._depth_splits = _DEPTH_SPLITS.to(self.device)
        self._lat_splits = _LAT_SPLITS.to(self.device)

        centers = torch.zeros((NUM_CELLS, 2), dtype=torch.float32)
        for d_idx in range(NUM_DEPTH):
            for l_idx in range(NUM_LAT):
                centers[d_idx * NUM_LAT + l_idx, 0] = 0.5 * (DEPTH_BOUNDS[d_idx][0] + DEPTH_BOUNDS[d_idx][1])
                centers[d_idx * NUM_LAT + l_idx, 1] = 0.5 * (LAT_BOUNDS[l_idx][0] + LAT_BOUNDS[l_idx][1])
        self._cell_centers_learner = centers.to(self.device)
        self._t_est = torch.tensor(
            [_T_EST_BY_DEPTH[d] for d in range(NUM_DEPTH) for _ in range(NUM_LAT)],
            dtype=torch.float32,
            device=self.device,
        )

    # ------------------------------------------------------------------ level-derived caps

    @property
    def margin_m(self) -> float:
        level = min(1.0, max(0.0, self.coach_level))
        return self.cfg.margin_max_m - (self.cfg.margin_max_m - self.cfg.margin_min_m) * level

    @property
    def v_cap(self) -> float:
        level = min(1.0, max(0.0, self.coach_level))
        return self.cfg.v_cap_min + (self.cfg.v_cap_max - self.cfg.v_cap_min) * level

    @property
    def v_req_cap(self) -> float:
        level = min(1.0, max(0.0, self.coach_level))
        return self.cfg.v_req_cap_min + (self.cfg.v_req_cap_max - self.cfg.v_req_cap_min) * level

    @property
    def effective_anti_pos_prob(self) -> float:
        if self.cfg.anti_pos_prob <= 0.0:
            return 0.0
        level = min(1.0, max(0.0, self.coach_level))
        hi = max(float(self.cfg.anti_pos_prob), float(self.cfg.anti_pos_prob_max))
        return float(self.cfg.anti_pos_prob) + (hi - float(self.cfg.anti_pos_prob)) * level

    @property
    def effective_smash_prob(self) -> float:
        if self.cfg.smash_prob <= 0.0:
            return 0.0
        level = min(1.0, max(0.0, self.coach_level))
        hi = max(float(self.cfg.smash_prob), float(self.cfg.smash_prob_max))
        return float(self.cfg.smash_prob) + (hi - float(self.cfg.smash_prob)) * level

    # ------------------------------------------------------------------ heatmap & governor

    def point_to_cell(self, xy_learner_canon: torch.Tensor) -> torch.Tensor:
        """Map ``[N, 2]`` learner-canonical landing points to ``[N]`` cell indices in ``0..14``."""
        if xy_learner_canon.numel() == 0:
            return torch.zeros(0, dtype=torch.long, device=xy_learner_canon.device)
        xy = xy_learner_canon.float()
        depth_splits = self._depth_splits.to(xy.device)
        lat_splits = self._lat_splits.to(xy.device)
        depth_idx = (NUM_DEPTH - 1) - torch.bucketize(xy[:, 0].contiguous(), depth_splits, right=False)
        lat_idx = torch.bucketize(xy[:, 1].contiguous(), lat_splits, right=False)
        depth_idx = depth_idx.clamp(0, NUM_DEPTH - 1)
        lat_idx = lat_idx.clamp(0, NUM_LAT - 1)
        return depth_idx * NUM_LAT + lat_idx

    def record_learner_outcomes(self, land_xy_learner_canon: torch.Tensor, learner_failed: torch.Tensor) -> None:
        """Fold resolved incoming-shot outcomes into the per-cell miss EMA.

        Applies the exact per-shot recurrence ``ema <- decay * ema + (1 - decay) * fail`` for
        every resolved shot, closed-form over each cell's contiguous run.
        """
        n = int(land_xy_learner_canon.shape[0])
        if n == 0:
            return
        fails = learner_failed.detach().cpu().float().reshape(-1)
        if int(fails.numel()) != n:
            raise ValueError(f"land_xy ({n}) and learner_failed ({int(fails.numel())}) must match")
        cells = self.point_to_cell(land_xy_learner_canon).detach().cpu()
        _apply_ema_updates(self.cell_miss_ema, self.cell_counts, cells, fails, float(self.cfg.miss_ema_decay))

    def record_conditional_outcomes(
        self,
        land_xy_learner_canon: torch.Tensor,
        learner_pos_learner_canon: torch.Tensor,
        learner_failed: torch.Tensor,
        *,
        court_slots: torch.Tensor | None = None,
    ) -> None:
        """Update global, state-conditioned ``[6, 15]``, and per-court ``[C, 6, 15]`` miss EMAs."""
        n = int(land_xy_learner_canon.shape[0])
        if n == 0:
            return
        self.record_learner_outcomes(land_xy_learner_canon, learner_failed)
        fails = learner_failed.detach().cpu().float().reshape(-1)
        cells = self.point_to_cell(land_xy_learner_canon).detach().cpu()
        states = learner_pos_to_state(learner_pos_learner_canon).detach().cpu()
        if int(states.numel()) != n:
            raise ValueError(f"land_xy ({n}) and learner_pos ({int(states.numel())}) must match")
        flat_sc = states * NUM_CELLS + cells
        _apply_ema_updates(
            self.cond_miss_ema.view(-1),
            self.cond_counts.view(-1),
            flat_sc,
            fails,
            float(self.cfg.global_cond_decay),
        )
        if court_slots is not None and self.num_courts > 0:
            slots = court_slots.detach().cpu().long().reshape(-1)
            if int(slots.numel()) != n:
                raise ValueError(f"land_xy ({n}) and court_slots ({int(slots.numel())}) must match")
            in_range = (slots >= 0) & (slots < self.num_courts)
            if bool(in_range.any().item()):
                flat_csc = slots[in_range] * (NUM_LEARNER_STATES * NUM_CELLS) + flat_sc[in_range]
                _apply_ema_updates(
                    self.court_cond_miss_ema.view(-1),
                    self.court_cond_counts.view(-1),
                    flat_csc,
                    fails[in_range],
                    float(self.cfg.court_cond_decay),
                )

    def effective_miss_ema(
        self,
        learner_pos_learner_canon: torch.Tensor,
        *,
        court_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[K, 15]`` shrunk miss EMA blending per-court -> global-state -> global-cell."""
        k = int(learner_pos_learner_canon.shape[0])
        dev = learner_pos_learner_canon.device
        if k == 0:
            return torch.zeros((0, NUM_CELLS), dtype=torch.float32, device=dev)
        prior_g = self.cell_miss_ema.to(dev).unsqueeze(0).expand(k, NUM_CELLS)
        states_cpu = learner_pos_to_state(learner_pos_learner_canon).detach().cpu()
        cond_ema = self.cond_miss_ema[states_cpu].to(dev)
        cond_n = self.cond_counts[states_cpu].float().to(dev)
        w_cond = cond_n / (cond_n + 4.0)
        eff = (1.0 - w_cond) * prior_g + w_cond * cond_ema
        if court_slots is not None and self.num_courts > 0:
            slots_cpu = court_slots.detach().cpu().long().reshape(-1)
            v_slot = (slots_cpu >= 0) & (slots_cpu < self.num_courts)
            if bool(v_slot.any().item()):
                safe_slots = slots_cpu.clamp(0, self.num_courts - 1)
                local_ema = self.court_cond_miss_ema[safe_slots, states_cpu].to(dev)
                local_n = self.court_cond_counts[safe_slots, states_cpu].float().to(dev)
                w_local = torch.where(
                    v_slot.to(dev).unsqueeze(-1),
                    local_n / (local_n + 2.0),
                    torch.zeros_like(local_n),
                )
                eff = (1.0 - w_local) * eff + w_local * local_ema
        return eff

    def update_difficulty(self, win_rate_coach: float, n_rallies: int) -> dict[str, float]:
        """Advance the difficulty governor and return the ``Coach/*`` metrics."""
        if int(n_rallies) >= int(self.cfg.min_rallies_for_update):
            win = float(win_rate_coach)
            if self.ema_win_coach is None:
                self.ema_win_coach = win
            else:
                self.ema_win_coach = 0.85 * self.ema_win_coach + 0.15 * win
            if self.ema_win_coach < self.cfg.target_win_lo:
                self.coach_level -= self.cfg.level_step
            elif self.ema_win_coach > self.cfg.target_win_hi:
                self.coach_level += self.cfg.level_step
            self.coach_level = min(self.cfg.max_level, max(self.cfg.min_level, self.coach_level))
        return {
            "Coach/level": float(self.coach_level),
            "Coach/ema_win": float(self.ema_win_coach if self.ema_win_coach is not None else 0.5),
            "Coach/v_cap": float(self.v_cap),
            "Coach/margin_m": float(self.margin_m),
            "Coach/v_req_cap": float(self.v_req_cap),
            "Coach/top_weak_cell": float(int(torch.argmax(self.cell_miss_ema).item())),
            "Coach/max_miss_ema": float(self.cell_miss_ema.max().item()),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "coach_level": float(self.coach_level),
            "ema_win_coach": None if self.ema_win_coach is None else float(self.ema_win_coach),
            "cell_miss_ema": self.cell_miss_ema.clone(),
            "cell_counts": self.cell_counts.clone(),
            "cond_miss_ema": self.cond_miss_ema.clone(),
            "cond_counts": self.cond_counts.clone(),
            "court_cond_miss_ema": self.court_cond_miss_ema.clone(),
            "court_cond_counts": self.court_cond_counts.clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "coach_level" in state:
            self.coach_level = float(min(self.cfg.max_level, max(self.cfg.min_level, float(state["coach_level"]))))
        ema = state.get("ema_win_coach", None)
        self.ema_win_coach = None if ema is None else float(ema)
        if "cell_miss_ema" in state:
            self.cell_miss_ema = state["cell_miss_ema"].detach().cpu().float().reshape(NUM_CELLS).clone()
        if "cell_counts" in state:
            self.cell_counts = state["cell_counts"].detach().cpu().long().reshape(NUM_CELLS).clone()
        if "cond_miss_ema" in state:
            self.cond_miss_ema = (
                state["cond_miss_ema"].detach().cpu().float().reshape(NUM_LEARNER_STATES, NUM_CELLS).clone()
            )
        if "cond_counts" in state:
            self.cond_counts = (
                state["cond_counts"].detach().cpu().long().reshape(NUM_LEARNER_STATES, NUM_CELLS).clone()
            )
        if "court_cond_miss_ema" in state and self.num_courts > 0:
            t_ema = state["court_cond_miss_ema"].detach().cpu().float()
            if tuple(t_ema.shape) == (self.num_courts, NUM_LEARNER_STATES, NUM_CELLS):
                self.court_cond_miss_ema = t_ema.clone()
        if "court_cond_counts" in state and self.num_courts > 0:
            t_cnt = state["court_cond_counts"].detach().cpu().long()
            if tuple(t_cnt.shape) == (self.num_courts, NUM_LEARNER_STATES, NUM_CELLS):
                self.court_cond_counts = t_cnt.clone()

    # ------------------------------------------------------------------ aiming

    def _clamp_learner_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Clamp learner-canonical landing targets inside the level-dependent safety margin."""
        margin = self.margin_m
        y_lim = float(BS.SINGLES_HALF_W) - margin
        x_far = -(float(BS.COURT_HALF_LEN) - margin)
        out = targets.clone()
        out[..., 1] = out[..., 1].clamp(-y_lim, y_lim)
        out[..., 0] = out[..., 0].clamp(x_far, -0.20)
        return out

    def _cell_sampling_weights(
        self,
        pelvis_xy_l: torch.Tensor,
        *,
        pelvis_vel_xy_l: torch.Tensor | None = None,
        court_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-shot cell weights ``[K, 15]``, base regret weights ``[K, 15]``, and centers."""
        k = int(pelvis_xy_l.shape[0])
        dev = pelvis_xy_l.device
        cfg = self.cfg
        centers = self._clamp_learner_targets(self._cell_centers_learner.to(dev))  # [15, 2]
        reach = (centers.unsqueeze(0) - pelvis_xy_l.unsqueeze(1)).norm(dim=-1)  # [K, 15]
        t_est = self._t_est.to(dev).unsqueeze(0).expand(k, NUM_CELLS)
        v_req = (reach - 0.85).clamp_min(0.0) / (t_est - 0.15).clamp_min(0.20)

        speed_ok = v_req <= self.v_req_cap
        closest3 = torch.topk(reach, k=min(3, NUM_CELLS), dim=-1, largest=False).indices
        speed_ok = speed_ok.scatter(1, closest3, torch.ones_like(closest3, dtype=torch.bool))

        miss_ema = self.effective_miss_ema(pelvis_xy_l, court_slots=court_slots)  # [K, 15]
        w_base = 1.0 + cfg.miss_ema_boost * miss_ema
        weights = w_base * speed_ok.float()

        anti_prob = self.effective_anti_pos_prob
        if anti_prob > 0.0:
            if pelvis_vel_xy_l is not None:
                pred_xy = pelvis_xy_l + 0.30 * pelvis_vel_xy_l
                pred_xy = torch.stack(
                    (pred_xy[:, 0].clamp(-6.50, -0.30), pred_xy[:, 1].clamp(-2.50, 2.50)),
                    dim=-1,
                )
                anti_reach = (centers.unsqueeze(0) - pred_xy.unsqueeze(1)).norm(dim=-1)
            else:
                anti_reach = reach
            anti_mask = (torch.rand(k, device=dev) < anti_prob).unsqueeze(-1)
            weights = torch.where(anti_mask, weights * (0.2 + anti_reach.clamp(0.0, 6.0)), weights)
        weights = (weights + cfg.explore_eps * w_base).clamp_min(1e-8)
        return weights, w_base, centers

    @torch.no_grad()
    def select_pre_contact_targets(
        self,
        learner_pelvis_pos_l: torch.Tensor,
        *,
        learner_pelvis_vel_l: torch.Tensor | None = None,
        court_slots: torch.Tensor | None = None,
        is_serve: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose V2-compatible pre-contact ``(target_xy_coach [K, 2], shot_arc [K], cells [K])``.

        Targets are expressed in the *coach* canonical frame (opponent half ``tx in [0.80, 6.20]``,
        ``ty in [-2.30, 2.30]``) and ``shot_arc in [-1.0, 1.0]`` matching ``be2e.tactical`` so V2's
        ``stage2b/2c`` prepares a physically natural swing toward the learner's current weakness.
        """
        k = int(learner_pelvis_pos_l.shape[0])
        dev = learner_pelvis_pos_l.device
        if k == 0:
            return (
                torch.zeros((0, 2), device=dev, dtype=torch.float32),
                torch.zeros(0, device=dev, dtype=torch.float32),
                torch.zeros(0, device=dev, dtype=torch.long),
            )
        cfg = self.cfg
        level = min(1.0, max(0.0, self.coach_level))
        pelvis_xy = learner_pelvis_pos_l.float()[:, :2]
        pelvis_v_xy = learner_pelvis_vel_l.float()[:, :2] if learner_pelvis_vel_l is not None else None
        weights, _w_base, centers = self._cell_sampling_weights(
            pelvis_xy, pelvis_vel_xy_l=pelvis_v_xy, court_slots=court_slots
        )
        chosen_cells = torch.multinomial(weights, num_samples=1, replacement=True).squeeze(-1)
        jitter = (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * cfg.aim_jitter_m
        tgt_l = self._clamp_learner_targets(centers[chosen_cells] + jitter)
        is_flick = torch.zeros(k, dtype=torch.bool, device=dev)
        if is_serve is not None:
            srv = is_serve.bool()
            is_flick = srv & (torch.rand(k, device=dev) < float(cfg.flick_serve_prob))
            is_short = srv & (~is_flick)
            flick_x = -4.30 - 1.05 * torch.rand(k, device=dev)  # [-5.35, -4.30]
            short_x = -2.20 - 0.65 * torch.rand(k, device=dev)  # [-2.85, -2.20]
            tgt_l[:, 0] = torch.where(is_flick, flick_x, torch.where(is_short, short_x, tgt_l[:, 0]))
            tgt_l[:, 1] = torch.where(
                is_flick,
                tgt_l[:, 1].clamp(-2.10, 2.10),
                torch.where(is_short, tgt_l[:, 1].clamp(-1.85, 1.85), tgt_l[:, 1]),
            )
        # Convert learner-canonical (x < 0) -> coach-canonical (x > 0) within V2 tactical contract.
        tgt_c = torch.stack((-tgt_l[:, 0], -tgt_l[:, 1]), dim=-1)
        tgt_c[:, 0] = tgt_c[:, 0].clamp(0.80, 6.20)
        tgt_c[:, 1] = tgt_c[:, 1].clamp(-2.30, 2.30)

        depth = chosen_cells // NUM_LAT
        u = torch.rand(k, device=dev)
        arc_front = -0.55 + 0.30 * u
        arc_mid = (-0.25 - 0.15 * level) + 0.40 * u
        arc_back = 0.45 + 0.45 * u
        shot_arc = torch.where(depth == 0, arc_front, torch.where(depth == 1, arc_mid, arc_back))
        if is_serve is not None:
            arc_short = -0.05 + 0.25 * u
            arc_flick = 0.55 + 0.30 * u
            shot_arc = torch.where(
                is_flick, arc_flick, torch.where(is_serve.bool(), arc_short, shot_arc)
            )
        shot_arc = shot_arc.clamp(-1.0, 1.0)
        return tgt_c, shot_arc, chosen_cells

    @torch.no_grad()
    def sample_aimed_velocities(
        self,
        p0_coach_canon: torch.Tensor,
        v_raw_coach_canon: torch.Tensor,
        learner_pelvis_pos_canon: torch.Tensor,
        learner_pelvis_vel_canon: torch.Tensor,
        learner_pelvis_quat_canon: torch.Tensor,
        learner_racket_pos_canon: torch.Tensor,
        is_opening_serve: torch.Tensor,
        saveability_critic: ThreeHeadSaveabilityCritic | None = None,
        *,
        use_regret: bool = True,
        court_slots: torch.Tensor | None = None,
        planned_target_xy_coach: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pick the coach's outgoing launch velocity on the exact contact frame.

        Hitter state is expressed in the *coach* canonical frame; defender state is expressed in
        the *learner* canonical frame (the two differ by the 180-deg side rotation).

        Returns:
            ``(v_final_coach_canon [K, 3], valid [K], chosen_cells [K])``.
        """
        k = int(p0_coach_canon.shape[0])
        dev = p0_coach_canon.device
        if k == 0:
            return (
                torch.zeros((0, 3), device=dev, dtype=torch.float32),
                torch.zeros(0, dtype=torch.bool, device=dev),
                torch.zeros(0, dtype=torch.long, device=dev),
            )

        cfg = self.cfg
        level = min(1.0, max(0.0, self.coach_level))
        m = max(1, int(cfg.num_candidates))
        p0_c = p0_coach_canon.float()
        v_raw_c = v_raw_coach_canon.float()
        pelvis_xy = learner_pelvis_pos_canon.float()[:, :2]
        pelvis_v_xy = learner_pelvis_vel_canon.float()[:, :2]
        weights, w_base, centers = self._cell_sampling_weights(
            pelvis_xy, pelvis_vel_xy_l=pelvis_v_xy, court_slots=court_slots
        )

        bounded = (float(cfg.max_aim_angle_deg) > 0.0) or (float(cfg.max_aim_speed_rel) > 0.0)
        raw_forward = (v_raw_c[:, 0] >= float(cfg.min_raw_forward_vx)) & (v_raw_c.norm(dim=-1) >= 1.0)
        sample_weights = weights
        raw_land_c: torch.Tensor | None = None
        raw_land_l: torch.Tensor | None = None
        if bounded:
            pv_raw = BS.preview_ball_trajectory_fast(p0_c, v_raw_c, dt=0.02, steps=125)
            raw_land_c = pv_raw["land_p"][:, :2]
            raw_land_l = self._clamp_learner_targets(torch.stack((-raw_land_c[:, 0], -raw_land_c[:, 1]), dim=-1))
            raw_land_l[:, 0] = raw_land_l[:, 0].clamp(max=-0.80)
            if float(cfg.max_aim_angle_deg) > 0.0:
                u_raw_xy = v_raw_c[:, :2] / v_raw_c[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cells_c = -centers.unsqueeze(0)  # [1, 15, 2]
                d_cell = cells_c - p0_c[:, :2].unsqueeze(1)  # [K, 15, 2]
                u_cell = d_cell / d_cell.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cos_az = (u_cell * u_raw_xy.unsqueeze(1)).sum(dim=-1)
                cone_lim = math.cos(min(85.0, float(cfg.max_aim_angle_deg) + 5.0) * _DEG2RAD)
                in_cone = (cos_az >= cone_lim) & raw_forward.unsqueeze(-1)
                has_cone = in_cone.any(dim=-1, keepdim=True)
                sample_weights = torch.where(has_cone, (weights * in_cone.float()).clamp_min(1e-8), weights)

        cand_cells = torch.multinomial(sample_weights, num_samples=m, replacement=True)  # [K, M]
        jitter = (torch.rand(k, m, 2, device=dev) * 2.0 - 1.0) * cfg.aim_jitter_m
        cand_targets_l = self._clamp_learner_targets(centers[cand_cells] + jitter)

        plan_ok = torch.zeros(k, dtype=torch.bool, device=dev)
        if planned_target_xy_coach is not None:
            plan_c = planned_target_xy_coach.float()
            plan_ok = torch.isfinite(plan_c).all(dim=-1) & (plan_c[:, 0] > 0.1)
            if bool(plan_ok.any().item()):
                plan_l = self._clamp_learner_targets(torch.stack((-plan_c[:, 0], -plan_c[:, 1]), dim=-1))
                plan_cells = self.point_to_cell(plan_l)
                cand_targets_l[:, 0] = torch.where(plan_ok.unsqueeze(-1), plan_l, cand_targets_l[:, 0])
                cand_cells[:, 0] = torch.where(plan_ok, plan_cells, cand_cells[:, 0])

        cone_slots_filled = 0
        if bounded and raw_land_c is not None and raw_land_l is not None:
            if m >= 2:
                raw_cells = self.point_to_cell(raw_land_l)
                cand_targets_l[:, m - 1] = torch.where(raw_forward.unsqueeze(-1), raw_land_l, cand_targets_l[:, m - 1])
                cand_cells[:, m - 1] = torch.where(raw_forward, raw_cells, cand_cells[:, m - 1])

            # Fill up to 4 structured in-cone tactical probes (deep pin, short cut, left cut, right cut)
            # so both V2-VR+ and Champion-VR+ thoroughly search the legal <=14 deg wrist-flick cone.
            cone_active = raw_forward & (~is_opening_serve.bool())
            n_probes = min(4, max(0, m - 2))
            if n_probes > 0 and bool(cone_active.any().item()):
                ray = raw_land_c - p0_c[:, :2]
                raw_r = ray.norm(dim=-1).clamp(2.5, 11.5)
                u_ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                u_perp = torch.stack((-u_ray[:, 1], u_ray[:, 0]), dim=-1)
                ang_probe = 0.72 * (float(cfg.max_aim_angle_deg) if float(cfg.max_aim_angle_deg) > 0.0 else 14.0)
                lat_step = (raw_r * math.tan(ang_probe * _DEG2RAD)).clamp(0.45, 2.10).unsqueeze(-1)
                dep_step = (0.28 * raw_r).clamp(0.80, 2.00).unsqueeze(-1)
                probes_c = (
                    raw_land_c + dep_step * u_ray,  # slot 1: deeper baseline pin
                    raw_land_c - dep_step * u_ray,  # slot 2: sharper drop/cut
                    raw_land_c + lat_step * u_perp,  # slot 3: left corner cut inside cone
                    raw_land_c - lat_step * u_perp,  # slot 4: right corner cut inside cone
                )
                for p_idx in range(n_probes):
                    slot_i = 1 + p_idx
                    p_l = self._clamp_learner_targets(
                        torch.stack((-probes_c[p_idx][:, 0], -probes_c[p_idx][:, 1]), dim=-1)
                    )
                    p_l[:, 0] = p_l[:, 0].clamp(max=-0.80)
                    p_cells = self.point_to_cell(p_l)
                    cand_targets_l[:, slot_i] = torch.where(cone_active.unsqueeze(-1), p_l, cand_targets_l[:, slot_i])
                    cand_cells[:, slot_i] = torch.where(cone_active, p_cells, cand_cells[:, slot_i])
                cone_slots_filled = n_probes

        serve = is_opening_serve.bool().unsqueeze(-1).expand(k, m)
        is_flick_serve = serve & (torch.rand(k, m, device=dev) < float(cfg.flick_serve_prob))
        is_short_serve = serve & (~is_flick_serve)
        flick_x = -4.30 - 1.05 * torch.rand(k, m, device=dev)  # [-5.35, -4.30]
        short_x = -2.20 - 0.65 * torch.rand(k, m, device=dev)  # [-2.85, -2.20]
        serve_x = torch.where(is_flick_serve, flick_x, short_x)
        serve_y = torch.where(
            is_flick_serve,
            cand_targets_l[..., 1].clamp(-2.10, 2.10),
            cand_targets_l[..., 1].clamp(-1.85, 1.85),
        )
        # Preserve slot m-1's near-raw serve depth inside the legal serve box when bounded aiming is active.
        if bounded and m >= 2:
            raw_srv_x = cand_targets_l[:, m - 1].clone()
            serve_x[:, m - 1] = torch.where(raw_forward, raw_srv_x[:, 0].clamp(-5.60, -2.20), serve_x[:, m - 1])
            serve_y[:, m - 1] = torch.where(raw_forward, raw_srv_x[:, 1].clamp(-2.10, 2.10), serve_y[:, m - 1])
        cand_targets_l[..., 0] = torch.where(serve, serve_x, cand_targets_l[..., 0])
        cand_targets_l[..., 1] = torch.where(serve, serve_y, cand_targets_l[..., 1])

        p0_rep = p0_c.unsqueeze(1).expand(k, m, 3).reshape(k * m, 3)
        z0 = p0_rep[:, 2]
        p0_x = p0_rep[:, 0]
        depth = cand_cells.reshape(-1) // NUM_LAT
        is_front = depth == 0
        is_mid = depth == 1
        serve_flat = serve.reshape(-1)
        flick_flat = is_flick_serve.reshape(-1)
        short_flat = is_short_serve.reshape(-1)

        front_lo = torch.where(z0 >= 1.6, torch.full_like(z0, 14.0), torch.full_like(z0, 16.0))
        front_hi = torch.where(z0 >= 1.6, torch.full_like(z0, 24.0), torch.full_like(z0, 26.0))
        flat_lo = 12.0 + (22.0 - 12.0) * (1.0 - level)
        flat_hi = 20.0 + (30.0 - 20.0) * (1.0 - level)
        mid_lo = torch.where(z0 >= 1.2, torch.full_like(z0, flat_lo), torch.full_like(z0, 22.0))
        mid_hi = torch.where(z0 >= 1.2, torch.full_like(z0, flat_hi), torch.full_like(z0, 30.0))
        back_lo = torch.full_like(z0, 28.0 - 2.0 * level)
        back_hi = torch.full_like(z0, 42.0 - 4.0 * level)

        elev_lo = torch.where(is_front, front_lo, torch.where(is_mid, mid_lo, back_lo))
        elev_hi = torch.where(is_front, front_hi, torch.where(is_mid, mid_hi, back_hi))
        elev_lo = torch.where(flick_flat, torch.full_like(z0, 34.0), torch.where(short_flat, torch.full_like(z0, 22.0), elev_lo))
        elev_hi = torch.where(flick_flat, torch.full_like(z0, 42.0), torch.where(short_flat, torch.full_like(z0, 28.0), elev_hi))

        smash_prob = self.effective_smash_prob
        smash_ok = (z0 >= 1.95) & (p0_x > -4.2) & (level >= 0.4) & (is_front | is_mid) & (~serve_flat)
        smash = smash_ok & (torch.rand(k * m, device=dev) < smash_prob)
        elev_lo = torch.where(smash, torch.zeros_like(z0), elev_lo)
        elev_hi = torch.where(smash, torch.full_like(z0, 10.0), elev_hi)
        elev = elev_lo + (elev_hi - elev_lo) * torch.rand(k * m, device=dev)

        if bounded:
            raw_xy_spd = v_raw_c[:, :2].norm(dim=-1).clamp_min(1e-4)
            raw_elev_deg = torch.atan2(v_raw_c[:, 2], raw_xy_spd) / _DEG2RAD
            raw_elev_clamped = torch.where(
                is_opening_serve.bool(),
                raw_elev_deg.clamp(22.0, 42.0),
                raw_elev_deg.clamp(4.0, 52.0),
            )
            elev_2d = elev.view(k, m).clone()
            if m >= 2:
                elev_2d[:, m - 1] = torch.where(raw_forward, raw_elev_clamped, elev_2d[:, m - 1])
            if bool(plan_ok.any().item()):
                elev_2d[:, 0] = torch.where(plan_ok & raw_forward, raw_elev_clamped, elev_2d[:, 0])
            if cone_slots_filled > 0:
                cone_active = raw_forward & (~is_opening_serve.bool())
                probe_elev_offsets = (4.0, -4.0, 0.0, 0.0)
                for p_idx in range(cone_slots_filled):
                    slot_i = 1 + p_idx
                    pe = (raw_elev_clamped + probe_elev_offsets[p_idx]).clamp(4.0, 52.0)
                    elev_2d[:, slot_i] = torch.where(cone_active, pe, elev_2d[:, slot_i])
            elev = elev_2d.reshape(k * m)

        max_speed = torch.where(
            z0 >= 1.2,
            torch.full_like(z0, cfg.high_hit_max_speed),
            torch.full_like(z0, cfg.low_hit_max_speed),
        )
        max_speed = torch.where(serve_flat, torch.full_like(z0, cfg.serve_max_speed), max_speed)

        # Learner-canonical target -> coach-canonical target (180-deg side rotation).
        targets_c = torch.stack((-cand_targets_l[..., 0], -cand_targets_l[..., 1]), dim=-1).reshape(k * m, 2)
        v_aim, valid = solve_ballistic_launch_vel(
            p0_rep,
            targets_c,
            elev,
            max_speed=max_speed,
            min_net_clearance=cfg.min_net_clearance_m,
            dt=cfg.solve_dt,
            max_steps=cfg.solve_max_steps,
            bisect_iters=cfg.solve_bisect_iters,
            min_hit_z=cfg.min_hit_z_for_aim,
        )

        if bounded:
            v_raw_rep = v_raw_c.unsqueeze(1).expand(k, m, 3).reshape(k * m, 3)
            raw_spd = v_raw_rep.norm(dim=-1)
            aim_spd = v_aim.norm(dim=-1)
            valid = valid & raw_forward.unsqueeze(1).expand(k, m).reshape(k * m)
            if float(cfg.max_aim_angle_deg) > 0.0:
                cos_ang = (v_aim * v_raw_rep).sum(dim=-1) / (aim_spd * raw_spd).clamp_min(1e-6)
                cos_lim = math.cos(float(cfg.max_aim_angle_deg) * _DEG2RAD)
                valid = valid & (cos_ang >= cos_lim)
            if float(cfg.max_aim_speed_rel) > 0.0:
                rel_spd = (aim_spd - raw_spd).abs() / raw_spd.clamp_min(1.0)
                valid = valid & (rel_spd <= float(cfg.max_aim_speed_rel))

        # Base regret weight per candidate = (1 + miss_boost * effective_miss_ema) * wrong_foot_bonus.
        scores = w_base.gather(1, cand_cells).reshape(k * m)
        if float(cfg.wrong_foot_weight) > 0.0:
            v_mag = pelvis_v_xy.norm(dim=-1)  # [K]
            speed_gate = ((v_mag - 0.35) / 1.20).clamp(0.0, 1.0)
            u_vel = pelvis_v_xy / v_mag.clamp_min(1e-6).unsqueeze(-1)
            d_tgt = cand_targets_l - pelvis_xy.unsqueeze(1)  # [K, M, 2]
            u_tgt = d_tgt / d_tgt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos_move = (u_tgt * u_vel.unsqueeze(1)).sum(dim=-1)  # [K, M]
            wf_w = float(cfg.wrong_foot_weight) * (0.35 + 0.65 * level)
            wf_bonus = 1.0 + wf_w * speed_gate.unsqueeze(-1) * (-cos_move).clamp(0.0, 1.0)
            scores = scores * wf_bonus.reshape(k * m)
        critic_warm = (
            bool(use_regret) and saveability_critic is not None and bool(saveability_critic.has_warm_head("pi"))
        )
        if critic_warm:
            sh_p_l = torch.stack((-p0_rep[:, 0], -p0_rep[:, 1], p0_rep[:, 2]), dim=-1)
            sh_v_l = torch.stack((-v_aim[:, 0], -v_aim[:, 1], v_aim[:, 2]), dim=-1)
            rb_p = learner_pelvis_pos_canon.float().unsqueeze(1).expand(k, m, 3).reshape(k * m, 3)
            rb_v = learner_pelvis_vel_canon.float().unsqueeze(1).expand(k, m, 3).reshape(k * m, 3)
            rb_q = learner_pelvis_quat_canon.float().unsqueeze(1).expand(k, m, 4).reshape(k * m, 4)
            rk_p = learner_racket_pos_canon.float().unsqueeze(1).expand(k, m, 3).reshape(k * m, 3)
            feats, _in_bounds, _v_req = extract_saveability_features_batch(sh_p_l, sh_v_l, rb_p, rb_v, rb_q, rk_p)
            pred = saveability_critic.predict_scores(feats)
            p_pi = pred["p_pi"].to(dev)
            p_feas = pred["p_feas"].to(dev)
            feas_ok = p_feas >= cfg.min_p_feas
            valid = valid & feas_ok
            scores = feas_ok.float() * (1.0 - p_pi).clamp(0.0, 1.0) ** cfg.regret_gamma * scores

        scores_2d = scores.view(k, m)
        valid_2d = valid.view(k, m)
        masked = torch.where(valid_2d, scores_2d, torch.full_like(scores_2d, torch.finfo(scores_2d.dtype).min))
        best_idx = masked.argmax(dim=-1)
        any_valid = valid_2d.any(dim=-1)

        # Uniform exploration among the VALID candidates only (prevents single-cell collapse
        # without discarding a usable aim on an invalid random draw).
        rand_scores = torch.rand(k, m, device=dev, dtype=scores_2d.dtype)
        rand_masked = torch.where(valid_2d, rand_scores, torch.full_like(rand_scores, -1.0))
        rand_idx = rand_masked.argmax(dim=-1)
        explore = torch.rand(k, device=dev) < cfg.explore_pick_prob
        choose_idx = torch.where(explore, rand_idx, best_idx)
        choose_idx = torch.where(any_valid, choose_idx, torch.zeros_like(choose_idx))

        rows = torch.arange(k, device=dev)
        chosen_valid = valid_2d[rows, choose_idx]
        chosen_cells = cand_cells[rows, choose_idx]
        v_aim_k = v_aim.view(k, m, 3)[rows, choose_idx]

        alpha = float(cfg.aim_alpha)
        blended = (1.0 - alpha) * v_raw_c + alpha * v_aim_k
        v_final = torch.where(chosen_valid.unsqueeze(-1), blended, v_raw_c)
        return v_final, chosen_valid, chosen_cells


__all__ = [
    "DEPTH_BOUNDS",
    "LAT_BOUNDS",
    "NUM_CELLS",
    "NUM_DEPTH",
    "NUM_LAT",
    "NUM_LEARNER_STATES",
    "CoachBuffConfig",
    "WeaknessTargetingCoach",
    "compute_coach_kinematic_assist",
    "compute_lead_target_xy",
    "compute_tactical_home_xy",
    "learner_pos_to_state",
    "partition_5way_courts",
    "select_adaptive_intercept_anchor",
    "solve_ballistic_launch_vel",
]
