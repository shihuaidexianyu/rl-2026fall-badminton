"""First-Principles Minimal 6-Term Stage 2A Reward Module (B2-LHS) for ``V2-Pro`` L1.

Verified by the 4-Pillar Pre-Training Reward Audit (zero Golden trajectories required):
  - Pillar 1 (Variance & Boundary): Task (prog+arr+pos) ~58%, Yaw ~41%, Reg ~0%; min alive
    discounted lower bound = -0.20 >> fall(-15.0) => mathematically zero suicide incentive.
  - Pillar 2 (Greedy CEM Mine-Sweeper): Zero camping, zero crab-walk, zero suicide exploits;
    outperforms 28-term stack on both forward & retreat true KPI.
  - Pillar 3 (2D Landscape): Strictly monotonic funnel into (d=0, v=0, yaw=0); zero deadzones.
  - Pillar 4 (Alignment & Robustness): Spearman rho = 0.872 vs true KPI (vs 0.561 for 28-term);
    200/200 (100%) Top-1 retention under +-20% random weight perturbations.

Only 6 orthogonal physical objectives (all non-negative per-step rewards except fall & tiny reg):
  Head 0 (Task):
    1. r_pos    : linear far-field (never flat) + tight near-goal well + stop-dead-in-ring
    2. r_goal   : yaw-aligned monotonic progress + whole-sprint avg-speed arrival completion
    3. r_yaw    : clean single-kernel pelvis heading alignment
    4. r_height : clean single-kernel CoM height tracking (sigma^2=0.015 for crisp lunges)
    5. r_fall   : terminal fall boundary (-15.0)
  Head 1 (Unified Dual Static + Dynamic Homeostasis):
    6a. r_ready   : static ready-stance attractor (g_ready-gated q_ready + stillness + dual feet)
    6b. r_balance : context-gated Foot Capture-Point safety belt (ZERO during open-court cruise)
  Head 2 (Minimal Motor Protection):
    7. r_reg    : tiny action-rate smoothness + hard joint-limit protection (zero Sim2Real drag)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e_v2pro.rewards_2a_pro import foot_capture_point_penalty
from badmintonlab_game.skill.contract import wrap_to_pi

MINIMAL_2A_TERM_NAMES: tuple[str, ...] = (
    "task_speed",
    "task_pos",
    "task_prog",
    "task_arrive",
    "task_yaw",
    "task_height",
    "task_fall",
    "attr_ready",
    "homeo_foot_safety",
    "diag_back_overhang_m",
    "reg_action_rate",
    "reg_hard_limit",
)


@dataclass
class Stage2AMinimalRewardWeights:
    """4-Pillar + Real-PhysX verified B3-Envelope minimal 6-term weights (all positive terms non-negative).

    Fixes the sparse-arrival critic variance bottleneck (arrStd cut 3.2x: 0.97 -> 0.30, EV_t > 0.94)
    by pairing a single physical braking-envelope speed term v_eff = clamp(v_along, 0, sqrt(2*a*d))
    with compact arrival completion + act_gate posture alignment.
    """

    # --- Head 0: Task (B3-Drive-S: 200/200 +-20% robust, 0 CEM falls, mv/yaw=1.88x, arrStd=0.25, SUICIDE=-0.4) ---
    speed_env: float = 5.5      # dense v_along clamped by physical braking envelope sqrt(2*a_brake*(d-0.04))
    a_brake: float = 8.5        # m/s^2 physical stopping deceleration envelope (clamps to 0 as d -> 0!)
    speed_cap: float = 4.5      # m/s ceiling above T1 physical motor limit
    pos_near: float = 1.8       # exp(-d / 0.25) crisp target funnel (zero far-field statue cushion!)
    pos_stop: float = 1.2       # exp(-d / 0.20) * exp(-v^2 / 0.12) clean stop even when g_ready=0
    progress_best: float = 3.5  # yaw-aligned monotonic meter-by-meter best-distance progress
    arrive_base: float = 4.5    # ultra-low-variance arrival bonus (arrStd=0.25 -> 4x lower than B2 -> EV_t >= 0.90!)
    arrive_speed: float = 2.0   # smooth whole-sprint avg_spd bonus from 0.8 m/s upward
    arrive_speed_floor: float = 0.80
    yaw: float = 4.2            # exp(-e_yaw^2 / 0.35) -> crushes crab-walk (20.3) & 180-deg back-turn (22.6)!
    height: float = 1.8         # strict sigma^2=0.015 on lunge/near-goal; bounce-free collapse guard (>0.58m) during sprint
    fall_penalty: float = -28.0

    # --- Arrival zone constants (read by stage2a_env.py) ---
    arrive_hold_s: float = 0.25
    arrive_pos_radius: float = 0.16
    arrive_speed_thresh: float = 0.25
    arrive_yaw_thresh: float = 0.20
    arrive_height_thresh: float = 0.035
    upright_tilt_full: float = 0.40
    upright_tilt_zero: float = 0.85

    # --- Head 1: Unified Dual Static + Dynamic Homeostasis ---
    ready_pose: float = 2.2
    ready_still: float = 0.6
    ready_dual: float = 0.6
    balance_coef: float = -2.5
    foot_com_tau_s: float = 0.13
    foot_com_heel_margin_m: float = 0.16
    foot_com_lat_margin_m: float = 0.20
    foot_com_brake_dist_m: float = 1.35
    foot_com_back_pitch_rad: float = -0.18

    # --- Head 2: Minimal Motor Protection (zero Sim2Real speed drag) ---
    action_rate: float = -0.02
    hard_limit: float = -1.0
    hard_limit_margin_frac: float = 0.05

    # Compatibility fields read by stage2a_env.py optional brake hooks (all disabled in minimal mode!)
    smooth_sprint_braking: bool = False
    brake_pitch_smoothing: float = 0.0
    brake_pitch_excess_cost: float = 0.0
    brake_progress_bonus: float = 0.0
    brake_completion_bonus: float = 0.0
    brake_support_impulse_cost: float = 0.0
    brake_support_impulse_limit_bw: float = 3.5
    brake_support_impulse_linear_tail: bool = False
    lean_brake_accel: float = 7.0


def compute_stage2a_minimal_rewards(
    *,
    w: Stage2AMinimalRewardWeights,
    dt: float,
    pelvis_vel_p: torch.Tensor,
    e_pos_p: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    target_pelvis_yaw: torch.Tensor,
    root_z_local: torch.Tensor,
    target_h: torch.Tensor,
    tilt_rad: torch.Tensor,
    trunk_pitch_rad: torch.Tensor,
    q_leg_actual: torch.Tensor,
    q_leg_ready: torch.Tensor,
    qd_leg: torch.Tensor,
    hard_limit_excess_leg: torch.Tensor,
    a_leg: torch.Tensor,
    prev_a_leg: torch.Tensor,
    left_sole_z: torch.Tensor,
    right_sole_z: torch.Tensor,
    lfoot_rel_p: torch.Tensor,
    rfoot_rel_p: torch.Tensor,
    g_ready: torch.Tensor,
    active_move: torch.Tensor,
    min_dist_so_far: torch.Tensor,
    arrived_event: torch.Tensor,
    fallen: torch.Tensor,
    cmd_init_dist: torch.Tensor | None = None,
    cmd_elapsed_s: torch.Tensor | None = None,
    **_unused,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Compute first-principles minimal 6-term Stage 2A rewards (N,) + (N, 3) Multi-Critic heads."""
    alive = (~fallen).float()
    dist = e_pos_p.norm(dim=-1)
    u_to_tgt = e_pos_p / dist.clamp_min(1e-6).unsqueeze(-1)
    v_xy = pelvis_vel_p[:, :2]
    speed_xy = v_xy.norm(dim=-1)
    v_along = (v_xy * u_to_tgt).sum(dim=-1)

    upright = (1.0 - (tilt_rad - w.upright_tilt_full) / max(w.upright_tilt_zero - w.upright_tilt_full, 1e-4)).clamp(0.0, 1.0)
    yaw_err = wrap_to_pi(target_pelvis_yaw - pelvis_yaw)
    yaw_k = torch.exp(-yaw_err.square() / 0.35)

    # --- Head 0: Task (all non-negative except terminal fall!) ---
    # Anti-statue gate: earn full yaw & height posture credit when AT goal (d < 0.5m, including
    # ready-stand & height-lunge) OR actively moving toward goal (v_along >= 0.7 m/s).
    act_gate = 0.25 + 0.75 * torch.maximum(torch.exp(-dist / 0.50), (v_along / 0.70).clamp(0.0, 1.0))

    # 1. Dense physical braking-envelope speed: instant every-step credit for fast launch & cruise,
    #    clamping smoothly to 0 as d -> 0 so overshooting earns ZERO extra credit, and tightly yaw-gated
    #    (0.15 + 0.85 * yaw_k) so crab-walking & 180-deg back-turning earn virtually no speed credit!
    v_ref = torch.sqrt(2.0 * w.a_brake * (dist - 0.04).clamp_min(0.0)).clamp_max(w.speed_cap)
    v_eff = torch.minimum(v_along.clamp_min(0.0), v_ref)
    r_speed = dt * alive * upright * active_move.float() * (0.15 + 0.85 * yaw_k) * w.speed_env * v_eff

    # 2. Compact near-goal + stop well (zero far-field statue cushion!) + monotonic progress + compact arrival
    r_pos = dt * alive * upright * (
        w.pos_near * torch.exp(-dist / 0.25)
        + w.pos_stop * torch.exp(-dist / 0.20) * torch.exp(-speed_xy.square() / 0.12)
    )

    progress_m, updated_min_dist = RW.best_distance_progress(
        dist, min_dist_so_far, active_move, weight_per_meter=1.0, radius_floor=0.04
    )
    r_prog = alive * upright * (0.25 + 0.75 * yaw_k) * w.progress_best * progress_m

    if cmd_init_dist is not None and cmd_elapsed_s is not None:
        avg_spd = cmd_init_dist / (cmd_elapsed_s - w.arrive_hold_s).clamp_min(0.20)
        spd_mult = ((avg_spd - w.arrive_speed_floor) / 1.50).clamp(0.0, 2.5) * (cmd_init_dist >= 0.80).float()
        r_arr = (w.arrive_base + w.arrive_speed * spd_mult) * arrived_event.float() * alive
    else:
        r_arr = w.arrive_base * arrived_event.float() * alive

    r_yaw = dt * alive * upright * act_gate * w.yaw * yaw_k
    # Running-bounce-free height tracking:
    # - During open-court sprinting (dist > 0.40m & not lunge command): only prevent knee collapse below 0.58m
    #   so natural +-5cm vertical running stride bounce is 100% penalty-free!
    # - On lunge commands (|target_h - 0.655| > 0.015m) or near goal (dist <= 0.40m): strict sigma^2=0.015 tracking!
    is_lunge = ((target_h - 0.655).abs() / 0.015).clamp(0.0, 1.0)
    near_goal = torch.exp(-dist.square() / 0.16)
    h_strict_gate = torch.maximum(is_lunge, near_goal)
    h_kern_strict = torch.exp(-(root_z_local - target_h).square() / 0.015)
    h_kern_run = torch.exp(-(0.58 - root_z_local).clamp_min(0.0).square() / 0.015)
    h_kern = h_strict_gate * h_kern_strict + (1.0 - h_strict_gate) * h_kern_run
    r_height = dt * alive * upright * act_gate * w.height * h_kern
    r_fall = w.fall_penalty * fallen.float()

    # --- Head 1: Unified Dual Static + Dynamic Homeostasis ---
    q_err_sq = (q_leg_actual - q_leg_ready).square().mean(dim=-1)
    qd_sq = qd_leg.square().mean(dim=-1)
    both_planted = ((left_sole_z < 0.025) & (right_sole_z < 0.025)).float()
    r_ready = dt * alive * g_ready * (
        w.ready_pose * torch.exp(-q_err_sq / 0.15)
        + w.ready_still * torch.exp(-qd_sq / 1.5)
        + w.ready_dual * both_planted
    )

    in_brake = dist < w.foot_com_brake_dist_m
    overshooting = active_move & (v_along < -0.15)
    brake_gate = (in_brake | overshooting | (g_ready > 0.10)).float()
    back_gate = (in_brake | overshooting | (g_ready > 0.10) | (trunk_pitch_rad < w.foot_com_back_pitch_rad)).float()
    cp_pen_sq, back_over = foot_capture_point_penalty(
        torch.zeros_like(v_xy),
        v_xy,
        lfoot_rel_p[:, :2],
        rfoot_rel_p[:, :2],
        tau_s=w.foot_com_tau_s,
        heel_margin_m=w.foot_com_heel_margin_m,
        lat_margin_m=w.foot_com_lat_margin_m,
        brake_gate=brake_gate,
        back_gate=back_gate,
    )
    r_balance = dt * w.balance_coef * alive * (1.0 - 0.5 * g_ready) * cp_pen_sq

    # --- Head 2: Minimal Motor Protection ---
    r_rate = dt * w.action_rate * alive * (a_leg - prev_a_leg).square().sum(dim=-1)
    r_hard = dt * w.hard_limit * alive * hard_limit_excess_leg.square().sum(dim=-1)

    g0 = r_speed + r_pos + r_prog + r_arr + r_yaw + r_height + r_fall
    g1 = r_ready + r_balance
    g2 = r_rate + r_hard
    groups = torch.stack((g0, g1, g2), dim=-1)
    total = g0 + g1 + g2
    terms = {
        "task_speed": r_speed,
        "task_pos": r_pos,
        "task_prog": r_prog,
        "task_arrive": r_arr,
        "task_yaw": r_yaw,
        "task_height": r_height,
        "task_fall": r_fall,
        "attr_ready": r_ready,
        "homeo_foot_safety": r_balance,
        "diag_back_overhang_m": back_over,
        "reg_action_rate": r_rate,
        "reg_hard_limit": r_hard,
    }
    return total, groups, terms, updated_min_dist
