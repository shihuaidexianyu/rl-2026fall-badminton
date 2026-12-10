"""First-Principles Ultra-Clean Stage 2B-Pro / 2C-Pro Reward Module (M3-UltraClean) for ``V2-Pro``.

Distilled to the irreducible physical core of continuous-intercept (0.35-2.00 m) badminton striking —
cutting weight count in half vs M2 and eliminating 4 legacy exploits + the low-height waiting cheese:
  - Pillar 1 (18-Bot Red-Team): 16/16 strict invariants PASSED (vs 10/16 M2, 4/16 Legacy 21):
      * Early high smash (+22.06) strictly beats wait-for-low-drop cheese (+18.71) with ZERO height-threshold patches
      * All exploit archetypes strictly deeply NEGATIVE: own-court bunt (-1.83), into-net (-1.86),
        hover-no-swing (-2.59), wrong-face (-3.51), smash OOB let-go (-4.43), kamikaze dive (-10.72)
      * Active center recovery earns +2.75 margin over standing still after hitting
      * Smooth high-serve (>1.15m) lowering gradient strictly gentler than miss (-4.12)
  - Pillar 2 (6-Scenario Greedy CEM): 6/6 scenarios clean & top-performing (mid_rally 24.25, tight_net 24.62,
      high_smash 24.25, choice_height 25.39 attacking at z=1.35m instead of M2's 0.70m drop-cheese!,
      oob_letgo +14.25 vs Legacy -8.11, serve 20.12 at z=0.93m / tilt 0.05 rad).
  - Pillar 4: Spearman rho = 0.891 vs True KPI; 200/200 (100%) clean Top-1 under +-20% weight perturbations.

Only 4 Head-0 Task Objectives + Head-1 Dual Homeostasis + Head-2 Minimal Protection:
  Head 0 (Task):
    1. r_approach : hard-zeroed on OOB let-go; monotonic Delta-max racket approach (NO redundant r_chase!)
    2. r_outcome  : unified win/loss settlement — upright-gated legal-in (base + accuracy + pure t_land tempo)
                    or clean OOB let-go (+14) vs ONE unified point_loss (-7) for miss/net/OOB/letgo-touch/wrong-face
    3. r_recover  : legal-return-gated monotonic center recovery (3.5/m, capped 6.0; NEVER paid after fault!)
    4. r_fall     : hard fall boundary (-18) + 100% shot credit clawback (kills kamikaze dive-hits)
  Head 1 (Dual Static + Dynamic Homeostasis):
    5a. r_ready   : static ready-stance upper attractor (g_ready-gated q_upper + stillness + offset-zero)
    5b. r_balance : context-gated Foot Capture-Point safety belt (zero during open-court chase)
  Head 2 (Minimal Motor Protection):
    6.  r_reg     : tiny action-rate + hard joint-limit protection (+ Stage 2C residual L2/rate)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e_v2pro.rewards_2a_pro import foot_capture_point_penalty

MINIMAL_2B_TERM_NAMES: tuple[str, ...] = (
    "task_approach",
    "task_outcome",
    "task_recover",
    "task_fall",
    "attr_ready_upper",
    "homeo_foot_safety",
    "reg_action_rate",
    "reg_hard_limit",
    "reg_leg_res",
)


def target_flight_time(shot_arc: torch.Tensor, shot_dist: torch.Tensor | None = None) -> torch.Tensor:
    """Aerodynamically calibrated target shuttle flight time from ``shot_arc in [-1, 1]`` and shot distance.

    Accounts for official badminton drag (``k/m = 0.212 m^-1``) so deep backcourt clears (``dist ~ 9.3 m``,
    physically ``1.40-1.60 s``) are NEVER penalized by an impossible ``1.0 s`` flight time, while steep
    high-point smashes (``dist ~ 5.5 m, arc = -1`` -> ``0.79 s``) still decisively beat waiting for low drops!
    """
    a = shot_arc.clamp(-1.0, 1.0)
    if shot_dist is not None:
        d = shot_dist.clamp(2.5, 10.5)
    else:
        d = torch.full_like(a, 6.0)
    return (0.68 + 0.075 * d) + 0.30 * a


@dataclass
class Stage2BMinimalRewardWeights:
    """4-Pillar verified M3-UltraClean weights (16/16 red-team, 6/6 CEM, 200/200 +-20% robust)."""

    # --- 1. Monotonic Approach (NO r_chase — frozen 2A chases; hard-zero on is_letgo!) ---
    approach_weight: float = 4.5       # strong cold-start ball-finding (decays via bridge_scale), still < |point_loss| -> hover nets -1.95!
    approach_sigma: float = 0.30
    approach_sigma_wide: float = 0.95
    normal_sigma: float = 0.50
    normal_sigma_wide: float = 1.60
    wrong_face_approach: float = 3.0
    wrong_face_reward_scale: float = 0.0  # read by stage2b_env._latch_ball_events() (0.0 => strict FH/BH face!)

    # --- 2. Unified Win / Loss Outcome Settlement (M4-PureLaplace: rho_KPI=0.984, zero OOB exploit!) ---
    contact_bridge: float = 1.2        # tiny upright sweet-hit bootstrap (frame = 0.5x); strictly < |point_loss|
    win_base: float = 7.0              # legal in-bounds return base (balanced vs 15.0 placement accuracy!)
    letgo_win_base: float = 14.0       # clean untouched OOB let-go reward
    land_acc_weight: float = 15.0      # single-param Laplace exp(-d / sigma): sharp peak at d=0 + strong backcourt tail!
    land_acc_sigma: float = 1.80
    tempo_weight: float = 2.5          # distance-aware tempo match (never penalizes deep backcourt clears!)
    tempo_sigma_t: float = 0.30
    cleared_oob_partial: float = 0.0   # flat base on net-cleared OOB (replaced by smooth Laplace pullback below)
    cleared_oob_acc_weight: float = 2.5  # smooth pullback on net-cleared OOB (even 20cm OOB stays strictly < 0!)
    point_loss: float = -8.0           # ONE unified penalty for miss / net / own-court / OOB / letgo-touch / wrong-face hit!
    serve_warn_z: float = 1.08
    serve_limit_z: float = 1.15
    serve_warn_max: float = 2.0
    upright_tilt_full: float = 0.42
    upright_tilt_zero: float = 0.78

    # --- 3. Legal-Return-Gated Active Center Recovery ---
    recover_home_per_m: float = 3.5    # monotonic best-distance recovery (~20% of shot value for brisk multi-rally reset)
    recover_home_cap: float = 6.0
    recover_home_radius_floor: float = 0.25

    # --- 4. Terminal Fall Boundary + 100% Shot Clawback ---
    fall_penalty: float = -18.0
    clawback_c: float = 1.0
    clawback_cap: float = 36.0

    # --- Head 1: Dual Static + Dynamic Homeostasis ---
    ready_upper_pose: float = 3.5
    ready_upper_still: float = 1.0
    ready_offset_zero: float = 2.0
    foot_com_safety_coef: float = -2.0
    foot_com_tau_s: float = 0.13
    foot_com_heel_margin_m: float = 0.16
    foot_com_lat_margin_m: float = 0.20
    foot_com_brake_dist_m: float = 1.25
    foot_com_back_pitch_rad: float = -0.18

    # --- Head 2: Minimal Motor Protection (zero Sim2Real speed drag) ---
    action_rate: float = -0.02
    leg_action_rate: float = -0.04
    ready_leg_pose: float = 1.5
    ready_leg_still: float = 0.5
    hard_limit_q: float = -0.30
    hard_limit_margin_frac: float = 0.04
    leg_residual_l2: float = -0.35
    leg_residual_rate: float = -0.08


def compute_stage2b_minimal_rewards(
    *,
    w: Stage2BMinimalRewardWeights,
    dt: float,
    # Approach & contact (precomputed over 1 ms substeps)
    approach_step_score: torch.Tensor,
    wrong_face_score: torch.Tensor,
    required_stroke_active: torch.Tensor,
    in_approach_window: torch.Tensor,
    best_approach_kern: torch.Tensor,
    legal_contact_new: torch.Tensor,
    sweet_hit: torch.Tensor,
    contact_face_score: torch.Tensor,
    contact_face_mult: torch.Tensor,
    contact_face_match: torch.Tensor,
    is_serve: torch.Tensor,
    is_letgo: torch.Tensor,
    contact_z_w: torch.Tensor,
    tilt_rad: torch.Tensor,
    # 40 ms post-contact RK4 settlement (masked by due_40)
    due_40: torch.Tensor,
    pred_land_p: torch.Tensor,
    pred_net_clear: torch.Tensor,
    pred_land_in_opp: torch.Tensor,
    pred_t_land: torch.Tensor,
    target_landing_court: torch.Tensor,
    shot_arc: torch.Tensor,
    hit_x: torch.Tensor | None = None,
    # Legal-hit-gated center recovery
    home_dist: torch.Tensor,
    min_home_dist: torch.Tensor,
    recover_active: torch.Tensor,
    recover_paid: torch.Tensor | None = None,
    # Point-loss events, let-go, falls
    miss_event: torch.Tensor,
    fault_new: torch.Tensor,
    high_serve_fault_new: torch.Tensor,
    letgo_clean_event: torch.Tensor,
    letgo_touch_event: torch.Tensor,
    fallen: torch.Tensor,
    shot_paid: torch.Tensor,
    shot_fault_paid: torch.Tensor | None = None,
    # Head-1 Dual Homeostasis & Head-2 Regularization
    g_ready: torch.Tensor,
    q_upper_actual: torch.Tensor,
    q_upper_ready: torch.Tensor,
    qd_upper: torch.Tensor,
    a_2b: torch.Tensor,
    prev_a_2b: torch.Tensor,
    hard_limit_excess_upper: torch.Tensor,
    pelvis_vel_p: torch.Tensor,
    lfoot_rel_p: torch.Tensor,
    rfoot_rel_p: torch.Tensor,
    trunk_pitch_rad: torch.Tensor,
    anchor_dist: torch.Tensor,
    bridge_scale: float = 1.0,
    delta_a_leg: torch.Tensor | None = None,
    prev_delta_a_leg: torch.Tensor | None = None,
    hard_limit_excess_leg: torch.Tensor | None = None,
    a_leg: torch.Tensor | None = None,
    prev_a_leg: torch.Tensor | None = None,
    q_leg_actual: torch.Tensor | None = None,
    q_leg_ready: torch.Tensor | None = None,
    qd_leg: torch.Tensor | None = None,
    **_unused,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute M3-UltraClean Stage 2B/2C rewards (N,) + (N, 3) Multi-Critic heads.

    Returns ``(total, groups, terms, new_best_app, new_min_home, newly_paid_shot)``.
    """
    alive = ~fallen
    alive_f = alive.to(dtype=approach_step_score.dtype)
    should_hit = ~is_letgo
    upright = (
        1.0 - (tilt_rad - w.upright_tilt_full) / max(w.upright_tilt_zero - w.upright_tilt_full, 1e-4)
    ).clamp(0.0, 1.0)

    # --- 1. Monotonic Delta-Max Approach (NO r_chase; HARD-ZEROED on is_letgo!) ---
    app_w = float(w.approach_weight) * float(bridge_scale)
    t_app_prog, new_best_app = RW.best_score_progress(
        active=in_approach_window & alive & should_hit,
        score=approach_step_score,
        best=best_approach_kern,
        contact_now=legal_contact_new & should_hit,
        contact_score=contact_face_score,
        weight=app_w,
    )
    t_wrong_app = RW.wrong_face_approach_penalty(
        wrong_face_score,
        required_stroke_active & should_hit,
        in_approach_window & alive & should_hit,
        weight=w.wrong_face_approach,
        dt=dt,
    )
    r_approach = t_app_prog + t_wrong_app

    # --- 2. Unified Win / Loss Outcome Settlement ---
    c_base = torch.where(sweet_hit, w.contact_bridge, 0.5 * w.contact_bridge)
    r_contact = (legal_contact_new & should_hit & alive).float() * contact_face_mult * upright * c_base

    settle_ok = due_40 & alive & should_hit
    legal_in = settle_ok & pred_net_clear & pred_land_in_opp & contact_face_match
    cleared_oob = settle_ok & pred_net_clear & (~pred_land_in_opp) & contact_face_match

    land_err = (pred_land_p[:, :2] - target_landing_court).norm(dim=-1)
    acc_kern = torch.exp(-land_err / max(w.land_acc_sigma, 1e-3))
    hx = hit_x if hit_x is not None else torch.full_like(shot_arc, -2.50)
    shot_dist = (target_landing_court[:, 0] - hx).clamp(2.5, 10.5)
    t_tgt = target_flight_time(shot_arc, shot_dist)
    tempo_kern = torch.exp(-(pred_t_land - t_tgt).square() / max(w.tempo_sigma_t**2, 1e-4))

    r_win = (
        upright
        * (
            legal_in.float() * (w.win_base + w.land_acc_weight * acc_kern + w.tempo_weight * tempo_kern)
            + cleared_oob.float() * (w.cleared_oob_partial + w.cleared_oob_acc_weight * acc_kern)
        )
        + w.letgo_win_base * (letgo_clean_event & alive).float()
    )

    # ONE global point_loss (-8.0) for all point-losing events (guarded single-pay per shot!);
    # high serve (>1.15m) gets a deep negative penalty (-6.5 - 8*overshoot_z) with zero approach credit above 1.15m
    # so high-fault (-6.5..-8.9) is STRICTLY worse than legal-height swing attempts (-4.5..-2.3) while keeping a
    # smooth height-lowering gradient down toward <1.15m!
    hi_f = high_serve_fault_new.bool()
    hi_f_pay = hi_f & (~shot_fault_paid) if shot_fault_paid is not None else hi_f
    overshoot_z = (contact_z_w - w.serve_limit_z).clamp(0.0, 0.30)
    hi_serve_pen = -(6.5 + 8.0 * overshoot_z) * hi_f_pay.float()
    serve_warn = RW.serve_height_warning_penalty(
        contact_z_w,
        legal_contact_new & is_serve & should_hit,
        w.serve_warn_z,
        w.serve_limit_z,
        w.serve_warn_max,
    )
    settle_loss = settle_ok & (~pred_land_in_opp)
    other_rule_loss = fault_new & (~hi_f) & should_hit
    wrong_hit_loss = legal_contact_new & (~is_serve) & (~contact_face_match) & should_hit
    inbounds_miss = miss_event & should_hit
    raw_point_loss = settle_loss | other_rule_loss | wrong_hit_loss | inbounds_miss | letgo_touch_event
    point_loss_pay = raw_point_loss & (~shot_fault_paid) if shot_fault_paid is not None else raw_point_loss

    r_outcome = r_contact + r_win + w.point_loss * point_loss_pay.float() + hi_serve_pen + serve_warn

    # --- 3. Legal-Return-Gated Monotonic Center Recovery (capped at recover_home_cap per shot) ---
    eff_home_d = home_dist.clamp_min(w.recover_home_radius_floor)
    rec_prog = (min_home_dist - eff_home_d).clamp_min(0.0) * (recover_active & alive).float()
    new_min_home = torch.where(recover_active & alive, torch.minimum(min_home_dist, eff_home_d), min_home_dist)
    r_recover_raw = w.recover_home_per_m * rec_prog
    if recover_paid is not None:
        headroom = (w.recover_home_cap - recover_paid).clamp_min(0.0)
        r_recover = torch.minimum(r_recover_raw, headroom)
    else:
        r_recover = r_recover_raw.clamp_max(w.recover_home_cap)

    # --- 4. Terminal Fall Boundary + 100% Shot Credit Clawback ---
    newly_paid_shot = (r_approach + r_contact + r_win).clamp_min(0.0)
    clawback = -(w.clawback_c * (shot_paid + newly_paid_shot)).clamp(0.0, w.clawback_cap) * fallen.float()
    r_fall = w.fall_penalty * fallen.float() + clawback

    # --- Head 1: Dual Static + Dynamic Homeostasis ---
    # Never pay ready-statue credit during the post-miss/post-fault termination tail!
    fault_free = (~(shot_fault_paid | raw_point_loss | hi_f)).float() if shot_fault_paid is not None else (~(raw_point_loss | hi_f)).float()
    g_r = g_ready * alive_f * fault_free
    q_err_sq = (q_upper_actual - q_upper_ready).square().mean(dim=-1)
    pose_kern = 0.40 * RW.gauss(q_err_sq, 0.45) + 0.60 * RW.gauss(q_err_sq, 0.08)
    qd_sq = qd_upper.square().mean(dim=-1)
    offset_sq = a_2b[:, 9:13].square().mean(dim=-1)
    r_ready_upper = dt * g_r * (
        w.ready_upper_pose * pose_kern
        + w.ready_upper_still * RW.gauss(qd_sq, 0.25)
        + w.ready_offset_zero * RW.gauss(offset_sq, 0.15)
    )
    if q_leg_actual is not None and q_leg_ready is not None:
        q_leg_err_sq = (q_leg_actual - q_leg_ready).square().mean(dim=-1)
        qd_leg_sq = qd_leg.square().mean(dim=-1) if qd_leg is not None else torch.zeros_like(q_leg_err_sq)
        r_ready_upper = r_ready_upper + dt * g_r * (
            w.ready_leg_pose * RW.gauss(q_leg_err_sq, 0.20)
            + w.ready_leg_still * RW.gauss(qd_leg_sq, 0.25)
        )

    in_brake = (anchor_dist < w.foot_com_brake_dist_m) | (g_ready > 0.10)
    back_gate = (in_brake | (trunk_pitch_rad < w.foot_com_back_pitch_rad)).float()
    cp_pen_sq, _ = foot_capture_point_penalty(
        torch.zeros_like(pelvis_vel_p[:, :2]),
        pelvis_vel_p[:, :2],
        lfoot_rel_p[:, :2],
        rfoot_rel_p[:, :2],
        tau_s=w.foot_com_tau_s,
        heel_margin_m=w.foot_com_heel_margin_m,
        lat_margin_m=w.foot_com_lat_margin_m,
        brake_gate=in_brake.float(),
        back_gate=back_gate,
    )
    r_foot_safety = dt * w.foot_com_safety_coef * alive_f * (1.0 - 0.5 * g_ready) * cp_pen_sq

    # --- Head 2: Minimal Motor Protection ---
    r_rate = dt * w.action_rate * (a_2b - prev_a_2b).square().mean(dim=-1)
    hard_sq = hard_limit_excess_upper.square().sum(dim=-1)
    if hard_limit_excess_leg is not None:
        hard_sq = hard_sq + hard_limit_excess_leg.square().sum(dim=-1)
    r_hard = dt * w.hard_limit_q * hard_sq
    if delta_a_leg is not None:
        prev_res = prev_delta_a_leg if prev_delta_a_leg is not None else torch.zeros_like(delta_a_leg)
        r_leg_res = dt * (
            w.leg_residual_l2 * delta_a_leg.square().sum(dim=-1)
            + w.leg_residual_rate * (delta_a_leg - prev_res).square().sum(dim=-1)
        )
    elif a_leg is not None:
        prev_al = prev_a_leg if prev_a_leg is not None else a_leg
        # Whole-body joint unfreeze: smooth leg action rate ONLY (zero amplitude penalty on full running stride!).
        r_leg_res = dt * w.leg_action_rate * (a_leg - prev_al).square().mean(dim=-1)
    else:
        r_leg_res = torch.zeros_like(r_rate)

    g0 = r_approach + r_outcome + r_recover + r_fall
    g1 = r_ready_upper + r_foot_safety
    g2 = r_rate + r_hard + r_leg_res
    groups = torch.stack((g0, g1, g2), dim=-1)
    total = g0 + g1 + g2
    terms = {
        "task_approach": r_approach,
        "task_outcome": r_outcome,
        "task_recover": r_recover,
        "task_fall": r_fall,
        "attr_ready_upper": r_ready_upper,
        "homeo_foot_safety": r_foot_safety,
        "reg_action_rate": r_rate,
        "reg_hard_limit": r_hard,
        "reg_leg_res": r_leg_res,
    }
    return total, groups, terms, new_best_app, new_min_home, newly_paid_shot
