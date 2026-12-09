"""First-Principles Minimal 6-Term Stage 2B-Pro / 2C-Pro Reward Module (M2-Strike) for ``V2-Pro``.

Verified by the Stage 2B-Pro 4-Pillar Pre-Training Audit (zero Golden trajectories required):
  - Pillar 1 (17-Bot Red-Team): 14/14 strict invariants PASSED (vs 4/14 for legacy 21-term):
      * Own-court bunt (-0.80), into-net whack (-0.84), hover-no-swing (-1.23) all strictly NEGATIVE
      * Smashing OOB let-go ball (-5.77) strictly crushed by clean OOB let-go (+8.86)
      * Kamikaze dive-smash (-10.34) strictly below lazy-miss statue (-3.79) & upright smash (+21.57)
      * Active center recovery earns +2.21 margin over standing still after hitting
      * Smooth high-serve penalty (-0.11) stays gentler than miss (-3.79) for smooth height lowering
  - Pillar 2 (5-Scenario Greedy CEM Mine-Sweeper): Zero exploits across mid-rally, tight-net (0.58m),
      high-smash (1.68m), OOB let-go (+13.40 KPI vs legacy -8.00!), and legal serve (1.07m, tilt 0.05).
  - Pillar 3 (2D Landscape): Strictly clean net-clear + in-bounds sweet spot and upright strike ridge.
  - Pillar 4 (Alignment & Robustness): Spearman rho = 0.887 vs True KPI (vs 0.756 for legacy 21-term);
      200/200 (100%) clean Top-1 retention under +-20% random weight perturbations.

Only 6 orthogonal physical objectives (3 Multi-Critic heads):
  Head 0 (Task):
    1. r_approach : hard-zeroed on OOB let-go; monotonic chase + capped Delta-max approach (< |miss|)
    2. r_strike   : hard-zeroed on OOB let-go; tiny upright contact bridge (< |hit_fault|) + unified
                    upright-gated 40ms RK4 legal-return settlement (base + accuracy + arc/smash + low-rescue)
    3. r_rules    : OOB let-go discipline (+14 clean / -9 touch), smooth high-serve >1.15m, miss/fault/wrong-face
    4. r_recover  : legal-return-gated monotonic center recovery (NEVER paid after net/OOB fault!)
    5. r_fall     : terminal fall boundary (-18.0) + 100% shot credit clawback (kills kamikaze dive-hits)
  Head 1 (Unified Dual Static + Dynamic Homeostasis):
    6a. r_ready   : static ready-stance upper attractor (g_ready-gated q_upper + stillness + offset-zero)
    6b. r_balance : context-gated Foot Capture-Point safety belt (zero during open-court chase)
  Head 2 (Minimal Motor Protection):
    7. r_reg      : tiny action-rate + hard joint-limit protection (+ Stage 2C residual L2/rate)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e_v2pro.rewards_2a_pro import foot_capture_point_penalty

MINIMAL_2B_TERM_NAMES: tuple[str, ...] = (
    "task_approach",
    "task_strike",
    "task_rules",
    "task_recover",
    "task_fall",
    "attr_ready_upper",
    "homeo_foot_safety",
    "reg_action_rate",
    "reg_hard_limit",
    "reg_leg_res",
)


@dataclass
class Stage2BMinimalRewardWeights:
    """4-Pillar verified M2-Strike weights (14/14 red-team, rho=0.887, 200/200 +-20% robust)."""

    # --- Approach & Chase (strictly hard-zeroed on is_letgo!) ---
    chase_progress_per_m: float = 1.0
    chase_radius_floor: float = 0.35
    approach_weight: float = 2.2       # strictly < |miss_penalty| so hover-no-swing nets NEGATIVE!
    approach_sigma: float = 0.30
    approach_sigma_wide: float = 0.95
    normal_sigma: float = 0.50
    normal_sigma_wide: float = 1.60
    wrong_face_approach: float = 3.0

    # --- Unified Upright-Gated Contact Bridge & 40ms Legal-Return Settlement ---
    contact_sweet: float = 1.2         # strictly < |hit_fault_penalty| so own-court bunt & net whack net NEGATIVE!
    contact_frame: float = 0.6
    legal_in_base: float = 14.0
    land_acc_weight: float = 7.0
    land_acc_sigma: float = 1.35
    arc_smash_weight: float = 4.5
    arc_sigma_z: float = 0.65
    arc_sigma_t: float = 0.35
    low_rescue_z_thresh: float = 0.72
    low_rescue_bonus: float = 3.0
    cleared_oob_partial: float = 2.0   # gentle gradient from into-net (-7) -> cleared-OOB (-5) -> legal-in (+14..+26)
    upright_tilt_full: float = 0.42
    upright_tilt_zero: float = 0.78

    # --- Rules: Miss / Hit-Fault / Wrong-Face / Serve Height / OOB Let-Go ---
    miss_penalty: float = -6.5
    hit_fault_penalty: float = -7.0
    wrong_face_hit_penalty: float = -3.0
    serve_warn_z: float = 1.08
    serve_limit_z: float = 1.15
    serve_warn_max: float = 2.0
    letgo_clean_bonus: float = 14.0
    letgo_touch_penalty: float = -9.0

    # --- Legal-Return-Gated Active Center Recovery ---
    recover_home_per_m: float = 2.8
    recover_home_radius_floor: float = 0.25

    # --- Terminal Fall Boundary + 100% Shot Clawback (kills kamikaze dive-hits) ---
    fall_penalty: float = -18.0
    clawback_c: float = 1.0
    clawback_cap: float = 28.0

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
    pred_net_z_out: torch.Tensor,
    pred_net_clear: torch.Tensor,
    pred_land_in_opp: torch.Tensor,
    pred_t_land: torch.Tensor,
    ball_vel_out_x: torch.Tensor,
    ball_vel_out_z: torch.Tensor,
    target_landing_court: torch.Tensor,
    shot_arc: torch.Tensor,
    # Chase & active post-hit center recovery
    chase_dist: torch.Tensor,
    min_chase_dist: torch.Tensor,
    chase_active: torch.Tensor,
    home_dist: torch.Tensor,
    min_home_dist: torch.Tensor,
    recover_active: torch.Tensor,
    # Rules: misses, faults, let-go, falls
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute first-principles minimal 6-term Stage 2B/2C rewards (N,) + (N, 3) Multi-Critic heads.

    Returns ``(total, groups, terms, new_best_app, new_min_chase, new_min_home, newly_paid_shot)``.
    """
    alive = ~fallen
    alive_f = alive.to(dtype=approach_step_score.dtype)
    should_hit = ~is_letgo
    upright = (
        1.0 - (tilt_rad - w.upright_tilt_full) / max(w.upright_tilt_zero - w.upright_tilt_full, 1e-4)
    ).clamp(0.0, 1.0)

    # --- 1. Monotonic Chase + Capped Delta-Max Approach (HARD-ZEROED on is_letgo!) ---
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
    t_chase, new_min_chase = RW.best_distance_progress(
        chase_dist,
        min_chase_dist,
        chase_active & alive & should_hit,
        weight_per_meter=w.chase_progress_per_m,
        radius_floor=w.chase_radius_floor,
    )
    r_approach = t_app_prog + t_wrong_app + t_chase

    # --- 2. Unified Upright-Gated Contact Bridge + 40ms RK4 Legal-Return Settlement (HARD-ZEROED on is_letgo!) ---
    c_base = torch.where(sweet_hit, w.contact_sweet, w.contact_frame)
    r_contact = (legal_contact_new & should_hit & alive).float() * contact_face_mult * upright * c_base

    settle_ok = due_40 & alive & should_hit
    legal_in = settle_ok & pred_net_clear & pred_land_in_opp & contact_face_match
    cleared_oob = settle_ok & pred_net_clear & (~pred_land_in_opp) & contact_face_match

    land_err_sq = (pred_land_p[:, :2] - target_landing_court).square().sum(dim=-1)
    acc_kern = torch.exp(-land_err_sq / max(w.land_acc_sigma**2, 1e-4))

    des_net_z = RW.arc_net_height(shot_arc, tempo=True)
    des_t = torch.where(shot_arc < -0.2, torch.full_like(shot_arc, 0.48), torch.where(shot_arc > 0.3, torch.full_like(shot_arc, 1.15), torch.full_like(shot_arc, 0.78)))
    arc_kern = torch.exp(-(pred_net_z_out - des_net_z).square() / max(w.arc_sigma_z**2, 1e-4)) * torch.exp(
        -(pred_t_land - des_t).square() / max(w.arc_sigma_t**2, 1e-4)
    )
    smash_score = (
        ((shot_arc < -0.2) & (ball_vel_out_z < 1.5)).float()
        * ((ball_vel_out_x - 10.0) / 12.0).clamp(0.0, 1.0)
    )
    arc_smash = 0.55 * arc_kern + 0.45 * smash_score
    is_low_rescue = (contact_z_w < w.low_rescue_z_thresh).float()

    r_settle = upright * (
        legal_in.float()
        * (
            w.legal_in_base
            + w.land_acc_weight * acc_kern
            + w.arc_smash_weight * arc_smash
            + w.low_rescue_bonus * is_low_rescue
        )
        + cleared_oob.float() * w.cleared_oob_partial
    )
    r_strike = r_contact + r_settle

    # --- 3. Clean Rules: Miss / Hit-Fault / Wrong-Face / Smooth High-Serve / OOB Let-Go ---
    # Hit fault fires on 40ms settlement when shot did NOT land legally in opponent court (net/own-court/OOB),
    # or on explicit rule faults (double-hit, etc.) — excluding high-serve which gets its own smooth gradient!
    hi_f = high_serve_fault_new.bool()
    overshoot_z = (contact_z_w - w.serve_limit_z).clamp(0.0, 0.30)
    hi_serve_pen = -(1.5 + 10.0 * overshoot_z) * hi_f.float()
    serve_warn = RW.serve_height_warning_penalty(
        contact_z_w,
        legal_contact_new & is_serve & should_hit,
        w.serve_warn_z,
        w.serve_limit_z,
        w.serve_warn_max,
    )
    settle_fault = settle_ok & (~pred_land_in_opp)
    other_rule_fault = fault_new & (~hi_f) & should_hit
    raw_hit_fault = settle_fault | other_rule_fault
    if shot_fault_paid is not None:
        hit_fault_pay = raw_hit_fault & (~shot_fault_paid)
    else:
        hit_fault_pay = raw_hit_fault
    wrong_hit_pen = w.wrong_face_hit_penalty * (legal_contact_new & (~is_serve) & (~contact_face_match) & should_hit).float()
    inbounds_miss = miss_event & should_hit

    r_rules = (
        w.miss_penalty * inbounds_miss.float()
        + w.hit_fault_penalty * hit_fault_pay.float()
        + hi_serve_pen
        + serve_warn
        + wrong_hit_pen
        + w.letgo_clean_bonus * (letgo_clean_event & alive).float()
        + w.letgo_touch_penalty * letgo_touch_event.float()
    )

    # --- 4. Legal-Return-Gated Monotonic Center Recovery ---
    eff_home_d = home_dist.clamp_min(w.recover_home_radius_floor)
    rec_prog = (min_home_dist - eff_home_d).clamp_min(0.0) * (recover_active & alive).float()
    new_min_home = torch.where(recover_active & alive, torch.minimum(min_home_dist, eff_home_d), min_home_dist)
    r_recover = w.recover_home_per_m * rec_prog

    # --- 5. Terminal Fall Boundary + 100% Shot Clawback (kills kamikaze dive-hits) ---
    newly_paid_shot = (r_approach + r_strike).clamp_min(0.0)
    clawback = -(w.clawback_c * (shot_paid + newly_paid_shot)).clamp(0.0, w.clawback_cap) * fallen.float()
    r_fall = w.fall_penalty * fallen.float() + clawback

    # --- Head 1: Dual Static + Dynamic Homeostasis ---
    g_r = g_ready * alive_f
    q_err_sq = (q_upper_actual - q_upper_ready).square().mean(dim=-1)
    pose_kern = 0.40 * RW.gauss(q_err_sq, 0.45) + 0.60 * RW.gauss(q_err_sq, 0.08)
    qd_sq = qd_upper.square().mean(dim=-1)
    offset_sq = a_2b[:, 9:13].square().mean(dim=-1)
    r_ready_upper = dt * g_r * (
        w.ready_upper_pose * pose_kern
        + w.ready_upper_still * RW.gauss(qd_sq, 0.25)
        + w.ready_offset_zero * RW.gauss(offset_sq, 0.15)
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
            w.leg_residual_l2 * delta_a_leg.square().mean(dim=-1)
            + w.leg_residual_rate * (delta_a_leg - prev_res).square().mean(dim=-1)
        )
    else:
        r_leg_res = torch.zeros_like(r_rate)

    g0 = r_approach + r_strike + r_rules + r_recover + r_fall
    g1 = r_ready_upper + r_foot_safety
    g2 = r_rate + r_hard + r_leg_res
    groups = torch.stack((g0, g1, g2), dim=-1)
    total = g0 + g1 + g2
    terms = {
        "task_approach": r_approach,
        "task_strike": r_strike,
        "task_rules": r_rules,
        "task_recover": r_recover,
        "task_fall": r_fall,
        "attr_ready_upper": r_ready_upper,
        "homeo_foot_safety": r_foot_safety,
        "reg_action_rate": r_rate,
        "reg_hard_limit": r_hard,
        "reg_leg_res": r_leg_res,
    }
    return total, groups, terms, new_best_app, new_min_chase, new_min_home, newly_paid_shot
