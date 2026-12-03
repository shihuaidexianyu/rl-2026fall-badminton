"""Pure-PyTorch 3-Head Multi-Critic reward computation for ``be2e_v2`` Stage 2B (upper-body hitting + 4D offset).

Zero Isaac Sim imports and strictly zero Sim2Real penalties (no torque, power, air-time, foot-slip, or
``q_target`` overshoot penalty). Reuses verified hitting primitives from ``be2e.rewards``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import rewards as RW

STAGE2B_GROUP_NAMES: tuple[str, ...] = ("task", "attractor", "reg")
STAGE2B_TERM_NAMES: tuple[str, ...] = (
    "task_approach",
    "task_wrong_face",
    "task_contact",
    "task_hit_quality",
    "task_out_prog",
    "task_land_acc",
    "task_arc",
    "task_net_land",
    "task_legal_return",
    "task_chase",
    "task_fault",
    "task_fall",
    "attr_upper_pose",
    "attr_upper_still",
    "attr_offset_zero",
    "reg_action_rate",
    "reg_hard_limit",
    "reg_leg_res",
)


@dataclass
class Stage2BRewardWeights:
    """Three-group additive reward weights matching ``MultiCriticPPO`` heads ``(task, attractor, reg)``."""

    # Group 0: Task (symmetric FH/BH approach, contact, 40 ms RK4 placement/arc, serve legality, chase, faults)
    approach_weight: float = 8.0
    approach_sigma: float = 0.30
    approach_sigma_wide: float = 0.95
    normal_sigma: float = 0.50
    normal_sigma_wide: float = 1.60
    wrong_face_approach: float = 4.0
    wrong_face_hit_penalty: float = -2.5
    wrong_face_reward_scale: float = 0.0

    contact_sweet: float = 3.0
    contact_frame: float = 1.5
    hit_center_bonus: float = 1.5
    hit_normal_bonus: float = 2.0
    collider_half_y: float = 0.07
    collider_half_z: float = 0.10

    out_progress: float = 2.5
    net_clear_bonus: float = 3.0
    land_in_bonus: float = 4.5
    legal_return_bonus: float = 0.0
    receive_accuracy_scale: float = 1.0
    land_acc_exp: float = 7.0
    land_acc_lin: float = 0.5
    land_acc_sigma: float = 1.35
    arc_match: float = 2.5
    arc_sigma_z: float = 0.65
    arc_sigma_t: float = 0.30
    smash_bonus_weight: float = 3.0

    chase_progress_per_m: float = 1.8
    chase_radius_floor: float = 0.35

    miss_penalty: float = -4.5
    fault_penalty: float = -4.0
    serve_legal_contact_bonus: float = 2.5
    serve_warn_z: float = 1.08
    serve_limit_z: float = 1.15
    serve_warn_max: float = 2.0
    fall_penalty: float = -6.0
    clawback_c: float = 0.8
    clawback_cap: float = 10.0

    # Group 1: Ready Attractor (strictly gated by g_ready * (~fallen))
    ready_upper_pose: float = 3.5
    ready_upper_still: float = 1.0
    ready_offset_zero: float = 2.0

    # Group 2: Light Regularization (zero torque/power/q_target Sim2Real penalties)
    action_rate: float = -0.02
    hard_limit_q: float = -0.30
    hard_limit_margin_frac: float = 0.04
    leg_residual_l2: float = -0.35
    leg_residual_rate: float = -0.08


def compute_stage2b_rewards(
    *,
    w: Stage2BRewardWeights,
    dt: float,
    # Approach & contact (precomputed over 1 ms substeps)
    approach_step_score: torch.Tensor,
    wrong_face_score: torch.Tensor,
    required_stroke_active: torch.Tensor,
    in_approach_window: torch.Tensor,
    best_approach_kern: torch.Tensor,
    legal_contact_new: torch.Tensor,
    sweet_hit: torch.Tensor,
    contact_local_yz: torch.Tensor,
    contact_face_score: torch.Tensor,
    contact_face_mult: torch.Tensor,
    contact_face_match: torch.Tensor,
    is_serve: torch.Tensor,
    contact_z_w: torch.Tensor,
    # 40 ms post-contact RK4 settlement (masked by due_40)
    due_40: torch.Tensor,
    hit_x: torch.Tensor,
    pred_land_p: torch.Tensor,
    pred_net_y_out: torch.Tensor,
    pred_net_z_out: torch.Tensor,
    pred_crossed_out: torch.Tensor,
    pred_net_clear: torch.Tensor,
    pred_land_in_opp: torch.Tensor,
    pred_t_land: torch.Tensor,
    ball_vel_out_x: torch.Tensor,
    ball_vel_out_z: torch.Tensor,
    target_landing_court: torch.Tensor,
    shot_arc: torch.Tensor,
    # Chase progress
    chase_dist: torch.Tensor,
    min_chase_dist: torch.Tensor,
    chase_active: torch.Tensor,
    # Faults, misses, falls
    miss_event: torch.Tensor,
    fault_new: torch.Tensor,
    high_serve_fault_new: torch.Tensor | None = None,
    fallen: torch.Tensor = None,
    shot_paid: torch.Tensor = None,
    # Ready attractor & regularization
    g_ready: torch.Tensor,
    q_upper_actual: torch.Tensor,
    q_upper_ready: torch.Tensor,
    qd_upper: torch.Tensor,
    a_2b: torch.Tensor,
    prev_a_2b: torch.Tensor,
    hard_limit_excess_upper: torch.Tensor,
    bridge_scale: float = 1.0,
    delta_a_leg: torch.Tensor | None = None,
    prev_delta_a_leg: torch.Tensor | None = None,
    hard_limit_excess_leg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scalar sum, ``(N, 3)`` Multi-Critic head rewards, term dict, updated trackers & newly paid shot credit.

    Returns ``(total_reward, reward_groups, terms, new_best_approach, new_min_chase_dist, newly_paid_shot)``.
    """
    alive = ~fallen
    alive_f = alive.to(dtype=approach_step_score.dtype)

    # --- Group 0: Task ---
    app_w = float(w.approach_weight) * float(bridge_scale)
    t_approach, new_best_app = RW.best_score_progress(
        active=in_approach_window & alive,
        score=approach_step_score,
        best=best_approach_kern,
        contact_now=legal_contact_new,
        contact_score=contact_face_score,
        weight=app_w,
    )
    t_wrong_face = RW.wrong_face_approach_penalty(
        wrong_face_score,
        required_stroke_active,
        in_approach_window & alive,
        weight=w.wrong_face_approach,
        dt=dt,
    )

    c_base = torch.where(sweet_hit, w.contact_sweet, w.contact_frame)
    t_contact = legal_contact_new.float() * contact_face_mult * c_base
    t_contact = t_contact + (legal_contact_new & is_serve).float() * w.serve_legal_contact_bonus
    new_rec_hit = legal_contact_new & (~is_serve)
    wrong_hit = new_rec_hit & (~contact_face_match)
    t_contact = t_contact + w.wrong_face_hit_penalty * wrong_hit.float()

    t_hit_quality = RW.hit_quality_bonus(
        contact_local_yz,
        contact_face_score,
        legal_contact_new & contact_face_match,
        center_weight=w.hit_center_bonus,
        normal_weight=w.hit_normal_bonus,
        half_y=w.collider_half_y,
        half_z=w.collider_half_z,
    )

    due_f = (due_40 & alive).float()
    out_w = float(w.out_progress) * float(bridge_scale)
    t_out_prog = (
        due_f
        * out_w
        * contact_face_mult
        * RW.out_progress_reward(
            hit_x,
            pred_land_p[:, 0],
            pred_net_y_out,
            pred_net_z_out,
            ball_vel_out_x,
            pred_crossed_out,
            weight=1.0,
        )
    )
    la_raw = RW.landing_accuracy_reward(
        pred_land_p[:, :2],
        target_landing_court,
        pred_net_clear,
        w_exp=w.land_acc_exp,
        w_lin=w.land_acc_lin,
        sigma=w.land_acc_sigma,
    )
    if w.receive_accuracy_scale != 1.0:
        la_raw = torch.where(is_serve, la_raw, w.receive_accuracy_scale * la_raw)
    t_land_acc = due_f * torch.where(la_raw > 0.0, la_raw * contact_face_mult, la_raw)
    t_arc = (
        due_f
        * contact_face_mult
        * RW.tempo_arc_match_reward(
            pred_net_z_out,
            pred_t_land,
            ball_vel_out_z,
            contact_z_w,
            shot_arc,
            pred_net_clear,
            pred_land_in_opp,
            weight=w.arc_match,
            smash_weight=w.smash_bonus_weight,
            sigma_z=w.arc_sigma_z,
            sigma_t=w.arc_sigma_t,
        )
    )
    t_net_land = due_f * contact_face_mult * (
        w.net_clear_bonus * pred_net_clear.float() + w.land_in_bonus * pred_land_in_opp.float()
    )
    legal_return = due_40 & alive & ~is_serve & ~fault_new & pred_net_clear & pred_land_in_opp
    t_legal_return = w.legal_return_bonus * legal_return.float()

    chase_ev, new_min_chase = RW.best_distance_progress(
        chase_dist,
        min_chase_dist,
        chase_active & alive,
        weight_per_meter=w.chase_progress_per_m,
        radius_floor=w.chase_radius_floor,
    )
    t_chase = chase_ev

    serve_warn = RW.serve_height_warning_penalty(
        contact_z_w,
        legal_contact_new & is_serve,
        w.serve_warn_z,
        w.serve_limit_z,
        w.serve_warn_max,
    )
    if high_serve_fault_new is not None:
        # Smooth height-lowering gradient for >1.15 m serve touches (-1.0 at 1.15 m down to -3.8 at 1.43 m),
        # strictly less harsh than miss (-4.5) so RL lowers z_c smoothly into <=1.15 m instead of avoiding contact.
        hi_f = high_serve_fault_new.bool()
        other_fault_new = fault_new & (~hi_f)
        overshoot = (contact_z_w - w.serve_limit_z).clamp(0.0, 0.30)
        hi_pen = -(1.0 + 9.0 * overshoot) * hi_f.float()
        t_fault = w.miss_penalty * miss_event.float() + w.fault_penalty * other_fault_new.float() + hi_pen + serve_warn
    else:
        t_fault = w.miss_penalty * miss_event.float() + w.fault_penalty * fault_new.float() + serve_warn

    newly_paid_shot = (
        t_approach + t_contact + t_hit_quality + t_out_prog + t_land_acc + t_arc + t_net_land + t_legal_return
    ).clamp_min(0.0)
    clawback = -(w.clawback_c * (shot_paid + newly_paid_shot)).clamp(0.0, w.clawback_cap) * fallen.float()
    t_fall = w.fall_penalty * fallen.float() + clawback

    # --- Group 1: Ready Attractor (strictly multiplied by g_ready * (~fallen)) ---
    g_r = g_ready * alive_f
    q_err_sq = (q_upper_actual - q_upper_ready).square().mean(dim=-1)
    pose_kern = 0.40 * RW.gauss(q_err_sq, 0.45) + 0.60 * RW.gauss(q_err_sq, 0.08)
    a_upper_pose = dt * w.ready_upper_pose * g_r * pose_kern

    qd_rms_sq = qd_upper.square().mean(dim=-1)
    a_upper_still = dt * w.ready_upper_still * g_r * RW.gauss(qd_rms_sq, 0.25)

    offset_sq = a_2b[:, 9:13].square().mean(dim=-1)
    a_offset_zero = dt * w.ready_offset_zero * g_r * RW.gauss(offset_sq, 0.15)

    # --- Group 2: Light Regularization ---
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

    g_task = (
        t_approach
        + t_wrong_face
        + t_contact
        + t_hit_quality
        + t_out_prog
        + t_land_acc
        + t_arc
        + t_net_land
        + t_legal_return
        + t_chase
        + t_fault
        + t_fall
    )
    g_attr = a_upper_pose + a_upper_still + a_offset_zero
    g_reg = r_rate + r_hard + r_leg_res

    reward_groups = torch.stack((g_task, g_attr, g_reg), dim=-1)
    total_reward = g_task + g_attr + g_reg
    terms = {
        "task_approach": t_approach,
        "task_wrong_face": t_wrong_face,
        "task_contact": t_contact,
        "task_hit_quality": t_hit_quality,
        "task_out_prog": t_out_prog,
        "task_land_acc": t_land_acc,
        "task_arc": t_arc,
        "task_net_land": t_net_land,
        "task_legal_return": t_legal_return,
        "task_chase": t_chase,
        "task_fault": t_fault,
        "task_fall": t_fall,
        "attr_upper_pose": a_upper_pose,
        "attr_upper_still": a_upper_still,
        "attr_offset_zero": a_offset_zero,
        "reg_action_rate": r_rate,
        "reg_hard_limit": r_hard,
        "reg_leg_res": r_leg_res,
    }
    return total_reward, reward_groups, terms, new_best_app, new_min_chase, newly_paid_shot
