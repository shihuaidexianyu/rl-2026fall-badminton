"""Stage 2B-Pro & 2C-Pro Upgraded Striking, Recovery, and Let-Go Reward Module for ``V2-Pro``.

Upgrades ``be2e_v2.rewards_2b`` with four clinically motivated additions:
  1. **Active Post-Hit Center Recovery Progress (``task_recover_home``)**:
     Rewards monotonic best-distance progress back toward ``home_xy`` immediately after striking
     (cures legacy V2's ``-0.41 m`` passive standing after hitting!).
  2. **Height-Stratified Quality Bonus (``task_height_quality``)**:
     - Low tight-net rescues (``z_contact < 0.72 m``): rewards clean net-clearing legal returns.
     - High overhead attacks (``z_contact > 1.45 m`` and ``shot_arc < -0.2``): rewards high outgoing
       forward velocity + downward smash angle landing in opponent court.
  3. **OOB / Net-Fault Emergency Let-Go Discipline (``task_letgo_iq``)**:
     On deliberate OOB/net let-go feeds (10% of receives), rewards braking cleanly without touching
     the shuttle and strongly penalizes touching an illegal incoming ball.
  4. **Context-Gated Foot Capture-Point Safety Belt (Head-1 Critic)**:
     Keeps foot-CoM stability protected during strike braking and backward tip-over without adding
     any speed parachute during open-court chases!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e_v2.rewards_2b import Stage2BRewardWeights

from .rewards_2a_pro import foot_capture_point_penalty


@dataclass
class Stage2BProRewardWeights(Stage2BRewardWeights):
    """Upgraded V2-Pro Stage 2B/2C weights adding active recovery, height-stratified quality, and let-go IQ."""

    # 1. Active post-hit center recovery progress (m -> reward)
    recover_home_per_m: float = 2.2
    recover_home_radius_floor: float = 0.25

    # 2. Height-stratified contact quality bonuses (paid on 40 ms RK4 settlement!)
    low_rescue_z_thresh: float = 0.72
    low_rescue_bonus: float = 2.5
    high_attack_z_thresh: float = 1.45
    high_attack_arc_thresh: float = -0.20
    high_attack_bonus: float = 2.5

    # 3. OOB / Net-fault let-go discipline
    letgo_clean_bonus: float = 2.0
    letgo_touch_penalty: float = -4.0

    # 4. Context-gated Head-1 Foot Capture-Point safety belt (zero sprint parachute!)
    foot_com_safety_coef: float = -1.8
    foot_com_brake_dist_m: float = 1.25
    foot_com_back_pitch_rad: float = -0.18


def compute_stage2b_pro_additions(
    *,
    w: Stage2BProRewardWeights,
    dt: float,
    # Active center recovery
    home_dist: torch.Tensor,
    min_home_dist: torch.Tensor,
    recover_active: torch.Tensor,
    # Height-stratified 40ms settlement quality
    due_40: torch.Tensor,
    contact_z_w: torch.Tensor,
    shot_arc: torch.Tensor,
    pred_net_clear: torch.Tensor,
    pred_land_in_opp: torch.Tensor,
    ball_vel_out_x: torch.Tensor,
    ball_vel_out_z: torch.Tensor,
    # OOB / net let-go discipline
    letgo_clean_event: torch.Tensor,
    letgo_touch_event: torch.Tensor,
    # Context-gated Foot Capture-Point safety belt
    pelvis_vel_p: torch.Tensor,
    lfoot_rel_p: torch.Tensor,
    rfoot_rel_p: torch.Tensor,
    trunk_pitch_rad: torch.Tensor,
    anchor_dist: torch.Tensor,
    g_ready: torch.Tensor,
    fallen: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Return ``(delta_g0 (N,), delta_g1 (N,), extra_terms, updated_min_home_dist)``."""
    alive_f = (~fallen).float()

    # 1. Active post-hit center recovery progress (strictly monotonic best-so-far -> zero oscillation farming!)
    eff_d = home_dist.clamp_min(w.recover_home_radius_floor)
    rec_prog = (min_home_dist - eff_d).clamp_min(0.0) * recover_active.float() * alive_f
    new_min_home = torch.where(recover_active, torch.minimum(min_home_dist, eff_d), min_home_dist)
    t_recover = w.recover_home_per_m * rec_prog

    # 2. Height-stratified quality bonus on 40 ms RK4 settlement
    legal_in = due_40 & pred_net_clear & pred_land_in_opp & (~fallen)
    is_low_rescue = legal_in & (contact_z_w < w.low_rescue_z_thresh)
    is_high_atk = legal_in & (contact_z_w > w.high_attack_z_thresh) & (shot_arc < w.high_attack_arc_thresh)
    smash_speed_score = ((ball_vel_out_x - 8.0) / 10.0).clamp(0.0, 1.0) * (ball_vel_out_z < 0.5).float()
    t_height_q = w.low_rescue_bonus * is_low_rescue.float() + w.high_attack_bonus * is_high_atk.float() * (
        0.4 + 0.6 * smash_speed_score
    )

    # 3. OOB / net-fault let-go IQ
    t_letgo = (
        w.letgo_clean_bonus * letgo_clean_event.float() * alive_f
        + w.letgo_touch_penalty * letgo_touch_event.float()
    )

    # 4. Context-gated Foot Capture-Point safety belt (Group 1 Critic)
    in_brake = (anchor_dist < w.foot_com_brake_dist_m) | (g_ready > 0.10)
    back_gate = (in_brake | (trunk_pitch_rad < w.foot_com_back_pitch_rad)).float()
    cp_pen_sq, _ = foot_capture_point_penalty(
        torch.zeros_like(pelvis_vel_p[:, :2]),
        pelvis_vel_p[:, :2],
        lfoot_rel_p[:, :2],
        rfoot_rel_p[:, :2],
        brake_gate=in_brake.float(),
        back_gate=back_gate,
    )
    t_foot_cp = dt * w.foot_com_safety_coef * alive_f * (1.0 - 0.5 * g_ready) * cp_pen_sq

    delta_g0 = t_recover + t_height_q + t_letgo
    delta_g1 = t_foot_cp
    extra_terms = {
        "task_recover_home": t_recover,
        "task_height_quality": t_height_q,
        "task_letgo_iq": t_letgo,
        "homeo_foot_safety": t_foot_cp,
    }
    return delta_g0, delta_g1, extra_terms, new_min_home
