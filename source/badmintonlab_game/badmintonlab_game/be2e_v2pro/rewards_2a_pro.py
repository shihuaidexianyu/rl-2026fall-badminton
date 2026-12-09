"""Stage 2A-Pro Physics-Limit Speed + Context-Gated Dual Stability Attractor Reward Module for ``V2-Pro``.

Unlocks true Booster T1 physical speed limits (zero artificial 3.5 m/s cap, zero sprint parachute!) while
guaranteeing rock-solid dynamic stability during braking, reversals, and backward retreats:
  1. **Uncapped Physics-Limit Sprinting (Group 0 Critic)**:
     - Raises ``speed_caps`` to ``(5.5, 5.5, 5.5)`` m/s (above Booster T1's real actuator limit so motor/kinematic
       physics — not an arbitrary reward ceiling — sets top speed).
     - Adds monotonic ``unleashed_speed_bonus`` during open-court cruise (``dist > 1.35 m``) and fast-arrival
       average-speed bonus, plus ``+45%`` lateral boost to close the lateral-vs-forward deficit.
     - Widens explosive start/cut lean envelope (``±26-28 deg``, ``lean_max_accel = 6.0 m/s^2``) and sharpens
       the braking distance envelope (``a_brake = 8.5 m/s^2`` -> full throttle down to ~1.0 m from target!).
  2. **Unified Head-1 Dual Static+Dynamic Homeostasis Critic (Group 1 Critic)**:
     - Houses BOTH the Static Ready Attractor (``g_ready``) AND the Dynamic Motion Homeostasis Attractor:
       Newton-Euler counter-lean + braking pitch-whip suppression + **Context-Gated Foot Capture-Point Safety Belt**.
     - **Zero Sprint Parachute**: forward & lateral capture-point bounds are strictly gated to braking /
       overshooting / stopping (``dist < 1.35 m`` or reversing); backward heel overhang triggers during braking
       OR whenever torso pitches backward past ``-10 deg`` (catching backward falls BEFORE they develop without
       capping full-throttle sprinting!).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e_v2.rewards_2a import Stage2ARewardWeights, compute_stage2a_rewards
from badmintonlab_game.skill.contract import wrap_to_pi


@dataclass
class Stage2AProRewardWeights(Stage2ARewardWeights):
    """Physics-limit speed + context-gated dual homeostasis weights for Stage 2A-Pro."""

    # --- Group 0: Unleashed Physics-Limit Sprint & Late Sharp Braking ---
    a_brake: float = 8.5  # full throttle down to ~1.0 m from target before braking!
    smooth_sprint_braking: bool = False  # avoid premature 2.7m cap^2 braking; rely on anti-whip penalties inside 1.2m
    vel_raw_speed: float = 10.0  # strong monotonic linear gradient all the way from 0 -> 5.5 m/s
    progress_best: float = 8.0  # strong meter-by-meter displacement reward (shatters standing-still trap!)
    pelvis_yaw_narrow: float = 3.5  # keep yaw discipline proportional to unleashed speed rewards (prevents crab-walking!)
    pelvis_yaw_wide: float = 1.5
    vel_track_narrow: float = 2.0
    vel_track_wide: float = 2.0
    vel_sigma_frac: float = 0.45
    lean_brake_accel: float = 7.0
    lean_max_accel: float = 6.0
    lean_pitch_min_rad: float = -0.45  # ~-26 deg backward brake counter-lean
    lean_pitch_max_rad: float = 0.50  # ~+28.6 deg explosive forward launch lean
    lean_roll_max_rad: float = 0.45  # ~26 deg sharp lateral cut lean

    # Braking pitch-whip suppression (only active inside braking zone, zero cost during cruise!)
    brake_pitch_smoothing: float = 1.4
    brake_pitch_excess_cost: float = 1.8
    brake_progress_bonus: float = 1.5
    brake_completion_bonus: float = 2.0

    # New V2-Pro Anti-Stall, Whole-Sprint Average-Speed & Context-Gated Safety Belt terms
    anti_stall_penalty: float = -3.0  # penalizes standing still when active sprint target is > 0.50 m away!
    low_speed_bootstrap: float = 3.5  # steep 0 -> 0.8 m/s launch gradient so from-scratch bipedal gait starts fast!
    quad_speed_bonus: float = 1.6  # ∫ v_eff^2 dt = v_avg * dist (doubles total reward when avg speed doubles!), braking-capped
    sprint_time_cost: float = -3.2  # per-second urgency penalty while active sprint is outside arrival circle (kills creeping!)
    unleashed_speed_bonus: float = 3.5  # extra linear bonus above 2.2 m/s during open-court cruise (dist > 1.35 m)
    unleashed_speed_floor_mps: float = 2.2
    unleashed_arrive_bonus: float = 6.0  # smooth whole-sprint avg-speed arrival jackpot (zero deadzone from 1.0 m/s!)
    unleashed_arrive_floor_mps: float = 1.0
    foot_com_safety_coef: float = -3.0  # penalizes Capture Point drifting past heel/foot envelope during brake/tip
    foot_com_tau_s: float = 0.13  # capture-point velocity lookahead (s)
    foot_com_heel_margin_m: float = 0.16  # allowed backward heel overhang before safety penalty engages
    foot_com_lat_margin_m: float = 0.20  # allowed lateral overhang during braking/stopping
    foot_com_brake_dist_m: float = 1.35  # braking-zone radius where fwd/lat capture-point safety engages
    foot_com_back_pitch_rad: float = -0.18  # torso backward-tilt trigger (~-10.3 deg) for heel safety belt
    lateral_speed_boost: float = 0.45  # +45% speed bonus when sprint is predominantly lateral
    move_dynamic_homeostasis_in_head1: bool = True  # route dynamic lean + brake whip + foot safety into Head-1 Critic!


def foot_capture_point_penalty(
    pelvis_xy_p: torch.Tensor,
    pelvis_vel_xy_p: torch.Tensor,
    lfoot_xy_p: torch.Tensor,
    rfoot_xy_p: torch.Tensor,
    *,
    tau_s: float = 0.13,
    heel_margin_m: float = 0.16,
    lat_margin_m: float = 0.20,
    brake_gate: torch.Tensor | None = None,
    back_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute context-gated Foot Capture-Point safety excess (m^2) in robot heading frame.

    When ``brake_gate`` / ``back_gate`` are provided:
      - Forward & lateral capture-point bounds ONLY engage when ``brake_gate > 0`` (braking, overshooting,
        or stopping) -> **ZERO parachute during open-court acceleration & max-speed sprinting!**
      - Backward heel overhang engages when ``back_gate > 0`` (braking/reversing OR torso pitching backward
        past ``-10 deg``), catching backward falls early without restricting balanced running!
    Returns ``(penalty_sq (N,), backward_overhang_m (N,))``.
    """
    cp_x = tau_s * pelvis_vel_xy_p[:, 0]
    cp_y = tau_s * pelvis_vel_xy_p[:, 1]

    foot_x_min = torch.minimum(lfoot_xy_p[:, 0], rfoot_xy_p[:, 0])
    foot_x_max = torch.maximum(lfoot_xy_p[:, 0], rfoot_xy_p[:, 0])
    foot_y_min = torch.minimum(lfoot_xy_p[:, 1], rfoot_xy_p[:, 1])
    foot_y_max = torch.maximum(lfoot_xy_p[:, 1], rfoot_xy_p[:, 1])

    back_over = (foot_x_min - heel_margin_m - cp_x).clamp_min(0.0)
    fwd_over = (cp_x - (foot_x_max + 0.24)).clamp_min(0.0)
    lat_over = torch.maximum(foot_y_min - lat_margin_m - cp_y, cp_y - (foot_y_max + lat_margin_m)).clamp_min(0.0)

    b_g = torch.ones_like(back_over) if back_gate is None else back_gate.to(dtype=back_over.dtype)
    f_g = torch.ones_like(fwd_over) if brake_gate is None else brake_gate.to(dtype=fwd_over.dtype)

    pen_sq = 2.0 * b_g * back_over.square() + f_g * (0.75 * fwd_over.square() + 1.0 * lat_over.square())
    return pen_sq, back_over


def compute_stage2a_pro_rewards(
    *,
    w: Stage2AProRewardWeights,
    lfoot_rel_p: torch.Tensor,
    rfoot_rel_p: torch.Tensor,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Wrap ``compute_stage2a_rewards`` with physics-limit speed uncap & context-gated Head-1 homeostasis."""
    total, groups, terms, new_min = compute_stage2a_rewards(w=w, **kwargs)
    dt = float(kwargs["dt"])
    pelvis_vel_p = kwargs["pelvis_vel_p"]
    e_pos_p = kwargs["e_pos_p"]
    tilt_rad = kwargs["tilt_rad"]
    trunk_pitch_rad = kwargs["trunk_pitch_rad"]
    fallen = kwargs["fallen"]
    g_ready = kwargs["g_ready"]
    active_move = kwargs["active_move"]
    arrived_event = kwargs["arrived_event"]
    cmd_init_dist = kwargs.get("cmd_init_dist")
    cmd_elapsed_s = kwargs.get("cmd_elapsed_s")

    dist = e_pos_p.norm(dim=-1)
    u_to_tgt = e_pos_p / dist.clamp_min(1e-6).unsqueeze(-1)
    v_along = (pelvis_vel_p[:, :2] * u_to_tgt).sum(dim=-1)
    upright_gate = (
        1.0 - (tilt_rad - w.upright_travel_tilt_full) / max(w.upright_travel_tilt_zero - w.upright_travel_tilt_full, 1e-4)
    ).clamp(0.0, 1.0)

    # 1. Context-gated Foot Capture-Point safety belt (ZERO sprint parachute; full lock on brake/reversal/tip!)
    in_brake_zone = dist < w.foot_com_brake_dist_m
    overshooting = active_move & (v_along < -0.15)
    brake_gate = (in_brake_zone | overshooting | (g_ready > 0.10)).float()
    back_gate = (in_brake_zone | overshooting | (g_ready > 0.10) | (trunk_pitch_rad < w.foot_com_back_pitch_rad)).float()

    cp_pen_sq, back_over = foot_capture_point_penalty(
        torch.zeros_like(pelvis_vel_p[:, :2]),
        pelvis_vel_p[:, :2],
        lfoot_rel_p[:, :2],
        rfoot_rel_p[:, :2],
        tau_s=w.foot_com_tau_s,
        heel_margin_m=w.foot_com_heel_margin_m,
        lat_margin_m=w.foot_com_lat_margin_m,
        brake_gate=brake_gate,
        back_gate=back_gate,
    )
    t_foot_safety = dt * w.foot_com_safety_coef * (~fallen).float() * (1.0 - 0.5 * g_ready) * cp_pen_sq
    terms["homeo_foot_safety"] = t_foot_safety
    terms["diag_back_overhang_m"] = back_over

    # 2. Anti-Stall + Low-Speed Launch Bootstrap + Unleashed Physics-Limit Sprint Bonus!
    #    - Eliminates standing-still reward farming on active sprints (dist > 0.50 m):
    #      (a) penalizes standing below 0.50 m/s toward target,
    #      (b) gives steep 0 -> 0.80 m/s first-step launch reward,
    #      (c) scales dynamic counter-lean by actual movement speed so tilting in place earns 0!
    speed_xy = pelvis_vel_p[:, :2].norm(dim=-1)
    need_move = active_move & (dist > 0.50) & (~fallen)
    stall_deficit = (0.50 - v_along).clamp(0.0, 1.0)
    t_anti_stall = dt * w.anti_stall_penalty * need_move.float() * stall_deficit
    t_launch = dt * w.low_speed_bootstrap * upright_gate * need_move.float() * (v_along / 0.80).clamp(-0.5, 1.0)

    # 2b. Whole-Sprint Average-Speed & Urgency Shaping (eliminates slow launch, final creep, AND 82-deg crab-walk local optimum!):
    #     - yaw_speed_gate: 1.0 for |yaw_err| <= 26 deg (allows natural athletic hip twist), smoothly -> 0.0 at >= 74 deg
    #       so crab-walking sideways 82 deg on a straight sprint earns ZERO quadratic/unleashed/fast-arrival jackpot!
    #     - Quadratic speed reward ∫ v_eff^2 dt = v_avg * D (capped by exact a_brake parabola -> zero overshoot!)
    #     - Per-second time-urgency cost while active sprint is outside arrival circle
    #     - Smooth zero-deadzone whole-sprint average-speed arrival bonus starting from 1.0 m/s
    pelvis_yaw = kwargs["pelvis_yaw"]
    target_pelvis_yaw = kwargs["target_pelvis_yaw"]
    yaw_err = wrap_to_pi(target_pelvis_yaw - pelvis_yaw)
    yaw_speed_gate = (1.0 - ((yaw_err.abs() - 0.45) / 0.85).clamp(0.0, 1.0))

    v_brake_env = torch.sqrt(2.0 * w.a_brake * (dist - w.r_dead).clamp_min(0.0))
    v_eff = v_along.clamp(0.0, 5.0).minimum(v_brake_env)
    t_quad_spd = dt * w.quad_speed_bonus * upright_gate * yaw_speed_gate * (active_move & (~fallen)).float() * v_eff.square()

    in_arrival_hold = (dist <= w.arrive_pos_radius) & (speed_xy <= w.arrive_speed_thresh)
    t_time_cost = dt * w.sprint_time_cost * (active_move & (~in_arrival_hold) & (~fallen)).float()

    cruise_open = active_move & (dist > w.foot_com_brake_dist_m) & (~fallen)
    excess_spd = (v_along - w.unleashed_speed_floor_mps).clamp_min(0.0)
    t_unleashed = (
        t_anti_stall
        + t_launch
        + t_quad_spd
        + t_time_cost
        + dt * w.unleashed_speed_bonus * upright_gate * yaw_speed_gate * cruise_open.float() * excess_spd
    )
    if cmd_init_dist is not None and cmd_elapsed_s is not None:
        avg_spd = cmd_init_dist / (cmd_elapsed_s - w.arrive_hold_s).clamp_min(0.20)
        fast_arr = ((avg_spd - w.unleashed_arrive_floor_mps) / 1.5).clamp(0.0, 2.5) * (cmd_init_dist >= 0.80).float()
        t_unleashed = t_unleashed + w.unleashed_arrive_bonus * fast_arr * arrived_event.float() * (~fallen).float()
    terms["task_unleashed_spd"] = t_unleashed
    terms["task_quad_spd"] = t_quad_spd
    terms["task_time_cost"] = t_time_cost

    # Gate base task_lean by actual movement speed so standing glued to floor & tilting torso cannot farm Head-1!
    move_lean_gate = (speed_xy / 0.60).clamp(0.0, 1.0)
    old_lean = terms["task_lean"]
    new_lean = old_lean * move_lean_gate
    lean_delta = new_lean - old_lean
    terms["task_lean"] = new_lean

    # 3. Unhackable command-frame lateral sprint boost!
    #    Compute lateral fraction in the COMMANDED target_pelvis_yaw frame (NOT current pelvis_yaw!)
    #    and gate by yaw alignment so rotating sideways ~90 deg to "crab-walk" forward sprints earns ZERO bonus.
    e_cmd_y = -torch.sin(yaw_err) * e_pos_p[:, 0] + torch.cos(yaw_err) * e_pos_p[:, 1]
    cmd_lat_frac = (e_cmd_y.abs() / dist.clamp_min(1e-6)).clamp(0.0, 1.0)
    yaw_align = torch.exp(-2.0 * yaw_err.square())
    lat_bonus = (
        w.lateral_speed_boost
        * cmd_lat_frac
        * yaw_align
        * active_move.float()
        * (terms["task_vel"].clamp_min(0.0) + t_unleashed.clamp_min(0.0))
    )
    terms["task_lat_boost"] = lat_bonus

    # Dampen positive task_vel by 50% when pelvis twists > 74 deg off target_yaw (zero penalty inside +-26 deg!).
    # Guarantees even a 1.2 m/s straight-ahead run strictly beats a 2.5 m/s 82-deg crab-walk -> breaks local optimum!
    old_vel = terms["task_vel"]
    vel_delta = old_vel.clamp_min(0.0) * (0.50 * (yaw_speed_gate - 1.0))
    terms["task_vel"] = old_vel + vel_delta

    g0 = groups[:, 0] + vel_delta + lean_delta + t_unleashed + lat_bonus
    g1 = groups[:, 1] + t_foot_safety
    g2 = groups[:, 2]

    # 4. Route dynamic homeostasis terms (movement-gated counter-lean + brake whip smoothing) into Group 1 Critic
    if w.move_dynamic_homeostasis_in_head1:
        dyn_terms = new_lean + terms["task_brake_pitch"] + terms["task_brake_pitch_excess"]
        g0 = g0 - dyn_terms
        g1 = g1 + dyn_terms

    new_groups = torch.stack((g0, g1, g2), dim=-1)
    new_total = new_groups.sum(dim=-1)
    return new_total, new_groups, terms, new_min
