"""Pure-simulation Stage 2A reward primitives (zero Sim2Real penalties) and weighted stats tracker."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.skill.contract import wrap_to_pi

from .ready_anchor import READY_PITCH_RAD, READY_ROOT_Z


@dataclass
class Stage2ARewardWeights:
    """Three-group additive reward weights matching ``MultiCriticPPO`` heads ``(task, attractor, reg)``."""

    # Group 0: Task (sprint, brake, arrive, pelvis yaw, ground lunge height h)
    a_brake: float = 6.5
    r_dead: float = 0.02
    smooth_sprint_braking: bool = False
    vel_raw_speed: float = 6.5
    vel_perp_track: float = 1.2
    vel_track_narrow: float = 3.5
    vel_track_wide: float = 2.0
    vel_track_lin: float = 0.0
    vel_sigma_frac: float = 0.35
    vel_sigma_min: float = 0.30
    progress_best: float = 5.0
    pos_arrive: float = 2.0
    pos_sigma: float = 0.28
    stop_brake: float = 1.8
    stop_radius: float = 0.22
    stop_vel_sigma: float = 0.16
    stop_ang_sigma: float = 0.35
    arrive_hold_s: float = 0.25
    arrive_pos_radius: float = 0.16
    arrive_speed_thresh: float = 0.25
    arrive_yaw_thresh: float = 0.20
    arrive_height_thresh: float = 0.035
    arrive_bonus: float = 3.0
    arrive_speed_bonus: float = 6.0
    sprint_air_time: float = 6.0
    sprint_inertia_lean: float = 2.5
    lean_accel_tau: float = 0.35
    lean_brake_accel: float = 5.0
    lean_max_accel: float = 4.2
    lean_pitch_min_rad: float = -0.35
    lean_pitch_max_rad: float = 0.38
    lean_roll_max_rad: float = 0.35
    brake_pitch_smoothing: float = 0.0
    brake_progress_bonus: float = 0.0
    brake_completion_bonus: float = 0.0
    brake_pitch_excess_cost: float = 0.0
    brake_support_impulse_cost: float = 0.0
    brake_support_impulse_limit_bw: float = 1.50
    brake_support_impulse_linear_tail: bool = False
    pelvis_yaw_narrow: float = 2.2
    pelvis_yaw_wide: float = 0.8
    height_track: float = 1.6
    height_track_lunge_bonus: float = 4.4
    height_sigma: float = 0.06
    upright_travel_tilt_full: float = 0.65
    upright_travel_tilt_zero: float = 1.00
    fall_penalty: float = -6.0

    # Group 1: Ready-Stance Attractor (strictly gated by g_ready)
    ready_leg_pose: float = 2.5
    ready_stillness: float = 2.0
    ready_lean: float = 1.2
    ready_dual_support: float = 0.8
    ready_xy_pin: float = 3.0

    # Group 2: Light Regularization (only real q hard-stop margin + weak action_rate)
    action_rate: float = -0.04
    hard_limit_q: float = -2.0
    hard_limit_margin_frac: float = 0.04


def braking_pitch_rate_change(
    distance: torch.Tensor,
    previous_speed: torch.Tensor,
    speed: torch.Tensor,
    previous_pitch_rate: torch.Tensor,
    pitch_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Isolate sharp changes in body pitch rate when braking near the target."""
    braking = (distance < 1.20) & (previous_speed >= 0.55) & (speed < previous_speed - 0.025)
    return braking, (pitch_rate - previous_pitch_rate).abs()


def smooth_braking_reference(
    distance: torch.Tensor,
    speed_cap: torch.Tensor,
    peak_deceleration: float,
    stop_radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the speed and deceleration magnitude on a shared stopping envelope."""
    cap_sq = speed_cap.square()
    brake_length = (0.75 * cap_sq / peak_deceleration).clamp_min(1e-6)
    remaining = ((distance - stop_radius) / brake_length).clamp(0.0, 1.0)
    # Smoothstep in squared speed makes a = -0.5 d(v^2)/dd vanish at both transitions.
    speed = speed_cap * remaining * torch.sqrt(3.0 - 2.0 * remaining)
    deceleration = 3.0 * cap_sq / brake_length * remaining * (1.0 - remaining)
    return speed, deceleration


def anticipated_brake_quality(
    distance: torch.Tensor,
    closing_speed: torch.Tensor,
    pitch_rate_change: torch.Tensor,
    deceleration: float,
) -> torch.Tensor:
    """Score smooth progress near the stopping distance, including before deceleration starts."""
    stopping_distance = closing_speed.clamp_min(0.0).square() / (2.0 * deceleration)
    proximity = ((stopping_distance + 0.55 - distance) / 0.35).clamp(0.0, 1.0)
    # Smoothstep avoids a sharp change as the command enters the braking window.
    window = proximity.square() * (3.0 - 2.0 * proximity)
    moving_toward_goal = ((closing_speed - 0.25) / 0.65).clamp(0.0, 1.0)
    return window * moving_toward_goal * RW.gauss(pitch_rate_change.square(), 0.50)


def brake_completion_quality(
    *,
    sample_count: torch.Tensor,
    sum_squared_pitch_change: torch.Tensor,
    peak_pitch_change: torch.Tensor,
    initial_distance: torch.Tensor,
    elapsed: torch.Tensor,
    arrived_event: torch.Tensor,
    fallen: torch.Tensor,
) -> torch.Tensor:
    """Score the approach once the sprint command has been completed on time."""
    deadline = 1.35 + initial_distance / 2.5
    qualifies = arrived_event & ~fallen & (elapsed <= deadline) & (sample_count >= 3)
    mean_squared = sum_squared_pitch_change / sample_count.clamp_min(1)
    quality = 0.4 * RW.gauss(mean_squared, 0.45) + 0.6 * RW.gauss(peak_pitch_change.square(), 1.2)
    return torch.where(qualifies, quality, 0.0)


def braking_pitch_excess(pitch_rate_change: torch.Tensor) -> torch.Tensor:
    """Squared excess above the allowed per-step pitch-rate change (rad/s)."""
    return (pitch_rate_change - 0.25).clamp(0.0, 2.0).square()


def braking_support_impulse_excess(
    vertical_impulse: torch.Tensor,
    body_weight_impulse: float,
    limit_bw: float,
    *,
    linear_tail: bool = False,
) -> torch.Tensor:
    """Score overload relative to the impulse needed to support body weight for one policy step."""
    excess = (vertical_impulse / body_weight_impulse - limit_bw).clamp_min(0.0)
    if not linear_tail:
        return excess.clamp_max(2.0).square()
    quadratic = excess.clamp_max(1.0)
    return quadratic.square() + 2.0 * (excess - quadratic)


def compute_stage2a_rewards(
    *,
    w: Stage2ARewardWeights,
    dt: float,
    pelvis_vel_p: torch.Tensor,
    e_pos_p: torch.Tensor,
    speed_caps: torch.Tensor,
    pelvis_yaw: torch.Tensor,
    target_pelvis_yaw: torch.Tensor,
    root_z_local: torch.Tensor,
    target_h: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    tilt_rad: torch.Tensor,
    trunk_pitch_rad: torch.Tensor,
    trunk_roll_rad: torch.Tensor,
    q_leg_actual: torch.Tensor,
    q_leg_ready: torch.Tensor,
    qd_leg: torch.Tensor,
    hard_limit_excess_leg: torch.Tensor,
    a_leg: torch.Tensor,
    prev_a_leg: torch.Tensor,
    left_sole_z: torch.Tensor,
    right_sole_z: torch.Tensor,
    g_ready: torch.Tensor,
    active_move: torch.Tensor,
    min_dist_so_far: torch.Tensor,
    arrived_event: torch.Tensor,
    fallen: torch.Tensor,
    cmd_init_dist: torch.Tensor | None = None,
    cmd_elapsed_s: torch.Tensor | None = None,
    air_time_on_land: torch.Tensor | None = None,
    brake_pitch_change: torch.Tensor | None = None,
    brake_progress_quality: torch.Tensor | None = None,
    completed_brake_quality: torch.Tensor | None = None,
    brake_pitch_excess_sq: torch.Tensor | None = None,
    brake_support_impulse_loss: torch.Tensor | None = None,
    sprint_stop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Compute scalar sum, ``(N, 3)`` Multi-Critic head rewards, weighted term dict, and updated ``min_dist_so_far``.

    Strictly zero Sim2Real penalties: never penalizes ``q_target`` overshoot, torque, power, air-time, or foot slip.
    """
    dist = e_pos_p.norm(dim=-1)
    cap_along = RW.directional_cap(e_pos_p, speed_caps)
    v_ref, _ = RW.braking_vel_ref(e_pos_p, cap_along, a_brake=w.a_brake, r_dead=w.r_dead)
    u_to_tgt = e_pos_p / dist.clamp_min(1e-6).unsqueeze(-1)
    smooth_speed, smooth_deceleration = None, None
    if w.smooth_sprint_braking and sprint_stop is not None:
        smooth_speed, smooth_deceleration = smooth_braking_reference(dist, cap_along, w.a_brake, w.r_dead)
        smooth_v_ref = u_to_tgt * smooth_speed.unsqueeze(-1)
        v_ref = torch.where(sprint_stop.unsqueeze(-1), smooth_v_ref, v_ref)
    v_xy_p = pelvis_vel_p[:, :2]
    speed_xy = v_xy_p.norm(dim=-1)

    upright_gate = (1.0 - (tilt_rad - w.upright_travel_tilt_full) / max(w.upright_travel_tilt_zero - w.upright_travel_tilt_full, 1e-4)).clamp(0.0, 1.0)

    # --- Group 0: Task ---
    ref_speed = v_ref.norm(dim=-1)
    moving = ref_speed > 0.15
    u_ref = v_ref / ref_speed.clamp_min(1e-6).unsqueeze(-1)
    v_along = (v_xy_p * u_ref).sum(dim=-1)
    v_perp_sq = (v_xy_p - v_along.unsqueeze(-1) * u_ref).square().sum(dim=-1)
    raw_speed_rew = w.vel_raw_speed * torch.where(
        moving,
        v_along.clamp(-1.0, 0.0) + v_along.clamp(min=0.0).minimum(ref_speed),
        torch.zeros_like(v_along),
    )
    perp_rew = w.vel_perp_track * torch.where(moving, RW.gauss(v_perp_sq, 0.50), torch.zeros_like(v_along))
    vel_track_rew, _ = RW.adaptive_vel_track(
        v_xy_p,
        v_ref,
        w_narrow=w.vel_track_narrow,
        w_wide=w.vel_track_wide,
        w_lin=w.vel_track_lin,
        subtract_zero_baseline=True,
        sigma_narrow_frac=w.vel_sigma_frac,
        sigma_narrow_min=w.vel_sigma_min,
    )
    t_vel = dt * upright_gate * (raw_speed_rew + perp_rew + vel_track_rew)

    t_pos = (
        dt
        * w.pos_arrive
        * upright_gate
        * (0.55 * RW.gauss(dist.square(), w.pos_sigma) + 0.45 * RW.gauss(dist.square(), 0.05))
    )

    at_goal = (dist < w.stop_radius).float()
    ang_sq = root_ang_vel_w.square().sum(dim=-1)
    t_stop = (
        dt
        * w.stop_brake
        * at_goal
        * upright_gate
        * (0.65 * RW.gauss(speed_xy.square(), w.stop_vel_sigma) + 0.35 * RW.gauss(ang_sq, w.stop_ang_sigma))
    )

    yaw_err = wrap_to_pi(target_pelvis_yaw - pelvis_yaw)
    yaw_err_sq = yaw_err.square()
    t_yaw = (
        dt
        * upright_gate
        * (w.pelvis_yaw_narrow * RW.gauss(yaw_err_sq, 0.25) + w.pelvis_yaw_wide * RW.gauss(yaw_err_sq, 0.80))
    )

    h_off = (target_h - READY_ROOT_Z).abs()
    is_lunge_cmd = (h_off / 0.015).clamp(0.0, 1.0)
    near_goal_h = RW.gauss(dist.square(), 0.35)
    h_strict_gate = torch.maximum(is_lunge_cmd, near_goal_h)
    h_err_sq = (root_z_local - target_h).square()
    h_kern_strict = 0.45 * RW.gauss(h_err_sq, 0.12) + 0.55 * RW.gauss(h_err_sq, 0.025)
    h_collapse = (0.58 - root_z_local).clamp_min(0.0)
    h_kern_run = RW.gauss(h_collapse.square(), 0.08)
    h_kern = h_strict_gate * h_kern_strict + (1.0 - h_strict_gate) * h_kern_run
    w_h = w.height_track + w.height_track_lunge_bonus * (h_off / 0.04).clamp(0.0, 1.0)
    t_height = dt * w_h * upright_gate * h_kern

    progress_m, updated_min_dist = RW.best_distance_progress(
        dist, min_dist_so_far, active_move, weight_per_meter=1.0, radius_floor=0.04
    )
    t_prog = upright_gate * (w.progress_best * progress_m)
    t_brake_progress = torch.zeros_like(t_prog)
    if brake_progress_quality is not None:
        t_brake_progress = upright_gate * (w.brake_progress_bonus * progress_m * brake_progress_quality)
    t_brake_completion = torch.zeros_like(t_prog)
    if completed_brake_quality is not None:
        t_brake_completion = w.brake_completion_bonus * completed_brake_quality
    if cmd_init_dist is not None and cmd_elapsed_s is not None:
        t_ref = (cmd_init_dist / 3.0).clamp_min(0.25)
        t_elap = (cmd_elapsed_s - w.arrive_hold_s).clamp_min(0.15)
        t_arrive = RW.early_arrival_bonus(
            arrived_event, t_ref, t_elap, base_bonus=w.arrive_bonus, speed_bonus=w.arrive_speed_bonus
        ) * (~fallen).float()
    else:
        t_arrive = (w.arrive_bonus + w.arrive_speed_bonus) * arrived_event.float() * (~fallen).float()
    if air_time_on_land is not None:
        sprint_stride_gate = (
            (dist > 0.80) & (v_along > 1.20) & (yaw_err.abs() < 0.60) & active_move & (~fallen)
        ).float()
        t_stride = (
            w.sprint_air_time
            * sprint_stride_gate
            * upright_gate
            * (air_time_on_land - 0.10).clamp(0.0, 0.22).sum(dim=-1)
        )
    else:
        t_stride = torch.zeros_like(t_vel)

    # Newton-Euler inverted-pendulum counter-lean: lean into desired acceleration, away from braking inertia.
    v_rad = (v_xy_p * u_to_tgt).sum(dim=-1)
    v_env_lean = torch.sqrt(2.0 * w.lean_brake_accel * (dist - w.r_dead).clamp_min(0.0))
    v_ref_lean_mag = torch.minimum(cap_along, v_env_lean)
    v_ref_lean = u_to_tgt * v_ref_lean_mag.unsqueeze(-1)
    brake_blend = ((cap_along - v_env_lean) / 0.40).clamp(0.0, 1.0) * (dist > w.r_dead).float()
    a_ff_mag = -w.lean_brake_accel * brake_blend * (v_rad.clamp_min(0.0) / v_env_lean.clamp_min(0.40)).clamp(0.0, 1.5)
    if smooth_speed is not None:
        v_ref_lean = torch.where(sprint_stop.unsqueeze(-1), v_ref, v_ref_lean)
        closing_speed_ratio = (v_rad.clamp_min(0.0) / smooth_speed.clamp_min(0.40)).clamp(0.0, 1.5)
        a_ff_mag = torch.where(sprint_stop, -smooth_deceleration * closing_speed_ratio, a_ff_mag)
    a_des = u_to_tgt * a_ff_mag.unsqueeze(-1) + (v_ref_lean - v_xy_p) / w.lean_accel_tau
    a_des_norm = a_des.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    a_des = a_des * (w.lean_max_accel / a_des_norm).clamp_max(1.0)
    g_const = torch.full_like(a_des[:, 0], 9.81)
    pitch_des = (READY_PITCH_RAD + torch.atan2(a_des[:, 0], g_const)).clamp(
        w.lean_pitch_min_rad, w.lean_pitch_max_rad
    )
    roll_des = (-torch.atan2(a_des[:, 1], g_const)).clamp(-w.lean_roll_max_rad, w.lean_roll_max_rad)
    inertia_lean_err_sq = (trunk_pitch_rad - pitch_des).square() + (trunk_roll_rad - roll_des).square()
    t_lean = (
        dt
        * w.sprint_inertia_lean
        * active_move.float()
        * (1.0 - g_ready)
        * upright_gate
        * (0.50 * RW.gauss(inertia_lean_err_sq, 0.18) + 0.50 * RW.gauss(inertia_lean_err_sq, 0.45))
    )
    t_fall = w.fall_penalty * fallen.float()
    t_brake_pitch = torch.zeros_like(t_stop)
    if brake_pitch_change is not None:
        t_brake_pitch = -dt * w.brake_pitch_smoothing * brake_pitch_change.clamp(max=2.0).square()
    t_brake_pitch_excess = torch.zeros_like(t_stop)
    if brake_pitch_excess_sq is not None:
        t_brake_pitch_excess = -dt * w.brake_pitch_excess_cost * brake_pitch_excess_sq
    t_brake_support_impulse = torch.zeros_like(t_stop)
    if brake_support_impulse_loss is not None:
        t_brake_support_impulse = -dt * w.brake_support_impulse_cost * brake_support_impulse_loss

    # --- Group 1: Ready Attractor (strictly multiplied by g_ready; zero during active sprinting/chasing) ---
    g_r = g_ready * (~fallen).float()
    q_err_sq = (q_leg_actual - q_leg_ready).square().mean(dim=-1)
    pose_kern = 0.40 * RW.gauss(q_err_sq, 0.35) + 0.60 * RW.gauss(q_err_sq, 0.06)
    a_pose = dt * w.ready_leg_pose * g_r * pose_kern

    qd_rms_sq = qd_leg.square().mean(dim=-1)
    still_kern = 0.60 * RW.gauss(speed_xy.square(), 0.04) + 0.40 * RW.gauss(qd_rms_sq, 0.20)
    a_still = dt * w.ready_stillness * g_r * still_kern

    lean_err_sq = (trunk_pitch_rad - READY_PITCH_RAD).square() + trunk_roll_rad.square()
    a_lean = dt * w.ready_lean * g_r * RW.gauss(lean_err_sq, 0.08)

    both_planted = ((left_sole_z < 0.045) & (right_sole_z < 0.045)).float()
    a_dual = dt * w.ready_dual_support * g_r * both_planted

    a_pin = dt * w.ready_xy_pin * g_r * (0.40 * RW.gauss(dist.square(), 0.08) + 0.60 * RW.gauss(dist.square(), 0.015))

    # --- Group 2: Light Regularization ---
    r_rate = dt * w.action_rate * (a_leg - prev_a_leg).square().mean(dim=-1)
    r_hard = dt * w.hard_limit_q * hard_limit_excess_leg.square().sum(dim=-1)

    g_task = t_vel + t_pos + t_stop + t_yaw + t_height + t_prog + t_arrive + t_stride + t_lean + t_fall + t_brake_pitch
    g_task = g_task + t_brake_progress + t_brake_completion + t_brake_pitch_excess + t_brake_support_impulse
    g_attr = a_pose + a_still + a_lean + a_dual + a_pin
    g_reg = r_rate + r_hard

    reward_groups = torch.stack((g_task, g_attr, g_reg), dim=-1)
    total_reward = g_task + g_attr + g_reg
    terms = {
        "task_vel": t_vel,
        "task_pos": t_pos,
        "task_stop": t_stop,
        "task_yaw": t_yaw,
        "task_height": t_height,
        "task_prog": t_prog,
        "task_arrive": t_arrive,
        "task_stride": t_stride,
        "task_lean": t_lean,
        "task_fall": t_fall,
        "task_brake_pitch": t_brake_pitch,
        "task_brake_progress": t_brake_progress,
        "task_brake_completion": t_brake_completion,
        "task_brake_pitch_excess": t_brake_pitch_excess,
        "task_brake_support_impulse": t_brake_support_impulse,
        "attr_pose": a_pose,
        "attr_still": a_still,
        "attr_lean": a_lean,
        "attr_dual": a_dual,
        "attr_pin": a_pin,
        "reg_action_rate": r_rate,
        "reg_hard_limit": r_hard,
    }
    return total_reward, reward_groups, terms, updated_min_dist


class RewardStatsTracker:
    """Vectorized GPU accumulator reporting per-term and per-group weighted reward ``mean / std`` per rollout."""

    def __init__(self, term_names: tuple[str, ...], group_names: tuple[str, ...], device: torch.device | str) -> None:
        self.term_names = tuple(term_names)
        self.group_names = tuple(group_names)
        self.device = device
        self.count = 0
        self.term_sum = torch.zeros(len(self.term_names), dtype=torch.float64, device=device)
        self.term_sq = torch.zeros(len(self.term_names), dtype=torch.float64, device=device)
        self.group_sum = torch.zeros(len(self.group_names), dtype=torch.float64, device=device)
        self.group_sq = torch.zeros(len(self.group_names), dtype=torch.float64, device=device)

    @torch.no_grad()
    def record(self, terms: dict[str, torch.Tensor], reward_groups: torch.Tensor) -> None:
        batch = torch.stack([terms[k] for k in self.term_names], dim=-1).to(dtype=torch.float64)
        grp = reward_groups.to(dtype=torch.float64)
        self.count += int(batch.shape[0])
        self.term_sum += batch.sum(dim=0)
        self.term_sq += batch.square().sum(dim=0)
        self.group_sum += grp.sum(dim=0)
        self.group_sq += grp.square().sum(dim=0)

    @torch.no_grad()
    def flush(self) -> dict[str, float]:
        """Compute exact rollout ``mean`` and ``std`` across all recorded steps in one batched sync."""
        if self.count == 0:
            return {}
        n = float(self.count)
        t_mean = self.term_sum / n
        t_var = (self.term_sq / n - t_mean.square()).clamp_min(0.0)
        g_mean = self.group_sum / n
        g_var = (self.group_sq / n - g_mean.square()).clamp_min(0.0)

        t_m_list = t_mean.tolist()
        t_s_list = t_var.sqrt().tolist()
        g_m_list = g_mean.tolist()
        g_s_list = g_var.sqrt().tolist()

        out: dict[str, float] = {}
        for i, name in enumerate(self.term_names):
            out[f"RewMean/{name}"] = float(t_m_list[i])
            out[f"RewStd/{name}"] = float(t_s_list[i])
        for i, name in enumerate(self.group_names):
            out[f"GroupMean/{name}"] = float(g_m_list[i])
            out[f"GroupStd/{name}"] = float(g_s_list[i])

        self.count = 0
        self.term_sum.zero_()
        self.term_sq.zero_()
        self.group_sum.zero_()
        self.group_sq.zero_()
        return out
