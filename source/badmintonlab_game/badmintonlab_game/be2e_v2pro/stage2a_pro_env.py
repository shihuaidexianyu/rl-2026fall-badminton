"""Production Stage 2A-Pro Lower-Body Chassis Environment for ``V2-Pro`` L1.

Upgrades ``T1Be2eV2Stage2AEnv`` with:
  1. Unified Head-1 Dual Static+Dynamic Homeostasis Critic (Static Ready Attractor + Dynamic
     Counter-Lean + Smoothstep Braking + Pitch-Whip Suppression + Foot Capture-Point Safety Belt).
  2. Athletic Badminton Side-Shuffle yaw sampling on long backward retreats (eliminates forced
     unstable straight backpedaling while still covering short straight-back steps).
  3. Dedicated pure-lateral sprint sampling + 40% lateral speed boost (closes the 33% lateral gap).
  4. Frequent mid-sprint sudden-brake & reversal retargets (directly trains OOB emergency braking).
  5. Exact 160-D Actor / 184-D Critic observation contract (timeless: NO ``t*`` input -> always
     arrives early and drops straight into Stage 2B-Pro and Stage 2C-Pro).
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_from_euler_xyz

from badmintonlab_game.be2e_v2.ready_anchor import READY_PITCH_RAD
from badmintonlab_game.be2e_v2.rewards_2a import (
    RewardStatsTracker,
    anticipated_brake_quality,
    brake_completion_quality,
    braking_pitch_excess,
    braking_pitch_rate_change,
    braking_support_impulse_excess,
)
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2a_cfg import (
    SUBTASK_READY_STAND,
    SUBTASK_SPRINT_STOP,
    T1Be2eV2Stage2AEnvCfg,
    T1Be2eV2Stage2AFastEnvCfg,
)
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2a_env import (
    GROUP_NAMES,
    TERM_NAMES,
    T1Be2eV2Stage2AEnv,
)

from .rewards_2a_minimal import (
    MINIMAL_2A_TERM_NAMES,
    Stage2AMinimalRewardWeights,
    compute_stage2a_minimal_rewards,
)
from .rewards_2a_pro import Stage2AProRewardWeights, compute_stage2a_pro_rewards

PRO_2A_TERM_NAMES: tuple[str, ...] = TERM_NAMES + (
    "homeo_foot_safety",
    "diag_back_overhang_m",
    "task_unleashed_spd",
    "task_quad_spd",
    "task_time_cost",
    "task_lat_boost",
)


def make_stage2a_pro_env_cfg(
    *, fast_5ms: bool, num_envs: int, reward_mode: str = "legacy"
) -> T1Be2eV2Stage2AEnvCfg:
    """Create production Stage 2A-Pro env config (5 ms fast pretrain or exact 1 ms eval-play polish)."""
    cfg = T1Be2eV2Stage2AFastEnvCfg() if fast_5ms else T1Be2eV2Stage2AEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.rewards = Stage2AMinimalRewardWeights() if reward_mode == "minimal" else Stage2AProRewardWeights()

    # Uncap speed ceiling above Booster T1's physical actuator limit so motor/kinematics set true max speed!
    cfg.task.speed_caps = (5.5, 5.5, 5.5)
    # Full anti-OOD badminton task mix: 64% sprint/micro/moving-target, 20% wide-yaw lunge, 16% ready-stand
    cfg.task.subtask_weights = (0.64, 0.20, 0.16)
    cfg.task.face_net_prob = 0.30
    cfg.task.face_travel_prob = 0.50
    cfg.task.retarget_prob = 0.45
    cfg.task.retarget_delay_s = (0.45, 1.15)
    cfg.task.height_range = (0.52, 0.72)

    # Size PhysX buffers generously for 16k-32k single-process PRO 6000 throughput (0 overflows)
    if num_envs >= 32768:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**24)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**25)
    elif num_envs >= 16384:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    else:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**20)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**22)
    return cfg


class T1V2ProStage2AEnv(T1Be2eV2Stage2AEnv):
    """Production Stage 2A-Pro env with Dual Static+Dynamic Homeostasis, Side-Shuffle, and Emergency Braking."""

    def _init_buffers(self):
        super()._init_buffers()
        self.rew_weights = self.cfg.rewards
        self._minimal_rewards = isinstance(self.rew_weights, Stage2AMinimalRewardWeights)
        term_names = MINIMAL_2A_TERM_NAMES if self._minimal_rewards else PRO_2A_TERM_NAMES
        self.reward_stats = RewardStatsTracker(term_names, GROUP_NAMES, self.device)
        self.ep_sprint_avg_spd_sum = torch.zeros(self.num_envs, device=self.device)
        self.ep_sprint_avg_spd_cnt = torch.zeros(self.num_envs, device=self.device)
        # Anti-OOD footwork buffers: running-swing disturbance flag + continuous moving-target tracking
        self._allow_running_swing = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._moving_tgt_vel = torch.zeros((self.num_envs, 2), device=self.device)
        self._moving_tgt_yaw_rate = torch.zeros(self.num_envs, device=self.device)
        self._moving_tgt_end_t = torch.zeros(self.num_envs, device=self.device)
        # Strict L<->R alternating stride & double-flight trackers (eliminates bunny-hopping / galloping!)
        self._last_touch_foot = torch.zeros(self.num_envs, dtype=torch.int8, device=self.device)  # -1=L, +1=R, 0=none
        self._both_air_time = torch.zeros(self.num_envs, device=self.device)
        self._prev_both_air = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_touchdown = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self._alt_fresh_time = torch.zeros(self.num_envs, device=self.device)

    def _reset_task_state(self, env_ids: torch.Tensor) -> None:
        self._allow_running_swing[env_ids] = torch.rand(len(env_ids), device=self.device) < 0.50
        self._moving_tgt_vel[env_ids] = 0.0
        self._moving_tgt_yaw_rate[env_ids] = 0.0
        self._moving_tgt_end_t[env_ids] = 0.0
        self._last_touch_foot[env_ids] = 0
        self._both_air_time[env_ids] = 0.0
        self._prev_both_air[env_ids] = False
        self._prev_touchdown[env_ids] = False
        self._alt_fresh_time[env_ids] = 0.0
        super()._reset_task_state(env_ids)
        self.ep_sprint_avg_spd_sum[env_ids] = 0.0
        self.ep_sprint_avg_spd_cnt[env_ids] = 0.0

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_a_leg.copy_(self.a_leg)
        self.a_leg.copy_(actions)
        q_leg = self.contract.leg_action_to_target(self.a_leg)
        q_upper = self.upper_disturb.step(self.clock)
        dist_now = (self.target_xy - self._pelvis_pos_local()[:, :2]).norm(dim=-1)
        # 50% of far sprints keep static anchor for maximum unobstructed speed;
        # 50% keep live running-swing upper-body torque even at dist > 0.85m (eliminates running-windup OOD!).
        # Unconditional torch.where avoids a per-step CPU-GPU sync (.any()) stall on 32k envs.
        far_freeze = (self.subtask == SUBTASK_SPRINT_STOP) & (dist_now > 0.85) & (~self._allow_running_swing)
        anchor = self.upper_disturb.q_anchor_upper.unsqueeze(0)
        q_upper = torch.where(far_freeze.unsqueeze(-1), anchor, q_upper)
        self.q_upper_target.copy_(q_upper)
        self.q_target.copy_(self.contract.compose_full_targets(q_leg, q_upper))

    def _update_commands(self) -> None:
        # Advance continuous moving-target trajectories branchlessly (zero .any()/nonzero CPU-GPU sync on 32k envs!)
        moving = (self.subtask == SUBTASK_SPRINT_STOP) & (self.clock < self._moving_tgt_end_t) & (~self.fallen)
        x_lo, x_hi, y_lo, y_hi = self.cfg.task.sprint_bounds
        nxt_xy = self.target_xy + self._moving_tgt_vel * self.step_dt
        hit_x = moving & ((nxt_xy[:, 0] < x_lo + 0.3) | (nxt_xy[:, 0] > x_hi - 0.3))
        hit_y = moving & ((nxt_xy[:, 1] < y_lo + 0.3) | (nxt_xy[:, 1] > y_hi - 0.3))
        self._moving_tgt_vel[:, 0].copy_(torch.where(hit_x, -self._moving_tgt_vel[:, 0], self._moving_tgt_vel[:, 0]))
        self._moving_tgt_vel[:, 1].copy_(torch.where(hit_y, -self._moving_tgt_vel[:, 1], self._moving_tgt_vel[:, 1]))
        nxt_x = nxt_xy[:, 0].clamp(x_lo + 0.2, x_hi - 0.2)
        nxt_y = nxt_xy[:, 1].clamp(y_lo + 0.2, y_hi - 0.2)
        self.target_xy[:, 0].copy_(torch.where(moving, nxt_x, self.target_xy[:, 0]))
        self.target_xy[:, 1].copy_(torch.where(moving, nxt_y, self.target_xy[:, 1]))
        nxt_yaw = wrap_to_pi(self.target_yaw + self._moving_tgt_yaw_rate * self.step_dt)
        self.target_yaw.copy_(torch.where(moving, nxt_yaw, self.target_yaw))
        cur_d = (self.target_xy - self._pelvis_pos_local()[:, :2]).norm(dim=-1)
        self.min_dist_so_far.copy_(torch.where(moving, torch.maximum(self.min_dist_so_far, cur_d), self.min_dist_so_far))
        super()._update_commands()

    def _sample_lunge_target(self, ids: torch.Tensor) -> None:
        super()._sample_lunge_target(ids)
        # Upgrade lunge coverage: extend reach up to 2.2 m and widen yaw to +-1.55 rad (+-89 deg)
        # to match Stage 2B-Pro's widened +-95 deg 4D offset & height-linked net/backhand lunges!
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        x_lo, x_hi, y_lo, y_hi = tcfg.sprint_bounds
        dist = torch.rand(k, device=dev) * 2.20
        ang = torch.rand(k, device=dev) * (2.0 * math.pi)
        target = pelvis_xy + dist.unsqueeze(-1) * torch.stack((ang.cos(), ang.sin()), dim=-1)
        target[:, 0] = target[:, 0].clamp(x_lo, x_hi)
        target[:, 1] = target[:, 1].clamp(y_lo, y_hi)
        self.target_xy[ids] = target
        self.target_yaw[ids] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 1.55
        init_dist = (target - pelvis_xy).norm(dim=-1)
        self.min_dist_so_far[ids] = init_dist
        self.cmd_init_dist[ids] = init_dist

    def _log_episodes(self, env_ids: torch.Tensor) -> None:
        super()._log_episodes(env_ids)
        ran = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(ran) == 0:
            return
        spr = self.subtask[ran] == SUBTASK_SPRINT_STOP
        if spr.any():
            self._step_log["Task/sprint_peak_speed_mps"] = self.ep_peak_speed[ran][spr].mean()
        has_avg = self.ep_sprint_avg_spd_cnt[ran] > 0.5
        if has_avg.any():
            self._step_log["Task/sprint_avg_speed_mps"] = (
                self.ep_sprint_avg_spd_sum[ran][has_avg] / self.ep_sprint_avg_spd_cnt[ran][has_avg]
            ).mean()

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        super()._reset_robot(env_ids)
        # 25% dynamic moving/angled start on non-stand episodes (trains instant recovery from any 360-deg pose & velocity!)
        non_stand = self.subtask[env_ids] != SUBTASK_READY_STAND
        if not non_stand.any():
            return
        ns_ids = env_ids[non_stand]
        dyn_mask = torch.rand(len(ns_ids), device=self.device) < 0.25
        if not dyn_mask.any():
            return
        d_ids = ns_ids[dyn_mask]
        m, dev = len(d_ids), self.device
        state = self.robot.data.root_state_w[d_ids].clone()
        roll = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.03
        pitch = READY_PITCH_RAD + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.04
        yaw = (torch.rand(m, device=dev) * 2.0 - 1.0) * math.pi  # full 360-deg heading!
        z_local = 0.59 + torch.rand(m, device=dev) * 0.08  # safe athletic crouch range [0.59, 0.67] m
        v_spd = 0.20 + torch.rand(m, device=dev) * 0.65  # 0.20 - 0.85 m/s recoverable carry-over momentum
        v_ang = (torch.rand(m, device=dev) * 2.0 - 1.0) * math.pi
        state[:, 2] = self.scene.env_origins[d_ids, 2] + z_local
        state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        state[:, 7] = v_spd * v_ang.cos()
        state[:, 8] = v_spd * v_ang.sin()
        state[:, 9:] = 0.0
        self.robot.write_root_state_to_sim(state, env_ids=d_ids)

    def _sample_sprint_target(self, ids: torch.Tensor, *, allow_retarget: bool) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        x_lo, x_hi, y_lo, y_hi = tcfg.sprint_bounds

        # Fresh sprint mix (64% subtask):
        #   16% micro-adjust + pivot-in-place (0.00-1.00m), 10% continuous moving target,
        #   24% pure-lateral (1.8-3.6m), 50% full-court omnidirectional sprint (1.0-6.5m).
        # Mid-sprint retarget mix:
        #   25% emergency dead-stop, 25% pure-lateral cut, 15% micro-adjust/pivot, 35% full-court reversal.
        self._moving_tgt_vel[ids] = 0.0
        self._moving_tgt_yaw_rate[ids] = 0.0
        self._moving_tgt_end_t[ids] = 0.0

        u_mode = torch.rand(k, device=dev)
        if allow_retarget:
            is_emergency_stop = torch.zeros(k, dtype=torch.bool, device=dev)
            is_micro_adj = u_mode < 0.16
            is_moving_tgt = (~is_micro_adj) & (u_mode < 0.26)
            is_pure_lat = (~is_micro_adj) & (~is_moving_tgt) & (u_mode < 0.50)
        else:
            is_emergency_stop = u_mode < 0.25
            is_pure_lat = (~is_emergency_stop) & (u_mode < 0.50)
            is_micro_adj = (~is_emergency_stop) & (~is_pure_lat) & (u_mode < 0.65)
            is_moving_tgt = torch.zeros(k, dtype=torch.bool, device=dev)

        d_lo, d_hi = tcfg.sprint_dist_range
        dist = d_lo + torch.rand(k, device=dev) * (d_hi - d_lo)
        # Split micro_adjust into 30% pivot-in-place (0.00-0.25m, +-45..180 deg) + 70% micro-step (0.25-1.00m)
        is_pivot = is_micro_adj & (torch.rand(k, device=dev) < 0.30)
        micro_dist = torch.where(
            is_pivot,
            torch.rand(k, device=dev) * 0.25,
            0.25 + torch.rand(k, device=dev) * 0.75,
        )
        dist = torch.where(is_micro_adj, micro_dist, dist)
        # Moving targets start 0.4-1.6m away and drift continuously for 1.5-2.5s before stopping cleanly
        mv_init_d = 0.40 + torch.rand(k, device=dev) * 1.20
        dist = torch.where(is_moving_tgt, mv_init_d, dist)
        ang = torch.rand(k, device=dev) * (2.0 * math.pi)
        target = pelvis_xy + dist.unsqueeze(-1) * torch.stack((ang.cos(), ang.sin()), dim=-1)

        # Pure lateral sprints (|dy| in [1.8, 3.6] m, |dx| <= 0.45 m)
        lat_sign = torch.where(pelvis_xy[:, 1] >= 0.0, -1.0, 1.0)
        lat_dy = lat_sign * (1.8 + torch.rand(k, device=dev) * 1.8)
        lat_dx = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.45
        lat_target = torch.stack((pelvis_xy[:, 0] + lat_dx, pelvis_xy[:, 1] + lat_dy), dim=-1)

        target = torch.where(is_pure_lat.unsqueeze(-1), lat_target, target)
        target = torch.where(is_emergency_stop.unsqueeze(-1), pelvis_xy, target)
        target[:, 0] = target[:, 0].clamp(x_lo, x_hi)
        target[:, 1] = target[:, 1].clamp(y_lo, y_hi)

        if is_moving_tgt.any():
            m_ids = ids[is_moving_tgt]
            km = len(m_ids)
            mv_spd = 0.40 + torch.rand(km, device=dev) * 0.90  # 0.40 - 1.30 m/s smooth target drift
            mv_ang = (torch.rand(km, device=dev) * 2.0 - 1.0) * math.pi
            self._moving_tgt_vel[m_ids] = torch.stack((mv_spd * mv_ang.cos(), mv_spd * mv_ang.sin()), dim=-1)
            self._moving_tgt_yaw_rate[m_ids] = (torch.rand(km, device=dev) * 2.0 - 1.0) * 0.45
            self._moving_tgt_end_t[m_ids] = self.clock[m_ids] + 1.50 + torch.rand(km, device=dev) * 1.00

        delta = target - pelvis_xy
        delta_dist = delta.norm(dim=-1)
        rand_yaw = (torch.rand(k, device=dev) * 2.0 - 1.0) * math.pi
        travel_yaw = torch.where(delta_dist > 0.25, torch.atan2(delta[:, 1], delta[:, 0]), rand_yaw)

        # Athletic badminton side-shuffle yaw on long backward retreats (delta_x < -1.0 m):
        # 60% side-shuffle (32-66 deg half-turn), 20% face-net (0 deg), 20% face-travel (full turn)!
        u_yaw = torch.rand(k, device=dev)
        long_retreat = delta[:, 0] < -1.0
        shuf_sign = torch.where(
            delta[:, 1].abs() > 0.20,
            torch.sign(delta[:, 1]),
            torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0),
        )
        side_shuffle_yaw = shuf_sign * (0.55 + torch.rand(k, device=dev) * 0.60)  # 31.5 - 65.9 deg

        default_yaw = torch.where(
            u_yaw < tcfg.face_net_prob,
            torch.zeros_like(rand_yaw),
            torch.where(u_yaw < tcfg.face_net_prob + tcfg.face_travel_prob, travel_yaw, rand_yaw),
        )
        retreat_yaw = torch.where(
            u_yaw < 0.60,
            side_shuffle_yaw,
            torch.where(u_yaw < 0.80, torch.zeros_like(rand_yaw), travel_yaw),
        )
        # Pivot-in-place: crisp large-angle turn (+-45..180 deg); Micro-step: 60% face-net, 40% strike stance (+-32..85 deg)
        micro_side = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
        pivot_yaw = wrap_to_pi(self._pelvis_yaw()[ids] + micro_side * (0.78 + torch.rand(k, device=dev) * 2.36))
        micro_step_yaw = torch.where(
            u_yaw < 0.60,
            torch.zeros_like(rand_yaw),
            micro_side * (0.55 + torch.rand(k, device=dev) * 0.90),
        )
        micro_yaw = torch.where(is_pivot, pivot_yaw, micro_step_yaw)
        target_yaw = torch.where(is_micro_adj, micro_yaw, torch.where(long_retreat, retreat_yaw, default_yaw))
        target_yaw = torch.where(is_emergency_stop, torch.zeros_like(target_yaw), target_yaw)

        # Sprint + dynamic height coupling (20% of sprints carry active low-lunge or high-prep target_h!)
        h_lo, h_hi = tcfg.height_range
        dyn_h_mask = (~is_emergency_stop) & (torch.rand(k, device=dev) < 0.20)
        low_lunge_h = h_lo + torch.rand(k, device=dev) * (0.60 - h_lo)
        high_prep_h = 0.68 + torch.rand(k, device=dev) * (h_hi - 0.68)
        dyn_h = torch.where(torch.rand(k, device=dev) < 0.65, low_lunge_h, high_prep_h)
        target_h = torch.where(dyn_h_mask, dyn_h, torch.full((k,), tcfg.nominal_height, device=dev))

        self.target_xy[ids] = target
        self.target_yaw[ids] = target_yaw
        self.target_h[ids] = target_h
        # Keep i_non_strike=False whenever target_h deviates from READY_ROOT_Z so ready attractor never fights lunges!
        base_non_strike = torch.rand(k, device=dev) < tcfg.sprint_non_strike_prob
        self.i_non_strike[ids] = base_non_strike & ((target_h - tcfg.nominal_height).abs() <= 0.01) & (~is_moving_tgt)
        init_dist = (target - pelvis_xy).norm(dim=-1)
        self.min_dist_so_far[ids] = init_dist
        self.cmd_init_dist[ids] = init_dist
        self.cmd_start_clock[ids] = self.clock[ids]
        self.brake_started[ids] = False
        self.brake_sample_count[ids] = 0.0
        self.brake_pitch_sum_squared[ids] = 0.0
        self.brake_pitch_peak[ids] = 0.0
        self.stable_time[ids] = 0.0
        self.arrive_paid[ids] = False
        self.active_move[ids] = True
        self.next_command_time[ids] = math.inf
        self.ep_cmd_count[ids] += 1.0

        if allow_retarget:
            will_rt = torch.rand(k, device=dev) < tcfg.retarget_prob
            rt_lo, rt_hi = tcfg.retarget_delay_s
            dt_rt = rt_lo + torch.rand(k, device=dev) * (rt_hi - rt_lo)
            self.retarget_time[ids] = torch.where(will_rt, self.clock[ids] + dt_rt, torch.full_like(dt_rt, math.inf))
        else:
            self.retarget_time[ids] = math.inf

    def _compute_and_track_rewards(
        self,
        brake_before: tuple[torch.Tensor, ...] | None = None,
        vertical_impulse: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        pelvis_pos_local = self._pelvis_pos_local()
        pelvis_pos_w = data.body_link_pos_w[:, self.waist_id]
        pelvis_vel_w = data.body_com_lin_vel_w[:, self.waist_id]
        pelvis_yaw = self._pelvis_yaw()
        pelvis_vel_p = world_to_heading(pelvis_vel_w, pelvis_yaw)
        e_pos_p = world_to_heading(self.target_xy - pelvis_pos_local[:, :2], pelvis_yaw)

        foot_pos_w = data.body_link_pos_w[:, self.foot_ids]
        lfoot_rel_p = world_to_heading(foot_pos_w[:, 0] - pelvis_pos_w, pelvis_yaw)
        rfoot_rel_p = world_to_heading(foot_pos_w[:, 1] - pelvis_pos_w, pelvis_yaw)

        root_z_local = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        gx, gy, gz = data.projected_gravity_b.unbind(-1)
        tilt_rad = torch.acos((-gz).clamp(-1.0, 1.0))
        trunk_pitch = torch.atan2(gx, torch.hypot(gy, gz).clamp_min(1e-6))
        trunk_roll = torch.atan2(-gy, (-gz).clamp_min(1e-6))

        q_leg = data.joint_pos[:, self.leg_idx]
        qd_leg = data.joint_vel[:, self.leg_idx]
        q_leg_ready = self.contract.q_ready[self.leg_idx]
        hard_exc = self.contract.hard_limit_excess(
            q_leg, joint_indices=self.leg_idx, margin_frac=self.rew_weights.hard_limit_margin_frac
        )

        foot_z = foot_pos_w[..., 2] - self.scene.env_origins[:, 2:3] - SOLE_OFFSET
        left_sole_z, right_sole_z = foot_z[:, 0], foot_z[:, 1]

        foot_contact = self._feet_force() > 5.0
        touchdown = foot_contact & (~self.prev_foot_contact)
        self.air_time_on_land.copy_(torch.where(touchdown, self.foot_air_time, torch.zeros_like(self.air_time_on_land)))
        self.foot_air_time.copy_(
            torch.where(foot_contact, torch.zeros_like(self.foot_air_time), self.foot_air_time + self.step_dt)
        )
        self.prev_foot_contact.copy_(foot_contact)

        # Strict L<->R alternating step-through & double-flight tracking:
        # - Simultaneous both-feet-airborne increments _both_air_time (crushes bunny-hopping!).
        # - On forward sprint (v_x_p > 0.50 m/s), landing foot MUST step past stance foot (kills right-front galloping!).
        # - On backward retreat (v_x_p < -0.50 m/s), landing foot MUST step behind stance foot; lateral chasse is unconstrained.
        both_air_now = (~foot_contact[:, 0]) & (~foot_contact[:, 1])
        self._both_air_time.copy_(
            torch.where(both_air_now, self._both_air_time + self.step_dt, torch.zeros_like(self._both_air_time))
        )
        # Simultaneous dual-foot kangaroo slam: landing FROM both-feet-airborne with both feet hitting together
        # (zero false positives on normal walking/chasse roll-over where one foot stays planted!)
        was_both_air = self._prev_both_air
        dual_touchdown = was_both_air & (
            (touchdown[:, 0] & touchdown[:, 1])
            | (touchdown[:, 0] & self._prev_touchdown[:, 1])
            | (touchdown[:, 1] & self._prev_touchdown[:, 0])
        )
        self._prev_both_air.copy_(both_air_now)
        self._prev_touchdown.copy_(touchdown)
        l_touch = touchdown[:, 0] & (~dual_touchdown)
        r_touch = touchdown[:, 1] & (~dual_touchdown)
        vx_p = pelvis_vel_p[:, 0]
        fwd_run = vx_p > 0.50
        back_run = vx_p < -0.50
        l_step_ok = torch.where(
            fwd_run,
            lfoot_rel_p[:, 0] > rfoot_rel_p[:, 0] - 0.02,
            torch.where(back_run, lfoot_rel_p[:, 0] < rfoot_rel_p[:, 0] + 0.02, torch.ones_like(l_touch)),
        )
        r_step_ok = torch.where(
            fwd_run,
            rfoot_rel_p[:, 0] > lfoot_rel_p[:, 0] - 0.02,
            torch.where(back_run, rfoot_rel_p[:, 0] < lfoot_rel_p[:, 0] + 0.02, torch.ones_like(r_touch)),
        )
        l_alt = l_touch & (self._last_touch_foot != -1) & l_step_ok
        r_alt = r_touch & (self._last_touch_foot != 1) & r_step_ok
        # Confirmed L<->R switch (requires opposite foot to have stepped previously — galloping NEVER triggers this!)
        true_alt = (l_alt & (self._last_touch_foot == 1)) | (r_alt & (self._last_touch_foot == -1))
        first_step = (l_alt | r_alt) & (self._last_touch_foot == 0)
        alt_scale = torch.where(true_alt, torch.ones_like(self._both_air_time), torch.where(first_step, torch.full_like(self._both_air_time, 0.30), torch.zeros_like(self._both_air_time)))
        alt_touch_air = alt_scale * torch.where(
            l_alt,
            self.air_time_on_land[:, 0],
            torch.where(r_alt, self.air_time_on_land[:, 1], torch.zeros_like(self._both_air_time)),
        )
        self._alt_fresh_time.copy_(
            torch.where(true_alt, torch.full_like(self._alt_fresh_time, 0.65), (self._alt_fresh_time - self.step_dt).clamp_min(0.0))
        )
        # Advance alternating foot state ONLY on valid step-through touchdowns (reset to 0 if stopped/both-planted)
        self._last_touch_foot.copy_(
            torch.where(
                l_alt,
                torch.full_like(self._last_touch_foot, -1),
                torch.where(r_alt, torch.full_like(self._last_touch_foot, 1), self._last_touch_foot),
            )
        )
        done_or_idle = self.arrived_event | (~self.active_move)
        self._last_touch_foot.copy_(torch.where(done_or_idle, torch.zeros_like(self._last_touch_foot), self._last_touch_foot))
        self._alt_fresh_time.copy_(torch.where(done_or_idle, torch.zeros_like(self._alt_fresh_time), self._alt_fresh_time))

        brake_pitch_change = brake_progress_quality = completed_brake_quality = None
        brake_pitch_excess_sq = brake_support_impulse_loss = None
        cmd_elapsed = (self.clock - self.cmd_start_clock).clamp_min(0.0)
        if (not self._minimal_rewards) and (brake_before is not None):
            distance, previous_speed, previous_pitch_rate, sprinting, closing_speed, command_clock = brake_before
            braking, pitch_change = braking_pitch_rate_change(
                distance,
                previous_speed,
                pelvis_vel_w[:, :2].norm(dim=-1),
                previous_pitch_rate,
                data.root_ang_vel_b[:, 1],
            )
            if self.rew_weights.brake_pitch_smoothing:
                brake_pitch_change = torch.where(braking & sprinting & ~self.fallen, pitch_change, 0.0)
            same_sprint = sprinting & (command_clock == self.cmd_start_clock) & ~self.fallen
            if self.rew_weights.brake_progress_bonus:
                quality = anticipated_brake_quality(
                    distance, closing_speed, pitch_change, self.rew_weights.lean_brake_accel
                )
                brake_progress_quality = torch.where(same_sprint, quality, 0.0)
            if (
                self.rew_weights.brake_completion_bonus
                or self.rew_weights.brake_pitch_excess_cost
                or vertical_impulse is not None
            ):
                stopping_distance = closing_speed.square() / (2.0 * self.rew_weights.lean_brake_accel)
                start_braking = (closing_speed >= 0.45) & (distance <= stopping_distance + 0.55)
                self.brake_started |= same_sprint & start_braking
                awaiting_arrival = ~self.arrive_paid | self.arrived_event
                sample = self.brake_started & same_sprint & awaiting_arrival
                pitch_sample = torch.where(sample, pitch_change, 0.0)
                if vertical_impulse is not None:
                    impulse_excess = braking_support_impulse_excess(
                        vertical_impulse,
                        self.robot_weight * self.step_dt,
                        self.rew_weights.brake_support_impulse_limit_bw,
                        linear_tail=self.rew_weights.brake_support_impulse_linear_tail,
                    )
                    brake_support_impulse_loss = torch.where(sample, impulse_excess, 0.0)
                if self.rew_weights.brake_pitch_excess_cost:
                    brake_pitch_excess_sq = braking_pitch_excess(pitch_sample)
                if self.rew_weights.brake_completion_bonus:
                    self.brake_sample_count += sample
                    self.brake_pitch_sum_squared += pitch_sample.square()
                    self.brake_pitch_peak.copy_(torch.maximum(self.brake_pitch_peak, pitch_sample))
                    completed_brake_quality = brake_completion_quality(
                        sample_count=self.brake_sample_count,
                        sum_squared_pitch_change=self.brake_pitch_sum_squared,
                        peak_pitch_change=self.brake_pitch_peak,
                        initial_distance=self.cmd_init_dist,
                        elapsed=cmd_elapsed,
                        arrived_event=self.arrived_event & same_sprint,
                        fallen=self.fallen,
                    )

        rew_fn = compute_stage2a_minimal_rewards if self._minimal_rewards else compute_stage2a_pro_rewards
        total_rew, reward_groups, terms, new_min_dist = rew_fn(
            w=self.rew_weights,
            lfoot_rel_p=lfoot_rel_p,
            rfoot_rel_p=rfoot_rel_p,
            dt=self.step_dt,
            pelvis_vel_p=pelvis_vel_p,
            e_pos_p=e_pos_p,
            speed_caps=self.speed_caps,
            pelvis_yaw=pelvis_yaw,
            target_pelvis_yaw=self.target_yaw,
            root_z_local=root_z_local,
            target_h=self.target_h,
            root_ang_vel_w=data.root_ang_vel_w,
            tilt_rad=tilt_rad,
            trunk_pitch_rad=trunk_pitch,
            trunk_roll_rad=trunk_roll,
            q_leg_actual=q_leg,
            q_leg_ready=q_leg_ready,
            qd_leg=qd_leg,
            hard_limit_excess_leg=hard_exc,
            a_leg=self.a_leg,
            prev_a_leg=self.prev_a_leg,
            left_sole_z=left_sole_z,
            right_sole_z=right_sole_z,
            g_ready=self.g_ready,
            active_move=self.active_move,
            min_dist_so_far=self.min_dist_so_far,
            arrived_event=self.arrived_event,
            fallen=self.fallen,
            cmd_init_dist=self.cmd_init_dist,
            cmd_elapsed_s=cmd_elapsed,
            air_time_on_land=self.air_time_on_land,
            foot_contact=foot_contact,
            both_air_time=self._both_air_time,
            alt_touch_air=alt_touch_air,
            dual_touchdown=dual_touchdown,
            alt_fresh_gate=(self._alt_fresh_time > 0.0).float(),
            brake_pitch_change=brake_pitch_change,
            brake_progress_quality=brake_progress_quality,
            completed_brake_quality=completed_brake_quality,
            brake_pitch_excess_sq=brake_pitch_excess_sq,
            brake_support_impulse_loss=brake_support_impulse_loss,
            sprint_stop=self.subtask == SUBTASK_SPRINT_STOP,
        )
        self.min_dist_so_far.copy_(new_min_dist)
        self.reward_stats.record(terms, reward_groups)

        spd = pelvis_vel_w[:, :2].norm(dim=-1)
        self.ep_peak_speed.copy_(torch.maximum(self.ep_peak_speed, spd * (~self.fallen).float()))
        arr_long_f = (self.arrived_event & (~self.fallen) & (self.cmd_init_dist >= 0.80)).float()
        avg_v = self.cmd_init_dist / (cmd_elapsed - self.rew_weights.arrive_hold_s).clamp_min(0.20)
        self.ep_sprint_avg_spd_sum.addcmul_(avg_v, arr_long_f)
        self.ep_sprint_avg_spd_cnt.add_(arr_long_f)
        alive = (~self.fallen).float()
        self.ep_height_err_sq_sum += (root_z_local - self.target_h).square() * alive
        self.ep_height_cnt += alive
        self.ep_yaw_err_sum += wrap_to_pi(self.target_yaw - pelvis_yaw).abs() * alive
        self.ep_yaw_cnt += alive
        return total_rew, reward_groups
