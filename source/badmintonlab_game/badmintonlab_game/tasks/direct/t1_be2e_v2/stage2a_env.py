"""Stage 2A DirectRLEnv for ``be2e_v2`` (12-DoF legs, pelvis-yaw anchored, Multi-Critic ready attractor)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.utils.string as string_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_from_euler_xyz

from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE
from badmintonlab_game.be2e_v2.obs_v2 import (
    LegHistoryBuffer,
    build_stage2a_actor_obs,
    build_stage2a_critic_obs,
    compute_ready_gate,
)
from badmintonlab_game.be2e_v2.ready_anchor import (
    DEFAULT_ROOT_Z,
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    OFFICIAL_T1_JOINT_NAMES,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    V2ActionContract,
)
from badmintonlab_game.be2e_v2.rewards_2a import (
    RewardStatsTracker,
    anticipated_brake_quality,
    brake_completion_quality,
    braking_pitch_excess,
    braking_pitch_rate_change,
    braking_support_impulse_excess,
    compute_stage2a_rewards,
)
from badmintonlab_game.be2e_v2.upper_disturbance import (
    MODE_EXPLOSIVE_SWING,
    MODE_RANDOM_POSE,
    MODE_READY,
    UpperDisturbanceGenerator,
)
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .stage2a_cfg import (
    SUBTASK_HEIGHT_LUNGE,
    SUBTASK_NAMES_V2,
    SUBTASK_READY_STAND,
    SUBTASK_SPRINT_STOP,
    T1Be2eV2Stage2AEnvCfg,
)

DELAY_GROUPS = ("arms", "waist", "legs", "feet", "head")
FEET = ("left_foot_link", "right_foot_link")
TERM_NAMES = (
    "task_vel",
    "task_pos",
    "task_stop",
    "task_yaw",
    "task_height",
    "task_prog",
    "task_arrive",
    "task_stride",
    "task_lean",
    "task_fall",
    "task_brake_pitch",
    "task_brake_progress",
    "task_brake_completion",
    "task_brake_pitch_excess",
    "task_brake_support_impulse",
    "attr_pose",
    "attr_still",
    "attr_lean",
    "attr_dual",
    "attr_pin",
    "reg_action_rate",
    "reg_hard_limit",
)
GROUP_NAMES = ("task", "attractor", "reg")


class T1Be2eV2Stage2AEnv(DirectRLEnv):
    """Stage 2A lower-body chassis environment with 3-head Multi-Critic reward groups."""

    cfg: T1Be2eV2Stage2AEnvCfg

    def __init__(self, cfg: T1Be2eV2Stage2AEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    def _setup_scene(self):
        self.robot: Articulation = self.scene["robot"]
        self.shuttle: RigidObject = self.scene["shuttle"]
        self.feet_contact: ContactSensor = self.scene["feet_contact"]
        self.fall_contact: ContactSensor = self.scene["fall_contact"]
        self.support_contact: ContactSensor = self.scene["support_contact"]

    def _init_buffers(self):
        n, dev, robot = self.num_envs, self.device, self.robot
        self.joint_names = list(robot.joint_names)
        if tuple(self.joint_names) != OFFICIAL_T1_JOINT_NAMES:
            raise ValueError(f"Articulation joint order mismatch: {self.joint_names}")

        official_scale = torch.ones(len(self.joint_names), device=dev)
        ids, _, vals = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, self.joint_names)
        official_scale[ids] = torch.tensor(vals, device=dev)

        limits = robot.data.joint_pos_limits[0]
        self.contract = V2ActionContract(
            default_q=robot.data.default_joint_pos[0].clone(),
            official_scale=official_scale,
            hard_lower=limits[:, 0],
            hard_upper=limits[:, 1],
            target_overshoot_scale=self.cfg.action_target_overshoot_scale,
        ).to(dev)

        self.leg_idx = self.contract.leg_idx
        self.upper_idx = self.contract.upper_idx
        self.head_idx = self.contract.head_idx
        self.waist_id = robot.find_bodies("Waist")[0][0]
        self.foot_ids = robot.find_bodies(list(FEET), preserve_order=True)[0]
        self.feet_sensor_order = [self.feet_contact.body_names.index(name) for name in FEET]
        self.robot_weight = float(robot.root_physx_view.get_masses()[0].sum()) * abs(self.cfg.gravity_z)

        self.rew_weights = self.cfg.rewards
        self.reward_stats = RewardStatsTracker(TERM_NAMES, GROUP_NAMES, dev)
        self.history = LegHistoryBuffer(n, dev)

        upper_lo = self.contract.target_lower[self.upper_idx]
        upper_hi = self.contract.target_upper[self.upper_idx]
        self.upper_disturb = UpperDisturbanceGenerator(
            n, dev, target_overshoot_lower_upper=(upper_lo, upper_hi)
        )

        # Action & target buffers
        self.a_leg = torch.zeros((n, len(LEG_JOINT_INDICES)), device=dev)
        self.prev_a_leg = torch.zeros((n, len(LEG_JOINT_INDICES)), device=dev)
        self.q_target = self.contract.q_anchor.unsqueeze(0).expand(n, -1).clone()
        self.q_upper_target = self.contract.q_anchor[self.upper_idx].unsqueeze(0).expand(n, -1).clone()
        self.head_zero = torch.zeros((n, len(HEAD_JOINT_INDICES)), device=dev)

        # Task & command state
        self.clock = torch.zeros(n, device=dev)
        self.subtask = torch.zeros(n, dtype=torch.long, device=dev)
        self.subtask_weights = torch.tensor(self.cfg.task.subtask_weights, device=dev, dtype=torch.float32)
        self.upper_mode_weights = torch.tensor(self.cfg.task.upper_mode_weights, device=dev, dtype=torch.float32)
        self.speed_caps = torch.tensor(self.cfg.task.speed_caps, device=dev, dtype=torch.float32).expand(n, 3).clone()

        self.target_xy = torch.zeros((n, 2), device=dev)
        self.target_yaw = torch.zeros(n, device=dev)
        self.target_h = torch.full((n,), self.cfg.task.nominal_height, device=dev)
        self.i_non_strike = torch.ones(n, dtype=torch.bool, device=dev)
        self.g_ready = torch.ones(n, device=dev)

        self.min_dist_so_far = torch.zeros(n, device=dev)
        self.cmd_start_clock = torch.zeros(n, device=dev)
        self.cmd_init_dist = torch.zeros(n, device=dev)
        self.brake_started = torch.zeros(n, dtype=torch.bool, device=dev)
        self.brake_sample_count = torch.zeros(n, device=dev)
        self.brake_pitch_sum_squared = torch.zeros(n, device=dev)
        self.brake_pitch_peak = torch.zeros(n, device=dev)
        self.stable_time = torch.zeros(n, device=dev)
        self.foot_air_time = torch.zeros((n, 2), device=dev)
        self.prev_foot_contact = torch.ones((n, 2), dtype=torch.bool, device=dev)
        self.air_time_on_land = torch.zeros((n, 2), device=dev)
        self.arrive_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arrived_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.active_move = torch.zeros(n, dtype=torch.bool, device=dev)
        self.retarget_time = torch.full((n,), math.inf, device=dev)
        self.next_command_time = torch.full((n,), math.inf, device=dev)

        # Disturbance state
        self.stand_quiet = torch.zeros(n, dtype=torch.bool, device=dev)
        self.push_next_t = torch.full((n,), math.inf, device=dev)
        self.push_recent_end = torch.zeros(n, device=dev)
        self.delay_steps = torch.zeros((n, len(DELAY_GROUPS)), device=dev)

        # Diagnostics
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.non_foot_support = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ep_peak_speed = torch.zeros(n, device=dev)
        self.ep_arrive_count = torch.zeros(n, device=dev)
        self.ep_cmd_count = torch.zeros(n, device=dev)
        self.ep_ready_drift_max = torch.zeros(n, device=dev)
        self.ep_ready_q_rms_sum = torch.zeros(n, device=dev)
        self.ep_ready_q_rms_cnt = torch.zeros(n, device=dev)
        self.ep_height_err_sq_sum = torch.zeros(n, device=dev)
        self.ep_height_cnt = torch.zeros(n, device=dev)
        self.ep_yaw_err_sum = torch.zeros(n, device=dev)
        self.ep_yaw_cnt = torch.zeros(n, device=dev)
        self._stand_origin_xy = torch.zeros((n, 2), device=dev)
        self._last_obs_cache: dict | None = None
        self._step_log: dict = {}

    def _pelvis_pos_local(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.waist_id] - self.scene.env_origins

    def _pelvis_yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.body_link_quat_w[:, self.waist_id])

    def _feet_force(self) -> torch.Tensor:
        return self.feet_contact.data.force_matrix_w.norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_a_leg.copy_(self.a_leg)
        self.a_leg.copy_(actions)
        q_leg = self.contract.leg_action_to_target(self.a_leg)
        q_upper = self.upper_disturb.step(self.clock)
        dist_now = (self.target_xy - self._pelvis_pos_local()[:, :2]).norm(dim=-1)
        far_sprint = (self.subtask == SUBTASK_SPRINT_STOP) & (dist_now > 0.85)
        if far_sprint.any():
            anchor = self.upper_disturb.q_anchor_upper.unsqueeze(0)
            q_upper = torch.where(far_sprint.unsqueeze(-1), anchor, q_upper)
        self.q_upper_target.copy_(q_upper)
        self.q_target.copy_(self.contract.compose_full_targets(q_leg, q_upper))

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self.q_target)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg.termination
        data = self.robot.data
        root_z = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fall_force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        support_force = self.support_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        self.fallen.copy_((root_z < cfg.min_root_height) | (tilt > cfg.max_tilt_rad) | (fall_force > cfg.contact_force))
        self.non_foot_support.copy_(support_force > cfg.contact_force)
        time_out = self.episode_length_buf >= self.max_episode_length
        return self.fallen.clone(), time_out & (~self.fallen)

    def _get_rewards(self) -> torch.Tensor:
        return self.reward_buf

    # ================================================================== step override
    def step(self, action: torch.Tensor):
        brake_before = None
        if (
            self.rew_weights.brake_pitch_smoothing
            or self.rew_weights.brake_progress_bonus
            or self.rew_weights.brake_completion_bonus
            or self.rew_weights.brake_pitch_excess_cost
            or self.rew_weights.brake_support_impulse_cost
        ):
            data = self.robot.data
            to_target = self.target_xy - self._pelvis_pos_local()[:, :2]
            distance = to_target.norm(dim=-1)
            velocity = data.body_com_lin_vel_w[:, self.waist_id, :2]
            closing_speed = (velocity * to_target).sum(dim=-1) / distance.clamp_min(1e-6)
            brake_before = (
                distance,
                velocity.norm(dim=-1),
                data.root_ang_vel_b[:, 1].clone(),
                (self.subtask == SUBTASK_SPRINT_STOP) & self.active_move,
                closing_speed,
                self.cmd_start_clock.clone(),
            )
        self._pre_physics_step(action.to(self.device))
        self._apply_disturbance_pushes()

        vertical_impulse = None
        if self.rew_weights.brake_support_impulse_cost:
            vertical_impulse = torch.zeros(self.num_envs, device=self.device)
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            if vertical_impulse is not None:
                force_z = self.feet_contact.data.force_matrix_w[..., 2].clamp_min(0.0)
                vertical_impulse.add_(force_z.sum(dim=(1, 2)), alpha=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.clock += self.step_dt

        terminated, time_outs = self._get_dones()
        self.reset_terminated.copy_(terminated)
        self.reset_time_outs.copy_(time_outs)
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        self._update_commands()
        obs = self._compute_obs_idx(None)
        total_rew, reward_groups = self._compute_and_track_rewards(brake_before, vertical_impulse)
        self.reward_buf = total_rew

        self.extras = {
            "reward_groups": reward_groups,
            "subtask_id": self.subtask.clone(),
            "fallen": self.fallen.clone(),
        }
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            if time_outs.any():
                self.extras["terminal_obs"] = {key: val.clone() for key, val in obs.items()}
            self._reset_idx(reset_ids)
            sub_obs = self._compute_obs_idx(reset_ids)
            obs["policy"][reset_ids] = sub_obs["policy"]
            obs["critic"][reset_ids] = sub_obs["critic"]

        if self.common_step_counter % 24 == 0:
            self._step_log.update(self.reward_stats.flush())
        if self._step_log:
            self.extras["log"] = self._step_log
            self._step_log = {}

        # Push post-step (or fresh-reset) leg proprioception + sent action to 3-frame ring buffer
        q_leg_rel = self.robot.data.joint_pos[:, self.leg_idx] - self.contract.q_ready[self.leg_idx]
        self.history.push(q_leg_rel, self.a_leg)

        self._last_obs_cache = obs
        self.obs_buf = obs
        return obs, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _apply_disturbance_pushes(self) -> None:
        due = (self.clock >= self.push_next_t) & (self.subtask == SUBTASK_READY_STAND) & (~self.stand_quiet)
        if not due.any():
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        m = len(ids)
        lo, hi = self.cfg.task.push_vel_range
        mag = lo + torch.rand(m, device=self.device) * (hi - lo)
        ang = torch.rand(m, device=self.device) * (2.0 * math.pi)
        vel = self.robot.data.root_vel_w[ids].clone()
        vel[:, 0] += mag * ang.cos()
        vel[:, 1] += mag * ang.sin()
        self.robot.write_root_velocity_to_sim(vel, env_ids=ids)
        g_lo, g_hi = self.cfg.task.push_interval_s
        self.push_next_t[ids] = self.clock[ids] + g_lo + torch.rand(m, device=self.device) * (g_hi - g_lo)
        self.push_recent_end[ids] = self.clock[ids] + 0.35

    def _update_commands(self) -> None:
        eps = 1e-4
        pelvis_xy = self._pelvis_pos_local()[:, :2]
        pelvis_yaw = self._pelvis_yaw()
        speed = self.robot.data.body_com_lin_vel_w[:, self.waist_id, :2].norm(dim=-1)

        retarget = (self.clock >= self.retarget_time - eps) & (self.subtask == SUBTASK_SPRINT_STOP)
        if retarget.any():
            r_ids = retarget.nonzero(as_tuple=False).squeeze(-1)
            self._sample_sprint_target(r_ids, allow_retarget=False)

        due_next = self.clock >= self.next_command_time - eps
        if due_next.any():
            n_ids = due_next.nonzero(as_tuple=False).squeeze(-1)
            is_lunge = self.subtask[n_ids] == SUBTASK_HEIGHT_LUNGE
            if is_lunge.any():
                self._sample_lunge_target(n_ids[is_lunge])
            if (~is_lunge).any():
                self._sample_sprint_target(n_ids[~is_lunge], allow_retarget=True)

        pos_err = (self.target_xy - pelvis_xy).norm(dim=-1)
        yaw_err = wrap_to_pi(self.target_yaw - pelvis_yaw).abs()
        root_z_local = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        height_err = (root_z_local - self.target_h).abs()

        in_zone = (
            (pos_err <= self.rew_weights.arrive_pos_radius)
            & (speed <= self.rew_weights.arrive_speed_thresh)
            & (yaw_err <= self.rew_weights.arrive_yaw_thresh)
            & (height_err <= self.rew_weights.arrive_height_thresh)
            & (~self.fallen)
        )
        self.stable_time.copy_(
            torch.where(in_zone, self.stable_time + self.step_dt, torch.zeros_like(self.stable_time))
        )
        self.arrived_event.copy_(
            self.active_move & (~self.arrive_paid) & (self.stable_time >= self.rew_weights.arrive_hold_s - 1e-6)
        )
        self.arrive_paid |= self.arrived_event
        self.ep_arrive_count += self.arrived_event.float()

        # Schedule follow-up dash smoothly after holding arrival
        finish_hold = (
            self.active_move
            & self.arrive_paid
            & torch.isinf(self.next_command_time)
            & (self.subtask != SUBTASK_READY_STAND)
        )
        if finish_hold.any():
            f_ids = finish_hold.nonzero(as_tuple=False).squeeze(-1)
            self.next_command_time[f_ids] = self.clock[f_ids] + 0.30 + torch.rand(len(f_ids), device=self.device) * 0.40

        self.g_ready.copy_(compute_ready_gate(self.i_non_strike.float(), pos_err, yaw_err, speed=speed))

    def _compute_and_track_rewards(
        self,
        brake_before: tuple[torch.Tensor, ...] | None = None,
        vertical_impulse: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        pelvis_pos_local = self._pelvis_pos_local()
        pelvis_vel_w = data.body_com_lin_vel_w[:, self.waist_id]
        pelvis_yaw = self._pelvis_yaw()
        pelvis_vel_p = world_to_heading(pelvis_vel_w, pelvis_yaw)
        e_pos_p = world_to_heading(self.target_xy - pelvis_pos_local[:, :2], pelvis_yaw)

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

        foot_z = data.body_link_pos_w[:, self.foot_ids, 2] - self.scene.env_origins[:, 2:3] - SOLE_OFFSET
        left_sole_z, right_sole_z = foot_z[:, 0], foot_z[:, 1]

        foot_contact = self._feet_force() > 5.0
        touchdown = foot_contact & (~self.prev_foot_contact)
        self.air_time_on_land.copy_(
            torch.where(touchdown, self.foot_air_time, torch.zeros_like(self.air_time_on_land))
        )
        self.foot_air_time.copy_(
            torch.where(foot_contact, torch.zeros_like(self.foot_air_time), self.foot_air_time + self.step_dt)
        )
        self.prev_foot_contact.copy_(foot_contact)

        brake_pitch_change = None
        brake_progress_quality = None
        completed_brake_quality = None
        brake_pitch_excess_sq = None
        brake_support_impulse_loss = None
        cmd_elapsed = (self.clock - self.cmd_start_clock).clamp_min(0.0)
        if brake_before is not None:
            distance, previous_speed, previous_pitch_rate, sprinting, closing_speed, command_clock = brake_before
            braking, pitch_change = braking_pitch_rate_change(
                distance, previous_speed, pelvis_vel_w[:, :2].norm(dim=-1),
                previous_pitch_rate, data.root_ang_vel_b[:, 1],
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
                # Keep sampling through the hold so a slow or interrupted stop still counts.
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

        total_rew, reward_groups, terms, new_min_dist = compute_stage2a_rewards(
            w=self.rew_weights,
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
            brake_pitch_change=brake_pitch_change,
            brake_progress_quality=brake_progress_quality,
            completed_brake_quality=completed_brake_quality,
            brake_pitch_excess_sq=brake_pitch_excess_sq,
            brake_support_impulse_loss=brake_support_impulse_loss,
            sprint_stop=self.subtask == SUBTASK_SPRINT_STOP if self.rew_weights.smooth_sprint_braking else None,
        )
        self.min_dist_so_far.copy_(new_min_dist)
        self.reward_stats.record(terms, reward_groups)

        # Episode diagnostics
        spd = pelvis_vel_w[:, :2].norm(dim=-1)
        self.ep_peak_speed.copy_(torch.maximum(self.ep_peak_speed, spd * (~self.fallen).float()))
        quiet_stand = (self.subtask == SUBTASK_READY_STAND) & self.stand_quiet & (~self.fallen)
        if quiet_stand.any():
            drift = (pelvis_pos_local[:, :2] - self._stand_origin_xy).norm(dim=-1)
            q_rms = (q_leg - q_leg_ready).square().mean(dim=-1).sqrt()
            self.ep_ready_drift_max.copy_(
                torch.where(quiet_stand, torch.maximum(self.ep_ready_drift_max, drift), self.ep_ready_drift_max)
            )
            self.ep_ready_q_rms_sum += q_rms * quiet_stand.float()
            self.ep_ready_q_rms_cnt += quiet_stand.float()
        alive = (~self.fallen).float()
        self.ep_height_err_sq_sum += (root_z_local - self.target_h).square() * alive
        self.ep_height_cnt += alive
        self.ep_yaw_err_sum += wrap_to_pi(self.target_yaw - pelvis_yaw).abs() * alive
        self.ep_yaw_cnt += alive

        return total_rew, reward_groups

    def _compute_obs_idx(self, env_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
        data = self.robot.data
        idx = slice(None) if env_ids is None else env_ids
        origins = self.scene.env_origins[idx]

        root_z_local = data.root_pos_w[idx, 2] - origins[:, 2]
        pelvis_pos_w = data.body_link_pos_w[idx, self.waist_id]
        pelvis_xy_local = pelvis_pos_w[:, :2] - origins[:, :2]
        pelvis_lin_vel_w = data.body_com_lin_vel_w[idx, self.waist_id]
        pelvis_yaw = yaw_from_quat(data.body_link_quat_w[idx, self.waist_id])

        foot_pos_w = data.body_link_pos_w[idx][:, self.foot_ids]
        foot_vel_w = data.body_com_lin_vel_w[idx][:, self.foot_ids]
        foot_z_local = foot_pos_w[..., 2] - origins[:, 2:3] - SOLE_OFFSET

        q_all = data.joint_pos[idx]
        q_rel_ready = q_all - self.contract.q_ready

        hist_q = self.history.q[:, idx]
        hist_a = self.history.a[:, idx]

        actor_obs = build_stage2a_actor_obs(
            root_z_local=root_z_local,
            gravity_b=data.projected_gravity_b[idx],
            pelvis_lin_vel_w=pelvis_lin_vel_w,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=data.root_ang_vel_b[idx],
            q_rel_ready=q_rel_ready,
            qd=data.joint_vel[idx],
            last_a_leg=self.a_leg[idx],
            hist1_q_leg=hist_q[0],
            hist1_a_leg=hist_a[0],
            hist2_q_leg=hist_q[1],
            hist2_a_leg=hist_a[1],
            hist3_q_leg=hist_q[2],
            hist3_a_leg=hist_a[2],
            pelvis_pos_w=pelvis_pos_w,
            left_foot_pos_w=foot_pos_w[:, 0],
            right_foot_pos_w=foot_pos_w[:, 1],
            left_foot_z_local=foot_z_local[:, 0],
            right_foot_z_local=foot_z_local[:, 1],
            left_foot_vel_w=foot_vel_w[:, 0],
            right_foot_vel_w=foot_vel_w[:, 1],
            target_xy_local=self.target_xy[idx],
            pelvis_xy_local=pelvis_xy_local,
            target_pelvis_yaw=self.target_yaw[idx],
            target_h=self.target_h[idx],
            i_non_strike=self.i_non_strike[idx],
            g_ready=self.g_ready[idx],
        )

        feet_force = self.feet_contact.data.force_matrix_w[idx].norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]
        foot_contact = (feet_force > 5.0).float()
        foot_slip = foot_vel_w[..., :2].norm(dim=-1) * foot_contact
        upper_cmd_delta = self.q_upper_target[idx] - q_all[:, self.upper_idx]
        push_active = (self.clock[idx] < self.push_recent_end[idx]).float()
        disturb_state = torch.stack(
            (
                self.upper_disturb.burst_active[idx].float(),
                push_active,
                self.speed_caps[idx, 0] / 4.5,
                self.subtask[idx].float() / 2.0,
            ),
            dim=-1,
        )
        critic_obs = build_stage2a_critic_obs(
            actor_obs=actor_obs,
            foot_contact=foot_contact,
            foot_force_bw=feet_force / self.robot_weight,
            foot_slip_speed=foot_slip,
            actuator_delays_norm=self.delay_steps[idx] * self.physics_dt / 0.04,
            upper_cmd_delta=upper_cmd_delta,
            disturb_state=disturb_state,
        )
        return {"policy": actor_obs, "critic": critic_obs}

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if self._last_obs_cache is None:
            self._last_obs_cache = self._compute_obs_idx(None)
        return self._last_obs_cache

    # ================================================================== resets & sampling
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        self._log_episodes(env_ids)
        super()._reset_idx(env_ids)

        m = len(env_ids)
        sub = torch.multinomial(self.subtask_weights, m, replacement=True)
        self.subtask[env_ids] = sub
        self.fallen[env_ids] = False
        self.non_foot_support[env_ids] = False

        self._sample_delays(env_ids)
        self._reset_robot(env_ids)
        self._park_shuttle(env_ids)
        # Update PhysX forward kinematics so pelvis_xy_local / foot poses reflect freshly written spawn state.
        self.scene.write_data_to_sim()
        if self.sim.physics_sim_view is not None and self.sim.is_playing():
            self.sim.physics_sim_view.update_articulations_kinematic()

        self._reset_task_state(env_ids)
        q_leg_rel = self.robot.data.joint_pos[env_ids][:, self.leg_idx] - self.contract.q_ready[self.leg_idx]
        self.a_leg[env_ids] = 0.0
        self.prev_a_leg[env_ids] = 0.0
        self.history.reset(env_ids, q_leg_rel)
        self._last_obs_cache = None

    def _sample_delays(self, env_ids: torch.Tensor) -> None:
        lo, hi = (int(round(v / self.physics_dt)) for v in self.cfg.delay_s)
        m = len(env_ids)
        for idx, name in enumerate(DELAY_GROUPS):
            actuator = self.robot.actuators.get(name)
            if actuator is None:
                continue
            lags = torch.randint(lo, hi + 1, (m,), device=self.device, dtype=torch.int)
            actuator.positions_delay_buffer.set_time_lag(lags, env_ids)
            if getattr(actuator.cfg, "delay_vel_effort", True):
                actuator.velocities_delay_buffer.set_time_lag(lags, env_ids)
                actuator.efforts_delay_buffer.set_time_lag(lags, env_ids)
            self.delay_steps[env_ids, idx] = lags.float()

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        m, dev = len(env_ids), self.device
        use_default = torch.rand(m, device=dev) < self.cfg.task.default_q_spawn_prob

        q_ready = self.contract.q_ready.unsqueeze(0).expand(m, -1)
        q_default = self.contract.default_q.unsqueeze(0).expand(m, -1)
        joints = torch.where(use_default.unsqueeze(-1), q_default, q_ready).clone()
        # Small joint noise (+/- 0.03 rad) keeping legs and arms well inside hard stops
        joints += (torch.rand_like(joints) * 2.0 - 1.0) * 0.03
        joints[:, self.head_idx] = 0.0
        joints = joints.clamp(self.contract.hard_lower + 0.02, self.contract.hard_upper - 0.02)
        joints[:, self.head_idx] = 0.0

        pitch_base = torch.where(use_default, torch.zeros(m, device=dev), torch.full((m,), READY_PITCH_RAD, device=dev))
        z_base = torch.where(
            use_default, torch.full((m,), DEFAULT_ROOT_Z, device=dev), torch.full((m,), READY_ROOT_Z, device=dev)
        )
        roll = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.02
        pitch = pitch_base + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.02
        yaw = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.35

        x_lo, x_hi, y_lo, y_hi = self.cfg.task.sprint_bounds
        pos_x = x_lo + 0.4 + torch.rand(m, device=dev) * (x_hi - x_lo - 0.8)
        pos_y = y_lo + 0.3 + torch.rand(m, device=dev) * (y_hi - y_lo - 0.6)

        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, 0] = pos_x + self.scene.env_origins[env_ids, 0]
        state[:, 1] = pos_y + self.scene.env_origins[env_ids, 1]
        state[:, 2] = z_base + self.scene.env_origins[env_ids, 2]
        state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        state[:, 7:] = 0.0

        self.robot.write_root_state_to_sim(state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)

        q_anchor_batch = self.contract.q_anchor.unsqueeze(0).expand(m, -1).clone()
        q_anchor_batch[:, self.head_idx] = 0.0
        self.robot.set_joint_position_target(q_anchor_batch, env_ids=env_ids)
        self.q_target[env_ids] = q_anchor_batch
        self.q_upper_target[env_ids] = q_anchor_batch[:, self.upper_idx]

    def _park_shuttle(self, env_ids: torch.Tensor) -> None:
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = torch.tensor(self.cfg.shuttle_park_local, device=self.device) + self.scene.env_origins[env_ids]
        state[:, 3] = 1.0
        self.shuttle.write_root_state_to_sim(state, env_ids=env_ids)

    def _reset_task_state(self, env_ids: torch.Tensor) -> None:
        m, dev = len(env_ids), self.device
        self.clock[env_ids] = 0.0
        pelvis_xy = self._pelvis_pos_local()[env_ids, :2]
        pelvis_yaw = self._pelvis_yaw()[env_ids]
        self._stand_origin_xy[env_ids] = pelvis_xy

        self.ep_peak_speed[env_ids] = 0.0
        self.ep_arrive_count[env_ids] = 0.0
        self.ep_cmd_count[env_ids] = 0.0
        self.ep_ready_drift_max[env_ids] = 0.0
        self.ep_ready_q_rms_sum[env_ids] = 0.0
        self.ep_ready_q_rms_cnt[env_ids] = 0.0
        self.ep_height_err_sq_sum[env_ids] = 0.0
        self.ep_height_cnt[env_ids] = 0.0
        self.ep_yaw_err_sum[env_ids] = 0.0
        self.ep_yaw_cnt[env_ids] = 0.0
        self.stable_time[env_ids] = 0.0
        self.cmd_start_clock[env_ids] = 0.0
        self.cmd_init_dist[env_ids] = 0.0
        self.arrived_event[env_ids] = False
        self.foot_air_time[env_ids] = 0.0
        self.prev_foot_contact[env_ids] = True
        self.air_time_on_land[env_ids] = 0.0
        self.push_recent_end[env_ids] = 0.0
        self.next_command_time[env_ids] = math.inf
        self.retarget_time[env_ids] = math.inf

        sub = self.subtask[env_ids]
        # Sample upper-body disturbance modes cleanly per subtask
        upper_modes = torch.multinomial(self.upper_mode_weights, m, replacement=True)
        is_stand = sub == SUBTASK_READY_STAND
        quiet_stand = is_stand & (torch.rand(m, device=dev) < self.cfg.task.stand_quiet_frac)
        self.stand_quiet[env_ids] = quiet_stand
        upper_modes = torch.where(
            quiet_stand,
            torch.full_like(upper_modes, MODE_READY),
            torch.where(
                is_stand,
                torch.where(
                    torch.rand(m, device=dev) < 0.75,
                    torch.full_like(upper_modes, MODE_EXPLOSIVE_SWING),
                    torch.full_like(upper_modes, MODE_RANDOM_POSE),
                ),
                upper_modes,
            ),
        )
        self.upper_disturb.reset(env_ids, upper_modes)

        g_lo, g_hi = self.cfg.task.push_interval_s
        self.push_next_t[env_ids] = torch.where(
            is_stand & (~quiet_stand),
            0.35 + torch.rand(m, device=dev) * (g_hi - g_lo),
            torch.full((m,), math.inf, device=dev),
        )

        # Initialize commands per subtask
        if is_stand.any():
            s_ids = env_ids[is_stand]
            self.target_xy[s_ids] = self._stand_origin_xy[s_ids]
            self.target_yaw[s_ids] = torch.where(
                torch.rand(len(s_ids), device=dev) < 0.75,
                torch.zeros_like(pelvis_yaw[is_stand]),
                pelvis_yaw[is_stand],
            )
            self.target_h[s_ids] = self.cfg.task.nominal_height
            self.i_non_strike[s_ids] = True
            self.active_move[s_ids] = False
            self.arrive_paid[s_ids] = True
            self.min_dist_so_far[s_ids] = 0.0

        is_lunge = sub == SUBTASK_HEIGHT_LUNGE
        if is_lunge.any():
            self._sample_lunge_target(env_ids[is_lunge])

        is_sprint = sub == SUBTASK_SPRINT_STOP
        if is_sprint.any():
            self._sample_sprint_target(env_ids[is_sprint], allow_retarget=True)

        pos_err = (self.target_xy[env_ids] - pelvis_xy).norm(dim=-1)
        yaw_err = wrap_to_pi(self.target_yaw[env_ids] - pelvis_yaw).abs()
        spd = self.robot.data.body_com_lin_vel_w[env_ids, self.waist_id, :2].norm(dim=-1)
        self.g_ready[env_ids] = compute_ready_gate(self.i_non_strike[env_ids].float(), pos_err, yaw_err, speed=spd)

    def _sample_sprint_target(self, ids: torch.Tensor, *, allow_retarget: bool) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        d_lo, d_hi = tcfg.sprint_dist_range
        dist = d_lo + torch.rand(k, device=dev) * (d_hi - d_lo)
        ang = torch.rand(k, device=dev) * (2.0 * math.pi)
        target = pelvis_xy + dist.unsqueeze(-1) * torch.stack((ang.cos(), ang.sin()), dim=-1)
        x_lo, x_hi, y_lo, y_hi = tcfg.sprint_bounds
        target[:, 0] = target[:, 0].clamp(x_lo, x_hi)
        target[:, 1] = target[:, 1].clamp(y_lo, y_hi)

        u_yaw = torch.rand(k, device=dev)
        rand_yaw = (torch.rand(k, device=dev) * 2.0 - 1.0) * math.pi
        delta = target - pelvis_xy
        travel_yaw = torch.where(delta.norm(dim=-1) > 0.25, torch.atan2(delta[:, 1], delta[:, 0]), rand_yaw)
        target_yaw = torch.where(
            u_yaw < tcfg.face_net_prob,
            torch.zeros_like(rand_yaw),
            torch.where(u_yaw < tcfg.face_net_prob + tcfg.face_travel_prob, travel_yaw, rand_yaw),
        )

        self.target_xy[ids] = target
        self.target_yaw[ids] = target_yaw
        self.target_h[ids] = tcfg.nominal_height
        self.i_non_strike[ids] = torch.rand(k, device=dev) < tcfg.sprint_non_strike_prob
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

    def _sample_lunge_target(self, ids: torch.Tensor) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        dist = torch.rand(k, device=dev) * 1.4
        ang = torch.rand(k, device=dev) * (2.0 * math.pi)
        target = pelvis_xy + dist.unsqueeze(-1) * torch.stack((ang.cos(), ang.sin()), dim=-1)
        x_lo, x_hi, y_lo, y_hi = tcfg.sprint_bounds
        target[:, 0] = target[:, 0].clamp(x_lo, x_hi)
        target[:, 1] = target[:, 1].clamp(y_lo, y_hi)

        h_lo, h_hi = tcfg.height_range
        u = torch.rand(k, device=dev)
        ext_low = h_lo + torch.rand(k, device=dev) * max(0.59 - h_lo, 0.01)
        ext_high = 0.675 + torch.rand(k, device=dev) * max(h_hi - 0.675, 0.01)
        extremes = torch.where(torch.rand(k, device=dev) < 0.65, ext_low, ext_high)
        uniform_h = h_lo + torch.rand(k, device=dev) * (h_hi - h_lo)
        target_h = torch.where(
            u < 0.15,
            torch.full((k,), tcfg.nominal_height, device=dev),
            torch.where(u < 0.50, extremes, uniform_h),
        )
        # Strict coupling: only enable I_non_strike=1 when target_h matches READY_ROOT_Z within 1 cm.
        is_ready_h = (target_h - tcfg.nominal_height).abs() <= 0.01
        self.target_xy[ids] = target
        self.target_yaw[ids] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.45
        self.target_h[ids] = target_h
        self.i_non_strike[ids] = is_ready_h
        init_dist = (target - pelvis_xy).norm(dim=-1)
        self.min_dist_so_far[ids] = init_dist
        self.cmd_init_dist[ids] = init_dist
        self.cmd_start_clock[ids] = self.clock[ids]
        self.stable_time[ids] = 0.0
        self.arrive_paid[ids] = False
        self.active_move[ids] = True
        self.next_command_time[ids] = self.clock[ids] + 1.4 + torch.rand(k, device=dev) * 1.0
        self.retarget_time[ids] = math.inf
        self.ep_cmd_count[ids] += 1.0

    def _log_episodes(self, env_ids: torch.Tensor) -> None:
        ran = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(ran) == 0:
            return
        log = self._step_log
        fell = self.fallen[ran].float()
        log["Task/fall_rate"] = fell.mean()
        log["Task/peak_speed_mps"] = self.ep_peak_speed[ran].mean()
        log["Task/peak_speed_p90_mps"] = torch.quantile(self.ep_peak_speed[ran], 0.90)

        for sid, name in enumerate(SUBTASK_NAMES_V2):
            m = self.subtask[ran] == sid
            if m.any():
                log[f"Subtask/{name}_fall_rate"] = fell[m].mean()

        has_cmd = self.ep_cmd_count[ran] > 0.5
        if has_cmd.any():
            log["Task/arrive_rate"] = (self.ep_arrive_count[ran][has_cmd] / self.ep_cmd_count[ran][has_cmd]).mean()

        has_ready = self.ep_ready_q_rms_cnt[ran] > 5.0
        if has_ready.any():
            log["Task/ready_xy_drift_cm"] = 100.0 * self.ep_ready_drift_max[ran][has_ready].mean()
            log["Task/ready_q_leg_rms"] = (
                self.ep_ready_q_rms_sum[ran][has_ready] / self.ep_ready_q_rms_cnt[ran][has_ready]
            ).mean()

        has_alive = self.ep_height_cnt[ran] > 0.5
        if has_alive.any():
            log["Task/height_rmse_cm"] = 100.0 * (
                self.ep_height_err_sq_sum[ran][has_alive] / self.ep_height_cnt[ran][has_alive]
            ).sqrt().mean()
            log["Task/pelvis_yaw_err_deg"] = math.degrees(1.0) * (
                self.ep_yaw_err_sum[ran][has_alive] / self.ep_yaw_cnt[ran][has_alive]
            ).mean()
            has_lunge = has_alive & (self.subtask[ran] == SUBTASK_HEIGHT_LUNGE)
            if has_lunge.any():
                log["Subtask/height_lunge_rmse_cm"] = 100.0 * (
                    self.ep_height_err_sq_sum[ran][has_lunge] / self.ep_height_cnt[ran][has_lunge]
                ).sqrt().mean()
