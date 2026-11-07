"""按时到位、真实碰球并控制接触冲量的单机环境。

发球机在预约时刻前0.23秒投放自由下落球；投放后绝不改球的速度。
逐5ms物理步测量拍球接触，扣除重力/阻力后积分第一段接触的冲量。
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply_inverse

from .strike_curriculum import course_spec


class StrikeEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        spec = course_spec(int(cfg.stage), int(cfg.direction_step))
        cfg.events.reset_player_0_joints.params["spread"] = spec["pose"]
        cfg.events.reset_player_0_root.params["canonical_pose_range"]["yaw"] = (-spec["yaw"], spec["yaw"])
        n, dev = cfg.scene.num_envs, cfg.sim.device
        self.clock = torch.zeros(n, device=dev)
        self.deadline = torch.ones(n, device=dev)
        self.stand_target = torch.zeros((n, 2), device=dev)
        self.strike_target = torch.zeros((n, 3), device=dev)
        self.target_impulse = torch.zeros((n, 3), device=dev)
        self.require_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.released = torch.zeros_like(self.require_hit)
        self.hit_seen = torch.zeros_like(self.require_hit)
        self.next_hitter = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=dev)
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self.robot = self.scene["robot_0"]
        self.ball = self.scene["shuttle"]
        self.sweet_id = self.robot.find_bodies("racket_sweet_spot")[0][0]
        self.sensor = self.scene.sensors["racket_contact_0"]
        self.stage_spec = spec
        self.hit_time = torch.zeros(n, device=dev)
        self.hit_position_error = torch.zeros(n, device=dev)
        self.measured_impulse = torch.zeros((n, 3), device=dev)
        self.contact_prev = torch.zeros_like(self.require_hit)
        self.contact_open = torch.zeros_like(self.require_hit)
        self.hit_event = torch.zeros_like(self.require_hit)
        self.contact_end_event = torch.zeros_like(self.require_hit)
        self.old_success_event = torch.zeros_like(self.require_hit)
        self.old_scored = torch.zeros_like(self.require_hit)
        self.old_success_seen = torch.zeros_like(self.require_hit)
        self.initial_checked = torch.zeros_like(self.require_hit)
        self.invalid_initial = torch.zeros_like(self.require_hit)
        self.execution_score = torch.zeros(n, device=dev)
        self.progress = torch.zeros(n, device=dev)
        self.distance_prev = torch.zeros(n, device=dev)
        self.contact_count = torch.zeros(n, dtype=torch.long, device=dev)
        self._ready = True
        self.completed_rows = []
        # 使用同一5ms步长先算无碰撞下落距离，保证指令时空一致。
        v, drop = 0.0, 0.0
        for _ in range(round(cfg.drop_flight_s / self.physics_dt)):
            v += (cfg.gravity_z - cfg.shuttle_drag_k / cfg.shuttle_mass * abs(v) * v) * self.physics_dt
            drop -= v * self.physics_dt
        self.drop_height = drop
        self._reset_idx(torch.arange(n, device=dev))

    def _rand(self, count, low, high):
        return low + (high - low) * torch.rand(count, device=self.device)

    def _reset_idx(self, env_ids):
        if not getattr(self, "_ready", False):
            return super()._reset_idx(env_ids)
        # 上一试次结果在step中已完整保存后才允许清状态。
        super()._reset_idx(env_ids)
        count = len(env_ids)
        s = self.stage_spec
        self.clock[env_ids] = 0
        self.deadline[env_ids] = self._rand(count, *s["time"])
        self.require_hit[env_ids] = (torch.rand(count, device=self.device) >= self.cfg.old_probability) & s["hit"]
        # 先固定球位；末课改变绝对球位，避免策略只记住球场中的一个点。
        self.strike_target[env_ids] = torch.tensor((-3.0, 0.0, 1.0), device=self.device)
        if self.cfg.stage >= 5:
            self.strike_target[env_ids, 0] += self._rand(count, -0.8, 0.8)
            self.strike_target[env_ids, 1] += self._rand(count, -0.8, 0.8)
            self.strike_target[env_ids, 2] = self._rand(count, 0.85, 1.15)
        self.stand_target[env_ids] = self.strike_target[env_ids, :2] + torch.tensor((-0.45, 0.45), device=self.device)
        angle = self._rand(count, -torch.pi, torch.pi)
        radius = self._rand(count, 0.0, s["radius"])
        old = ~self.require_hit[env_ids]
        radius = torch.where(old, self._rand(count, 0.0, 1.5), radius)
        self.deadline[env_ids] = torch.where(old, self._rand(count, 2.0, 3.0), self.deadline[env_ids])
        root = self.robot.data.root_state_w[env_ids].clone()
        root[:, :2] = self.stand_target[env_ids] - torch.stack((radius * angle.cos(), radius * angle.sin()), -1)
        root[:, :3] += self.scene.env_origins[env_ids] * torch.tensor((1.0, 1.0, 0.0), device=self.device)
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        az = self._rand(count, -s["azimuth"], s["azimuth"])
        el = self._rand(count, 0.55, 0.85) if self.cfg.stage >= 4 else torch.full_like(az, 0.7)
        magnitude = self._rand(count, *s["speed"]) * self.cfg.shuttle_mass
        self.target_impulse[env_ids] = magnitude[:, None] * torch.stack(
            (el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1
        )
        for name in (
            "released",
            "hit_seen",
            "contact_prev",
            "contact_open",
            "hit_event",
            "contact_end_event",
            "old_success_event",
            "old_scored",
            "old_success_seen",
            "initial_checked",
            "invalid_initial",
        ):
            getattr(self, name)[env_ids] = False
        for name in (
            "hit_time",
            "hit_position_error",
            "execution_score",
            "progress",
            "contact_count",
            "measured_impulse",
        ):
            getattr(self, name)[env_ids] = 0
        self.next_hitter[env_ids] = 0
        self.last_hitter[env_ids] = -1
        self.distance_prev[env_ids] = radius
        parked = self.strike_target[env_ids].clone()
        parked[:, 2] = 8.0
        self._write_ball(env_ids, parked)

    def _write_ball(self, ids, position):
        state = torch.zeros((len(ids), 13), device=self.device)
        state[:, :3] = position + self.scene.env_origins[ids]
        state[:, 3] = 1.0
        self.ball.write_root_state_to_sim(state, env_ids=ids)

    def _physics(self):
        release = self.require_hit & ~self.released & (self.clock >= self.deadline - self.cfg.drop_flight_s)
        ids = release.nonzero(as_tuple=False).flatten()
        if len(ids):
            p = self.strike_target[ids].clone()
            p[:, 2] += self.drop_height
            self._write_ball(ids, p)
            self.released[ids] = True
        velocity = self.ball.data.root_lin_vel_w.clone()
        acceleration = -self.cfg.shuttle_drag_k / self.cfg.shuttle_mass * velocity.norm(dim=-1, keepdim=True) * velocity
        acceleration[:, 2] += self.cfg.gravity_z
        acceleration *= self.released[:, None]
        force = acceleration * self.cfg.shuttle_mass
        force_b = quat_apply_inverse(self.ball.data.root_quat_w, force)
        self.ball.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b[:, None], torques=torch.zeros_like(force_b[:, None]), is_global=False
        )
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.recorder_manager.record_post_physics_decimation_step()
        if self._sim_step_counter % self.cfg.sim.render_interval == 0 and (
            self.sim.has_gui() or self.sim.has_rtx_sensors()
        ):
            self.sim.render()
        self.scene.update(dt=self.physics_dt)
        self.clock += self.physics_dt
        forces = self.sensor.data.force_matrix_w
        contact = forces.norm(dim=-1).reshape(self.num_envs, -1).amax(-1) > self.cfg.contact_threshold
        contact &= self.released
        new = contact & ~self.contact_prev
        first = new & ~self.hit_seen
        self.hit_event |= first
        self.hit_seen |= first
        self.contact_open |= first
        self.hit_time[first] = self.clock[first]
        pos = self.ball.data.root_pos_w - self.scene.env_origins
        self.hit_position_error[first] = (pos[first] - self.strike_target[first]).norm(dim=-1)
        self.contact_count += new.long()
        impulse = self.cfg.shuttle_mass * (self.ball.data.root_lin_vel_w - velocity - acceleration * self.physics_dt)
        self.measured_impulse += impulse * (contact & self.contact_open)[:, None]
        ended = self.contact_open & ~contact & self.contact_prev
        self.contact_end_event |= ended
        self.contact_open &= ~ended
        self.contact_prev.copy_(contact)

    def qualities(self):
        j = self.measured_impulse
        goal = self.target_impulse
        cos = (j * goal).sum(-1) / (j.norm(dim=-1) * goal.norm(dim=-1)).clamp_min(1e-9)
        angle = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
        magnitude_error = (j.norm(dim=-1) - goal.norm(dim=-1)).abs() / goal.norm(dim=-1).clamp_min(1e-8)
        time_error = (self.hit_time - self.deadline).abs()
        return angle, magnitude_error, time_error

    def step(self, action):
        self.hit_event.zero_()
        self.contact_end_event.zero_()
        self.old_success_event.zero_()
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._physics()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        root = self.robot.data.root_pos_w - self.scene.env_origins
        distance = (root[:, :2] - self.stand_target).norm(dim=-1)
        self.progress.copy_((self.distance_prev - distance).clamp(-0.04, 0.04))
        self.distance_prev.copy_(distance)
        check = ~self.initial_checked & (self.clock >= 0.25)
        g = self.robot.data.projected_gravity_b
        self.invalid_initial[check] = (root[check, 2] < 0.5) | (g[check, 2] > -0.94)
        self.initial_checked |= check
        due = ~self.old_scored & ~self.require_hit & (self.clock >= self.deadline)
        stable = (distance < 0.30) & (self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1) < 0.4) & (g[:, 2] < -0.94)
        self.old_success_event.copy_(due & stable)
        self.old_success_seen |= self.old_success_event
        self.old_scored |= due
        angle, magnitude, timing = self.qualities()
        score = torch.exp(-((timing / self.stage_spec["timing"]) ** 2))
        if self.cfg.stage >= 3:
            score *= torch.exp(-((angle / self.stage_spec.get("angle_reward_scale", 25.0)) ** 2))
        if self.cfg.stage >= 4:
            score *= torch.exp(-((magnitude / 0.35) ** 2))
        self.execution_score.copy_(score)
        self.last_hitter[self.hit_seen] = 0
        self.next_hitter[self.hit_seen] = 1
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        # 摔倒与成功同一步时，摔倒优先；在任何buffer重置前保留终局结果。
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(ids):
            self._record_results(ids, angle, magnitude, timing)
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _record_results(self, ids, angle, magnitude, timing):
        fell = self.reset_terminated[ids]
        valid_hit = self.hit_seen[ids] & (self.measured_impulse[ids].norm(dim=-1) > 0.001)
        success = valid_hit.clone()
        if self.cfg.stage >= 2:
            success &= timing[ids] <= self.stage_spec["timing"]
        if self.cfg.stage >= 3:
            success &= angle[ids] <= 30.0
        if self.cfg.stage >= 4:
            success &= magnitude[ids] <= 0.35
        success &= ~fell & ~self.invalid_initial[ids] & (self.contact_count[ids] == 1)
        success = torch.where(
            self.require_hit[ids], success, self.old_success_seen[ids] & ~fell & ~self.invalid_initial[ids]
        )
        self.extras.setdefault("log", {}).update(
            {
                "Strike/success": success.float().mean(),
                "Strike/fall": fell.float().mean(),
                "Strike/hit": valid_hit.float().mean(),
                "Strike/stage": float(self.cfg.stage),
            }
        )
        if self.cfg.evaluation:
            self.completed_rows.append(
                {
                    "id": ids.cpu(),
                    "hit_task": self.require_hit[ids].cpu(),
                    "success": success.cpu(),
                    "fall": fell.cpu(),
                    "invalid_initial": self.invalid_initial[ids].cpu(),
                    "hit": valid_hit.cpu(),
                    "time_error": timing[ids].cpu(),
                    "angle_error": angle[ids].cpu(),
                    "magnitude_error": magnitude[ids].cpu(),
                    "contact_count": self.contact_count[ids].cpu(),
                    "position_error": self.hit_position_error[ids].cpu(),
                    "target_impulse": self.target_impulse[ids].cpu(),
                    "measured_impulse": self.measured_impulse[ids].cpu(),
                    "deadline": self.deadline[ids].cpu(),
                }
            )
