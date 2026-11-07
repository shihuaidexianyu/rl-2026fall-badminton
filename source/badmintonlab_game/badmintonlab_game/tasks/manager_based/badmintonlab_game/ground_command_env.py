"""地面指令首批可运行环境：全位置站稳、短距多时限。

当前明确只实现S0/S1，拒绝后续阶段和B旧击球保留，不能冒充完整S0–S8队列。
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv

from . import ground_command_terms as gt
from .ground_command_curriculum import bootstrap_budget
from .ground_command_interface import CommandFrontend
from .ground_command_sampling import target_from_start_mixed


class GroundCommandEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.ground_stage not in (0, 1):
            raise ValueError("当前只实现S0/S1诊断，其他阶段尚未实现/验收，禁止静默降级")
        if not (0 <= cfg.ground_distance_range[0] <= cfg.ground_distance_range[1] <= 1.5):
            raise ValueError("S1只允许已声明的0–1.5m距离")
        n, device = cfg.scene.num_envs, cfg.sim.device
        for name in ("clock", "deadline", "initial_distance", "stable_time", "hit_time", "task_reward_integral",
                     "previous_potential", "hold_good_steps", "hold_total_steps", "racket_shaping_integral"):
            setattr(self, name, torch.zeros(n, device=device))
        for name in ("task_done", "require_hit", "released", "hit_seen", "ready_seen", "deadline_scored", "deadline_ready"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.bool))
        self.task_kind = torch.zeros(n, device=device, dtype=torch.long)
        self.budget_category = torch.zeros_like(self.task_kind)
        self.contact_count = torch.zeros_like(self.task_kind)
        self.bad_condition_steps = torch.zeros((n, 6), device=device)
        self.start_cell = torch.zeros_like(self.task_kind)
        self.move_direction = torch.zeros_like(self.task_kind)
        self.physics_ticks = torch.zeros_like(self.task_kind)
        self.trial_id = torch.full_like(self.task_kind, -1)
        self.stand_target = torch.zeros((n, 2), device=device)
        self.strike_target = torch.zeros((n, 3), device=device)
        self.target_delta_v = torch.zeros((n, 3), device=device)
        self.q_history = torch.zeros((6, n, 23), device=device)
        self.a_history = torch.zeros_like(self.q_history)
        self.frontend = CommandFrontend(n, device)
        self.completed_rows = []
        self.control_steps_executed = 0
        self.outcome_counts = torch.zeros(3, device=device, dtype=torch.long)
        self._ground_ready = False
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self.robot, self.ball = self.scene["robot_0"], self.scene["shuttle"]
        self.sweet_id = self.robot.find_bodies("racket_sweet_spot")[0][0]
        self._ground_ready = True
        self._reset_idx(torch.arange(n, device=self.device))

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not self._ground_ready:
            return
        ids = env_ids
        n = len(ids)
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        self.trial_id[ids] += 1
        self.task_kind[ids] = (torch.rand(n, device=self.device) >= .2).long() if self.cfg.ground_stage else 0
        self.stand_target[ids] = root[:, :2]
        cell_x = torch.floor(root[:, 0] + 6.35).long().clamp(0, 5)
        cell_y = torch.floor((root[:, 1] + 2.24) / (4.48 / 6)).long().clamp(0, 5)
        self.start_cell[ids] = cell_x * 6 + cell_y
        moves = ids[self.task_kind[ids] == 1]
        if len(moves):
            targets, _ = target_from_start_mixed(self.stand_target[moves], *self.cfg.ground_distance_range,
                                                 self.cfg.ground_distance_short_mix)
            self.stand_target[moves] = targets
        for name in ("clock", "stable_time", "hit_time", "previous_potential", "hold_good_steps", "hold_total_steps",
                     "task_reward_integral", "physics_ticks", "contact_count", "racket_shaping_integral"):
            getattr(self, name)[ids] = 0
        for name in ("task_done", "require_hit", "released", "hit_seen", "ready_seen", "deadline_scored", "deadline_ready"):
            getattr(self, name)[ids] = False
        distance = (self.stand_target[ids] - root[:, :2]).norm(dim=-1)
        delta = self.stand_target[ids] - root[:, :2]
        self.move_direction[ids] = torch.floor((torch.atan2(delta[:, 1], delta[:, 0]) + torch.pi)
                                               / (torch.pi / 4)).long().remainder(8)
        self.bad_condition_steps[ids] = 0
        self.initial_distance[ids] = distance
        category = torch.multinomial(torch.tensor((.10, .35, .55), device=self.device), n, replacement=True)
        self.budget_category[ids] = category
        budget = bootstrap_budget(distance, category)
        hold = self.cfg.hold_time_range[0] + torch.rand(n, device=self.device) * (self.cfg.hold_time_range[1] - self.cfg.hold_time_range[0])
        self.deadline[ids] = torch.where(self.task_kind[ids] == 0, torch.ceil(hold / self.step_dt) * self.step_dt, budget)
        self.strike_target[ids] = root
        self.target_delta_v[ids] = 0
        packet = torch.cat((self.stand_target[ids], self.strike_target[ids], self.deadline[ids, None],
                            self.target_delta_v[ids], self.require_hit[ids, None].float()), -1)
        self.frontend.reset(ids)
        self.frontend.receive(ids, packet, self.trial_id[ids], torch.zeros(n, device=self.device))
        self.q_history[:, ids] = (self.robot.data.joint_pos[ids] - self.robot.data.default_joint_pos[ids])[None]
        self.a_history[:, ids] = 0
        ball = torch.zeros((n, 13), device=self.device)
        ball[:, :3] = self.scene.env_origins[ids]
        ball[:, 2] += 8
        ball[:, 3] = 1
        self.ball.write_root_state_to_sim(ball, env_ids=ids)

    def _update_task(self):
        root = self.robot.data.root_pos_w - self.scene.env_origins
        d = (root[:, :2] - self.frontend.value[:, :2]).norm(dim=-1)
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        angular = self.robot.data.root_ang_vel_w.norm(dim=-1)
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        feet = self.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1).amax(-1) > 3
        # net_forces_w包含其他物体接触；撑地只读过滤到地面的接触矩阵。
        racket = self.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2)) > 3
        stable = (d <= .20) & (speed <= .25) & (angular <= .5) & (tilt <= torch.pi / 12) & feet & ~racket
        self.stable_time.copy_(torch.where(stable, self.stable_time + self.step_dt, 0.))
        quality = torch.exp(-(d / .2).square() - (speed / .25).square() - (angular / .5).square()
                            - ((tilt - torch.pi / 36).clamp_min(0) / (torch.pi / 18)).square()) * feet * ~racket
        moving = self.task_kind == 1
        before = self.clock <= self.deadline + 1e-6
        potential = 1 - (d / self.initial_distance.clamp_min(.5)).clamp(0, 1)
        reward = 2 * (potential - self.previous_potential) * moving * before
        self.previous_potential.copy_(potential)
        # 每局有界的连续反馈：坏过的试次仍可学习恢复；严格成功条件保持99%。
        reward += self.step_dt / self.deadline * (4 * quality + 4 * stable.float()
                   - 2 * (1 - torch.exp(-(angular / .5).square())) - 2 * racket.float()) * ~moving * before
        # S0短保持题只容许1个坏步：给起步角速度连续、每局有界的安全余量反馈。
        if self.cfg.s0_start_angular_weight > 0:
            start_margin = ((angular - .35) / .15).clamp(0, 2).square()
            startup = (self.clock <= .1 + 1e-6) & before & ~moving
            reward -= self.cfg.s0_start_angular_weight * self.step_dt / .1 * start_margin * startup
        window = (self.clock >= self.deadline - .6) & before
        reward += self.step_dt / .6 * quality * moving * window
        ready = (self.stable_time >= .3 - 1e-6) & ~self.ready_seen & before & moving
        self.ready_seen |= ready
        reward += 2 * ready
        self.hold_good_steps += (stable & before).float()
        self.hold_total_steps += before.float()
        self.bad_condition_steps += torch.stack((d > .2, speed > .25, angular > .5,
                                                 tilt > torch.pi / 12, ~feet, racket), -1) * before[:, None]
        due = (self.clock >= self.deadline - 1e-6) & ~self.deadline_scored
        good_fraction = self.hold_good_steps / self.hold_total_steps.clamp_min(1)
        hold_ok = good_fraction >= .99
        self.deadline_ready[due] = torch.where(moving, self.stable_time >= .3 - 1e-6, hold_ok)[due]
        self.deadline_scored |= due
        finished = self.clock >= self.deadline + torch.where(moving, .3, 0.) - 1e-6
        fell = gt.fallen(self)
        # 期限后的观察窗也必须保持站稳；行政截断不能获得成功奖。
        recovery_ok = ~moving | (self.stable_time >= .3 - 1e-6)
        administrative_timeout = self.episode_length_buf >= self.max_episode_length
        success = finished & self.deadline_ready & recovery_ok & ~fell & ~administrative_timeout
        self.task_done.copy_(finished)
        reward += torch.where(moving, 8., 5.) * success
        reward -= 4 * torch.where(moving, 1., 1 - good_fraction) * (finished & ~success & ~fell)
        reward -= 40 * fell
        self.task_reward_integral.copy_(reward * self.cfg.task_scale)
        return success, fell, d, speed, tilt

    def step(self, action):
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            self.scene.update(dt=self.physics_dt)
            self.physics_ticks += 1
        self.clock.copy_(self.physics_ticks * self.physics_dt)
        self.frontend.advance(self.step_dt)
        self.q_history.copy_(torch.cat(((self.robot.data.joint_pos - self.robot.data.default_joint_pos)[None], self.q_history[:-1]), 0))
        self.a_history.copy_(torch.cat((self.action_manager.action[None], self.a_history[:-1]), 0))
        self.control_steps_executed += 1
        self.episode_length_buf += 1
        self.common_step_counter += 1
        success, fell, distance, speed, tilt = self._update_task()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.extras.pop("ground_terminal_ids", None)
        self.extras.pop("ground_terminal_critic", None)
        timeouts = (self.reset_time_outs & ~self.reset_terminated).nonzero(as_tuple=False).flatten()
        self.extras["ground_terminal_ids"] = timeouts
        if len(timeouts):
            self.extras["ground_terminal_critic"] = gt.critic_observation(self)[timeouts].clone()
        ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(ids):
            success &= ~fell & ~self.reset_time_outs
            self.outcome_counts += torch.stack((torch.as_tensor(len(ids), device=self.device), success[ids].sum(), fell[ids].sum()))
            self.extras.setdefault("log", {}).update({"Ground/success": success[ids].float().mean(), "Ground/fall": fell[ids].float().mean()})
            if self.cfg.evaluation:
                self.completed_rows.append({key: value[ids].detach().cpu() for key, value in {
                    "id": torch.arange(self.num_envs, device=self.device), "trial_id": self.trial_id,
                    "kind": self.task_kind, "success": success, "fall": fell, "distance": self.initial_distance,
                    "budget": self.deadline, "category": self.budget_category, "position_error": distance,
                    "end_speed": speed, "end_tilt": tilt, "timeout": self.reset_time_outs,
                    "stable_time": self.stable_time, "hold_good_steps": self.hold_good_steps,
                    "hold_total_steps": self.hold_total_steps,
                    "bad_condition_steps": self.bad_condition_steps,
                    "start_cell": self.start_cell, "direction": self.move_direction,
                }.items()})
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
