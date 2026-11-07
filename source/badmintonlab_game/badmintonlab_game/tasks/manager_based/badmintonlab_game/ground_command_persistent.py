"""默认保持→外生移动指令→保持→再行动。只在摔倒/采样截断时重置身体。"""

import math

import torch

from . import ground_command_persistent_terms as terms
from . import ground_command_terms as legacy
from .ground_command_curriculum import bootstrap_budget
from .ground_command_env import GroundCommandEnv
from .ground_command_sampling import target_from_start_mixed


class PersistentGroundEnv(GroundCommandEnv):
    def __init__(self, cfg, **kwargs):
        if (len(cfg.hold_windows) != len(cfg.hold_window_weights)
                or not math.isclose(sum(cfg.hold_window_weights), 1.)
                or any(w < 0 for w in cfg.hold_window_weights)
                or any(not 0 < a <= b <= 120 for a, b in cfg.hold_windows)
                or cfg.commands_per_window not in (1, 2)
                or not 0 <= cfg.pure_hold_fraction <= 1):
            raise ValueError("持续保持窗口/任务配置无效")
        n, device = cfg.scene.num_envs, cfg.sim.device
        self.holding = torch.ones(n, device=device, dtype=torch.bool)
        self.command_scored = torch.ones_like(self.holding)
        for name in ("window_end", "next_command_time", "max_hold_error", "bad_streak", "max_bad_streak"):
            setattr(self, name, torch.zeros(n, device=device))
        for name in ("planned_commands", "issued_commands", "successful_commands", "command_uid"):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.long))
        self.command_rows = []
        super().__init__(cfg, **kwargs)

    def _hold_duration(self, count):
        weights = torch.tensor(self.cfg.hold_window_weights, device=self.device)
        group = torch.multinomial(weights, count, replacement=True)
        bounds = torch.tensor(self.cfg.hold_windows, device=self.device)[group]
        value = bounds[:, 0] + torch.rand(count, device=self.device) * (bounds[:, 1] - bounds[:, 0])
        return torch.ceil(value / self.step_dt) * self.step_dt

    def _send(self, ids):
        self.command_uid[ids] += 1
        packet = torch.zeros((len(ids), 10), device=self.device)
        packet[:, :2] = self.stand_target[ids]
        packet[:, 5] = torch.where(self.holding[ids], 0., self.deadline[ids])
        self.frontend.receive(ids, packet, self.command_uid[ids], self.clock[ids])

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if not self._ground_ready:
            return
        n = len(ids)
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        self.stand_target[ids] = root[:, :2]
        self.task_kind[ids] = 0
        self.holding[ids] = True
        self.command_scored[ids] = True
        self.issued_commands[ids] = 0
        self.successful_commands[ids] = 0
        for name in ("max_hold_error", "bad_streak", "max_bad_streak"):
            getattr(self, name)[ids] = 0
        moving = (torch.rand(n, device=self.device) >= self.cfg.pure_hold_fraction) & bool(self.cfg.ground_stage)
        self.planned_commands[ids] = moving.long() * self.cfg.commands_per_window
        duration = self._hold_duration(n)
        self.window_end[ids] = torch.where(moving, torch.inf, duration)
        a, b = self.cfg.pre_command_hold_range
        self.next_command_time[ids] = torch.where(moving, a + torch.rand(n, device=self.device) * (b - a), torch.inf)
        self.deadline[ids] = duration  # 仅Critic/统计可见；hold Actor时间固定0。
        self.frontend.reset(ids)
        self._send(ids)

    def _reveal_commands(self):
        ids = ((self.clock >= self.next_command_time - 1e-6)
               & (self.issued_commands < self.planned_commands)).nonzero(as_tuple=False).flatten()
        if not len(ids):
            return
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        targets, _ = target_from_start_mixed(root[:, :2], *self.cfg.ground_distance_range,
                                             self.cfg.ground_distance_short_mix)
        delta = targets - root[:, :2]
        distance = delta.norm(dim=-1)
        category = torch.multinomial(torch.tensor((.10, .35, .55), device=self.device), len(ids), replacement=True)
        self.stand_target[ids] = targets
        self.initial_distance[ids] = distance
        self.budget_category[ids] = category
        self.move_direction[ids] = torch.floor((torch.atan2(delta[:, 1], delta[:, 0]) + torch.pi) / (torch.pi / 4)).long() % 8
        self.deadline[ids] = self.clock[ids] + bootstrap_budget(distance, category)
        self.issued_commands[ids] += 1
        self.holding[ids] = False
        self.task_kind[ids] = 1
        self.command_scored[ids] = False
        for name in ("ready_seen", "deadline_ready", "deadline_scored"):
            getattr(self, name)[ids] = False
        self.stable_time[ids] = 0
        self.previous_potential[ids] = 0
        next_time = self.deadline[ids] + .3 + self._hold_duration(len(ids))
        last = self.issued_commands[ids] == self.planned_commands[ids]
        self.next_command_time[ids] = torch.where(last, torch.inf, next_time)
        self.window_end[ids] = torch.where(last, next_time, torch.inf)
        self._send(ids)

    def _update_task(self):
        root = self.robot.data.root_pos_w - self.scene.env_origins
        d = (root[:, :2] - self.frontend.value[:, :2]).norm(dim=-1)
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        angular = self.robot.data.root_ang_vel_w.norm(dim=-1)
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
        feet = self.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1).amax(-1) > 3
        racket = self.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2)) > 3
        stable = (d <= .2) & (speed <= .25) & (angular <= .5) & (tilt <= torch.pi / 12) & feet & ~racket
        self.stable_time.copy_(torch.where(stable, self.stable_time + self.step_dt, 0.))
        before = self.clock <= self.deadline + 1e-6
        moving = (self.task_kind == 1) & ~self.command_scored
        ready = moving & before & (self.stable_time >= .3 - 1e-6) & ~self.ready_seen
        self.ready_seen |= ready
        self.holding |= ready
        quality = torch.exp(-(d / .2).square() - (speed / .25).square() - (angular / .5).square()
                            - ((tilt - torch.pi / 36).clamp_min(0) / (torch.pi / 18)).square()) * feet * ~racket
        potential = 1 - (d / self.initial_distance.clamp_min(.5)).clamp(0, 1)
        reward = 2 * (potential - self.previous_potential) * moving * before
        self.previous_potential.copy_(potential)
        reward += self.step_dt * terms.hold_rate(quality, stable, angular, racket) * self.holding
        reward += self.step_dt / .6 * quality * moving * before * (self.clock >= self.deadline - .6)
        reward += 2 * ready
        due = moving & (self.clock >= self.deadline - 1e-6) & ~self.deadline_scored
        self.deadline_ready[due] = self.stable_time[due] >= .3 - 1e-6
        self.deadline_scored |= due
        scored = moving & (self.clock >= self.deadline + .3 - 1e-6)
        fell = legacy.fallen(self)
        move_ok = scored & self.deadline_ready & (self.stable_time >= .3 - 1e-6) & ~fell
        reward += 8 * move_ok - 4 * (scored & ~move_ok)
        self.successful_commands += move_ok.long()
        self.command_scored |= scored
        # 到期失败保留失败标签，身体继续向原目标恢复；不等待新包才恢复平衡反馈。
        self.holding |= scored
        if self.cfg.evaluation:
            ids = (scored | (fell & moving)).nonzero(as_tuple=False).flatten()
            if len(ids):
                self.command_rows.append({k: v[ids].detach().cpu() for k, v in {
                    "id": torch.arange(self.num_envs, device=self.device), "trial_id": self.trial_id,
                    "command": self.issued_commands, "success": move_ok,
                    "category": self.budget_category, "direction": self.move_direction,
                }.items()})
        self.hold_good_steps += (stable & self.holding).float()
        self.hold_total_steps += self.holding.float()
        self.bad_condition_steps += torch.stack((d > .2, speed > .25, angular > .5,
                                                 tilt > torch.pi / 12, ~feet, racket), -1) * self.holding[:, None]
        self.bad_streak.copy_(torch.where(self.holding & ~stable, self.bad_streak + 1, 0.))
        self.max_bad_streak.copy_(torch.maximum(self.max_bad_streak, self.bad_streak))
        self.max_hold_error.copy_(torch.maximum(self.max_hold_error, d * self.holding))
        reward -= 40 * fell
        self.task_reward_integral.copy_(reward * self.cfg.task_scale)
        self.task_done[:] = False
        success = ((self.hold_good_steps / self.hold_total_steps.clamp_min(1) >= .99)
                   & (self.successful_commands == self.planned_commands) & ~fell)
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
        timeouts = (self.reset_time_outs & ~self.reset_terminated).nonzero(as_tuple=False).flatten()
        self.extras["ground_terminal_ids"] = timeouts
        self.extras.pop("ground_terminal_critic", None)
        if len(timeouts):
            self.extras["ground_terminal_critic"] = terms.critic_observation(self)[timeouts].clone()
        ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(ids):
            complete = self.clock >= self.window_end - 1e-6
            success &= complete & ~fell
            self.outcome_counts += torch.stack((torch.as_tensor(len(ids), device=self.device), success[ids].sum(), fell[ids].sum()))
            self.extras.setdefault("log", {}).update({"Ground/success": success[ids].float().mean(), "Ground/fall": fell[ids].float().mean()})
            if self.cfg.evaluation:
                self.completed_rows.append({k: v[ids].detach().cpu() for k, v in {
                    "id": torch.arange(self.num_envs, device=self.device), "trial_id": self.trial_id,
                    "success": success, "fall": fell, "window_complete": complete,
                    "elapsed": self.clock,
                    "planned_window": torch.where(torch.isfinite(self.window_end), self.window_end, -1.),
                    "hold_good_steps": self.hold_good_steps, "hold_total_steps": self.hold_total_steps,
                    "bad_condition_steps": self.bad_condition_steps, "start_cell": self.start_cell,
                    "max_hold_error": self.max_hold_error, "max_bad_streak": self.max_bad_streak,
                    "planned_commands": self.planned_commands, "issued_commands": self.issued_commands,
                    "successful_commands": self.successful_commands,
                    "position_error": distance, "end_speed": speed, "end_tilt": tilt,
                }.items()})
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
        # 发令在计算下一帧观测之前发生；不能先悄悄换目标再执行旧观测的动作。
        self._reveal_commands()
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
