"""统一持续任务：保持/移动/真实触球/冲量/规则，身体仅摔倒或采样截断时重置。"""

import math

import torch
from badmintonlab_game.assets.court import is_net_fault, is_out_of_bounds
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from . import observations, rewards
from .commands import CommandFrontend
from .curriculum import LearningProgressSampler
from .lessons import (
    LESSONS,
    ballistic_valid,
    replay_weight_dict,
    sample_replay_lessons,
    targets,
    time_budget,
)
from .metrics import (
    curriculum_performance_score,
    masked_mean_rate,
    publish_episode_info,
)


class PipelineEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        if not 0 <= cfg.pipeline_lesson < len(LESSONS):
            raise ValueError("未实现课程")
        self.adaptive_curriculum = bool(getattr(cfg, "pipeline_adaptive_curriculum", False))
        if self.adaptive_curriculum and (cfg.pipeline_replay or cfg.evaluation or cfg.exam_windows):
            raise ValueError("自适应课程只用于训练，不能与固定回放或考试分布同时启用")
        self.pipeline_spec = LESSONS[cfg.pipeline_lesson]
        if cfg.contact_warmup and (cfg.pipeline_lesson != 5 or self.adaptive_curriculum or cfg.pipeline_replay):
            raise ValueError("触球入门使用固定 S2a_contact 单课")
        if cfg.pipeline_replay:
            # 先冻结支持范围；S2+的逐环境球/冲量分布尚未纳入本次修订。
            replay_weight_dict(cfg.pipeline_lesson)
            if cfg.evaluation or cfg.fixed_hold_s > 0 or cfg.force_active or cfg.force_hit:
                raise ValueError("混合回放只允许正式S1训练，不得改变考试/录像分布")
        cfg.initial_pose_scale = self.pipeline_spec.pose
        cfg.initial_yaw_range = self.pipeline_spec.yaw
        if cfg.contact_warmup:
            cfg.initial_pose_scale = 0.0
            cfg.initial_yaw_range = 0.0
            cfg.force_active = True
            cfg.force_hit = True
        n, dev = cfg.scene.num_envs, cfg.sim.device
        self.sampled_lesson = torch.full((n,), cfg.pipeline_lesson, device=dev, dtype=torch.long)
        self._replay_window_weights = torch.tensor([lesson.windows for lesson in LESSONS], device=dev)
        self._lesson_hit_fraction = torch.tensor([lesson.hit_fraction for lesson in LESSONS], device=dev)
        self._lesson_height_low = torch.tensor([lesson.heights[0] for lesson in LESSONS], device=dev)
        self._lesson_height_high = torch.tensor([lesson.heights[1] for lesson in LESSONS], device=dev)
        self._lesson_noise = torch.tensor([lesson.noise for lesson in LESSONS], device=dev)
        self._lesson_direction_required = torch.tensor([lesson.direction_required for lesson in LESSONS], device=dev)
        self._lesson_magnitude_required = torch.tensor([lesson.magnitude_required for lesson in LESSONS], device=dev)
        self._lesson_legal_required = torch.tensor([lesson.legal_required for lesson in LESSONS], device=dev)
        self.lesson_sampler = (
            LearningProgressSampler(len(LESSONS), dev, lessons=cfg.pipeline_curriculum_lessons or None)
            if self.adaptive_curriculum
            else None
        )
        self._pipeline_ready = False
        for name in (
            "holding",
            "serve",
            "command_scored",
            "contact_prev",
            "contact_open",
            "hit_event",
            "contact_end_event",
            "rule_resolved",
            "legal_return",
            "double_fault",
            "serve_fault",
            "net_fault",
            "out_fault",
            "grounded_hit",
            "window_hit",
            "command_hit_ok",
            "pending_valid",
            "recovery_command",
            "hit_ready",
        ):
            setattr(self, name, torch.zeros(n, device=dev, dtype=torch.bool))
        for name in (
            "window_end",
            "next_command_time",
            "command_issue",
            "command_budget",
            "angle_error",
            "magnitude_error",
            "time_error",
            "hit_position_error",
            "pending_delivery",
            "command_movement_quality",
            "command_racket_quality",
            "command_curriculum_quality",
            "curriculum_quality_sum",
            "previous_racket_distance",
        ):
            setattr(self, name, torch.zeros(n, device=dev))
        self.best_racket_distance = torch.full((n,), torch.inf, device=dev)
        for name in (
            "planned_commands",
            "issued_commands",
            "successful_commands",
            "command_uid",
            "last_hitter",
            "next_hitter",
        ):
            setattr(self, name, torch.zeros(n, device=dev, dtype=torch.long))
        for name in (
            "ready_commands",
            "recovery_commands",
            "hit_commands",
            "single_contact_commands",
            "contact_commands",
            "timely_hit_commands",
            "positioned_hit_commands",
            "direction_hit_commands",
            "magnitude_hit_commands",
            "legal_return_commands",
        ):
            setattr(self, name, torch.zeros(n, device=dev, dtype=torch.long))
        self.measured_impulse = torch.zeros(n, 3, device=dev)
        self.previous_ball = torch.zeros_like(self.measured_impulse)
        self.packet_noise = torch.zeros_like(self.measured_impulse)
        self.pending_packet = torch.zeros(n, 10, device=dev)
        self.pending_stamp = torch.zeros(n, device=dev)
        for name in (
            "clock",
            "deadline",
            "initial_distance",
            "stable_time",
            "hit_time",
            "task_reward_integral",
            "previous_potential",
            "hold_good_steps",
            "hold_total_steps",
        ):
            setattr(self, name, torch.zeros(n, device=dev))
        for name in (
            "task_done",
            "require_hit",
            "released",
            "hit_seen",
            "ready_seen",
            "deadline_scored",
            "deadline_ready",
        ):
            setattr(self, name, torch.zeros(n, device=dev, dtype=torch.bool))
        for name in ("task_kind", "budget_category", "contact_count", "physics_ticks"):
            setattr(self, name, torch.zeros(n, device=dev, dtype=torch.long))
        self.stand_target = torch.zeros(n, 2, device=dev)
        self.strike_target = torch.zeros(n, 3, device=dev)
        self.target_delta_v = torch.zeros(n, 3, device=dev)
        self.q_history = torch.zeros(6, n, 23, device=dev)
        self.a_history = torch.zeros_like(self.q_history)
        self.frontend = CommandFrontend(n, dev)
        self._ground_ready = False
        super().__init__(cfg, **kwargs)
        self.robot, self.ball = self.scene["robot_0"], self.scene["shuttle"]
        self.sweet_id = self.robot.find_bodies("racket_sweet_spot")[0][0]
        self._ground_ready = True
        self.sensor = self.scene.sensors["racket_contact_0"]
        self.drop_height = 0.0
        self.drop_velocity = 0.0
        for _ in range(round(0.23 / self.physics_dt)):
            self.drop_velocity += (
                -9.81 - cfg.shuttle_drag_k / cfg.shuttle_mass * abs(self.drop_velocity) * self.drop_velocity
            ) * self.physics_dt
            self.drop_height -= self.drop_velocity * self.physics_dt
        self._pipeline_ready = True
        self._reset_idx(torch.arange(n, device=self.device))

    def _select_lesson(self, ids):
        if self.adaptive_curriculum:
            self.sampled_lesson[ids] = self.lesson_sampler.sample(len(ids))
        elif self.cfg.pipeline_replay:
            self.sampled_lesson[ids] = sample_replay_lessons(self.cfg.pipeline_lesson, len(ids), ids.device)

    def _noise_for(self, ids):
        if self.cfg.noise_override >= 0:
            return torch.full((len(ids),), self.cfg.noise_override, device=self.device)
        if self.adaptive_curriculum:
            return self._lesson_noise[self.sampled_lesson[ids]]
        return torch.full((len(ids),), self.pipeline_spec.noise, device=self.device)

    def _duration(self, n, lesson_ids=None):
        if self.cfg.contact_warmup:
            return torch.full((n,), 0.4, device=self.device)
        s = self.pipeline_spec
        if lesson_ids is None:
            weights = self.cfg.exam_windows if self.cfg.exam_windows else s.windows
            group = torch.multinomial(torch.tensor(weights, device=self.device), n, True)
        else:
            if self.cfg.exam_windows:
                raise RuntimeError("混合训练不得使用考试窗口覆盖")
            weights = self._replay_window_weights[lesson_ids]
            group = torch.multinomial(weights, 1).flatten()
        bounds = torch.tensor(((2.0, 6.0), (6.0, 20.0), (20.0, 60.0)), device=self.device)[group]
        if self.cfg.fixed_hold_s > 0:
            return torch.full((n,), self.cfg.fixed_hold_s, device=self.device)
        return (
            torch.ceil((bounds[:, 0] + torch.rand(n, device=self.device) * (bounds[:, 1] - bounds[:, 0])) / 0.02) * 0.02
        )

    def _park(self, ids):
        state = torch.zeros(len(ids), 13, device=self.device)
        state[:, :3] = self.scene.env_origins[ids]
        state[:, 2] += 8
        state[:, 3] = 1
        self.ball.write_root_state_to_sim(state, env_ids=ids)

    def _reset_idx(self, ids):
        # 必须在父类event manager触发reset_standing前确定逐环境课别。
        self._select_lesson(ids)
        super()._reset_idx(ids)
        if not self._pipeline_ready:
            return
        self.best_racket_distance[ids] = torch.inf
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        for name in (
            "clock",
            "deadline",
            "initial_distance",
            "stable_time",
            "hit_time",
            "previous_potential",
            "previous_racket_distance",
            "hold_good_steps",
            "hold_total_steps",
            "task_reward_integral",
            "physics_ticks",
            "contact_count",
            "task_kind",
            "budget_category",
        ):
            getattr(self, name)[ids] = 0
        for name in (
            "task_done",
            "require_hit",
            "released",
            "hit_seen",
            "ready_seen",
            "deadline_scored",
            "deadline_ready",
        ):
            getattr(self, name)[ids] = False
        self.strike_target[ids] = root
        self.target_delta_v[ids] = 0
        self.frontend.reset(ids)
        self.q_history[:, ids] = (self.robot.data.joint_pos[ids] - self.robot.data.default_joint_pos[ids])[None]
        self.a_history[:, ids] = 0
        self._park(ids)
        self.stand_target[ids] = root[:, :2]
        self.holding[ids] = True
        self.command_scored[ids] = True
        for name in ("issued_commands", "successful_commands"):
            getattr(self, name)[ids] = 0
        for name in (
            "command_movement_quality",
            "command_racket_quality",
            "command_curriculum_quality",
            "curriculum_quality_sum",
        ):
            getattr(self, name)[ids] = 0
        for name in (
            "ready_commands",
            "recovery_commands",
            "hit_commands",
            "single_contact_commands",
            "contact_commands",
            "timely_hit_commands",
            "positioned_hit_commands",
            "direction_hit_commands",
            "magnitude_hit_commands",
            "legal_return_commands",
        ):
            getattr(self, name)[ids] = 0
        for name in (
            "serve",
            "pending_valid",
            "window_hit",
            "rule_resolved",
            "legal_return",
            "double_fault",
            "serve_fault",
            "net_fault",
            "out_fault",
        ):
            getattr(self, name)[ids] = False
        if self.cfg.pipeline_replay or self.adaptive_curriculum:
            # S0纯保持课程不发行移动命令，其余课程执行两条任务命令。
            active = self.sampled_lesson[ids] >= 2
        else:
            active = (torch.rand(len(ids), device=self.device) >= 0.2) & (self.cfg.pipeline_lesson >= 2)
        if self.cfg.force_active:
            active[:] = True
        if self.cfg.fixed_hold_s > 0:
            active[:] = False
        self.planned_commands[ids] = active.long() * 2
        self.next_command_time[ids] = torch.where(active, 0.5 + torch.rand(len(ids), device=self.device), torch.inf)
        lesson_ids = self.sampled_lesson[ids] if (self.cfg.pipeline_replay or self.adaptive_curriculum) else None
        self.window_end[ids] = torch.where(active, torch.inf, self._duration(len(ids), lesson_ids))
        self._send(ids, holding=True)

    def _send(self, ids, holding=False):
        self.command_uid[ids] += 1
        packet = torch.cat(
            (
                self.stand_target[ids],
                self.strike_target[ids],
                self.deadline[ids, None],
                self.target_delta_v[ids],
                self.require_hit[ids, None].float(),
            ),
            -1,
        )
        if holding:
            packet[:, 2:] = 0
            self.pending_valid[ids] = False
            self.frontend.receive(ids, packet, self.command_uid[ids], self.clock[ids])
            return
        noise = self._noise_for(ids)
        self.packet_noise[ids] = torch.tensor((0.05, 0.04, 0.1), device=self.device) * noise[:, None]
        packet[:, :5] += (2 * torch.rand(len(ids), 5, device=self.device) - 1) * (0.05 * noise[:, None])
        packet[:, 5] += (2 * torch.rand(len(ids), device=self.device) - 1) * (0.04 * noise)
        packet[:, 6:9] *= 1 + (2 * torch.rand(len(ids), 3, device=self.device) - 1) * (0.1 * noise[:, None])
        self.pending_packet[ids] = packet
        self.pending_stamp[ids] = self.clock[ids]
        self.pending_delivery[ids] = self.clock[ids] + torch.rand(len(ids), device=self.device) * 0.04 * noise
        self.pending_valid[ids] = True
        # 新任务首包采用重传保证最终收到；丢包测试作用于更新包。
        self._deliver()

    def _deliver(self):
        ids = (self.pending_valid & (self.clock >= self.pending_delivery - 1e-6)).nonzero().flatten()
        if len(ids):
            self.frontend.receive(ids, self.pending_packet[ids], self.command_uid[ids], self.pending_stamp[ids])
            self.pending_valid[ids] = False

    def _packet_updates(self):
        """50Hz尝试更新，单包延迟队列；丢包不撤销前一已接受指令。"""
        ids = (~self.command_scored & ~self.pending_valid & ~self.holding).nonzero().flatten()
        if not len(ids):
            return
        noise = self._noise_for(ids)
        active = noise > 0
        ids = ids[active]
        noise = noise[active]
        if not len(ids):
            return
        dropped = torch.rand(len(ids), device=self.device) < 0.05 * noise
        ids = ids[~dropped]
        noise = noise[~dropped]
        if not len(ids):
            return
        packet = torch.cat(
            (
                self.stand_target[ids],
                self.strike_target[ids],
                self.deadline[ids, None],
                self.target_delta_v[ids],
                self.require_hit[ids, None].float(),
            ),
            -1,
        )
        packet[:, :5] += (2 * torch.rand(len(ids), 5, device=self.device) - 1) * (0.05 * noise[:, None])
        packet[:, 5] += (2 * torch.rand(len(ids), device=self.device) - 1) * 0.04 * noise
        packet[:, 6:9] *= 1 + (2 * torch.rand(len(ids), 3, device=self.device) - 1) * (0.1 * noise[:, None])
        self.pending_packet[ids] = packet
        self.pending_stamp[ids] = self.clock[ids]
        self.pending_delivery[ids] = self.clock[ids] + torch.rand(len(ids), device=self.device) * 0.04 * noise
        self.pending_valid[ids] = True

    def _reveal_commands(self):
        ids = (
            ((self.clock >= self.next_command_time - 1e-6) & (self.issued_commands < self.planned_commands))
            .nonzero()
            .flatten()
        )
        if not len(ids):
            return
        s = self.pipeline_spec
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        upper = s.distance[1]
        if self.cfg.pipeline_replay or self.adaptive_curriculum:
            # 混合课程时，每个环境的目标范围来自它当前抽到的课程。
            for lesson_id in self.sampled_lesson[ids].unique().detach().cpu().tolist():
                local = (self.sampled_lesson[ids] == lesson_id).nonzero().flatten()
                selected = ids[local]
                upper = LESSONS[lesson_id].distance[1]
                if upper > 0:
                    sampled, recovery = targets(root[local, :2], upper, return_recovery=True)
                    self.stand_target[selected] = sampled
                    self.recovery_command[selected] = recovery
                else:
                    self.stand_target[selected] = root[local, :2]
                    self.recovery_command[selected] = False
        elif upper > 0:
            sampled, recovery = targets(root[:, :2], upper, return_recovery=True)
            self.stand_target[ids] = sampled
            self.recovery_command[ids] = recovery
        else:
            self.stand_target[ids] = root[:, :2]
            self.recovery_command[ids] = False
        delta = self.stand_target[ids] - root[:, :2]
        distance = delta.norm(dim=-1)
        category = (
            torch.arange(len(ids), device=self.device) % 3
            if self.cfg.evaluation
            else torch.multinomial(torch.tensor((0.2, 0.4, 0.4), device=self.device), len(ids), True)
        )
        self.budget_category[ids] = category
        self.initial_distance[ids] = distance
        if self.adaptive_curriculum:
            hit_fraction = self._lesson_hit_fraction[self.sampled_lesson[ids]]
            self.require_hit[ids] = torch.rand(len(ids), device=self.device) < hit_fraction
            if self.cfg.force_hit:
                self.require_hit[ids] = hit_fraction > 0
        else:
            self.require_hit[ids] = torch.rand(len(ids), device=self.device) < s.hit_fraction
            if self.cfg.force_hit:
                self.require_hit[ids] = s.hit_fraction > 0
        self.serve[ids] = self.require_hit[ids] & (torch.rand(len(ids), device=self.device) < 0.25)
        budget_fraction = torch.rand(len(ids), device=self.device)
        budget = time_budget(distance, category, budget_fraction)
        budget = torch.where(self.require_hit[ids], budget + 0.6, budget)
        if self.cfg.contact_warmup:
            budget[:] = 2.0
        self.command_budget[ids] = budget
        self.command_issue[ids] = self.clock[ids]
        self.deadline[ids] = self.clock[ids] + budget
        self.strike_target[ids, :2] = self.stand_target[ids]
        # 把球放在场内且靠近持拍臂，不裁剪已发行的目标。
        self.strike_target[ids, 0] += torch.where(self.stand_target[ids, 0] < -0.6, 0.4, -0.4)
        self.strike_target[ids, 1] += torch.where(self.stand_target[ids, 1] > -1.95, -0.4, 0.4)
        if self.adaptive_curriculum:
            height_low = self._lesson_height_low[self.sampled_lesson[ids]]
            height_high = self._lesson_height_high[self.sampled_lesson[ids]]
            h = height_low + torch.rand(len(ids), device=self.device) * (height_high - height_low)
        else:
            h = s.heights[0] + torch.rand(len(ids), device=self.device) * (s.heights[1] - s.heights[0])
        self.strike_target[ids, 2] = torch.where(self.serve[ids], h.clamp_max(1.12), h)
        if self.cfg.contact_warmup:
            offset = torch.tensor(self.cfg.contact_target_offset, device=self.device).expand(len(ids), -1)
            self.strike_target[ids] = root + quat_apply(self.robot.data.root_quat_w[ids], offset)
        sweet = self.robot.data.body_pos_w[ids, self.sweet_id] - self.scene.env_origins[ids]
        self.previous_racket_distance[ids] = (sweet - self.strike_target[ids]).norm(dim=-1)
        self.target_delta_v[ids] = 0
        hits = ids[self.require_hit[ids]]
        if len(hits):
            self._sample_impulse(hits)
        self.hit_commands[ids] += self.require_hit[ids].long()
        self.recovery_commands[ids] += self.recovery_command[ids].long()
        self.issued_commands[ids] += 1
        self.holding[ids] = False
        self.command_scored[ids] = False
        self.task_kind[ids] = torch.where(self.require_hit[ids], 2, 1)
        self.stable_time[ids] = 0
        # 使用真实初始势能，防止短距首步无动作白得奖励。
        self.previous_potential[ids] = 1 - distance / distance.clamp_min(0.5)
        for name in (
            "ready_seen",
            "deadline_ready",
            "deadline_scored",
            "released",
            "hit_seen",
            "contact_prev",
            "contact_open",
            "rule_resolved",
            "legal_return",
            "double_fault",
            "serve_fault",
            "net_fault",
            "out_fault",
            "grounded_hit",
            "command_hit_ok",
            "hit_ready",
        ):
            getattr(self, name)[ids] = False
        for name in (
            "measured_impulse",
            "contact_count",
            "hit_time",
            "hit_position_error",
            "command_movement_quality",
            "command_racket_quality",
            "command_curriculum_quality",
        ):
            getattr(self, name)[ids] = 0
        self.angle_error[ids] = 180
        self.magnitude_error[ids] = 2
        self.time_error[ids] = 2
        self.last_hitter[ids] = torch.where(self.serve[ids], -1, 1)
        self.next_hitter[ids] = 0
        self._park(ids)
        self._send(ids)
        tail = torch.where(self.require_hit[ids], 0.6 if self.cfg.contact_warmup else 5.0, 0.3)
        lesson_ids = self.sampled_lesson[ids] if (self.cfg.pipeline_replay or self.adaptive_curriculum) else None
        next_time = self.deadline[ids] + tail + self._duration(len(ids), lesson_ids)
        last = self.issued_commands[ids] == self.planned_commands[ids]
        self.next_command_time[ids] = torch.where(last, torch.inf, next_time)
        self.window_end[ids] = torch.where(last, next_time, torch.inf)

    def _sample_impulse(self, ids):
        if self.adaptive_curriculum:
            lesson_ids = self.sampled_lesson[ids]
            for lesson_id in lesson_ids.unique().detach().cpu().tolist():
                selected = ids[lesson_ids == lesson_id]
                self._sample_impulse_for_lesson(selected, LESSONS[lesson_id])
        else:
            self._sample_impulse_for_lesson(ids, self.pipeline_spec)

    def _sample_impulse_for_lesson(self, ids, s):
        pending = ids.clone()
        for attempt in range(96):
            if not len(pending):
                break
            az = (torch.rand(len(pending), device=self.device) * 2 - 1) * math.radians(s.azimuth)
            # 初课可达的高抛；后课包含高位向下击球请求，由弹道筛选可行性。
            el = (
                (torch.rand(len(pending), device=self.device) * 1.35 - 0.2)
                if s.legal_required
                else torch.full_like(az, 0.7)
            )
            speed = s.speeds[0] + torch.rand(len(pending), device=self.device) * (s.speeds[1] - s.speeds[0])
            dv = speed[:, None] * torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1)
            good = (
                ballistic_valid(self.strike_target[pending], dv)
                if s.legal_required
                else torch.ones(len(pending), device=self.device, dtype=torch.bool)
            )
            self.target_delta_v[pending[good]] = dv[good]
            pending = pending[~good]
        if len(pending):
            self.recovery_command[pending] = True
            self.require_hit[pending] = False
            self.target_delta_v[pending] = 0

    def _physics(self):
        ids = (
            (self.require_hit & ~self.released & ~self.command_scored & (self.clock >= self.deadline - 0.23))
            .nonzero()
            .flatten()
        )
        if len(ids):
            state = torch.zeros(len(ids), 13, device=self.device)
            state[:, :3] = self.strike_target[ids] + self.scene.env_origins[ids]
            state[:, 2] += self.drop_height
            state[:, 3] = 1
            self.ball.write_root_state_to_sim(state, env_ids=ids)
            self.released[ids] = True
            self.previous_ball[ids] = state[:, :3] - self.scene.env_origins[ids]
        pre = self.ball.data.root_lin_vel_w.clone()
        acc = -self.cfg.shuttle_drag_k / self.cfg.shuttle_mass * pre.norm(dim=-1, keepdim=True) * pre
        acc[:, 2] += self.cfg.gravity_z
        acc *= self.released[:, None]
        f = quat_apply_inverse(self.ball.data.root_quat_w, acc * self.cfg.shuttle_mass)
        self.ball.permanent_wrench_composer.set_forces_and_torques(
            forces=f[:, None], torques=torch.zeros_like(f[:, None]), is_global=False
        )
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.recorder_manager.record_post_physics_decimation_step()
        self.scene.update(dt=self.physics_dt)
        self.physics_ticks += 1
        self.clock.copy_(self.physics_ticks * self.physics_dt)
        contact = self.sensor.data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 1.0
        contact &= self.released
        new = contact & ~self.contact_prev & ~self.rule_resolved
        first = new & ~self.hit_seen
        self.hit_event |= first
        self.contact_commands += first.long()
        self.hit_seen |= first
        self.contact_open |= first
        self.hit_time[first] = self.clock[first]
        pos = self.ball.data.root_pos_w - self.scene.env_origins
        self.hit_position_error[first] = (pos[first] - self.strike_target[first]).norm(dim=-1)
        feet = self.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1).amax(-1) > 3
        self.grounded_hit[first] = feet[first]
        root = self.robot.data.root_pos_w - self.scene.env_origins
        instant_ready = (
            ((root[:, :2] - self.stand_target).norm(dim=-1) <= 0.2)
            & (self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1) <= 0.4)
            & (self.robot.data.projected_gravity_b[:, 2] <= -math.cos(math.pi / 12))
            & (self.stable_time >= 0.3 - 1e-6)
        )
        self.hit_ready[first] = instant_ready[first]
        self.contact_count += new.long()
        impulse = self.cfg.shuttle_mass * (self.ball.data.root_lin_vel_w - pre - acc * self.physics_dt)
        self.measured_impulse += impulse * self.contact_open[:, None]
        ended = self.contact_open & ~contact & self.contact_prev
        self.contact_end_event |= ended
        self.contact_open &= ~ended
        self.contact_prev.copy_(contact)
        active = self.released & ~self.rule_resolved
        wrong = new & active & (self.next_hitter != 0)
        high = new & active & (self.last_hitter < 0) & (pos[:, 2] > 1.15)
        self.double_fault |= wrong
        self.serve_fault |= high
        valid = new & active & ~wrong & ~high
        self.last_hitter[valid] = 0
        self.next_hitter[valid] = 1
        shot_active = active & ~wrong & ~high
        net = is_net_fault(self.previous_ball, pos, self.cfg.court) & shot_active
        out = is_out_of_bounds(pos, self.cfg.court) & shot_active & (self.last_hitter >= 0)
        landed = (pos[:, 2] <= 0.03) & shot_active & ~net & ~out
        self.net_fault |= net
        self.out_fault |= out
        self.legal_return |= landed & (pos[:, 0] >= 0) & (self.last_hitter == 0)
        self.rule_resolved |= wrong | high | net | out | landed
        self.previous_ball.copy_(pos)

    def _update_task(self):
        return rewards.update_task(self)

    def step(self, action):
        self.hit_event.zero_()
        self.contact_end_event.zero_()
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            if self.cfg.pipeline_lesson < 5 and not self.adaptive_curriculum:
                # 无球课不计算未激活的球阻力/碰撞/判罚，保留同一20次1ms物理。
                self.action_manager.apply_action()
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.recorder_manager.record_post_physics_decimation_step()
                self.scene.update(dt=self.physics_dt)
                self.physics_ticks += 1
            else:
                self._physics()
        self.clock.copy_(self.physics_ticks * self.physics_dt)
        self._deliver()
        self._packet_updates()
        self._deliver()
        self.frontend.advance(self.step_dt)
        self.q_history.copy_(
            torch.cat(((self.robot.data.joint_pos - self.robot.data.default_joint_pos)[None], self.q_history[:-1]), 0)
        )
        self.a_history.copy_(torch.cat((self.action_manager.action[None], self.a_history[:-1]), 0))
        self.episode_length_buf += 1
        self.common_step_counter += 1
        success, fell, d, speed, tilt = self._update_task()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        terminal = (self.reset_time_outs & ~self.reset_terminated).nonzero().flatten()
        self.extras["ground_terminal_ids"] = terminal
        self.extras.pop("ground_terminal_critic", None)
        if len(terminal):
            self.extras["ground_terminal_critic"] = observations.critic_observation(self)[terminal].clone()
        ids = self.reset_buf.nonzero().flatten()
        log = None
        if len(ids):
            complete = self.clock >= self.window_end - 1e-6
            success &= complete & ~fell
            lesson_ids = self.sampled_lesson[ids]
            direction_required = self._lesson_direction_required[lesson_ids]
            magnitude_required = self._lesson_magnitude_required[lesson_ids]
            legal_required = self._lesson_legal_required[lesson_ids]
            eligible_commands = self.issued_commands[ids] - self.recovery_commands[ids]
            log = {
                "Pipeline/success": success[ids].float().mean(),
                "Pipeline/fall": fell[ids].float().mean(),
                "Pipeline/hold_quality": (self.hold_good_steps[ids] / self.hold_total_steps[ids].clamp_min(1)).mean(),
                "Pipeline/command_success_rate": masked_mean_rate(self.successful_commands[ids], eligible_commands),
                "Pipeline/arrival_rate": masked_mean_rate(self.ready_commands[ids], eligible_commands),
                "Pipeline/recovery_command_rate": masked_mean_rate(
                    self.recovery_commands[ids], self.issued_commands[ids]
                ),
                "Pipeline/single_contact_rate": masked_mean_rate(
                    self.single_contact_commands[ids], self.hit_commands[ids]
                ),
                "Pipeline/contact_rate": masked_mean_rate(self.contact_commands[ids], self.hit_commands[ids]),
                "Pipeline/contacts_per_episode": self.contact_commands[ids].float().mean(),
                "Pipeline/best_racket_distance": masked_mean_rate(
                    self.best_racket_distance[ids].nan_to_num(posinf=0.0),
                    torch.isfinite(self.best_racket_distance[ids]).float(),
                ),
                "Pipeline/hit_timing_rate": masked_mean_rate(self.timely_hit_commands[ids], self.hit_commands[ids]),
                "Pipeline/hit_position_rate": masked_mean_rate(
                    self.positioned_hit_commands[ids], self.hit_commands[ids]
                ),
            }
            if self.adaptive_curriculum or self.pipeline_spec.direction_required:
                direction_den = self.hit_commands[ids] * direction_required
                log["Pipeline/hit_direction_rate"] = masked_mean_rate(self.direction_hit_commands[ids], direction_den)
            if self.adaptive_curriculum or self.pipeline_spec.magnitude_required:
                magnitude_den = self.hit_commands[ids] * magnitude_required
                log["Pipeline/hit_magnitude_rate"] = masked_mean_rate(self.magnitude_hit_commands[ids], magnitude_den)
            if self.adaptive_curriculum or self.pipeline_spec.legal_required:
                legal_den = self.hit_commands[ids] * legal_required
                log["Pipeline/legal_return_rate"] = masked_mean_rate(self.legal_return_commands[ids], legal_den)
            if self.adaptive_curriculum:
                hold_quality = self.hold_good_steps[ids] / self.hold_total_steps[ids].clamp_min(1)
                pending_command = ~self.command_scored[ids] & ~self.recovery_command[ids]
                command_scores = (
                    self.curriculum_quality_sum[ids] + self.command_curriculum_quality[ids] * pending_command.float()
                )
                curriculum_score = curriculum_performance_score(
                    hold_quality,
                    command_scores,
                    eligible_commands,
                    fell[ids],
                )
                log["Pipeline/curriculum_score"] = curriculum_score.mean()
                self.lesson_sampler.update(lesson_ids, curriculum_score)
                for lesson_id, lesson in enumerate(LESSONS):
                    name = lesson.name
                    log[f"Pipeline/curriculum/{name}/score"] = self.lesson_sampler.last_score[lesson_id]
                    log[f"Pipeline/curriculum/{name}/progress"] = self.lesson_sampler.progress[lesson_id]
                    log[f"Pipeline/curriculum/{name}/probability"] = self.lesson_sampler.probabilities[lesson_id]
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
        publish_episode_info(self.extras, log)
        self._reveal_commands()
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = observations.compute_observations(self, update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
