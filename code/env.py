"""Pipeline v4 训练环境：一台 T1 在半场里按课程执行站稳、移动和击球命令。

一个 episode 先保持站立。有命令的 episode 在 0.5–1.5 s 后发行第一条命令，命令在截止时刻
（击球命令再加一段尾巴；击球结果已定且重新稳定时提前）结算，随后保持一段时间再发下一条；最后一条结算后再保持一段时间，
到 window_end 截断。摔倒提前终止。一个控制步 = decimation(20) 个 1 ms 物理步。
"""

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz

from . import observations, rewards
from .assets.court import is_net_fault, is_out_of_bounds
from .commands import CommandFrontend, observation_affine
from .curriculum import LearningProgressSampler
from .lessons import (
    LESSONS,
    ballistic_valid,
    incoming_flight,
    lesson_table,
    official_serve_plan,
    points,
    targets,
    time_budget,
)
from .metrics import continuous_multi_hit_success, curriculum_performance_score, masked_mean_rate, publish_episode_info
from .sampling import StandingKinematics
from .teacher import FootworkTeacher


class PipelineEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        n, device = cfg.scene.num_envs, cfg.sim.device
        if not 0 <= cfg.lesson < len(LESSONS):
            raise ValueError("lesson 必须在 0–15 内")
        if not 0 <= cfg.contact_warmup_level <= 1 or (
            cfg.contact_warmup and (cfg.lesson != 5 or cfg.adaptive_curriculum)
        ):
            raise ValueError("contact_warmup 只用于固定 lesson=5；contact_warmup_level 必须在 [0,1] 内")
        if cfg.official_serve and (
            cfg.adaptive_curriculum or cfg.contact_warmup or LESSONS[cfg.lesson].hit_fraction <= 0
        ):
            raise ValueError("official_serve 只用于含击球的固定单课，且不能与 contact_warmup 同用")
        if cfg.official_serve and (cfg.incoming_velocity_min != (0.0, 0.0, 0.0)
                                   or cfg.incoming_velocity_max != (0.0, 0.0, 0.0)):
            raise ValueError("official_serve 使用官方 2.2 m 静止落球，不能再设置 incoming_velocity_min/max")
        if cfg.moving_stop and (
            cfg.adaptive_curriculum or cfg.lesson not in (2, 3) or cfg.contact_warmup or cfg.official_serve
        ):
            raise ValueError("moving_stop 只用于固定 lesson=2 或 3，不能与自适应课程、contact_warmup、official_serve 同用")
        if cfg.moving_stop_speed <= 0 or len(cfg.moving_stop_budget) != 2 or not 0 < cfg.moving_stop_budget[0] <= cfg.moving_stop_budget[1]:
            raise ValueError("moving_stop_speed 必须为正，moving_stop_budget 必须是递增的上下限")
        if len(cfg.moving_stop_event_weights) != 4 or any(weight < 0 for weight in cfg.moving_stop_event_weights) or sum(cfg.moving_stop_event_weights) <= 0:
            raise ValueError("moving_stop_event_weights 必须是保持/近距/中距/停车四项非负权重")
        self.lesson_table = lesson_table(device)
        self.lesson = torch.full((n,), cfg.lesson, device=device, dtype=torch.long)
        if cfg.adaptive_curriculum:
            self.sampler = LearningProgressSampler(
                len(LESSONS),
                device,
                exploration=cfg.curriculum_exploration,
                lessons=cfg.curriculum_lessons,
                base_weights=cfg.curriculum_base_weights,
            )
            lessons_in_use = cfg.curriculum_lessons or range(len(LESSONS))
        else:
            self.sampler = None
            lessons_in_use = [cfg.lesson]
        self.lessons_in_use = tuple(lessons_in_use)
        # 没有击球课时不需要逐物理步计算球的阻力、接触和判罚
        self.ball_physics = any(LESSONS[index].hit_fraction > 0 for index in lessons_in_use)
        # 只有用到的课里有这项要求时才记录对应的击球指标，避免记一条恒为 0 的曲线
        self.logged_requirements = [
            name
            for name in ("direction_required", "magnitude_required", "legal_required")
            if any(getattr(LESSONS[index], name) for index in lessons_in_use)
        ]
        self.force_hit = cfg.force_hit or cfg.contact_warmup or cfg.official_serve
        self.hit_tail = 0.6 + 4.4 * cfg.contact_warmup_level if cfg.contact_warmup else 5.0
        self.incoming_min = torch.tensor(cfg.incoming_velocity_min, device=device)
        self.incoming_max = torch.tensor(cfg.incoming_velocity_max, device=device)
        if (self.incoming_min.shape != (3,) or self.incoming_max.shape != (3,)
                or not torch.isfinite(self.incoming_min).all() or not torch.isfinite(self.incoming_max).all()
                or (self.incoming_min > self.incoming_max).any()):
            raise ValueError("incoming_velocity_min/max 必须是有限三维向量，且 min <= max")
        self.varied_incoming = bool((self.incoming_min != 0).any() or (self.incoming_max != 0).any())
        self.hold_bounds = torch.tensor(((2.0, 6.0), (6.0, 20.0), (20.0, 60.0)), device=device)
        self.packet_noise_scale = torch.tensor((0.05, 0.04, 0.1), device=device)
        self.contact_target_offset = torch.tensor(cfg.contact_target_offset, device=device)
        self._allocate_state(n, device)
        super().__init__(cfg, **kwargs)
        # 球在击球截止前 0.23 s 从目标点正上方释放；按同样的阻力模型预先积分出下落高度
        self.drop_height = 0.0
        velocity = 0.0
        for _ in range(round(0.23 / self.physics_dt)):
            velocity += (cfg.gravity_z - cfg.shuttle_drag_k / cfg.shuttle_mass * abs(velocity) * velocity) * self.physics_dt
            self.drop_height -= velocity * self.physics_dt
        self.drop_velocity = velocity
        self.official_plan = (
            official_serve_plan(
                cfg.court.half_length, cfg.shuttle_mass, cfg.shuttle_drag_k, cfg.gravity_z, device=self.device
            )
            if cfg.official_serve else None
        )
        self._reset_idx(torch.arange(n, device=self.device))

    def _allocate_state(self, n, device):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(n, *shape, device=device, dtype=dtype)

        # episode 时间线
        self.clock = zeros()  # episode 内仿真时间 (s)
        self.physics_ticks = zeros(dtype=torch.long)
        self.window_end = zeros()  # 到这个时刻截断；还有命令要发时为 inf
        self.next_command_time = zeros()
        self.planned_commands = zeros(dtype=torch.long)  # 本 episode 计划命令数；S1a=1，多数课=2，S6b=3
        self.issued_commands = zeros(dtype=torch.long)
        # 当前命令
        self.holding = zeros(dtype=torch.bool)  # 保持阶段：没有正在执行的移动或击球
        self.command_scored = zeros(dtype=torch.bool)  # 当前命令已结算
        self.require_hit = zeros(dtype=torch.bool)
        self.serve = zeros(dtype=torch.bool)
        self.recovery_command = zeros(dtype=torch.bool)  # 起点到不了课程距离，只要求回到场内，不计成功率
        self.stand_target = zeros(2)
        self.strike_target = zeros(3)
        self.target_delta_v = zeros(3)
        self.deadline = zeros()
        self.command_issue = zeros()
        self.command_budget = zeros()
        self.budget_category = zeros(dtype=torch.long)
        # 独立起停辅助任务：0 保持、1 近距、2 中距、3 真实移动后停车；-1 表示未启用。
        self.auxiliary_event = zeros(dtype=torch.long)
        self.stop_command = zeros(dtype=torch.bool)
        self.moving_stop_opportunities = zeros(dtype=torch.long)
        self.moving_stop_speed_reached = zeros(dtype=torch.long)
        self.moving_stop_successes = zeros(dtype=torch.long)
        self.stop_start_speed = zeros()
        self.auxiliary_event_counts = zeros(4, dtype=torch.long)
        self.auxiliary_step_counts = zeros(4, dtype=torch.long)
        self.initial_distance = zeros()
        self.stable_time = zeros()
        self.previous_potential = zeros()
        self.previous_racket_distance = zeros()
        self.ready_seen = zeros(dtype=torch.bool)
        self.deadline_scored = zeros(dtype=torch.bool)
        self.deadline_ready = zeros(dtype=torch.bool)
        # 球与触球
        self.released = zeros(dtype=torch.bool)
        self.hit_seen = zeros(dtype=torch.bool)
        self.hit_event = zeros(dtype=torch.bool)  # 本控制步首次触球
        self.contact_end_event = zeros(dtype=torch.bool)  # 本控制步一次接触结束
        self.contact_prev = zeros(dtype=torch.bool)
        self.contact_open = zeros(dtype=torch.bool)
        self.contact_count = zeros(dtype=torch.long)
        self.hit_time = zeros()
        self.hit_position_error = zeros()
        self.grounded_hit = zeros(dtype=torch.bool)
        self.hit_ready = zeros(dtype=torch.bool)
        self.measured_impulse = zeros(3)
        self.release_velocity = zeros(3)
        self.release_offset = zeros(3)
        self.incoming_at_hit = zeros(3)
        self.hit_sweet_velocity = zeros(3)  # 首次触球时甜区线速度，仅用于回放诊断
        self.hit_racket_normal = zeros(3)  # 首次触球时球拍局部 +x 法向，仅用于回放诊断
        self.hit_ball_local = zeros(3)  # 球心相对甜区的拍面局部坐标，用于判断击中哪一面
        self.previous_ball = zeros(3)
        # 规则判定
        self.rule_resolved = zeros(dtype=torch.bool)
        self.legal_return = zeros(dtype=torch.bool)
        self.double_fault = zeros(dtype=torch.bool)
        self.serve_fault = zeros(dtype=torch.bool)
        self.net_fault = zeros(dtype=torch.bool)
        self.out_fault = zeros(dtype=torch.bool)
        self.last_hitter = zeros(dtype=torch.long)
        self.next_hitter = zeros(dtype=torch.long)
        self.fault_rewarded = zeros(dtype=torch.bool)
        self.legal_rewarded = zeros(dtype=torch.bool)
        self.contact_reward_paid = zeros()
        self.quality_reward_paid = zeros()
        # 击球误差，rewards.update_task 每步重算
        self.angle_error = zeros()
        self.magnitude_error = zeros()
        self.time_error = zeros()
        # 指令传输：带噪声、延迟和丢包的 10 维包
        self.command_uid = zeros(dtype=torch.long)
        self.pending_valid = zeros(dtype=torch.bool)
        self.pending_packet = zeros(10)
        self.pending_stamp = zeros()
        self.pending_delivery = zeros()
        self.packet_noise = zeros(3)
        self.frontend = CommandFrontend(n, device)
        # episode 统计
        self.successful_commands = zeros(dtype=torch.long)
        self.ready_commands = zeros(dtype=torch.long)
        self.recovery_commands = zeros(dtype=torch.long)
        self.single_contact_commands = zeros(dtype=torch.long)
        self.contact_commands = zeros(dtype=torch.long)
        self.timely_hit_commands = zeros(dtype=torch.long)
        self.positioned_hit_commands = zeros(dtype=torch.long)
        self.direction_hit_commands = zeros(dtype=torch.long)
        self.magnitude_hit_commands = zeros(dtype=torch.long)
        self.legal_return_commands = zeros(dtype=torch.long)
        slots = max(lesson.commands for lesson in LESSONS)
        self.recovery_command_slots = zeros(slots, dtype=torch.long)
        self.hit_command_slots = zeros(slots, dtype=torch.long)
        self.successful_command_slots = zeros(slots, dtype=torch.long)
        self.successful_hit_command_slots = zeros(slots, dtype=torch.long)
        self.successful_hit_commands = zeros(dtype=torch.long)
        self.failed_preparation_commands = zeros(dtype=torch.long)
        self.failed_support_commands = zeros(dtype=torch.long)
        self.failed_recovery_commands = zeros(dtype=torch.long)
        self.fault_commands = zeros(dtype=torch.long)
        self.reward_components = zeros(5)  # 接触、质量、规则、结算、shaping 的 episode 总量
        self.hold_good_steps = zeros()
        self.hold_total_steps = zeros()
        self.best_racket_distance = torch.full((n,), torch.inf, device=device)
        # 自适应选课用的局部表现分数
        self.command_movement_quality = zeros()
        self.command_racket_quality = zeros()
        self.command_curriculum_quality = zeros()
        self.curriculum_quality_sum = zeros()
        self.step_task_reward = zeros()  # 本控制步的任务奖励，reward manager 的 task 项读取
        self.raw_reward = zeros()  # 非负截断前的环境总奖励
        self.reward_clip_delta = zeros()  # 截断使实际奖励增加了多少
        self.reward_clip_active = zeros(dtype=torch.bool)  # 活着时的总奖励是否被截到零
        self.foot_air_time = zeros(2)  # 两脚各自已离地多久（控制步计）
        self.foot_contact_time = zeros(2)  # 两脚各自已连续着地多久（控制步计）
        self.gait_phase = zeros()  # 步态时钟相位，[0, 1)
        self.gait_frequency = zeros()  # 当前命令的步频（Hz）；0 表示这条命令不走
        self.gait_active = zeros(dtype=torch.bool)  # 本控制步是否需要移动（时钟在走）
        self.step_reward_paid = zeros()  # 当前命令已付的落脚奖励
        self.q_history = torch.zeros(6, n, 23, device=device)
        self.a_history = torch.zeros_like(self.q_history)

    def load_managers(self):
        # 观测项在管理器初始化时就会被调用一次，所以先准备好它们用到的场景句柄
        self.robot = self.scene["robot_0"]
        self.ball = self.scene["shuttle"]
        self.racket_sensor = self.scene.sensors["racket_contact_0"]
        self.feet_sensor = self.scene.sensors["feet_contact"]
        self.sweet_id = self.robot.find_bodies("racket_sweet_spot")[0][0]
        self.observation_affine = observation_affine(self.device, version=self.cfg.observation_scale_version)
        self.standing_kinematics = StandingKinematics(self.robot.joint_names, self.device)
        # 重置时的关节扰动幅度：肩、肘 0.03 rad，其余 0.015 rad
        self.reset_joint_spread = torch.tensor(
            [0.03 if "Shoulder" in name or "Elbow" in name else 0.015 for name in self.robot.joint_names],
            device=self.device,
        )
        # 步法老师只产生行为克隆标签，见 teacher.py
        self.teacher = FootworkTeacher(self.cfg.footwork_teacher, self) if self.cfg.footwork_teacher else None
        super().load_managers()

    # ------------------------------------------------------------------ reset

    def _reset_idx(self, ids):
        if self.sampler is not None:
            self.lesson[ids] = self.sampler.sample(len(ids))
        super()._reset_idx(ids)
        self._reset_robot(ids)
        if self.teacher is not None:
            self.teacher.reset(ids)
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        for buffer in (
            self.clock,
            self.physics_ticks,
            self.deadline,
            self.initial_distance,
            self.stable_time,
            self.hit_time,
            self.previous_potential,
            self.previous_racket_distance,
            self.hold_good_steps,
            self.hold_total_steps,
            self.step_task_reward,
            self.foot_air_time,
            self.foot_contact_time,
            self.gait_phase,
            self.gait_frequency,
            self.step_reward_paid,
            self.contact_count,
            self.budget_category,
            self.moving_stop_opportunities,
            self.moving_stop_speed_reached,
            self.moving_stop_successes,
            self.stop_start_speed,
            self.auxiliary_event_counts,
            self.auxiliary_step_counts,
            self.issued_commands,
            self.successful_commands,
            self.ready_commands,
            self.recovery_commands,
            self.single_contact_commands,
            self.contact_commands,
            self.timely_hit_commands,
            self.positioned_hit_commands,
            self.direction_hit_commands,
            self.magnitude_hit_commands,
            self.legal_return_commands,
            self.recovery_command_slots,
            self.hit_command_slots,
            self.successful_command_slots,
            self.successful_hit_command_slots,
            self.measured_impulse,
            self.release_velocity,
            self.target_delta_v,
            self.release_offset,
            self.incoming_at_hit,
            self.hit_sweet_velocity,
            self.hit_racket_normal,
            self.hit_ball_local,
            self.hit_position_error,
            self.angle_error,
            self.magnitude_error,
            self.time_error,
            self.packet_noise,
            self.contact_reward_paid,
            self.quality_reward_paid,
            self.successful_hit_commands,
            self.failed_preparation_commands,
            self.failed_support_commands,
            self.failed_recovery_commands,
            self.fault_commands,
            self.reward_components,
            self.command_movement_quality,
            self.command_racket_quality,
            self.command_curriculum_quality,
            self.curriculum_quality_sum,
        ):
            buffer[ids] = 0
        for flag in (
            self.require_hit,
            self.released,
            self.hit_seen,
            self.hit_event,
            self.contact_end_event,
            self.contact_prev,
            self.contact_open,
            self.grounded_hit,
            self.hit_ready,
            self.ready_seen,
            self.deadline_scored,
            self.deadline_ready,
            self.serve,
            self.recovery_command,
            self.pending_valid,
            self.rule_resolved,
            self.legal_return,
            self.double_fault,
            self.serve_fault,
            self.net_fault,
            self.out_fault,
            self.fault_rewarded,
            self.legal_rewarded,
            self.gait_active,
            self.stop_command,
        ):
            flag[ids] = False
        self.best_racket_distance[ids] = torch.inf
        self.strike_target[ids] = root
        self.stand_target[ids] = root[:, :2]
        self.frontend.reset(ids)
        # Clear delayed packets while leaving the per-environment UID monotonic.
        self.pending_valid[ids] = False
        self.q_history[:, ids] = (self.robot.data.joint_pos[ids] - self.robot.data.default_joint_pos[ids])[None]
        self.a_history[:, ids] = 0
        self._park_ball(ids)
        self.holding[ids] = True
        self.command_scored[ids] = True
        # 固定单课默认保留 20% 纯保持；独立起停辅助任务改用 10/45/30/15% 的事件配额。
        self.auxiliary_event[ids] = -1
        if self.cfg.moving_stop:
            weights = torch.tensor(self.cfg.moving_stop_event_weights, device=self.device)
            event = torch.multinomial(weights, len(ids), replacement=True)
            self.auxiliary_event[ids] = event
            self.auxiliary_event_counts[ids, event] = 1
            active = event > 0
            commands = torch.where(event == 3, 2, 1)
            self.moving_stop_opportunities[ids] = (event == 3).long()
        elif self.sampler is None:
            active = (torch.rand(len(ids), device=self.device) >= 0.2) & (self.cfg.lesson >= 2)
            commands = self.lesson_table.commands[self.lesson[ids]]
        else:
            active = self.lesson[ids] >= 2
            commands = self.lesson_table.commands[self.lesson[ids]]
        if self.cfg.contact_warmup or self.cfg.official_serve:
            active[:] = True
        commands = 1 if self.cfg.official_serve else commands
        self.planned_commands[ids] = active.long() * commands
        self.next_command_time[ids] = torch.where(
            active, 0.0 if self.cfg.official_serve else 0.5 + torch.rand(len(ids), device=self.device), torch.inf
        )
        self.window_end[ids] = torch.where(active, torch.inf, self._hold_duration(ids))
        self._send(ids, holding=True)
        if self.cfg.official_serve:
            # 在 reset 内直接发出唯一一条命令，并从 t=0 释放官方球；首个观测与首个动作就处于开球状态。
            self._reveal_commands()
            state = torch.zeros(len(ids), 13, device=self.device)
            state[:, :3] = self.official_plan.start + self.scene.env_origins[ids]
            state[:, 3] = 1
            self.ball.write_root_state_to_sim(state, env_ids=ids)
            self.released[ids] = True
            self.previous_ball[ids] = state[:, :3] - self.scene.env_origins[ids]

    def _reset_robot(self, ids):
        """按当前课的扰动强度随机关节和朝向，脚底贴地，站位在场内分层采样。"""
        n = len(ids)
        pose_scale = self.lesson_table.pose[self.lesson[ids]]
        yaw_range = self.lesson_table.yaw[self.lesson[ids]]
        if self.cfg.contact_warmup:
            pose_scale = pose_scale * self.cfg.contact_warmup_level
            yaw_range = yaw_range * self.cfg.contact_warmup_level
        if self.cfg.moving_stop:
            yaw_range = math.radians(15.0)
        if self.cfg.official_serve:
            pose_scale = torch.zeros_like(pose_scale)
            yaw_range = 0.0
        joints = self.robot.data.default_joint_pos[ids].clone()
        joints += (torch.rand_like(joints) * 2 - 1) * self.reset_joint_spread * pose_scale[:, None]
        limits = self.robot.data.soft_joint_pos_limits[ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        roll, pitch = ((torch.rand(n, device=self.device) * 2 - 1) * 0.01 * pose_scale for _ in range(2))
        yaw = (torch.rand(n, device=self.device) * 2 - 1) * yaw_range
        state = self.robot.data.default_root_state[ids].clone()
        state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        height = self.standing_kinematics.grounded_height(joints, matrix_from_quat(state[:, 3:7]))
        if self.cfg.official_serve:
            # player_cfg 的 reset_root_state_uniform 在默认根高度上加 0；不要用另一套脚底贴地高度替换它。
            height = self.robot.data.default_root_state[ids, 2]
        state[:, 2] = height + self.scene.env_origins[ids, 2]
        state[:, 7:] = 0
        if self.cfg.official_serve:
            position = self.official_plan.stand[:2].expand(n, 2)
        else:
            position, _ = points(n, self.device)
        if self.cfg.contact_warmup:
            origin = torch.tensor((-3.5, 0.0), device=self.device)
            position = origin + self.cfg.contact_warmup_level * (position - origin)
        state[:, :2] = position + self.scene.env_origins[ids, :2]
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        # reset 末尾 scene.write_data_to_sim 还会把当前目标送入执行器一次；先设成新姿态，
        # 否则延迟队列最早一项是初始化的 0 目标，长延迟环境首步会受到错误力矩。
        self.robot.set_joint_position_target(joints, env_ids=ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(joints), env_ids=ids)
        self.robot.set_joint_effort_target(torch.zeros_like(joints), env_ids=ids)
        self.robot.write_root_state_to_sim(state, env_ids=ids)

    def _park_ball(self, ids):
        """球不用时停在球场上方 8 m，不受重力。"""
        state = torch.zeros(len(ids), 13, device=self.device)
        state[:, :3] = self.scene.env_origins[ids]
        state[:, 2] += 8
        state[:, 3] = 1
        self.ball.write_root_state_to_sim(state, env_ids=ids)

    def _hold_duration(self, ids):
        """命令之间或 episode 末尾的保持时长：按课程窗口权重选短/中/长档，再均匀取值，对齐到 20 ms。"""
        n = len(ids)
        if self.cfg.contact_warmup and self.cfg.contact_warmup_level == 0:
            return torch.full((n,), 0.4, device=self.device)
        if self.sampler is None:
            group = torch.multinomial(self.lesson_table.windows[self.cfg.lesson], n, True)
        else:
            group = torch.multinomial(self.lesson_table.windows[self.lesson[ids]], 1).flatten()
        bounds = self.hold_bounds[group]
        duration = bounds[:, 0] + torch.rand(n, device=self.device) * (bounds[:, 1] - bounds[:, 0])
        if self.cfg.contact_warmup:
            duration = 0.4 + self.cfg.contact_warmup_level * (duration - 0.4)
        return torch.ceil(duration / 0.02) * 0.02

    # ------------------------------------------------------------------ 指令传输

    def _command_packet(self, ids):
        """[站位 2、击球点 3、截止时刻 1、目标 Δv 3、是否击球 1]，世界坐标。"""
        return torch.cat(
            (
                self.stand_target[ids],
                self.strike_target[ids],
                self.deadline[ids, None],
                self.target_delta_v[ids],
                self.require_hit[ids, None].float(),
            ),
            -1,
        )

    def _send(self, ids, holding=False):
        self.command_uid[ids] += 1
        packet = self._command_packet(ids)
        if holding:
            packet[:, 2:] = 0
            self.pending_valid[ids] = False
            self.frontend.receive(ids, packet, self.command_uid[ids], self.clock[ids])
            return
        noise = self.lesson_table.noise[self.lesson[ids]]
        if self.cfg.official_serve:
            # 提交侧由 player_cfg 在 reset 时直接生成确定命令，没有训练课的数据包噪声或投递延迟。
            noise = torch.zeros_like(noise)
        self.packet_noise[ids] = self.packet_noise_scale * noise[:, None]
        packet[:, :5] += (2 * torch.rand(len(ids), 5, device=self.device) - 1) * (0.05 * noise[:, None])
        packet[:, 5] += (2 * torch.rand(len(ids), device=self.device) - 1) * (0.04 * noise)
        packet[:, 6:9] *= 1 + (2 * torch.rand(len(ids), 3, device=self.device) - 1) * (0.1 * noise[:, None])
        self.pending_packet[ids] = packet
        self.pending_stamp[ids] = self.clock[ids]
        self.pending_delivery[ids] = self.clock[ids] + torch.rand(len(ids), device=self.device) * 0.04 * noise
        self.pending_valid[ids] = True
        # 新命令的首包保证送达（重传），丢包只作用于之后的更新包
        self._deliver()

    def _deliver(self):
        ids = (self.pending_valid & (self.clock >= self.pending_delivery - 1e-6)).nonzero().flatten()
        if len(ids):
            self.frontend.receive(ids, self.pending_packet[ids], self.command_uid[ids], self.pending_stamp[ids])
            self.pending_valid[ids] = False

    def _packet_updates(self):
        """执行中的命令每个控制步重发一次带噪声的更新包，5%×噪声 的概率丢包。"""
        ids = (~self.command_scored & ~self.pending_valid & ~self.holding).nonzero().flatten()
        if not len(ids):
            return
        noise = self.lesson_table.noise[self.lesson[ids]]
        if self.cfg.official_serve:
            return
        ids, noise = ids[noise > 0], noise[noise > 0]
        if not len(ids):
            return
        kept = torch.rand(len(ids), device=self.device) >= 0.05 * noise
        ids, noise = ids[kept], noise[kept]
        if not len(ids):
            return
        packet = self._command_packet(ids)
        packet[:, :5] += (2 * torch.rand(len(ids), 5, device=self.device) - 1) * (0.05 * noise[:, None])
        packet[:, 5] += (2 * torch.rand(len(ids), device=self.device) - 1) * 0.04 * noise
        packet[:, 6:9] *= 1 + (2 * torch.rand(len(ids), 3, device=self.device) - 1) * (0.1 * noise[:, None])
        self.pending_packet[ids] = packet
        self.pending_stamp[ids] = self.clock[ids]
        self.pending_delivery[ids] = self.clock[ids] + torch.rand(len(ids), device=self.device) * 0.04 * noise
        self.pending_valid[ids] = True

    # ------------------------------------------------------------------ 发行命令

    def _reveal_commands(self):
        ids = (
            ((self.clock >= self.next_command_time - self.physics_dt * 0.1)
             & (self.issued_commands < self.planned_commands))
            .nonzero()
            .flatten()
        )
        if not len(ids):
            return
        lesson = self.lesson[ids]
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        for lesson_id in lesson.unique().tolist():
            local = (lesson == lesson_id).nonzero().flatten()
            selected = ids[local]
            if self.cfg.official_serve:
                # 不论用初级接触课还是合法出球课，固定开球都保持 player_cfg 的站位与击球点。
                self.stand_target[selected] = root[local, :2]
                self.recovery_command[selected] = False
            elif self.cfg.moving_stop:
                event = self.auxiliary_event[selected]
                stopping = (event == 3) & (self.issued_commands[selected] == 1)
                self.stand_target[selected[stopping]] = root[local[stopping], :2]
                self.recovery_command[selected[stopping]] = False
                for lower, upper, near in ((0.25, 0.5, True), (0.5, 1.0, False)):
                    choose = ~stopping & ((event == 1) if near else ((event == 2) | (event == 3)))
                    chosen = selected[choose]
                    if len(chosen):
                        self.stand_target[chosen], self.recovery_command[chosen] = targets(
                            root[local[choose], :2], upper, return_recovery=True, lower=lower
                        )
                # 停车事件的前置移动只负责产生真实行走状态，不进入命令成功分母。
                lead = (event == 3) & (self.issued_commands[selected] == 0)
                self.recovery_command[selected[lead]] = True
            else:
                upper = LESSONS[lesson_id].distance[1]
                if upper > 0:
                    self.stand_target[selected], self.recovery_command[selected] = targets(
                        root[local, :2],
                        upper,
                        return_recovery=True,
                        lower=LESSONS[lesson_id].distance[0],
                    )
                else:
                    self.stand_target[selected] = root[local, :2]
                    self.recovery_command[selected] = False
        if self.cfg.moving_stop:
            self.stop_command[ids] = (self.auxiliary_event[ids] == 3) & (self.issued_commands[ids] == 1)
        distance = (self.stand_target[ids] - root[:, :2]).norm(dim=-1)
        category = torch.multinomial(torch.tensor((0.2, 0.4, 0.4), device=self.device), len(ids), True)
        self.budget_category[ids] = category
        self.initial_distance[ids] = distance
        if self.cfg.gait_clock:
            low, high = self.cfg.gait_frequency
            frequency = low + torch.rand(len(ids), device=self.device) * (high - low)
            self.gait_frequency[ids] = torch.where(distance > 0.2, frequency, 0.0)
        hit_fraction = self.lesson_table.hit_fraction[lesson]
        self.require_hit[ids] = torch.rand(len(ids), device=self.device) < hit_fraction
        if self.force_hit:
            self.require_hit[ids] = hit_fraction > 0
        # 恢复命令只要求回场，不生成击球任务，也不进入击球成功率分母。
        self.require_hit[ids] &= ~self.recovery_command[ids]
        self.serve[ids] = self.require_hit[ids] & (torch.rand(len(ids), device=self.device) < 0.25)
        if self.cfg.official_serve:
            self.serve[ids] = self.require_hit[ids]
        budget = time_budget(distance, category, torch.rand(len(ids), device=self.device))
        budget = torch.where(self.require_hit[ids], budget + 0.6, budget)
        if self.cfg.contact_warmup:
            budget = 2.0 + self.cfg.contact_warmup_level * (budget - 2.0)
            budget = torch.ceil(budget / self.step_dt) * self.step_dt
        if self.cfg.moving_stop:
            low, high = self.cfg.moving_stop_budget
            budget = low + torch.rand(len(ids), device=self.device) * (high - low)
            budget = torch.ceil(budget / self.step_dt) * self.step_dt
        if self.cfg.official_serve:
            budget = self.official_plan.hit_time.expand(len(ids))
        self.command_budget[ids] = budget
        self.command_issue[ids] = self.clock[ids]
        self.deadline[ids] = self.clock[ids] + budget
        # 击球点放在站位旁、靠持拍臂一侧，并保持在场内
        self.strike_target[ids, :2] = self.stand_target[ids]
        self.strike_target[ids, 0] += torch.where(self.stand_target[ids, 0] < -0.6, 0.4, -0.4)
        self.strike_target[ids, 1] += torch.where(self.stand_target[ids, 1] > -1.95, -0.4, 0.4)
        low = self.lesson_table.height_low[lesson]
        high = self.lesson_table.height_high[lesson]
        height = low + torch.rand(len(ids), device=self.device) * (high - low)
        self.strike_target[ids, 2] = torch.where(self.serve[ids], height.clamp_max(1.12), height)
        if self.cfg.contact_warmup:
            warm_target = root + quat_apply(
                self.robot.data.root_quat_w[ids], self.contact_target_offset.expand(len(ids), -1)
            )
            self.strike_target[ids] = warm_target + self.cfg.contact_warmup_level * (
                self.strike_target[ids] - warm_target
            )
        sweet = self.robot.data.body_pos_w[ids, self.sweet_id] - self.scene.env_origins[ids]
        self.previous_racket_distance[ids] = (sweet - self.strike_target[ids]).norm(dim=-1)
        self.target_delta_v[ids] = 0
        hits = ids[self.require_hit[ids]]
        if len(hits):
            self._sample_incoming(hits)
            self._sample_impulse(hits)
        if self.cfg.official_serve:
            # 固定开球使用与提交侧完全相同的合法 Δv；不接受随机候选失败后降级成不击球命令。
            self.recovery_command[ids] = False
            self.require_hit[ids] = True
            self.serve[ids] = True
            self.target_delta_v[ids] = self.official_plan.delta_v
        self.recovery_commands[ids] += self.recovery_command[ids].long()
        ordinal = self.issued_commands[ids]
        self.recovery_command_slots[ids, ordinal] += self.recovery_command[ids].long()
        self.hit_command_slots[ids, ordinal] += self.require_hit[ids].long()
        self.issued_commands[ids] += 1
        self.holding[ids] = False
        self.command_scored[ids] = False
        self.stable_time[ids] = 0
        # 用真实初始势能，避免短距命令第一步什么都不做就拿到势能奖励
        self.previous_potential[ids] = 1 - distance / distance.clamp_min(0.5)
        for flag in (
            self.ready_seen,
            self.deadline_ready,
            self.deadline_scored,
            self.released,
            self.hit_seen,
            self.contact_prev,
            self.contact_open,
            self.rule_resolved,
            self.legal_return,
            self.double_fault,
            self.serve_fault,
            self.net_fault,
            self.out_fault,
            self.grounded_hit,
            self.hit_ready,
        ):
            flag[ids] = False
        for buffer in (
            self.measured_impulse,
            self.contact_count,
            self.hit_time,
            self.hit_position_error,
            self.command_movement_quality,
            self.command_racket_quality,
            self.command_curriculum_quality,
            self.next_hitter,
            self.contact_reward_paid,
            self.quality_reward_paid,
            self.step_reward_paid,
        ):
            buffer[ids] = 0
        # 违例处罚、合法回球奖励和已付触球奖励都按命令记账，新命令从零开始
        self.fault_rewarded[ids] = False
        self.legal_rewarded[ids] = False
        self.angle_error[ids] = 180
        self.magnitude_error[ids] = 2
        self.time_error[ids] = 2
        self.last_hitter[ids] = torch.where(self.serve[ids], -1, 1)  # -1：本球是发球
        self._park_ball(ids)
        self._send(ids)
        tail = torch.where(self.require_hit[ids], self.hit_tail, 0.3)
        next_time = self.deadline[ids] + tail + self._hold_duration(ids)
        last = self.issued_commands[ids] == self.planned_commands[ids]
        self.next_command_time[ids] = torch.where(last, torch.inf, next_time)
        self.window_end[ids] = torch.where(last, next_time, torch.inf)
        if self.cfg.moving_stop:
            lead = (self.auxiliary_event[ids] == 3) & (self.issued_commands[ids] == 1)
            # 前置移动达到目标速度才切换；达不到则在原截止时间失败结算，不能无限等待。
            self.next_command_time[ids] = torch.where(lead, torch.inf, self.next_command_time[ids])
            self.window_end[ids] = torch.where(lead, self.deadline[ids] + 0.3, self.window_end[ids])

    def _schedule_moving_stop(self):
        """达到目标速度后只切换任务命令；身体、动作历史和执行器队列全部保持原状。"""
        if not self.cfg.moving_stop:
            return
        for kind in range(4):
            self.auxiliary_step_counts[:, kind] += (self.auxiliary_event == kind).long()
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        reached = (
            (self.auxiliary_event == 3) & (self.issued_commands == 1) & ~self.command_scored
            & (self.clock < self.deadline - self.physics_dt * 0.1) & (speed >= self.cfg.moving_stop_speed)
        )
        self.next_command_time[reached] = self.clock[reached]
        self.moving_stop_speed_reached[reached] = 1
        self.stop_start_speed[reached] = speed[reached]

    def _sample_impulse(self, ids):
        """按课程采样目标击球冲量；要求合法回球的课用弹道筛掉过不了网或出界的请求。"""
        lesson = self.lesson[ids]
        table = self.lesson_table
        legal = table.legal_required[lesson]
        azimuth = torch.deg2rad(table.azimuth[lesson])
        speed_low = table.speed_low[lesson]
        speed_span = table.speed_high[lesson] - speed_low

        def sample(index, candidates):
            # 初级课用可达的高抛；要求合法回球的课包含向下压的请求，由弹道筛选可行性
            shape = (len(index), candidates)
            az = (torch.rand(shape, device=self.device) * 2 - 1) * azimuth[index, None]
            el = torch.where(legal[index, None], torch.rand(shape, device=self.device) * 1.35 - 0.2, 0.7)
            speed = speed_low[index, None] + torch.rand(shape, device=self.device) * speed_span[index, None]
            return speed[..., None] * torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1)

        everyone = torch.arange(len(ids), device=self.device)
        self.target_delta_v[ids] = sample(everyone, 1)[:, 0]
        pending = everyone[legal]
        # 每轮给每个待定环境 16 个候选，所有课合并做一次弹道筛选，取第一个可行的；
        # 6 轮共 96 个候选，与逐个重试的上限相同，但 CPU 弹道积分的调用次数少一到两个量级。
        for _ in range(6):
            if not len(pending):
                break
            candidates = sample(pending, 16)
            good = ballistic_valid(
                self.strike_target[ids[pending]].repeat_interleave(16, 0),
                candidates.flatten(0, 1),
                mass=self.cfg.shuttle_mass,
                drag=self.cfg.shuttle_drag_k,
                dt=self.physics_dt,
                incoming=self.incoming_at_hit[ids[pending]].repeat_interleave(16, 0),
            ).view(-1, 16)
            found = good.any(dim=1)
            choice = good.float().argmax(dim=1)
            self.target_delta_v[ids[pending[found]]] = candidates[found, choice[found]]
            pending = pending[~found]
        # 96 个候选都不可行：降级为只移动的恢复命令
        failed = ids[pending]
        self.recovery_command[failed] = True
        self.require_hit[failed] = False
        self.serve[failed] = False
        self.target_delta_v[failed] = 0

    def _sample_incoming(self, ids):
        """采样释放时的世界系来速，并反推释放点，使球在截止时到达击球点。"""
        if self.cfg.official_serve:
            self.release_velocity[ids] = 0
            self.release_offset[ids] = self.official_plan.start - self.strike_target[ids]
            self.incoming_at_hit[ids] = self.official_plan.incoming
        elif self.varied_incoming:
            velocity = self.incoming_min + torch.rand(len(ids), 3, device=self.device) * (
                self.incoming_max - self.incoming_min
            )
            displacement, incoming = incoming_flight(
                velocity, self.cfg.shuttle_mass, self.cfg.shuttle_drag_k, self.physics_dt, self.cfg.gravity_z
            )
            self.release_velocity[ids] = velocity
            self.release_offset[ids] = -displacement
            self.incoming_at_hit[ids] = incoming
        else:
            self.release_velocity[ids] = 0
            self.release_offset[ids] = 0
            self.release_offset[ids, 2] = self.drop_height
            self.incoming_at_hit[ids] = 0
            self.incoming_at_hit[ids, 2] = self.drop_velocity

    # ------------------------------------------------------------------ step

    def step(self, action):
        self.hit_event.zero_()
        self.contact_end_event.zero_()
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._physics_step()
        self._deliver()
        self._packet_updates()
        self._deliver()
        self.frontend.advance(self.step_dt)
        joint_offset = self.robot.data.joint_pos - self.robot.data.default_joint_pos
        self.q_history.copy_(torch.cat((joint_offset[None], self.q_history[:-1]), 0))
        self.a_history.copy_(torch.cat((self.action_manager.action[None], self.a_history[:-1]), 0))
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._schedule_moving_stop()
        success, fell = rewards.update_task(self)
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.raw_reward.copy_(self.reward_buf)
        if self.cfg.only_positive_rewards:
            living = self.reward_buf + self.cfg.fall_penalty * fell.float()
            self.reward_clip_active.copy_(living < 0)
            clipped = rewards.clip_living_reward(self.reward_buf, self.cfg.fall_penalty, fell)
            self.reward_clip_delta.copy_(clipped - self.reward_buf)
            self.reward_buf = clipped
        else:
            self.reward_clip_active.zero_()
            self.reward_clip_delta.zero_()
        self.extras["reward_diagnostics"] = {
            "raw": self.raw_reward,
            "used": self.reward_buf,
            "clip_delta": self.reward_clip_delta,
            "clip_active": self.reward_clip_active,
        }
        # 时间截断的 episode 由 PipelinePPO 用 reset 前的末观测估值 bootstrap
        terminal = (self.reset_time_outs & ~self.reset_terminated).nonzero().flatten()
        self.extras["terminal_ids"] = terminal
        if len(terminal):
            self.extras["terminal_obs"] = {"critic": observations.critic_observation(self)[terminal]}
        ids = self.reset_buf.nonzero().flatten()
        log = None
        if len(ids):
            log = self._episode_log(ids, success, fell)
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
            self.recorder_manager.record_post_reset(ids)
        publish_episode_info(self.extras, log)
        self._reveal_commands()
        if self.teacher is not None:
            self.teacher.update(self, observations.raw_actor_observation, observations.actor_observation)
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _physics_step(self):
        if self.ball_physics:
            velocity_before, acceleration = self._apply_ball_forces()
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.recorder_manager.record_post_physics_decimation_step()
        self.scene.update(dt=self.physics_dt)
        self.physics_ticks += 1
        self.clock.copy_(self.physics_ticks * self.physics_dt)
        if self.ball_physics:
            self._judge_ball(velocity_before, acceleration)

    def _apply_ball_forces(self):
        """到点释放球，并按二次阻力 + 重力给球施加外力（球体本身关闭了 PhysX 重力）。"""
        ids = (
            (self.require_hit & ~self.released & ~self.command_scored
             & (self.clock >= self.deadline - 0.23 - self.physics_dt * 0.1))
            .nonzero()
            .flatten()
        )
        if len(ids):
            state = torch.zeros(len(ids), 13, device=self.device)
            state[:, :3] = self.strike_target[ids] + self.release_offset[ids] + self.scene.env_origins[ids]
            state[:, 3] = 1
            state[:, 7:10] = self.release_velocity[ids]
            self.ball.write_root_state_to_sim(state, env_ids=ids)
            self.released[ids] = True
            self.previous_ball[ids] = state[:, :3] - self.scene.env_origins[ids]
        velocity = self.ball.data.root_lin_vel_w.clone()
        acceleration = -self.cfg.shuttle_drag_k / self.cfg.shuttle_mass * velocity.norm(dim=-1, keepdim=True) * velocity
        acceleration[:, 2] += self.cfg.gravity_z
        acceleration *= self.released[:, None]
        force = quat_apply_inverse(self.ball.data.root_quat_w, acceleration * self.cfg.shuttle_mass)
        self.ball.permanent_wrench_composer.set_forces_and_torques(
            forces=force[:, None], torques=torch.zeros_like(force[:, None]), is_global=False
        )
        return velocity, acceleration

    def _judge_ball(self, velocity_before, acceleration):
        """一个物理步之后：检测球拍触球、累计冲量，按规则判发球超高、连击、下网、出界和落地。"""
        if not self.released.any():
            return  # 没有任何环境的球在场上：触球、冲量和规则状态都不会变
        contact = self.racket_sensor.data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 1.0
        contact &= self.released
        new = contact & ~self.contact_prev & ~self.rule_resolved
        first = new & ~self.hit_seen
        self.hit_event |= first
        self.contact_commands += first.long()
        self.hit_seen |= first
        self.contact_open |= first
        self.hit_time[first] = self.clock[first]
        ball = self.ball.data.root_pos_w - self.scene.env_origins
        self.hit_position_error[first] = (ball[first] - self.strike_target[first]).norm(dim=-1)
        if first.any():
            # 支撑和站位只在有环境首次触球的物理步读取，其余物理步跳过
            root = self.robot.data.root_pos_w - self.scene.env_origins
            racket_ground = (
                self.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 3
            )
            in_place = (
                ((root[:, :2] - self.stand_target).norm(dim=-1) <= 0.2 + 1e-6)
                & (self.robot.data.projected_gravity_b[:, 2] <= -math.cos(math.pi / 12))  # 倾角 ≤ 15°
                & ~racket_ground
            )
            self.grounded_hit[first] = observations.foot_support(self).any(dim=-1)[first]
            # 挥拍本身会带来躯干速度和角速度，触球瞬间不再要求静止：
            # 只要求此前已 ready、仍在站位 0.2 m 内、躯干直立、球拍未触地；击后恢复由结算时的稳定 0.3 s 把关。
            # 普通课沿用“此前 ready”作为接触准备条件；官方开球从 t=0 挥拍，hit_ready 只记录
            # 接触瞬间的实际站位/姿态，ready_seen 仍在严格成功判定中单独检查，不能省略。
            self.hit_ready[first] = (
                in_place[first] if self.cfg.official_serve else (in_place & self.ready_seen)[first]
            )
            self.hit_sweet_velocity[first] = self.robot.data.body_lin_vel_w[first, self.sweet_id]
            normal = quat_apply(
                self.robot.data.body_quat_w[first, self.sweet_id],
                torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(int(first.sum()), -1),
            )
            self.hit_racket_normal[first] = normal
            self.hit_ball_local[first] = quat_apply_inverse(
                self.robot.data.body_quat_w[first, self.sweet_id],
                ball[first] - (self.robot.data.body_pos_w[first, self.sweet_id] - self.scene.env_origins[first]),
            )
        self.contact_count += new.long()
        impulse = self.cfg.shuttle_mass * (self.ball.data.root_lin_vel_w - velocity_before - acceleration * self.physics_dt)
        self.measured_impulse += impulse * self.contact_open[:, None]
        ended = self.contact_open & ~contact & self.contact_prev
        self.contact_end_event |= ended
        self.contact_open &= ~ended
        self.contact_prev.copy_(contact)
        active = self.released & ~self.rule_resolved
        wrong = new & active & (self.next_hitter != 0)  # 连击
        high = new & active & (self.last_hitter < 0) & (ball[:, 2] > 1.15)  # 发球超高
        self.double_fault |= wrong
        self.serve_fault |= high
        valid = new & active & ~wrong & ~high
        self.last_hitter[valid] = 0
        self.next_hitter[valid] = 1
        shot_active = active & ~wrong & ~high
        net = is_net_fault(self.previous_ball, ball, self.cfg.court) & shot_active
        out = is_out_of_bounds(ball, self.cfg.court) & shot_active & (self.last_hitter >= 0)
        landed = (ball[:, 2] <= 0.03) & shot_active & ~net & ~out
        self.net_fault |= net
        self.out_fault |= out
        self.legal_return |= landed & (ball[:, 0] >= 0) & (self.last_hitter == 0)
        self.rule_resolved |= wrong | high | net | out | landed
        self.previous_ball.copy_(ball)

    def _episode_log(self, ids, success, fell):
        """reset 前汇总这些环境本 episode 的指标；自适应选课在这里更新进步估计。"""
        success = success[ids] & (self.clock[ids] >= self.window_end[ids] - self.physics_dt * 0.1) & ~fell[ids]
        fell = fell[ids]
        lesson = self.lesson[ids]
        hits = self.hit_command_slots[ids].sum(dim=1)
        successful_hits = self.successful_hit_command_slots[ids].sum(dim=1)
        eligible = self.issued_commands[ids] - self.recovery_commands[ids]
        hold_quality = self.hold_good_steps[ids] / self.hold_total_steps[ids].clamp_min(1)
        best = self.best_racket_distance[ids]
        continuous = continuous_multi_hit_success(success, successful_hits)
        multi_hit = self.planned_commands[ids] >= 3
        table = self.lesson_table
        log = {
            "Pipeline/success": success.float().mean(),
            "Pipeline/fall": fell.float().mean(),
            "Pipeline/hold_quality": hold_quality.mean(),
            "Pipeline/command_success_rate": masked_mean_rate(self.successful_commands[ids], eligible),
            "Pipeline/hit_command_success_rate": masked_mean_rate(successful_hits, hits),
            "Pipeline/continuous_multi_hit_success": masked_mean_rate(continuous.long(), multi_hit.long()),
            "Pipeline/arrival_rate": masked_mean_rate(self.ready_commands[ids], eligible),
            "Pipeline/recovery_command_rate": masked_mean_rate(self.recovery_commands[ids], self.issued_commands[ids]),
            "Pipeline/single_contact_rate": masked_mean_rate(self.single_contact_commands[ids], hits),
            "Pipeline/contact_rate": masked_mean_rate(self.contact_commands[ids], hits),
            "Pipeline/contacts_per_episode": self.contact_commands[ids].float().mean(),
            "Pipeline/best_racket_distance": masked_mean_rate(best.nan_to_num(posinf=0.0), torch.isfinite(best).float()),
            "Pipeline/hit_timing_rate": masked_mean_rate(self.timely_hit_commands[ids], hits),
            "Pipeline/hit_position_rate": masked_mean_rate(self.positioned_hit_commands[ids], hits),
        }
        active = self.planned_commands[ids] > 0
        log["Pipeline/active_episode_success"] = masked_mean_rate((success & active).long(), active.long())
        log["Pipeline/hold_only_success"] = masked_mean_rate((success & ~active).long(), (~active).long())
        if self.cfg.moving_stop:
            opportunities = self.moving_stop_opportunities[ids]
            reached = self.moving_stop_speed_reached[ids]
            stopped = self.moving_stop_successes[ids]
            log["Pipeline/moving_stop/speed_reached_rate"] = masked_mean_rate(reached, opportunities)
            log["Pipeline/moving_stop/stop_success_given_speed"] = masked_mean_rate(stopped, reached)
            log["Pipeline/moving_stop/joint_success_rate"] = masked_mean_rate(stopped, opportunities)
            log["Pipeline/moving_stop/start_speed"] = masked_mean_rate(self.stop_start_speed[ids], reached)
            log["Pipeline/count/moving_stop_opportunities"] = opportunities.sum()
            log["Pipeline/count/moving_stop_speed_reached"] = reached.sum()
            log["Pipeline/count/moving_stop_successes"] = stopped.sum()
            events = self.auxiliary_event_counts[ids].sum(dim=0)
            steps = self.auxiliary_step_counts[ids].sum(dim=0)
            for kind, name in enumerate(("hold", "near", "medium", "moving_stop")):
                log[f"Pipeline/moving_stop/event_share/{name}"] = events[kind] / events.sum().clamp_min(1)
                log[f"Pipeline/moving_stop/control_step_share/{name}"] = steps[kind] / steps.sum().clamp_min(1)
        for index, item in enumerate(LESSONS):
            selected = lesson == index
            if selected.any():
                prefix = f"Pipeline/lesson/{item.name}"
                log[f"{prefix}/resets"] = selected.sum()
                log[f"{prefix}/success"] = success[selected].float().mean()
                log[f"{prefix}/command_success_rate"] = masked_mean_rate(
                    self.successful_commands[ids][selected], eligible[selected]
                )
                if item.commands >= 3:
                    log[f"{prefix}/continuous_multi_hit_success"] = masked_mean_rate(
                        continuous[selected].long(), multi_hit[selected].long()
                    )
                log[f"{prefix}/count/episodes"] = selected.sum()
                log[f"{prefix}/count/successes"] = success[selected].sum()
                log[f"{prefix}/count/commands"] = eligible[selected].sum()
                log[f"{prefix}/count/successful_commands"] = self.successful_commands[ids][selected].sum()
        for index in range(self.successful_command_slots.shape[1]):
            issued = (self.issued_commands[ids] > index).long()
            if issued.any():
                prefix = f"Pipeline/command/{index + 1}"
                log[f"{prefix}/success_rate"] = masked_mean_rate(
                    self.successful_command_slots[ids, index], issued - self.recovery_command_slots[ids, index]
                )
                log[f"{prefix}/hit_success_rate"] = masked_mean_rate(
                    self.successful_hit_command_slots[ids, index], self.hit_command_slots[ids, index]
                )
                log[f"{prefix}/count/episodes"] = issued.sum()
                log[f"{prefix}/count/commands"] = (issued - self.recovery_command_slots[ids, index]).sum()
                log[f"{prefix}/count/successes"] = self.successful_command_slots[ids, index].sum()
                log[f"{prefix}/count/hits"] = self.hit_command_slots[ids, index].sum()
                log[f"{prefix}/count/successful_hits"] = self.successful_hit_command_slots[ids, index].sum()
        for name, value in {
            "episodes": torch.ones_like(eligible), "hits": hits, "commands": eligible,
            "successful_commands": self.successful_commands[ids], "successful_episodes": success.long(),
            "successful_hits": successful_hits, "falls": fell.long(),
            "active_episodes": active.long(), "active_successes": (success & active).long(),
            "hold_episodes": (~active).long(), "hold_successes": (success & ~active).long(),
            "contacts": self.contact_commands[ids], "single_contacts": self.single_contact_commands[ids],
            "ready_commands": self.ready_commands[ids], "timely_hits": self.timely_hit_commands[ids],
            "positioned_hits": self.positioned_hit_commands[ids],
            "direction_hits": self.direction_hit_commands[ids],
            "direction_requests": hits * table.direction_required[lesson],
            "magnitude_hits": self.magnitude_hit_commands[ids],
            "magnitude_requests": hits * table.magnitude_required[lesson],
            "legal_hits": self.legal_return_commands[ids], "legal_requests": hits * table.legal_required[lesson],
            "issued_commands": self.issued_commands[ids], "recovery_commands": self.recovery_commands[ids],
            "failed_preparation": self.failed_preparation_commands[ids],
            "failed_support": self.failed_support_commands[ids],
            "failed_recovery": self.failed_recovery_commands[ids], "faults": self.fault_commands[ids],
            "three_hit_episodes": multi_hit.long(), "three_hit_successes": continuous.long(),
        }.items():
            log[f"Pipeline/count/{name}"] = value.sum()
        for name, count in (
            ("preparation", self.failed_preparation_commands), ("support", self.failed_support_commands),
            ("recovery", self.failed_recovery_commands), ("fault", self.fault_commands),
        ):
            log[f"Pipeline/hit_failure/{name}"] = masked_mean_rate(count[ids], hits)
        for index, name in enumerate(("contact", "quality", "rule", "settlement", "shaping")):
            log[f"Pipeline/reward/{name}"] = self.reward_components[ids, index].mean()
        requirement_metrics = {
            "direction_required": ("Pipeline/hit_direction_rate", self.direction_hit_commands),
            "magnitude_required": ("Pipeline/hit_magnitude_rate", self.magnitude_hit_commands),
            "legal_required": ("Pipeline/legal_return_rate", self.legal_return_commands),
        }
        for requirement in self.logged_requirements:
            name, passed = requirement_metrics[requirement]
            log[name] = masked_mean_rate(passed[ids], hits * getattr(table, requirement)[lesson])
        if self.sampler is not None:
            # 未结算的当前命令也计入它的局部分数
            pending = ~self.command_scored[ids] & ~self.recovery_command[ids]
            command_scores = self.curriculum_quality_sum[ids] + self.command_curriculum_quality[ids] * pending.float()
            score = curriculum_performance_score(hold_quality, command_scores, eligible, fell)
            log["Pipeline/curriculum_score"] = score.mean()
            self.sampler.update(lesson, score)
            for index, item in enumerate(LESSONS):
                log[f"Pipeline/curriculum/{item.name}/score"] = self.sampler.last_score[index]
                log[f"Pipeline/curriculum/{item.name}/progress"] = self.sampler.progress[index]
                log[f"Pipeline/curriculum/{item.name}/probability"] = self.sampler.probabilities[index]
        return log
