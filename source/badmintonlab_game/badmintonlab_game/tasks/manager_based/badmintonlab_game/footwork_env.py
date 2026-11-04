"""单机步法训练环境：发球机从对面喂球，只要求机器人在球下降到击球参考高度时站到位，不要求击中。

一局 20 s 连续喂球。每个球的流程：

1. 发球：以机器人当前位置为圆心、按课程级别的半径随机取一个“要站的位置”，球的击球参考点在它右前方
   （与提交配置 player_cfg 的约定相同：球在身前 0.45 m、右侧 0.45 m）；发球机解出初速度，让球在计划时刻
   正好下降经过参考高度 1.0 m。回合状态置为“该我击球、已开球”。
2. 结算：到计划时刻，按人离要站的位置的距离结算到位奖励，记一次成败；回合状态置为“对方击球”，
   相当于假装自己已经回球。球继续飞，落在哪都不再管。
3. 间隔 0.6–1.2 s 后发下一球。这段时间奖励回到准备位置（半场中心）。

观测直接用提交配置 ``player_cfg.ObsCfg``，所以步法阶段的存档可以原样接着练击球。
课程按每个球场的到位率逐级升降，有两种算法（``curriculum_mode``）：

- ``"window"``（原版，三条对照线用）：最近 8 球的到位率，升降级时清空记录，所以每级至少打满 8 个新球；
  混入的低级别球也计入。训练早期第 1 级几乎到不了时，所有球场会在第 0、1 级之间同步来回。
- ``"ema"``（修正线用）：到位率的滑动平均，升降级时不清空；每级至少打 ``curriculum_min_balls`` 球才能再变；
  只用当前级别的球更新，混入的低级别球不计。

- ``"grid"``（限时步法用）：所有球场共用一张“距离 × 时间”网格，按格子的成功率逐格解锁，只增不减
  （``mdp/grid_curriculum.py``）。

另外按级别分开统计到位率、到位距离、“没动”的比例和摔倒，写进训练日志（``Footwork/L<级别>/...``）。
打开 ``goal_command_enabled`` 时，环境每步算一个“往目标走”的速度指令 ``goal_cmd``，给速度跟踪奖励用。

限时步法的两个开关（默认关，旧任务不受影响）：

- ``arrive_mode = "capture"``：结算时用捕获点 ξ = 躯干位置 + 水平速度 / ``capture_omega`` 判断是否到位，
  冲过头的不算；
- ``hold_time > 0``：结算后再过 ``hold_time`` 秒判一次“保持”（仍在圈内、至少一只脚着地、水平速度低于
  ``hold_max_speed``、没摔），两次都满足才算到位。课程、统计和“保持”奖励都在这时结算；保持期间摔倒算没到位。
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply_inverse

from .mdp.feeder import FeederTable
from .mdp.grid_curriculum import REPLAY, WEIGHTED, GridCurriculum


class FootworkEnv(ManagerBasedRLEnv):
    PARKED = 0  # 球停在发球机处，等待发出
    INCOMING = 1  # 球飞来途中
    DONE = 2  # 本球已结算

    def __init__(self, cfg, render_mode=None, **kwargs):
        # 观测管理器在父类构造时就会调用一遍各观测函数来确定维数，价值网络的特权观测要读下面这些缓冲区，
        # 所以在父类构造之前按配置里的球场数和设备先建好
        self._init_buffers(cfg, int(cfg.scene.num_envs), torch.device(cfg.sim.device))
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._robot: Articulation = self.scene["robot_0"]
        self._shuttle: RigidObject = self.scene["shuttle"]
        self._drag_k = float(cfg.shuttle_drag_k)
        self._mass = float(cfg.shuttle_mass)
        self._g_vec = torch.tensor((0.0, 0.0, float(cfg.gravity_z)), device=self.device)
        self.feeder = FeederTable(
            self.device,
            self._drag_k / self._mass,
            float(cfg.gravity_z),
            float(cfg.hit_ref_height),
            time_range=tuple(getattr(cfg, "feeder_time_range", (0.8, 3.0))),
            physics_dt=self.physics_dt,
        )
        self._feet_sensor = self.scene.sensors["feet_contact"]
        # 前前一步的动作（a_{t-2}），二阶差分惩罚用；动作管理器自己只存当前和上一步
        self._action_prev2 = torch.zeros_like(self.action_manager.action)
        print(
            f"[footwork] 发球机速度表 {self.feeder.shape}，有效格点 {self.feeder.valid_fraction:.1%}，"
            f"最大残差 {self.feeder.max_residual * 100:.2f} cm"
        )
        self._reset_ball_state(torch.arange(self.num_envs, device=self.device))
        # AMP：判别器看最近 4 个控制步的状态。每个控制步在物理仿真之后只记一帧，与 50 fps 的参考动作对齐。
        # （课程组原版在仿真前后各记一帧，两帧之间机器人没动，样本里总有一帧重复，参考动作里却没有）
        self._amp_joint_ids = None
        if getattr(cfg, "enable_amp", False):
            from .amp.motion import T1_DOF_NAMES, TRANSITION_STEPS

            ids, names = self._robot.find_joints(list(T1_DOF_NAMES), preserve_order=True)
            if tuple(names) != tuple(T1_DOF_NAMES):
                raise RuntimeError(f"AMP 关节顺序不对：{names}")
            self._amp_joint_ids = ids
            self._amp_history = self._amp_state().unsqueeze(1).repeat(1, TRANSITION_STEPS, 1)

    def _amp_state(self) -> torch.Tensor:
        from .amp.motion import build_amp_state

        return build_amp_state(
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self._robot.data.joint_pos[:, self._amp_joint_ids],
            self._robot.data.joint_vel[:, self._amp_joint_ids],
        )

    def _init_buffers(self, cfg, n: int, dev: torch.device):
        # 回合状态（观测函数 turn_flags 读取）：0 = 自己，1 = 发球机（相当于对方）
        self.next_hitter = torch.ones(n, dtype=torch.long, device=dev)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=dev)
        # 喂球状态
        self.ball_state = torch.zeros(n, dtype=torch.long, device=dev)
        self.ball_clock = torch.zeros(n, device=dev)
        self.next_launch_time = torch.zeros(n, device=dev)
        self.cross_time = torch.zeros(n, device=dev)
        self.stand_target = torch.zeros((n, 2), device=dev)
        self.hit_point = torch.zeros((n, 2), device=dev)
        self.ball_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_point = torch.tensor(cfg.ready_point, device=dev).expand(n, 2).clone()
        self.hit_offset = torch.tensor(cfg.hit_offset, device=dev)
        self.target_distance = torch.zeros(n, device=dev)
        self.target_progress = torch.zeros(n, device=dev)
        # 本球按哪一级出的（混入低级别时与 level 不同）、发球时离要站的位置多远
        self.ball_level = torch.zeros(n, dtype=torch.long, device=dev)
        self.launch_distance = torch.zeros(n, device=dev)
        # 速度指令：往当前目标（来球时是要站的位置，结算后是准备位置）走的水平速度，球场坐标
        self.goal_cmd = torch.zeros((n, 2), device=dev)
        # 到点结算事件（奖励函数读取，算完奖励后清零）
        self.arrive_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arrive_distance = torch.zeros(n, device=dev)
        self.arrive_speed = torch.zeros(n, device=dev)
        # 判定用的距离：arrive_mode = "torso" 时就是躯干距离，"capture" 时是捕获点距离（到位奖励读它）
        self.arrive_judge_distance = torch.zeros(n, device=dev)
        self.arrive_xi_distance = torch.zeros(n, device=dev)
        # 结算后的保持（hold_time > 0 时用）：等待判定中、判定时刻、结算那一刻是否到位、保持事件和结果
        self.hold_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_deadline = torch.zeros(n, device=dev)
        self.hold_cross_success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        # 这一步是否在保持期间摔倒（评测脚本据此把摔倒记在这一球上）
        self.hold_failed = torch.zeros(n, dtype=torch.bool, device=dev)
        # 击球前准备窗口（arrive_mode = "ready"，doc/12 L3）：窗口内一直满足条件才算到位。
        # ready_cond 为这一步条件是否成立，ready_since 为条件连续成立的起点（算提前量），
        # ready_step、ready_event 给奖励函数读（后者算完奖励后清零）
        self.ready_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_cond = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_since = torch.zeros(n, device=dev)
        self.ready_step = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arrive_lead = torch.zeros(n, device=dev)
        self.stat_lead_sum = torch.zeros(n, device=dev)
        # 窗口长度 Δ 是全场共用的课程变量，按成功率在 ready_window_range 内调整
        self.ready_delta = float(getattr(cfg, "ready_window_init", 0.25))
        self._ready_balls = 0.0
        self._ready_succ = 0.0
        self._ready_last_rate = float("nan")
        # 本球的实际飞行时间；网格课程下本球的来历和所在格子
        self.launch_flight = torch.zeros(n, device=dev)
        self.ball_kind = torch.zeros(n, dtype=torch.long, device=dev)
        self.ball_cell = torch.zeros(n, dtype=torch.long, device=dev)
        self.grid = GridCurriculum(cfg, dev) if getattr(cfg, "curriculum_mode", "window") == "grid" else None
        self._grid_snapshot_step = -1
        # 课程
        levels = cfg.curriculum_levels
        self.level_radius = torch.tensor([lv["radius"] for lv in levels], device=dev)
        self.level_time = torch.tensor([lv["flight_time"] for lv in levels], device=dev)
        self.level = torch.full((n,), int(cfg.curriculum_start_level), dtype=torch.long, device=dev)
        self.window = int(cfg.curriculum_window)
        self.success_hist = torch.zeros((n, self.window), dtype=torch.bool, device=dev)
        self.success_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.success_ema = torch.full((n,), float(getattr(cfg, "curriculum_ema_init", 0.5)), device=dev)
        self.balls_at_level = torch.zeros(n, dtype=torch.long, device=dev)
        # 统计（写进训练日志）
        self.stat_arrivals = torch.zeros(n, device=dev)
        self.stat_successes = torch.zeros(n, device=dev)
        self.stat_distance_sum = torch.zeros(n, device=dev)
        # 分级别统计：全场累计，每 stats_window_steps 个控制步结算一次
        num_levels = len(levels)
        self.lvl_settled = torch.zeros(num_levels, device=dev)
        self.lvl_success = torch.zeros(num_levels, device=dev)
        self.lvl_distance = torch.zeros(num_levels, device=dev)
        self.lvl_still = torch.zeros(num_levels, device=dev)
        self.lvl_fell = torch.zeros(num_levels, device=dev)
        self.idle_fell = torch.zeros(1, device=dev)
        self._level_log: dict[str, float] = {}
        self._level_log_step = -1

    # ------------------------------------------------------------------
    # 每步
    # ------------------------------------------------------------------

    def step(self, action: torch.Tensor):
        self._action_prev2.copy_(self.action_manager.prev_action)
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self._apply_shuttle_forces()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.ball_clock += self.step_dt
        if self._amp_joint_ids is not None:
            # 在回合重置之前记下，摔倒那一步的动作也交给判别器
            self._amp_history.copy_(torch.cat((self._amp_history[:, 1:], self._amp_state().unsqueeze(1)), dim=1))
            self.extras["amp_transition"] = self._amp_history.flatten(1).clone()
        self._update_ball()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        # 摔倒按“正在接哪一级的球”归档；两球之间（没有来球时）摔的单独记。保持期间摔倒算在这一球上
        incoming = self.ball_state == self.INCOMING
        if self._hold_enabled():
            failed = self.hold_pending & self.reset_terminated
            self.hold_failed.copy_(failed)
            if bool(failed.any()):
                self.hold_ok &= ~failed
                self._finish_ball(failed, torch.zeros_like(failed))
                self.hold_pending &= ~failed
            incoming = incoming | failed
        self.lvl_fell.index_add_(0, self.ball_level, (self.reset_terminated & incoming).float())
        self.idle_fell += (self.reset_terminated & ~incoming).float().sum()
        if self._amp_joint_ids is not None:
            self.extras["amp_fallen"] = self.reset_terminated.clone()
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.arrive_event.zero_()
        self.hold_event.zero_()
        self.ready_event.zero_()
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_ids)
            self._reset_idx(reset_ids)
            self.recorder_manager.record_post_reset(reset_ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        if getattr(self.cfg, "goal_command_enabled", False):
            # 与 Isaac Lab 的指令管理器一样放在奖励之后：下一步的奖励用的是这一步结束时（策略看到的局面）定下的指令
            self._update_goal_command()
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _apply_shuttle_forces(self):
        """重力加二次空气阻力，与评测环境相同；停在发球机处的球不受力，悬在空中等待发出。"""
        velocity = self._shuttle.data.root_lin_vel_w
        force = -self._drag_k * torch.linalg.norm(velocity, dim=-1, keepdim=True) * velocity + self._mass * self._g_vec
        force = torch.where((self.ball_state != self.PARKED).unsqueeze(-1), force, torch.zeros_like(force))
        force_b = quat_apply_inverse(self._shuttle.data.root_quat_w, force)
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b.unsqueeze(1), torques=torch.zeros_like(force_b).unsqueeze(1), is_global=False
        )

    def _base_xy(self) -> torch.Tensor:
        return (self._robot.data.root_pos_w - self.scene.env_origins)[:, :2]

    def _update_ball(self):
        # 缓冲区一律原地更新：训练时环境在 torch.inference_mode 里步进，回放脚本可能不在，
        # 原地更新在两种模式下都安全；整体重新赋值会把它们变成推理张量，出了推理模式就不能再原地改
        base_xy = self._base_xy()
        incoming = self.ball_state == self.INCOMING
        distance = torch.linalg.norm(base_xy - self.stand_target, dim=-1)
        self.target_progress.copy_(torch.where(incoming, self.target_distance - distance, torch.zeros_like(distance)))
        self.target_distance.copy_(torch.where(incoming, distance, self.target_distance))

        if self._ready_enabled():
            self._update_ready(base_xy, distance, incoming)

        # 到计划时刻：结算这一球
        cross = incoming & (self.ball_clock >= self.cross_time)
        if bool(cross.any()):
            velocity = self._robot.data.root_lin_vel_w[:, :2]
            speed = torch.linalg.norm(velocity, dim=-1)
            counted = cross & self.ball_valid
            self.arrive_event |= counted
            self.arrive_distance.copy_(torch.where(cross, distance, self.arrive_distance))
            self.arrive_speed.copy_(torch.where(cross, speed, self.arrive_speed))
            mode = getattr(self.cfg, "arrive_mode", "torso")
            if mode in ("capture", "ready"):
                # 捕获点（线性倒立摆）：这一步踩在哪里才能停住。速度 1.2 m/s 以上时，躯干压在目标上、ξ 也已出圈
                xi = base_xy + velocity / float(self.cfg.capture_omega)
                xi_dist = torch.linalg.norm(xi - self.stand_target, dim=-1)
                self.arrive_xi_distance.copy_(torch.where(cross, xi_dist, self.arrive_xi_distance))
            judge = xi_dist if mode == "capture" else distance
            self.arrive_judge_distance.copy_(torch.where(cross, judge, self.arrive_judge_distance))
            success = judge < float(self.cfg.arrive_tolerance)
            if mode == "ready":
                # 到位 = 击球前 Δ 秒到击球这段窗口里每一步都准备好（_update_ready 已把这一步算进去）
                success = self.ready_ok.clone()
                lead = torch.where(self.ready_cond, self.ball_clock - self.ready_since, torch.zeros_like(distance))
                self.arrive_lead.copy_(torch.where(cross, lead, self.arrive_lead))
                self.stat_lead_sum += torch.where(counted, lead, torch.zeros_like(lead))
                self.ready_event |= counted & success
                self._ready_record(counted, success)
            if self._hold_enabled():
                # 先不结算成败，hold_time 秒后再判一次（_resolve_hold）
                self.hold_pending |= counted
                self.hold_deadline.copy_(
                    torch.where(counted, self.ball_clock + float(self.cfg.hold_time), self.hold_deadline)
                )
                self.hold_cross_success.copy_(torch.where(counted, success, self.hold_cross_success))
            else:
                self.stat_arrivals += counted.float()
                self.stat_successes += (counted & success).float()
                self.stat_distance_sum += torch.where(counted, distance, torch.zeros_like(distance))
                self._record_level_stats(counted, success, distance)
                self._record_success(counted, success)
            self.ball_state.copy_(torch.where(cross, torch.full_like(self.ball_state, self.DONE), self.ball_state))
            self.next_hitter.copy_(torch.where(cross, torch.ones_like(self.next_hitter), self.next_hitter))
            self.last_hitter.copy_(torch.where(cross, torch.zeros_like(self.last_hitter), self.last_hitter))
            gap_lo, gap_hi = self.cfg.launch_gap
            gap = gap_lo + (gap_hi - gap_lo) * torch.rand(self.num_envs, device=self.device)
            self.next_launch_time.copy_(torch.where(cross, self.ball_clock + gap, self.next_launch_time))

        # 保持期满：判第二次
        if self._hold_enabled():
            resolve = self.hold_pending & (self.ball_clock >= self.hold_deadline)
            if bool(resolve.any()):
                self._resolve_hold(resolve, base_xy)

        # 到发球时刻：发下一球（保持判定完之后）
        launch = (self.ball_state != self.INCOMING) & ~self.hold_pending & (self.ball_clock >= self.next_launch_time)
        if bool(launch.any()):
            self._launch(launch.nonzero(as_tuple=False).squeeze(-1), base_xy)

    def _ready_enabled(self) -> bool:
        return getattr(self.cfg, "arrive_mode", "torso") == "ready"

    def _update_ready(self, base_xy: torch.Tensor, distance: torch.Tensor, incoming: torch.Tensor):
        """准备窗口：躯干和捕获点都在圈内、水平速度低于 ready_max_speed、至少一只脚着地、倾斜不超过 ready_max_tilt_deg。"""
        cfg = self.cfg
        tol = float(cfg.arrive_tolerance)
        velocity = self._robot.data.root_lin_vel_w[:, :2]
        speed = torch.linalg.norm(velocity, dim=-1)
        xi = base_xy + velocity / float(cfg.capture_omega)
        xi_dist = torch.linalg.norm(xi - self.stand_target, dim=-1)
        grounded = (torch.linalg.norm(self._feet_sensor.data.net_forces_w, dim=-1) > 1.0).any(dim=-1)
        upright = -self._robot.data.projected_gravity_b[:, 2] > math.cos(math.radians(float(cfg.ready_max_tilt_deg)))
        cond = incoming & (distance < tol) & (xi_dist < tol) & (speed < float(cfg.ready_max_speed)) & grounded & upright
        started = cond & ~self.ready_cond
        self.ready_since.copy_(torch.where(started, self.ball_clock, self.ready_since))
        self.ready_cond.copy_(cond)
        in_window = incoming & (self.cross_time - self.ball_clock <= self.ready_delta + 1e-6)
        self.ready_ok &= ~in_window | cond
        self.ready_step.copy_(in_window & cond)

    def _ready_record(self, counted: torch.Tensor, success: torch.Tensor):
        """窗口长度的课程：每 ready_window_min_balls 个球评估一次成功率，高于 promote 就加长一档，低于 demote 就缩短一档。"""
        cfg = self.cfg
        if self.grid is not None:
            counted = counted & ((self.ball_kind == WEIGHTED) | (self.ball_kind == REPLAY))
        self._ready_balls += float(counted.sum())
        self._ready_succ += float((counted & success).sum())
        if self._ready_balls < float(cfg.ready_window_min_balls):
            return
        rate = self._ready_succ / self._ready_balls
        lo, hi = (float(x) for x in cfg.ready_window_range)
        step = float(cfg.ready_window_step)
        if rate >= float(cfg.ready_window_promote):
            self.ready_delta = min(hi, self.ready_delta + step)
        elif rate <= float(cfg.ready_window_demote):
            self.ready_delta = max(lo, self.ready_delta - step)
        self._ready_last_rate = rate
        self._ready_balls = 0.0
        self._ready_succ = 0.0

    def _hold_enabled(self) -> bool:
        return float(getattr(self.cfg, "hold_time", 0.0)) > 0.0

    def _resolve_hold(self, resolve: torch.Tensor, base_xy: torch.Tensor):
        """结算 hold_time 秒后：结算时已到位，且现在仍在圈内、至少一只脚着地、水平速度低于 hold_max_speed，才算这一球到位。"""
        cfg = self.cfg
        distance = torch.linalg.norm(base_xy - self.stand_target, dim=-1)
        speed = torch.linalg.norm(self._robot.data.root_lin_vel_w[:, :2], dim=-1)
        grounded = (torch.linalg.norm(self._feet_sensor.data.net_forces_w, dim=-1) > 1.0).any(dim=-1)
        ok = (
            self.hold_cross_success
            & (distance < float(cfg.arrive_tolerance))
            & grounded
            & (speed < float(cfg.hold_max_speed))
        )
        self.hold_event |= resolve
        self.hold_ok.copy_(torch.where(resolve, ok, self.hold_ok))
        self._finish_ball(resolve, ok)
        self.hold_pending &= ~resolve

    def _finish_ball(self, counted: torch.Tensor, success: torch.Tensor):
        """记下一球的最终成败（保持判定之后）：训练日志的统计、分级别统计和课程。距离用判定用的距离。"""
        distance = self.arrive_judge_distance
        self.stat_arrivals += counted.float()
        self.stat_successes += (counted & success).float()
        self.stat_distance_sum += torch.where(counted, distance, torch.zeros_like(distance))
        self._record_level_stats(counted, success, distance)
        self._record_success(counted, success)

    def _record_level_stats(self, counted: torch.Tensor, success: torch.Tensor, distance: torch.Tensor):
        """按本球的级别累计：结算的球数、按时到位数、到位距离、“没动”的球数（比发球时只近了不到 still_threshold）。"""
        level = self.ball_level
        moved = self.launch_distance - distance
        still = counted & (moved < float(getattr(self.cfg, "still_threshold", 0.1)))
        self.lvl_settled.index_add_(0, level, counted.float())
        self.lvl_success.index_add_(0, level, (counted & success).float())
        self.lvl_distance.index_add_(0, level, torch.where(counted, distance, torch.zeros_like(distance)))
        self.lvl_still.index_add_(0, level, still.float())

    def _record_success(self, counted: torch.Tensor, success: torch.Tensor):
        """把这一球的成败记进课程；按 ``curriculum_mode`` 决定怎样升降级。"""
        if getattr(self.cfg, "curriculum_mode", "window") == "ema":
            self._record_success_ema(counted, success)
            return
        if self.grid is not None:
            self._record_success_grid(counted, success)
            return
        # 原版：最近 ``window`` 球的记录，记满一轮就按到位率升降一级，升降级时清空记录
        slot = self.success_count % self.window
        rows = counted.nonzero(as_tuple=False).squeeze(-1)
        if len(rows) == 0:
            return
        self.success_hist[rows, slot[rows]] = success[rows]
        self.success_count += counted.long()
        full = counted & (self.success_count >= self.window)
        if bool(full.any()):
            rate = self.success_hist.float().mean(dim=-1)
            top = len(self.cfg.curriculum_levels) - 1
            up = full & (rate >= float(self.cfg.curriculum_promote))
            down = full & (rate <= float(self.cfg.curriculum_demote))
            self.level.copy_(torch.where(up, (self.level + 1).clamp(max=top), self.level))
            self.level.copy_(torch.where(down, (self.level - 1).clamp(min=0), self.level))
            changed = up | down
            self.success_count.copy_(torch.where(changed, torch.zeros_like(self.success_count), self.success_count))
            self.success_hist &= ~changed.unsqueeze(-1)

    def _record_success_grid(self, counted: torch.Tensor, success: torch.Tensor):
        """网格课程：按权重抽的和回放的球计入所在格子的成功率，再看有没有格子达标解锁。"""
        use = counted & ((self.ball_kind == WEIGHTED) | (self.ball_kind == REPLAY))
        rows = use.nonzero(as_tuple=False).squeeze(-1)
        if len(rows) == 0:
            return
        self.grid.record(self.ball_cell[rows], success[rows])
        self.grid.update()

    def _write_grid_snapshot(self, step: int):
        """每 grid_snapshot_iters 轮把整张网格写进训练目录的 grid/，画热图用。"""
        log_dir = getattr(self.cfg, "log_dir", None)
        every = int(getattr(self.cfg, "grid_snapshot_iters", 50)) * int(getattr(self.cfg, "stats_window_steps", 24))
        if not log_dir or (self._grid_snapshot_step >= 0 and step - self._grid_snapshot_step < every):
            return
        self._grid_snapshot_step = step
        os.makedirs(os.path.join(log_dir, "grid"), exist_ok=True)
        with open(os.path.join(log_dir, "grid", f"step_{step:08d}.json"), "w") as f:
            json.dump({"step": step, **self.grid.snapshot()}, f)

    def _record_success_ema(self, counted: torch.Tensor, success: torch.Tensor):
        """滑动平均版课程：只用当前级别的球更新；升降级后滑动平均保留，但要在新级别打满 min_balls 球才能再变。"""
        cfg = self.cfg
        current = counted & (self.ball_level == self.level)
        alpha = float(cfg.curriculum_ema_alpha)
        updated = (1.0 - alpha) * self.success_ema + alpha * success.float()
        self.success_ema.copy_(torch.where(current, updated, self.success_ema))
        self.balls_at_level += current.long()
        ready = current & (self.balls_at_level >= int(cfg.curriculum_min_balls))
        top = len(cfg.curriculum_levels) - 1
        up = ready & (self.success_ema >= float(cfg.curriculum_promote)) & (self.level < top)
        down = ready & (self.success_ema <= float(cfg.curriculum_demote)) & (self.level > 0)
        self.level.copy_(torch.where(up, self.level + 1, torch.where(down, self.level - 1, self.level)))
        changed = up | down
        self.balls_at_level.copy_(torch.where(changed, torch.zeros_like(self.balls_at_level), self.balls_at_level))

    def _update_goal_command(self):
        """往当前目标走的速度指令（球场坐标）。

        来球时目标是要站的位置，速度 = 剩余距离 ÷（离结算的剩余时间 − 余量），夹在 [最小速度, 最大速度]；
        结算后到下一球之前，目标是准备位置（半场中心），只对升到 ``goal_cmd_recover_min_level`` 级以上的球场给，
        保证先学会站。离目标不到 ``goal_cmd_dead_zone`` 时指令为 0：到点站住。
        """
        cfg = self.cfg
        base_xy = self._base_xy()
        incoming = self.ball_state == self.INCOMING
        goal = torch.where(incoming.unsqueeze(-1), self.stand_target, self.ready_point)
        delta = goal - base_xy
        distance = torch.linalg.norm(delta, dim=-1)
        time_left = (self.cross_time - self.ball_clock - float(cfg.goal_cmd_time_margin)).clamp(
            min=float(cfg.goal_cmd_min_time)
        )
        speed_incoming = (distance / time_left).clamp(float(cfg.goal_cmd_min_speed), float(cfg.goal_cmd_max_speed))
        speed_recover = (distance / float(cfg.goal_cmd_recover_time)).clamp(
            float(cfg.goal_cmd_min_speed), float(cfg.goal_cmd_recover_speed)
        )
        recover_on = self.level >= int(cfg.goal_cmd_recover_min_level)
        zero = torch.zeros_like(distance)
        speed = torch.where(incoming, speed_incoming, torch.where(recover_on, speed_recover, zero))
        speed = torch.where(distance > float(cfg.goal_cmd_dead_zone), speed, zero)
        direction = delta / distance.clamp(min=1e-6).unsqueeze(-1)
        self.goal_cmd.copy_(direction * speed.unsqueeze(-1))

    def _level_stats_log(self) -> dict[str, float]:
        """分级别统计。每 ``stats_window_steps`` 个控制步结算一次全场累计的数，结算之间重复给出上一次的结果，
        这样 RSL-RL 每轮取平均时各项都在，数值也不受“这一步恰好有几个球场重置”的影响。"""
        step = int(self.common_step_counter)
        window = int(getattr(self.cfg, "stats_window_steps", 24))
        if self._level_log_step >= 0 and step - self._level_log_step < window:
            return self._level_log
        settled = self.lvl_settled.tolist()
        success = self.lvl_success.tolist()
        distance = self.lvl_distance.tolist()
        still = self.lvl_still.tolist()
        fell = self.lvl_fell.tolist()
        idle_fell = float(self.idle_fell.item())
        ended_total = sum(settled) + sum(fell)
        level_frac = torch.bincount(self.level, minlength=len(settled)).float() / max(self.num_envs, 1)
        log: dict[str, float] = {}
        for k in range(len(settled)):
            log[f"Footwork/level_frac/L{k}"] = float(level_frac[k])
            ended = settled[k] + fell[k]
            if ended_total > 0:
                log[f"Footwork/L{k}/ball_share"] = ended / ended_total
            if settled[k] > 0:
                log[f"Footwork/L{k}/arrive_rate"] = success[k] / settled[k]
                log[f"Footwork/L{k}/arrive_distance"] = distance[k] / settled[k]
                log[f"Footwork/L{k}/still_rate"] = still[k] / settled[k]
            if ended > 0:
                log[f"Footwork/L{k}/fall_per_ball"] = fell[k] / ended
        falls_total = sum(fell) + idle_fell
        if falls_total > 0:
            log["Footwork/fall_between_balls_share"] = idle_fell / falls_total
        if getattr(self.cfg, "curriculum_mode", "window") == "ema":
            log["Footwork/success_ema_mean"] = float(self.success_ema.mean())
        if self.grid is not None:
            self._write_grid_snapshot(step)
        for buffer in (self.lvl_settled, self.lvl_success, self.lvl_distance, self.lvl_still, self.lvl_fell):
            buffer.zero_()
        self.idle_fell.zero_()
        self._level_log = log
        self._level_log_step = step
        return log

    def _uniform(self, rng: Sequence[float] | torch.Tensor, count: int) -> torch.Tensor:
        lo, hi = (rng[..., 0], rng[..., 1]) if isinstance(rng, torch.Tensor) else (float(rng[0]), float(rng[1]))
        return lo + (hi - lo) * torch.rand(count, device=self.device)

    def _launch(self, ids: torch.Tensor, base_xy: torch.Tensor):
        level, stand, flight = self._sample_ball(ids, base_xy)
        self._fire(ids, base_xy, level, stand, flight)

    def _sample_ball(self, ids: torch.Tensor, base_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按课程给这些球场的下一球定级别、要站的位置和飞行时间。评测脚本会改写这一步，换成固定的考题。"""
        cfg = self.cfg
        count = len(ids)
        if self.grid is not None:
            # 网格课程：距离和飞行时间一起抽，方向均匀
            distance, flight, kind = self.grid.sample(count)
            angle = self._uniform((-math.pi, math.pi), count)
            stand = base_xy[ids] + distance.unsqueeze(-1) * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
            lo = torch.tensor((cfg.stand_region["x"][0], cfg.stand_region["y"][0]), device=self.device)
            hi = torch.tensor((cfg.stand_region["x"][1], cfg.stand_region["y"][1]), device=self.device)
            stand = torch.maximum(torch.minimum(stand, hi), lo)
            travel = torch.linalg.norm(stand - base_xy[ids], dim=-1)
            self.ball_kind[ids] = kind
            # 分级别统计按距离归到旧课程的级别（各级半径的上沿）
            level = torch.bucketize(travel, self.level_radius[:-1, 1].contiguous(), right=True)
            return level, stand, flight
        # 一部分球从不高于当前级别的级别里随机抽，近处的球一直有，前面学会的不会丢
        level = self.level[ids]
        mix = torch.rand(count, device=self.device) < float(cfg.curriculum_mix_lower)
        lower = (torch.rand(count, device=self.device) * (level + 1).float()).floor().long()
        level = torch.where(mix, lower, level)
        radius = self._uniform(self.level_radius[level], count)
        angle = self._uniform((-math.pi, math.pi), count)
        stand = base_xy[ids] + radius.unsqueeze(-1) * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
        lo = torch.tensor((cfg.stand_region["x"][0], cfg.stand_region["y"][0]), device=self.device)
        hi = torch.tensor((cfg.stand_region["x"][1], cfg.stand_region["y"][1]), device=self.device)
        stand = torch.maximum(torch.minimum(stand, hi), lo)
        travel = torch.linalg.norm(stand - base_xy[ids], dim=-1)
        flight = self._uniform(self.level_time[level], count)
        flight = torch.maximum(flight, travel / float(cfg.feasible_speed) + float(cfg.reaction_time))
        return level, stand, flight

    def _fire(
        self,
        ids: torch.Tensor,
        base_xy: torch.Tensor,
        level: torch.Tensor,
        stand: torch.Tensor,
        flight: torch.Tensor,
    ):
        """发球：发球机随机取出手点，解出初速度，让球在 flight 秒后下降经过要站的位置右前方的击球参考点。"""
        cfg = self.cfg
        count = len(ids)
        hit = stand + self.hit_offset
        travel = torch.linalg.norm(stand - base_xy[ids], dim=-1)
        start = torch.stack(
            (
                self._uniform(cfg.feeder_start["x"], count),
                self._uniform(cfg.feeder_start["y"], count),
                self._uniform(cfg.feeder_start["z"], count),
            ),
            dim=-1,
        )
        target = torch.cat((hit, torch.full((count, 1), float(cfg.hit_ref_height), device=self.device)), dim=-1)
        velocity, flight, ok = self.feeder.solve(start, target, flight)
        self._write_shuttle(ids, start, velocity)

        self.stand_target[ids] = stand
        self.hit_point[ids] = hit
        self.cross_time[ids] = self.ball_clock[ids] + flight
        self.ball_valid[ids] = ok
        self.ball_state[ids] = self.INCOMING
        self.next_hitter[ids] = 0
        self.last_hitter[ids] = 1
        self.target_distance[ids] = travel
        self.ball_level[ids] = level
        self.launch_distance[ids] = travel
        # 发球机会把做不到的飞行时间夹进速度表的有效范围，按实际的时间记
        self.launch_flight[ids] = flight
        self.ready_ok[ids] = True
        self.ready_cond[ids] = False
        if self.grid is not None:
            self.ball_cell[ids] = self.grid.cell_index(travel, flight)

    def _write_shuttle(self, ids: torch.Tensor, start_local: torch.Tensor, velocity: torch.Tensor):
        state = torch.zeros((len(ids), 13), device=self.device)
        state[:, :3] = start_local + self.scene.env_origins[ids]
        state[:, 3] = 1.0
        state[:, 7:10] = velocity
        self._shuttle.write_root_state_to_sim(state, env_ids=ids)

    # ------------------------------------------------------------------
    # 重置
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: Sequence[int]):
        if hasattr(self, "stat_arrivals") and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, device=self.device)
            arrivals = self.stat_arrivals[ids].sum().clamp(min=1.0)
            log = {
                "Footwork/arrive_rate": float(self.stat_successes[ids].sum() / arrivals),
                "Footwork/arrive_distance": float(self.stat_distance_sum[ids].sum() / arrivals),
                "Footwork/balls_per_episode": float(self.stat_arrivals[ids].mean()),
                "Footwork/level_mean": float(self.level.float().mean()),
                "Footwork/level_max_fraction": float(
                    (self.level == len(self.cfg.curriculum_levels) - 1).float().mean()
                ),
            }
            log.update(self._level_stats_log())
            if self.grid is not None:
                log.update(self.grid.log())
            if self._ready_enabled():
                log["Footwork/ready/window"] = self.ready_delta
                log["Footwork/ready/lead_mean"] = float(self.stat_lead_sum[ids].sum() / arrivals)
                if self._ready_last_rate == self._ready_last_rate:
                    log["Footwork/ready/eval_success"] = self._ready_last_rate
        else:
            log = {}
        super()._reset_idx(env_ids)
        if hasattr(self, "_action_prev2"):
            self._action_prev2[torch.as_tensor(env_ids, device=self.device)] = 0.0
        if log:
            self.extras.setdefault("log", {}).update(log)
        if hasattr(self, "ball_state"):
            self._reset_ball_state(torch.as_tensor(env_ids, device=self.device))
        if getattr(self, "_amp_joint_ids", None) is not None:
            ids = torch.as_tensor(env_ids, device=self.device)
            self._amp_history[ids] = self._amp_state()[ids].unsqueeze(1)

    def _reset_ball_state(self, ids: torch.Tensor):
        count = len(ids)
        if count == 0:
            return
        cfg = self.cfg
        self.ball_clock[ids] = 0.0
        self.ball_state[ids] = self.PARKED
        self.ball_valid[ids] = False
        self.next_launch_time[ids] = self._uniform(cfg.first_launch_delay, count)
        self.next_hitter[ids] = 1
        self.last_hitter[ids] = -1
        self.arrive_event[ids] = False
        self.hold_pending[ids] = False
        self.hold_event[ids] = False
        self.hold_ok[ids] = False
        self.ball_kind[ids] = WEIGHTED
        self.ready_ok[ids] = False
        self.ready_cond[ids] = False
        self.ready_step[ids] = False
        self.ready_event[ids] = False
        self.stat_lead_sum[ids] = 0.0
        self.target_distance[ids] = 0.0
        self.target_progress[ids] = 0.0
        self.stat_arrivals[ids] = 0.0
        self.stat_successes[ids] = 0.0
        self.stat_distance_sum[ids] = 0.0
        start = torch.stack(
            (
                self._uniform(cfg.feeder_start["x"], count),
                self._uniform(cfg.feeder_start["y"], count),
                self._uniform(cfg.feeder_start["z"], count),
            ),
            dim=-1,
        )
        self._write_shuttle(ids, start, torch.zeros_like(start))
