"""单机步法训练环境：发球机从对面喂球，只要求机器人在球下降到击球参考高度时站到位，不要求击中。

一局 20 s 连续喂球。每个球的流程：

1. 发球：以机器人当前位置为圆心、按课程级别的半径随机取一个“要站的位置”，球的击球参考点在它右前方
   （与提交配置 player_cfg 的约定相同：球在身前 0.45 m、右侧 0.45 m）；发球机解出初速度，让球在计划时刻
   正好下降经过参考高度 1.0 m。回合状态置为“该我击球、已开球”。
2. 结算：到计划时刻，按人离要站的位置的距离结算到位奖励，记一次成败；回合状态置为“对方击球”，
   相当于假装自己已经回球。球继续飞，落在哪都不再管。
3. 间隔 0.6–1.2 s 后发下一球。这段时间奖励回到准备位置（半场中心）。

观测直接用提交配置 ``player_cfg.ObsCfg``，所以步法阶段的存档可以原样接着练击球。
课程按每个球场最近 8 球的到位率逐级升降，各球场的级别各不相同，近处和远处的球始终混在一起练。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply_inverse

from .mdp.feeder import FeederTable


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
            physics_dt=self.physics_dt,
        )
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
        # 到点结算事件（奖励函数读取，算完奖励后清零）
        self.arrive_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arrive_distance = torch.zeros(n, device=dev)
        self.arrive_speed = torch.zeros(n, device=dev)
        # 首次提前到位并减速：只给真正需要移动的目标，每球最多结算一次
        self.early_arrive_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.early_arrive_eligible = torch.zeros(n, dtype=torch.bool, device=dev)
        self.early_arrive_fraction = torch.zeros(n, device=dev)
        self.ball_flight = torch.zeros(n, device=dev)
        # 课程
        levels = cfg.curriculum_levels
        self.level_radius = torch.tensor([lv["radius"] for lv in levels], device=dev)
        self.level_time = torch.tensor([lv["flight_time"] for lv in levels], device=dev)
        self.level = torch.full((n,), int(cfg.curriculum_start_level), dtype=torch.long, device=dev)
        self.window = int(cfg.curriculum_window)
        self.success_hist = torch.zeros((n, self.window), dtype=torch.bool, device=dev)
        self.success_count = torch.zeros(n, dtype=torch.long, device=dev)
        # 统计（写进训练日志）
        self.stat_arrivals = torch.zeros(n, device=dev)
        self.stat_successes = torch.zeros(n, device=dev)
        self.stat_distance_sum = torch.zeros(n, device=dev)

    # ------------------------------------------------------------------
    # 每步
    # ------------------------------------------------------------------

    def step(self, action: torch.Tensor):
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
        if self._amp_joint_ids is not None:
            self.extras["amp_fallen"] = self.reset_terminated.clone()
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.arrive_event.zero_()
        self.early_arrive_event.zero_()
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_ids)
            self._reset_idx(reset_ids)
            self.recorder_manager.record_post_reset(reset_ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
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

        # 首次提前进入容差圈并减速才给早到奖励；高速穿过目标、原本就在圈内都不算。
        speed = torch.linalg.norm(self._robot.data.root_lin_vel_w[:, :2], dim=-1)
        early = (
            incoming
            & self.ball_valid
            & self.early_arrive_eligible
            & (self.ball_clock < self.cross_time)
            & (distance < float(self.cfg.arrive_tolerance))
            & (speed < float(self.cfg.early_arrive_speed))
        )
        self.early_arrive_event |= early
        fraction = ((self.cross_time - self.ball_clock) / self.ball_flight.clamp_min(self.step_dt)).clamp(0.0, 1.0)
        self.early_arrive_fraction.copy_(torch.where(early, fraction, self.early_arrive_fraction))
        self.early_arrive_eligible &= ~early

        # 到计划时刻：结算这一球
        cross = incoming & (self.ball_clock >= self.cross_time)
        if bool(cross.any()):
            counted = cross & self.ball_valid
            self.arrive_event |= counted
            self.arrive_distance.copy_(torch.where(cross, distance, self.arrive_distance))
            self.arrive_speed.copy_(torch.where(cross, speed, self.arrive_speed))
            success = distance < float(self.cfg.arrive_tolerance)
            self.stat_arrivals += counted.float()
            self.stat_successes += (counted & success).float()
            self.stat_distance_sum += torch.where(counted, distance, torch.zeros_like(distance))
            self._record_success(counted, success)
            self.ball_state.copy_(torch.where(cross, torch.full_like(self.ball_state, self.DONE), self.ball_state))
            self.next_hitter.copy_(torch.where(cross, torch.ones_like(self.next_hitter), self.next_hitter))
            self.last_hitter.copy_(torch.where(cross, torch.zeros_like(self.last_hitter), self.last_hitter))
            gap_lo, gap_hi = self.cfg.launch_gap
            gap = gap_lo + (gap_hi - gap_lo) * torch.rand(self.num_envs, device=self.device)
            self.next_launch_time.copy_(torch.where(cross, self.ball_clock + gap, self.next_launch_time))

        # 到发球时刻：发下一球
        launch = (self.ball_state != self.INCOMING) & (self.ball_clock >= self.next_launch_time)
        if bool(launch.any()):
            self._launch(launch.nonzero(as_tuple=False).squeeze(-1), base_xy)

    def _record_success(self, counted: torch.Tensor, success: torch.Tensor):
        """把这一球的成败记进最近 ``window`` 球的记录；记满一轮就按到位率升降一级。"""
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

    def _uniform(self, rng: Sequence[float] | torch.Tensor, count: int) -> torch.Tensor:
        lo, hi = (rng[..., 0], rng[..., 1]) if isinstance(rng, torch.Tensor) else (float(rng[0]), float(rng[1]))
        return lo + (hi - lo) * torch.rand(count, device=self.device)

    def _launch(self, ids: torch.Tensor, base_xy: torch.Tensor):
        cfg = self.cfg
        count = len(ids)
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
        hit = stand + self.hit_offset
        travel = torch.linalg.norm(stand - base_xy[ids], dim=-1)
        flight = self._uniform(self.level_time[level], count)
        flight = torch.maximum(flight, travel / float(cfg.feasible_speed) + float(cfg.reaction_time))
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
        self.ball_flight[ids] = flight
        self.early_arrive_eligible[ids] = ok & (travel > float(cfg.arrive_tolerance))
        self.ball_valid[ids] = ok
        self.ball_state[ids] = self.INCOMING
        self.next_hitter[ids] = 0
        self.last_hitter[ids] = 1
        self.target_distance[ids] = travel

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
        else:
            log = {}
        super()._reset_idx(env_ids)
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
        self.early_arrive_event[ids] = False
        self.early_arrive_eligible[ids] = False
        self.early_arrive_fraction[ids] = 0.0
        self.ball_flight[ids] = 0.0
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
