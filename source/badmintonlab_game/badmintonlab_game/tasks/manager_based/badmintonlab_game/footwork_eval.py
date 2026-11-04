"""技能体检和步法录像用的评测环境：在 ``FootworkEnv`` 上把课程换成固定的考题，训练用的代码路径不变。

每个球场一道固定的考题，整场用固定种子：

- **站立**：每隔约 3 s 发一个球，要站的位置就是发球那一刻机器人所在的位置（不用动），看 20 s 里摔不摔；
- **到位**：要站的位置 = 发球那一刻的位置 + 固定偏移（距离 d、方向 θ）；下一个球偏移取反，来回往返。
  出生点放在往返线段的一端，两端关于半场中心对称，都在训练覆盖的范围内。

每个球结算时记下：是否按时到位（离要站的位置 < 0.3 m）、到位距离、水平速度、“没动”（比发球时只近了
不到 0.1 m）。摔倒（躯干过低或倾斜过大）时，记在当时正在接的那个球上；在两球之间（结算后、下一球发出前）摔的单独记。
摔倒的球场按原出生点重新开始，继续答题。

**网格考题**（``build_grid_plan`` + ``prepare_grid_cfg``，限时步法用）：距离 × 时间预算 × 8 个方向，每格若干球场，
来回往返。到位按新判定：结算时捕获点 ξ = 躯干位置 + 水平速度 / 4.08 离目标不到 0.3 m，且 0.3 s 后仍在圈内、
脚着地、水平速度低于 0.3 m/s；同时记下旧判定（结算时躯干离目标不到 0.3 m）的结果，两者之差就是“冲过头也被
算成到位”的比例。另记每球途中的峰值速度、峰值加速度（0.1 s 内的速度变化）和双脚同时离地的时间占比。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .footwork_env import FootworkEnv

# 抖动统计的阶段（doc/12 L2）：来球途中离目标还远 = 移动；来球途中已在圈内 = 到位；
# 结算后离准备位置还远 = 回位；结算后已在准备位置附近 = 等球。每局开头 0.5 s 的落地瞬态不计
JITTER_PHASES = ("move", "arrive", "recover", "wait")
JITTER_PHASE_NAMES = {"move": "移动", "arrive": "到位", "recover": "回位", "wait": "等球"}
_JITTER_SKIP_STEPS = 25


class JitterMeter:
    """按阶段累计抖动指标：关节速度均方根（腿和腰、左臂、右臂）、动作翻转率、动作二阶差分均方根、
    每脚每秒落地次数、躯干 roll/pitch 角速度均方根、躯干水平速度、关节超速的控制步数；
    另把“站立”考题球场的躯干角速度整段记下来，算 2 Hz 以上的能量占比。"""

    def __init__(self, env, stand_ids: torch.Tensor, max_steps: int):
        dev = env.device
        n = env.num_envs
        names = list(env._robot.joint_names)

        def mask(pred) -> torch.Tensor:
            return torch.tensor([pred(nm) for nm in names], dtype=torch.bool, device=dev)

        self.groups = {
            "legs": mask(lambda nm: any(k in nm for k in ("Hip", "Knee", "Ankle", "Waist"))),
            "left_arm": mask(
                lambda nm: nm.startswith("Left_") and any(k in nm for k in ("Shoulder", "Elbow", "Wrist"))
            ),
            "right_arm": mask(
                lambda nm: nm.startswith("Right_") and any(k in nm for k in ("Shoulder", "Elbow", "Wrist"))
            ),
        }
        shape = (n, len(JITTER_PHASES))
        self.acc = {
            key: torch.zeros(shape, device=dev)
            for key in ("steps", "flips", "flip_den", "d2", "d2_steps", "land", "angvel2", "speed")
        }
        for g in self.groups:
            self.acc[f"jv2_{g}"] = torch.zeros(shape, device=dev)
        self.overspeed = torch.zeros(n, device=dev)
        self.stand_ids = stand_ids
        self.series = torch.zeros((len(stand_ids), max_steps, 2), device=dev)
        self.t = 0
        self.a1 = None
        self.a2 = None

    def reset(self):
        for buf in self.acc.values():
            buf.zero_()
        self.overspeed.zero_()
        self.series.zero_()
        self.t = 0
        self.a1 = None
        self.a2 = None

    def update(self, env, action: torch.Tensor):
        a = action.detach().to(env.device)
        valid = env.episode_length_buf >= _JITTER_SKIP_STEPS
        incoming = env.ball_state == env.INCOMING
        base = env._base_xy()
        near_target = torch.linalg.norm(base - env.stand_target, dim=-1) < float(env.cfg.arrive_tolerance)
        near_ready = torch.linalg.norm(base - env.ready_point, dim=-1) < float(env.cfg.arrive_tolerance)
        phase = torch.where(incoming, torch.where(near_target, 1, 0), torch.where(near_ready, 3, 2))
        w = torch.nn.functional.one_hot(phase, len(JITTER_PHASES)).float() * valid.float().unsqueeze(-1)
        jv = env._robot.data.joint_vel
        for g, m in self.groups.items():
            self.acc[f"jv2_{g}"] += w * (jv[:, m] ** 2).mean(dim=-1, keepdim=True)
        if self.a1 is not None and self.a2 is not None:
            d1, d0 = a - self.a1, self.a1 - self.a2
            flip = (d1 * d0 < 0) & (d1.abs() > 1e-3) & (d0.abs() > 1e-3)
            self.acc["flips"] += w * flip.float().sum(dim=-1, keepdim=True)
            self.acc["flip_den"] += w * float(a.shape[1])
            self.acc["d2"] += w * ((a - 2.0 * self.a1 + self.a2) ** 2).mean(dim=-1, keepdim=True)
            self.acc["d2_steps"] += w
        first = env._feet_sensor.compute_first_contact(env.step_dt, abs_tol=0.5 * env.physics_dt)
        self.acc["land"] += w * first.float().sum(dim=-1, keepdim=True)
        ang = env._robot.data.root_ang_vel_b[:, :2]
        self.acc["angvel2"] += w * (ang**2).sum(dim=-1, keepdim=True)
        self.acc["speed"] += w * torch.linalg.norm(env._robot.data.root_lin_vel_w[:, :2], dim=-1, keepdim=True)
        self.acc["steps"] += w
        limit = env._robot.data.soft_joint_vel_limits
        self.overspeed += ((jv.abs() > limit).any(dim=-1) & valid).float()
        if len(self.stand_ids) and self.t < self.series.shape[1]:
            self.series[:, self.t] = ang[self.stand_ids]
        self.t += 1
        self.a2 = self.a1
        self.a1 = a.clone()

    def finish(self, fell_once: torch.Tensor) -> dict:
        out = {key: buf.cpu() for key, buf in self.acc.items()}
        out["overspeed"] = self.overspeed.cpu()
        out["groups"] = list(self.groups)
        out["stand_series"] = self.series[:, : min(self.t, self.series.shape[1])].cpu()
        out["stand_fell"] = fell_once[self.stand_ids].cpu() if len(self.stand_ids) else torch.zeros(0, dtype=torch.bool)
        return out


def summarize_jitter(jit: dict, dt: float) -> dict:
    """把 JitterMeter 的累计量汇总成各阶段的指标。"""
    out: dict = {}
    for p, name in enumerate(JITTER_PHASES):
        steps = float(jit["steps"][:, p].sum())
        if steps < 1:
            continue
        e = {"steps": int(steps)}
        for g in jit["groups"]:
            e[f"joint_vel_rms_{g}"] = float(jit[f"jv2_{g}"][:, p].sum() / steps) ** 0.5
        den = float(jit["flip_den"][:, p].sum())
        e["action_flip_rate"] = float(jit["flips"][:, p].sum()) / den if den else None
        d2n = float(jit["d2_steps"][:, p].sum())
        e["action_d2_rms"] = (float(jit["d2"][:, p].sum()) / d2n) ** 0.5 if d2n else None
        e["landings_per_foot_s"] = float(jit["land"][:, p].sum()) / (steps * dt) / 2.0
        e["angvel_rms"] = (float(jit["angvel2"][:, p].sum()) / steps) ** 0.5
        e["speed_mean"] = float(jit["speed"][:, p].sum()) / steps
        out[name] = e
    out["overspeed_steps"] = int(jit["overspeed"].sum())
    series, fell = jit["stand_series"], jit["stand_fell"]
    if series.shape[0] and series.shape[1] > _JITTER_SKIP_STEPS + 50:
        x = series[~fell, _JITTER_SKIP_STEPS:]
        if x.shape[0]:
            x = x - x.mean(dim=1, keepdim=True)
            power = torch.fft.rfft(x, dim=1).abs() ** 2
            freq = torch.fft.rfftfreq(x.shape[1], d=dt)
            total = power[:, freq > 0].sum(dim=(1, 2)).clamp(min=1e-12)
            high = power[:, freq > 2.0].sum(dim=(1, 2))
            out["stand_hf_frac_median"] = float((high / total).median())
    return out


# 半场中心（规范坐标），也是步法环境的准备位置
CENTER = (-3.35, 0.0)
REACH_DISTANCES = (0.5, 1.0, 2.0, 3.0)
# 方向：0° 为正前方（朝网，+x），90° 为左（+y）
DIRECTIONS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
DIRECTION_NAMES = ("前", "左前", "左", "左后", "后", "右后", "右", "右前")
# 各距离给的飞行时间：取训练课程里同等距离那一级的中值，且不短于“距离 / 1.6 m/s + 0.5 s”
_LEVEL_FLIGHT_MID = {0.5: 1.9, 1.0: 1.7, 2.0: 1.6, 3.0: 1.5}
STAND_FLIGHT = 2.1
# 网格考题：距离（m）和时间预算（球的飞行时间，s）
GRID_DISTANCES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
GRID_BUDGETS = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5)
# 每球结算时记一行，各列的含义
SETTLE_COLUMNS = (
    "court",
    "condition",
    "success",
    "torso_distance",
    "settle_speed",
    "launch_distance",
    "xi_distance",
    "hold_ok",
    "success_torso",
    "flight",
    "peak_speed",
    "peak_accel",
    "air_frac",
    "lead_time",
)


def reach_flight_time(distance: float) -> float:
    base = _LEVEL_FLIGHT_MID.get(distance, 1.6)
    return max(base, distance / 1.6 + 0.5)


def build_plan(per_condition: int = 24, stand_courts: int = 128) -> dict:
    """生成考题。返回每个球场的出生点、偏移序列、飞行时间序列和考题编号（CPU 张量）。"""
    spawns, offsets, flights, conditions = [], [], [], []
    names = []
    for d in REACH_DISTANCES:
        for theta, name in zip(DIRECTIONS_DEG, DIRECTION_NAMES):
            o = (d * math.cos(math.radians(theta)), d * math.sin(math.radians(theta)))
            cond = len(names)
            names.append({"mode": "reach", "distance": d, "direction_deg": theta, "direction": name})
            for _ in range(per_condition):
                spawns.append((CENTER[0] - 0.5 * o[0], CENTER[1] - 0.5 * o[1]))
                offsets.append((o, (-o[0], -o[1])))
                t = reach_flight_time(d)
                flights.append((t, t))
                conditions.append(cond)
    stand_cond = len(names)
    names.append({"mode": "stand", "distance": 0.0, "direction_deg": None, "direction": "原地"})
    for _ in range(stand_courts):
        spawns.append(CENTER)
        offsets.append(((0.0, 0.0), (0.0, 0.0)))
        flights.append((STAND_FLIGHT, STAND_FLIGHT))
        conditions.append(stand_cond)
    return {
        "spawn": torch.tensor(spawns, dtype=torch.float32),
        "offsets": torch.tensor(offsets, dtype=torch.float32),
        "flight": torch.tensor(flights, dtype=torch.float32),
        "condition": torch.tensor(conditions, dtype=torch.long),
        "conditions": names,
    }


def build_grid_plan(per_cell: int = 4) -> dict:
    """网格考题：GRID_DISTANCES × GRID_BUDGETS × 8 个方向，每种 per_cell 个球场，来回往返。"""
    spawns, offsets, flights, conditions, names = [], [], [], [], []
    for d in GRID_DISTANCES:
        for budget in GRID_BUDGETS:
            for theta, name in zip(DIRECTIONS_DEG, DIRECTION_NAMES):
                o = (d * math.cos(math.radians(theta)), d * math.sin(math.radians(theta)))
                cond = len(names)
                names.append(
                    {"mode": "grid", "distance": d, "budget": budget, "direction_deg": theta, "direction": name}
                )
                for _ in range(per_cell):
                    spawns.append((CENTER[0] - 0.5 * o[0], CENTER[1] - 0.5 * o[1]))
                    offsets.append((o, (-o[0], -o[1])))
                    flights.append((budget, budget))
                    conditions.append(cond)
    return {
        "spawn": torch.tensor(spawns, dtype=torch.float32),
        "offsets": torch.tensor(offsets, dtype=torch.float32),
        "flight": torch.tensor(flights, dtype=torch.float32),
        "condition": torch.tensor(conditions, dtype=torch.long),
        "conditions": names,
    }


def prepare_grid_cfg(env_cfg, num_envs: int, episode_length_s: float = 20.0):
    """网格考题的配置：在 prepare_eval_cfg 的基础上，到位按捕获点判定并要求保持 0.3 s，发球机放开短预算。"""
    env_cfg = prepare_eval_cfg(env_cfg, num_envs, episode_length_s)
    env_cfg.arrive_mode = "capture"
    env_cfg.hold_time = 0.3
    env_cfg.hold_max_speed = 0.3
    env_cfg.feeder_time_range = (0.4, 3.0)
    # 出手点靠近网一些，0.6 s 的球也能打到后场（离出手点约 9 m 以内）
    env_cfg.feeder_start = {"x": (2.5, 4.0), "y": (-2.2, 2.2), "z": (1.6, 2.4)}
    return env_cfg


def prepare_ready_cfg(env_cfg, num_envs: int, window: float = 0.25, episode_length_s: float = 20.0):
    """准备窗口考题（doc/12 L3）：网格考题的题目，到位按“击球前 window 秒起一直准备好”判定，窗口长度固定。"""
    env_cfg = prepare_grid_cfg(env_cfg, num_envs, episode_length_s)
    env_cfg.arrive_mode = "ready"
    env_cfg.hold_time = 0.0
    env_cfg.ready_window_init = window
    env_cfg.ready_window_range = (window, window)
    return env_cfg


def prepare_eval_cfg(env_cfg, num_envs: int, episode_length_s: float = 20.0):
    """把步法训练的环境配置改成考试用：固定的开局姿态、发球节奏，局长固定。"""
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = episode_length_s
    env_cfg.first_launch_delay = (1.0, 1.0)
    env_cfg.launch_gap = (1.0, 1.0)
    env_cfg.curriculum_mix_lower = 0.0
    env_cfg.events.reset_player_0_joints.params["position_range"] = (1.0, 1.0)
    # 出生点由 FootworkEvalEnv 按考题写入；这里把随机范围收成一个点，免得随机数影响别处
    env_cfg.events.reset_player_0_root.params["canonical_pose_range"] = {
        key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    return env_cfg


class FootworkEvalEnv(FootworkEnv):
    """固定考题的步法环境。``plan`` 由 :func:`build_plan` 生成。"""

    def __init__(self, cfg, plan: dict, render_mode=None, **kwargs):
        n = int(cfg.scene.num_envs)
        if len(plan["condition"]) != n:
            raise ValueError(f"考题有 {len(plan['condition'])} 道，球场数是 {n}")
        self._plan = plan
        self._recording = False
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        dev = self.device
        self.eval_spawn = plan["spawn"].to(dev)
        self.eval_offsets = plan["offsets"].to(dev)
        self.eval_flight = plan["flight"].to(dev)
        self.eval_condition = plan["condition"].to(dev)
        self.eval_ball_index = torch.zeros(n, dtype=torch.long, device=dev)
        self.settle_records: list[torch.Tensor] = []
        self.fall_records: list[torch.Tensor] = []
        self.fell_once = torch.zeros(n, dtype=torch.bool, device=dev)
        # 途中的运动：峰值速度、峰值加速度（hist_len 步内的速度变化）、双脚同时离地的步数
        self._hist_len = 5
        self._hist_idx = 0
        self._vel_hist = torch.zeros((n, self._hist_len, 2), device=dev)
        self._peak_speed = torch.zeros(n, device=dev)
        self._peak_accel = torch.zeros(n, device=dev)
        self._air_steps = torch.zeros(n, device=dev)
        self._approach_steps = torch.zeros(n, device=dev)
        self._steps_since_launch = torch.zeros(n, device=dev)
        stand_conds = [i for i, m in enumerate(plan["conditions"]) if m["mode"] == "stand"]
        stand_ids = torch.isin(self.eval_condition, torch.tensor(stand_conds, device=dev)).nonzero().squeeze(-1)
        self.jitter = JitterMeter(self, stand_ids, int(self.max_episode_length))

    def step(self, action):
        out = super().step(action)
        self._track_motion()
        if self._recording:
            self.jitter.update(self, action)
        return out

    def _track_motion(self):
        v = self._robot.data.root_lin_vel_w[:, :2]
        k = self._hist_idx % self._hist_len
        accel = torch.linalg.norm(v - self._vel_hist[:, k], dim=-1) / (self._hist_len * self.step_dt)
        self._vel_hist[:, k] = v
        self._hist_idx += 1
        moving = (self.ball_state == self.INCOMING) | self.hold_pending
        speed = torch.linalg.norm(v, dim=-1)
        self._peak_speed.copy_(torch.where(moving, torch.maximum(self._peak_speed, speed), self._peak_speed))
        settled_hist = moving & (self._steps_since_launch >= self._hist_len)
        self._peak_accel.copy_(torch.where(settled_hist, torch.maximum(self._peak_accel, accel), self._peak_accel))
        air = (torch.linalg.norm(self._feet_sensor.data.net_forces_w, dim=-1) < 1.0).all(dim=-1)
        self._air_steps += (moving & air).float()
        self._approach_steps += moving.float()
        self._steps_since_launch += 1.0

    def _fire(self, ids, base_xy, level, stand, flight):
        super()._fire(ids, base_xy, level, stand, flight)
        self._peak_speed[ids] = 0.0
        self._peak_accel[ids] = 0.0
        self._air_steps[ids] = 0.0
        self._approach_steps[ids] = 0.0
        self._steps_since_launch[ids] = 0.0

    # ---------------------------------------------------------------- 记录

    def begin_round(self):
        """开始一轮考试：清空记录。调用顺序：``env.reset()`` → ``begin_round()`` → 步进 → ``end_round()``。"""
        self.settle_records: list[torch.Tensor] = []
        self.fall_records: list[torch.Tensor] = []
        self.fell_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.jitter.reset()
        self._recording = True

    def end_round(self) -> dict:
        """整理本轮记录（CPU）：每个结算的球一行、每次摔倒一行。"""
        self._recording = False
        settle = torch.cat(self.settle_records).cpu() if self.settle_records else torch.zeros((0, len(SETTLE_COLUMNS)))
        fall = torch.cat(self.fall_records).cpu() if self.fall_records else torch.zeros((0, 3))
        return {
            "settle": settle,
            "fall": fall,
            "fell_once": self.fell_once.cpu(),
            "condition": self.eval_condition.cpu(),
            "jitter": self.jitter.finish(self.fell_once),
            "dt": float(self.step_dt),
        }

    # ---------------------------------------------------------------- 考题

    def _sample_ball(self, ids: torch.Tensor, base_xy: torch.Tensor):
        k = self.eval_ball_index[ids] % self.eval_offsets.shape[1]
        stand = base_xy[ids] + self.eval_offsets[ids, k]
        flight = self.eval_flight[ids, k]
        self.eval_ball_index[ids] += 1
        return torch.zeros_like(k), stand, flight

    def _record_success(self, counted: torch.Tensor, success: torch.Tensor):
        # 不升降级；只记下结算结果，各列见 SETTLE_COLUMNS
        if not self._recording:
            return
        ids = counted.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        row = torch.stack(
            (
                ids.float(),
                self.eval_condition[ids].float(),
                success[ids].float(),
                self.arrive_distance[ids],
                self.arrive_speed[ids],
                self.launch_distance[ids],
                self.arrive_xi_distance[ids],
                (self.hold_ok[ids] if self._hold_enabled() else success[ids]).float(),
                (self.arrive_distance[ids] < float(self.cfg.arrive_tolerance)).float(),
                self.launch_flight[ids],
                self._peak_speed[ids],
                self._peak_accel[ids],
                self._air_steps[ids] / self._approach_steps[ids].clamp(min=1.0),
                self.arrive_lead[ids],
            ),
            dim=-1,
        )
        self.settle_records.append(row)

    def _reset_idx(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device)
        if self._recording and hasattr(self, "eval_condition") and len(ids) > 0:
            fell = self.reset_terminated[ids]
            if bool(fell.any()):
                fell_ids = ids[fell]
                # [球场, 考题, 阶段]：阶段 1 = 来球途中摔倒，2 = 结算后的保持期间摔倒，0 = 两球之间（开局等球时）摔倒
                phase = (self.ball_state[fell_ids] == self.INCOMING).float()
                phase = torch.where(self.hold_failed[fell_ids], torch.full_like(phase, 2.0), phase)
                self.fall_records.append(
                    torch.stack((fell_ids.float(), self.eval_condition[fell_ids].float(), phase), dim=-1)
                )
                self.fell_once[fell_ids] = True
        super()._reset_idx(env_ids)
        if hasattr(self, "eval_spawn") and len(ids) > 0:
            self._place(ids)
            self.eval_ball_index[ids] = 0

    def _record_level_stats(self, counted, success, distance):
        # 考试里不需要训练日志的分级别统计
        return

    def _place(self, ids: torch.Tensor):
        """按考题写入出生点：朝向正前方（yaw = 0），速度为 0。"""
        robot = self._robot
        root = robot.data.default_root_state[ids].clone()
        pos = root[:, 0:3] + self.scene.env_origins[ids]
        pos[:, 0:2] = self.eval_spawn[ids] + self.scene.env_origins[ids, 0:2]
        robot.write_root_pose_to_sim(torch.cat((pos, root[:, 3:7]), dim=-1), env_ids=ids)
        robot.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), env_ids=ids)


def summarize(records: dict, conditions: list[dict]) -> dict:
    """把一轮的记录汇总成各项指标。"""
    settle, fall = records["settle"], records["fall"]
    fell_once, court_condition = records["fell_once"], records["condition"]
    result = {"conditions": [], "by_distance": {}, "stand": {}}

    def stats(mask_settle: torch.Tensor, mask_fall_incoming: torch.Tensor, mask_fall_idle: torch.Tensor) -> dict:
        rows = settle[mask_settle]
        n = int(rows.shape[0])
        falls_in = int(mask_fall_incoming.sum())
        falls_idle = int(mask_fall_idle.sum())
        out = {"balls": n, "falls_incoming": falls_in, "falls_between": falls_idle}
        ended = n + falls_in
        out["fall_per_ball"] = falls_in / ended if ended else None
        out["fall_between_balls_per_ball"] = falls_idle / n if n else None
        if n:
            dist = rows[:, 3]
            moved = rows[:, 5] - rows[:, 3]
            out["arrive_rate"] = float(rows[:, 2].mean())
            out["distance_median"] = float(dist.median())
            out["distance_p90"] = float(torch.quantile(dist, 0.9))
            out["settle_speed_mean"] = float(rows[:, 4].mean())
            out["still_rate"] = float((moved < 0.1).float().mean())
            out["moved_mean"] = float(moved.mean())
        return out

    for cond, meta in enumerate(conditions):
        if meta["mode"] != "reach":
            continue
        s = settle[:, 1] == cond if len(settle) else torch.zeros(0, dtype=torch.bool)
        fi = (fall[:, 1] == cond) & (fall[:, 2] > 0.5) if len(fall) else torch.zeros(0, dtype=torch.bool)
        fb = (fall[:, 1] == cond) & (fall[:, 2] < 0.5) if len(fall) else torch.zeros(0, dtype=torch.bool)
        result["conditions"].append({**meta, **stats(s, fi, fb)})
    for d in REACH_DISTANCES:
        conds = [i for i, m in enumerate(conditions) if m["mode"] == "reach" and m["distance"] == d]
        cond_t = torch.tensor(conds)
        s = torch.isin(settle[:, 1].long(), cond_t) if len(settle) else torch.zeros(0, dtype=torch.bool)
        if len(fall):
            in_d = torch.isin(fall[:, 1].long(), cond_t)
            fi, fb = in_d & (fall[:, 2] > 0.5), in_d & (fall[:, 2] < 0.5)
        else:
            fi = fb = torch.zeros(0, dtype=torch.bool)
        result["by_distance"][f"{d:g}"] = stats(s, fi, fb)
    stand_cond = [i for i, m in enumerate(conditions) if m["mode"] == "stand"]
    if stand_cond:
        courts = court_condition == stand_cond[0]
        result["stand"] = {
            "courts": int(courts.sum()),
            "fell_within_20s": int((fell_once & courts).sum()),
            "fall_rate_20s": float((fell_once & courts).float().sum() / courts.float().sum().clamp(min=1)),
        }
    if "jitter" in records:
        result["jitter"] = summarize_jitter(records["jitter"], records["dt"])
    return result


def summarize_grid(records: dict, conditions: list[dict]) -> dict:
    """网格考题的汇总：每个（距离, 预算）格子的成功率（新、旧判定）、冲过头的比例、峰值速度等，
    以及每个距离上成功率达到 50%、80% 所需的最短预算 T50、T80（考题里的预算档）。"""
    settle, fall = records["settle"], records["fall"]
    col = {name: i for i, name in enumerate(SETTLE_COLUMNS)}
    cells: dict[tuple[float, float], list[int]] = {}
    for i, meta in enumerate(conditions):
        if meta["mode"] == "grid":
            cells.setdefault((meta["distance"], meta["budget"]), []).append(i)
    out: dict = {"cells": [], "by_distance": {}}
    empty = torch.zeros(0, dtype=torch.bool)
    for (d, budget), conds in sorted(cells.items()):
        cond_t = torch.tensor(conds)
        rows = settle[torch.isin(settle[:, 1].long(), cond_t)] if len(settle) else settle
        in_c = torch.isin(fall[:, 1].long(), cond_t) if len(fall) else empty
        phase = fall[:, 2] if len(fall) else torch.zeros(0)
        falls_in = int((in_c & (phase == 1)).sum())
        falls_hold = int((in_c & (phase == 2)).sum())
        n = int(rows.shape[0])
        cell = {"distance": d, "budget": budget, "balls": n, "falls_incoming": falls_in, "falls_hold": falls_hold}
        ended = n + falls_in
        cell["fall_per_ball"] = (falls_in + falls_hold) / ended if ended else None
        if n:
            new, old = rows[:, col["success"]], rows[:, col["success_torso"]]
            cell.update(
                success=float(new.mean()),
                success_torso=float(old.mean()),
                # 旧判定算到位、新判定不算的球，拆成两类：结算时捕获点已出圈（冲过头），
                # 或结算时捕获点在圈内、0.3 s 后没保持住（往回走、出圈或还在动）
                old_not_new=float(((old > 0.5) & (new < 0.5)).float().mean()),
                overshoot=float(((old > 0.5) & (rows[:, col["xi_distance"]] >= 0.3)).float().mean()),
                hold_fail=float(((rows[:, col["xi_distance"]] < 0.3) & (new < 0.5)).float().mean()),
                hold_rate=float(rows[:, col["hold_ok"]].mean()),
                xi_median=float(rows[:, col["xi_distance"]].median()),
                torso_median=float(rows[:, col["torso_distance"]].median()),
                settle_speed=float(rows[:, col["settle_speed"]].mean()),
                flight_mean=float(rows[:, col["flight"]].mean()),
                peak_speed_mean=float(rows[:, col["peak_speed"]].mean()),
                peak_speed_max=float(rows[:, col["peak_speed"]].max()),
                peak_accel_mean=float(rows[:, col["peak_accel"]].mean()),
                air_frac=float(rows[:, col["air_frac"]].mean()),
                lead_median=float(rows[:, col["lead_time"]].median()),
            )
        out["cells"].append(cell)
    for d in sorted({c["distance"] for c in out["cells"]}):
        row = [c for c in out["cells"] if c["distance"] == d]
        entry: dict = {}
        for key, name in (("success", "new"), ("success_torso", "torso")):
            for thr in (0.5, 0.8):
                ok = [c["budget"] for c in row if c.get(key) is not None and c[key] >= thr]
                entry[f"T{int(thr * 100)}_{name}"] = min(ok) if ok else None
        speeds = [c["peak_speed_max"] for c in row if c.get("peak_speed_max") is not None]
        entry["peak_speed_max"] = max(speeds) if speeds else None
        out["by_distance"][f"{d:g}"] = entry
    if len(settle):
        peak = settle[:, col["peak_speed"]]
        out["peak_speed_p95"] = float(torch.quantile(peak, 0.95))
        out["peak_accel_p95"] = float(torch.quantile(settle[:, col["peak_accel"]], 0.95))
    if "jitter" in records:
        out["jitter"] = summarize_jitter(records["jitter"], records["dt"])
    return out
