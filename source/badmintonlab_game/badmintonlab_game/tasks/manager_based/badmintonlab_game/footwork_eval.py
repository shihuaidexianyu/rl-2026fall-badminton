"""技能体检和步法录像用的评测环境：在 ``FootworkEnv`` 上把课程换成固定的考题，训练用的代码路径不变。

每个球场一道固定的考题，整场用固定种子：

- **站立**：每隔约 3 s 发一个球，要站的位置就是发球那一刻机器人所在的位置（不用动），看 20 s 里摔不摔；
- **到位**：要站的位置 = 发球那一刻的位置 + 固定偏移（距离 d、方向 θ）；下一个球偏移取反，来回往返。
  出生点放在往返线段的一端，两端关于半场中心对称，都在训练覆盖的范围内。

每个球结算时记下：是否按时到位（离要站的位置 < 0.3 m）、到位距离、水平速度、“没动”（比发球时只近了
不到 0.1 m）。摔倒（躯干过低或倾斜过大）时，记在当时正在接的那个球上；在两球之间（结算后、下一球发出前）摔的单独记。
摔倒的球场按原出生点重新开始，继续答题。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .footwork_env import FootworkEnv

# 半场中心（规范坐标），也是步法环境的准备位置
CENTER = (-3.35, 0.0)
REACH_DISTANCES = (0.5, 1.0, 2.0, 3.0)
# 方向：0° 为正前方（朝网，+x），90° 为左（+y）
DIRECTIONS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
DIRECTION_NAMES = ("前", "左前", "左", "左后", "后", "右后", "右", "右前")
# 各距离给的飞行时间：取训练课程里同等距离那一级的中值，且不短于“距离 / 1.6 m/s + 0.5 s”
_LEVEL_FLIGHT_MID = {0.5: 1.9, 1.0: 1.7, 2.0: 1.6, 3.0: 1.5}
STAND_FLIGHT = 2.1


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

    # ---------------------------------------------------------------- 记录

    def begin_round(self):
        """开始一轮考试：清空记录。调用顺序：``env.reset()`` → ``begin_round()`` → 步进 → ``end_round()``。"""
        self.settle_records: list[torch.Tensor] = []
        self.fall_records: list[torch.Tensor] = []
        self.fell_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._recording = True

    def end_round(self) -> dict:
        """整理本轮记录（CPU）：每个结算的球一行、每次摔倒一行。"""
        self._recording = False
        settle = torch.cat(self.settle_records).cpu() if self.settle_records else torch.zeros((0, 6))
        fall = torch.cat(self.fall_records).cpu() if self.fall_records else torch.zeros((0, 3))
        return {
            "settle": settle,
            "fall": fall,
            "fell_once": self.fell_once.cpu(),
            "condition": self.eval_condition.cpu(),
        }

    # ---------------------------------------------------------------- 考题

    def _sample_ball(self, ids: torch.Tensor, base_xy: torch.Tensor):
        k = self.eval_ball_index[ids] % self.eval_offsets.shape[1]
        stand = base_xy[ids] + self.eval_offsets[ids, k]
        flight = self.eval_flight[ids, k]
        self.eval_ball_index[ids] += 1
        return torch.zeros_like(k), stand, flight

    def _record_success(self, counted: torch.Tensor, success: torch.Tensor):
        # 不升降级；只记下结算结果：[球场, 考题, 是否到位, 到位距离, 水平速度, 发球时的距离]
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
                # [球场, 考题, 阶段]：阶段 1 = 来球途中摔倒，0 = 两球之间（到位后或开局等球时）摔倒
                phase = (self.ball_state[fell_ids] == self.INCOMING).float()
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
    return result
