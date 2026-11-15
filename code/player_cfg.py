"""206 维 Pipeline actor 的比赛观测、因果命令提供者和初始化配置。

本文件可单独作为官方 ``player_cfg.py``：命令与历史状态由观测管理器持有，TorchScript
仍是无隐藏状态的 206→23 神经策略。所有场地量先转到 player 0 规范视角；机体系量不再旋转。
本地 ``bl-eval`` 用 ``install(env_cfg, side)`` 在 ``gym.make()`` 前安装到指定一侧。
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
from badmintonlab_game.assets.court import BadmintonCourtCfg
from isaaclab.envs.mdp import reset_joints_by_scale, reset_root_state_uniform
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

_COURT = BadmintonCourtCfg()
_BOUNDS = (-6.55, -1.25, -2.44, 2.44)
_HISTORY = (0, 1, 5)
_CONTROL_DT = 0.02
_FORECAST_DT = 0.02
_FORECAST_STEPS = 150
_READY = (-0.5 * _COURT.half_length, 0.0)  # 回位点：官方 reset 出生区的中心
_RETURN_MIN_DISTANCE = 0.2  # 离回位点不到这个距离就不发回位命令（训练的稳定位置容差）
# 官方开球点（player 0 视角）在 x = −0.5 × 半场长 + 0.8、y = 0，球从 2.2 m 静止下落。
# 出生点取这个击球点对应的站位（与 _stand_for 相同：往后 0.4 m、往左 0.4 m），开球不用走。
_SPAWN = (-0.5 * _COURT.half_length + 0.8 - 0.4, 0.4)
_OUT_LIMITS = (_COURT.half_length, _COURT.singles_half_width)  # 官方出界判定的单打边界
_OUT_MARGIN = 0.1  # 预测越界超过这个余量才放过来球


def _advance_control_clock(clock_steps, clock, env_ids):
    """Derive per-episode time from integer control ticks, avoiding accumulated float drift."""
    clock_steps[env_ids] += 1
    clock[env_ids] = clock_steps[env_ids].to(clock.dtype) * _CONTROL_DT


def _motion_reference(distance):
    """与训练 lessons.motion_reference 相同的移动参考时间（含 0.34 s 稳定余量）。"""
    return torch.where(distance <= 1.5, 2 * torch.sqrt(distance / 6), distance / 3 + 0.5) + 0.34


def _stand_for(strike):
    """击球点对应的站位：x 往后 0.4 m，y 往侧面 0.4 m，并限制在场内；与训练的几何关系相同。"""
    stand_x = (strike[..., 0] - 0.4).clamp(_BOUNDS[0], _BOUNDS[1])
    stand_y = torch.where(strike[..., 1] > -2.35, strike[..., 1] + 0.4, strike[..., 1] - 0.4)
    return torch.stack((stand_x, stand_y.clamp(_BOUNDS[2], _BOUNDS[3])), -1)


@torch.jit.script
def _rollout(
    position: torch.Tensor,
    velocity: torch.Tensor,
    dt: float,
    steps: int,
    drag_per_mass: float,
    gravity_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RK4 外推自由球轨迹；输入和输出不含球场原点。"""
    gravity = torch.zeros_like(velocity)
    gravity[:, 2] = gravity_z
    positions, velocities = [position], [velocity]
    for _ in range(steps):
        k1 = gravity - drag_per_mass * torch.linalg.norm(velocity, dim=-1, keepdim=True) * velocity
        u = velocity + 0.5 * dt * k1
        k2 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = velocity + 0.5 * dt * k2
        k3 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = velocity + dt * k3
        k4 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        position = position + dt * velocity + dt * dt / 6 * (k1 + k2 + k3)
        velocity = velocity + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        positions.append(position)
        velocities.append(velocity)
    return torch.stack(positions), torch.stack(velocities)


def _first_descending_crossing(positions, velocities, level=1.0):
    """第一次下降到指定高度的位置、时间和速度；没有则取外推终点。"""
    z = positions[..., 2]
    condition = (z <= level) & (velocities[..., 2] <= 0)
    last = z.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device)[:, None].expand_as(condition)
    index = torch.where(condition, steps, torch.full_like(steps, last)).amin(dim=0)
    found = condition.any(dim=0)
    columns = torch.arange(z.shape[1], device=z.device)
    previous = (index - 1).clamp_min(0)
    z0, z1 = z[previous, columns], z[index, columns]
    interpolate = found & (index > 0) & (z0 > level) & (z0 - z1 > 1e-6)
    fraction = torch.where(
        interpolate, (z0 - level) / (z0 - z1).clamp_min(1e-6), torch.ones_like(z0)
    ).clamp(0, 1)
    weight = fraction[:, None]
    point = positions[previous, columns] + weight * (positions[index, columns] - positions[previous, columns])
    velocity = velocities[previous, columns] + weight * (velocities[index, columns] - velocities[previous, columns])
    time = torch.where(index > 0, (previous + fraction) * _FORECAST_DT, torch.zeros_like(z0))
    return point, time, velocity


def _hit_plan(position, velocity, drag_per_mass, gravity_z, serve=False, robot_xy=None):
    """开球取 1 m 下落点。接球在己方场内、高度 0.75–1.45 m、至少留出 0.35 s 的一段轨迹里选点：

    给了机器人当前位置时，选“可用时间减去走到对应站位的参考时间”最大的点；否则取最早的点。
    """
    positions, velocities = _rollout(
        position, velocity, _FORECAST_DT, _FORECAST_STEPS, drag_per_mass, gravity_z
    )
    if serve:
        point, hit_time, incoming = _first_descending_crossing(positions, velocities)
        return point, hit_time.clamp_min(_CONTROL_DT), incoming
    z = positions[..., 2]
    times = torch.arange(positions.shape[0], device=z.device)[:, None] * _FORECAST_DT
    eligible = (
        (z >= 0.75)
        & (z <= 1.45)
        & (velocities[..., 2] <= 0)
        & (positions[..., 0] >= _BOUNDS[0])
        & (positions[..., 0] <= -0.4)
        & (times >= 0.35)
    )
    last = positions.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device)[:, None].expand_as(eligible)
    index = torch.where(eligible, steps, torch.full_like(steps, last)).amin(dim=0)
    if robot_xy is not None:
        distance = (_stand_for(positions) - robot_xy[None]).norm(dim=-1)
        slack = torch.where(eligible, times - _motion_reference(distance), torch.full_like(z, -torch.inf))
        # argmax 在并列时取最早的点
        index = torch.where(eligible.any(dim=0), slack.argmax(dim=0), index)
    columns = torch.arange(z.shape[1], device=z.device)
    if bool(eligible.any()):
        chosen = index.clamp_max(last)
        point = positions[chosen, columns]
        incoming = velocities[chosen, columns]
        hit_time = chosen.float() * _FORECAST_DT
        # 没有可行点的环境单独回退到 1 m 穿越点。
        missing = ~eligible.any(dim=0)
    else:
        missing = torch.ones_like(position[:, 0], dtype=torch.bool)
        point, incoming, hit_time = position, velocity, torch.zeros_like(missing, dtype=torch.float)
    if bool(missing.any()):
        fallback = _first_descending_crossing(positions[:, missing], velocities[:, missing])
        point[missing] = fallback[0]
        hit_time[missing] = fallback[1]
        incoming[missing] = fallback[2]
    return point, hit_time.clamp_min(_CONTROL_DT), incoming


def _ball_released(active, require_hit, serve, time_to_deadline):
    """官方开球从回合重置起就是真实落球；其他训练兼容命令仍在截止前 0.23 s 切换。"""
    return active & require_hit & (serve | (time_to_deadline <= 0.23))


def _goes_out(position, velocity, drag_per_mass, gravity_z):
    """来球落地前会不会飞出单打边界。官方在空中连续判出界、判最后击球方输，所以这种球不接。"""
    positions, _ = _rollout(position, velocity, _FORECAST_DT, _FORECAST_STEPS, drag_per_mass, gravity_z)
    flying = torch.cumprod((positions[..., 2] > 0.03).to(torch.int32), dim=0).bool()
    beyond = (positions[..., 0].abs() > _OUT_LIMITS[0] + _OUT_MARGIN) | (
        positions[..., 1].abs() > _OUT_LIMITS[1] + _OUT_MARGIN
    )
    return (flying & beyond).any(dim=0)


def _legal_delta_v(strike, incoming, drag_per_mass, gravity_z, return_valid=False, prefer_easy=False):
    """从少量确定性出球候选中选合法落点，再减去预测来速得到目标 Δv。"""
    n, device = strike.shape[0], strike.device
    speeds = torch.tensor((6.0, 8.0, 10.0, 12.0, 16.0, 20.0), device=device)
    elevations = torch.tensor((0.2, 0.4, 0.65, 0.9), device=device)
    speed, elevation = torch.meshgrid(speeds, elevations, indexing="ij")
    speed, elevation = speed.flatten(), elevation.flatten()
    azimuth = torch.atan2(-strike[:, 1], 3.5 - strike[:, 0]).clamp(-math.radians(35), math.radians(35))
    direction = torch.stack(
        (
            elevation.cos()[None] * azimuth[:, None].cos(),
            elevation.cos()[None] * azimuth[:, None].sin(),
            elevation.sin()[None].expand(n, -1),
        ),
        dim=-1,
    )
    outgoing = speed[None, :, None] * direction
    count = outgoing.shape[1]
    positions, _ = _rollout(
        strike[:, None].expand(-1, count, -1).reshape(-1, 3),
        outgoing.reshape(-1, 3),
        0.02,
        150,
        drag_per_mass,
        gravity_z,
    )
    positions = positions.reshape(positions.shape[0], n, count, 3)
    active = torch.ones((n, count), dtype=torch.bool, device=device)
    crossed = torch.zeros_like(active)
    bad = torch.zeros_like(active)
    landed = torch.zeros_like(active)
    land = torch.zeros((n, count, 2), device=device)
    for index in range(positions.shape[0] - 1):
        old, new = positions[index], positions[index + 1]
        cross = active & (old[..., 0] < 0) & (new[..., 0] >= 0)
        fraction = (-old[..., 0] / (new[..., 0] - old[..., 0]).clamp_min(1e-9)).clamp(0, 1)
        at = old + fraction[..., None] * (new - old)
        net = 1.524 + (1.55 - 1.524) * at[..., 1].abs() / 3.05
        bad |= cross & (at[..., 2] < net + 0.04)
        crossed |= cross
        bad |= active & ((new[..., 0].abs() > 6.65) | (new[..., 1].abs() > 2.54))
        ground = active & (new[..., 2] <= 0.03)
        valid_ground = ground & crossed & (new[..., 0] > 0) & ~bad
        landed |= valid_ground
        land = torch.where(valid_ground[..., None], new[..., :2], land)
        active &= ~(ground | bad)
        if not bool(active.any()):
            break
    score = (land[..., 0] - 3.5).square() + land[..., 1].square() + 0.002 * speed[None]
    if prefer_easy:
        # 与训练 official_serve 一致：先选所需 Δv 最小的合法发球，不额外追求底线落点。
        score = (outgoing - incoming[:, None]).norm(dim=-1)
    chosen = torch.where(landed, score, torch.full_like(score, torch.inf)).argmin(dim=1)
    selected = outgoing[torch.arange(n, device=device), chosen]
    fallback = torch.tensor((8.0, 0.0, 3.0), device=device)
    selected = torch.where(landed.any(dim=1)[:, None], selected, fallback.expand(n, -1))
    delta_v = selected - incoming
    return (delta_v, landed.any(dim=1)) if return_valid else delta_v


def _heading_vector(forward, vector):
    """规范世界向量转到 yaw-only 朝向系。"""
    x, y = forward.unbind(-1)
    return torch.stack((x * vector[:, 0] + y * vector[:, 1], -y * vector[:, 0] + x * vector[:, 1], vector[:, 2]), -1)


def _relative_ball(root, root_quat, root_velocity, preview, ball, velocity, released, side=0):
    """与训练一致：未释放时用预览位置，且球速通道为 0 - 机体速度。"""
    ball = torch.where(released[:, None], ball, preview)
    velocity = velocity * released[:, None]
    # 场地量已经转到规范视角，root_quat 仍是真实世界朝向；先还原向量再转机体系。
    position_delta = ball - root
    velocity_delta = velocity - root_velocity
    if side == 1:
        position_delta = position_delta.clone()
        velocity_delta = velocity_delta.clone()
        position_delta[:, :2] *= -1
        velocity_delta[:, :2] *= -1
    return quat_apply_inverse(root_quat, position_delta), quat_apply_inverse(root_quat, velocity_delta)


class PipelineObservation(ManagerTermBase):
    """每侧独立保存稀疏历史、命令前端和 rally 阶段。"""

    def __init__(self, cfg: ObsTerm, env):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.side = int(cfg.params["side"])
        self.sign = 1.0 if self.side == 0 else -1.0
        self.q_history = None
        self.a_history = None
        self.clock_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.clock = torch.zeros(n, device=device)
        self.value = torch.zeros((n, 10), device=device)
        self.packet_time = torch.full((n,), -torch.inf, device=device)
        self.task_id = torch.full((n,), -1, dtype=torch.long, device=device)
        self.holding = torch.ones(n, dtype=torch.bool, device=device)
        self.active = torch.zeros_like(self.holding)
        self.serve = torch.zeros_like(self.holding)
        self.hit_seen = torch.zeros_like(self.holding)
        self.moving = torch.zeros_like(self.holding)  # 正在执行击球后的回位命令
        self.stable_time = torch.zeros(n, device=device)
        self.own_hit_time = torch.full((n,), torch.inf, device=device)
        self._fresh = torch.ones_like(self.holding)
        self._step = -1
        self._sweet_id = None

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = torch.arange(len(self.clock), device=self.clock.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(len(self.clock), device=self.clock.device)[ids]
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.clock.device)
        self._fresh[ids] = True
        self.clock_steps[ids] = 0
        self.clock[ids] = 0
        self.value[ids] = 0
        self.packet_time[ids] = -torch.inf
        self.task_id[ids] = -1
        self.holding[ids] = True
        self.active[ids] = False
        self.serve[ids] = False
        self.moving[ids] = False
        self.stable_time[ids] = 0
        self.hit_seen[ids] = False
        self.own_hit_time[ids] = torch.inf
        if self.q_history is not None:
            self.q_history[:, ids] = 0
            self.a_history[:, ids] = 0

    def _canonical(self, vector):
        result = vector.clone()
        result[:, :2] *= self.sign
        return result

    def _receive(self, ids, packet):
        self.task_id[ids] += 1
        self.value[ids] = packet
        self.packet_time[ids] = self.clock[ids]

    def _holding_packet(self, env, ids):
        robot = env.scene[f"robot_{self.side}"]
        root = self._canonical(robot.data.root_pos_w[ids] - env.scene.env_origins[ids])
        packet = torch.zeros((len(ids), 10), device=env.device)
        packet[:, :2] = root[:, :2]
        self._receive(ids, packet)

    def _begin(self, env, ids, serve):
        if not len(ids):
            return
        shuttle = env.scene["shuttle"]
        position = self._canonical(shuttle.data.root_pos_w[ids] - env.scene.env_origins[ids])
        velocity = self._canonical(shuttle.data.root_lin_vel_w[ids])
        drag = float(env.cfg.shuttle_drag_k) / float(env.cfg.shuttle_mass)
        if not serve:
            stay = ~_goes_out(position, velocity, drag, float(env.cfg.gravity_z))
            ids, position, velocity = ids[stay], position[stay], velocity[stay]
            if not len(ids):
                return
        robot = env.scene[f"robot_{self.side}"]
        robot_xy = self._canonical(robot.data.root_pos_w[ids] - env.scene.env_origins[ids])[:, :2]
        strike, flight_time, incoming = _hit_plan(
            position, velocity, drag, float(env.cfg.gravity_z), serve=serve, robot_xy=None if serve else robot_xy
        )
        viable = (
            (strike[:, 0] >= _BOUNDS[0]) & (strike[:, 0] <= -0.4)
            & (strike[:, 1].abs() <= 2.54) & (strike[:, 2] >= 0.7) & (strike[:, 2] <= 1.65)
        )
        ids, strike, flight_time, incoming = ids[viable], strike[viable], flight_time[viable], incoming[viable]
        if not len(ids):
            return
        delta_v, legal = _legal_delta_v(
            strike, incoming, drag, float(env.cfg.gravity_z), return_valid=True, prefer_easy=serve
        )
        ids, strike, flight_time, delta_v = ids[legal], strike[legal], flight_time[legal], delta_v[legal]
        if not len(ids):
            return
        stand = _stand_for(strike)
        deadline = self.clock[ids] + flight_time
        packet = torch.cat((stand, strike, deadline[:, None], delta_v, torch.ones((len(ids), 1), device=env.device)), -1)
        self.holding[ids] = False
        self.active[ids] = True
        self.moving[ids] = False
        self.serve[ids] = serve
        self.hit_seen[ids] = False
        self.own_hit_time[ids] = torch.inf
        self._receive(ids, packet)

    def _update_command(self, env, new_step=True):
        next_hitter, last_hitter = env.next_hitter, env.last_hitter
        # 轮到自己开球或对方刚击球：发击球命令；正在回位也立即改发
        waiting = self.holding | self.moving
        if waiting.any():
            ids = waiting.nonzero().flatten()
            serve = (next_hitter[ids] == self.side) & (last_hitter[ids] < 0)
            incoming = (next_hitter[ids] == self.side) & (last_hitter[ids] == 1 - self.side)
            self._begin(env, ids[serve], True)
            self._begin(env, ids[incoming & ~serve], False)
        if self.active.any():
            ids = self.active.nonzero().flatten()
            own_hit = (last_hitter[ids] == self.side) & ~self.hit_seen[ids]
            self.hit_seen[ids] |= own_hit
            self.own_hit_time[ids[own_hit]] = self.clock[ids[own_hit]]
            done = self.hit_seen[ids] & (
                self.clock[ids] >= self.own_hit_time[ids] + 0.12 - env.physics_dt * 0.1
            )
            self.holding[ids[done]] = True
            self.active[ids[done]] = False
            self._begin_return(env, ids[done])
        if new_step and self.moving.any():
            self._advance_return(env)

    def _begin_return(self, env, ids):
        """自己击完球后回到回位点：发一条不击球的移动命令；本来就在附近时直接保持。"""
        if not len(ids):
            return
        robot = env.scene[f"robot_{self.side}"]
        root = self._canonical(robot.data.root_pos_w[ids] - env.scene.env_origins[ids])
        ready = torch.tensor(_READY, device=self.clock.device).expand(len(ids), -1)
        distance = (ready - root[:, :2]).norm(dim=-1)
        far = distance > _RETURN_MIN_DISTANCE
        ids, ready, distance = ids[far], ready[far], distance[far]
        if not len(ids):
            return
        # 时限取训练中档时限的下沿（参考时间 × 1.35），对齐到控制步
        budget = torch.ceil(_motion_reference(distance) * 1.35 / _CONTROL_DT - 1e-4) * _CONTROL_DT
        offset = torch.tensor((0.4, -0.4), device=self.clock.device)
        strike = torch.cat((ready + offset, torch.ones_like(distance)[:, None]), -1)  # 不击球时观测里会被清零
        no_hit = torch.zeros((len(ids), 4), device=self.clock.device)  # Δv 3 维 + 是否击球
        packet = torch.cat((ready, strike, (self.clock[ids] + budget)[:, None], no_hit), -1)
        self.holding[ids] = False
        self.moving[ids] = True
        self.serve[ids] = False
        self.stable_time[ids] = 0
        self._receive(ids, packet)

    def _advance_return(self, env):
        """回位命令每控制步更新一次：按训练的稳定条件累计稳定时长，到位稳定 0.3 s 或超时 0.3 s 后转入保持。

        提交侧读不到脚和球拍的接触传感器，所以稳定条件里没有这两项。
        """
        ids = self.moving.nonzero().flatten()
        robot = env.scene[f"robot_{self.side}"]
        root = self._canonical(robot.data.root_pos_w[ids] - env.scene.env_origins[ids])
        stable = (
            ((root[:, :2] - self.value[ids, :2]).norm(dim=-1) <= 0.2 + 1e-6)
            & (robot.data.root_lin_vel_w[ids, :2].norm(dim=-1) <= 0.25 + 1e-6)
            & (robot.data.root_ang_vel_w[ids].norm(dim=-1) <= 0.5 + 1e-6)
            & (robot.data.projected_gravity_b[ids, 2] <= -math.cos(math.pi / 12))
        )
        self.stable_time[ids] = torch.where(stable, self.stable_time[ids] + _CONTROL_DT, 0.0)
        arrived = self.stable_time[ids] >= 0.3 - 1e-6
        expired = self.clock[ids] >= self.value[ids, 5] + 0.3 - 1e-6
        done = ids[arrived | expired]
        self.moving[done] = False
        self.holding[done] = True

    def __call__(self, env, asset_cfg: SceneEntityCfg, side: int):
        # 管理器初始化探测时，play 环境还没有创建回合状态。
        if not hasattr(env, "next_hitter") or not hasattr(env, "last_hitter"):
            return torch.zeros((env.num_envs, 206), device=env.device)
        robot = env.scene[asset_cfg.name]
        step = int(getattr(env, "_sim_step_counter", 0))
        new_step = step != self._step
        fresh_ids = self._fresh.nonzero().flatten()
        joint = robot.data.joint_pos - robot.data.default_joint_pos
        action_dim = env.action_manager.get_term(f"player_{self.side}").action_dim
        action = env.action_manager.action[:, self.side * action_dim : (self.side + 1) * action_dim]
        if self.q_history is None:
            self.q_history = joint[None].repeat(6, 1, 1)
            self.a_history = torch.zeros_like(self.q_history)
        if len(fresh_ids):
            self.clock_steps[fresh_ids] = 0
            self.clock[fresh_ids] = 0
            self.q_history[:, fresh_ids] = joint[fresh_ids]
            self.a_history[:, fresh_ids] = 0
        if new_step:
            unchanged = ~self._fresh
            ids = unchanged.nonzero().flatten()
            _advance_control_clock(self.clock_steps, self.clock, ids)
            self.q_history[:, ids] = torch.cat((joint[ids][None], self.q_history[:-1, ids]), dim=0)
            self.a_history[:, ids] = torch.cat((action[ids][None], self.a_history[:-1, ids]), dim=0)
        else:
            ids = (~self._fresh).nonzero().flatten()
            self.q_history[0, ids] = joint[ids]
            self.a_history[0, ids] = action[ids]
        self._step = step
        # reset 是逐环境事件；同一批新 rally 一次性建立首包和开球命令。
        if len(fresh_ids):
            self._holding_packet(env, fresh_ids)
            serve = fresh_ids[
                (env.next_hitter[fresh_ids] == self.side) & (env.last_hitter[fresh_ids] < 0)
            ]
            self._begin(env, serve, True)
        self._update_command(env, new_step)
        self._fresh[:] = False

        origins = env.scene.env_origins
        root_w = robot.data.root_pos_w - origins
        root = self._canonical(root_w)
        forward = quat_apply(robot.data.root_quat_w, torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, -1))[:, :2]
        forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        forward = forward * self.sign
        shuttle = env.scene["shuttle"]
        preview = torch.cat((self.value[:, 2:4], self.value[:, 4:5]), -1)
        released = _ball_released(
            self.active, self.value[:, 9].bool(), self.serve, self.value[:, 5] - self.clock
        )
        ball = self._canonical(shuttle.data.root_pos_w - origins)
        velocity = self._canonical(shuttle.data.root_lin_vel_w)
        ball_position, ball_velocity = _relative_ball(
            root,
            robot.data.root_quat_w,
            self._canonical(robot.data.root_lin_vel_w),
            preview,
            ball,
            velocity,
            released,
            self.side,
        )
        if self._sweet_id is None:
            self._sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
        sweet_position = self._canonical(robot.data.body_pos_w[:, self._sweet_id] - robot.data.root_pos_w)
        sweet_velocity = self._canonical(robot.data.body_lin_vel_w[:, self._sweet_id] - robot.data.root_lin_vel_w)
        normal = quat_apply(
            robot.data.body_quat_w[:, self._sweet_id],
            torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, -1),
        )
        normal = self._canonical(normal)
        stand = torch.cat((self.value[:, :2], root[:, 2:]), -1)
        command = torch.cat(
            (
                _heading_vector(forward, stand - root)[:, :2],
                _heading_vector(forward, preview - root),
                (self.value[:, 5] - self.clock)[:, None],
                _heading_vector(forward, self.value[:, 6:9]),
                self.value[:, 9:],
            ),
            -1,
        )
        raw = torch.cat(
            (
                forward,
                root,
                ball_position,
                ball_velocity,
                robot.data.root_lin_vel_b,
                robot.data.root_ang_vel_b,
                robot.data.projected_gravity_b,
                *(self.q_history[index] for index in _HISTORY),
                robot.data.joint_vel,
                *(self.a_history[index] for index in _HISTORY),
                torch.stack((~self.hit_seen, ~self.hit_seen), -1).float(),
                _heading_vector(forward, sweet_position),
                _heading_vector(forward, sweet_velocity),
                _heading_vector(forward, normal),
                command,
            ),
            -1,
        )
        no_ball = (~self.value[:, 9].bool()) | self.holding
        for start, end in ((5, 11), (181, 183), (194, 197), (198, 202)):
            raw[:, start:end] = torch.where(no_ball[:, None], 0.0, raw[:, start:end])
        raw[:, 197] = torch.where(self.holding, 0.0, raw[:, 197]).clamp(-20, 120)
        age = torch.where(self.holding, 0.0, self.clock - self.packet_time).clamp(0, 1)
        extra = torch.stack(
            (self.holding.float(), (self.serve & ~self.holding).float(), age, (self.task_id >= 0).float()), -1
        )
        # 固定物理尺度由导出的 TorchScript 内部应用；这里交付原始物理量。
        return torch.cat((raw, extra), -1)


@configclass
class ObsCfg(ObsGroup):
    observation = ObsTerm(
        func=PipelineObservation,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def reset_joint_targets(env, env_ids, asset_cfg: SceneEntityCfg):
    """把 reset 写回时送入执行器的目标设为当前关节姿态，避免延迟队列残留 0 目标。"""
    asset = env.scene[asset_cfg.name]
    position = asset.data.joint_pos[env_ids][:, asset_cfg.joint_ids]
    zeros = torch.zeros_like(position)
    asset.set_joint_position_target(position, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.set_joint_velocity_target(zeros, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.set_joint_effort_target(zeros, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)


def _events(side):
    """出生位姿固定在开球站位、关节取默认角：开球每次都是同一个原地挥拍（doc/05 §3.2）。

    player 1 绕 z 轴转 180° 到对面半场。
    """
    x, y = _SPAWN if side == 0 else (-_SPAWN[0], -_SPAWN[1])
    yaw = 0.0 if side == 0 else math.pi

    @configclass
    class SideEvents:
        reset_root = EventTerm(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(f"robot_{side}"),
                "pose_range": {
                    "x": (x, x),
                    "y": (y, y),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (yaw, yaw),
                },
                "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
            },
        )
        reset_joints = EventTerm(
            func=reset_joints_by_scale,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(f"robot_{side}", joint_names=[".*"]),
                "position_range": (1.0, 1.0),
                "velocity_range": (0.0, 0.0),
            },
        )

        reset_joint_targets = EventTerm(
            func=reset_joint_targets,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg(f"robot_{side}", joint_names=[".*"])},
        )

    return SideEvents()


# 官方模板以类继承方式使用 EventsCfg；本地 install 使用 _events(side) 的实例。
EventsCfg = _events(0).__class__


def install(env_cfg, side: int):
    """在创建环境前替换指定侧的观测与官方等价初始化，不碰公共规则或对手。"""
    if side not in (0, 1):
        raise ValueError("side 只能是 0 或 1")
    observation = ObsCfg()
    observation.observation.params["asset_cfg"] = SceneEntityCfg(f"robot_{side}")
    observation.observation.params["side"] = side
    setattr(env_cfg.observations, f"player_{side}", observation)
    events = _events(side)
    setattr(env_cfg.events, f"reset_player_{side}_root", copy.deepcopy(events.reset_root))
    setattr(env_cfg.events, f"reset_player_{side}_joints", copy.deepcopy(events.reset_joints))
    setattr(env_cfg.events, f"reset_player_{side}_joint_targets", copy.deepcopy(events.reset_joint_targets))
