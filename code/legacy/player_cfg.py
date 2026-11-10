"""提交用的观测与初始化配置（player 0 视角）。

以官方模板 play 分支 ``player0_cfg.py`` 为底，改了四处。每一处的动机、证据和代价见仓库
``doc/09-提交配置设计.md``，这里只写结论：

1. 删去对手的 4 项观测（朝向 2、位置 3、重力方向 3、关节角 23，共 31 维）。
   基线对站着不动的对手开球，有效率从 78% 掉到 5%：对手的样子一变，连自己的开球都被带偏。
2. 新增回合状态 2 维：[该我击球, 还没开球]。
   原来网络只能从球的位置去猜“现在该不该我打”，猜错就是二次击球或漏开球。
3. 新增球的轨迹预测 6 维：球下降到 1.0 m 时相对自己的位置和剩余时间，落地点和剩余时间。
   把“球会到哪、还剩多久”直接算好，网络不必自己从位置、速度里学抛物线和空气阻力。
4. 出生点改到开球落点的左后方，随机范围缩小。
   模板的出生点让球落在身前约 0.8 m、一半回合落在身体左侧（持拍手是右手），只能扑出去够。
5. 关节角和上一步动作改为三个时刻：当前、1 步前、5 步前（每步 20 ms）。
   网络没有记忆，执行器又有 10–40 ms 的随机延迟，只看一帧推断不出动作起效了没有、正处在动作的哪个阶段。

观测共 189 维（模板 120 维），动作仍是 23 维。

换到 player 1 时，只需把 ``robot_0`` 换成 ``robot_1``、``player_0`` 换成 ``player_1``、
``"side": 0`` 换成 ``"side": 1``。所有坐标镜像都在函数内部按 ``side`` 完成，
``canonical_pose_range`` 里的数值保持不变，不要再手动取反。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp import (
    base_ang_vel,
    base_lin_vel,
    joint_pos_rel,
    joint_vel_rel,
    last_action,
    projected_gravity,
    reset_joints_by_scale,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul, sample_uniform

from badmintonlab_game.assets.court import BadmintonCourtCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


_COURT_CFG = BadmintonCourtCfg()

# 开球时球从这一点静止下落（player 0 视角；评测环境 DualEventsCfg.reset_shuttle_pose）
_SERVE_DROP_X = -0.5 * _COURT_CFG.half_length + 0.8
_SERVE_DROP_Y = 0.0
# 希望球落在自己的“前方 0.45 m、右侧 0.45 m”（右手持拍）。依据：按 URDF 正运动学，
# 在开球合法高度 0.6–1.15 m 内，拍面甜区能够到的范围是前方 0.12–0.85 m、
# 右侧 1.0 m 到左侧 0.3 m（10%–90% 分位）；取这个范围中部、偏身前的一点，四周都留有余量。
_SERVE_CONTACT_FORWARD = 0.45
_SERVE_CONTACT_RIGHT = 0.45
# 出生点随机范围的半宽（模板为 x ±0.35 m、y ±0.39 m、朝向 ±0.12 rad）
_SPAWN_HALF_RANGE_XY = 0.05
_SPAWN_HALF_RANGE_YAW = 0.05

# 球轨迹预测：RK4 积分，0.05 s 一步，最多外推 2.5 s。
# 离线对比：与仿真器的 5 ms 积分相比，落点误差 4–7 cm、时间误差约 13 ms，小于拍面（14 × 20 cm）。
_FORECAST_DT = 0.05
_FORECAST_STEPS = 50
# 击球参考高度：低于开球限高 1.15 m，又处在拍面甜区最容易到达的高度带中间
_HIT_REF_HEIGHT = 1.0

# 关节角和动作的历史取哪几个时刻（往前数的控制步数，一步 20 ms）。最近两帧相邻：执行器延迟最多 40 ms，
# 要看上一个动作起没起效；第三帧在 100 ms 前：关节对指令的响应约 0.1 s 走完，能看出动作的趋势
_HISTORY_OFFSETS = (0, 1, 5)


# ---------------------------------------------------------------------------
# 与模板相同的观测函数（逐行保持模板写法，保证与训练环境的同名函数数值一致）
# ---------------------------------------------------------------------------


def canonical_robot_heading_court(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    forward_b = torch.zeros_like(robot.data.root_pos_w)
    forward_b[:, 0] = 1.0
    forward_w = quat_apply(robot.data.root_quat_w, forward_b)
    heading_xy = forward_w[:, :2]
    heading = heading_xy / torch.clamp(torch.linalg.norm(heading_xy, dim=-1, keepdim=True), min=1e-6)
    return heading if side == 0 else -heading


def canonical_robot_pos_court(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    side: int,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    root_local = robot.data.root_pos_w - env.scene.env_origins
    if side == 0:
        return root_local
    return torch.cat((-root_local[:, :2], root_local[:, 2:3]), dim=-1)


def shuttle_pos_b(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    shuttle_cfg: SceneEntityCfg,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    shuttle: RigidObject = env.scene[shuttle_cfg.name]
    rel_w = shuttle.data.root_pos_w - robot.data.root_pos_w
    return quat_apply_inverse(robot.data.root_quat_w, rel_w)


def shuttle_vel_b(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    shuttle_cfg: SceneEntityCfg,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    shuttle: RigidObject = env.scene[shuttle_cfg.name]
    rel_vel_w = shuttle.data.root_lin_vel_w - robot.data.root_lin_vel_w
    return quat_apply_inverse(robot.data.root_quat_w, rel_vel_w)


# ---------------------------------------------------------------------------
# 改动 5：关节角和动作的隔帧历史
# ---------------------------------------------------------------------------


class sparse_history(ManagerTermBase):
    """同一个观测在若干时刻的值，按 ``offsets`` 拼接：0 为当前控制步，k 为 k 步之前。

    Isaac Lab 自带的 ``history_length`` 只能取连续帧，这里自己维护长度为 ``max(offsets)+1`` 的缓冲区：
    进入新的控制步时推入一帧；同一步内再次计算（例如回合重置后）只覆盖最新一帧；
    刚重置的环境用当前帧填满整个缓冲区，不会看到上一回合的数据。
    缓冲区每次整体重新赋值、不做原地修改，在 ``torch.inference_mode`` 内外调用都安全。
    """

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._buffer: torch.Tensor | None = None
        self._step = -1
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._fresh = torch.ones_like(self._fresh)
            return
        mask = torch.zeros_like(self._fresh)
        mask[env_ids] = True
        self._fresh = self._fresh | mask

    def __call__(
        self,
        env: ManagerBasedEnv,
        source: str,
        offsets: tuple[int, ...],
        asset_cfg: SceneEntityCfg | None = None,
        action_name: str | None = None,
    ) -> torch.Tensor:
        if source == "joint_pos":
            current = joint_pos_rel(env, asset_cfg)
        elif source == "last_action":
            current = last_action(env, action_name)
        else:
            raise ValueError(f"unknown history source {source!r}")
        length = max(offsets) + 1
        step = int(getattr(env, "_sim_step_counter", 0))
        newest = current.unsqueeze(0)
        if self._buffer is None or self._buffer.shape[1:] != current.shape:
            self._buffer = newest.repeat(length, 1, 1)
        elif step != self._step:
            self._buffer = torch.cat((newest, self._buffer[:-1]), dim=0)
        else:
            self._buffer = torch.cat((newest, self._buffer[1:]), dim=0)
        self._step = step
        self._buffer = torch.where(self._fresh.view(1, -1, 1), newest, self._buffer)
        self._fresh = torch.zeros_like(self._fresh)
        return torch.cat([self._buffer[k] for k in offsets], dim=-1)


# ---------------------------------------------------------------------------
# 改动 2：回合状态
# ---------------------------------------------------------------------------


def turn_flags(env: ManagerBasedEnv, side: int) -> torch.Tensor:
    """[该我击球, 还没开球]，取值 0 或 1。

    ``next_hitter``（下一拍该谁打）和 ``last_hitter``（上一拍谁打，-1 表示本回合还没有合法击球）
    由环境的回合状态机维护，训练环境和评测环境都在每回合开始时设好，只有合法击球才更新。
    """
    next_hitter = getattr(env, "next_hitter", None)
    last_hitter = getattr(env, "last_hitter", None)
    if next_hitter is None or last_hitter is None:
        # 构造观测管理器时会先调用一次本函数来确定维数，那时环境还没有建立回合状态
        return torch.zeros((env.num_envs, 2), device=env.device)
    return torch.stack(((next_hitter == side).float(), (last_hitter < 0).float()), dim=-1)


# ---------------------------------------------------------------------------
# 改动 3：球的轨迹预测
# ---------------------------------------------------------------------------


@torch.jit.script
def _rk4_rollout(
    p: torch.Tensor, v: torch.Tensor, dt: float, steps: int, drag_per_mass: float, gravity_z: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """RK4 外推 ``steps`` 步。用 TorchScript 编译是为了让逐元素运算融合，GPU 上快约 3 倍，结果与逐行执行一致。"""
    gravity = torch.zeros_like(v)
    gravity[:, 2] = gravity_z
    positions = [p]
    vertical_velocities = [v[:, 2]]
    for _ in range(steps):
        k1 = gravity - drag_per_mass * torch.linalg.norm(v, dim=-1, keepdim=True) * v
        u = v + 0.5 * dt * k1
        k2 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = v + 0.5 * dt * k2
        k3 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        u = v + dt * k3
        k4 = gravity - drag_per_mass * torch.linalg.norm(u, dim=-1, keepdim=True) * u
        p = p + dt * v + (dt * dt / 6.0) * (k1 + k2 + k3)
        v = v + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        positions.append(p)
        vertical_velocities.append(v[:, 2])
    return torch.stack(positions), torch.stack(vertical_velocities)


def _forecast_trajectory(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """从球的当前状态向前外推，返回各时刻的位置 (K+1, N, 3) 和竖直速度 (K+1, N)。

    位置用球场局部坐标（相对各自球场原点）。受力与环境给球施加的力相同：重力加二次空气阻力
    ``-k|v|v``。不考虑球网、球拍和机器人，所以只在球自由飞行时准确。
    """
    shuttle: RigidObject = env.scene["shuttle"]
    cfg = env.cfg
    drag_per_mass = float(getattr(cfg, "shuttle_drag_k", 0.0011)) / float(getattr(cfg, "shuttle_mass", 0.00519))
    gravity_z = float(getattr(cfg, "gravity_z", -9.81))
    p = shuttle.data.root_pos_w - env.scene.env_origins
    v = shuttle.data.root_lin_vel_w.clone()
    return _rk4_rollout(p, v, _FORECAST_DT, _FORECAST_STEPS, drag_per_mass, gravity_z)


def _first_crossing(
    positions: torch.Tensor, vertical_velocities: torch.Tensor, level: float, descending: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """外推轨迹第一次到达高度 ``level`` 以下（``descending`` 时还要求正在下降）的位置和时间。

    相邻两个外推点之间线性插值。已经满足条件时返回当前位置、时间 0；
    外推范围内一直没有满足时，返回外推终点和外推时长。
    """
    z = positions[..., 2]
    cond = z <= level
    if descending:
        cond = cond & (vertical_velocities <= 0.0)
    last = z.shape[0] - 1
    steps = torch.arange(last + 1, device=z.device).unsqueeze(1).expand_as(cond)
    idx = torch.where(cond, steps, torch.full_like(steps, last)).amin(dim=0)
    found = cond.any(dim=0)
    cols = torch.arange(z.shape[1], device=z.device)
    prev = (idx - 1).clamp(min=0)
    z0, z1 = z[prev, cols], z[idx, cols]
    interpolate = found & (idx > 0) & (z0 > level) & (z0 - z1 > 1e-6)
    frac = torch.where(interpolate, (z0 - level) / (z0 - z1).clamp(min=1e-6), torch.ones_like(z0)).clamp(0.0, 1.0)
    point = positions[prev, cols] + frac.unsqueeze(-1) * (positions[idx, cols] - positions[prev, cols])
    time = torch.where(idx > 0, (prev.to(z.dtype) + frac) * _FORECAST_DT, torch.zeros_like(z0))
    return point, time


def shuttle_forecast(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, side: int) -> torch.Tensor:
    """6 维：[击球参考点 前, 左, 剩余时间, 落地点 x, y, 剩余时间]。

    击球参考点：球下一次下降到 1.0 m 时的水平位置，表示在自己的朝向坐标系里（前为正、左为正），
    告诉网络“往哪走、还剩多久挥拍”。落地点：表示在规范球场坐标里（自己在 x 负半场），
    告诉网络这球落在哪个半场、会不会出界。时间单位为秒，最长 2.5 s。
    """
    robot: Articulation = env.scene[asset_cfg.name]
    positions, vertical_velocities = _forecast_trajectory(env)
    ground = float(getattr(env.cfg, "shuttle_landing_detection_height", 0.03))
    hit_point, hit_time = _first_crossing(positions, vertical_velocities, _HIT_REF_HEIGHT, descending=True)
    land_point, land_time = _first_crossing(positions, vertical_velocities, ground, descending=False)

    forward_b = torch.zeros_like(robot.data.root_pos_w)
    forward_b[:, 0] = 1.0
    heading = quat_apply(robot.data.root_quat_w, forward_b)[:, :2]
    heading = heading / torch.clamp(torch.linalg.norm(heading, dim=-1, keepdim=True), min=1e-6)
    delta = hit_point[:, :2] - (robot.data.root_pos_w - env.scene.env_origins)[:, :2]
    hit_forward = heading[:, 0] * delta[:, 0] + heading[:, 1] * delta[:, 1]
    hit_left = -heading[:, 1] * delta[:, 0] + heading[:, 0] * delta[:, 1]

    sign = 1.0 if side == 0 else -1.0
    return torch.stack(
        (hit_forward, hit_left, hit_time, sign * land_point[:, 0], sign * land_point[:, 1], land_time), dim=-1
    )


# ---------------------------------------------------------------------------
# 改动 4：出生点
# ---------------------------------------------------------------------------


def reset_root_canonical(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    side: int,
    canonical_pose_range: dict[str, tuple[float, float]],
) -> None:
    """按 player 0 视角的范围均匀采样初始位姿，速度为 0。

    side=1 时绕球场中心转 180°：x、y 取反，朝向加 π。这样两侧的机器人相对开球落点的位置相同，
    落点都在持拍手一侧。其余写法与 Isaac Lab 的 ``reset_root_state_uniform`` 相同。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    root_states = asset.data.default_root_state[env_ids].clone()
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    ranges = torch.tensor([canonical_pose_range.get(key, (0.0, 0.0)) for key in keys], device=asset.device)
    samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)
    if side == 1:
        samples[:, 0] = -samples[:, 0]
        samples[:, 1] = -samples[:, 1]
        samples[:, 5] = samples[:, 5] + math.pi
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + samples[:, 0:3]
    orientations = quat_mul(root_states[:, 3:7], quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]))
    asset.write_root_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=asset.device), env_ids=env_ids)


_SPAWN_X = _SERVE_DROP_X - _SERVE_CONTACT_FORWARD
_SPAWN_Y = _SERVE_DROP_Y + _SERVE_CONTACT_RIGHT  # 面朝 +x 时左为 +y：人站在落点左边，球就在右手边


@configclass
class EventsCfg:
    reset_player_0_root = EventTerm(
        func=reset_root_canonical,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0"),
            "side": 0,
            "canonical_pose_range": {
                "x": (_SPAWN_X - _SPAWN_HALF_RANGE_XY, _SPAWN_X + _SPAWN_HALF_RANGE_XY),
                "y": (_SPAWN_Y - _SPAWN_HALF_RANGE_XY, _SPAWN_Y + _SPAWN_HALF_RANGE_XY),
                "z": (-0.01, 0.01),
                "roll": (-0.03, 0.03),
                "pitch": (-0.03, 0.03),
                "yaw": (-_SPAWN_HALF_RANGE_YAW, _SPAWN_HALF_RANGE_YAW),
            },
        },
    )
    # 关节初始状态与模板相同：默认姿态乘 0.95–1.05。默认姿态就是动作为 0 时的目标姿态，从这里开局没有初始冲击
    reset_player_0_joints = EventTerm(
        func=reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"]),
            "position_range": (0.95, 1.05),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class ObsCfg(ObsGroup):
    # 与模板相同：自己的朝向、位置，球的位置、速度（11 维）
    robot_heading_court = ObsTerm(
        func=canonical_robot_heading_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    robot_pos_court = ObsTerm(
        func=canonical_robot_pos_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )
    shuttle_pos_b = ObsTerm(
        func=shuttle_pos_b,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "shuttle_cfg": SceneEntityCfg("shuttle")},
    )
    shuttle_vel_b = ObsTerm(
        func=shuttle_vel_b,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "shuttle_cfg": SceneEntityCfg("shuttle")},
    )
    # 改动 1：模板在这里有对手的朝向、位置、重力方向、关节角（31 维），已删去
    # 本体感知（170 维）。与模板相比，关节角和上一步动作改为当前、1 步前、5 步前三个时刻（改动 5）
    base_lin_vel = ObsTerm(func=base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot_0")})
    base_ang_vel = ObsTerm(func=base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot_0")})
    projected_gravity = ObsTerm(func=projected_gravity, params={"asset_cfg": SceneEntityCfg("robot_0")})
    joint_pos = ObsTerm(
        func=sparse_history,
        params={"source": "joint_pos", "offsets": _HISTORY_OFFSETS, "asset_cfg": SceneEntityCfg("robot_0")},
    )
    joint_vel = ObsTerm(func=joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
    last_action = ObsTerm(
        func=sparse_history,
        params={"source": "last_action", "offsets": _HISTORY_OFFSETS, "action_name": "player_0"},
    )
    # 改动 2：回合状态（2 维）
    turn = ObsTerm(func=turn_flags, params={"side": 0})
    # 改动 3：球的轨迹预测（6 维）
    shuttle_forecast = ObsTerm(
        func=shuttle_forecast, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


# 延迟导入确保旧189维player_cfg仍可单文件复制到官方评测包。
def _strike_position(env, asset_cfg):
    from .strike_terms import scheduled_ball_position
    return scheduled_ball_position(env, asset_cfg)


def _strike_velocity(env, asset_cfg):
    from .strike_terms import scheduled_ball_velocity
    return scheduled_ball_velocity(env, asset_cfg)


def _strike_racket(env, asset_cfg):
    from .strike_terms import racket_state
    return racket_state(env, asset_cfg)


def _strike_command(env, asset_cfg, side):
    from .strike_terms import command_observation
    return command_observation(env, asset_cfg, side)


def _strike_reset(env, env_ids, asset_cfg, spread):
    from .strike_terms import reset_standing_joints
    return reset_standing_joints(env, env_ids, asset_cfg, spread)


@configclass
class StrikeObsCfg(ObsCfg):
    """202维低层执行接口；未来上层规划器提供同样的10维指令。"""

    shuttle_forecast = None
    shuttle_pos_b = ObsTerm(func=_strike_position, params={"asset_cfg": SceneEntityCfg("robot_0")})
    shuttle_vel_b = ObsTerm(func=_strike_velocity, params={"asset_cfg": SceneEntityCfg("robot_0")})
    racket_state = ObsTerm(func=_strike_racket, params={"asset_cfg": SceneEntityCfg("robot_0")})
    strike_command = ObsTerm(
        func=_strike_command, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
    )


@configclass
class StrikeEventsCfg(EventsCfg):
    reset_player_0_joints = EventTerm(
        func=_strike_reset, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot_0"), "spread": 0.03},
    )


def _ground_observation(env, asset_cfg, side):
    from .ground_command_terms import actor_observation
    return actor_observation(env, asset_cfg, side)


def _ground_reset(env, env_ids):
    # 与训练共享initial_pose_scale/yaw；缺省完整分布，无物理暖机或脚本扶稳。
    from .ground_command_terms import reset_standing
    return reset_standing(env, env_ids)


@configclass
class GroundObsCfg(ObsGroup):
    """地面v2的202维固定尺度接口；训练与部署使用同一观测函数。"""

    observation = ObsTerm(func=_ground_observation, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class GroundEventsCfg:
    reset_standing = EventTerm(func=_ground_reset, mode="reset")


def _persistent_ground_observation(env, asset_cfg, side):
    from .ground_command_persistent_terms import actor_observation
    return actor_observation(env, asset_cfg, side)


@configclass
class PersistentGroundObsCfg(GroundObsCfg):
    """v3：203维，共享默认保持模式、占位与固定尺度。"""
    observation = ObsTerm(func=_persistent_ground_observation,
                          params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0})


def _pipeline_observation(env, asset_cfg, side):
    from badmintonlab_game.observations import actor_observation
    return actor_observation(env, asset_cfg, side)


@configclass
class PipelineObsCfg(GroundObsCfg):
    """206维v4；比赛须显式安装提供规范坐标/因果指令与历史的provider。"""
    observation = ObsTerm(func=_pipeline_observation,
                          params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0})
