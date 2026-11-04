"""步法训练（单机喂球）用的奖励、价值网络特权观测和终止条件。

环境 ``FootworkEnv`` 维护每个球场的喂球状态：本球要站的位置 ``stand_target``、计划到达时刻 ``cross_time``、
到点结算事件 ``arrive_event`` 等，这里的函数只读这些量。位置都是球场局部坐标；机器人在 x 负半场，
所以局部坐标就是规范坐标。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

INCOMING = 1


def _event_scale(env: ManagerBasedRLEnv) -> float:
    """奖励管理器会把每项乘以步长 dt；事件型奖励除以 dt，使每次事件的分值等于权重。"""
    return 1.0 / float(env.step_dt)


def _base_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return (robot.data.root_pos_w - env.scene.env_origins)[:, :2]


def _incoming(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.ball_state == INCOMING


# ---------------------------------------------------------------------------
# 奖励
# ---------------------------------------------------------------------------


def arrive_reward(env: ManagerBasedRLEnv, tolerance: float = 0.3, sharpness: float = 4.0) -> torch.Tensor:
    """球下降到击球参考高度的那一刻结算一次：离要站的位置 d 米，得 exp(-sharpness·max(d-tolerance, 0))。

    形式取自 BWB 的步法阶段：0.3 m 以内满分，正手、反手两侧都留有余地。
    """
    outside = (env.arrive_distance - tolerance).clamp(min=0.0)
    return env.arrive_event.float() * torch.exp(-sharpness * outside) * _event_scale(env)


def arrive_settled_reward(env: ManagerBasedRLEnv, tolerance: float = 0.3, speed_sigma: float = 0.5) -> torch.Tensor:
    """到点结算时人已经站进容差圈、身体也基本停住，再加一笔：击球要求脚下稳。"""
    inside = (env.arrive_distance <= tolerance).float()
    settled = torch.exp(-((env.arrive_speed / speed_sigma) ** 2))
    return env.arrive_event.float() * inside * settled * _event_scale(env)


def progress_reward(env: ManagerBasedRLEnv, reference_speed: float = 1.5) -> torch.Tensor:
    """球在飞来的途中，每一步离要站的位置近了多少，按参考速度归一化到 [-1, 1]（booster-mjlab 的写法）。"""
    rate = env.target_progress / (float(env.step_dt) * reference_speed)
    return _incoming(env).float() * rate.clamp(-1.0, 1.0)


def recover_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.5) -> torch.Tensor:
    """这一球结算之后、下一球发出之前，回到准备位置（半场中心）。"""
    distance = torch.linalg.norm(_base_xy(env, asset_cfg) - env.ready_point, dim=-1)
    return (~_incoming(env)).float() * torch.exp(-distance / sigma)


def face_net_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """面朝球网：朝向向量在 +x 上的分量。持拍手一侧的约定（球落在右前方）以面朝网为前提。"""
    robot: Articulation = env.scene[asset_cfg.name]
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    forward_x = 1.0 - 2.0 * (y * y + z * z)
    return forward_x


def fall_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """摔倒（被终止条件判定，不含超时）时扣一次分。权重取与到位奖励同一量级：摔一跤要抵得上好几球。"""
    return env.termination_manager.terminated.float() * _event_scale(env)


def both_feet_air_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float = 1.0) -> torch.Tensor:
    """双脚同时离地。步法里不需要跳，腾空落地最容易摔。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    return (force < force_threshold).all(dim=-1).float()


def feet_air_time_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    threshold: float = 0.25,
    move_distance: float = 0.3,
) -> torch.Tensor:
    """需要移动时，鼓励迈出完整的步子：每只脚落地那一刻，得 (这一步腾空时长 - threshold)。

    写法同 Isaac Lab 行走任务的 feet_air_time，只是“需要移动”由离目标（或准备位置）的距离判断，
    而不是速度指令。站着不动时不给，免得原地踏步。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    base_xy = _base_xy(env, asset_cfg)
    goal = torch.where(_incoming(env).unsqueeze(-1), env.stand_target, env.ready_point)
    moving = torch.linalg.norm(base_xy - goal, dim=-1) > move_distance
    return reward * moving.float()


def goal_velocity_tracking_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float = 0.25) -> torch.Tensor:
    """有移动指令时，躯干水平速度跟踪指令：exp(-|v - c|² / std²)，写法同 Isaac Lab 行走任务的 track_lin_vel_xy_exp。

    指令 ``env.goal_cmd`` 由环境每步算好（指向当前目标）。没有指令（已到点、第 0 级不用动）时这一项为 0：
    只奖励“该走的时候走对”，不变成“活着就有分”，免得摔倒的代价被抬高、反而更不敢迈步。
    """
    robot: Articulation = env.scene[asset_cfg.name]
    command = env.goal_cmd
    active = torch.linalg.norm(command, dim=-1) > 1e-6
    error = torch.sum(torch.square(robot.data.root_lin_vel_w[:, :2] - command), dim=-1)
    return active.float() * torch.exp(-error / (std * std))


def feet_air_time_biped_reward(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 0.4, command_threshold: float = 0.1
) -> torch.Tensor:
    """单脚支撑时，奖励这一阶段已持续的时长（上限 threshold），只为正；有移动指令时才给。

    同 Isaac Lab 的 feet_air_time_positive_biped。原来的 feet_air_time_reward 给的是“腾空时长 − 0.25 s”，
    小碎步和接触抖动都是负分，等于在惩罚试探性的迈步。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    moving = torch.linalg.norm(env.goal_cmd, dim=-1) > command_threshold
    return reward * moving.float()


# ---------------------------------------------------------------------------
# 价值网络（critic）的特权观测：不进提交的模型，可以用环境内部的任何量
# ---------------------------------------------------------------------------


def stand_target_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """本球要站的位置减去当前位置（球场坐标，2 维）；没有来球时为 0。"""
    rel = env.stand_target - _base_xy(env, asset_cfg)
    return rel * _incoming(env).float().unsqueeze(-1)


def ready_point_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """准备位置减去当前位置（2 维）。"""
    return env.ready_point - _base_xy(env, asset_cfg)


def time_to_arrive(env: ManagerBasedRLEnv, max_time: float = 3.0) -> torch.Tensor:
    """离本球结算还有几秒；没有来球时为 0（1 维）。"""
    remaining = (env.cross_time - env.ball_clock).clamp(0.0, max_time)
    return (remaining * _incoming(env).float()).unsqueeze(-1)


def ball_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """[来球中, 已结算等下一球]（2 维）。"""
    incoming = _incoming(env).float()
    return torch.stack((incoming, 1.0 - incoming), dim=-1)


def feet_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float = 1.0) -> torch.Tensor:
    """两只脚是否着地（2 维）。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    return (force > force_threshold).float()


def base_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return (robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]).unsqueeze(-1)


def curriculum_level(env: ManagerBasedRLEnv) -> torch.Tensor:
    """当前课程级别，归一化到 [0, 1]（1 维）。"""
    top = max(len(env.cfg.curriculum_levels) - 1, 1)
    return (env.level.float() / top).unsqueeze(-1)


def goal_command(env: ManagerBasedRLEnv) -> torch.Tensor:
    """当前的速度指令（球场坐标，2 维），只给修正线的价值网络看。"""
    return env.goal_cmd.clone()


def episode_time_left(env: ManagerBasedRLEnv) -> torch.Tensor:
    """本局还剩几秒（1 维）。超时截断对价值估计是可见的，价值网络才不会把截断当成失败。"""
    left = (env.max_episode_length - env.episode_length_buf).float() * float(env.step_dt)
    return left.unsqueeze(-1)
