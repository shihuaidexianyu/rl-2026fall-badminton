"""指令击球的共享观测和奖励。所有指令位置、向量转换至当前水平朝向坐标。"""

from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse


def scheduled_ball_position(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    ball = env.scene["shuttle"]
    pos = ball.data.root_pos_w
    if hasattr(env, "released"):
        # 未投放时给出指令球位，等待区位置不应影响身体控制。
        pos = torch.where(env.released[:, None], pos, env.strike_target + env.scene.env_origins)
    return quat_apply_inverse(robot.data.root_quat_w, pos - robot.data.root_pos_w)


def scheduled_ball_velocity(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    velocity = env.scene["shuttle"].data.root_lin_vel_w
    if hasattr(env, "released"):
        velocity = velocity * env.released[:, None]
    return quat_apply_inverse(robot.data.root_quat_w, velocity - robot.data.root_lin_vel_w)


def heading_vector(robot, vector):
    axis = torch.zeros_like(vector)
    axis[:, 0] = 1.0
    forward = quat_apply(robot.data.root_quat_w, axis)[:, :2]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x, y = forward.unbind(-1)
    return torch.stack((x * vector[:, 0] + y * vector[:, 1], -y * vector[:, 0] + x * vector[:, 1], vector[:, 2]), -1)


def racket_state(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    ids = robot.find_bodies("racket_sweet_spot")[0]
    i = ids[0]
    pos = robot.data.body_pos_w[:, i] - robot.data.root_pos_w
    vel = robot.data.body_lin_vel_w[:, i] - robot.data.root_lin_vel_w
    normal = torch.zeros_like(pos)
    normal[:, 0] = 1.0  # 球拍碰撞盒的薄轴是局部 x
    normal = quat_apply(robot.data.body_quat_w[:, i], normal)
    return torch.cat(tuple(heading_vector(robot, v) for v in (pos, vel, normal)), -1)


def command_observation(env, asset_cfg, side=0):
    """10 维：[站位xy、击球点xyz、剩余秒、冲量xyz、击球开关]。

    训练时由环境发令；比赛侧必须由外部规划器提供 strike_command_provider。
    不静默把缺失的指令换成另一种策略。
    """
    provider = getattr(env, "strike_command_provider", None)
    if provider is not None:
        return provider(env, asset_cfg, side)
    if not hasattr(env, "strike_target"):
        raise RuntimeError("202维指令策略需要环境指令或 strike_command_provider；请勿搭配旧189维配置部署")
    robot = env.scene[asset_cfg.name]
    root = robot.data.root_pos_w - env.scene.env_origins
    stand3 = torch.cat((env.stand_target, root[:, 2:3]), -1)
    stand = heading_vector(robot, stand3 - root)[:, :2]
    point = heading_vector(robot, env.strike_target - root)
    impulse = heading_vector(robot, env.target_impulse) / float(env.cfg.shuttle_mass)
    # 冲量除质量，相当于目标速度变化，避免毫牛秒数值被归一化器放大噪声
    left = env.deadline - env.clock
    return torch.cat((stand, point, left[:, None], impulse, env.require_hit.float()[:, None]), -1)


def critic_extra(env):
    robot = env.scene["robot_0"]
    feet = env.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1) > 1.0
    return torch.cat(
        (feet.float(), robot.data.root_pos_w[:, 2:3], env.released.float()[:, None], env.hit_seen.float()[:, None]), -1
    )


def approach(env):
    return env.progress / env.step_dt


def body_target(env):
    robot = env.scene["robot_0"]
    root = robot.data.root_pos_w - env.scene.env_origins
    d = (root[:, :2] - env.stand_target).norm(dim=-1)
    return torch.exp(-((d / 0.35) ** 2))


def racket_target(env):
    robot = env.scene["robot_0"]
    p = robot.data.body_pos_w[:, env.sweet_id] - env.scene.env_origins
    d = (p - env.strike_target).norm(dim=-1)
    window = (env.deadline - env.clock).abs() < 0.45
    return torch.exp(-((d / 0.20) ** 2)) * env.require_hit * window * ~env.hit_seen


def racket_velocity(env):
    robot = env.scene["robot_0"]
    v = robot.data.body_lin_vel_w[:, env.sweet_id]
    goal = env.target_impulse / (1.75 * env.cfg.shuttle_mass)
    score = torch.exp(-(((v - goal).norm(dim=-1) / 4.0) ** 2))
    close = (robot.data.body_pos_w[:, env.sweet_id] - env.scene.env_origins - env.strike_target).norm(dim=-1) < 0.30
    return score * close * env.require_hit * ~env.hit_seen * ((env.clock - env.deadline).abs() < 0.18)


def hit_reward(env):
    return env.hit_event.float() / env.step_dt


def execution_reward(env):
    return env.execution_score * env.contact_end_event / env.step_dt


def old_success(env):
    return env.old_success_event.float() / env.step_dt


def fell(env):
    return env.termination_manager.terminated.float() / env.step_dt


def finished(env):
    return env.clock >= env.deadline + env.cfg.recovery_s


def reset_standing_joints(env, env_ids, asset_cfg, spread=0.03):
    """有限扰动站姿：腿部仅小扰动，手臂范围逐课扩展；不独立乱采整身关节。"""
    robot = env.scene[asset_cfg.name]
    ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
    q = robot.data.default_joint_pos[ids].clone()
    scales = torch.full_like(q, 0.015)
    for j, name in enumerate(robot.joint_names):
        if "Shoulder" in name or "Elbow" in name:
            scales[:, j] = spread
    q += (torch.rand_like(q) * 2 - 1) * scales
    limits = robot.data.soft_joint_pos_limits[ids]
    q = q.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
