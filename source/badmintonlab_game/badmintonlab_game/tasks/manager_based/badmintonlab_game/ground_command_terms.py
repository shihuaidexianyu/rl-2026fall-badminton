"""地面课程共享观测、初始化和奖励管理器接口。"""

from __future__ import annotations

import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz

from .ground_command_interface import observation_affine
from .ground_command_sampling import StandingKinematics, court_points
from .strike_terms import heading_vector


def reset_standing(env, env_ids, pose_scale=None, yaw_range=None):
    ids = env_ids
    robot = env.scene["robot_0"]
    if not hasattr(env, "standing_kinematics"):
        env.standing_kinematics = StandingKinematics(robot.joint_names, env.device)
    q = robot.data.default_joint_pos[ids].clone()
    scale_value = getattr(env.cfg, "initial_pose_scale", 1.) if pose_scale is None else pose_scale
    scale = torch.as_tensor(scale_value, device=env.device, dtype=q.dtype)
    if scale.ndim == 0:
        scale = scale.expand(len(ids))
    if scale.shape != (len(ids),) or not torch.all((0 <= scale) & (scale <= 1)):
        raise ValueError("站姿扰动强度必须在0–1；0为默认姿态，1为原完整分布")
    spread = torch.full_like(q, .015)
    for j, name in enumerate(robot.joint_names):
        if "Shoulder" in name or "Elbow" in name:
            spread[:, j] = .03
    q += (torch.rand_like(q) * 2 - 1) * spread * scale[:, None]
    limits = robot.data.soft_joint_pos_limits[ids]
    q = q.clamp(limits[..., 0], limits[..., 1])
    state = robot.data.default_root_state[ids].clone()
    positions, _ = court_points(len(ids), env.device)
    state[:, :2] = positions + env.scene.env_origins[ids, :2]
    roll, pitch = ((torch.rand(len(ids), device=env.device) * 2 - 1) * .01 * scale for _ in range(2))
    yaw_value = env.cfg.initial_yaw_range if yaw_range is None else yaw_range
    yaw_limit = torch.as_tensor(yaw_value, device=env.device, dtype=q.dtype)
    if yaw_limit.ndim == 0:
        yaw_limit = yaw_limit.expand(len(ids))
    if yaw_limit.shape != (len(ids),) or not torch.isfinite(yaw_limit).all() or (yaw_limit < 0).any():
        raise ValueError("yaw扰动范围必须是非负有限值")
    yaw = (torch.rand(len(ids), device=env.device) * 2 - 1) * yaw_limit
    state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    state[:, 2] = env.standing_kinematics.grounded_height(q, matrix_from_quat(state[:, 3:7])) + env.scene.env_origins[ids, 2]
    state[:, 7:] = 0
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
    robot.write_root_state_to_sim(state, env_ids=ids)


def actor_raw(env, asset_cfg=None, side=0):
    """单一共享实现；外部环境须提供同结构ground_command_provider。"""
    provider = getattr(env, "ground_command_provider", None)
    if provider is not None:
        return provider.actor_raw(env, asset_cfg, side)
    if not getattr(env, "_ground_ready", False):
        return torch.zeros((env.num_envs, 202), device=env.device)
    robot = env.robot
    root = robot.data.root_pos_w - env.scene.env_origins
    packet = env.frontend.value
    preview = torch.cat((packet[:, 2:4], packet[:, 4:5]), -1)
    ball = torch.where(env.released[:, None], env.ball.data.root_pos_w - env.scene.env_origins, preview)
    velocity = env.ball.data.root_lin_vel_w * env.released[:, None]
    axis = torch.zeros_like(root)
    axis[:, 0] = 1.
    forward = quat_apply(robot.data.root_quat_w, axis)[:, :2]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sign = 1 if side == 0 else -1
    position = torch.cat((root[:, :2] * sign, root[:, 2:]), -1)
    stand = torch.cat((packet[:, :2], root[:, 2:]), -1)
    sweet_position = robot.data.body_pos_w[:, env.sweet_id] - robot.data.root_pos_w
    sweet_velocity = robot.data.body_lin_vel_w[:, env.sweet_id] - robot.data.root_lin_vel_w
    normal = quat_apply(robot.data.body_quat_w[:, env.sweet_id], axis)
    command = torch.cat((heading_vector(robot, stand - root)[:, :2],
                         heading_vector(robot, preview - root), (packet[:, 5] - env.clock)[:, None],
                         heading_vector(robot, packet[:, 6:9]), packet[:, 9:]), -1)
    return torch.cat((forward * sign, position, quat_apply_inverse(robot.data.root_quat_w, ball - root),
                      quat_apply_inverse(robot.data.root_quat_w, velocity - robot.data.root_lin_vel_w),
                      robot.data.root_lin_vel_b, robot.data.root_ang_vel_b, robot.data.projected_gravity_b,
                      *(env.q_history[i] for i in (0, 1, 5)), robot.data.joint_vel,
                      *(env.a_history[i] for i in (0, 1, 5)),
                      torch.stack((~env.hit_seen, ~env.hit_seen), -1).float(),
                      heading_vector(robot, sweet_position), heading_vector(robot, sweet_velocity),
                      heading_vector(robot, normal), command), -1)


def actor_observation(env, asset_cfg=None, side=0):
    raw = actor_raw(env, asset_cfg, side)
    if not hasattr(env, "ground_observation_scale"):
        env.ground_observation_scale, env.ground_observation_bias = observation_affine(env.device)
    return raw * env.ground_observation_scale + env.ground_observation_bias


def critic_observation(env):
    actor = actor_observation(env)
    if not getattr(env, "_ground_ready", False):
        return torch.cat((actor, torch.zeros((env.num_envs, 35), device=env.device)), -1)
    root = env.robot.data.root_pos_w - env.scene.env_origins
    feet = env.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1) > 3.
    previous = torch.cat((feet.float(), root[:, 2:3], env.released[:, None].float(), env.hit_seen[:, None].float()), -1)
    true_target = torch.cat(((env.stand_target - root[:, :2]) / 8.5,
                             (env.strike_target - root) / torch.tensor((8.5, 8.5, 1.8), device=env.device),
                             ((env.deadline - env.clock) / 15)[:, None], env.target_delta_v / 20), -1)
    masks = torch.stack((env.require_hit, env.require_hit, env.task_kind == 3, env.task_kind == 3), -1).float()
    bad = env.hold_total_steps - env.hold_good_steps
    bad_fraction = bad / env.hold_total_steps.clamp_min(1)
    allowed = torch.floor(.01 * torch.round(env.deadline / env.step_dt) + 1e-5)
    remaining = ((allowed - bad) / allowed.clamp_min(1)).clamp(-10, 1)
    state = torch.stack((env.stable_time / .3, env.ready_seen.float(), env.contact_count.float(),
                         torch.where(env.hit_seen, env.clock - env.hit_time, 0.), bad_fraction), -1)
    phases = torch.zeros((env.num_envs, 5), device=env.device)
    phase = torch.where(env.clock >= env.deadline, 4,
                        torch.where((env.stand_target - root[:, :2]).norm(dim=-1) > .2, 1, 2))
    phases.scatter_(1, phase[:, None], 1.)
    schedule = torch.stack((env.initial_distance / 8.5, env.deadline / 15, remaining), -1)
    noise = torch.zeros((env.num_envs, 4), device=env.device)
    return torch.cat((actor, previous, true_target, masks, state, phases, schedule, noise), -1)


def task_reward(env):
    return env.task_reward_integral / env.step_dt


def completed(env):
    return env.task_done


def fallen(env):
    if not getattr(env, "_ground_ready", False):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    root_z = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (root_z < .45) | (env.robot.data.projected_gravity_b[:, 2] > -.70710678)
