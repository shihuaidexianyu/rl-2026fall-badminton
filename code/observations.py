"""站姿初始化、206/238 维观测和终止判定。"""

import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz

from .commands import observation_affine
from .lessons import INTERFACE as INTERFACE
from .lessons import LESSONS, points
from .sampling import StandingKinematics, court_points


def reset_body(env, env_ids, pose_scale=None, yaw_range=None):
    ids = env_ids
    robot = env.scene["robot_0"]
    if not hasattr(env, "standing_kinematics"):
        env.standing_kinematics = StandingKinematics(robot.joint_names, env.device)
    joints = robot.data.default_joint_pos[ids].clone()
    scale_value = getattr(env.cfg, "initial_pose_scale", 1.0) if pose_scale is None else pose_scale
    scale = torch.as_tensor(scale_value, device=env.device, dtype=joints.dtype)
    if scale.ndim == 0:
        scale = scale.expand(len(ids))
    if scale.shape != (len(ids),) or not torch.all((0 <= scale) & (scale <= 1)):
        raise ValueError("站姿扰动强度必须在0–1；0为默认姿态，1为原完整分布")
    spread = torch.full_like(joints, 0.015)
    for index, name in enumerate(robot.joint_names):
        if "Shoulder" in name or "Elbow" in name:
            spread[:, index] = 0.03
    joints += (torch.rand_like(joints) * 2 - 1) * spread * scale[:, None]
    limits = robot.data.soft_joint_pos_limits[ids]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    state = robot.data.default_root_state[ids].clone()
    positions, _ = court_points(len(ids), env.device)
    state[:, :2] = positions + env.scene.env_origins[ids, :2]
    roll, pitch = ((torch.rand(len(ids), device=env.device) * 2 - 1) * 0.01 * scale for _ in range(2))
    yaw_value = env.cfg.initial_yaw_range if yaw_range is None else yaw_range
    yaw_limit = torch.as_tensor(yaw_value, device=env.device, dtype=joints.dtype)
    if yaw_limit.ndim == 0:
        yaw_limit = yaw_limit.expand(len(ids))
    if yaw_limit.shape != (len(ids),) or not torch.isfinite(yaw_limit).all() or (yaw_limit < 0).any():
        raise ValueError("yaw扰动范围必须是非负有限值")
    yaw = (torch.rand(len(ids), device=env.device) * 2 - 1) * yaw_limit
    state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    state[:, 2] = (
        env.standing_kinematics.grounded_height(joints, matrix_from_quat(state[:, 3:7])) + env.scene.env_origins[ids, 2]
    )
    state[:, 7:] = 0
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
    robot.write_root_state_to_sim(state, env_ids=ids)


def heading_vector(robot, vector):
    axis = torch.zeros_like(vector)
    axis[:, 0] = 1.0
    forward = quat_apply(robot.data.root_quat_w, axis)[:, :2]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    forward_x, forward_y = forward.unbind(-1)
    return torch.stack(
        (
            forward_x * vector[:, 0] + forward_y * vector[:, 1],
            -forward_y * vector[:, 0] + forward_x * vector[:, 1],
            vector[:, 2],
        ),
        -1,
    )


def actor_raw(env, asset_cfg=None, side=0):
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
    axis[:, 0] = 1.0
    forward = quat_apply(robot.data.root_quat_w, axis)[:, :2]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sign = 1 if side == 0 else -1
    position = torch.cat((root[:, :2] * sign, root[:, 2:]), -1)
    stand = torch.cat((packet[:, :2], root[:, 2:]), -1)
    sweet_position = robot.data.body_pos_w[:, env.sweet_id] - robot.data.root_pos_w
    sweet_velocity = robot.data.body_lin_vel_w[:, env.sweet_id] - robot.data.root_lin_vel_w
    normal = quat_apply(robot.data.body_quat_w[:, env.sweet_id], axis)
    command = torch.cat(
        (
            heading_vector(robot, stand - root)[:, :2],
            heading_vector(robot, preview - root),
            (packet[:, 5] - env.clock)[:, None],
            heading_vector(robot, packet[:, 6:9]),
            packet[:, 9:],
        ),
        -1,
    )
    return torch.cat(
        (
            forward * sign,
            position,
            quat_apply_inverse(robot.data.root_quat_w, ball - root),
            quat_apply_inverse(robot.data.root_quat_w, velocity - robot.data.root_lin_vel_w),
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.projected_gravity_b,
            *(env.q_history[index] for index in (0, 1, 5)),
            robot.data.joint_vel,
            *(env.a_history[index] for index in (0, 1, 5)),
            torch.stack((~env.hit_seen, ~env.hit_seen), -1).float(),
            heading_vector(robot, sweet_position),
            heading_vector(robot, sweet_velocity),
            heading_vector(robot, normal),
            command,
        ),
        -1,
    )


def fallen(env):
    if not getattr(env, "_ground_ready", False):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    root_z = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (root_z < 0.45) | (env.robot.data.projected_gravity_b[:, 2] > -0.70710678)


def reset_standing(env, env_ids):
    if getattr(env.cfg, "pipeline_replay", False) or getattr(env.cfg, "pipeline_adaptive_curriculum", False):
        sampled = env.sampled_lesson[env_ids].detach().cpu().tolist()
        pose = torch.tensor([LESSONS[index].pose for index in sampled], device=env.device)
        yaw = torch.tensor([LESSONS[index].yaw for index in sampled], device=env.device)
        reset_body(env, env_ids, pose_scale=pose, yaw_range=yaw)
    else:
        reset_body(env, env_ids)
    robot = env.scene["robot_0"]
    state = robot.data.root_state_w[env_ids].clone()
    p, _ = points(len(env_ids), env.device, getattr(env.cfg, "evaluation", False))
    if env.cfg.contact_warmup:
        p[:] = torch.tensor((-3.5, 0.0), device=env.device)
    state[:, :2] = p + env.scene.env_origins[env_ids, :2]
    robot.write_root_state_to_sim(state, env_ids=env_ids)


def actor_observation(env, asset_cfg=None, side=0):
    provider = getattr(env, "pipeline_provider", None)
    if provider is not None:
        return provider.actor_observation(env, asset_cfg, side)
    if not hasattr(env, "pipeline_spec"):
        raise RuntimeError("v4策略需要pipeline_provider；禁止无上层指令时静默输出全零观测")
    if not getattr(env, "_pipeline_ready", False):
        return torch.zeros(env.num_envs, 206, device=env.device)
    if side != 0:
        raise RuntimeError("比赛侧1必须通过pipeline_provider执行180度规范坐标转换")
    share = getattr(env, "_pipeline_observation_scope", False) and asset_cfg is None
    if share and env._pipeline_actor_cache is not None:
        return env._pipeline_actor_cache
    raw = actor_raw(env, asset_cfg, 0)
    no_ball = ~env.require_hit | env.holding
    for start, end in ((5, 11), (181, 183), (194, 197), (198, 202)):
        raw[:, start:end] = torch.where(no_ball[:, None], 0.0, raw[:, start:end])
    raw[:, 197] = torch.where(env.holding, 0.0, raw[:, 197]).clamp(-20, 120)
    if not hasattr(env, "_pipeline_observation_affine"):
        env._pipeline_observation_affine = observation_affine(env.device)
    scale, bias = env._pipeline_observation_affine
    # 包年龄只属于活动指令；保持不透露年龄和截断长度。
    age = torch.where(env.holding, 0.0, env.clock - env.frontend.packet_time).clamp(0, 1)
    extra = torch.stack(
        (env.holding.float(), (env.serve & ~env.holding).float(), age, (env.frontend.task_id >= 0).float()), -1
    )
    result = torch.cat((raw * scale + bias, extra), -1)
    if share:
        env._pipeline_actor_cache = result
    return result


def compute_observations(env, update_history=True):
    """只在本次manager.compute内复用；末观测bootstrap与reset后计算绝不共用。"""
    env._pipeline_observation_scope = True
    env._pipeline_actor_cache = None
    try:
        return env.observation_manager.compute(update_history=update_history)
    finally:
        env._pipeline_observation_scope = False
        env._pipeline_actor_cache = None


def critic_observation(env):
    a = actor_observation(env)
    if not getattr(env, "_pipeline_ready", False):
        return torch.cat((a, torch.zeros(env.num_envs, 32, device=env.device)), -1)
    root = env.robot.data.root_pos_w - env.scene.env_origins
    feet = (env.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1) > 3).float()
    target = torch.cat(
        (
            (env.stand_target - root[:, :2]) / 8.5,
            (env.strike_target - root) / 8.5,
            env.target_delta_v / 20,
            torch.where(env.holding, 0.0, env.deadline - env.clock)[:, None] / 120,
        ),
        -1,
    )
    state = torch.stack(
        (
            root[:, 2] / 2,
            env.released.float(),
            env.hit_seen.float(),
            env.stable_time.clamp(0, 0.3) / 0.3,
            env.contact_count.clamp(0, 2) / 2,
            env.hold_good_steps / env.hold_total_steps.clamp_min(1),
            env.ready_seen.float(),
            env.command_scored.float(),
            env.serve.float(),
            env.rule_resolved.float(),
            env.legal_return.float(),
            env.initial_distance / 8.5,
            env.budget_category / 2,
            env.angle_error / 180,
            env.magnitude_error.clamp(0, 2) / 2,
            env.time_error.clamp(0, 2) / 2,
            env.hit_position_error.clamp(0, 2) / 2,
            env.packet_noise[:, 0] / 0.05,
            env.packet_noise[:, 1] / 0.04,
            env.packet_noise[:, 2] / 0.1,
            env.double_fault.float(),
        ),
        -1,
    )
    extra = torch.cat((target, feet, state), -1).clamp(-2, 2)
    if extra.shape[-1] != 32:
        raise RuntimeError(f"Critic字段维数{extra.shape}")
    return torch.cat((a, extra), -1)


def timeout(env):
    return (env.clock >= env.window_end - 1e-6) | (env.episode_length_buf >= env.max_episode_length)
