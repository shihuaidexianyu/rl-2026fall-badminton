"""站立重置、206 维 actor 观测、238 维 critic 观测和终止判定。"""

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

# 原始 202 维观测里与球相关、没有击球任务时清零的列区间
BALL_COLUMNS = ((5, 11), (181, 183), (194, 197), (198, 202))


def foot_support(env):
    """只把脚与地面的过滤接触力视作支撑，不计脚和身体/网的碰撞。"""
    return env.feet_sensor.data.force_matrix_w.norm(dim=-1).amax(dim=-1) > 3


def heading_vector(robot, vector):
    """把世界系向量转到机器人朝向系（只绕 z 轴旋转，z 分量不变）。"""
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


def raw_actor_observation(env):
    """202 维原始物理量；列布局见 commands.observation_affine。"""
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
            forward,
            root,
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


def actor_observation(env):
    """206 维：固定尺度后的 202 维原始量，加保持标志、发球标志、包年龄和是否收到过指令。"""
    raw = raw_actor_observation(env)
    no_ball = ~env.require_hit | env.holding
    for start, end in BALL_COLUMNS:
        raw[:, start:end] = torch.where(no_ball[:, None], 0.0, raw[:, start:end])
    raw[:, 197] = torch.where(env.holding, 0.0, raw[:, 197]).clamp(-20, 120)
    scale, bias = env.observation_affine
    age = torch.where(env.holding, 0.0, env.clock - env.frontend.packet_time).clamp(0, 1)
    extra = torch.stack(
        (env.holding.float(), (env.serve & ~env.holding).float(), age, (env.frontend.task_id >= 0).float()), -1
    )
    if env.cfg.gait_clock:
        # 步态时钟（Booster Gym）：不需要移动时置 0
        angle = 2 * torch.pi * env.gait_phase
        clock = torch.stack((angle.cos(), angle.sin()), -1) * env.gait_active[:, None]
        extra = torch.cat((extra, clock), -1)
    return torch.cat((raw * scale + bias, extra), -1)


def critic_observation(env):
    """238 维：actor 观测加 32 维特权信息（真实目标、脚接触、任务内部状态）。"""
    root = env.robot.data.root_pos_w - env.scene.env_origins
    feet = foot_support(env).float()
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
    privileged = torch.cat((target, feet, state), -1).clamp(-2, 2)
    return torch.cat((actor_observation(env), privileged), -1)


def fallen(env):
    root_z = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (root_z < 0.45) | (env.robot.data.projected_gravity_b[:, 2] > -0.70710678)


def timeout(env):
    return ((env.clock >= env.window_end - env.physics_dt * 0.1)
            | (env.episode_length_buf >= env.max_episode_length))
