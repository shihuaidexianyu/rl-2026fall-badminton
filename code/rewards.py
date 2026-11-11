"""任务反馈、命令成功判定与正则惩罚；管理器权重在 config.py。"""

import math

import torch

from .metrics import (
    command_performance_score,
    contact_performance_score,
    movement_performance_score,
    strict_episode_success,
)
from .observations import fallen


def contact_approach_reward(distance, previous_distance, step_dt):
    """Reward approach before the shot and retain a broad proximity signal."""
    return 4 * (previous_distance - distance) + 2 * step_dt / (1 + (distance / 0.4).square())


def completed_single_contact(hit_seen, contact_count, contact_open):
    """严格击球只承认已经结束的一次接触，持续贴球不算完成。"""
    return hit_seen & (contact_count == 1) & ~contact_open


def command_settlement_reward(command_ok, scored, recovery_command):
    """恢复命令只提供移动/稳定反馈，不施加不可避免的命令失败惩罚。"""
    return 8 * command_ok - 4 * (scored & ~command_ok & ~recovery_command)


def update_task(env):
    """每个控制步结算一次任务反馈，同时更新命令与保持统计。"""
    root = env.robot.data.root_pos_w - env.scene.env_origins
    distance = (root[:, :2] - env.stand_target).norm(dim=-1)
    speed = env.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
    angular = env.robot.data.root_ang_vel_w.norm(dim=-1)
    tilt = torch.acos((-env.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
    feet = env.feet_sensor.data.net_forces_w.norm(dim=-1).amax(-1) > 3
    racket = env.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 3
    stable = (distance <= 0.2) & (speed <= 0.25) & (angular <= 0.5) & (tilt <= math.pi / 12) & feet & ~racket
    env.stable_time.copy_(torch.where(stable, env.stable_time + env.step_dt, 0.0))
    moving = ~env.command_scored
    before = env.clock <= env.deadline + 1e-6
    ready = moving & before & (env.stable_time >= 0.3 - 1e-6) & ~env.ready_seen
    env.ready_seen |= ready
    env.holding |= ready & ~env.require_hit
    env.holding |= env.hit_seen & ~env.contact_open & (env.clock >= env.hit_time + 0.12)
    quality = (
        torch.exp(
            -(distance / 0.2).square()
            - (speed / 0.25).square()
            - (angular / 0.5).square()
            - ((tilt - math.pi / 36).clamp_min(0) / (math.pi / 18)).square()
        )
        * feet
        * ~racket
    )
    potential = 1 - (distance / env.initial_distance.clamp_min(0.5)).clamp(0, 1)
    reward = 2 * (potential - env.previous_potential) * moving * before
    env.previous_potential.copy_(potential)
    reward += env.step_dt * hold_rate(quality, stable, angular, racket) * env.holding * (~moving | ~before)
    reward += env.step_dt / 0.6 * quality * moving * before * (env.clock >= env.deadline - 0.6)
    reward += 2 * ready
    fraction = ((env.clock - env.command_issue) / (env.command_budget - 0.3).clamp_min(0.1)).clamp(0, 1)
    reward -= 0.25 * env.step_dt * (potential - fraction).abs() * moving * before * (env.initial_distance > 0.2)
    sweet = env.robot.data.body_pos_w[:, env.sweet_id] - env.scene.env_origins
    racket_distance = (sweet - env.strike_target).norm(dim=-1)
    tracking = moving & env.require_hit & ~env.hit_seen & before
    env.best_racket_distance.copy_(
        torch.where(tracking, torch.minimum(env.best_racket_distance, racket_distance), env.best_racket_distance)
    )
    close = torch.exp(-(racket_distance / 0.2).square())
    if env.cfg.contact_warmup:
        approach = contact_approach_reward(racket_distance, env.previous_racket_distance, env.step_dt)
        reward += approach * moving * before * env.require_hit * ~env.hit_seen
    else:
        reward += 2 * env.step_dt * close * env.require_hit * ~env.hit_seen * ((env.clock - env.deadline).abs() < 0.45)
    env.previous_racket_distance.copy_(racket_distance)
    reward += 4 * env.hit_event
    impulse = env.measured_impulse
    goal = env.target_delta_v * env.cfg.shuttle_mass
    cosine = (impulse * goal).sum(-1) / (impulse.norm(dim=-1) * goal.norm(dim=-1)).clamp_min(1e-9)
    env.angle_error.copy_(torch.rad2deg(torch.acos(cosine.clamp(-1, 1))))
    env.magnitude_error.copy_((impulse.norm(dim=-1) - goal.norm(dim=-1)).abs() / goal.norm(dim=-1).clamp_min(1e-8))
    env.time_error.copy_(torch.where(env.hit_seen, (env.hit_time - env.deadline).abs(), 2.0))
    direction_required = env.lesson_table.direction_required[env.lesson]
    magnitude_required = env.lesson_table.magnitude_required[env.lesson]
    legal_required = env.lesson_table.legal_required[env.lesson]
    score = torch.exp(-(env.time_error / 0.08).square())
    score *= torch.where(direction_required, torch.exp(-(env.angle_error / 10).square()), 1.0)
    score *= torch.where(magnitude_required, torch.exp(-(env.magnitude_error / 0.2).square()), 1.0)
    reward += 8 * score * env.contact_end_event
    fault = env.double_fault | env.serve_fault | env.net_fault | env.out_fault
    due = moving & (env.clock >= env.deadline - 1e-6) & ~env.deadline_scored
    env.deadline_ready[due] = env.stable_time[due] >= 0.3 - 1e-6
    env.deadline_scored |= due
    tail = torch.where(env.require_hit, env.hit_tail, 0.3)
    scored = moving & (env.clock >= env.deadline + tail - 1e-6)
    fell = fallen(env)
    hit_ok = (
        completed_single_contact(env.hit_seen, env.contact_count, env.contact_open)
        & env.grounded_hit
        & env.hit_ready
        & (env.time_error <= 0.08)
        & (env.hit_position_error <= 0.15)
        & ~env.double_fault
        & ~env.serve_fault
    )
    hit_ok &= ~direction_required | (env.angle_error <= 10)
    hit_ok &= ~magnitude_required | (env.magnitude_error <= 0.2)
    hit_ok &= ~legal_required | (env.legal_return & ~fault)
    hit_commands = scored & env.require_hit
    single_contact = hit_commands & env.hit_seen & (env.contact_count == 1)
    env.ready_commands += (scored & env.ready_seen & ~env.recovery_command).long()
    env.single_contact_commands += single_contact.long()
    env.timely_hit_commands += (single_contact & (env.time_error <= 0.08)).long()
    env.positioned_hit_commands += (single_contact & (env.hit_position_error <= 0.15)).long()
    env.direction_hit_commands += (single_contact & direction_required & (env.angle_error <= 10)).long()
    env.magnitude_hit_commands += (single_contact & magnitude_required & (env.magnitude_error <= 0.2)).long()
    env.legal_return_commands += (single_contact & legal_required & env.legal_return & ~fault).long()
    command_ok = (
        torch.where(env.require_hit, hit_ok & env.ready_seen, env.deadline_ready)
        & (env.stable_time >= 0.3 - 1e-6)
        & ~fell
    )
    command_ok &= scored & ~env.recovery_command
    env.successful_commands += command_ok.long()
    settled = scored.nonzero().flatten()
    ordinal = env.issued_commands[settled] - 1
    env.successful_command_slots[settled, ordinal] += command_ok[settled].long()
    env.successful_hit_command_slots[settled, ordinal] += (command_ok & env.require_hit)[settled].long()
    if env.sampler is not None:
        movement_quality = movement_performance_score(distance, env.initial_distance, quality)
        env.command_movement_quality.copy_(torch.where(moving & before, movement_quality, env.command_movement_quality))
        hit_window = moving & env.require_hit & ((env.clock - env.deadline).abs() < 0.45)
        env.command_racket_quality.copy_(
            torch.where(hit_window, torch.maximum(env.command_racket_quality, close), env.command_racket_quality)
        )
        valid_contact = (
            completed_single_contact(env.hit_seen, env.contact_count, env.contact_open) & env.grounded_hit & ~fault
        )
        contact_quality = contact_performance_score(
            valid_contact,
            env.time_error,
            env.hit_position_error,
            env.angle_error,
            env.magnitude_error,
            env.legal_return,
            direction_required,
            magnitude_required,
            legal_required,
        )
        command_quality = command_performance_score(
            env.command_movement_quality, env.command_racket_quality, contact_quality, env.require_hit, command_ok
        )
        env.command_curriculum_quality.copy_(torch.where(moving, command_quality, env.command_curriculum_quality))
        env.curriculum_quality_sum += env.command_curriculum_quality * (scored & ~env.recovery_command).float()
    reward += command_settlement_reward(command_ok, scored, env.recovery_command)
    reward -= 4 * fault * scored
    reward += 4 * env.legal_return * scored
    env.command_scored |= scored
    env.holding |= scored
    env.hold_good_steps += (stable & env.holding).float()
    env.hold_total_steps += env.holding.float()
    reward -= 40 * fell
    env.step_task_reward.copy_(reward)
    hold_quality = env.hold_good_steps / env.hold_total_steps.clamp_min(1)
    success = strict_episode_success(
        hold_quality, env.successful_commands, env.planned_commands, env.recovery_commands, fell
    )
    return success, fell


def hold_rate(quality, stable, angular, racket):
    """每秒保持反馈，不随 episode 窗口长度改变。"""
    return quality + stable.float() - 0.5 * (1 - torch.exp(-(angular / 0.5).square())) - 0.5 * racket.float()


def task_reward(env):
    return env.step_task_reward / env.step_dt


def normalized_power(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    torque = robot.data.applied_torque[:, asset_cfg.joint_ids]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    scale = robot.data.joint_effort_limits[:, asset_cfg.joint_ids] * robot.data.joint_vel_limits[:, asset_cfg.joint_ids]
    scale = torch.where(torch.isfinite(scale) & (scale > 1e-3), scale, torch.full_like(scale, 1e3))
    return ((torque * velocity).abs() / scale).sum(dim=1)


def racket_ground_support_penalty(env, sensor_cfg, force_threshold=3.0, force_scale=10.0, max_penalty=1.0):
    sensor = env.scene.sensors[sensor_cfg.name]
    force_history = sensor.data.force_matrix_w_history[:, :, sensor_cfg.body_ids]
    force_history = torch.linalg.norm(force_history, dim=-1).amax(dim=-1)
    sustained_contact = torch.all(force_history > max(force_threshold, 0.0), dim=1).any(dim=-1)
    current_force = force_history[:, 0].amax(dim=-1)
    penalty = torch.clamp(current_force / max(force_scale, 1e-6), min=0.0, max=max_penalty)
    return sustained_contact.float() * penalty
