"""任务反馈、命令成功判定与正则惩罚；管理器权重在 config.py。"""

import math

import torch
from isaaclab.utils.math import quat_apply

from .metrics import (
    command_performance_score,
    contact_performance_score,
    movement_performance_score,
    strict_episode_success,
)
from .observations import fallen, foot_support

# 移动命令里“朝目标靠近”的势能奖励系数：走完全程（初始距离 ≥0.5 m 时）共得这么多。
# 原来是 2，S1a 上策略学成原地不动（走到位只多拿约 17，迈步摔倒要亏约 65），2026-11-12 提到 6。
MOVE_POTENTIAL_WEIGHT = 6.0


def clip_living_reward(total, fall_penalty, fell):
    """只把“活着时”的每步总奖励截到不小于 0，摔倒扣分在截断之后照扣。

    同 legged_gym / Booster Gym 的 only_positive_rewards：早期策略活着每步净负时，
    截断后摔倒不再比活着划算，避免学成“尽快摔倒”。
    """
    penalty = fall_penalty * fell.float()
    return (total + penalty).clamp_min(0) - penalty


def contact_approach_reward(distance, previous_distance, step_dt):
    """Reward approach before the shot and retain a broad proximity signal."""
    return 4 * (previous_distance - distance) + 2 * step_dt / (1 + (distance / 0.4).square())


def racket_swing_quality(sweet_position, sweet_velocity, normal, ball_position, incoming, target_delta_v):
    """触球前的宽范围挥拍反馈；有效恢复系数取定点碰撞实测值 0.75。"""
    goal_norm = target_delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    goal = target_delta_v / goal_norm
    offset = ball_position - sweet_position
    face = torch.where((offset * normal).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0)
    active_normal = normal * face
    alignment = (active_normal * goal).sum(dim=-1)
    # 轻球正碰近似：Δv = (1 + e) × (u − v_in) 在有效法向上的分量。
    desired_speed = (incoming * goal).sum(dim=-1, keepdim=True) + goal_norm / 1.75
    velocity_score = torch.exp(-(((sweet_velocity - desired_speed * goal) / 2.0).square().mean(dim=-1)))
    normal_score = torch.exp(-((1.0 - alignment) / 0.75).square())
    position_score = torch.exp(-(offset.norm(dim=-1) / 0.2).square())
    return (position_score + normal_score + velocity_score) / 3.0


def completed_single_contact(hit_seen, contact_count, contact_open):
    """持续贴球不算一次已经完成的击球。"""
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
    support = foot_support(env)
    feet = support.any(dim=-1)
    racket = env.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1) > 3
    upright = env.robot.data.projected_gravity_b[:, 2] <= -math.cos(math.pi / 12)
    stable = ((distance <= 0.2 + 1e-6) & (speed <= 0.25 + 1e-6)
              & (angular <= 0.5 + 1e-6) & upright & feet & ~racket)
    env.stable_time.copy_(torch.where(stable, env.stable_time + env.step_dt, 0.0))
    moving = ~env.command_scored
    clock_eps = env.physics_dt * 0.1  # covers float32 clock cancellation through the 300 s horizon
    before = env.clock <= env.deadline + clock_eps
    ready = moving & before & (env.stable_time >= 0.3 - 1e-6) & ~env.ready_seen
    env.ready_seen |= ready
    env.holding |= ready & ~env.require_hit
    env.holding |= env.hit_seen & ~env.contact_open & (env.clock >= env.hit_time + 0.12 - clock_eps)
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
    reward = MOVE_POTENTIAL_WEIGHT * (potential - env.previous_potential) * moving * before
    env.previous_potential.copy_(potential)
    # 需要移动时奖励真正的迈步：每次落脚按这只脚腾空了多久计，去掉 0.05 s 抖动、最多算 0.3 s；
    # 只在离站位 >0.2 m 且截止前生效，每条命令封顶，原地踏步刷不了多少
    landed = support & (env.foot_air_time > 0)
    air = (env.foot_air_time * env.step_dt - 0.05).clamp(0, 0.30)
    need_move = moving & before & (distance > 0.2 + 1e-6)
    step = env.cfg.step_reward_weight * (landed * air).sum(dim=-1) * need_move
    step = torch.minimum(step, (env.cfg.step_reward_cap - env.step_reward_paid).clamp_min(0))
    env.step_reward_paid += step
    reward += step
    env.foot_air_time.copy_(torch.where(support, 0.0, env.foot_air_time + 1))
    env.foot_contact_time.copy_(torch.where(support, env.foot_contact_time + 1, 0.0))
    # 以下三项都只在需要移动（离站位 >0.2 m、截止前）时生效，默认权重为 0
    # 方向探索（Rudin et al. 2022 的 r_bias）：基座水平速度与目标方向夹角的余弦，与速度大小无关
    to_target = env.stand_target - root[:, :2]
    cosine = (env.robot.data.root_lin_vel_w[:, :2] * to_target).sum(-1) / (speed * distance).clamp_min(1e-6)
    moving_fast = speed > 0.05
    reward += env.step_dt * env.cfg.direction_reward_weight * cosine * moving_fast * need_move
    # 停滞惩罚：需要移动却几乎不动
    reward -= env.step_dt * env.cfg.stall_penalty * ~moving_fast * need_move
    # 速度跟踪（legged_gym tracking_lin_vel 的站位版）：参考速度指向站位，大小 velocity_tracking_speed，
    # 近端按可配置的线性减速曲线收速。默认 2×(distance−0.1) 会把 0.25 m 目标压到 0.3 m/s；
    # 短距离提速实验只改这条曲线，长距离上限和严格停稳判定不变。倾身漂移拿不到高额奖励。
    reference_speed = (env.cfg.velocity_tracking_gain * (distance - env.cfg.velocity_tracking_deadband)).clamp(
        0, env.cfg.velocity_tracking_speed
    )
    reference = to_target / distance.clamp_min(1e-6)[:, None] * reference_speed[:, None]
    error = (env.robot.data.root_lin_vel_w[:, :2] - reference).square().sum(-1)
    tracking_reward = torch.exp(-error / env.cfg.velocity_tracking_sigma)
    reward += env.step_dt * env.cfg.velocity_tracking_weight * tracking_reward * need_move
    # 单脚支撑（Isaac Lab feet_air_time_positive_biped）：只有一只脚着地时，按两脚当前状态时长的较小者逐步给分，最多 0.4 s
    mode_time = torch.where(support, env.foot_contact_time, env.foot_air_time) * env.step_dt
    single = support.sum(dim=-1) == 1
    stance = torch.where(single[:, None], mode_time, 0.0).amin(dim=-1).clamp(max=0.4)
    reward += env.step_dt * env.cfg.single_stance_weight * stance * need_move
    # 步态时钟：需要移动时推进相位，在各自的摆动窗口内离地给分；到位或截止后时钟停、观测置 0
    env.gait_active.copy_(need_move & (env.gait_frequency > 0))
    env.gait_phase.copy_(torch.fmod(env.gait_phase + env.step_dt * env.gait_frequency * env.gait_active, 1.0))
    half = 0.5 * env.cfg.gait_swing_period
    left_swing = ((env.gait_phase - 0.25).abs() < half) & ~support[:, 0]
    right_swing = ((env.gait_phase - 0.75).abs() < half) & ~support[:, 1]
    reward += env.step_dt * env.cfg.gait_swing_weight * (left_swing.float() + right_swing.float()) * env.gait_active
    # 到位后停步：截止前已进站位容差，双脚都着地且身体基本不动时每秒给分。
    # 与上面只在需要移动时奖励迈步的各项相反，专治到点后原地踏步
    settle = moving & before & (distance <= 0.2 + 1e-6) & support.all(dim=-1)
    reward += env.step_dt * env.cfg.settle_weight * torch.exp(-(speed / 0.25).square()) * settle
    # Shot outcomes share the same stability feedback window: the latest valid
    # contact (+80 ms) plus 120 ms recovery. A failed/illegal early touch must not
    # unlock seconds of extra hold reward compared with a clean miss.
    hold_feedback = torch.where(env.require_hit, env.clock >= env.deadline + 0.2 - clock_eps, env.holding)
    reward += env.step_dt * hold_rate(quality, stable, angular, racket) * hold_feedback
    reward += env.step_dt / 0.6 * quality * moving * before * (env.clock >= env.deadline - 0.6 - clock_eps)
    reward += 2 * ready
    # 到位奖励不能只区分“截止前到了没有”：同样的成功命令，越早停稳得分越高。
    # 本来就在容差内的命令不给，避免白拿全额加速奖励；正奖励也不受 only_positive_rewards 截断影响。
    time_left = ((env.deadline - env.clock) / env.command_budget.clamp_min(0.1)).clamp(0, 1)
    reward += env.cfg.early_arrival_weight * ready * time_left * (env.initial_distance > 0.2)
    fraction = ((env.clock - env.command_issue) / (env.command_budget - 0.3).clamp_min(0.1)).clamp(0, 1)
    reward -= 0.25 * env.step_dt * (potential - fraction).abs() * moving * before * (env.initial_distance > 0.2)
    sweet = env.robot.data.body_pos_w[:, env.sweet_id] - env.scene.env_origins
    racket_distance = (sweet - env.strike_target).norm(dim=-1)
    tracking = moving & env.require_hit & ~env.hit_seen & before
    env.best_racket_distance.copy_(
        torch.where(tracking, torch.minimum(env.best_racket_distance, racket_distance), env.best_racket_distance)
    )
    close = torch.exp(-(racket_distance / 0.2).square())
    # 所有击球课都在准备期得到宽范围的距离反馈，避免离目标稍远就没有学习信号。
    approach = contact_approach_reward(racket_distance, env.previous_racket_distance, env.step_dt)
    reward += approach * moving * before * env.require_hit * ~env.hit_seen
    env.previous_racket_distance.copy_(racket_distance)
    if env.cfg.swing_reward_weight:
        normal = quat_apply(
            env.robot.data.body_quat_w[:, env.sweet_id],
            torch.tensor((1.0, 0.0, 0.0), device=env.device).expand(env.num_envs, -1),
        )
        swing = racket_swing_quality(
            sweet,
            env.robot.data.body_lin_vel_w[:, env.sweet_id],
            normal,
            env.ball.data.root_pos_w - env.scene.env_origins,
            env.incoming_at_hit,
            env.target_delta_v,
        )
        swing_window = (
            env.require_hit & env.released & ~env.hit_seen
            & (env.clock >= env.deadline - 0.45 - clock_eps)
            & (env.clock <= env.deadline + 0.08 + clock_eps)
        )
        reward += env.cfg.swing_reward_weight * env.step_dt * swing * swing_window
    impulse = env.measured_impulse
    goal = env.target_delta_v * env.cfg.shuttle_mass
    cosine = (impulse * goal).sum(-1) / (impulse.norm(dim=-1) * goal.norm(dim=-1)).clamp_min(1e-9)
    env.angle_error.copy_(torch.rad2deg(torch.acos(cosine.clamp(-1, 1))))
    env.magnitude_error.copy_((impulse.norm(dim=-1) - goal.norm(dim=-1)).abs() / goal.norm(dim=-1).clamp_min(1e-8))
    # Both instants lie on the physics clock. Subtract on that grid so float32
    # cancellation in a long episode cannot turn exactly 80 ms into a failure.
    hit_ticks = torch.round((env.hit_time - env.deadline) / env.physics_dt)
    env.time_error.copy_(torch.where(env.hit_seen, hit_ticks.abs() * env.physics_dt, 2.0))
    # Numerical roundoff guards, far below the simulator's spatial/time resolution.
    time_ok = env.time_error <= 0.08 + 1e-6
    position_ok = env.hit_position_error <= 0.15 + 1e-6
    direction_ok = env.angle_error <= 10 + 1e-4
    magnitude_ok = env.magnitude_error <= 0.2 + 1e-6
    direction_required = env.lesson_table.direction_required[env.lesson]
    magnitude_required = env.lesson_table.magnitude_required[env.lesson]
    legal_required = env.lesson_table.legal_required[env.lesson]
    direction_width = torch.where(
        direction_required & env.cfg.official_serve, 90.0, 10.0
    )
    magnitude_width = torch.where(
        magnitude_required & env.cfg.official_serve, 2.0, 0.2
    )
    # 官方合法开球从“接触很好但方向/大小完全错误”的 O1 出发。10° 与 0.2 的窄核相乘会
    # 在大误差区数值下溢成 0，O2 因而没有连续 Δv 改进信号；先用宽核提供梯度，严格阈值不变。
    score = torch.exp(-(env.time_error / 0.08).square())
    score *= torch.where(
        direction_required,
        torch.exp(-(env.angle_error / direction_width).square()),
        0.5 + 0.5 * torch.exp(-(env.angle_error / 30).square()),
    )
    score *= torch.where(
        magnitude_required,
        torch.exp(-(env.magnitude_error / magnitude_width).square()),
        0.5 + 0.5 * torch.exp(-(env.magnitude_error / 0.5).square()),
    )
    fault = env.double_fault | env.serve_fault | env.net_fault | env.out_fault
    fell = fallen(env)
    physical_hit = (
        env.hit_seen & (env.contact_count == 1) & env.grounded_hit & env.hit_ready
        & time_ok & position_ok & ~fault & ~fell
    )
    prepared_hit = physical_hit & env.ready_seen
    # 官方固定开球从 t=0 就开始挥拍，0.516 s 内还要先凑够 0.3 s ready 会屏蔽所有接触反馈。
    # 只对 official_serve 的奖励承认实际支撑/站位/姿态合格的接触；严格成功仍要求 ready_seen。
    rewarded_hit = physical_hit & (env.ready_seen | env.cfg.official_serve)
    face_weight = torch.ones_like(env.angle_error)
    if env.cfg.official_serve:
        # O4/O5 全部用碰撞盒侧沿碰球，仍能拿接触和质量奖励。只从奖励中排除偏离拍面中心
        # 5 cm 的接触；prepared_hit 与严格成功仍沿用原 0.15 m 世界位置阈值，不偷改验收口径。
        rewarded_hit &= env.hit_ball_local[:, 1:].norm(dim=-1) <= 0.05 + 1e-6
        # O7 的 60° 硬门槛让甜区与法向奖励同时归零，能力反而退化。改为连续法向权重，
        # 保留锥外梯度；严格方向成功仍是 10°，不把 shaping 权重当成验收条件。
        target_direction = env.target_delta_v / env.target_delta_v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        face = torch.where(env.hit_ball_local[:, :1] >= 0, 1.0, -1.0)
        active_normal = env.hit_racket_normal * face
        alignment = (active_normal * target_direction).sum(dim=-1)
        face_weight = alignment.clamp(0.0, 1.0)
    contact_bonus = 4 * (env.hit_event & rewarded_hit).float() * face_weight
    quality_bonus = 8 * score * env.contact_end_event * rewarded_hit * ~env.contact_open * face_weight
    env.contact_reward_paid += contact_bonus
    env.quality_reward_paid += quality_bonus
    # 后续连击/下网等违例一旦确定就处罚，并收回当前命令的触球反馈，只执行一次。
    new_fault = fault & ~env.fault_rewarded
    contact_bonus -= env.contact_reward_paid * new_fault
    quality_bonus -= env.quality_reward_paid * new_fault
    env.fault_rewarded |= new_fault
    new_legal = env.legal_return & ~fault & ~env.legal_rewarded
    rule_bonus = 4 * new_legal.float() - 4 * new_fault.float()
    env.legal_rewarded |= new_legal
    due = moving & (env.clock >= env.deadline - clock_eps) & ~env.deadline_scored
    env.deadline_ready[due] = env.stable_time[due] >= 0.3 - 1e-6
    env.deadline_scored |= due
    tail = torch.where(env.require_hit, env.hit_tail, 0.3)
    full_tail = env.clock >= env.deadline + tail - clock_eps
    # 击球结果已经确定（球落地或违例）、接触已结束且重新稳定 0.3 s 时提前结算，不再空等完整尾巴。
    # 成功条件不变；只把后面的保持和下一条命令（或 window_end）整体提前同样的时间。
    early = (
        env.require_hit & env.rule_resolved & ~env.contact_open
        & (env.clock >= env.deadline + 0.6 - clock_eps) & (env.stable_time >= 0.3 - 1e-6)
    )
    scored = moving & (full_tail | early)
    advance = torch.where(scored & ~full_tail, env.deadline + tail - env.clock, torch.zeros_like(env.clock))
    env.next_command_time -= advance
    env.window_end -= advance
    hit_ok = (
        completed_single_contact(env.hit_seen, env.contact_count, env.contact_open)
        & prepared_hit
    )
    hit_ok &= ~direction_required | direction_ok
    hit_ok &= ~magnitude_required | magnitude_ok
    hit_ok &= ~legal_required | (env.legal_return & ~fault)
    hit_commands = scored & env.require_hit
    single_contact = hit_commands & env.hit_seen & (env.contact_count == 1)
    env.ready_commands += (scored & env.ready_seen & ~env.recovery_command).long()
    env.single_contact_commands += single_contact.long()
    env.timely_hit_commands += (single_contact & time_ok).long()
    env.positioned_hit_commands += (single_contact & position_ok).long()
    env.direction_hit_commands += (single_contact & direction_required & direction_ok).long()
    env.magnitude_hit_commands += (single_contact & magnitude_required & magnitude_ok).long()
    env.legal_return_commands += (single_contact & legal_required & env.legal_return & ~fault).long()
    command_ok = (
        torch.where(env.require_hit, hit_ok & env.ready_seen, env.deadline_ready)
        & (env.stable_time >= 0.3 - 1e-6)
        & ~fell
    )
    command_ok &= scored & ~env.recovery_command
    env.successful_commands += command_ok.long()
    if env.cfg.moving_stop:
        env.moving_stop_successes += (command_ok & env.stop_command).long()
    env.successful_hit_commands += (command_ok & env.require_hit).long()
    # 分命令序号的成功计数；episode 日志里的击球成功率和连续多拍成功都由它汇总
    done = command_ok.nonzero().flatten()
    ordinal = env.issued_commands[done] - 1
    env.successful_command_slots[done, ordinal] += 1
    env.successful_hit_command_slots[done, ordinal] += env.require_hit[done].long()
    settled_hit = scored & env.require_hit
    env.failed_preparation_commands += (settled_hit & env.hit_seen & ~env.hit_ready).long()
    env.failed_support_commands += (settled_hit & env.hit_seen & ~env.grounded_hit).long()
    env.failed_recovery_commands += (settled_hit & (env.stable_time < 0.3 - 1e-6)).long()
    env.fault_commands += (settled_hit & fault).long()
    if env.sampler is not None:
        movement_quality = movement_performance_score(distance, env.initial_distance, quality)
        env.command_movement_quality.copy_(torch.where(moving & before, movement_quality, env.command_movement_quality))
        hit_window = moving & env.require_hit & ((env.clock - env.deadline).abs() < 0.45)
        env.command_racket_quality.copy_(
            torch.where(hit_window, torch.maximum(env.command_racket_quality, close), env.command_racket_quality)
        )
        valid_contact = completed_single_contact(env.hit_seen, env.contact_count, env.contact_open) & prepared_hit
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
    settlement = command_settlement_reward(command_ok, scored, env.recovery_command)
    reward += env.step_dt * env.cfg.survival_reward * (~fell).float()
    reward -= env.cfg.fall_penalty * fell
    env.reward_components += torch.stack((contact_bonus, quality_bonus, rule_bonus, settlement, reward), dim=-1)
    reward += contact_bonus + quality_bonus + rule_bonus + settlement
    env.command_scored |= scored
    env.holding |= scored
    # `holding` also suppresses ball observations during the post-hit result
    # tail. Only count the post-settlement hold window in the strict 99% metric.
    metric_hold = env.holding & (env.command_scored | scored)
    env.hold_good_steps += (stable & metric_hold).float()
    env.hold_total_steps += metric_hold.float()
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
