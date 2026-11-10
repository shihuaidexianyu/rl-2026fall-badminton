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

    形式取自 BWB 的步法阶段：0.3 m 以内满分，正手、反手两侧都留有余地。d 是判定用的距离：
    ``arrive_mode = "torso"`` 时是躯干离目标的距离，``"capture"`` 时是捕获点离目标的距离。
    """
    outside = (env.arrive_judge_distance - tolerance).clamp(min=0.0)
    return env.arrive_event.float() * torch.exp(-sharpness * outside) * _event_scale(env)


def arrive_settled_reward(env: ManagerBasedRLEnv, tolerance: float = 0.3, speed_sigma: float = 0.5) -> torch.Tensor:
    """到点结算时人已经站进容差圈、身体也基本停住，再加一笔：击球要求脚下稳。"""
    inside = (env.arrive_distance <= tolerance).float()
    settled = torch.exp(-((env.arrive_speed / speed_sigma) ** 2))
    return env.arrive_event.float() * inside * settled * _event_scale(env)


def hold_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """结算 hold_time 秒后仍在圈内、脚着地、基本停住（环境里的 _resolve_hold 判定），得一次分：把“刹住”写进任务。"""
    return (env.hold_event & env.hold_ok).float() * _event_scale(env)


def ready_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """击球前准备窗口里，这一步准备好（躯干和捕获点在圈内、基本停住、脚着地、站直）就给分，按每秒计。"""
    return env.ready_step.float()


def ready_event_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """击球时刻结算一次：整个准备窗口都准备好，得一次分。"""
    return env.ready_event.float() * _event_scale(env)


def action_second_diff_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """动作的二阶差分平方和 ||a_t - 2a_{t-1} + a_{t-2}||²：几乎不碰正常的移动，专压控制频率级的来回翻转（doc/12 L2）。"""
    a = env.action_manager.action
    a1 = env.action_manager.prev_action
    return torch.sum((a - 2.0 * a1 + env._action_prev2) ** 2, dim=1)


def _waiting(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, speed_threshold: float) -> torch.Tensor:
    """“等球”：离当前目标（来球时是要站的位置，否则是准备位置）不到到位容差，且躯干水平速度低于阈值。"""
    robot: Articulation = env.scene[asset_cfg.name]
    goal = torch.where(_incoming(env).unsqueeze(-1), env.stand_target, env.ready_point)
    near = torch.linalg.norm(_base_xy(env, asset_cfg) - goal, dim=-1) < float(env.cfg.arrive_tolerance)
    slow = torch.linalg.norm(robot.data.root_lin_vel_w[:, :2], dim=-1) < speed_threshold
    return near & slow


def still_joint_vel_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, speed_threshold: float = 0.2) -> torch.Tensor:
    """等球时所选关节速度的 L1 范数。用不平方的范数：平方项在零附近梯度趋零，压不住毫弧度级的颤动。"""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_vel = robot.data.joint_vel[:, asset_cfg.joint_ids].abs().sum(dim=1)
    return joint_vel * _waiting(env, asset_cfg, speed_threshold).float()


def unnecessary_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    speed_threshold: float = 0.2,
    abs_tol: float = 0.0025,
) -> torch.Tensor:
    """等球时的落地事件（每次落地结算一次）：不需要移动时没有理由重踩。躯干在动时不罚，免得惩罚恢复步。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt, abs_tol=abs_tol)[:, sensor_cfg.body_ids]
    waiting = _waiting(env, asset_cfg, speed_threshold).float()
    return first_contact.float().sum(dim=1) * waiting * _event_scale(env)


def ramp_reward_weights(
    env: ManagerBasedRLEnv,
    env_ids,
    terms: dict,
    k0: float = 0.3,
    kd: float = 0.997,
    steps_per_iteration: int = 24,
) -> float:
    """课程项（Hwangbo 2019）：所列奖励项的权重乘系数 k = k0^(kd^轮数)，从 k0 慢慢升到 1，免得一开始惩罚太重学成站着不动。"""
    iteration = int(env.common_step_counter) // int(steps_per_iteration)
    k = float(k0) ** (float(kd) ** iteration)
    for name, weight in terms.items():
        term_cfg = env.reward_manager.get_term_cfg(name)
        term_cfg.weight = float(weight) * k
        env.reward_manager.set_term_cfg(name, term_cfg)
    return k


def progress_reward(env: ManagerBasedRLEnv, reference_speed: float = 1.5) -> torch.Tensor:
    """球在飞来的途中，每一步离要站的位置近了多少，按参考速度归一化到 [-1, 1]（booster-mjlab 的写法）。"""
    rate = env.target_progress / (float(env.step_dt) * reference_speed)
    return _incoming(env).float() * rate.clamp(-1.0, 1.0)


def recover_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sigma: float = 0.5) -> torch.Tensor:
    """这一球结算之后、下一球发出之前，回到准备位置（半场中心）。"""
    distance = torch.linalg.norm(_base_xy(env, asset_cfg) - env.ready_point, dim=-1)
    active = ~_incoming(env)
    if getattr(env.cfg, "recover_after_hold", False):
        # 保持判定结束之前不往回拉，免得把人从目标点拉走
        active = active & ~env.hold_pending
    return active.float() * torch.exp(-distance / sigma)


def face_net_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """面朝球网：朝向向量在 +x 上的分量。持拍手一侧的约定（球落在右前方）以面朝网为前提。"""
    robot: Articulation = env.scene[asset_cfg.name]
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    forward_x = 1.0 - 2.0 * (y * y + z * z)
    return forward_x


def fall_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """摔倒（被终止条件判定，不含超时）时扣一次分。权重取与到位奖励同一量级：摔一跤要抵得上好几球。"""
    return env.termination_manager.terminated.float() * _event_scale(env)


def both_feet_air_penalty(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float = 1.0
) -> torch.Tensor:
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
    clamp_negative: bool = False,
    abs_tol: float | None = None,
) -> torch.Tensor:
    """需要移动时，鼓励迈出完整的步子：每只脚落地那一刻，得 (这一步腾空时长 - threshold)。

    写法同 Isaac Lab 行走任务的 feet_air_time，只是“需要移动”由离目标（或准备位置）的距离判断，
    而不是速度指令。站着不动时不给，免得原地踏步。

    ``clamp_negative``：腾空时长不到 threshold 时记 0 而不是负分（不罚小碎步）。
    ``abs_tol``：判断“刚落地”的容差。Isaac Lab 2.3.2 默认 1e-8，小于浮点计时误差，会漏掉一部分落地
    （isaac-sim/IsaacLab#7283）；取半个物理步长可以避开。不给时沿用默认值，旧任务不受影响。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if abs_tol is None:
        first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    else:
        first_contact = sensor.compute_first_contact(env.step_dt, abs_tol=abs_tol)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    gain = last_air_time - threshold
    if clamp_negative:
        gain = gain.clamp(min=0.0)
    reward = torch.sum(gain * first_contact, dim=1)
    base_xy = _base_xy(env, asset_cfg)
    goal = torch.where(_incoming(env).unsqueeze(-1), env.stand_target, env.ready_point)
    moving = torch.linalg.norm(base_xy - goal, dim=-1) > move_distance
    return reward * moving.float()


def landing_impact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    body_weight: float = 310.0,
    free_ratio: float = 1.5,
    max_ratio: float = 3.0,
    abs_tol: float = 0.0025,
) -> torch.Tensor:
    """落地冲击：脚刚落地的那一步，接触力超过 free_ratio 倍体重的部分（按体重归一化，封顶），每次落地结算一次。

    代替“禁止双脚腾空”：允许跑步的腾空相，只罚砸地。body_weight 为 T1（约 31.6 kg）的重力，单位 N。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt, abs_tol=abs_tol)[:, sensor_cfg.body_ids]
    force = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    excess = (force / body_weight - free_ratio).clamp(min=0.0, max=max_ratio - free_ratio)
    return torch.sum(excess * first_contact, dim=1) * _event_scale(env)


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
    """离本球结算还有几秒；没有来球时为 0（1 维）。打开保持判定时，保持期间给离第二次判定还有几秒。"""
    remaining = (env.cross_time - env.ball_clock).clamp(0.0, max_time)
    out = remaining * _incoming(env).float()
    if float(getattr(env.cfg, "hold_time", 0.0)) > 0.0:
        # 保持期间：离第二次判定还有几秒
        hold_left = (env.hold_deadline - env.ball_clock).clamp(0.0, max_time)
        out = torch.where(env.hold_pending, hold_left, out)
    return out.unsqueeze(-1)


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


# ---------------------------------------------------------------------------
# 里程碑 1 第一批（doc/14 §3、doc/15 G1）：压多余运动的四种做法。
# 阶段一律按来球时间定（外生，策略改变不了），不用机器人自己的速度：
#   准备窗口 = 来球途中、离击球不到 window 秒；回位 = 结算后 recover_time 秒内；等球 = 回位之后、下一球发出之前；
#   移动 = 来球途中、离击球还有 window 秒以上。
# ---------------------------------------------------------------------------


def _time_to_hit(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.cross_time - env.ball_clock


def _phase_prepare(env: ManagerBasedRLEnv, window: float) -> torch.Tensor:
    return _incoming(env) & (_time_to_hit(env) <= window + 1e-6)


def _phase_recover(env: ManagerBasedRLEnv, recover_time: float) -> torch.Tensor:
    return ~_incoming(env) & (env.ball_clock - env.cross_time < recover_time)


def _phase_ready_wait(env: ManagerBasedRLEnv, recover_time: float) -> torch.Tensor:
    return ~_incoming(env) & ~_phase_recover(env, recover_time)


def phase_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    window: float = 0.25,
    recover_time: float = 0.5,
    abs_tol: float = 0.0025,
) -> torch.Tensor:
    """M1-a：准备窗口和等球阶段里的每次落地（事件，每次结算一次）。这两段身体本该站着。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt, abs_tol=abs_tol)[:, sensor_cfg.body_ids]
    gate = (_phase_prepare(env, window) | _phase_ready_wait(env, recover_time)).float()
    return first_contact.float().sum(dim=1) * gate * _event_scale(env)


def phase_base_speed_l1(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, window: float = 0.25, recover_time: float = 0.5
) -> torch.Tensor:
    """M1-a：准备窗口和等球阶段里躯干的水平速度（L1，不平方：小速度也有梯度）。"""
    robot: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(robot.data.root_lin_vel_w[:, :2], dim=-1)
    gate = (_phase_prepare(env, window) | _phase_ready_wait(env, recover_time)).float()
    return speed * gate


def phase_joint_vel_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, window: float = 0.25) -> torch.Tensor:
    """M1-a：除“移动”以外各阶段所选关节（两臂）的速度 L1。移动时手臂可以摆动帮平衡，不罚。"""
    robot: Articulation = env.scene[asset_cfg.name]
    vel = robot.data.joint_vel[:, asset_cfg.joint_ids].abs().sum(dim=1)
    moving = _incoming(env) & (_time_to_hit(env) > window + 1e-6)
    return vel * (~moving).float()


def _power_scale(robot: Articulation, joint_ids) -> torch.Tensor:
    """各关节的功率上限 τ_max·v_max，用来把功率归一化：否则腿的力矩大，手臂乱甩几乎不花“钱”。"""
    tau_max = robot.data.joint_effort_limits[:, joint_ids]
    v_max = robot.data.joint_vel_limits[:, joint_ids]
    scale = tau_max * v_max
    return torch.where(torch.isfinite(scale) & (scale > 1e-3), scale, torch.full_like(scale, 1e3))


def normalized_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """M1-b：各关节机械功率 |τ·q̇| 除以 τ_max·v_max 后求和，始终生效。静止不花功率；没用的运动只花不赚。"""
    robot: Articulation = env.scene[asset_cfg.name]
    tau = robot.data.applied_torque[:, asset_cfg.joint_ids]
    qd = robot.data.joint_vel[:, asset_cfg.joint_ids]
    return ((tau * qd).abs() / _power_scale(robot, asset_cfg.joint_ids)).sum(dim=1)


def high_freq_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, alpha: float = 0.53) -> torch.Tensor:
    """M1-d：力矩的高频部分做的功率。高频部分 = 力矩减去它的滑动平均（一阶低通，alpha=0.53 时截止约 6 Hz）。
    滑动平均存在环境上，回合开始时重置为当时的力矩。"""
    robot: Articulation = env.scene[asset_cfg.name]
    tau = robot.data.applied_torque[:, asset_cfg.joint_ids]
    qd = robot.data.joint_vel[:, asset_cfg.joint_ids]
    ema = getattr(env, "_tau_ema", None)
    if ema is None or ema.shape != tau.shape:
        ema = tau.clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
    ema = torch.where(fresh, tau, ema)
    ema = ema + float(alpha) * (tau - ema)
    env._tau_ema = ema
    high = tau - ema
    return ((high * qd).abs() / _power_scale(robot, asset_cfg.joint_ids)).sum(dim=1)


def racket_ready_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    offset: tuple[float, float] = (0.45, -0.45),
    height: float = 1.0,
    sigma_broad: float = 0.5,
    sigma_fine: float = 0.1,
    recover_time: float = 0.5,
) -> torch.Tensor:
    """M1-c：球拍准备位置。目标 = 躯干水平位置 + 持拍偏移（前 0.45、右 0.45，球场坐标）、高度 1.0 m，
    即人站到位时拍面正对预计击球点（步法环境出题时“站位点 = 击球点 − 持拍偏移”）。回位阶段不算。
    宽窄两个尺度各占一半（V1 §5.6）：默认姿态下甜区离目标约 0.7 m，只用窄核时奖励约为 0，没有梯度。"""
    robot: Articulation = env.scene[asset_cfg.name]
    origin = env.scene.env_origins
    sweet = robot.data.body_pos_w[:, asset_cfg.body_ids[0]] - origin
    root = robot.data.root_pos_w - origin
    target = torch.cat(
        [root[:, :2] + torch.tensor(offset, device=root.device), torch.full_like(root[:, :1], float(height))], dim=-1
    )
    distance = torch.linalg.norm(sweet - target, dim=-1)
    gate = (~_phase_recover(env, recover_time)).float()
    kernel = 0.5 * torch.exp(-((distance / float(sigma_broad)) ** 2)) + 0.5 * torch.exp(
        -((distance / float(sigma_fine)) ** 2)
    )
    return kernel * gate
