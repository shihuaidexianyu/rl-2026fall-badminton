"""步法训练环境的配置：一台 T1、一个发球机，场地与评测环境相同（去掉球网的碰撞体）。

策略观测直接用提交配置 ``player_cfg.ObsCfg``；价值网络在此之上再看特权信息。设计说明见 doc/10-步法训练设计.md。
"""

from __future__ import annotations

import dataclasses
import math

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE

from . import mdp
from . import player_cfg
from .badminton_scene_cfg import DualAgentSceneCfg
from .mdp import footwork as fw
from .mdp.events import spawn_urdf_with_racket_material

_COURT_CFG = BadmintonCourtCfg()
_FEET = ["left_foot_link", "right_foot_link"]


@configclass
class FootworkSceneCfg(DualAgentSceneCfg):
    """沿用对战场景的地面、球、球拍传感器和灯光，去掉第二台机器人，加上脚底接触传感器。"""

    robot_1 = None
    racket_contact_1 = None
    racket_ground_contact_1 = None
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot0/.*_foot_link", history_length=3, track_air_time=True
    )

    def __post_init__(self):
        # 不调用父类的 __post_init__：它会去改 robot_1
        self.robot_0.spawn = dataclasses.replace(
            self.robot_0.spawn, merge_fixed_joints=False, func=spawn_urdf_with_racket_material
        )


@configclass
class FootworkActionsCfg:
    player_0 = mdp.JointPositionActionCfg(
        asset_name="robot_0", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )


@configclass
class CriticCfg(player_cfg.ObsCfg):
    """价值网络：提交用的全部观测，再加上只有环境知道的量。"""

    stand_target_rel = ObsTerm(func=fw.stand_target_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
    ready_point_rel = ObsTerm(func=fw.ready_point_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
    time_to_arrive = ObsTerm(func=fw.time_to_arrive)
    ball_phase = ObsTerm(func=fw.ball_phase)
    feet_contact = ObsTerm(
        func=fw.feet_contact, params={"sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET)}
    )
    base_height = ObsTerm(func=fw.base_height, params={"asset_cfg": SceneEntityCfg("robot_0")})
    curriculum_level = ObsTerm(func=fw.curriculum_level)
    episode_time_left = ObsTerm(func=fw.episode_time_left)


@configclass
class FootworkObservationsCfg:
    policy: player_cfg.ObsCfg = player_cfg.ObsCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class FootworkEventsCfg:
    # 训练时出生点铺满大半个半场，覆盖提交配置的出生点（x≈-3.0、y≈0.45），也让机器人学会从任何位置出发
    reset_player_0_root = EventTerm(
        func=player_cfg.reset_root_canonical,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0"),
            "side": 0,
            "canonical_pose_range": {
                "x": (-5.0, -1.8),
                "y": (-1.8, 1.8),
                "z": (-0.01, 0.01),
                "roll": (-0.03, 0.03),
                "pitch": (-0.03, 0.03),
                "yaw": (-0.3, 0.3),
            },
        },
    )
    reset_player_0_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"]),
            "position_range": (0.95, 1.05),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class FootworkRewardsCfg:
    # 任务：按时到位（事件，每球一次），途中的进度，结算后回中，面朝网
    arrive = RewTerm(func=fw.arrive_reward, weight=5.0, params={"tolerance": 0.3, "sharpness": 4.0})
    arrive_settled = RewTerm(func=fw.arrive_settled_reward, weight=1.0, params={"tolerance": 0.3, "speed_sigma": 0.5})
    progress = RewTerm(func=fw.progress_reward, weight=1.0, params={"reference_speed": 1.5})
    recover = RewTerm(func=fw.recover_reward, weight=0.5, params={"asset_cfg": SceneEntityCfg("robot_0"), "sigma": 0.5})
    face_net = RewTerm(func=fw.face_net_reward, weight=0.3, params={"asset_cfg": SceneEntityCfg("robot_0")})
    # 安全：摔倒（事件），和到位奖励同一量级
    fall = RewTerm(func=fw.fall_penalty, weight=-10.0)
    # 步态
    feet_air_time = RewTerm(
        func=fw.feet_air_time_reward,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET),
            "asset_cfg": SceneEntityCfg("robot_0"),
            "threshold": 0.25,
        },
    )
    both_feet_air = RewTerm(
        func=fw.both_feet_air_penalty, weight=-1.0, params={"sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET)}
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot_0", body_names=_FEET)}
    )
    # 正则：沿用对战训练的写法和权重
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot_0")})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )


@configclass
class FootworkTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 摔倒即结束本局：躯干低于 0.45 m（站立约 0.68 m），或倾斜超过 45°
    fell = DoneTerm(
        func=mdp.root_height_below_minimum, params={"asset_cfg": SceneEntityCfg("robot_0"), "minimum_height": 0.45}
    )
    tilted = DoneTerm(
        func=mdp.bad_orientation, params={"asset_cfg": SceneEntityCfg("robot_0"), "limit_angle": math.radians(45.0)}
    )


@configclass
class FootworkEnvCfg(ManagerBasedRLEnvCfg):
    scene: FootworkSceneCfg = FootworkSceneCfg(num_envs=4096, env_spacing=15.0)
    observations: FootworkObservationsCfg = FootworkObservationsCfg()
    actions: FootworkActionsCfg = FootworkActionsCfg()
    events: FootworkEventsCfg = FootworkEventsCfg()
    rewards: FootworkRewardsCfg = FootworkRewardsCfg()
    terminations: FootworkTerminationsCfg = FootworkTerminationsCfg()

    # 是否输出 AMP 判别器要的状态（extras["amp_transition"]），AMP 任务打开
    enable_amp = False

    # 球的物理参数，与评测环境相同
    shuttle_mass = 0.00519
    shuttle_drag_k = 0.00110
    gravity_z = -9.81
    shuttle_landing_detection_height = 0.03

    # 喂球：击球参考高度和“球在人右前方多远”与提交配置一致
    hit_ref_height = player_cfg._HIT_REF_HEIGHT
    hit_offset = (player_cfg._SERVE_CONTACT_FORWARD, -player_cfg._SERVE_CONTACT_RIGHT)
    ready_point = (-0.5 * _COURT_CFG.half_length, 0.0)
    arrive_tolerance = 0.3
    stand_region = {"x": (-6.0, -1.0), "y": (-2.2, 2.2)}
    feeder_start = {"x": (3.5, 6.0), "y": (-2.2, 2.2), "z": (1.6, 2.4)}
    first_launch_delay = (0.8, 1.6)
    launch_gap = (0.6, 1.2)
    # 飞行时间不短于“移动距离 / 1.6 m/s + 0.5 s 反应时间”，保证每个球都来得及
    feasible_speed = 1.6
    reaction_time = 0.5

    # 课程：要站的位置离当前位置多远、球飞多久。第 0 级就是站稳看球，之后逐级放宽到大半个半场
    curriculum_levels = [
        {"radius": (0.0, 0.3), "flight_time": (1.8, 2.4)},
        {"radius": (0.3, 0.8), "flight_time": (1.6, 2.2)},
        {"radius": (0.5, 1.5), "flight_time": (1.4, 2.0)},
        {"radius": (1.0, 2.5), "flight_time": (1.3, 1.9)},
        {"radius": (1.5, 3.5), "flight_time": (1.2, 1.8)},
    ]
    curriculum_start_level = 0
    # 升降级算法："window" 为最近 curriculum_window 球的到位率、升降级时清空记录（三条对照线用）；
    # "ema" 为到位率的滑动平均、升降级时不清空（修正线用，见 FootworkFixEnvCfg）
    curriculum_mode = "window"
    curriculum_window = 8
    curriculum_promote = 0.8
    curriculum_demote = 0.3
    curriculum_ema_alpha = 0.125
    curriculum_ema_init = 0.5
    curriculum_min_balls = 6
    # 每球有这么大的概率从不高于当前级别的级别里随机抽，防止忘掉近处的球
    curriculum_mix_lower = 0.25

    # 分级别统计：每隔多少个控制步结算一次；结算时离目标只近了不到 still_threshold 的球算“没动”
    stats_window_steps = 24
    still_threshold = 0.1

    # ---- 限时步法（doc/10 §6.11）的开关，默认关，旧任务不受影响 ----
    # 发球机速度表的飞行时间范围（s）。出手点在 3.5–6 m 时，0.4 s 只能打到约 8 m 以内
    feeder_time_range = (0.8, 3.0)
    # 到位判定："torso" 为躯干离目标的距离；"capture" 为捕获点 ξ = 躯干位置 + 水平速度 / capture_omega 离目标的距离。
    # capture_omega = √(g / 质心高度)，T1 默认站姿质心高约 0.588 m
    arrive_mode = "torso"
    capture_omega = 4.08
    # 结算后保持：hold_time > 0 时，结算后再过 hold_time 秒判一次（仍在圈内、至少一只脚着地、
    # 水平速度低于 hold_max_speed、没摔），两次都满足才算到位
    hold_time = 0.0
    hold_max_speed = 0.3
    # 回中奖励等保持判定结束后才给
    recover_after_hold = False
    # “距离 × 时间”网格课程（curriculum_mode = "grid"，mdp/grid_curriculum.py）
    grid_distance_edges = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    grid_time_edges = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8)
    # 初始开放的区域：飞行时间不短于“距离 / 1.6 m/s + 0.5 s”的格子（旧课程的下限之上，已经会的）
    grid_init_floor = (1.6, 0.5)
    grid_unlock_success = 0.8
    grid_unlock_min_balls = 50
    grid_unlock_step = 0.2
    # 各类球的比例：回放掌握过的格子、明知做不到的题、原地站稳，其余按权重抽
    grid_replay = 0.2
    grid_infeasible = 0.1
    grid_stand = 0.1
    grid_stand_time = (1.8, 2.4)
    # “做不到”：飞行时间短于 grid_infeasible_ratio × 最短可达时间（梯形速度曲线，速度、加速度上限为下面两个假设值）
    grid_infeasible_ratio = 0.8
    grid_tmin_speed = 2.3
    grid_tmin_accel = 3.0
    # 每隔多少轮把整张网格写进训练目录的 grid/
    grid_snapshot_iters = 50
    # 击球前准备窗口（arrive_mode = "ready"，doc/12 L3）：从击球前 Δ 秒到击球，每一步都满足躯干和捕获点在圈内、
    # 水平速度 < ready_max_speed、至少一只脚着地、倾斜 < ready_max_tilt_deg，才算到位。
    # Δ 从 ready_window_init 起，每 ready_window_min_balls 个球按成功率在 ready_window_range 内加减一档
    ready_window_init = 0.25
    ready_window_range = (0.25, 0.25)
    ready_window_step = 0.05
    ready_window_promote = 0.75
    ready_window_demote = 0.3
    ready_window_min_balls = 3000
    ready_max_speed = 0.3
    ready_max_tilt_deg = 20.0

    # 速度指令（修正线打开，供速度跟踪奖励和价值网络用）：
    # 来球时速度 = 剩余距离 ÷ (剩余时间 − time_margin)，夹在 [min_speed, max_speed]；
    # 结算后往准备位置走，速度 = 距离 ÷ recover_time，上限 recover_speed，只对升到 recover_min_level 级以上的球场给；
    # 离目标不到 dead_zone 时为 0
    goal_command_enabled = False
    goal_cmd_dead_zone = 0.2
    goal_cmd_time_margin = 0.4
    goal_cmd_min_time = 0.3
    goal_cmd_min_speed = 0.3
    goal_cmd_max_speed = 1.2
    goal_cmd_recover_time = 1.5
    goal_cmd_recover_speed = 0.6
    goal_cmd_recover_min_level = 1

    # 训练脚本据此设置每个关节的初始探索噪声（按顺序匹配，取第一个匹配的）：
    # 腿和腰小，免得一开始就被噪声推倒；持拍右臂大，探索集中在手臂上
    init_noise_std_by_joint = (
        (r".*_(Hip|Knee|Ankle)_.*|Waist", 0.4),
        (r"Right_(Shoulder|Elbow)_.*", 1.0),
        (r".*", 0.6),
    )

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.viewer.origin_type = "world"
        self.viewer.eye = (2.0, -7.0, 4.0)
        self.viewer.lookat = (-3.0, 0.0, 0.8)
        self.court = _COURT_CFG
        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            # 球网的碰撞体不要：步法训练里球从网上飞过，不能被网挡下
            if "Collision" in str(getattr(asset_cfg, "prim_path", "")):
                continue
            setattr(self.scene, asset_name, asset_cfg)


@configclass
class FootworkSmallEnvCfg(FootworkEnvCfg):
    """对照组：策略观测不带历史（关节角和动作只看当前一帧，共 97 维），配合较小的网络。"""

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.params["offsets"] = (0,)
            group.last_action.params["offsets"] = (0,)


@configclass
class FootworkAmpEnvCfg(FootworkEnvCfg):
    """在 FootworkEnvCfg 之上打开 AMP：风格奖励由判别器给出，参考动作取站立和八方向步法。"""

    enable_amp = True


# ---------------------------------------------------------------------------
# 修正线（fw_fix）：三条对照线到第 500 轮都还站着不动（第 1 级到位率推算 0–15%）。
# 改三处，其余与 FootworkEnvCfg 相同（设计和理由见 doc/10 §6.10）：
# 1. 速度跟踪奖励：有移动指令时，按躯干水平速度跟踪指令给分，当步就给；
# 2. 迈步奖励换成 Isaac Lab 双足行走任务的写法，只给正分；
# 3. 课程改用滑动平均、升降级不清空，并在第 0、1 级之间加一级 0.3–0.5 m。
# ---------------------------------------------------------------------------


@configclass
class FootworkFixCriticCfg(CriticCfg):
    """价值网络另看当前的速度指令（2 维）。"""

    goal_command = ObsTerm(func=fw.goal_command)


@configclass
class FootworkFixObservationsCfg:
    policy: player_cfg.ObsCfg = player_cfg.ObsCfg()
    critic: FootworkFixCriticCfg = FootworkFixCriticCfg()


@configclass
class FootworkFixRewardsCfg(FootworkRewardsCfg):
    # 有移动指令时 exp(-|v - c|² / 0.25²)，每秒最多 2 分；没有指令（到点或第 0 级）时不给，不变成“活着就有分”
    goal_tracking = RewTerm(
        func=fw.goal_velocity_tracking_reward, weight=2.0, params={"asset_cfg": SceneEntityCfg("robot_0"), "std": 0.25}
    )
    # Isaac Lab 双足写法（G1 平地任务权重 0.75、上限 0.4 s）：单脚支撑的时长，只为正，有移动指令时才给
    feet_air_time = RewTerm(
        func=fw.feet_air_time_biped_reward,
        weight=0.75,
        params={
            "sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET),
            "threshold": 0.4,
            "command_threshold": 0.1,
        },
    )


@configclass
class FootworkFixEnvCfg(FootworkEnvCfg):
    observations: FootworkFixObservationsCfg = FootworkFixObservationsCfg()
    rewards: FootworkFixRewardsCfg = FootworkFixRewardsCfg()

    goal_command_enabled = True
    curriculum_mode = "ema"
    # 在原第 0、1 级之间加 0.3–0.5 m 一级：挪重心、迈一小步就够得着，到位率能从 0 起步
    curriculum_levels = [
        {"radius": (0.0, 0.3), "flight_time": (1.8, 2.4)},
        {"radius": (0.3, 0.5), "flight_time": (1.6, 2.2)},
        {"radius": (0.4, 0.8), "flight_time": (1.6, 2.2)},
        {"radius": (0.5, 1.5), "flight_time": (1.4, 2.0)},
        {"radius": (1.0, 2.5), "flight_time": (1.3, 1.9)},
        {"radius": (1.5, 3.5), "flight_time": (1.2, 1.8)},
    ]


# ---------------------------------------------------------------------------
# 限时步法（doc/10 §6.11）：三条线各在前一条的基础上多改一处，都从 fw_big 的存档接着练。
# P1   到位判定改成“捕获点在圈内，并在 0.3 s 后仍保持住”，“停稳”奖励换成“保持”奖励，回中推迟到保持之后；
# P12  再把课程换成“距离 × 时间”网格，去掉“距离 / 1.6 m/s + 0.5 s”的飞行时间下限；
# P123 再放开跑：去掉“双脚腾空”惩罚，换成落地冲击惩罚；迈步奖励不给负分，并修正落地漏检。
# 策略观测（189 维）和价值网络观测（12 维）的维数都不变，存档可以整个加载。
# ---------------------------------------------------------------------------


@configclass
class FootworkP1RewardsCfg(FootworkRewardsCfg):
    arrive_settled = None
    # 结算 0.3 s 后仍在圈内、脚着地、基本停住，得 2 分（初值，没有验证过）
    hold = RewTerm(func=fw.hold_reward, weight=2.0)


@configclass
class FootworkP1EnvCfg(FootworkEnvCfg):
    rewards: FootworkP1RewardsCfg = FootworkP1RewardsCfg()

    arrive_mode = "capture"
    hold_time = 0.3
    recover_after_hold = True


@configclass
class FootworkP12EnvCfg(FootworkP1EnvCfg):
    curriculum_mode = "grid"
    # 价值网络的“课程级别”观测在网格课程下没有意义，固定为最高级（fw_big 结束时所有球场都在最高级）
    curriculum_start_level = 4
    feeder_time_range = (0.4, 3.0)
    # 出手点可以更靠近网，短预算的球才打得到后场
    feeder_start = {"x": (2.0, 6.0), "y": (-2.2, 2.2), "z": (1.6, 2.4)}


@configclass
class FootworkP123RewardsCfg(FootworkP1RewardsCfg):
    both_feet_air = None
    feet_air_time = RewTerm(
        func=fw.feet_air_time_reward,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET),
            "asset_cfg": SceneEntityCfg("robot_0"),
            "threshold": 0.25,
            "clamp_negative": True,
            "abs_tol": 0.0025,
        },
    )
    # 落地时接触力超过 1.5 倍体重的部分（按体重计，封顶 1.5），每次落地扣 0.5 倍（初值，没有验证过）
    landing_impact = RewTerm(
        func=fw.landing_impact_penalty,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET)},
    )


@configclass
class FootworkP123EnvCfg(FootworkP12EnvCfg):
    rewards: FootworkP123RewardsCfg = FootworkP123RewardsCfg()


# ---------------------------------------------------------------------------
# L3 击球前就位（doc/12 §4 L3）：在 P123 的基础上，把“结算时看捕获点、结算后保持 0.3 s”换成“击球前 Δ 秒起一直准备好”，
# 击球后立刻回位。Δ 从 0.05 s 起，按成功率加到 0.25 s。
# ---------------------------------------------------------------------------


@configclass
class FootworkL3RewardsCfg(FootworkP123RewardsCfg):
    hold = None
    # 窗口内每一步都准备好：每秒 4 分（Δ = 0.25 s 时每球最多 1 分）；击球时刻整个窗口都准备好：2 分（初值，没有验证过）
    ready = RewTerm(func=fw.ready_reward, weight=4.0)
    ready_event = RewTerm(func=fw.ready_event_reward, weight=2.0)


@configclass
class FootworkL3EnvCfg(FootworkP123EnvCfg):
    rewards: FootworkL3RewardsCfg = FootworkL3RewardsCfg()

    arrive_mode = "ready"
    hold_time = 0.0
    recover_after_hold = False
    ready_window_init = 0.05
    ready_window_range = (0.05, 0.25)


# ---------------------------------------------------------------------------
# L2 平稳行进（doc/12 §4 L2）：在 P123 的基础上加三类平滑项，权重按 Hwangbo 的课程从 0.3 倍升到 1 倍。
# 只改奖励，观测不变；和 L3（准备窗口）分开验证，达标后再合并。
# ---------------------------------------------------------------------------

_LEGS_WAIST = [".*_Hip_.*", ".*_Knee_.*", ".*_Ankle_.*", "Waist"]
_LEFT_ARM = ["Left_Shoulder_.*", "Left_Elbow_.*"]
_RIGHT_ARM = ["Right_Shoulder_.*", "Right_Elbow_.*"]
# 各平滑项的目标权重（初值，没有验证过）；课程项按这张表乘系数
_L2_SMOOTHING_WEIGHTS = {
    "action_second_diff": -0.08,
    "still_joint_vel": -0.02,
    "unnecessary_landing": -0.2,
    "left_arm_pose": -0.2,
    "right_arm_pose": -0.05,
}


@configclass
class FootworkL2RewardsCfg(FootworkP123RewardsCfg):
    # 二阶差分：与现有一阶项（动作变化率 −0.05）同量级
    action_second_diff = RewTerm(func=fw.action_second_diff_l2, weight=_L2_SMOOTHING_WEIGHTS["action_second_diff"])
    # 等球时：腿和腰的关节速度（L1）、每次不必要的落地扣 0.2 分
    still_joint_vel = RewTerm(
        func=fw.still_joint_vel_l1,
        weight=_L2_SMOOTHING_WEIGHTS["still_joint_vel"],
        params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=_LEGS_WAIST)},
    )
    unnecessary_landing = RewTerm(
        func=fw.unnecessary_landing,
        weight=_L2_SMOOTHING_WEIGHTS["unnecessary_landing"],
        params={"sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET), "asset_cfg": SceneEntityCfg("robot_0")},
    )
    # 手臂姿态（偏离默认姿态的 L1）：左臂比右臂紧约 4 倍，比例取自同为 T1 的 PACE 开源配置
    left_arm_pose = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=_L2_SMOOTHING_WEIGHTS["left_arm_pose"],
        params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=_LEFT_ARM)},
    )
    right_arm_pose = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=_L2_SMOOTHING_WEIGHTS["right_arm_pose"],
        params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=_RIGHT_ARM)},
    )


@configclass
class FootworkL2CurriculumCfg:
    smoothing_ramp = CurrTerm(func=fw.ramp_reward_weights, params={"terms": _L2_SMOOTHING_WEIGHTS})


@configclass
class FootworkL2EnvCfg(FootworkP123EnvCfg):
    rewards: FootworkL2RewardsCfg = FootworkL2RewardsCfg()
    curriculum: FootworkL2CurriculumCfg = FootworkL2CurriculumCfg()


# ---------------------------------------------------------------------------
# 里程碑 1 第一批（doc/14 §3.4、doc/15 G1）：都从 fw_l3 第 9997 轮接着练，奖励各加一类，观测不变。
#   M1-0 对照：就用 L3 任务；M1-a 按外生阶段罚落地、躯干速度、手臂速度；M1-b 归一化功率（始终生效）；
#   M1-c 球拍准备位置；M1-d = M1-b + 力矩高频部分的功率。新加的项都按 Hwangbo 的课程从 0.3 倍升到 1 倍。
# 功率按各关节 joint_effort_limits × joint_vel_limits 归一化（PhysX 层面的标称上限，不是执行器限幅用的 URDF 值）。
# ---------------------------------------------------------------------------

_ARMS = _LEFT_ARM + _RIGHT_ARM
_M1_WINDOW = 0.25
_M1_RECOVER = 0.5
# 持拍偏移：和步法环境的 hit_offset 同一个定义（击球点 = 站位点 + 偏移）
_HIT_OFFSET = (player_cfg._SERVE_CONTACT_FORWARD, -player_cfg._SERVE_CONTACT_RIGHT)
# 权重按 fw_l3 第 9997 轮在 L3 训练环境里的实测校准（tmp/dev/m1_calib.json，11-05）：每秒正奖励约 2.69，
# 每条线新加的项满权重时约占它的 20%（约 0.54/s），四条线约束力度相同；M1-a 三项、M1-d 两项平分。
# 实测的原始值（权重 1 时每秒）：落地 0.57 次、躯干速度 0.066、手臂速度 13.0、功率 0.35、高频功率 0.13、球拍准备位置 0.097。
_M1A_WEIGHTS = {"phase_landing": -0.32, "phase_base_speed": -2.7, "phase_arm_vel": -0.014}
_M1B_WEIGHTS = {"power": -1.5}
_M1C_WEIGHTS = {"racket_ready": 0.7}
_M1D_WEIGHTS = {"power": -0.77, "power_hf": -2.1}


@configclass
class FootworkM1aRewardsCfg(FootworkL3RewardsCfg):
    phase_landing = RewTerm(
        func=fw.phase_landing,
        weight=_M1A_WEIGHTS["phase_landing"],
        params={
            "sensor_cfg": SceneEntityCfg("feet_contact", body_names=_FEET),
            "window": _M1_WINDOW,
            "recover_time": _M1_RECOVER,
        },
    )
    phase_base_speed = RewTerm(
        func=fw.phase_base_speed_l1,
        weight=_M1A_WEIGHTS["phase_base_speed"],
        params={"asset_cfg": SceneEntityCfg("robot_0"), "window": _M1_WINDOW, "recover_time": _M1_RECOVER},
    )
    phase_arm_vel = RewTerm(
        func=fw.phase_joint_vel_l1,
        weight=_M1A_WEIGHTS["phase_arm_vel"],
        params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=_ARMS), "window": _M1_WINDOW},
    )


@configclass
class FootworkM1bRewardsCfg(FootworkL3RewardsCfg):
    power = RewTerm(
        func=fw.normalized_power, weight=_M1B_WEIGHTS["power"], params={"asset_cfg": SceneEntityCfg("robot_0")}
    )


@configclass
class FootworkM1cRewardsCfg(FootworkL3RewardsCfg):
    racket_ready = RewTerm(
        func=fw.racket_ready_reward,
        weight=_M1C_WEIGHTS["racket_ready"],
        params={
            "asset_cfg": SceneEntityCfg("robot_0", body_names=["racket_sweet_spot"]),
            "offset": _HIT_OFFSET,
            "recover_time": _M1_RECOVER,
        },
    )


@configclass
class FootworkM1dRewardsCfg(FootworkM1bRewardsCfg):
    power_hf = RewTerm(
        func=fw.high_freq_power, weight=_M1D_WEIGHTS["power_hf"], params={"asset_cfg": SceneEntityCfg("robot_0")}
    )


@configclass
class FootworkM1aCurriculumCfg:
    m1_ramp = CurrTerm(func=fw.ramp_reward_weights, params={"terms": _M1A_WEIGHTS})


@configclass
class FootworkM1bCurriculumCfg:
    m1_ramp = CurrTerm(func=fw.ramp_reward_weights, params={"terms": _M1B_WEIGHTS})


@configclass
class FootworkM1cCurriculumCfg:
    m1_ramp = CurrTerm(func=fw.ramp_reward_weights, params={"terms": _M1C_WEIGHTS})


@configclass
class FootworkM1dCurriculumCfg:
    m1_ramp = CurrTerm(func=fw.ramp_reward_weights, params={"terms": _M1D_WEIGHTS})


@configclass
class FootworkM1aEnvCfg(FootworkL3EnvCfg):
    rewards: FootworkM1aRewardsCfg = FootworkM1aRewardsCfg()
    curriculum: FootworkM1aCurriculumCfg = FootworkM1aCurriculumCfg()


@configclass
class FootworkM1bEnvCfg(FootworkL3EnvCfg):
    rewards: FootworkM1bRewardsCfg = FootworkM1bRewardsCfg()
    curriculum: FootworkM1bCurriculumCfg = FootworkM1bCurriculumCfg()


@configclass
class FootworkM1cEnvCfg(FootworkL3EnvCfg):
    rewards: FootworkM1cRewardsCfg = FootworkM1cRewardsCfg()
    curriculum: FootworkM1cCurriculumCfg = FootworkM1cCurriculumCfg()


@configclass
class FootworkM1dEnvCfg(FootworkL3EnvCfg):
    rewards: FootworkM1dRewardsCfg = FootworkM1dRewardsCfg()
    curriculum: FootworkM1dCurriculumCfg = FootworkM1dCurriculumCfg()
