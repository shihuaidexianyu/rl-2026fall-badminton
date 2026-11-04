"""步法训练环境的配置：一台 T1、一个发球机，场地与评测环境相同（去掉球网的碰撞体）。

策略观测直接用提交配置 ``player_cfg.ObsCfg``；价值网络在此之上再看特权信息。设计说明见 doc/10-步法训练设计.md。
"""

from __future__ import annotations

import dataclasses
import math

from isaaclab.envs import ManagerBasedRLEnvCfg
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
