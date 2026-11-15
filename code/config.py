"""当前训练的全部环境参数、奖励权重、网络和 PPO 参数。"""

from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from . import observations, rewards
from .assets.booster import T1_ACTION_SCALE
from .assets.court import BadmintonCourtCfg, create_badminton_court
from .assets.scene import PipelineSceneCfg


@configclass
class Actions:
    player_0 = mdp.JointPositionActionCfg(
        asset_name="robot_0", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )


@configclass
class PolicyObs(ObservationGroupCfg):
    observation = ObservationTermCfg(func=observations.actor_observation)
    enable_corruption = False
    concatenate_terms = True


@configclass
class CriticObs(PolicyObs):
    observation = ObservationTermCfg(func=observations.critic_observation)


@configclass
class Observations:
    policy = PolicyObs()
    critic = CriticObs()


@configclass
class NoEvents:
    pass


@configclass
class Rewards:
    task = RewardTermCfg(func=rewards.task_reward, weight=1.0)
    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot_0")})
    power = RewardTermCfg(
        func=rewards.normalized_power, weight=-1.5, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05)
    joint_limits = RewardTermCfg(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    racket_ground = RewardTermCfg(
        func=rewards.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )


@configclass
class Terminations:
    time_out = TerminationTermCfg(func=observations.timeout, time_out=True)
    fallen = TerminationTermCfg(func=observations.fallen)


@configclass
class PipelineCfg(ManagerBasedRLEnvCfg):
    scene = PipelineSceneCfg(num_envs=4096, env_spacing=15.0)
    actions = Actions()
    observations = Observations()
    events = NoEvents()  # 机器人重置在 PipelineEnv._reset_robot 里做
    rewards = Rewards()
    terminations = Terminations()
    curriculum = None
    court = BadmintonCourtCfg()
    shuttle_mass = 0.00519
    shuttle_drag_k = 0.00110
    gravity_z = -9.81
    # 课程：固定单课时用 lesson；adaptive_curriculum=true 时按进步自动选课，可用 curriculum_lessons 限定课程集合
    lesson = 0
    adaptive_curriculum = False
    curriculum_lessons = ()
    curriculum_exploration = 0.25  # 基础分布所占比例；1.0 表示完全按 curriculum_base_weights 采样
    curriculum_base_weights = ()  # 可选的逐课权重，用于显式保留 S0a/S0b 等回放课
    force_hit = False  # 有击球的课里每条命令都要求击球
    # 原地触球入门（只配 lesson=5）：固定站位和朝向，目标在持拍臂前方，2 s 准备，错过后 0.6 s 结算、0.4 s 后再发
    contact_warmup = False
    contact_warmup_level = 0.0  # 0 为固定入门；逐次升到 1，过渡到普通课的姿态/目标/时间分布
    # 官方固定开球：默认站姿与 player_cfg 出生点，球从 2.2 m 立即下落，reset 时直接发一条击球命令；
    # 不等待站稳、不使用训练课的 0.23 s 临时落球。只用于固定单课，可配 lesson=5 练接触或 lesson=11 练合法出球。
    official_serve = False
    # 触球前的真实挥拍稠密反馈：甜区位置、有效拍面法向和甜区速度；0 为关闭，严格成功阈值不变。
    swing_reward_weight = 0.0
    # 独立起停辅助任务：保持/近距/中距/运动中停车的事件配额为 10/45/30/15%，只用于固定 lesson=2 或 3。
    # 停车前置移动达到 moving_stop_speed 后立即在当前真实身体状态切入停止命令，不 reset 机器人或历史。
    moving_stop = False
    moving_stop_speed = 0.55  # m/s；与固定 S1b 的停稳前移动能力门槛一致
    moving_stop_budget = (3.0, 5.0)  # s；宽松辅助课时限，不改变固定 S1a/S1b 的 deadline
    moving_stop_event_weights = (0.10, 0.45, 0.30, 0.15)
    incoming_velocity_min = (0.0, 0.0, 0.0)  # 释放时的来球速度范围（世界系）
    incoming_velocity_max = (0.0, 0.0, 0.0)
    contact_target_offset = (0.746656, -0.401710, -0.139178)
    # 摔倒的一次性扣分；摔倒同时终止 episode，后面的奖励本来也拿不到
    fall_penalty = 40.0
    # 需要移动时（离站位 >0.2 m、截止前），每次落脚按该脚腾空时长奖励（去掉 0.05 s 抖动、最多算 0.35 s）；
    # 0 为关闭。每条命令最多拿 step_reward_cap，防止原地踏步刷分
    step_reward_weight = 0.0
    step_reward_cap = 3.0
    # 以下来自公开的人形行走训练配置（见 doc/04 §12），默认关闭：
    survival_reward = 0.0  # 活着每秒给的分（Booster T1 0.25、Unitree G1 0.15，均为乘 dt 前的原值）
    only_positive_rewards = False  # 活着时每步总奖励截到不小于 0，摔倒扣分照扣（legged_gym、Booster 默认开）
    direction_reward_weight = 0.0  # 需要移动时，每秒按速度方向与目标方向夹角的余弦给分（Rudin et al. 2022）
    stall_penalty = 0.0  # 需要移动却水平速度 <0.05 m/s 时每秒扣的分
    single_stance_weight = 0.0  # 需要移动时，单脚支撑每秒按两脚状态时长较小者给分（最多 0.4 s，Isaac Lab biped）
    settle_weight = 0.0  # 截止前已进 0.2 m 容差时，双脚着地每秒给 weight × exp(−(水平速度/0.25)²)，治到点后原地踏步
    # 非平凡移动命令首次停稳时，按剩余时限比例给 weight × (deadline − clock) / budget；越早到越多，默认关闭
    early_arrival_weight = 0.0
    # 需要移动时每秒给 weight × exp(−|v − v_ref|² / sigma)；v_ref 指向站位，大小 speed（离容差边界近时减小）
    velocity_tracking_weight = 0.0
    velocity_tracking_speed = 0.4  # m/s
    velocity_tracking_gain = 2.0  # 减速段参考速度 = gain × (distance − deadband)，默认保持旧行为
    velocity_tracking_deadband = 0.1  # m；提高 gain、降低 deadband 可加强短距离起步，不改变速度上限
    velocity_tracking_sigma = 0.1  # (m/s)²；原地不动约得 0.2，倾身漂移约 0.3，按参考速度走得 1
    # 步态时钟（Booster Gym T1）：需要移动时按 gait_frequency 内随机步频推进相位，actor/critic 观测末尾加 cos/sin；
    # 打开后 actor 为 208 维、critic 为 240 维，与 206 维提交接口不兼容，采用前要同步 player_cfg.py
    gait_clock = False
    gait_frequency = (1.0, 2.0)  # Hz
    gait_swing_weight = 0.0  # 每秒：左脚在相位 0.25±period/2、右脚在 0.75±period/2 内离地各给这么多
    gait_swing_period = 0.2
    # 202 维原始观测的固定尺度版本，见 commands.observation_affine；导出时从 params/env.yaml 读回
    observation_scale_version = 1
    # 步法老师（11-04 训好、会走的 fw_big 存档路径），空字符串为关闭。打开后，在需要移动、离站位超过
    # teacher_distance、且不要求击球的控制步算老师动作，作为 PipelinePPO 行为克隆的标签（见 teacher.py）
    footwork_teacher = ""
    teacher_distance = 0.3  # m，与老师训练时的到位容差相同；更近的精确停稳由 RL 或停稳专家负责
    teacher_time_margin = 0.3  # 虚拟球比命令截止提前多少秒到击球点；越大，老师收到的移动时限越紧
    # 可选的 206 维停稳专家：近区、截止后和保持段改用它给标签，与远端 fw_big 组成双专家蒸馏
    stability_teacher = ""

    def __post_init__(self):
        self.decimation = 20
        self.episode_length_s = 300.0
        self.sim.dt = 0.001
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
        self.viewer.origin_type = "world"
        self.viewer.eye = (2.0, -7.0, 4.0)
        self.viewer.lookat = (-3.0, 0.0, 0.8)
        for name, asset in create_badminton_court(self.court).items():
            setattr(self.scene, name, asset)


@configclass
class PipelinePPOCfg(RslRlPpoAlgorithmCfg):
    class_name = "PipelinePPO"
    action_std_min = 0.02
    action_std_max = 1.2
    max_learning_rate = 1e-3  # rsl-rl 自适应调度默认上限是 1e-2
    # 行为克隆（env.footwork_teacher 给出老师时生效）：每次 PPO 更新后，在本轮 rollout 中带老师标签的状态上
    # 让 actor 均值贴近老师动作；学习率从 teacher_learning_rate 线性降到 0，用 teacher_iterations 次更新
    teacher_learning_rate = 0.0
    teacher_iterations = 1000
    teacher_epochs = 2
    teacher_mini_batches = 8
    # 续训预热：同一训练阶段的前 N 次更新冻结 actor（均值和标准差）与 BC，只训 critic，避免换难度或奖励后的旧 critic
    # 用大估值误差更新 actor。进度随 checkpoint 恢复；新阶段需要重新预热时显式给 --reset_training_state。
    # 它不能代替合适的续训学习率：E3c 只加预热，解冻后仍被 3e-4 加重置 Adam 带坏；
    # 标准差约 0.1 的存档应沿用 Adam、给 1e-4，再配合预热（E3d 已验证）
    critic_warmup_iterations = 0


@configclass
class PipelinePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 250
    experiment_name = "badmintonlab_pipeline_v4"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=False,  # 观测已按固定尺度缩放（commands.observation_affine）
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 512, 256, 128],
        critic_hidden_dims=[1024, 512, 256],
        activation="elu",
    )
    algorithm = PipelinePPOCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=False,  # 回报量级约 ±40，按 clip_param=0.2 裁剪会让 critic 每轮最多挪 0.2
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=32,
        learning_rate=0.0003,
        schedule="adaptive",
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
