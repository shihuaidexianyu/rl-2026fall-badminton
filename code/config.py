"""当前训练的全部环境参数、奖励权重、网络和 PPO 参数。"""

import dataclasses
import math

from badmintonlab_game.assets.booster import T1_ACTION_SCALE
from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.assets.robot_spawning import spawn_urdf_with_racket_material
from badmintonlab_game.assets.scene import DualAgentSceneCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from . import observations, rewards
from .lessons import INTERFACE


@configclass
class TrainingSceneCfg(DualAgentSceneCfg):
    robot_1 = None
    racket_contact_1 = None
    racket_ground_contact_1 = None
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot0/.*_foot_link", history_length=0, track_air_time=False
    )

    def __post_init__(self):
        self.shuttle.spawn.physics_material_path = "/World/PhysicsMaterials/shuttle"
        self.robot_0.spawn = dataclasses.replace(
            self.robot_0.spawn, merge_fixed_joints=False, func=spawn_urdf_with_racket_material
        )
        for actuator in self.robot_0.actuators.values():
            actuator.compute_backend = "warp"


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
class Events:
    reset_standing = EventTermCfg(func=observations.reset_standing, mode="reset")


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
    scene = TrainingSceneCfg(num_envs=4096, env_spacing=15.0)
    actions = Actions()
    observations = Observations()
    events = Events()
    rewards = Rewards()
    terminations = Terminations()
    curriculum = None
    court = BadmintonCourtCfg()
    shuttle_mass = 0.00519
    shuttle_drag_k = 0.00110
    gravity_z = -9.81
    initial_pose_scale = 1.0
    initial_yaw_range = math.pi / 12
    pipeline_lesson = 0
    pipeline_replay = False
    pipeline_adaptive_curriculum = False
    pipeline_curriculum_lessons = ()
    action_std_min = 0.02
    action_std_max = 1.2
    init_noise_std_by_joint = None
    critic_interface_version = INTERFACE
    hold_reward_version = "unified_continuous_rate_v4"
    implementation_scope = "S0_S6_continuous_legal_impulse"
    evaluation = False
    fixed_hold_s = 0.0
    exam_windows = ()
    force_active = False
    force_hit = False
    noise_override = -1.0
    contact_warmup = False
    contact_target_offset = (0.746656, -0.401710, -0.139178)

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
class PipelinePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 250
    experiment_name = "badmintonlab_pipeline_v4"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        class_name="PipelineActorCritic",
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 256, 128],
        critic_hidden_dims=[1024, 512, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="GroundPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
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
