"""地面指令环境的首批实现：S0/S1；后续阶段未验收时拒绝启动。"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import create_badminton_court

from . import ground_command_terms as gt
from . import mdp
from .footwork_env_cfg import FootworkEnvCfg
from . import mdp_footwork as fw


@configclass
class GroundPolicyObs(ObsGroup):
    observation = ObsTerm(func=gt.actor_observation)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class GroundCriticObs(GroundPolicyObs):
    observation = ObsTerm(func=gt.critic_observation)


@configclass
class GroundObservationsCfg:
    policy = GroundPolicyObs()
    critic = GroundCriticObs()


@configclass
class GroundEventsCfg:
    reset_standing = EventTerm(func=gt.reset_standing, mode="reset")


@configclass
class GroundRewardsCfg:
    task = RewTerm(func=gt.task_reward, weight=1.)
    upright = RewTerm(func=mdp.flat_orientation_l2, weight=-1., params={"asset_cfg": SceneEntityCfg("robot_0")})
    power = RewTerm(func=fw.normalized_power, weight=-1.5, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-.05)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2., params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])})
    racket_ground = RewTerm(func=mdp.racket_ground_support_penalty, weight=-2., params={
        "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
        "force_threshold": 3., "force_scale": 10., "max_penalty": 1.})


@configclass
class GroundTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    fallen = DoneTerm(func=gt.fallen)
    completed = DoneTerm(func=gt.completed, time_out=False)


@configclass
class GroundCommandEnvCfg(FootworkEnvCfg):
    observations = GroundObservationsCfg()
    events = GroundEventsCfg()
    rewards = GroundRewardsCfg()
    terminations = GroundTerminationsCfg()
    curriculum = None
    ground_stage = 0
    ground_distance_range = (.25, .5)
    ground_distance_short_mix = 0.
    initial_yaw_range = math.pi / 12
    initial_pose_scale = 1.
    hold_time_range = (2., 6.)
    s0_start_angular_weight = 0.
    action_std_min = .02
    action_std_max = .15
    hold_reward_version = "dense_v1"
    critic_interface_version = "hold_history_v1"
    evaluation = False
    task_scale = 1.
    implementation_scope = "S0_S1_revised_curriculum_only"

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.
        # 32768场景初始化实测需>=360448个patch；这是内存容量，不改变接触物理。
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
        # 覆盖FootworkEnvCfg跳过Collision的旧行为，使用官方相同的资产配置。
        for name, asset in create_badminton_court(self.court).items():
            setattr(self.scene, name, asset)
