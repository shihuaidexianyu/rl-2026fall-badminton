"""真实接触的指令执行课程；球、拍、执行器及物理步长沿用比赛。"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp, player_cfg
from . import strike_terms as st
from .footwork_env_cfg import FootworkEnvCfg, FootworkEventsCfg, FootworkTerminationsCfg
from . import mdp_footwork as fw
from .strike_curriculum import STAGES


@configclass
class StrikeCriticCfg(player_cfg.StrikeObsCfg):
    execution_state = ObsTerm(func=st.critic_extra)


@configclass
class StrikeObservationsCfg:
    policy: player_cfg.StrikeObsCfg = player_cfg.StrikeObsCfg()
    critic: StrikeCriticCfg = StrikeCriticCfg()


@configclass
class StrikeRewardsCfg:
    progress = RewTerm(func=st.approach, weight=1.0)
    position = RewTerm(func=st.body_target, weight=0.5)
    racket_position = RewTerm(func=st.racket_target, weight=2.0)
    racket_velocity = RewTerm(func=st.racket_velocity, weight=0.25)
    hit = RewTerm(func=st.hit_reward, weight=8.0)
    execution = RewTerm(func=st.execution_reward, weight=8.0)
    old_success = RewTerm(func=st.old_success, weight=5.0)
    fall = RewTerm(func=st.fell, weight=-15.0)
    upright = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot_0")})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    power = RewTerm(
        func=fw.normalized_power, weight=-1.5, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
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
class StrikeTerminationsCfg(FootworkTerminationsCfg):
    completed = DoneTerm(func=st.finished, time_out=True)


@configclass
class StrikeEnvCfg(FootworkEnvCfg):
    observations: StrikeObservationsCfg = StrikeObservationsCfg()
    rewards: StrikeRewardsCfg = StrikeRewardsCfg()
    events: FootworkEventsCfg = FootworkEventsCfg()
    terminations: StrikeTerminationsCfg = StrikeTerminationsCfg()
    curriculum = None
    stage = 0
    direction_step = -1  # -1为原完整课；0..3为固定方向到±37°的小课
    old_probability = 0.30
    recovery_s = 0.7
    drop_flight_s = 0.23
    contact_threshold = 1.0  # 与当前对战训练命中检测相同
    evaluation = False

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 6.0
        self.events.reset_player_0_joints = player_cfg.StrikeEventsCfg().reset_player_0_joints
        self.events.reset_player_0_joints.params["spread"] = STAGES[self.stage]["pose"]
        self.events.reset_player_0_root.params["canonical_pose_range"] = {
            "x": (-3.45, -3.45),
            "y": (0.45, 0.45),
            "z": (0.0, 0.0),
            "roll": (-0.01, 0.01),
            "pitch": (-0.01, 0.01),
            "yaw": (-STAGES[self.stage]["yaw"], STAGES[self.stage]["yaw"]),
        }
