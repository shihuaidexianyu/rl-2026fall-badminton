"""从零训练的持续保持S0/S1；比赛物理、初始化与执行器沿用已验证实现。"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import ground_command_persistent_terms as terms
from .ground_command_env_cfg import GroundCommandEnvCfg, GroundPolicyObs, GroundTerminationsCfg


@configclass
class PersistentPolicyObs(GroundPolicyObs):
    observation = ObsTerm(func=terms.actor_observation)


@configclass
class PersistentCriticObs(GroundPolicyObs):
    observation = ObsTerm(func=terms.critic_observation)


@configclass
class PersistentObservations:
    policy = PersistentPolicyObs()
    critic = PersistentCriticObs()


@configclass
class PersistentTerminations(GroundTerminationsCfg):
    time_out = DoneTerm(func=terms.sampling_timeout, time_out=True)


@configclass
class PersistentGroundCfg(GroundCommandEnvCfg):
    observations = PersistentObservations()
    terminations = PersistentTerminations()
    hold_windows = ((2., 6.), (6., 20.), (20., 60.))
    hold_window_weights = (1., 0., 0.)
    commands_per_window = 2
    pure_hold_fraction = .2
    pre_command_hold_range = (.5, 3.)
    hold_reward_version = "persistent_rate_v1"
    critic_interface_version = terms.INTERFACE
    implementation_scope = "scratch_persistent_S0_S1_only"
    initial_pose_scale = 0.
    initial_yaw_range = 0.
    action_std_max = .15

    def __post_init__(self):
        super().__post_init__()
        # 包含最长保持和两条移动的保险值；实际采样窗口按计划提前结束。
        self.episode_length_s = 300.
