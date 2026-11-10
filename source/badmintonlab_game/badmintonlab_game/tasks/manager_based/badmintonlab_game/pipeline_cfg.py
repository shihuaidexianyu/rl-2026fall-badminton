"""v4统一接口，全部分课在同一1ms环境实现。"""
from isaaclab.utils import configclass
from isaaclab.managers import ObservationTermCfg as ObsTerm, EventTermCfg as EventTerm, TerminationTermCfg as DoneTerm
from .ground_command_env_cfg import GroundCommandEnvCfg,GroundPolicyObs
from . import ground_command_terms as base
from . import pipeline_terms as terms

@configclass
class PolicyObs(GroundPolicyObs): observation=ObsTerm(func=terms.actor_observation)
@configclass
class CriticObs(GroundPolicyObs): observation=ObsTerm(func=terms.critic_observation)
@configclass
class Observations:
    policy=PolicyObs()
    critic=CriticObs()
@configclass
class Events: reset_standing=EventTerm(func=terms.reset_standing,mode='reset')
@configclass
class Terminations:
    time_out=DoneTerm(func=terms.timeout,time_out=True)
    fallen=DoneTerm(func=base.fallen)
@configclass
class PipelineCfg(GroundCommandEnvCfg):
    observations=Observations()
    events=Events()
    terminations=Terminations()
    pipeline_lesson=0
    pipeline_replay=False  # 仅S1训练显式开启；正式考试/录像保持单课预注册分布。
    ground_stage=0  # 旧基类只负责分配本体缓冲，新课程完全在PipelineEnv实现。
    ground_distance_range=(.25,.5)
    action_std_max=1.2
    init_noise_std_by_joint=None
    critic_interface_version=terms.INTERFACE
    hold_reward_version='unified_continuous_rate_v4'
    implementation_scope='S0_S6_continuous_legal_impulse'
    evaluation=False
    pipeline_adaptive_curriculum=False
    fixed_hold_s=0.
    exam_windows=()
    force_active=False
    force_hit=False
    noise_override=-1.
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s=300.
        # Pipeline仅读取当前1ms足部力，不消费步法课的腾空时长/三帧力历史。
        # history_length=0使Isaac按data访问懒更新；回报所用球拍接触历史保留。
        self.scene.feet_contact.history_length=0
        self.scene.feet_contact.track_air_time=False
        # 已通过跨reset轨迹及完整PPO对照；其他任务仍沿用自己的执行器后端。
        for actuator in self.scene.robot_0.actuators.values():
            actuator.compute_backend='warp'
