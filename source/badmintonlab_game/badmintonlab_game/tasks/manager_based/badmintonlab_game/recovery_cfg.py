"""独立S0c任务配置；旧课程编号、观测与奖励管理器不变。"""
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm
from .pipeline_cfg import PipelineCfg
from . import recovery_terms


@configclass
class RecoveryEvents:
    reset_standing = EventTerm(func=recovery_terms.reset_standing, mode='reset')


@configclass
class RecoveryCfg(PipelineCfg):
    events = RecoveryEvents()
    pipeline_lesson = 1
    recovery_replay = True
    recovery_window_s = 20
    recovery_no_push = False
    recovery_diagnostics = False
    recovery_wrench_audit = False
    implementation_scope = 'S0c_single_physical_push_with_S0_replay'
    hold_reward_version = 'recovery_event_potential_v1'

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 132.
