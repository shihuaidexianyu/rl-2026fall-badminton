"""S0c内部严格稳态准备配置；继承父206/238观测、PPO正则与1ms物理。"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from .pipeline_cfg import PipelineCfg
from .strict_hold_env import reset_standing


@configclass
class StrictHoldEvents:
    reset_standing = EventTerm(func=reset_standing, mode='reset')


@configclass
class StrictHoldCfg(PipelineCfg):
    events = StrictHoldEvents()
    pipeline_lesson = 1
    strict_hold_replay = True
    recovery_replay = False  # 仅供复用冻结安装器；训练回放使用strict_hold_replay。
    recovery_diagnostics = False
    strict_hold_window_s = 20
    strict_hold_diagnostics = False
    implementation_scope = 'S0c_internal_strict_hold_preparation_no_safe_promotion'
    hold_reward_version = 'strict_hold_margin_potential_v1'

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 132.
