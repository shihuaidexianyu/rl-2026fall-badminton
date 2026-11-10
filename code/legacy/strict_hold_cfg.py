"""S0c内部严格稳态准备配置；继承父206/238观测、PPO正则与1ms物理。"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from badmintonlab_game.config import PipelineCfg
from .strict_hold_env import reset_standing


@configclass
class StrictHoldEvents:
    reset_standing = EventTerm(func=reset_standing, mode='reset')


@configclass
class StrictHoldCfg(PipelineCfg):
    events = StrictHoldEvents()
    pipeline_lesson = 1
    strict_hold_replay = True
    strict_hold_window_s = 20

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 132.
