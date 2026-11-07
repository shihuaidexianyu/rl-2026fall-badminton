"""用户 11-05 确认的 M1-b 后续三条线；新增系数为待验证初值。"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import continuation_terms as ct
from . import l4_terms as l4
from .footwork_env_cfg import FootworkM1bEnvCfg, FootworkM1bRewardsCfg


@configclass
class ContinuationControlCfg(FootworkM1bEnvCfg):
    # M1-b 的功率约束已经练过，不在续训起点重新降到 0.3 倍。
    curriculum = None
    ready_window_init = 0.25
    ready_window_range = (0.25, 0.25)
    sequence_probability = 0.0
    sequence_gaps = (0.2, 0.5, 1.0)
    sequence_distance_budgets = ((0.5, 1.2), (1.0, 1.5), (2.0, 2.0))
    sequence_wait_probability = 0.2


@configclass
class EarlierRewardsCfg(FootworkM1bRewardsCfg):
    # 每球最多 1 分，低于原准备成功事件 2 分；不改功率代价。
    early_ready = RewTerm(func=ct.early_ready_reward, weight=1.0)


@configclass
class ContinuationTimeCfg(ContinuationControlCfg):
    rewards: EarlierRewardsCfg = EarlierRewardsCfg()


@configclass
class SequenceRewardsCfg(EarlierRewardsCfg):
    # 两次均成功另得 1 分，第一段的原奖励照常保留。
    sequence_success = RewTerm(func=ct.sequence_reward, weight=1.0)


@configclass
class ContinuationSequenceCfg(ContinuationTimeCfg):
    rewards: SequenceRewardsCfg = SequenceRewardsCfg()
    sequence_probability = 0.3


@configclass
class SequenceL4TargetRewardsCfg(SequenceRewardsCfg):
    racket_alignment = RewTerm(
        func=l4.racket_alignment_reward,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot_0", body_names=["racket_sweet_spot"]),
            "window": 0.25,
            "sigma_start": 0.3,
            "sigma_end": 0.1,
            "total_steps": 500 * 24,
            "gamma": 0.995,
        },
    )


@configclass
class SequenceL4ControlCfg(ContinuationSequenceCfg):
    """从 Sequence 检查点续训，保持原任务分布和奖励，作为 L4 对照。"""


@configclass
class SequenceL4TargetCfg(ContinuationSequenceCfg):
    """从同一 Sequence 检查点续训，并增加球拍甜区对齐目标。"""

    rewards: SequenceL4TargetRewardsCfg = SequenceL4TargetRewardsCfg()
