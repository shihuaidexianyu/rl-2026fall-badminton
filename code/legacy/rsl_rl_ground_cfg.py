"""地面指令诊断PPO配置；实际运行预算必须显式记录。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from badmintonlab_game.config import PipelinePPORunnerCfg as PipelinePPORunnerCfg

from .rsl_rl_footwork_cfg import FootworkPPORunnerCfg, _policy


@configclass
class GroundPPORunnerCfg(FootworkPPORunnerCfg):
    experiment_name = "badmintonlab_ground"
    policy = _policy([512, 512, 256, 128])
    policy.class_name = "GroundActorCritic"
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


@configclass
class PersistentGroundPPORunnerCfg(GroundPPORunnerCfg):
    experiment_name = "badmintonlab_persistent_ground"
    policy = _policy([512, 512, 256, 128])
    policy.class_name = "PersistentGroundActorCritic"
