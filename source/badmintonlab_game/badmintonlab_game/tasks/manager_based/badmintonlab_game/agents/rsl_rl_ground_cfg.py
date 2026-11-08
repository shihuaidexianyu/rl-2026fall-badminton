"""地面指令诊断PPO配置；实际运行预算必须显式记录。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from .rsl_rl_footwork_cfg import FootworkPPORunnerCfg, _policy


@configclass
class GroundPPORunnerCfg(FootworkPPORunnerCfg):
    experiment_name = "badmintonlab_ground"
    policy = _policy([512, 512, 256, 128])
    policy.class_name = "GroundActorCritic"
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="GroundPPO", value_loss_coef=1., use_clipped_value_loss=True,
        clip_param=.2, entropy_coef=.003, num_learning_epochs=5,
        num_mini_batches=32, learning_rate=.0003, schedule="adaptive",
        gamma=.999, lam=.95, desired_kl=.01, max_grad_norm=1.,
    )


@configclass
class PersistentGroundPPORunnerCfg(GroundPPORunnerCfg):
    experiment_name = "badmintonlab_persistent_ground"
    policy = _policy([512, 512, 256, 128])
    policy.class_name = "PersistentGroundActorCritic"


@configclass
class PipelinePPORunnerCfg(GroundPPORunnerCfg):
    experiment_name = "badmintonlab_pipeline_v4"
    policy = _policy([512, 512, 256, 128])
    policy.class_name = "PipelineActorCritic"
