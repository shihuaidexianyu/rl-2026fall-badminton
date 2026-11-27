"""PPO runner configurations for ``be2e_v2`` Stage 2A (MultiCriticActorCritic + MultiCriticPPO)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class V2MultiCriticActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "MultiCriticActorCritic"
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = (512, 256, 256)
    critic_hidden_dims: list[int] = (512, 256, 256)
    activation: str = "elu"
    init_noise_std: float = 0.30
    noise_std_type: str = "log"
    num_critics: int = 3
    head_names: tuple[str, ...] = ("task", "attractor", "reg")


@configclass
class V2MultiCriticPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "MultiCriticPPO"
    num_critics: int = 3
    head_names: tuple[str, ...] = ("task", "attractor", "reg")
    head_gammas: tuple[float, ...] = (0.99, 0.98, 0.98)
    head_adv_weights: tuple[float, ...] = (1.0, 0.50, 0.06)
    head_value_loss_weights: tuple[float, ...] = (1.0, 1.0, 1.0)
    min_adv_std: float = 1e-3

    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.002
    num_learning_epochs: int = 5
    num_mini_batches: int = 16
    learning_rate: float = 3.0e-4
    critic_learning_rate: float = 8.0e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.025
    max_kl: float = 0.06
    min_actor_lr: float = 1.0e-5
    max_actor_lr: float = 1.0e-3
    max_grad_norm: float = 1.0
    critic_unfreeze_ev: float = 0.80
    critic_warmup_max_iterations: int = 8
    critic_unfreeze_patience: int = 2
    actor_warmup_iterations: int = 5


@configclass
class V2Stage2AFastPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    logger: str = "console"
    num_steps_per_env = 24
    max_iterations = 1200
    save_interval = 100
    experiment_name = "t1_be2e_v2_s2a"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None
    policy = V2MultiCriticActorCriticCfg()
    algorithm = V2MultiCriticPPOAlgorithmCfg()


@configclass
class V2Stage2APolishAlgorithmCfg(V2MultiCriticPPOAlgorithmCfg):
    head_adv_weights: tuple[float, ...] = (1.0, 0.60, 0.08)
    num_learning_epochs: int = 4
    entropy_coef: float = 0.0010
    learning_rate: float = 1.5e-4
    critic_learning_rate: float = 4.0e-4
    desired_kl: float = 0.015
    max_kl: float = 0.038
    max_actor_lr: float = 5.0e-4
    critic_unfreeze_ev: float = 0.80
    critic_warmup_max_iterations: int = 12
    actor_warmup_iterations: int = 6


@configclass
class V2Stage2APolishPPORunnerCfg(V2Stage2AFastPPORunnerCfg):
    max_iterations = 400
    save_interval = 100
    algorithm = V2Stage2APolishAlgorithmCfg()


@configclass
class V2Stage2BAlgorithmCfg(V2MultiCriticPPOAlgorithmCfg):
    head_adv_weights: tuple[float, ...] = (1.0, 0.35, 0.05)
    num_learning_epochs: int = 4
    num_mini_batches: int = 16
    entropy_coef: float = 0.0025
    learning_rate: float = 2.5e-4
    critic_learning_rate: float = 6.0e-4
    desired_kl: float = 0.02
    max_kl: float = 0.05
    max_actor_lr: float = 8.0e-4
    critic_warmup_max_iterations: int = 10
    actor_warmup_iterations: int = 6


@configclass
class V2Stage2BPPORunnerCfg(V2Stage2AFastPPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 100
    experiment_name = "t1_be2e_v2_s2b"
    algorithm = V2Stage2BAlgorithmCfg()


@configclass
class V2Stage2CActorCriticCfg(V2MultiCriticActorCriticCfg):
    """Compact 25-D residual adapter actor + high-capacity 3-head critic for dual-frozen Stage 2C."""

    actor_hidden_dims: list[int] = (256, 256)
    critic_hidden_dims: list[int] = (512, 256, 256)
    init_noise_std: float = 0.25


@configclass
class V2Stage2CAlgorithmCfg(V2Stage2BAlgorithmCfg):
    """Task-prioritized Multi-Critic PPO for Stage 2C dual-frozen whole-body residual co-adaptation."""

    head_adv_weights: tuple[float, ...] = (1.0, 0.15, 0.03)
    num_learning_epochs: int = 4
    num_mini_batches: int = 16
    entropy_coef: float = 0.0005
    learning_rate: float = 1.5e-4
    critic_learning_rate: float = 5.0e-4
    desired_kl: float = 0.015
    max_kl: float = 0.04
    min_actor_lr: float = 1.0e-5
    max_actor_lr: float = 3.0e-4
    critic_warmup_max_iterations: int = 10
    actor_warmup_iterations: int = 5


@configclass
class V2Stage2CPPORunnerCfg(V2Stage2BPPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 250
    save_interval = 50
    experiment_name = "t1_be2e_v2_s2c"
    policy = V2Stage2CActorCriticCfg()
    algorithm = V2Stage2CAlgorithmCfg()
