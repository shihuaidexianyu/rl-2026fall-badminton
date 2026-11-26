"""PPO runner configurations for the clean-sheet T1 be2e pipeline (plan_ac.md §3.4 & §5)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class Be2eActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "Be2eActorCritic"
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = (512, 512, 256)
    critic_hidden_dims: list[int] = (512, 512, 256)
    activation: str = "elu"
    init_noise_std: float = 0.14
    noise_std_type: str = "log"
    actor_split: str | None = None
    """Name in ``be2e.obs_layout.ACTOR_SPLITS`` for a two-branch actor whose body branch never sees that group's
    joint and racket observations; None keeps the single MLP. train.py sets it from the init/resume checkpoint."""


@configclass
class Be2ePPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "Be2ePPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.001
    num_learning_epochs: int = 4
    num_mini_batches: int = 16
    learning_rate: float = 1.0e-4
    critic_learning_rate: float = 3.0e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_kl: float = 0.03
    # 1e-5 left no room below: the full_v4 polish sat at the floor for all 200 iterations.
    min_actor_lr: float = 1.0e-6
    max_actor_lr: float = 2.0e-4
    max_grad_norm: float = 1.0
    critic_unfreeze_ev: float = 0.85
    critic_warmup_max_iterations: int = 0
    critic_unfreeze_patience: int = 2
    actor_warmup_iterations: int = 0


@configclass
class Be2eHitPPOAlgorithmCfg(Be2ePPOAlgorithmCfg):
    """Stage 2 transfer PPO tuned for 98 GB RTX PRO 6000 (32k envs x 24 steps, 8 epochs x 32 MB)."""

    entropy_coef: float = 0.0015
    num_learning_epochs: int = 8
    num_mini_batches: int = 32
    learning_rate: float = 1.0e-4
    critic_learning_rate: float = 3.0e-4
    desired_kl: float = 0.015
    max_kl: float = 0.04
    max_actor_lr: float = 1.0e-3
    critic_unfreeze_ev: float = 0.85
    critic_warmup_max_iterations: int = 30
    critic_unfreeze_patience: int = 2
    actor_warmup_iterations: int = 15


@configclass
class Be2eHitPolishPPOAlgorithmCfg(Be2eHitPPOAlgorithmCfg):
    """Stage 2B 1 ms Sim2Sim + 3-phase motor-power grace polish PPO (low entropy for crisp sweet-spot control)."""

    entropy_coef: float = 0.0002
    desired_kl: float = 0.012
    max_kl: float = 0.030
    critic_warmup_max_iterations: int = 20
    actor_warmup_iterations: int = 10


@configclass
class Be2eLocoReadyPPOAlgorithmCfg(Be2ePPOAlgorithmCfg):
    """Stage 1.5 fine-tune from a seed loaded actor-only: fit the fresh Critic before the Actor moves.

    Without a warmup the first update follows an untrained Critic (iteration-0 KL 4-6 against a 0.01 target).
    Entropy matches the Nov 20 1 ms polish the seed came from.
    """

    entropy_coef: float = 0.0005
    critic_unfreeze_ev: float = 0.85
    critic_warmup_max_iterations: int = 30
    critic_unfreeze_patience: int = 2
    actor_warmup_iterations: int = 15


@configclass
class Be2eLocoPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    logger: str = "console"
    num_steps_per_env = 24
    max_iterations = 4000
    save_interval = 200
    experiment_name = "t1_be2e"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None  # env applies the uniform 0.5 rad contract; PPO scores raw Gaussian actions
    policy = Be2eActorCriticCfg()
    algorithm = Be2ePPOAlgorithmCfg()


@configclass
class Be2eHitPPORunnerCfg(Be2eLocoPPORunnerCfg):
    max_iterations = 6000
    save_interval = 100
    experiment_name = "t1_be2e_hit"
    algorithm = Be2eHitPPOAlgorithmCfg()


@configclass
class Be2eHitPolishPPORunnerCfg(Be2eHitPPORunnerCfg):
    max_iterations = 500
    save_interval = 100
    algorithm = Be2eHitPolishPPOAlgorithmCfg()


@configclass
class Be2eHit2CPPOAlgorithmCfg(Be2eHitPPOAlgorithmCfg):
    """Stage 2C Precision Skill-Ladder PPO (low entropy for crisp aiming + steady stride progression)."""

    entropy_coef: float = 0.0001
    num_learning_epochs: int = 5
    num_mini_batches: int = 16
    learning_rate: float = 1.8e-4
    critic_learning_rate: float = 5.0e-4
    desired_kl: float = 0.014
    max_kl: float = 0.035
    max_actor_lr: float = 5.0e-4
    critic_warmup_max_iterations: int = 12
    actor_warmup_iterations: int = 6


@configclass
class Be2eSprintPPOAlgorithmCfg(Be2ePPOAlgorithmCfg):
    """Fast high-throughput PPO for the 5 ms pure-sprint speed-ceiling probe."""

    entropy_coef: float = 0.002
    num_learning_epochs: int = 5
    num_mini_batches: int = 16
    learning_rate: float = 5.0e-4
    critic_learning_rate: float = 1.0e-3
    desired_kl: float = 0.025
    max_kl: float = 0.060
    max_actor_lr: float = 1.5e-3
    critic_warmup_max_iterations: int = 10
    actor_warmup_iterations: int = 5


@configclass
class Be2eSprintPPORunnerCfg(Be2eLocoPPORunnerCfg):
    max_iterations = 400
    save_interval = 100
    algorithm = Be2eSprintPPOAlgorithmCfg()


@configclass
class Be2eHit2CPPORunnerCfg(Be2eHitPPORunnerCfg):
    max_iterations = 500
    save_interval = 50
    algorithm = Be2eHit2CPPOAlgorithmCfg()


@configclass
class Be2eLocoReadyPPORunnerCfg(Be2eLocoPPORunnerCfg):
    algorithm = Be2eLocoReadyPPOAlgorithmCfg()
