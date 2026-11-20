"""PPO starting configuration (TODO §3.3)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from badmintonlab_game.skill.network import POLICY_KWARGS


@configclass
class SkillPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 200
    experiment_name = "t1_skill"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None  # the env applies the soft-limit contract; PPO must keep a_raw
    policy = RslRlPpoActorCriticCfg(class_name="ClippedActorCritic", **POLICY_KWARGS)
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="TerminalBootstrapPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class JointPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    critic_warmup_iterations: int = 0
    """Iterations at the start that train only the critic (see ``TaskBalancedPPO``)."""


@configclass
class SkillJointPPORunnerCfg(SkillPPORunnerCfg):
    """Joint footwork + swing continuation: per-task advantage normalisation, fixed small learning rate.

    The adaptive schedule keys on the KL of one global batch and drifts up when a task's actor is nearly frozen; the
    mixed batch here has five tasks at very different reward scales, so the step size is held at 1e-4."""

    max_iterations = 6000
    algorithm = JointPPOAlgorithmCfg(
        class_name="TaskBalancedPPO",
        critic_warmup_iterations=10,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
