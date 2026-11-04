"""步法训练的 PPO 配置。两条对照线只在策略网络大小（以及环境里的观测是否带历史）上不同，价值网络相同。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def _policy(actor_hidden_dims: list[int]) -> RslRlPpoActorCriticCfg:
    return RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # 训练脚本会按 env_cfg.init_noise_std_by_joint 逐关节改写
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=actor_hidden_dims,
        critic_hidden_dims=[1024, 512, 256],
        activation="elu",
    )


@configclass
class FootworkPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 250
    experiment_name = "badmintonlab_footwork"
    # 策略网络只看提交用的观测；价值网络另看特权信息（不进提交的模型）
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = _policy([512, 512, 256, 128])
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class FootworkSmallPPORunnerCfg(FootworkPPORunnerCfg):
    """对照组：策略网络与上游基线相同（512-256-128）。"""

    policy = _policy([512, 256, 128])


@configclass
class AmpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """AMP-PPO 的参数，含义见 amp/amp_ppo.py。"""

    class_name: str = "AMPPPO"
    amp_motion_dir: str | None = None  # 默认用任务目录下的 data/t1
    amp_motion_patterns: list[str] = ["Idle_*_FINAL.npz", "*_step_*_FINAL.npz"]  # 站立 2 段、八方向步法 8 段
    amp_reward_dt: float = 0.02
    amp_hidden_dims: list[int] = [512, 256]
    amp_learning_rate: float = 1.0e-4
    amp_style_reward_weight: float = 1.0
    amp_reward_clip: float = 1.0
    amp_policy_samples_per_step: int = 256
    amp_batch_size: int = 2048
    # 课程组原版每 16 轮才更新一次判别器，那是给已经练好的击球策略做微调用的；从头训练时判别器要跟上策略
    amp_discriminator_updates: int = 4
    amp_discriminator_update_interval: int = 1
    amp_replay_rollouts: int = 8
    amp_expert_noise_std: float = 0.02
    amp_gradient_penalty: float = 10.0
    amp_logit_regularization: float = 0.001


@configclass
class FootworkAmpPPORunnerCfg(FootworkPPORunnerCfg):
    """在建议的网络结构上加 AMP 风格奖励。"""

    algorithm = AmpPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class LcpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """LCP-PPO：PPO 加策略对观测的梯度惩罚，含义见 lcp_ppo.py。"""

    class_name: str = "LCPPPO"
    lcp_coef: float = 0.001
    ramp_k0: float = 0.3
    """系数爬升的起点（Hwangbo 课程，和 L2 平滑项相同）。"""
    ramp_kd: float = 0.997


@configclass
class FootworkLcpPPORunnerCfg(FootworkPPORunnerCfg):
    """L2 的 LCP 对照线（doc/12 §4 L2）：网络和其余参数同步法训练，只多一项梯度惩罚。"""

    algorithm = LcpPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        lcp_coef=0.001,
    )
