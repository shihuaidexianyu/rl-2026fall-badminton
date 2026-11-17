"""Actor/critic network shape shared by PPO training and simulator-free BC (TODO §3.1-§3.2)."""

POLICY_KWARGS = {
    "init_noise_std": 0.3,  # action units are ~1-1.6 rad of target; 1.0 would fling the robot
    "noise_std_type": "log",
    "actor_obs_normalization": True,
    "critic_obs_normalization": True,
    "actor_hidden_dims": [512, 256, 128],
    "critic_hidden_dims": [512, 256, 128],
    "activation": "elu",
}
