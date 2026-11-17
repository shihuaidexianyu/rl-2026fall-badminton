"""RSL-RL adapters for the single-learner training environment (player 0 learns, player 1 stands still).

* ``LearnerVecEnvWrapper`` exposes player 0 of each court as one sample. The observation is the command interface
  (``command_player_cfg``, 103 columns); the layout is written next to every run so the exporter can rebuild it.
* ``LearnerPPO`` bootstraps a rally that the safety timeout cut off with the value of its real final state. RSL-RL's
  own PPO would use the value before the action, because the environment has already moved on to the next rally.
* ``LearnerRunner`` keeps the runner's logging free of NaN for metrics that had no sample in an iteration, and keeps
  the algorithm's learning rate in step with a loaded optimizer.
"""

from __future__ import annotations

import copy
import math

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

# Metrics whose sample count is logged next to the mean (``Count/<key>``), so that "no samples" is not mistaken for
# "perfect" or "diverged".
COUNTED = (
    "Rally/serve_hit",
    "Rally/feed_hit",
    "Rally/feed_land_error_m",
    "Cmd/dv_relative_error",
    "Cmd/hit_time_error_s",
    "Plan/serve_slack_s",
    "Plan/feed_slack_s",
    "Plan/serve_slack_negative",
    "Plan/feed_slack_negative",
    "CommandTask/completion",
    "CommandTask/joint",
    "CommandTask/no_fall",
    "CommandTask/stand_no_fall",
    "CommandTask/normal_position_m",
    "CommandTask/tangent_y_position_m",
    "CommandTask/tangent_z_position_m",
    "CommandTask/plane_angle_deg",
    "CommandTask/normal_velocity_mps",
    "CommandTask/tangent_velocity_mps",
)


def load_actor_initialization(runner, checkpoint: str):
    """Start a new stage with actor weights/statistics only, not the old value function.

    The new runner's critic, critic normalizer, optimizer, adaptive learning
    rate and iteration remain freshly initialized. Actor normalizer statistics
    and learned exploration std are part of the transferable actor interface.
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = saved["model_state_dict"]
    policy = runner.alg.policy
    source_policy = copy.deepcopy(policy)
    source_policy.load_state_dict(source, strict=True)
    current = policy.state_dict()
    transferable = {
        key: value
        for key, value in current.items()
        if key.startswith("actor.") or key.startswith("actor_obs_normalizer.") or key in ("log_std", "std")
    }
    missing = [key for key in transferable if key not in source]
    if missing:
        raise RuntimeError(f"Stage source is missing actor parameters: {missing}")
    for key, value in transferable.items():
        if tuple(source[key].shape) != tuple(value.shape):
            raise RuntimeError(
                f"Actor parameter {key} has shape {tuple(source[key].shape)} in source, {tuple(value.shape)} here"
            )
        transferable[key] = source[key].to(device=value.device, dtype=value.dtype)
    current.update(transferable)
    policy.load_state_dict(current, strict=True)
    runner.current_learning_iteration = 0

    # Check the actual migrated actor before the first PPO update. A later
    # checkpoint cannot prove this because its actor has already changed.
    from tensordict import TensorDict

    device = next(policy.parameters()).device
    generator = torch.Generator(device=device).manual_seed(0)
    inputs = torch.randn(8, policy.actor[0].in_features, device=device, generator=generator)
    observations = {"policy": inputs}
    privileged_dim = policy.critic[0].in_features - inputs.shape[1]
    if privileged_dim:
        observations["privileged"] = torch.zeros(8, privileged_dim, device=device)
    batch = TensorDict(observations, batch_size=[8])
    was_training = policy.training
    source_policy.eval()
    policy.eval()
    with torch.inference_mode():
        expected = source_policy.act_inference(batch)
        actual = policy.act_inference(batch)
    policy.train(was_training)
    max_error = float((actual - expected).abs().max())
    if not torch.isfinite(actual).all() or max_error > 1e-6:
        raise RuntimeError(f"Actor migration changed the actor mean: max abs error {max_error}")
    std_error = float((policy.log_std.detach() - source_policy.log_std.detach()).abs().max())
    if std_error != 0.0:
        raise RuntimeError(f"Actor migration changed the source log_std: max abs error {std_error}")
    return {
        "source": checkpoint,
        "source_iteration": saved.get("iter"),
        "transferred": sorted(transferable),
        "actor_mean_check_samples": 8,
        "actor_mean_check_seed": 0,
        "actor_mean_max_abs_error": max_error,
        "source_action_std": source_policy.log_std.detach().exp().cpu().tolist(),
        "migrated_action_std": policy.log_std.detach().exp().cpu().tolist(),
        "action_log_std_preservation_max_abs_error": std_error,
    }


LEG_JOINT_PARTS = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")


def set_leg_action_std(runner, joint_names, target_std=0.50):
    """Override exactly the 12 named leg action dimensions, preserving actor mean and all other std dimensions."""
    policy = runner.alg.policy
    indices = [index for index, name in enumerate(joint_names) if any(part in name for part in LEG_JOINT_PARTS)]
    if len(joint_names) != policy.log_std.numel() or len(indices) != 12:
        raise RuntimeError(
            f"Expected 23 action joints with 12 named leg dimensions, got {len(joint_names)}/{len(indices)}"
        )
    for part in LEG_JOINT_PARTS:
        if sum(part in name for name in joint_names) != 2:
            raise RuntimeError(f"Expected left/right joint names for {part}: {joint_names}")

    device = policy.log_std.device
    generator = torch.Generator(device=device).manual_seed(0)
    inputs = torch.randn(8, policy.actor[0].in_features, device=device, generator=generator)
    observations = {"policy": inputs}
    privileged_dim = policy.critic[0].in_features - inputs.shape[1]
    if privileged_dim:
        observations["privileged"] = torch.zeros(8, privileged_dim, device=device)
    batch = TensorDict(observations, batch_size=[8])
    was_training = policy.training
    policy.eval()
    with torch.inference_mode():
        before_mean = policy.act_inference(batch)
    source_std = policy.log_std.detach().exp().clone()
    with torch.no_grad():
        policy.log_std[torch.tensor(indices, device=device)] = math.log(target_std)
    with torch.inference_mode():
        after_mean = policy.act_inference(batch)
    policy.train(was_training)
    mean_error = float((after_mean - before_mean).abs().max())
    if not torch.isfinite(after_mean).all() or mean_error > 1e-6:
        raise RuntimeError(f"Leg std override changed actor mean: max abs error {mean_error}")
    after_std = policy.log_std.detach().exp()
    non_leg = [index for index in range(len(joint_names)) if index not in indices]
    if not torch.equal(after_std[non_leg], source_std[non_leg]):
        raise RuntimeError("Leg std initialization changed a non-leg action dimension")
    return {
        "target_leg_std": float(target_std),
        "leg_joint_indices": indices,
        "leg_joint_names": [joint_names[index] for index in indices],
        "source_action_std_by_joint": {name: float(source_std[index]) for index, name in enumerate(joint_names)},
        "action_std_after_override_by_joint": {name: float(after_std[index]) for index, name in enumerate(joint_names)},
        "non_leg_std_unchanged": True,
        "actor_mean_before_after_max_abs_error": mean_error,
    }


def learner_obs_layout(manager, group: str = "player_0", drop_prefix: str = "opponent_") -> dict:
    """Name every column of the group's observation and say which ones the learner keeps.

    The command interface has no ``opponent_*`` term, so all columns are kept; the prefix rule only matters for the
    official 120-D observation.
    """
    names = list(manager.active_terms[group])
    dims = [int(shape[-1]) for shape in manager.group_obs_term_dim[group]]
    full_dim = int(manager.group_obs_dim[group][-1])
    if sum(dims) != full_dim:
        raise ValueError(f"Observation terms add up to {sum(dims)} columns, the group has {full_dim}")
    columns, kept, start = [], [], 0
    for name, dim in zip(names, dims):
        if not name.startswith(drop_prefix):
            columns.extend(range(start, start + dim))
            kept.append({"name": name, "start": len(columns) - dim, "dim": dim})
        start += dim
    return {"group": group, "full_dim": full_dim, "columns": columns, "kept_terms": kept, "dropped_prefix": drop_prefix}


class LearnerVecEnvWrapper(VecEnv):
    """Expose player 0 of each court as one sample; ``num_envs`` equals the number of courts."""

    def __init__(self, env, clip_actions: float | None = None):
        self.env = env
        self.clip_actions = clip_actions
        self.device = self.unwrapped.device
        self.num_envs = self.unwrapped.num_envs
        self.num_actions = self.unwrapped.single_agent_action_dim
        self.max_episode_length = self.unwrapped.max_episode_length
        self.obs_layout = learner_obs_layout(self.unwrapped.observation_manager)
        self.obs_columns = torch.tensor(self.obs_layout["columns"], dtype=torch.long, device=self.device)
        # RSL-RL randomises this at start; rallies end by the rules, so it is only a counter here.
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.curriculum_iteration = 0
        self.rollout_step = 0
        self.num_steps_per_env = 24
        self.env.reset()

    def set_learning_iteration(self, iteration: int):
        """Align time-based curricula after a full same-stage resume."""
        self.curriculum_iteration = int(iteration)
        self.rollout_step = 0
        if hasattr(self.unwrapped, "curriculum_iteration"):
            self.unwrapped.curriculum_iteration = self.curriculum_iteration

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def _learner_obs(self, obs_dict: dict[str, torch.Tensor], privileged: torch.Tensor | None = None) -> TensorDict:
        if privileged is None:
            privileged = self.unwrapped.learner_ball_obs()
        policy = obs_dict["player_0"][:, self.obs_columns]
        if privileged.shape != (self.num_envs, 6):
            raise ValueError(f"Expected privileged ball state {(self.num_envs, 6)}, got {tuple(privileged.shape)}")
        # obs_groups decides whether critic uses policy only (legacy 103-D runs)
        # or policy + privileged (the new 109-D asymmetric critic).
        return TensorDict({"policy": policy, "privileged": privileged}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._learner_obs(self.unwrapped.observation_manager.compute())

    def reset(self):
        obs, extras = self.env.reset()
        return self._learner_obs(obs), extras

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Expected actions {(self.num_envs, self.num_actions)}, got {tuple(actions.shape)}")
        obs, extras = self.env.step(actions)
        done = extras["rally_resolved"] | extras["time_out"]
        extras = {**extras, "time_outs": extras["time_out"]}
        if "final_obs" in extras:
            if "final_privileged" not in extras:
                raise KeyError("A timeout final_obs must include the pre-reset final_privileged critic suffix")
            extras["final_obs"] = self._learner_obs({"player_0": extras["final_obs"]}, extras["final_privileged"])
        self.rollout_step += 1
        if self.rollout_step >= self.num_steps_per_env:
            self.rollout_step = 0
            self.curriculum_iteration += 1
            if hasattr(self.unwrapped, "curriculum_iteration"):
                self.unwrapped.curriculum_iteration = self.curriculum_iteration
        return self._learner_obs(obs), self.unwrapped.reward_buf.clone(), done.long(), extras

    def close(self):
        return self.env.close()


class LearnerPPO(PPO):
    """PPO whose time-out bootstrap uses the final observation of the truncated rally.

    The environment resets a truncated rally inside the step, so the observation it returns belongs to the next
    rally. It passes the real one as ``extras["final_obs"]``; RSL-RL's PPO has no such input and adds
    ``gamma * V(s_t)``, the value before the action.
    """

    bootstrap_sum = 0.0
    bootstrap_count = 0
    """Value added to the reward of truncated rallies since the last ``pop_bootstrap`` (not part of the env reward)."""

    def pop_bootstrap(self) -> tuple[float, int]:
        total, count = self.bootstrap_sum, self.bootstrap_count
        self.bootstrap_sum, self.bootstrap_count = 0.0, 0
        return total, count

    def process_env_step(self, obs, rewards, dones, extras):
        time_outs = extras.get("time_outs")
        if time_outs is None or not bool(time_outs.any()):
            return super().process_env_step(obs, rewards, dones, extras)
        if self.rnd:
            raise NotImplementedError("LearnerPPO does not support RND")
        self.policy.update_normalization(obs)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        final_values = self.policy.evaluate(extras["final_obs"]).squeeze(-1)
        # Only truncated courts count; the other rows of final_obs are already the next rally's observation.
        bootstrap = self.gamma * torch.where(time_outs.bool(), final_values, torch.zeros_like(final_values))
        self.transition.rewards += bootstrap
        self.bootstrap_sum += float(bootstrap.sum())
        self.bootstrap_count += int(time_outs.sum())
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)


class LearnerRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        alg = super()._construct_algorithm(obs)
        # The base class builds the algorithm from the name in the config with eval(); swapping the class afterwards
        # keeps the config in RSL-RL's own format.
        alg.__class__ = LearnerPPO
        return alg

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        infos = super().load(path, load_optimizer, map_location)
        if load_optimizer:
            # The loaded Adam carries the saved rate, but the adaptive schedule starts from this attribute and would
            # overwrite the optimizer's rate with the constructor value at the first update.
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        return infos

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        """Average each metric over the samples of the whole iteration; skip those that had none.

        RSL-RL averages the per-step tensors of a key after concatenating them. A key with no sample in the whole
        iteration then gives NaN, and a key missing from the first step of the iteration is not logged at all.
        """
        parts: dict[str, list[torch.Tensor]] = {}
        for info in locs["ep_infos"]:
            for key, value in info.items():
                value = value if isinstance(value, torch.Tensor) else torch.tensor(value, dtype=torch.float)
                parts.setdefault(key, []).append(value.reshape(-1).to(self.device))
        merged: dict[str, torch.Tensor] = {}
        total, count = self.alg.pop_bootstrap()
        merged["Count/Bootstrap/timeouts"] = torch.tensor([float(count)], device=self.device)
        if count:
            merged["Bootstrap/value_per_timeout"] = torch.tensor([total / count], device=self.device)
        for key, tensors in parts.items():
            values = torch.cat(tensors)
            if key.startswith("EpisodeCount/"):
                # Event counters are emitted for every rollout step, including zeros.
                # Preserve their exact update total instead of averaging them or
                # reporting only the number of terminated episodes as a denominator.
                merged[key] = values.sum().reshape(1)
                continue
            if key in COUNTED or key.startswith(("Movement/", "EpisodeReward/", "Discovery/")):
                merged[f"Count/{key}"] = torch.tensor([float(values.numel())], device=self.device)
            if values.numel() > 0:
                merged[key] = values
        policy = getattr(self.alg, "policy", None)
        if policy is not None and hasattr(policy, "log_std") and hasattr(self, "env"):
            log_std = policy.log_std.detach()
            std = log_std.exp()
            entropy = log_std + 0.5 * math.log(2.0 * math.pi * math.e)
            names = self.env.unwrapped.scene["robot_0"].joint_names
            for index, name in enumerate(names):
                merged[f"Exploration/std/{name}"] = std[index].reshape(1)
                merged[f"Exploration/entropy/{name}"] = entropy[index].reshape(1)
            leg = [index for index, name in enumerate(names) if any(part in name for part in ("Hip", "Knee", "Ankle"))]
            if leg:
                merged["Exploration/leg_std_median"] = std[leg].median().reshape(1)
            merged["Exploration/action_std_min"] = std.min().reshape(1)
            merged["Exploration/action_std_median"] = std.median().reshape(1)
            merged["Exploration/action_std_max"] = std.max().reshape(1)
        super().log({**locs, "ep_infos": [merged] if merged else []}, width, pad)
