"""RSL-RL adapters for the single-learner training environment (player 0 learns, player 1 stands still).

* ``LearnerVecEnvWrapper`` exposes player 0 of each court as one sample. The observation is the command interface
  (``command_player_cfg``, 103 columns); the layout is written next to every run so the exporter can rebuild it.
* ``LearnerPPO`` bootstraps a rally that the safety timeout cut off with the value of its real final state. RSL-RL's
  own PPO would use the value before the action, because the environment has already moved on to the next rally.
* ``LearnerRunner`` keeps the runner's logging free of NaN for metrics that had no sample in an iteration, and keeps
  the algorithm's learning rate in step with a loaded optimizer.
"""

from __future__ import annotations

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
)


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
        self.env.reset()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    def seed(self, seed: int = -1):
        return self.unwrapped.seed(seed)

    def _learner_obs(self, obs_dict: dict[str, torch.Tensor]) -> TensorDict:
        return TensorDict({"policy": obs_dict["player_0"][:, self.obs_columns]}, batch_size=[self.num_envs])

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
            extras["final_obs"] = self._learner_obs({"player_0": extras["final_obs"]})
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
            if key in COUNTED:
                merged[f"Count/{key}"] = torch.tensor([float(values.numel())], device=self.device)
            if values.numel() > 0:
                merged[key] = values
        super().log({**locs, "ep_infos": [merged] if merged else []}, width, pad)
