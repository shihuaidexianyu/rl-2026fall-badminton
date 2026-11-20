"""PPO side of the action contract and the truncated-episode bootstrap (TODO §1.3, §2.4).

* RSL-RL's PPO already stores the *sampled* action and its log-prob before the env
  sees it, so ``a_raw`` (not the clipped ``a_sent``) is what ratios are computed on.
  The env clips internally; the wrapper must therefore never clip or rescale.
* Stock RSL-RL bootstraps time-outs with V(s_t).  :class:`TerminalBootstrapPPO`
  instead evaluates the critic on the pre-reset ``obs_{t+1}`` (``terminal_obs``).
"""

from __future__ import annotations

import gymnasium as gym
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict


class TerminalBootstrapPPO(PPO):
    """PPO whose truncation bootstrap uses the critic value of the true terminal observation."""

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        terminal = extras.get("terminal_obs")
        time_outs = extras.get("time_outs")
        if terminal is not None and time_outs is not None:
            mask = time_outs.to(self.device).bool()
            if mask.any():
                ids = mask.nonzero(as_tuple=False).squeeze(-1)
                term = TensorDict({key: value[ids] for key, value in terminal.items()}, batch_size=[len(ids)])
                value = self.policy.evaluate(term).squeeze(-1)
                rewards = rewards.clone()
                rewards[ids] += self.gamma * value
            extras = {key: value for key, value in extras.items() if key not in ("time_outs", "terminal_obs")}
        super().process_env_step(obs, rewards, dones, extras)


def normalize_by_group(advantages: torch.Tensor, groups: torch.Tensor, min_count: int = 32) -> torch.Tensor:
    """Zero-mean unit-std advantages inside each group (task); ``advantages`` is ``(T, N, 1)``, ``groups`` ``(T, N)``.

    One global normalisation lets the task with the largest reward scale set the step direction for everyone.  A
    group with fewer than ``min_count`` samples keeps the global normalisation."""
    flat = advantages.reshape(-1)
    out = (flat - flat.mean()) / (flat.std() + 1e-8)
    ids = groups.reshape(-1)
    for group in ids.unique():
        mask = ids == group
        if int(mask.sum()) >= min_count:
            a = flat[mask]
            out[mask] = (a - a.mean()) / (a.std() + 1e-8)
    return out.reshape(advantages.shape)


class TaskBalancedPPO(TerminalBootstrapPPO):
    """:class:`TerminalBootstrapPPO` with advantages normalised per task (``extras["task_id"]`` of every step).

    ``critic_warmup_iterations``: for that many PPO iterations the advantages and the entropy bonus are zero, so only
    the critic learns.  A policy initialised by behaviour cloning comes with a random critic; its advantages would be
    noise and would push a good actor away.  With a zero advantage the clipped surrogate has exactly zero gradient, and
    Adam does not move parameters whose gradient is exactly zero, so the actor is unchanged (an entropy bonus alone
    would still move ``log_std`` by about the learning rate per step)."""

    def __init__(self, *args, critic_warmup_iterations: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._task_ids: list[torch.Tensor] = []
        self.critic_warmup_iterations = critic_warmup_iterations
        self._entropy_coef = self.entropy_coef
        self._iterations_seen = 0

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        task = extras.get("task_id")
        if task is not None:
            self._task_ids.append(task.to(self.device).clone())
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs: TensorDict) -> None:
        last_values = self.policy.evaluate(obs).detach()
        grouped = len(self._task_ids) == self.storage.num_transitions_per_env
        self.storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=not grouped)
        if grouped:
            self.storage.advantages = normalize_by_group(self.storage.advantages, torch.stack(self._task_ids))
        self._task_ids.clear()
        warming = self._iterations_seen < self.critic_warmup_iterations
        if warming:
            self.storage.advantages = torch.zeros_like(self.storage.advantages)
        self.entropy_coef = 0.0 if warming else self._entropy_coef
        self._iterations_seen += 1


OBS_CLIP = 5.0
"""Normalised observations are clipped to +-5 (T1 plan §3: 归一化后的连续量初始限幅到 ±5)."""


class ClippedActorCritic(ActorCritic):
    """ActorCritic whose normalised actor/critic inputs are clipped to ``+-OBS_CLIP``.

    A field that was constant during one stage (e.g. the goto time-left during velocity-only
    training) has a near-zero running std; without the clip its new values in the next stage
    normalise to +-hundreds and saturate the network.
    """

    def act(self, obs, **kwargs):
        x = self.actor_obs_normalizer(self.get_actor_obs(obs)).clamp(-OBS_CLIP, OBS_CLIP)
        self._update_distribution(x)
        return self.distribution.sample()

    def act_inference(self, obs):
        x = self.actor_obs_normalizer(self.get_actor_obs(obs)).clamp(-OBS_CLIP, OBS_CLIP)
        out = self.actor(x)
        return out[..., 0, :] if self.state_dependent_std else out

    def evaluate(self, obs, **kwargs):
        x = self.critic_obs_normalizer(self.get_critic_obs(obs)).clamp(-OBS_CLIP, OBS_CLIP)
        return self.critic(x)


def install_ppo_classes() -> None:
    """Expose custom classes to ``OnPolicyRunner``'s ``eval(class_name)``."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.TerminalBootstrapPPO = TerminalBootstrapPPO
    runner_module.TaskBalancedPPO = TaskBalancedPPO
    runner_module.ClippedActorCritic = ClippedActorCritic


class SkillVecEnv(VecEnv):
    """RSL-RL interface for :class:`T1SkillEnv`; passes ``a_raw`` through untouched."""

    def __init__(self, env: gym.Env):
        self.env = env
        base = env.unwrapped
        self.num_envs = base.num_envs
        self.num_actions = base.cfg.action_space
        self.max_episode_length = base.max_episode_length
        self.device = base.device
        self.env.reset()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        return self.unwrapped.seed(seed)

    @staticmethod
    def _td(obs: dict, n: int) -> TensorDict:
        return TensorDict(dict(obs), batch_size=[n])

    def get_observations(self) -> TensorDict:
        return self._td(self.unwrapped._get_observations(), self.num_envs)

    def reset(self):
        obs, extras = self.env.reset()
        return self._td(obs, self.num_envs), extras

    def step(self, actions: torch.Tensor):
        obs, rewards, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).long()
        extras["time_outs"] = truncated
        return self._td(obs, self.num_envs), rewards, dones, extras

    def close(self):
        return self.env.close()


def save_checkpoint(runner, path: str, infos: dict | None = None) -> None:
    """``OnPolicyRunner.save`` without the logger (it fails for runners built with ``log_dir=None``)."""
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": runner.alg.policy.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "iter": 0,
            "infos": infos,
        },
        path,
    )
