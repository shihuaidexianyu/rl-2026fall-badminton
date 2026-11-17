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


def install_ppo_classes() -> None:
    """Expose custom classes to ``OnPolicyRunner``'s ``eval(class_name)``."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.TerminalBootstrapPPO = TerminalBootstrapPPO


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
