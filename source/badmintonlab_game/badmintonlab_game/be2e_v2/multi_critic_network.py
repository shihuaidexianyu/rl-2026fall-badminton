"""Multi-head Asymmetric Actor-Critic network (fixed physical scaling, 3 independent Value Heads)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
from torch.distributions import Normal

from badmintonlab_game.be2e.network import build_ln_mlp

DEFAULT_HEAD_NAMES: tuple[str, ...] = ("task", "attractor", "reg")


class MultiCriticActorCritic(ActorCritic):
    """LayerNorm MLP Actor paired with ``K`` independent Critic Value Heads.

    * Zero ``EmpiricalNormalization`` (inputs use fixed physical scaling).
    * Per-action-dim ``min_log_std`` and ``max_log_std`` clamp bounds.
    * Removes unused single-head ``self.critic`` from base ``ActorCritic`` so ``parameters()``
      and ``state_dict()`` contain no dead parameters.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 256),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 256),
        activation: str = "elu",
        init_noise_std: float = 0.30,
        noise_std_type: str = "log",
        init_std_per_joint: list[float] | None = None,
        min_std_per_joint: list[float] | None = None,
        max_std_per_joint: list[float] | None = None,
        num_critics: int = 3,
        head_names: tuple[str, ...] = DEFAULT_HEAD_NAMES,
        **kwargs: Any,
    ) -> None:
        if len(head_names) != num_critics:
            raise ValueError(f"len(head_names)={len(head_names)} != num_critics={num_critics}")
        super().__init__(
            obs=obs,
            obs_groups=obs_groups,
            num_actions=num_actions,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            activation=activation,
            init_noise_std=init_noise_std,
            noise_std_type="log",
            state_dependent_std=False,
        )
        # Drop single-head base critic so it holds zero unused parameters.
        if hasattr(self, "critic"):
            delattr(self, "critic")

        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        num_critic_obs = sum(obs[g].shape[-1] for g in obs_groups["critic"])
        self.num_critics = int(num_critics)
        self.head_names = tuple(head_names)
        self._activation = activation
        self.actor = build_ln_mlp(num_actor_obs, num_actions, actor_hidden_dims, activation)
        critics = []
        for _ in range(self.num_critics):
            head = build_ln_mlp(num_critic_obs, 1, critic_hidden_dims, activation)
            nn.init.orthogonal_(head[-1].weight, gain=1.0)
            nn.init.zeros_(head[-1].bias)
            critics.append(head)
        self.critics = nn.ModuleList(critics)

        init_s = (
            torch.tensor(init_std_per_joint, dtype=torch.float32)
            if init_std_per_joint is not None
            else torch.full((num_actions,), float(init_noise_std), dtype=torch.float32)
        )
        min_s = (
            torch.tensor(min_std_per_joint, dtype=torch.float32)
            if min_std_per_joint is not None
            else torch.full((num_actions,), 0.03, dtype=torch.float32)
        )
        max_s = (
            torch.tensor(max_std_per_joint, dtype=torch.float32)
            if max_std_per_joint is not None
            else torch.full((num_actions,), 0.65, dtype=torch.float32)
        )
        if init_s.shape != (num_actions,) or min_s.shape != (num_actions,) or max_s.shape != (num_actions,):
            raise ValueError(f"Per-joint std lists must have length {num_actions}")
        self.register_buffer("min_log_std", min_s.clamp_min(1e-4).log())
        self.register_buffer("max_log_std", max_s.clamp_min(1e-4).log())
        with torch.no_grad():
            self.log_std.copy_(init_s.clamp_min(1e-4).log())
            self.clamp_log_std_()

    def set_std_bounds(
        self,
        init_std: list[float] | torch.Tensor | None,
        min_std: list[float] | torch.Tensor,
        max_std: list[float] | torch.Tensor,
        reset_log_std: bool = False,
    ) -> None:
        dev = self.log_std.device
        self.min_log_std.copy_(torch.as_tensor(min_std, device=dev, dtype=torch.float32).clamp_min(1e-4).log())
        self.max_log_std.copy_(torch.as_tensor(max_std, device=dev, dtype=torch.float32).clamp_min(1e-4).log())
        if reset_log_std and init_std is not None:
            with torch.no_grad():
                self.log_std.copy_(torch.as_tensor(init_std, device=dev, dtype=torch.float32).clamp_min(1e-4).log())
        self.clamp_log_std_()

    @torch.no_grad()
    def clamp_log_std_(self) -> None:
        self.log_std.data.copy_(torch.maximum(torch.minimum(self.log_std.data, self.max_log_std), self.min_log_std))

    def actor_parameters(self) -> list[nn.Parameter]:
        return [*self.actor.parameters(), self.log_std]

    def critic_parameters(self) -> list[nn.Parameter]:
        return list(self.critics.parameters())

    def _update_distribution(self, obs: torch.Tensor) -> None:
        mean = self.actor(obs)
        log_std = torch.maximum(torch.minimum(self.log_std, self.max_log_std), self.min_log_std)
        std = torch.exp(log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        self._update_distribution(self.get_actor_obs(obs))
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        return self.actor(self.get_actor_obs(obs))

    def evaluate(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        """Evaluate all ``K`` independent critic heads -> shape ``(N, K)``."""
        x = self.get_critic_obs(obs)
        return torch.cat([head(x) for head in self.critics], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        pass

    @staticmethod
    def gaussian_kl(
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        kl = (
            torch.log(sigma / old_sigma.clamp_min(1e-8))
            + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square().clamp_min(1e-12))
            - 0.5
        )
        return kl.sum(dim=-1).mean()
