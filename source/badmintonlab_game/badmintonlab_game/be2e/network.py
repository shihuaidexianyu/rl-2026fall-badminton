"""LayerNorm MLP ActorCritic with per-joint exploration std bounds and zero EmpiricalNormalization."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
from torch.distributions import Normal


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "elu":
        return nn.ELU()
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def build_ln_mlp(
    in_dim: int, out_dim: int, hidden_dims: tuple[int, ...] | list[int], activation: str = "elu"
) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(dim, h))
        layers.append(nn.LayerNorm(h))
        layers.append(_activation(activation))
        dim = h
    out_layer = nn.Linear(dim, out_dim)
    # Small output init keeps initial actions close to q_default
    nn.init.orthogonal_(out_layer.weight, gain=0.01)
    nn.init.zeros_(out_layer.bias)
    layers.append(out_layer)
    return nn.Sequential(*layers)


class Be2eActorCritic(ActorCritic):
    """Fixed-scaled LayerNorm ActorCritic (Option 1: standard diagonal Gaussian + per-joint log_std caps).

    * Never uses ``EmpiricalNormalization`` (inputs are pre-scaled by fixed physical constants).
    * Maintains per-joint ``min_log_std`` and ``max_log_std`` buffers so ankle/leg noise stays
      bounded while arms can explore wider swings.
    * Optionally exposes ``actor_parameters()`` and ``critic_parameters()`` for ``Be2ePPO``'s
      separate Actor/Critic Adam optimizers.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 512, 256),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 512, 256),
        activation: str = "elu",
        init_noise_std: float = 0.16,
        noise_std_type: str = "log",
        init_std_per_joint: list[float] | None = None,
        min_std_per_joint: list[float] | None = None,
        max_std_per_joint: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        # Force off EmpiricalNormalization; base class builds default MLPs which we replace with LN MLPs.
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
        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        num_critic_obs = sum(obs[g].shape[-1] for g in obs_groups["critic"])
        self.actor = build_ln_mlp(num_actor_obs, num_actions, actor_hidden_dims, activation)
        self.critic = build_ln_mlp(num_critic_obs, 1, critic_hidden_dims, activation)
        # Critic last layer can use gain 1.0
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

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
            else torch.full((num_actions,), 0.55, dtype=torch.float32)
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
        return list(self.critic.parameters())

    def _update_distribution(self, obs: torch.Tensor) -> None:
        mean = self.actor(obs)
        log_std = torch.maximum(torch.minimum(self.log_std, self.max_log_std), self.min_log_std)
        std = torch.exp(log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        x = self.get_actor_obs(obs)
        self._update_distribution(x)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        return self.actor(self.get_actor_obs(obs))

    def evaluate(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        return self.critic(self.get_critic_obs(obs))

    def update_normalization(self, obs: TensorDict) -> None:
        # Deliberate no-op: observations use fixed physical scales.
        pass

    @staticmethod
    def gaussian_kl(
        old_mu: torch.Tensor, old_sigma: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Exact closed-form KL(N(old) || N(new)) summed over actions, mean over batch."""
        kl = (
            torch.log(sigma / old_sigma.clamp_min(1e-8))
            + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square().clamp_min(1e-12))
            - 0.5
        )
        return kl.sum(dim=-1).mean()


# Keep math imported cleanly if needed later
_LOG_2 = math.log(2.0)
