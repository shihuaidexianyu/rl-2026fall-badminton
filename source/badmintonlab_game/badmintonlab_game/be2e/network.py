"""LayerNorm MLP ActorCritic with per-joint exploration std bounds and zero EmpiricalNormalization."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
from torch.distributions import Normal

from .obs_layout import ACTOR_DIM, ACTOR_SPLITS, CRITIC_DIM, OFFICIAL_T1_JOINT_NAMES, actor_split_indices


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


class SplitActor(nn.Module):
    """Two LayerNorm MLP branches that drive disjoint joint groups; the ``body`` branch never sees the others.

    ``body`` reads ``obs[..., body_obs_idx]`` and drives ``body_act_idx``. ``upper`` reads the full observation
    and drives ``upper_act_idx``. Outputs are scattered back into the official 23-joint order, so the module is a
    drop-in replacement for the plain actor MLP (training, evaluation and TorchScript export). The index buffers
    are saved with the weights, so a checkpoint fully describes its own split.
    """

    def __init__(
        self,
        body_obs_idx: list[int] | torch.Tensor,
        body_act_idx: list[int] | torch.Tensor,
        upper_act_idx: list[int] | torch.Tensor,
        hidden_dims: tuple[int, ...] | list[int],
        activation: str = "elu",
        *,
        in_dim: int = ACTOR_DIM,
    ) -> None:
        super().__init__()
        body_obs = torch.as_tensor(body_obs_idx, dtype=torch.long).flatten()
        body_act = torch.as_tensor(body_act_idx, dtype=torch.long).flatten()
        upper_act = torch.as_tensor(upper_act_idx, dtype=torch.long).flatten()
        num_actions = int(body_act.numel() + upper_act.numel())
        order = torch.cat((body_act, upper_act))
        if not torch.equal(order.sort().values, torch.arange(num_actions, device=order.device)):
            raise ValueError("body_act_idx and upper_act_idx must partition 0..num_actions-1")
        if body_obs.numel() == 0 or int(body_obs.min()) < 0 or int(body_obs.max()) >= in_dim:
            raise ValueError(f"body_obs_idx must index the {in_dim}-dim actor observation")
        self.register_buffer("body_obs_idx", body_obs)
        self.register_buffer("body_act_idx", body_act)
        self.register_buffer("upper_act_idx", upper_act)
        # cat((body_out, upper_out))[..., inv_perm] restores the official joint order.
        self.register_buffer("inv_perm", torch.argsort(order))
        self.body = build_ln_mlp(int(body_obs.numel()), int(body_act.numel()), hidden_dims, activation)
        self.upper = build_ln_mlp(in_dim, int(upper_act.numel()), hidden_dims, activation)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        body = self.body(obs.index_select(-1, self.body_obs_idx))
        upper = self.upper(obs)
        return torch.cat((body, upper), dim=-1).index_select(-1, self.inv_perm)


def build_split_actor(
    split: str, hidden_dims: tuple[int, ...] | list[int], activation: str = "elu", num_actions: int = 23
) -> SplitActor:
    if num_actions != len(OFFICIAL_T1_JOINT_NAMES):
        raise ValueError(f"Split actors drive the {len(OFFICIAL_T1_JOINT_NAMES)} T1 joints, got {num_actions}")
    body_obs, body_act, upper_act = actor_split_indices(split)
    return SplitActor(body_obs, body_act, upper_act, hidden_dims, activation)


def split_name_from_indices(upper_act_idx: list[int] | torch.Tensor) -> str | None:
    """Name in ``ACTOR_SPLITS`` whose upper joint group is ``upper_act_idx`` (None if no split matches)."""
    upper = sorted(int(i) for i in torch.as_tensor(upper_act_idx).flatten().tolist())
    for name in ACTOR_SPLITS:
        if actor_split_indices(name)[2] == upper:
            return name
    return None


def actor_split_from_state_dict(state_dict: dict[str, torch.Tensor], prefix: str = "actor.") -> str | None:
    """Return the ``ACTOR_SPLITS`` name of a split-actor state dict, or None for a plain MLP actor."""
    key = f"{prefix}upper_act_idx"
    if key not in state_dict:
        return None
    name = split_name_from_indices(state_dict[key])
    if name is None:
        raise ValueError(f"Split actor upper joints {state_dict[key].tolist()} match no known split")
    return name


def infer_ln_mlp_hidden_dims(state_dict: dict[str, torch.Tensor], prefix: str = "actor.") -> tuple[int, ...]:
    """Infer hidden layer widths from a ``build_ln_mlp`` state dict (Linear, LayerNorm, Act repeating)."""
    linear_indices = sorted(
        int(k[len(prefix) :].split(".")[0])
        for k in state_dict
        if k.startswith(prefix) and k.endswith(".weight") and state_dict[k].ndim == 2
    )
    if len(linear_indices) < 2:
        raise ValueError(f"Cannot infer MLP hidden dims from prefix {prefix!r}")
    return tuple(int(state_dict[f"{prefix}{idx}.weight"].shape[0]) for idx in linear_indices[:-1])


def build_actor_from_state_dict(state_dict: dict[str, torch.Tensor], activation: str = "elu") -> nn.Module:
    """Build an empty plain LayerNorm MLP or :class:`SplitActor` matching an actor state dict (no ``actor.`` prefix)."""
    if "upper_act_idx" in state_dict:
        body_dims = infer_ln_mlp_hidden_dims(state_dict, prefix="body.")
        upper_dims = infer_ln_mlp_hidden_dims(state_dict, prefix="upper.")
        if body_dims != upper_dims:
            raise ValueError(f"Split actor branches differ in width: body {body_dims}, upper {upper_dims}")
        return SplitActor(
            state_dict["body_obs_idx"],
            state_dict["body_act_idx"],
            state_dict["upper_act_idx"],
            body_dims,
            activation,
            in_dim=int(state_dict["upper.0.weight"].shape[1]),
        )
    hidden = infer_ln_mlp_hidden_dims(state_dict, prefix="")
    in_dim = int(state_dict["0.weight"].shape[1])
    last = max(int(k.split(".")[0]) for k in state_dict if k.endswith(".weight") and state_dict[k].ndim == 2)
    return build_ln_mlp(in_dim, int(state_dict[f"{last}.weight"].shape[0]), hidden, activation)


def expand_actor_input_state_dict(
    state_dict: dict[str, torch.Tensor], *, target_dim: int = ACTOR_DIM, prefix: str = ""
) -> dict[str, torch.Tensor]:
    """Zero-extend a legacy 216-input actor to the current observation width.

    The split actor's body branch stores absolute observation indices, so its first-layer columns are remapped
    against the current split layout before the new observation is added with zero weight.
    """
    upgraded = state_dict.copy()
    split = actor_split_from_state_dict(upgraded, prefix=prefix)
    if split is None:
        key = f"{prefix}0.weight"
        weight = upgraded.get(key)
        if weight is not None and weight.shape[1] == target_dim - 1:
            upgraded[key] = torch.cat((weight, weight.new_zeros((weight.shape[0], 1))), dim=1)
        return upgraded

    body_obs_key = f"{prefix}body_obs_idx"
    body_weight_key = f"{prefix}body.0.weight"
    old_body_obs = upgraded[body_obs_key].to(dtype=torch.long)
    old_body_weight = upgraded[body_weight_key]
    body_obs, body_act, upper_act = actor_split_indices(split)
    if old_body_weight.shape[1] != old_body_obs.numel():
        raise ValueError("Split actor body input width does not match body_obs_idx")
    old_position = {int(index): column for column, index in enumerate(old_body_obs.tolist())}
    new_body_weight = old_body_weight.new_zeros((old_body_weight.shape[0], len(body_obs)))
    for column, index in enumerate(body_obs):
        prior_column = old_position.get(index)
        if prior_column is not None:
            new_body_weight[:, column] = old_body_weight[:, prior_column]
    upgraded[body_weight_key] = new_body_weight
    upgraded[body_obs_key] = torch.tensor(body_obs, dtype=torch.long, device=upgraded[body_obs_key].device)

    upper_weight_key = f"{prefix}upper.0.weight"
    upper_weight = upgraded[upper_weight_key]
    if upper_weight.shape[1] == target_dim - 1:
        upgraded[upper_weight_key] = torch.cat(
            (upper_weight, upper_weight.new_zeros((upper_weight.shape[0], 1))), dim=1
        )
    upgraded[f"{prefix}body_act_idx"] = torch.tensor(
        body_act, dtype=torch.long, device=upgraded[f"{prefix}body_act_idx"].device
    )
    upgraded[f"{prefix}upper_act_idx"] = torch.tensor(
        upper_act, dtype=torch.long, device=upgraded[f"{prefix}upper_act_idx"].device
    )
    return upgraded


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
        actor_split: str | None = None,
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
        if actor_split:
            if num_actor_obs != ACTOR_DIM:
                raise ValueError(f"actor_split needs the {ACTOR_DIM}-dim be2e actor observation, got {num_actor_obs}")
            self.actor = build_split_actor(actor_split, actor_hidden_dims, activation, num_actions)
        else:
            self.actor = build_ln_mlp(num_actor_obs, num_actions, actor_hidden_dims, activation)
        self.actor_split = actor_split or None
        self._activation = activation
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

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Load a checkpoint, first rebuilding the actor if the checkpoint holds a different actor architecture.

        Evaluators construct the default (plain MLP) policy and then load any checkpoint, so a split-actor
        checkpoint must bring its own architecture. Legacy 216/240 observation inputs are extended with zero
        weights for ``req_stroke``, preserving their function until training learns to use the new field.
        Training sets ``actor_split`` from the checkpoint before optimizer creation, and ``Be2ePPO`` refuses to
        update an actor that was replaced after its optimizer was built.
        """
        upgraded = state_dict.copy()
        actor_sd = {k[len("actor.") :]: v for k, v in upgraded.items() if k.startswith("actor.")}
        if actor_sd:
            actor_sd = expand_actor_input_state_dict(actor_sd)
            upgraded.update({f"actor.{key}": value for key, value in actor_sd.items()})
        critic_first = upgraded.get("critic.0.weight")
        if critic_first is not None and critic_first.shape[1] == CRITIC_DIM - 1:
            insert_at = ACTOR_DIM - 1
            upgraded["critic.0.weight"] = torch.cat(
                (
                    critic_first[:, :insert_at],
                    critic_first.new_zeros((critic_first.shape[0], 1)),
                    critic_first[:, insert_at:],
                ),
                dim=1,
            )
        split = actor_split_from_state_dict(upgraded)
        # Only a split/plain (or split/split) mismatch rebuilds; a width mismatch still fails the strict load.
        if actor_sd and split != self.actor_split:
            self.actor = build_actor_from_state_dict(actor_sd, self._activation).to(self.log_std.device)
            self.actor_split = split
        return super().load_state_dict(upgraded, strict=strict)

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

    @torch.no_grad()
    def zero_actor_obs_columns(self, columns: list[int]) -> None:
        """Zero the first-layer weights reading the given actor observation columns (plain or split actor)."""
        cols = torch.as_tensor(columns, dtype=torch.long, device=self.log_std.device)
        if isinstance(self.actor, SplitActor):
            self.actor.upper[0].weight[:, cols] = 0.0
            pos = (self.actor.body_obs_idx.unsqueeze(0) == cols.unsqueeze(1)).nonzero()[:, 1]
            self.actor.body[0].weight[:, pos] = 0.0
        else:
            self.actor[0].weight[:, cols] = 0.0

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
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact closed-form KL(N(old) || N(new)) summed over actions, mean over batch.

        With ``mask`` (n, num_actions), only dims where it is 1 are summed: joints the environment overrode
        never reached the robot, so a drift of their (unused) policy outputs is not a policy change.
        """
        kl = (
            torch.log(sigma / old_sigma.clamp_min(1e-8))
            + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square().clamp_min(1e-12))
            - 0.5
        )
        if mask is not None:
            kl = kl * mask
        return kl.sum(dim=-1).mean()
