"""Be2ePPO: Separate Actor/Critic Adam, Critic-EV dynamic unfreeze, Actor LR warmup, per-mini-batch KL early stop."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from torch.distributions import Normal

from .network import Be2eActorCritic
from .stage3_returns import discount_macro_rewards, variable_duration_returns

ACTION_MASK_KEY = "action_mask"
"""Optional observation group (n, num_actions): 1 where the policy's action drove the joint, 0 where the
environment overrode it (Stage 1.5 arm sweep). Stored with the rollout like any observation group."""


def masked_log_prob(mu: torch.Tensor, sigma: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Diagonal-Gaussian log-probability summed over the action dims where ``mask`` is 1."""
    return (Normal(mu, sigma).log_prob(actions) * mask).sum(dim=-1)


class TerminalBootstrapPPO(PPO):
    """PPO whose truncation bootstrap uses the critic value of the pre-reset terminal observation."""

    _duration_factors: tuple[torch.Tensor, torch.Tensor] | None = None

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape) -> None:
        super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        self._duration_factors = None

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        bootstrap_gamma = self.gamma
        if "stage3_substep_rewards" in extras:
            if self._duration_factors is None:
                factors_shape = self.storage.rewards.shape
                self._duration_factors = (
                    torch.full(factors_shape, self.gamma, device=self.device),
                    torch.full(factors_shape, self.lam, device=self.device),
                )
            rewards, gamma, lam = discount_macro_rewards(
                extras["stage3_substep_rewards"].to(self.device),
                extras["stage3_transition_steps"].to(self.device),
                extras["stage3_step_seconds"],
                self.gamma,
                self.lam,
            )
            discounts, traces = self._duration_factors
            discounts[self.storage.step, :, 0] = gamma
            traces[self.storage.step, :, 0] = lam
            bootstrap_gamma = gamma
        terminal = extras.get("terminal_obs")
        time_outs = extras.get("time_outs")
        if terminal is not None and time_outs is not None:
            mask = time_outs.to(self.device).bool()
            if mask.any():
                ids = mask.nonzero(as_tuple=False).squeeze(-1)
                term = TensorDict({key: value[ids] for key, value in terminal.items()}, batch_size=[len(ids)])
                value = self.policy.evaluate(term).squeeze(-1)
                rewards = rewards.clone()
                gamma_at_timeout = (
                    bootstrap_gamma[ids] if isinstance(bootstrap_gamma, torch.Tensor) else bootstrap_gamma
                )
                rewards[ids] += gamma_at_timeout * value
            extras = {key: value for key, value in extras.items() if key not in ("time_outs", "terminal_obs")}
        super().process_env_step(obs, rewards, dones, extras)

    def _compute_rollout_returns(self, last_values: torch.Tensor, *, normalize_advantage: bool) -> None:
        storage = self.storage
        if self._duration_factors is None:
            storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=normalize_advantage)
            return
        discounts, traces = self._duration_factors
        storage.returns.copy_(
            variable_duration_returns(storage.rewards, storage.values, storage.dones, last_values, discounts, traces)
        )
        storage.advantages = storage.returns - storage.values
        if normalize_advantage:
            advantages = storage.advantages
            storage.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    def compute_returns(self, obs: TensorDict) -> None:
        self._compute_rollout_returns(
            self.policy.evaluate(obs).detach(), normalize_advantage=not self.normalize_advantage_per_mini_batch
        )


class Be2eVecEnv(VecEnv):
    """RSL-RL VecEnv wrapper for T1Be2e environments; passes raw Gaussian actions through untouched."""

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


def _resolve_actor_lr(
    meta: dict[str, Any], *, min_lr: float, max_lr: float, warmup_iterations: int
) -> tuple[float, float]:
    """Return bounded ``(target_lr, current_lr)`` and update their persistent metadata.

    Legacy checkpoints stored only ``actor_lr``; it is the best available target for those files.
    New checkpoints keep the KL-backoff target separate from the warmup-scaled/current LR.
    """
    target = float(meta.get("actor_target_lr", meta.get("actor_lr", max_lr)))
    target = min(max(target, min_lr), max_lr)
    if not bool(meta.get("unfrozen", True)):
        current = 0.0
    elif warmup_iterations > 0 and int(meta.get("unfrozen_iters", 0)) < warmup_iterations:
        fraction = min(1.0, float(int(meta.get("unfrozen_iters", 0)) + 1) / float(warmup_iterations))
        current = min(max(target * fraction, min_lr), max_lr)
    else:
        current = target
    meta["actor_target_lr"] = target
    meta["actor_lr"] = current
    return target, current


class SplitOptimizer:
    """Wraps separate Actor and Critic Adam optimizers behind standard ``state_dict``/``load_state_dict``.

    This allows stock ``rsl_rl.runners.OnPolicyRunner.save()`` and ``.load()`` to persist
    both optimizers and warmup state transparently.
    """

    def __init__(
        self,
        actor_opt: optim.Optimizer,
        critic_opt: optim.Optimizer,
        *,
        actor_min_lr: float = 1.0e-5,
        actor_max_lr: float = 5.0e-4,
        actor_warmup_iterations: int = 0,
    ):
        self.actor = actor_opt
        self.critic = critic_opt
        self.actor_min_lr = float(actor_min_lr)
        self.actor_max_lr = float(actor_max_lr)
        self.actor_warmup_iterations = int(actor_warmup_iterations)
        self.meta: dict[str, Any] = {
            "unfrozen": True,
            "ev_streak": 0,
            "warmup_iters": 0,
            "unfrozen_iters": 0,
        }

    @property
    def param_groups(self) -> list[dict]:
        return [*self.actor.param_groups, *self.critic.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "meta": dict(self.meta),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        if "meta" in state_dict:
            self.meta.update(state_dict["meta"])
        _, current_lr = _resolve_actor_lr(
            self.meta,
            min_lr=self.actor_min_lr,
            max_lr=self.actor_max_lr,
            warmup_iterations=self.actor_warmup_iterations,
        )
        for group in self.actor.param_groups:
            group["lr"] = current_lr


class Be2ePPO(TerminalBootstrapPPO):
    """Hardened on-policy PPO for single-lineage progressive training (plan_ac.md §3.4)."""

    def __init__(
        self,
        policy: Be2eActorCritic,
        *args: Any,
        critic_learning_rate: float = 3.0e-4,
        max_kl: float = 0.03,
        min_actor_lr: float = 1.0e-6,
        max_actor_lr: float = 5.0e-4,
        critic_unfreeze_ev: float = 0.85,
        critic_warmup_max_iterations: int = 0,
        critic_unfreeze_patience: int = 2,
        actor_warmup_iterations: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(policy, *args, **kwargs)
        self.actor_target_lr = float(self.learning_rate)
        self.min_actor_lr = float(min_actor_lr)
        self.max_actor_lr = float(max_actor_lr)
        self.critic_lr = float(critic_learning_rate)
        self.max_kl = float(max_kl)
        self.critic_unfreeze_ev = float(critic_unfreeze_ev)
        self.critic_warmup_max_iterations = int(critic_warmup_max_iterations)
        self.critic_unfreeze_patience = int(critic_unfreeze_patience)
        self.actor_warmup_iterations = int(actor_warmup_iterations)

        actor_params = (
            policy.actor_parameters()
            if hasattr(policy, "actor_parameters")
            else list(policy.actor.parameters()) + [policy.log_std]
        )
        critic_params = (
            policy.critic_parameters() if hasattr(policy, "critic_parameters") else list(policy.critic.parameters())
        )
        self.actor_params = actor_params
        self.critic_params = critic_params
        # Be2eActorCritic.load_state_dict can swap in a new actor module (plain <-> split checkpoint). Training
        # must set the policy's actor_split before this optimizer exists; update() checks the module is unchanged.
        self._optimized_actor = policy.actor
        self.actor_optimizer = optim.Adam(actor_params, lr=self.actor_target_lr)
        self.critic_optimizer = optim.Adam(critic_params, lr=self.critic_lr)
        self.optimizer = SplitOptimizer(
            self.actor_optimizer,
            self.critic_optimizer,
            actor_min_lr=self.min_actor_lr,
            actor_max_lr=self.max_actor_lr,
            actor_warmup_iterations=self.actor_warmup_iterations,
        )
        self.optimizer.meta["unfrozen"] = self.critic_warmup_max_iterations <= 0
        self.optimizer.meta["actor_target_lr"] = self.actor_target_lr
        self.optimizer.meta["actor_lr"] = self.actor_target_lr
        self.last_critic_ev: float = 0.0
        # Rich, read-only telemetry for the runner's SwanLab channel. Kept separate from loss_dict so
        # optimizer state is visible without changing the legacy console/Loss metric schema.
        self.last_update_metrics: dict[str, float] = {}

    def _current_actor_lr(self) -> float:
        target, current = _resolve_actor_lr(
            self.optimizer.meta,
            min_lr=self.min_actor_lr,
            max_lr=self.max_actor_lr,
            warmup_iterations=self.actor_warmup_iterations,
        )
        self.actor_target_lr = target
        return current

    def _reset_actor_momentum(self) -> None:
        """Drop the actor's Adam first moment after a KL early stop.

        When the early stop fires after one or two mini-batches, each iteration's few steps reuse the same
        fresh-data gradient direction, so the first moment turns coherent (|m|/sqrt(v) ~0.45 instead of
        ~0.13), each step grows ~3.5x and the next iteration early-stops again. In the full_v4 1 ms polish
        this locked training at one actor step per iteration and KL ran away to 0.16 at the LR floor.
        Zeroing m restarts from small data-driven steps; the second moment v is kept.
        """
        for state in self.actor_optimizer.state.values():
            exp_avg = state.get("exp_avg")
            if exp_avg is not None:
                exp_avg.zero_()

    def compute_returns(self, obs: TensorDict) -> None:
        last_values = self.policy.evaluate(obs).detach()
        # Strict global advantage normalization (never per-task normalization).
        self._compute_rollout_returns(last_values, normalize_advantage=True)
        with torch.no_grad():
            y_true = self.storage.returns.reshape(-1)
            y_pred = self.storage.values.reshape(-1)
            var_y = y_true.var(unbiased=False)
            ev = 1.0 - (y_true - y_pred).var(unbiased=False) / (var_y + 1e-8)
            self.last_critic_ev = float(ev.clamp(-1.0, 1.0).item())

        meta = self.optimizer.meta
        if not meta["unfrozen"]:
            meta["warmup_iters"] += 1
            if self.last_critic_ev >= self.critic_unfreeze_ev:
                meta["ev_streak"] += 1
            else:
                meta["ev_streak"] = 0
            if (
                meta["ev_streak"] >= self.critic_unfreeze_patience
                or meta["warmup_iters"] >= self.critic_warmup_max_iterations
            ):
                meta["unfrozen"] = True
                print(
                    f"[Be2ePPO] Unfreezing Actor at warmup_iter={meta['warmup_iters']} "
                    f"(critic_ev={self.last_critic_ev:.3f})",
                    flush=True,
                )

    def update(self) -> dict[str, float]:
        if self.policy.actor is not self._optimized_actor:
            raise RuntimeError(
                "The policy's actor was rebuilt after the optimizer was created (a split/plain checkpoint mismatch). "
                "Set agent.policy.actor_split to the checkpoint's split before building the runner."
            )
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_kl = 0.0
        actor_steps = 0
        total_batches = 0
        early_stopped = False
        actor_grad_norms: list[torch.Tensor] = []
        critic_grad_norms: list[torch.Tensor] = []

        meta = self.optimizer.meta
        actor_active = bool(meta["unfrozen"])
        cur_actor_lr = self._current_actor_lr()
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = cur_actor_lr
        self.learning_rate = cur_actor_lr if actor_active else 0.0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hidden_states_batch,
            masks_batch,
        ) in generator:
            total_batches += 1

            # --- 1. Critic update (always runs; disable value clipping while Actor is frozen so a fresh Critic
            # can move freely onto the new stage's return scale instead of stalling at +-clip_param per iter!) ---
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            if self.use_clipped_value_loss and actor_active:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            self.critic_optimizer.zero_grad()
            (self.value_loss_coef * value_loss).backward()
            critic_grad_norm = nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
            critic_grad_norms.append(critic_grad_norm.detach())
            self.critic_optimizer.step()
            mean_value_loss += float(value_loss.item())

            # --- 2. Actor update (only when unfrozen and not KL early-stopped) ---
            if not actor_active or early_stopped:
                continue

            # Build policy distribution directly without wasted RNG sampling from policy.act()
            if hasattr(self.policy, "_update_distribution") and hasattr(self.policy, "get_actor_obs"):
                self.policy._update_distribution(self.policy.get_actor_obs(obs_batch))
            else:
                self.policy.act(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy
            old_log_prob_batch = torch.squeeze(old_actions_log_prob_batch)
            action_mask = obs_batch[ACTION_MASK_KEY] if ACTION_MASK_KEY in obs_batch.keys() else None
            if action_mask is not None:
                # Joints the environment overrode (arm sweep) never reached the robot: drop them from the ratio
                # and from the KL that drives the adaptive LR and the early stop.
                actions_log_prob_batch = masked_log_prob(mu_batch, sigma_batch, actions_batch, action_mask)
                old_log_prob_batch = masked_log_prob(old_mu_batch, old_sigma_batch, actions_batch, action_mask)

            with torch.inference_mode():
                kl_val = float(
                    Be2eActorCritic.gaussian_kl(
                        old_mu_batch, old_sigma_batch, mu_batch, sigma_batch, action_mask
                    ).item()
                )
            mean_kl += kl_val

            # Actor-only adaptive KL learning rate (during linear warmup, still allow emergency KL backoff!).
            in_warmup = self.actor_warmup_iterations > 0 and meta["unfrozen_iters"] < self.actor_warmup_iterations
            if self.desired_kl is not None and self.schedule == "adaptive":
                if kl_val > self.desired_kl * 2.0:
                    cur_actor_lr = max(self.min_actor_lr, cur_actor_lr / 1.5)
                    if in_warmup:
                        self.actor_target_lr = max(self.min_actor_lr, self.actor_target_lr / 1.5)
                    else:
                        self.actor_target_lr = cur_actor_lr
                    meta["actor_target_lr"] = self.actor_target_lr
                    meta["actor_lr"] = cur_actor_lr
                    for pg in self.actor_optimizer.param_groups:
                        pg["lr"] = cur_actor_lr
                    self.learning_rate = cur_actor_lr
                elif (not in_warmup) and 0.0 < kl_val < self.desired_kl / 2.0:
                    cur_actor_lr = min(self.max_actor_lr, cur_actor_lr * 1.5)
                    self.actor_target_lr = cur_actor_lr
                    meta["actor_target_lr"] = cur_actor_lr
                    meta["actor_lr"] = cur_actor_lr
                    for pg in self.actor_optimizer.param_groups:
                        pg["lr"] = cur_actor_lr
                    self.learning_rate = cur_actor_lr

            if self.max_kl > 0.0 and kl_val > self.max_kl:
                early_stopped = True
                self._reset_actor_momentum()
                continue

            ratio = torch.exp(actions_log_prob_batch - old_log_prob_batch)
            adv = torch.squeeze(advantages_batch)
            surrogate = -adv * ratio
            surrogate_clipped = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            actor_loss = surrogate_loss - self.entropy_coef * entropy_batch.mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
            actor_grad_norms.append(actor_grad_norm.detach())
            self.actor_optimizer.step()
            if hasattr(self.policy, "clamp_log_std_"):
                self.policy.clamp_log_std_()

            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy_batch.mean().item())
            actor_steps += 1

        if actor_active:
            meta["unfrozen_iters"] += 1

        self.storage.clear()
        n_val = max(total_batches, 1)
        n_act = max(actor_steps, 1)
        actor_norms = torch.stack(actor_grad_norms) if actor_grad_norms else None
        critic_norms = torch.stack(critic_grad_norms) if critic_grad_norms else None
        actor_grad_norm_mean = float(actor_norms.mean().item()) if actor_norms is not None else 0.0
        actor_grad_norm_max = float(actor_norms.max().item()) if actor_norms is not None else 0.0
        critic_grad_norm_mean = float(critic_norms.mean().item()) if critic_norms is not None else 0.0
        critic_grad_norm_max = float(critic_norms.max().item()) if critic_norms is not None else 0.0
        self.last_update_metrics = {
            "actor_frozen": float(not actor_active),
            "critic_frozen": 0.0,
            "actor_lr": float(cur_actor_lr),
            "actor_target_lr": float(meta.get("actor_target_lr", self.actor_target_lr)),
            "critic_lr": float(self.critic_optimizer.param_groups[0]["lr"]),
            "actor_update_batches": float(actor_steps),
            "critic_update_batches": float(total_batches),
            "actor_update_batch_fraction": float(actor_steps / max(total_batches, 1)),
            "actor_unfrozen_iterations": float(meta["unfrozen_iters"]),
            "actor_warmup_remaining": float(
                max(0, self.actor_warmup_iterations - int(meta["unfrozen_iters"])) if actor_active else 0
            ),
            "critic_warmup_iterations": float(meta["warmup_iters"]),
            "critic_warmup_remaining": float(
                max(0, self.critic_warmup_max_iterations - int(meta["warmup_iters"])) if not actor_active else 0
            ),
            "critic_ev": float(self.last_critic_ev),
            "critic_ev_streak": float(meta["ev_streak"]),
            "critic_ev_target": float(self.critic_unfreeze_ev),
            "critic_ev_patience_target": float(self.critic_unfreeze_patience),
            "actor_grad_norm_mean": actor_grad_norm_mean,
            "actor_grad_norm_max": actor_grad_norm_max,
            "critic_grad_norm_mean": critic_grad_norm_mean,
            "critic_grad_norm_max": critic_grad_norm_max,
            "kl_early_stop": float(early_stopped),
            "value_clip_active": float(actor_active and self.use_clipped_value_loss),
        }
        return {
            "value_function": mean_value_loss / n_val,
            "surrogate": mean_surrogate_loss / n_act if actor_steps > 0 else 0.0,
            "entropy": mean_entropy / n_act if actor_steps > 0 else 0.0,
            "mean_kl": mean_kl / max(actor_steps + int(early_stopped), 1),
            "critic_ev": self.last_critic_ev,
            "kl_early_stop": 1.0 if early_stopped else 0.0,
            "actor_lr": cur_actor_lr,
        }


def install_be2e_ppo_classes() -> None:
    """Expose ``Be2eActorCritic``, ``Be2ePPO`` and ``TerminalBootstrapPPO`` to ``OnPolicyRunner``."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.TerminalBootstrapPPO = TerminalBootstrapPPO
    runner_module.Be2eActorCritic = Be2eActorCritic
    runner_module.Be2ePPO = Be2ePPO
