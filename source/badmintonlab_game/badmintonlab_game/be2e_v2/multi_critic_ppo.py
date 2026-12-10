"""Multi-Critic PPO with per-head GAE, per-head advantage normalization, and SplitOptimizer."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from badmintonlab_game.be2e.ppo import SplitOptimizer, _resolve_actor_lr

from .multi_critic_network import DEFAULT_HEAD_NAMES, MultiCriticActorCritic
from .obs_v2 import STAGE2A_ACTOR_SLICES


def stage2a_actor_reference_weight(actor_obs: torch.Tensor) -> torch.Tensor:
    """Allow larger policy changes near a nominal-height stopping target."""
    distance = 2.0 * actor_obs[..., STAGE2A_ACTOR_SLICES["cmd_dist"]].squeeze(-1)
    height_offset = 0.15 * actor_obs[..., STAGE2A_ACTOR_SLICES["cmd_h"]].squeeze(-1)
    velocity = 3.0 * actor_obs[..., STAGE2A_ACTOR_SLICES["pelvis_lin_vel_p"]]
    speed = velocity[..., :2].norm(dim=-1)
    away_from_stance = ((distance - 0.12) / 0.25).clamp(0.0, 1.0)
    close_enough_to_brake = ((1.65 - distance) / 0.45).clamp(0.0, 1.0)
    moving = ((speed - 0.20) / 0.40).clamp(0.0, 1.0)
    nominal_height = (height_offset.abs() < 0.015).to(distance.dtype)
    freedom = away_from_stance * close_enough_to_brake * moving * nominal_height
    return 1.0 - 0.9 * freedom.square() * (3.0 - 2.0 * freedom)


class MultiCriticTransition(RolloutStorage.Transition):
    """Extends ``RolloutStorage.Transition`` with ``rewards_multi (N, K)``."""

    def __init__(self) -> None:
        super().__init__()
        self.rewards_multi: torch.Tensor | None = None

    def clear(self) -> None:
        super().clear()
        self.rewards_multi = None


class MultiCriticRolloutStorage(RolloutStorage):
    """Vectorized ``K``-head rollout storage with independent GAE and safe per-head advantage normalization."""

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
        *,
        num_critics: int = 3,
        device: str = "cpu",
    ) -> None:
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device=device)
        self.num_critics = int(num_critics)
        self.rewards_multi = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
        self.per_head_advantages = torch.zeros(num_transitions_per_env, num_envs, self.num_critics, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)

    def add_transitions(self, transition: MultiCriticTransition) -> None:
        step = self.step
        super().add_transitions(transition)
        rewards_multi = (
            transition.rewards_multi
            if transition.rewards_multi is not None
            else transition.rewards.view(-1, 1).expand(-1, self.num_critics)
        )
        self.rewards_multi[step].copy_(rewards_multi.view(-1, self.num_critics))

    def compute_returns_multi(
        self,
        last_values: torch.Tensor,
        gammas: torch.Tensor,
        lam: float,
        head_adv_weights: torch.Tensor,
        *,
        min_adv_std: float = 1e-3,
        normalize_combined: bool = True,
    ) -> list[float]:
        """Run independent GAE on all ``K`` heads, normalize each safely, and form weighted advantage."""
        gammas_k = gammas.to(device=self.device, dtype=torch.float32).view(1, self.num_critics)
        weights_k = head_adv_weights.to(device=self.device, dtype=torch.float32).view(1, 1, self.num_critics)

        advantage = torch.zeros(self.num_envs, self.num_critics, device=self.device, dtype=torch.float32)
        last_v = last_values.view(self.num_envs, self.num_critics)
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = last_v if step == self.num_transitions_per_env - 1 else self.values[step + 1]
            not_terminal = 1.0 - self.dones[step].float()  # (N, 1) broadcasts to (N, K)
            delta = self.rewards_multi[step] + not_terminal * gammas_k * next_values - self.values[step]
            advantage = delta + not_terminal * gammas_k * float(lam) * advantage
            self.returns[step].copy_(advantage + self.values[step])

        raw_adv = self.returns - self.values  # (T, N, K)
        flat = raw_adv.reshape(-1, self.num_critics)
        mean = flat.mean(dim=0, keepdim=True).unsqueeze(0)
        std = flat.std(dim=0, unbiased=False, keepdim=True).unsqueeze(0)
        # Near-zero std heads (e.g., sparse or initially constant groups) must not amplify noise by 1/1e-8.
        zero_var = std < float(min_adv_std)
        norm_adv = torch.where(zero_var, torch.zeros_like(raw_adv), (raw_adv - mean) / std.clamp_min(float(min_adv_std)))
        self.per_head_advantages.copy_(norm_adv)

        combined = (norm_adv * weights_k).sum(dim=-1, keepdim=True)
        if normalize_combined:
            c_std = combined.std(unbiased=False)
            if c_std > 1e-6:
                combined = (combined - combined.mean()) / (c_std + 1e-8)
            else:
                combined = torch.zeros_like(combined)
        self.advantages.copy_(combined)

        with torch.no_grad():
            evs: list[float] = []
            for k in range(self.num_critics):
                y_true = self.returns[..., k].reshape(-1)
                y_pred = self.values[..., k].reshape(-1)
                var_y = y_true.var(unbiased=False)
                if var_y < 1e-8:
                    evs.append(1.0 if (y_true - y_pred).var(unbiased=False) < 1e-8 else 0.0)
                else:
                    ev = 1.0 - (y_true - y_pred).var(unbiased=False) / (var_y + 1e-8)
                    evs.append(float(ev.clamp(-1.0, 1.0).item()))
        return evs


class MultiCriticPPO(PPO):
    """Multi-head on-policy PPO with independent value heads, Separate Actor/Critic Adam, and KL early stop."""

    def __init__(
        self,
        policy: MultiCriticActorCritic,
        *args: Any,
        num_critics: int = 3,
        head_names: tuple[str, ...] = DEFAULT_HEAD_NAMES,
        head_gammas: tuple[float, ...] = (0.99, 0.98, 0.98),
        head_adv_weights: tuple[float, ...] = (1.0, 0.45, 0.20),
        head_value_loss_weights: tuple[float, ...] = (1.0, 1.0, 1.0),
        min_adv_std: float = 1e-3,
        critic_learning_rate: float = 5.0e-4,
        max_kl: float = 0.04,
        min_actor_lr: float = 1.0e-6,
        max_actor_lr: float = 5.0e-4,
        critic_unfreeze_ev: float = 0.80,
        critic_warmup_max_iterations: int = 0,
        critic_unfreeze_patience: int = 2,
        actor_warmup_iterations: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(policy, *args, **kwargs)
        self.num_critics = int(num_critics)
        if not (len(head_names) == len(head_gammas) == len(head_adv_weights) == len(head_value_loss_weights) == self.num_critics):
            raise ValueError("All head tuple arguments must match num_critics")
        self.head_names = tuple(head_names)
        self.head_gammas = torch.tensor(head_gammas, dtype=torch.float32, device=self.device)
        self.head_adv_weights = torch.tensor(head_adv_weights, dtype=torch.float32, device=self.device)
        self.head_value_loss_weights = torch.tensor(head_value_loss_weights, dtype=torch.float32, device=self.device)
        self.min_adv_std = float(min_adv_std)

        self.actor_target_lr = float(self.learning_rate)
        self.min_actor_lr = float(min_actor_lr)
        self.max_actor_lr = float(max_actor_lr)
        self.critic_lr = float(critic_learning_rate)
        self.max_kl = float(max_kl)
        self.critic_unfreeze_ev = float(critic_unfreeze_ev)
        self.critic_warmup_max_iterations = int(critic_warmup_max_iterations)
        self.critic_unfreeze_patience = int(critic_unfreeze_patience)
        self.actor_warmup_iterations = int(actor_warmup_iterations)

        self.actor_params = policy.actor_parameters()
        self.critic_params = policy.critic_parameters()
        self.actor_optimizer = optim.Adam(self.actor_params, lr=self.actor_target_lr)
        self.critic_optimizer = optim.Adam(self.critic_params, lr=self.critic_lr)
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
        self.transition = MultiCriticTransition()
        self.last_critic_ev_per_head: list[float] = [0.0] * self.num_critics
        self.last_critic_ev: float = 0.0
        self.last_update_metrics: dict[str, float] = {}
        self.actor_reference: nn.Module | None = None
        self.actor_reference_coef = 0.0

    def set_actor_reference(self, actor: nn.Module, coefficient: float) -> None:
        self.actor_reference = actor.eval().requires_grad_(False)
        self.actor_reference_coef = coefficient

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape) -> None:
        self.storage = MultiCriticRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            num_critics=self.num_critics,
            device=self.device,
        )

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
        for state in self.actor_optimizer.state.values():
            exp_avg = state.get("exp_avg")
            if exp_avg is not None:
                exp_avg.zero_()

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, Any]
    ) -> None:
        self.transition.rewards = rewards.clone().to(self.device)
        self.transition.dones = dones.to(self.device)
        if "reward_groups" in extras:
            reward_groups = extras["reward_groups"].clone().to(self.device)
        else:
            reward_groups = self.transition.rewards.view(-1, 1).expand(-1, self.num_critics).clone()

        terminal = extras.get("terminal_obs")
        time_outs = extras.get("time_outs")
        if terminal is not None and time_outs is not None:
            mask = time_outs.to(self.device).bool()
            if mask.any():
                ids = mask.nonzero(as_tuple=False).squeeze(-1)
                term_td = TensorDict({k: v[ids].to(self.device) for k, v in terminal.items()}, batch_size=[len(ids)])
                with torch.no_grad():
                    term_vals = self.policy.evaluate(term_td)
                reward_groups[ids] += self.head_gammas.view(1, -1) * term_vals
                # Scalar reward bootstrap approximation for OnPolicyRunner logging parity
                self.transition.rewards[ids] += (self.head_gammas[0] * term_vals[:, 0])

        self.transition.rewards_multi = reward_groups
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        last_values = self.policy.evaluate(obs).detach()
        evs = self.storage.compute_returns_multi(
            last_values,
            self.head_gammas,
            self.lam,
            self.head_adv_weights,
            min_adv_std=self.min_adv_std,
            normalize_combined=True,
        )
        self.last_critic_ev_per_head = evs
        # Gate warmup unfreeze on task + attractor heads (first 2 heads when >= 2)
        focus_evs = evs[: min(2, len(evs))]
        self.last_critic_ev = float(sum(focus_evs) / max(len(focus_evs), 1))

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
                    f"[MultiCriticPPO] Unfreezing Actor at warmup_iter={meta['warmup_iters']} "
                    f"(ev={evs})",
                    flush=True,
                )

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        head_value_losses = [0.0] * self.num_critics
        mean_surrogate_loss = 0.0
        mean_actor_reference_loss = 0.0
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
            pg["lr"] = cur_actor_lr * float(pg.get("lr_mult", 1.0))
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

            # --- 1. Multi-Head Critic update ---
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            if self.use_clipped_value_loss and actor_active:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                losses_unclipped = (value_batch - returns_batch).pow(2)
                losses_clipped = (value_clipped - returns_batch).pow(2)
                per_head_mse = torch.max(losses_unclipped, losses_clipped).mean(dim=0)
            else:
                per_head_mse = (returns_batch - value_batch).pow(2).mean(dim=0)

            value_loss = (per_head_mse * self.head_value_loss_weights).sum()
            self.critic_optimizer.zero_grad()
            (self.value_loss_coef * value_loss).backward()
            c_norm = nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
            critic_grad_norms.append(c_norm.detach())
            self.critic_optimizer.step()
            mean_value_loss += float(value_loss.item())
            for k in range(self.num_critics):
                head_value_losses[k] += float(per_head_mse[k].item())

            # --- 2. Actor update ---
            if not actor_active or early_stopped:
                continue

            actor_obs = self.policy.get_actor_obs(obs_batch)
            self.policy._update_distribution(actor_obs)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy
            old_log_prob_batch = torch.squeeze(old_actions_log_prob_batch)

            with torch.inference_mode():
                kl_val = float(MultiCriticActorCritic.gaussian_kl(old_mu_batch, old_sigma_batch, mu_batch, sigma_batch).item())
            mean_kl += kl_val

            in_warmup = self.actor_warmup_iterations > 0 and meta["unfrozen_iters"] < self.actor_warmup_iterations
            if self.desired_kl is not None and self.schedule == "adaptive":
                if kl_val > self.desired_kl * 2.0:
                    cur_actor_lr = max(self.min_actor_lr, cur_actor_lr / 1.5)
                    self.actor_target_lr = max(self.min_actor_lr, self.actor_target_lr / 1.5) if in_warmup else cur_actor_lr
                    meta["actor_target_lr"] = self.actor_target_lr
                    meta["actor_lr"] = cur_actor_lr
                    for pg in self.actor_optimizer.param_groups:
                        pg["lr"] = cur_actor_lr * float(pg.get("lr_mult", 1.0))
                    self.learning_rate = cur_actor_lr
                elif (not in_warmup) and 0.0 < kl_val < self.desired_kl / 2.0:
                    cur_actor_lr = min(self.max_actor_lr, cur_actor_lr * 1.5)
                    self.actor_target_lr = cur_actor_lr
                    meta["actor_target_lr"] = cur_actor_lr
                    meta["actor_lr"] = cur_actor_lr
                    for pg in self.actor_optimizer.param_groups:
                        pg["lr"] = cur_actor_lr * float(pg.get("lr_mult", 1.0))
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
            if self.actor_reference is not None:
                with torch.no_grad():
                    reference_mu = self.actor_reference(actor_obs)
                    reference_weight = stage2a_actor_reference_weight(actor_obs)
                reference_error = (mu_batch - reference_mu).square().mean(dim=-1)
                reference_loss = self.actor_reference_coef * (reference_weight * reference_error).mean()
                actor_loss = actor_loss + reference_loss
                mean_actor_reference_loss += float(reference_loss.item())

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            a_norm = nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
            actor_grad_norms.append(a_norm.detach())
            self.actor_optimizer.step()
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

        loss_dict: dict[str, float] = {
            "value_function": mean_value_loss / n_val,
            "surrogate": mean_surrogate_loss / n_act if actor_steps > 0 else 0.0,
            "entropy": mean_entropy / n_act if actor_steps > 0 else 0.0,
            "mean_kl": mean_kl / max(actor_steps + int(early_stopped), 1),
            "critic_ev": self.last_critic_ev,
            "kl_early_stop": 1.0 if early_stopped else 0.0,
            "actor_lr": cur_actor_lr,
        }
        if self.actor_reference is not None:
            loss_dict["actor_reference"] = mean_actor_reference_loss / n_act
        for k, name in enumerate(self.head_names):
            loss_dict[f"value_{name}"] = head_value_losses[k] / n_val
            loss_dict[f"critic_ev_{name}"] = self.last_critic_ev_per_head[k]

        self.last_update_metrics = {
            "actor_frozen": float(not actor_active),
            "actor_lr": float(cur_actor_lr),
            "critic_lr": float(self.critic_optimizer.param_groups[0]["lr"]),
            "actor_update_batches": float(actor_steps),
            "critic_update_batches": float(total_batches),
            "critic_ev": float(self.last_critic_ev),
            "actor_grad_norm_mean": float(actor_norms.mean().item()) if actor_norms is not None else 0.0,
            "critic_grad_norm_mean": float(critic_norms.mean().item()) if critic_norms is not None else 0.0,
            "kl_early_stop": float(early_stopped),
            **{f"critic_ev_{n}": self.last_critic_ev_per_head[k] for k, n in enumerate(self.head_names)},
        }
        return loss_dict


def install_v2_ppo_classes() -> None:
    """Expose ``MultiCriticActorCritic`` and ``MultiCriticPPO`` to RSL-RL's ``OnPolicyRunner``."""
    import rsl_rl.runners.on_policy_runner as runner_module

    runner_module.MultiCriticActorCritic = MultiCriticActorCritic
    runner_module.MultiCriticPPO = MultiCriticPPO
