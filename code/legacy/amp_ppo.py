"""带对抗运动先验（AMP）风格奖励的 PPO。

改编自课程组 BadmintonLab-Motion 的 ``tasks/agents/amp_ppo.py``（MIT 许可，Copyright (c) 2026 BadmintonLab1898），
算法与原版相同：最小二乘判别器（参考动作目标 +1、策略目标 -1），风格奖励 ``max(0, 1 - (D-1)^2/4)``，
按每秒 ``amp_style_reward_weight`` 的密度加到任务奖励上；判别器带梯度惩罚和 logit 正则，用最近几轮的策略样本训练。

与原版的区别：参考动作可以用多个文件名模式挑选；去掉了 RSL-RL 3.1.2 用不到的 ``save``/``load``
（判别器的存取由 ``runner.AMPOnPolicyRunner`` 负责）；风格奖励在摔倒的那一步清零。
环境需要在每步的 ``extras["amp_transition"]`` 里给出最近 4 帧状态，见 ``FootworkEnv``。
"""

from __future__ import annotations

from collections import deque

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO

from .amp_motion import ReferenceMotionDataset


class AMPDiscriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(last_dim, hidden_dim), nn.ELU()))
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, transition: torch.Tensor) -> torch.Tensor:
        return self.network(transition)


class AMPPPO(PPO):
    def __init__(
        self,
        *args,
        amp_motion_dir: str | None = None,
        amp_motion_patterns: tuple[str, ...] | list[str] = ("Idle_*.npz", "*_step_*.npz"),
        amp_reward_dt: float = 0.02,
        amp_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        amp_learning_rate: float = 3.0e-5,
        amp_style_reward_weight: float = 1.0,
        amp_reward_clip: float = 1.0,
        amp_policy_samples_per_step: int = 256,
        amp_batch_size: int = 512,
        amp_discriminator_updates: int = 1,
        amp_discriminator_update_interval: int = 16,
        amp_replay_rollouts: int = 8,
        amp_expert_noise_std: float = 0.02,
        amp_gradient_penalty: float = 10.0,
        amp_logit_regularization: float = 0.001,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reference_motions = ReferenceMotionDataset(amp_motion_dir, tuple(amp_motion_patterns), self.device)
        self.discriminator = AMPDiscriminator(self.reference_motions.transition_dim, tuple(amp_hidden_dims)).to(
            self.device
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=amp_learning_rate, weight_decay=1.0e-5
        )
        self.amp_style_reward_weight = float(amp_style_reward_weight)
        self.amp_reward_dt = float(amp_reward_dt)
        self.amp_reward_clip = float(amp_reward_clip)
        self.amp_policy_samples_per_step = int(amp_policy_samples_per_step)
        self.amp_batch_size = int(amp_batch_size)
        self.amp_discriminator_updates = int(amp_discriminator_updates)
        self.amp_discriminator_update_interval = int(amp_discriminator_update_interval)
        self.amp_expert_noise_std = float(amp_expert_noise_std)
        self.amp_gradient_penalty = float(amp_gradient_penalty)
        self.amp_logit_regularization = float(amp_logit_regularization)
        self.amp_update_counter = 0
        self._amp_policy_samples: list[torch.Tensor] = []
        self._amp_replay_transitions: deque[torch.Tensor] = deque(maxlen=int(amp_replay_rollouts))
        self._style_sum = 0.0
        self._style_count = 0
        self._policy_prob_sum = 0.0
        self._latest_discriminator_metrics = (0.0, 0.0, 0.0, 0.0)
        names = ", ".join(p.stem.replace("_FINAL", "") for p in self.reference_motions.files)
        print(
            f"[INFO] AMP：{len(self.reference_motions.files)} 段参考动作（{names}），"
            f"共 {sum(self.reference_motions.clip_seconds):.1f} s、{self.reference_motions.transitions.shape[0]} 个样本；"
            f"风格奖励 {self.amp_style_reward_weight}/s"
        )

    @staticmethod
    def _expert_probability(discriminator_output: torch.Tensor) -> torch.Tensor:
        # 最小二乘目标是参考 +1、策略 -1；这个换算只用于日志
        return torch.sigmoid(2.0 * discriminator_output)

    def discriminator_checkpoint(self) -> dict:
        return {
            "amp_discriminator_state_dict": self.discriminator.state_dict(),
            "amp_discriminator_optimizer_state_dict": self.discriminator_optimizer.state_dict(),
            "amp_update_counter": self.amp_update_counter,
            "amp_reference_files": [p.name for p in self.reference_motions.files],
        }

    def load_discriminator_checkpoint(self, checkpoint: dict, load_optimizer: bool = True) -> None:
        files = checkpoint.get("amp_reference_files")
        current = [p.name for p in self.reference_motions.files]
        if files is not None and files != current:
            raise ValueError(f"判别器存档用的参考动作 {files} 与当前配置 {current} 不同")
        self.discriminator.load_state_dict(checkpoint["amp_discriminator_state_dict"], strict=True)
        if load_optimizer and "amp_discriminator_optimizer_state_dict" in checkpoint:
            self.discriminator_optimizer.load_state_dict(checkpoint["amp_discriminator_optimizer_state_dict"])
        self.amp_update_counter = int(checkpoint.get("amp_update_counter", 0))
        self._amp_policy_samples.clear()
        self._amp_replay_transitions.clear()

    def process_env_step(self, obs, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        amp_transition = extras.get("amp_transition")
        if amp_transition is None:
            raise KeyError("AMP 训练需要环境在 extras['amp_transition'] 里给出最近 4 帧状态（cfg.enable_amp=True）")
        amp_transition = amp_transition.to(self.device)
        normalized = self.reference_motions.normalize(amp_transition)
        output = self.discriminator(normalized).squeeze(-1)
        style = (1.0 - 0.25 * (output - 1.0).square()).clamp(min=0.0, max=self.amp_reward_clip)
        fallen = extras.get("amp_fallen")
        if fallen is not None:
            style = style * (~fallen.to(self.device)).float()
        # 风格奖励按密度计：与环境里乘过 dt 的任务奖励同一口径
        rewards_with_style = rewards + self.amp_reward_dt * self.amp_style_reward_weight * style

        count = min(self.amp_policy_samples_per_step, amp_transition.shape[0])
        if count > 0:
            choice = torch.randperm(amp_transition.shape[0], device=self.device)[:count]
            # runner 在 inference_mode 里采样；判别器训练要普通张量
            with torch.inference_mode(False):
                self._amp_policy_samples.append(amp_transition[choice].detach().clone())
        self._style_sum += float(style.mean())
        self._policy_prob_sum += float(self._expert_probability(output).mean())
        self._style_count += 1
        super().process_env_step(obs, rewards_with_style, dones, extras)

    def _update_discriminator(self) -> tuple[float, float, float, float]:
        if self._amp_policy_samples:
            self._amp_replay_transitions.append(torch.cat(self._amp_policy_samples, dim=0))
            self._amp_policy_samples.clear()
        if not self._amp_replay_transitions or self.amp_update_counter % self.amp_discriminator_update_interval != 0:
            return self._latest_discriminator_metrics
        policy_transitions = torch.cat(tuple(self._amp_replay_transitions), dim=0)
        totals = [0.0, 0.0, 0.0, 0.0]
        for _ in range(self.amp_discriminator_updates):
            idx = torch.randint(policy_transitions.shape[0], (self.amp_batch_size,), device=self.device)
            policy_batch = self.reference_motions.normalize(policy_transitions[idx]).detach()
            expert_batch = self.reference_motions.normalize(self.reference_motions.sample(self.amp_batch_size)).detach()
            if self.amp_expert_noise_std > 0.0:
                expert_batch = expert_batch + self.amp_expert_noise_std * torch.randn_like(expert_batch)
            expert_batch.requires_grad_(True)
            policy_output = self.discriminator(policy_batch)
            expert_output = self.discriminator(expert_batch)
            classification = 0.5 * ((expert_output - 1.0).square().mean() + (policy_output + 1.0).square().mean())
            grad = torch.autograd.grad(expert_output.sum(), expert_batch, create_graph=True, retain_graph=True)[0]
            gradient_penalty = grad.square().sum(dim=-1).mean()
            logit_reg = expert_output.square().mean() + policy_output.square().mean()
            loss = classification + self.amp_gradient_penalty * gradient_penalty + self.amp_logit_regularization * logit_reg
            self.discriminator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 10.0)
            self.discriminator_optimizer.step()
            totals[0] += float(loss)
            totals[1] += float(self._expert_probability(expert_output).mean())
            totals[2] += float(self._expert_probability(policy_output).mean())
            totals[3] += float(gradient_penalty)
        n = max(1, self.amp_discriminator_updates)
        self._latest_discriminator_metrics = tuple(t / n for t in totals)
        return self._latest_discriminator_metrics

    def update(self) -> dict[str, float]:
        loss, expert_prob, policy_prob, penalty = self._update_discriminator()
        loss_dict = super().update()
        self.amp_update_counter += 1
        steps = max(self._style_count, 1)
        loss_dict.update(
            {
                "amp_discriminator": loss,
                "amp_expert_probability": expert_prob,
                "amp_policy_probability": policy_prob,
                "amp_gradient_penalty": penalty,
                "amp_style_reward": self._style_sum / steps,
                "amp_policy_probability_rollout": self._policy_prob_sum / steps,
            }
        )
        self._style_sum = self._policy_prob_sum = 0.0
        self._style_count = 0
        return loss_dict

    def train_mode(self) -> None:
        self.policy.train()
        if self.rnd:
            self.rnd.train()
        self.discriminator.train()

    def eval_mode(self) -> None:
        self.policy.eval()
        if self.rnd:
            self.rnd.eval()
        self.discriminator.eval()
