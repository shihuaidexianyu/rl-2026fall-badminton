"""Goal-conditioned PPO with a motion prior learned only from new reference transitions.

The discriminator sees consecutive local motion features, not task observations,
absolute world positions or a reference frame index. It cannot command the robot.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .policy import PipelinePPO


class MotionPriorPPO(PipelinePPO):
    """Add a gated LSGAN motion reward and train its discriminator on each rollout.

    The runner attaches the new-data feature sequence after construction and sets
    ``motion_prior_env``. The environment supplies the post-action feature before
    any reset through ``extras['motion_prior_next']``. Only moving transitions
    marked ``motion_prior_active`` receive a prior reward or train the discriminator.
    The gate may be boolean or a finite float in [0,1] for smooth stopping fade-out.
    """

    def __init__(
        self, *args, motion_prior_learning_rate=1e-4, motion_prior_reward_weight=.5,
        motion_prior_epochs=2, motion_prior_gradient_penalty=5., motion_prior_dt=.02,
        motion_prior_batch_size=1024, motion_prior_mini_batches=4, **kwargs,
    ):
        if kwargs.get("teacher_learning_rate", 0.) != 0.:
            raise ValueError("New-data motion prior cannot use an old-policy teacher")
        super().__init__(*args, **kwargs)
        values = (motion_prior_learning_rate, motion_prior_reward_weight, motion_prior_gradient_penalty,
                  motion_prior_dt)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError("Motion-prior parameters must be finite")
        if motion_prior_learning_rate <= 0 or motion_prior_reward_weight < 0 or motion_prior_dt <= 0:
            raise ValueError("Motion-prior learning rate/dt must be positive and reward nonnegative")
        if motion_prior_gradient_penalty < 0 or min(motion_prior_epochs, motion_prior_batch_size,
                                                   motion_prior_mini_batches) < 1:
            raise ValueError("Invalid motion-prior training schedule")
        self.motion_prior_learning_rate = float(motion_prior_learning_rate)
        self.motion_prior_reward_weight = float(motion_prior_reward_weight)
        self.motion_prior_epochs = int(motion_prior_epochs)
        self.motion_prior_gradient_penalty = float(motion_prior_gradient_penalty)
        self.motion_prior_dt = float(motion_prior_dt)
        self.motion_prior_batch_size = int(motion_prior_batch_size)
        self.motion_prior_mini_batches = int(motion_prior_mini_batches)
        self.motion_prior_env = None
        self.motion_prior_discriminator = None
        self.motion_prior_optimizer = None
        self.motion_prior_mean = self.motion_prior_std = self.motion_prior_expert_pairs = None
        self.motion_prior_updates = 0
        self._motion_prior_previous = None
        self._motion_prior_pairs = []
        self._motion_prior_masks = []
        self._motion_prior_reward_sum = 0.
        self._motion_prior_active_sum = 0.
        self._motion_prior_gate_sum = 0.
        self._motion_prior_sample_count = 0

    def attach_motion_prior(self, reference_features):
        """Build a discriminator and adjacent expert pairs from named new data.

        Features must be from one finite contiguous sequence. The final frame is
        never paired with the first, avoiding a fabricated loop seam.
        """
        if self.motion_prior_discriminator is not None:
            raise RuntimeError("Motion prior is already attached")
        reference = torch.as_tensor(reference_features, device=self.device, dtype=torch.float32)
        if reference.ndim != 2 or min(reference.shape) < 2 or not torch.isfinite(reference).all():
            raise ValueError("Motion reference must be finite [T>=2,D>=2] features")
        with torch.inference_mode(False):
            reference = reference.detach().clone()
            self.motion_prior_mean = reference.mean(0)
            self.motion_prior_std = reference.std(0, unbiased=False).clamp_min(.1)
            self.motion_prior_expert_pairs = torch.cat((reference[:-1], reference[1:]), -1)
            dimension = reference.shape[-1]*2
            self.motion_prior_discriminator = nn.Sequential(
                nn.Linear(dimension, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1)
            ).to(self.device)
            self.motion_prior_optimizer = torch.optim.Adam(
                self.motion_prior_discriminator.parameters(), lr=self.motion_prior_learning_rate
            )

    def _require_motion_prior(self):
        if self.motion_prior_discriminator is None:
            raise RuntimeError("MotionPriorPPO requires attach_motion_prior(new_reference_features)")
        if self.teacher is not None or self.teacher_optimizer is not None:
            raise ValueError("New-data motion prior cannot query an old-policy teacher")

    def _normalize_pairs(self, pairs):
        mean = self.motion_prior_mean.repeat(2)
        std = self.motion_prior_std.repeat(2)
        return ((pairs-mean)/std).clamp(-5., 5.)

    def _validate_features(self, values, name, expected_count=None):
        values = torch.as_tensor(values, device=self.device, dtype=torch.float32)
        if (values.ndim != 2 or values.shape[-1] != self.motion_prior_mean.numel()
                or (expected_count is not None and values.shape[0] != expected_count)
                or not torch.isfinite(values).all()):
            raise ValueError(f"Invalid finite motion-prior {name} feature matrix")
        return values

    def act(self, obs):
        self._require_motion_prior()
        if self.motion_prior_env is None:
            raise RuntimeError("Runner must set motion_prior_env before collecting actions")
        if self._motion_prior_previous is not None:
            raise RuntimeError("Missing process_env_step for previous motion-prior action")
        feature = self._validate_features(self.motion_prior_env.motion_prior_features(), "previous")
        # These tensors survive the inference-mode rollout and must be regular
        # tensors when the discriminator later computes input gradients.
        with torch.inference_mode(False):
            self._motion_prior_previous = feature.detach().clone()
        return super().act(obs)

    def motion_prior_reward(self, pairs, active):
        """A bounded reward rate, integrated once with the explicit control dt."""
        self._require_motion_prior()
        with torch.no_grad():
            score = self.motion_prior_discriminator(self._normalize_pairs(pairs)).squeeze(-1)
            rate = (1-.25*(score-1).square()).clamp(0., 1.)
            return rate*self.motion_prior_reward_weight*self.motion_prior_dt*active

    def process_env_step(self, obs, rewards, dones, extras):
        self._require_motion_prior()
        if self._motion_prior_previous is None:
            raise RuntimeError("Motion-prior transition has no action-before feature")
        extras = dict(extras)
        if "motion_prior_next" not in extras or "motion_prior_active" not in extras:
            raise KeyError("Environment must provide reset-before motion_prior_next and motion_prior_active")
        following = self._validate_features(extras.pop("motion_prior_next"), "next", len(rewards))
        active = torch.as_tensor(extras.pop("motion_prior_active"), device=self.device)
        if (active.shape != rewards.shape or not (active.dtype == torch.bool or active.is_floating_point())
                or not torch.isfinite(active).all() or (active < 0).any() or (active > 1).any()):
            raise ValueError("motion_prior_active must be a bool or finite [0,1] float vector matching rewards")
        if len(self._motion_prior_previous) != len(rewards):
            raise ValueError("Action-before feature count does not match environment rewards")
        with torch.inference_mode(False):
            pairs = torch.cat((self._motion_prior_previous, following.detach()), -1).clone()
            mask = active.detach().clone()
        extra_reward = self.motion_prior_reward(pairs, mask)
        self._motion_prior_pairs.append(pairs)
        self._motion_prior_masks.append(mask)
        self._motion_prior_previous = None
        self._motion_prior_reward_sum += extra_reward.detach().sum()
        self._motion_prior_active_sum += (mask > 0).float().sum()
        self._motion_prior_gate_sum += mask.float().sum()
        self._motion_prior_sample_count += len(rewards)
        super().process_env_step(obs, rewards+extra_reward, dones, extras)

    def _update_discriminator(self, pairs):
        totals = {"motion_prior_discriminator": 0., "motion_prior_gradient_penalty": 0.,
                  "motion_prior_expert_score": 0., "motion_prior_policy_score": 0.}
        count = 0
        for _ in range(self.motion_prior_epochs):
            for _ in range(self.motion_prior_mini_batches):
                batch_size = min(self.motion_prior_batch_size, len(pairs))
                policy_ids = torch.randint(len(pairs), (batch_size,), device=self.device)
                expert_ids = torch.randint(len(self.motion_prior_expert_pairs), (batch_size,), device=self.device)
                policy = self._normalize_pairs(pairs[policy_ids]).detach()
                expert = self._normalize_pairs(self.motion_prior_expert_pairs[expert_ids]).detach().requires_grad_(True)
                policy_score = self.motion_prior_discriminator(policy).squeeze(-1)
                expert_score = self.motion_prior_discriminator(expert).squeeze(-1)
                classification = .5*((expert_score-1).square().mean()+(policy_score+1).square().mean())
                gradient = torch.autograd.grad(expert_score.sum(), expert, create_graph=True)[0]
                penalty = gradient.square().sum(-1).mean()
                loss = classification+self.motion_prior_gradient_penalty*penalty
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite motion-prior discriminator loss")
                self.motion_prior_optimizer.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.motion_prior_discriminator.parameters(), 1.)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite motion-prior discriminator gradients")
                self.motion_prior_optimizer.step()
                totals["motion_prior_discriminator"] += float(classification.detach())
                totals["motion_prior_gradient_penalty"] += float(penalty.detach())
                totals["motion_prior_expert_score"] += float(expert_score.detach().mean())
                totals["motion_prior_policy_score"] += float(policy_score.detach().mean())
                count += 1
        self.motion_prior_updates += 1
        return {name: value/count for name, value in totals.items()}

    def update(self):
        self._require_motion_prior()
        if self._motion_prior_previous is not None:
            raise RuntimeError("Incomplete motion-prior action/step pair at PPO update")
        if not self._motion_prior_pairs:
            raise RuntimeError("No motion-prior rollout collected before PPO update")
        pairs = torch.cat(self._motion_prior_pairs)
        gates = torch.cat(self._motion_prior_masks)
        active = gates > 0
        samples = self._motion_prior_sample_count
        prior_losses = {
            "motion_prior_reward_per_step": float(self._motion_prior_reward_sum/samples),
            "motion_prior_active_fraction": float(self._motion_prior_active_sum/samples),
            "motion_prior_gate_mean": float(self._motion_prior_gate_sum/samples),
        }
        if active.any():
            prior_losses.update(self._update_discriminator(pairs[active]))
        # PPO uses rewards from the discriminator that was fixed during rollout.
        # Only the next rollout sees the discriminator update above.
        losses = super().update()
        losses.update(prior_losses)
        self._motion_prior_pairs.clear()
        self._motion_prior_masks.clear()
        self._motion_prior_reward_sum = self._motion_prior_active_sum = self._motion_prior_gate_sum = 0.
        self._motion_prior_sample_count = 0
        if not all(math.isfinite(value) for value in losses.values()):
            raise FloatingPointError("Nonfinite motion-prior update statistics")
        return losses

    def training_state_dict(self):
        state = super().training_state_dict()
        if self.motion_prior_discriminator is not None:
            state["motion_prior"] = {
                "updates": self.motion_prior_updates,
                "discriminator": self.motion_prior_discriminator.state_dict(),
                "optimizer": self.motion_prior_optimizer.state_dict(),
                "mean": self.motion_prior_mean, "std": self.motion_prior_std,
                "expert_pairs": self.motion_prior_expert_pairs,
            }
        return state

    def load_training_state_dict(self, state, load_optimizer=True):
        self._require_motion_prior()
        prior = state.get("motion_prior")
        if prior is None:
            raise ValueError("Checkpoint has no new-data motion-prior training state")
        pairs = prior["expert_pairs"].to(self.device)
        if pairs.shape != self.motion_prior_expert_pairs.shape or not torch.allclose(
            pairs, self.motion_prior_expert_pairs, atol=1e-6, rtol=1e-5
        ):
            raise ValueError("Checkpoint motion reference differs from configured new data")
        for key in ("mean", "std"):
            value = prior[key].to(self.device)
            if value.shape != self.motion_prior_mean.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid saved motion-prior {key}")
            if key == "std" and (value < .1).any():
                raise ValueError("Invalid saved motion-prior standard deviation")
        super().load_training_state_dict(state, load_optimizer=load_optimizer)
        self.motion_prior_discriminator.load_state_dict(prior["discriminator"])
        if not all(torch.isfinite(p).all() for p in self.motion_prior_discriminator.parameters()):
            raise ValueError("Nonfinite saved motion-prior discriminator")
        if load_optimizer:
            self.motion_prior_optimizer.load_state_dict(prior["optimizer"])
        self.motion_prior_mean = prior["mean"].to(self.device).clone()
        self.motion_prior_std = prior["std"].to(self.device).clone()
        self.motion_prior_updates = int(prior["updates"])

    def reset_training_state(self):
        """Start a new schedule/Adam state while retaining the learned discriminator."""
        super().reset_training_state()
        self.motion_prior_updates = 0
        if self.motion_prior_discriminator is not None:
            self.motion_prior_optimizer = torch.optim.Adam(
                self.motion_prior_discriminator.parameters(), lr=self.motion_prior_learning_rate
            )
        self._motion_prior_previous = None
        self._motion_prior_pairs.clear()
        self._motion_prior_masks.clear()
        self._motion_prior_reward_sum = self._motion_prior_active_sum = self._motion_prior_gate_sum = 0.
        self._motion_prior_sample_count = 0
