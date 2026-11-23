"""Episode-boundary curriculum for Stage 1. No simulator dependencies."""

from __future__ import annotations

import torch

STATE_KEY = "loco_per_env"
WINDOW_SIZE = 8
PROMOTE_PASSES = 5
FALLBACK_PASSES = 2
FALLBACK_STREAK = 4
MIN_FALLBACK_LEVEL = 2


class LocoCurriculum:
    """Keep training level, historical mastery and the live episode assignment independent."""

    def __init__(self, num_envs: int, device: str, start_level: int, max_level: int, replay_prob: float):
        if not 0 <= start_level <= max_level <= 2 or not 0.0 <= replay_prob <= 1.0:
            raise ValueError("Invalid Stage 1 curriculum level or replay probability")
        self.max_level = max_level
        self.replay_prob = replay_prob
        self.start_level = start_level
        self.level = torch.full((num_envs,), start_level, dtype=torch.long, device=device)
        self.highest_passed = torch.full_like(self.level, start_level - 1)
        self.ep_level = self.level.clone()
        self.is_replay = torch.zeros_like(self.level, dtype=torch.bool)
        # -1 is unused, 0 is a failure, 1/2 are successful coverage categories.
        self.window = torch.full((num_envs, WINDOW_SIZE), -1, dtype=torch.int8, device=device)
        self.cursor = torch.zeros_like(self.level)
        self.fail_streak = torch.zeros_like(self.level)

    def sample(self, ids: torch.Tensor) -> None:
        current = self.level[ids]
        last_old = torch.minimum(current - 1, self.highest_passed[ids])
        replay = (last_old >= 0) & (torch.rand(len(ids), device=ids.device) < self.replay_prob)
        old_level = (torch.rand(len(ids), device=ids.device) * (last_old + 1)).long()
        self.ep_level[ids] = torch.where(replay, old_level, current)
        self.is_replay[ids] = replay

    def settle(
        self, ids: torch.Tensor, evidence: torch.Tensor, *, moving: torch.Tensor, clean: torch.Tensor
    ) -> dict[str, float]:
        """Update the movement gate and measure idle outcomes at the latched level."""
        evidence = torch.where(clean, evidence, 0)
        episode_level = self.ep_level[ids]
        replay = self.is_replay[ids]
        frontier = moving & ~replay
        front_ids = ids[frontier]
        level = self.level[front_ids]
        front_evidence = evidence[frontier]
        cursor = self.cursor[front_ids]
        self.window[front_ids, cursor] = front_evidence.to(self.window.dtype)
        self.cursor[front_ids] = (cursor + 1) % WINDOW_SIZE
        streak = torch.where(front_evidence > 0, 0, self.fail_streak[front_ids] + 1)
        self.fail_streak[front_ids] = streak
        window = self.window[front_ids]
        full = (window >= 0).all(dim=-1)
        passes = (window > 0).sum(dim=-1)
        coverage = (window == 1).any(dim=-1) & (window == 2).any(dim=-1)
        passed_level = full & (passes >= PROMOTE_PASSES) & coverage
        fallback = (level >= MIN_FALLBACK_LEVEL) & ((streak >= FALLBACK_STREAK) | (full & (passes <= FALLBACK_PASSES)))
        highest = self.highest_passed[front_ids]
        self.highest_passed[front_ids] = torch.where(passed_level, torch.maximum(highest, level), highest)
        next_level = (level + passed_level.long() - fallback.long()).clamp_max(self.max_level)
        self.level[front_ids] = next_level
        changed = front_ids[next_level != level]
        self.window[changed] = -1
        self.cursor[changed] = 0
        self.fail_streak[changed] = 0

        levels = torch.arange(self.max_level + 1, device=ids.device).unsqueeze(1)
        selected = episode_level.unsqueeze(0) == levels
        front = selected & frontier
        old = selected & moving & replay
        idle = selected & ~moving
        passed = evidence > 0
        counts = (
            torch.stack(
                (
                    front.sum(dim=1),
                    (front & passed).sum(dim=1),
                    old.sum(dim=1),
                    (old & passed).sum(dim=1),
                    ((level == levels) & (next_level > level)).sum(dim=1),
                    ((level == levels) & fallback).sum(dim=1),
                    idle.sum(dim=1),
                    (idle & clean).sum(dim=1),
                ),
                dim=1,
            )
            .cpu()
            .tolist()
        )
        metrics = {}
        for index, (
            front_count,
            front_pass,
            old_count,
            old_pass,
            promoted,
            fell_back,
            idle_count,
            idle_pass,
        ) in enumerate(counts):
            prefix = f"LocoCurriculum/L{index}"
            metrics[f"{prefix}_frontier_samples"] = float(front_count)
            metrics[f"{prefix}_replay_samples"] = float(old_count)
            metrics[f"{prefix}_promoted_count"] = float(promoted)
            metrics[f"{prefix}_fallback_count"] = float(fell_back)
            metrics[f"{prefix}_idle_samples"] = float(idle_count)
            if front_count:
                metrics[f"{prefix}_frontier_pass"] = front_pass / front_count
            if old_count:
                metrics[f"{prefix}_replay_pass"] = old_pass / old_count
            if idle_count:
                metrics[f"{prefix}_idle_pass"] = idle_pass / idle_count
        return metrics

    def seed_levels(self, level: torch.Tensor | int, highest_passed: torch.Tensor | int) -> None:
        self.level[:] = level
        self.highest_passed[:] = highest_passed
        self.ep_level.copy_(self.level)
        self.is_replay.zero_()
        self.window.fill_(-1)
        self.cursor.zero_()
        self.fail_streak.zero_()

    def state_dict(self) -> dict:
        state = {"version": 1, "max_level": self.max_level}
        for name in ("level", "highest_passed", "window", "cursor", "fail_streak"):
            state[name] = getattr(self, name).detach().to("cpu", copy=True)
        return state

    def load_state_dict(self, state: dict, *, allow_resize: bool = False, transfer: bool = False) -> None:
        if state.get("version") != 1 or state.get("max_level") != self.max_level:
            raise ValueError("Incompatible per-env Stage 1 curriculum version or max level")
        limits = {
            "level": (0, self.max_level),
            "highest_passed": (-1, self.max_level),
            "window": (-1, 2),
            "cursor": (0, WINDOW_SIZE - 1),
            "fail_streak": (0, None),
        }
        values = {}
        for name, (lo, hi) in limits.items():
            value = torch.as_tensor(state[name], device=self.level.device)
            expected_tail = getattr(self, name).shape[1:]
            if value.ndim == 0 or value.shape[1:] != expected_tail or value.shape[0] == 0:
                raise ValueError(f"Invalid Stage 1 curriculum shape for {name}")
            if (value != value.long()).any() or (value < lo).any() or (hi is not None and (value > hi).any()):
                raise ValueError(f"Invalid Stage 1 curriculum value for {name}")
            values[name] = value
        saved_n = len(values["level"])
        if any(len(value) != saved_n for value in values.values()):
            raise ValueError("Mismatched Stage 1 curriculum checkpoint lengths")
        if transfer:
            # Physics or task transfer keeps the training distribution and starts new evidence windows.
            indices = torch.arange(len(self.level), device=self.level.device)
            if saved_n != len(self.level):
                joint_level = values["level"].long() * (self.max_level + 2) + values["highest_passed"].long()
                order = joint_level.argsort()
                midpoints = (2 * indices + 1) * saved_n // (2 * len(self.level))
                indices = order[midpoints]
            self.seed_levels(values["level"][indices], values["highest_passed"][indices])
        elif saved_n != len(self.level):
            if not allow_resize:
                raise ValueError("Stage 1 curriculum env count changed. Pass --reset_curriculum_on_resize.")
            self.seed_levels(self.start_level, self.start_level - 1)
        else:
            self.seed_levels(values["level"], values["highest_passed"])
            for name in ("window", "cursor", "fail_streak"):
                getattr(self, name).copy_(values[name])
