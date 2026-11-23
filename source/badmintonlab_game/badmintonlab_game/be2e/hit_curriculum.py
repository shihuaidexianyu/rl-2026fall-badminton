"""Episode-boundary course for Stage 2A and 2B (pure torch)."""

from __future__ import annotations

import torch

STATE_KEY = "hit_2ab_per_env"
SERVE, RECEIVE, RALLY = 1, 2, 3
RETURN_WINDOW = 8
SERVE_WINDOW = 4
PROMOTE_RETURNS = 6
FALLBACK_RETURNS = 2
FALLBACK_STREAK = 4
REPLAY_PROBABILITY = 0.25


class HitCurriculum:
    """Level 0 is near-body 2A. Levels 1 onward use the 2B distance table."""

    def __init__(self, num_envs: int, device: str, start_level: int, max_level: int, bridge_steps: int):
        if not 0 <= start_level <= max_level or max_level < 1:
            raise ValueError("Invalid Stage 2A/2B curriculum levels")
        self.start_level = start_level
        self.max_level = max_level
        self.bridge_steps = max(1, bridge_steps)
        self.level = torch.full((num_envs,), start_level, dtype=torch.long, device=device)
        self.highest_passed = torch.full_like(self.level, start_level - 1)
        self.ep_level = self.level.clone()
        self.is_replay = torch.zeros_like(self.level, dtype=torch.bool)
        self.ep_bridge = torch.zeros_like(self.level, dtype=torch.float)
        self.bridge_elapsed = torch.full_like(self.level, self.bridge_steps if start_level else 0)
        # -1 is unused, -2 a fall, 0 another failure, 1 a receive pass, 2 a rally pass.
        self.returns = torch.full((num_envs, RETURN_WINDOW), -1, device=device, dtype=torch.int8)
        self.serves = torch.full((num_envs, SERVE_WINDOW), -1, device=device, dtype=torch.int8)
        self.return_cursor = torch.zeros_like(self.level)
        self.serve_cursor = torch.zeros_like(self.level)
        self.fail_streak = torch.zeros_like(self.level)

    def sample(self, ids: torch.Tensor) -> None:
        current = self.level[ids]
        last_old = torch.minimum(current - 1, self.highest_passed[ids])
        replay = (last_old >= 0) & (torch.rand(len(ids), device=ids.device) < REPLAY_PROBABILITY)
        old_level = (torch.rand(len(ids), device=ids.device) * (last_old + 1)).long()
        active = torch.where(replay, old_level, current)
        self.ep_level[ids] = active
        self.is_replay[ids] = replay
        bridge = 1.0 - self.bridge_elapsed[ids].float() / self.bridge_steps
        self.ep_bridge[ids] = torch.where(active == 0, 1.0, bridge)

    def settle(
        self, ids: torch.Tensor, task: torch.Tensor, passed: torch.Tensor, fallen: torch.Tensor, steps: torch.Tensor
    ) -> dict[str, float]:
        """Consume one finished episode per id. Only frontier attempts can advance its course."""
        passed = passed & ~fallen
        level_at_start = self.ep_level[ids]
        replay = self.is_replay[ids]
        frontier = ~replay & (task >= SERVE)
        front_ids = ids[frontier]
        level = self.level[front_ids]
        active_2b = level > 0
        self.bridge_elapsed[front_ids] = (self.bridge_elapsed[front_ids] + steps[frontier] * active_2b).clamp_max(
            self.bridge_steps
        )

        serve_mask = frontier & (task == SERVE)
        serve_ids = ids[serve_mask]
        cursor = self.serve_cursor[serve_ids]
        self.serves[serve_ids, cursor] = passed[serve_mask].to(self.serves.dtype)
        self.serve_cursor[serve_ids] = (cursor + 1) % SERVE_WINDOW

        return_mask = frontier & (task >= RECEIVE)
        return_ids = ids[return_mask]
        cursor = self.return_cursor[return_ids]
        category = torch.where(task[return_mask] == RALLY, 2, 1)
        evidence = torch.where(passed[return_mask], category, torch.where(fallen[return_mask], -2, 0))
        self.returns[return_ids, cursor] = evidence.to(self.returns.dtype)
        self.return_cursor[return_ids] = (cursor + 1) % RETURN_WINDOW
        self.fail_streak[return_ids] = torch.where(passed[return_mask], 0, self.fail_streak[return_ids] + 1)

        window = self.returns[front_ids]
        full = (window != -1).all(dim=1)
        n_passes = (window > 0).sum(dim=1)
        receive_pass = (window == 1).any(dim=1)
        rally_pass = (window == 2).any(dim=1)
        a_pass = (self.serves[front_ids] == 1).all(dim=1) & (window != -2).all(dim=1)
        passed_level = full & (n_passes >= PROMOTE_RETURNS) & receive_pass & torch.where(active_2b, rally_pass, a_pass)
        fallback = active_2b & (
            (self.fail_streak[front_ids] >= FALLBACK_STREAK) | (full & (n_passes <= FALLBACK_RETURNS))
        )
        next_level = (level + passed_level.long() - fallback.long()).clamp(0, self.max_level)
        self.level[front_ids] = next_level
        highest = self.highest_passed[front_ids]
        self.highest_passed[front_ids] = torch.where(passed_level, torch.maximum(highest, level), highest)
        self.bridge_elapsed[front_ids[(level == 0) & (next_level > 0)]] = 0
        self._clear_evidence(front_ids[next_level != level])

        levels = torch.arange(self.max_level + 1, device=ids.device).unsqueeze(1)
        selected = levels == level_at_start
        metrics = {}
        columns = []
        for kind, code in (("serve", SERVE), ("receive", RECEIVE), ("rally", RALLY)):
            for scope, included in (("frontier", ~replay), ("replay", replay)):
                mask = selected & (task == code) & included
                columns.append((f"{scope}_{kind}", mask.sum(dim=1), (mask & passed).sum(dim=1)))
        totals = (
            torch.stack(
                [number for _, samples, successes in columns for number in (samples, successes)]
                + [((levels == level) & (next_level > level)).sum(dim=1), ((levels == level) & fallback).sum(dim=1)],
                dim=1,
            )
            .cpu()
            .tolist()
        )
        for index, row in enumerate(totals):
            prefix = f"Hit2ABCurriculum/L{index}"
            for column, (name, _, _) in enumerate(columns):
                n, ok = row[2 * column : 2 * column + 2]
                if n:
                    metrics[f"{prefix}_{name}_samples"] = float(n)
                    metrics[f"{prefix}_{name}_pass"] = ok / n
            if row[-2]:
                metrics[f"{prefix}_promoted_count"] = float(row[-2])
            if row[-1]:
                metrics[f"{prefix}_fallback_count"] = float(row[-1])
        return metrics

    def _clear_evidence(self, ids: torch.Tensor) -> None:
        self.returns[ids] = -1
        self.serves[ids] = -1
        self.return_cursor[ids] = 0
        self.serve_cursor[ids] = 0
        self.fail_streak[ids] = 0

    def seed(self, level: int | torch.Tensor, highest: int | torch.Tensor, bridge_elapsed: int | torch.Tensor) -> None:
        self.level[:] = level
        self.highest_passed[:] = highest
        self.bridge_elapsed[:] = bridge_elapsed
        ids = torch.arange(len(self.level), device=self.level.device)
        self._clear_evidence(ids)
        self.sample(ids)

    _LIMITS = {
        "level": (0, "max_level"),
        "highest_passed": (-1, "max_level"),
        "bridge_elapsed": (0, "bridge_steps"),
        "returns": (-2, 2),
        "serves": (-1, 1),
        "return_cursor": (0, RETURN_WINDOW - 1),
        "serve_cursor": (0, SERVE_WINDOW - 1),
        "fail_streak": (0, None),
    }

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "max_level": self.max_level,
            "bridge_steps": self.bridge_steps,
            **{name: getattr(self, name).detach().to("cpu", copy=True) for name in self._LIMITS},
        }

    def load_state_dict(self, state: dict, *, allow_resize: bool = False) -> None:
        if state.get("version") != 1 or state.get("max_level") != self.max_level:
            raise ValueError("Incompatible per-environment Stage 2A/2B curriculum")
        saved_bridge_steps = int(state["bridge_steps"])
        if saved_bridge_steps < 1:
            raise ValueError("Invalid Stage 2A/2B bridge duration")
        saved_n = len(state["level"])
        values = {}
        for name, (low, high) in self._LIMITS.items():
            value = torch.as_tensor(state[name], device=self.level.device)
            if high == "max_level":
                high = self.max_level
            elif high == "bridge_steps":
                high = saved_bridge_steps
            shape = (saved_n, *getattr(self, name).shape[1:])
            if saved_n < 1 or value.shape != shape:
                raise ValueError(f"Invalid Stage 2A/2B curriculum shape for {name}")
            if (value != value.long()).any() or (value < low).any() or (high is not None and (value > high).any()):
                raise ValueError(f"Invalid Stage 2A/2B curriculum value for {name}")
            values[name] = value
        if saved_n != len(self.level):
            if not allow_resize:
                raise ValueError("Stage 2A/2B env count changed. Pass --reset_curriculum_on_resize.")
            self.seed(self.start_level, self.start_level - 1, self.bridge_steps if self.start_level else 0)
            return
        values["bridge_elapsed"] = values["bridge_elapsed"] * self.bridge_steps // saved_bridge_steps
        for name, value in values.items():
            getattr(self, name).copy_(value)
