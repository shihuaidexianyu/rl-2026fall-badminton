"""Local failure checkpoints and persistent pools for V3 counterfactual training.

The normal rollout owns a small instrumented subset of courts. Only those courts are
snapshotted, in court-local coordinates, and only actual failure cases enter the
persistent pool. A separate specialist process restores one case at a time, leaving
the normal full-rally rollout physically and computationally isolated.

This module deliberately has no Isaac imports so state/pool/PPO semantics can be
unit-tested without starting Isaac Sim.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

FAILURE_KINDS = ("fall", "foul", "out", "net", "own_side", "missed_return")
CONTACT_OUTCOME_KINDS = frozenset(("foul", "out", "net", "own_side"))
WINDOW_KINDS = frozenset(("opponent_hit", "rally_start", "pre_fall", "pre_failure"))
EXPLORATION_ARM_NAMES = ("base", "upper", "leg", "both")


def balanced_exploration_arm(branch_index: int) -> str:
    """Assign equal branch counts to each intervention without adaptive statistics."""
    if branch_index < 0:
        raise ValueError("Branch index must be non-negative")
    return EXPLORATION_ARM_NAMES[branch_index % len(EXPLORATION_ARM_NAMES)]


@dataclass
class DelayBufferState:
    time_lags: torch.Tensor
    num_pushes: torch.Tensor
    buffer: torch.Tensor | None
    pointer: int

    def select(self, index: int) -> DelayBufferState:
        return DelayBufferState(
            time_lags=self.time_lags[index : index + 1].clone(),
            num_pushes=self.num_pushes[index : index + 1].clone(),
            buffer=None if self.buffer is None else self.buffer[:, index : index + 1].clone(),
            pointer=self.pointer,
        )

    def to(self, device: torch.device) -> DelayBufferState:
        return DelayBufferState(
            time_lags=self.time_lags.to(device),
            num_pushes=self.num_pushes.to(device),
            buffer=None if self.buffer is None else self.buffer.to(device),
            pointer=self.pointer,
        )

    def rotated_to(self, target_pointer: int) -> torch.Tensor | None:
        """Rotate ring buffer along time axis so reading at ``target_pointer`` is bit-exact."""
        if self.buffer is None:
            return None
        max_len = int(self.buffer.shape[0])
        if max_len <= 1 or self.pointer < 0:
            return self.buffer.clone()
        shift = (int(target_pointer) - int(self.pointer)) % max_len
        if shift == 0:
            return self.buffer.clone()
        return torch.roll(self.buffer, shifts=shift, dims=0)


@dataclass
class CourtStateSnapshot:
    """A batch of independent court states expressed in court-local coordinates."""

    tensors: dict[str, torch.Tensor]
    delays: dict[str, DelayBufferState]
    counters: dict[str, int]

    def select(self, index: int) -> CourtStateSnapshot:
        return CourtStateSnapshot(
            tensors={key: value[index : index + 1].clone() for key, value in self.tensors.items()},
            delays={key: value.select(index) for key, value in self.delays.items()},
            counters=dict(self.counters),
        )

    def to(self, device: torch.device) -> CourtStateSnapshot:
        return CourtStateSnapshot(
            tensors={key: value.to(device) for key, value in self.tensors.items()},
            delays={key: value.to(device) for key, value in self.delays.items()},
            counters=dict(self.counters),
        )


@dataclass
class RewindRecord:
    state: CourtStateSnapshot
    action_both: torch.Tensor
    learner_h: torch.Tensor
    learner_last_a: torch.Tensor
    ref_h: torch.Tensor
    court_reset: torch.Tensor
    court_fell: torch.Tensor
    min_racket_distance: torch.Tensor
    extra_scene_write: bool = False
    learner_raw_obs: torch.Tensor | None = None


@dataclass
class FailureCase:
    """One local pre-failure state and a ``[T, 2, A]`` original action tape."""

    case_id: str
    state: CourtStateSnapshot
    action_both: torch.Tensor
    extra_scene_writes: list[bool]
    learner_h: torch.Tensor
    learner_last_a: torch.Tensor
    ref_h: torch.Tensor
    court_reset: torch.Tensor
    court_fell: torch.Tensor
    min_racket_distance: torch.Tensor
    learner_side: int
    opponent_group: str
    failure_kind: str
    source_court: int
    source_iteration: int
    source_step: int
    window_kind: str = "pre_failure"
    learner_contact_offset: int = -1
    uses: int = 0
    validated: bool = False
    split: str = "train"
    review_state: str = "active"
    review_interval: int = 0
    due_step: int = 0
    successful_reviews: int = 0
    review_lapses: int = 0
    review_attempts: int = 0
    eval_branches: int = 0
    eval_successes: int = 0
    last_review_step: int = -1
    last_recovery_rate: float = 0.0
    exploration_stats: dict[str, dict[str, float | int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    pre_obs_raw: torch.Tensor | None = None
    pre_last_a: torch.Tensor | None = None
    pre_resets: torch.Tensor | None = None
    saveability_feats: torch.Tensor | None = None
    unrecoverable_strikes: int = 0

    @property
    def length(self) -> int:
        return int(self.action_both.shape[0])

    @property
    def control_length(self) -> int:
        """Original actionable prefix; later frames only adjudicate the outgoing shot."""
        if self.window_kind == "opponent_hit" and self.failure_kind != "fall" and self.learner_contact_offset >= 0:
            return self.learner_contact_offset + 1
        return self.length

    def to(self, device: torch.device) -> FailureCase:
        return FailureCase(
            case_id=self.case_id,
            state=self.state.to(device),
            action_both=self.action_both.to(device),
            extra_scene_writes=list(self.extra_scene_writes),
            learner_h=self.learner_h.to(device),
            learner_last_a=self.learner_last_a.to(device),
            ref_h=self.ref_h.to(device),
            court_reset=self.court_reset.to(device),
            court_fell=self.court_fell.to(device),
            min_racket_distance=self.min_racket_distance.to(device),
            learner_side=self.learner_side,
            opponent_group=self.opponent_group,
            failure_kind=self.failure_kind,
            source_court=self.source_court,
            source_iteration=self.source_iteration,
            source_step=self.source_step,
            window_kind=self.window_kind,
            learner_contact_offset=self.learner_contact_offset,
            uses=self.uses,
            validated=self.validated,
            split=self.split,
            review_state=self.review_state,
            review_interval=self.review_interval,
            due_step=self.due_step,
            successful_reviews=self.successful_reviews,
            review_lapses=self.review_lapses,
            review_attempts=self.review_attempts,
            eval_branches=self.eval_branches,
            eval_successes=self.eval_successes,
            last_review_step=self.last_review_step,
            last_recovery_rate=self.last_recovery_rate,
            exploration_stats={name: dict(stats) for name, stats in self.exploration_stats.items()},
            metadata=dict(self.metadata),
            pre_obs_raw=None if self.pre_obs_raw is None else self.pre_obs_raw.to(device),
            pre_last_a=None if self.pre_last_a is None else self.pre_last_a.to(device),
            pre_resets=None if self.pre_resets is None else self.pre_resets.to(device),
            saveability_feats=None if self.saveability_feats is None else self.saveability_feats.to(device),
            unrecoverable_strikes=int(self.unrecoverable_strikes),
        )


class FailureRewindRing:
    """Chronological local checkpoints for a fixed instrumented court subset."""

    def __init__(self, capacity: int):
        if int(capacity) < 1:
            raise ValueError("Rewind capacity must be positive")
        self.capacity = int(capacity)
        self._records: deque[RewindRecord] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()

    def append(self, record: RewindRecord) -> None:
        self._records.append(
            RewindRecord(
                state=record.state,
                action_both=record.action_both.clone(),
                learner_h=record.learner_h.clone(),
                learner_last_a=record.learner_last_a.clone(),
                ref_h=record.ref_h.clone(),
                court_reset=record.court_reset.clone(),
                court_fell=record.court_fell.clone(),
                min_racket_distance=record.min_racket_distance.clone(),
                extra_scene_write=False,
                learner_raw_obs=None if record.learner_raw_obs is None else record.learner_raw_obs.clone(),
            )
        )

    def mark_last_scene_write(self) -> None:
        """Record the zero-time all-court writer used after normal-rollout resets."""
        if self._records:
            self._records[-1].extra_scene_write = True

    def make_case(
        self,
        local_index: int,
        court_age: int,
        *,
        case_id: str,
        learner_side: int,
        opponent_group: str,
        failure_kind: str,
        source_court: int,
        source_iteration: int,
        source_step: int,
        window_kind: str = "pre_failure",
        learner_contact_offset: int = -1,
        require_full_window: bool = False,
        prefix_steps: int = 0,
    ) -> FailureCase | None:
        """Extract one complete causal window without retaining other courts."""
        requested = max(int(court_age), 0)
        if requested < 1 or failure_kind not in FAILURE_KINDS or window_kind not in WINDOW_KINDS:
            return None
        if require_full_window and requested > len(self._records):
            return None
        length = min(requested, len(self._records))
        if length < 1 or not (-1 <= learner_contact_offset < length):
            return None
        if window_kind == "opponent_hit":
            if failure_kind in CONTACT_OUTCOME_KINDS and learner_contact_offset < 0:
                return None
            if failure_kind == "missed_return" and learner_contact_offset >= 0:
                return None
        all_records = list(self._records)
        start_idx = len(all_records) - length
        records = all_records[start_idx:]
        start = records[0]
        if bool(start.court_fell[local_index, learner_side]):
            return None
        pre_obs_raw = None
        pre_last_a = None
        pre_resets = None
        if prefix_steps > 0 and start_idx > 0 and not bool(start.court_reset[local_index]):
            prefix_recs: list[RewindRecord] = []
            lo_idx = max(0, start_idx - int(prefix_steps))
            for idx in range(start_idx - 1, lo_idx - 1, -1):
                rec = all_records[idx]
                if rec.learner_raw_obs is None:
                    break
                prefix_recs.append(rec)
                if bool(rec.court_reset[local_index]):
                    break
            if prefix_recs:
                prefix_recs.reverse()
                pre_obs_raw = torch.stack([r.learner_raw_obs[local_index] for r in prefix_recs]).detach().cpu()
                pre_last_a = torch.stack([r.learner_last_a[local_index] for r in prefix_recs]).detach().cpu()
                pre_resets = torch.stack([r.court_reset[local_index] for r in prefix_recs]).detach().cpu()
        return FailureCase(
            case_id=case_id,
            state=start.state.select(local_index),
            action_both=torch.stack([r.action_both[local_index] for r in records]).detach().cpu(),
            extra_scene_writes=[bool(r.extra_scene_write) for r in records],
            learner_h=start.learner_h[local_index : local_index + 1].detach().cpu(),
            learner_last_a=start.learner_last_a[local_index : local_index + 1].detach().cpu(),
            ref_h=start.ref_h[local_index : local_index + 1].detach().cpu(),
            court_reset=start.court_reset[local_index : local_index + 1].detach().cpu(),
            court_fell=start.court_fell[local_index : local_index + 1].detach().cpu(),
            min_racket_distance=start.min_racket_distance[local_index : local_index + 1].detach().cpu(),
            learner_side=int(learner_side),
            opponent_group=str(opponent_group),
            failure_kind=str(failure_kind),
            source_court=int(source_court),
            source_iteration=int(source_iteration),
            source_step=int(source_step),
            window_kind=str(window_kind),
            learner_contact_offset=int(learner_contact_offset),
            pre_obs_raw=pre_obs_raw,
            pre_last_a=pre_last_a,
            pre_resets=pre_resets,
        )


class FailureCasePool:
    """Persistent case library with active learning and spaced independent review.

    ``capacity=0`` means unlimited retention. A bounded pool rejects new cases when
    full rather than silently forgetting the oldest ones. Review intervals use an
    external schedule step (normally the joint cycle), never wall-clock time.
    """

    FORMAT = "be2e_v3_failure_pool_v4"
    LEGACY_FORMAT = "be2e_v3_failure_pool_v3"

    def __init__(
        self,
        capacity: int,
        max_event_steps: int,
        held_out_fraction: float = 0.0,
        *,
        sliding_eviction: bool = False,
        max_miss_pool_frac: float = 0.40,
    ):
        if capacity < 0 or max_event_steps < 1:
            raise ValueError("Pool capacity must be >= 0 and max_event_steps must be positive")
        if not 0.0 <= held_out_fraction < 1.0:
            raise ValueError("held_out_fraction must be in [0, 1)")
        if not 0.0 <= max_miss_pool_frac <= 1.0:
            raise ValueError("max_miss_pool_frac must be in [0, 1]")
        self.capacity = int(capacity)
        self.max_event_steps = int(max_event_steps)
        self.held_out_fraction = float(held_out_fraction)
        self.sliding_eviction = bool(sliding_eviction)
        self.max_miss_pool_frac = float(max_miss_pool_frac)
        self._cases: deque[FailureCase] = deque()
        self.total_added = 0
        self.total_rejected = 0
        self.total_evicted = 0

    def __len__(self) -> int:
        return len(self._cases)

    @property
    def cases(self) -> list[FailureCase]:
        return list(self._cases)

    @staticmethod
    def _migrate_case(case: FailureCase) -> None:
        defaults = {
            "split": "train",
            "review_state": "active",
            "review_interval": 0,
            "due_step": 0,
            "successful_reviews": 0,
            "review_lapses": 0,
            "review_attempts": 0,
            "eval_branches": 0,
            "eval_successes": 0,
            "last_review_step": -1,
            "last_recovery_rate": 0.0,
            "pre_obs_raw": None,
            "pre_last_a": None,
            "pre_resets": None,
            "saveability_feats": None,
            "unrecoverable_strikes": 0,
        }
        for name, default in defaults.items():
            if not hasattr(case, name):
                setattr(case, name, default)
        if not hasattr(case, "exploration_stats"):
            case.exploration_stats = {}

    def add(self, case: FailureCase, *, assign_split: bool = True) -> bool:
        self._migrate_case(case)
        if case.failure_kind not in FAILURE_KINDS or not (1 <= case.length <= self.max_event_steps):
            self.total_rejected += 1
            return False
        if case.window_kind not in WINDOW_KINDS or not (-1 <= case.learner_contact_offset < case.length):
            self.total_rejected += 1
            return False
        if case.window_kind == "opponent_hit":
            contact_required = case.failure_kind in CONTACT_OUTCOME_KINDS
            if (contact_required and case.learner_contact_offset < 0) or (
                case.failure_kind == "missed_return" and case.learner_contact_offset >= 0
            ):
                self.total_rejected += 1
                return False
        elif case.failure_kind in ("out", "net", "own_side", "missed_return"):
            # A true opening miss is anchored at rally start; other shot failures
            # are only causal when anchored to an incoming opponent hit.
            opening_miss = (
                case.window_kind == "rally_start"
                and case.failure_kind == "missed_return"
                and case.learner_contact_offset < 0
            )
            if not opening_miss:
                self.total_rejected += 1
                return False
        if len(case.extra_scene_writes) != case.length or case.learner_side not in (0, 1):
            self.total_rejected += 1
            return False
        if case.split not in ("train", "held_out") or case.review_state not in ("active", "review"):
            self.total_rejected += 1
            return False
        if any(old.case_id == case.case_id for old in self._cases):
            return False
        if assign_split and case.split == "train" and self.held_out_fraction > 0.0:
            # Keep every failure from one source court/iteration in the same split.
            key = f"{case.source_iteration}:{case.source_court}".encode()
            fraction = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / float(2**64)
            if fraction < self.held_out_fraction:
                case.split = "held_out"
        if self.sliding_eviction and self.capacity > 0 and case.split == "train" and case.failure_kind == "missed_return":
            miss_cap = int(math.floor(self.capacity * self.max_miss_pool_frac))
            if miss_cap <= 0:
                self.total_rejected += 1
                return False
            miss_train = [c for c in self._cases if c.split == "train" and c.failure_kind == "missed_return"]
            if len(miss_train) >= miss_cap:
                victim = max(
                    miss_train,
                    key=lambda c: (
                        int(c.unrecoverable_strikes >= 2),
                        int(c.review_state == "review" and c.successful_reviews >= 2),
                        int(c.unrecoverable_strikes),
                        int(c.uses),
                        -int(c.source_iteration),
                        -int(c.source_step),
                    ),
                )
                self._remove_case_by_id(victim.case_id)
                self.total_evicted += 1
        if self.capacity > 0 and len(self._cases) >= self.capacity:
            if not self.sliding_eviction:
                self.total_rejected += 1
                return False
            victim = self._pick_eviction_victim(case)
            if victim is None:
                self.total_rejected += 1
                return False
            self._remove_case_by_id(victim.case_id)
            self.total_evicted += 1
        # Never retain rollout GPU storage in the persistent library.
        self._cases.append(case.to(torch.device("cpu")))
        self.total_added += 1
        return True

    def _remove_case_by_id(self, case_id: str) -> None:
        self._cases = deque(c for c in self._cases if c.case_id != case_id)

    def _pick_eviction_victim(self, incoming: FailureCase) -> FailureCase | None:
        if not self._cases:
            return None
        same_split = [c for c in self._cases if c.split == incoming.split]
        candidates = same_split if same_split else list(self._cases)
        miss_cap = int(math.floor(self.capacity * self.max_miss_pool_frac))
        miss_train_n = sum(1 for c in self._cases if c.split == "train" and c.failure_kind == "missed_return")

        def _eviction_key(c: FailureCase) -> tuple[int, int, int, int, int]:
            if c.unrecoverable_strikes >= 2:
                tier = 4
            elif c.review_state == "review" and c.successful_reviews >= 2:
                tier = 3
            elif incoming.failure_kind != "missed_return" and c.failure_kind == "missed_return" and miss_train_n > miss_cap:
                tier = 2
            elif c.review_state == "review":
                tier = 1
            else:
                tier = 0
            return (tier, int(c.unrecoverable_strikes), int(c.uses), -int(c.source_iteration), -int(c.source_step))

        return max(candidates, key=_eviction_key)

    def discard(self, case_id: str) -> None:
        self._cases = deque(case for case in self._cases if case.case_id != case_id)
        self.total_rejected += 1

    def sample(
        self,
        count: int,
        *,
        seed: int,
        include_review: bool = False,
        require_evaluation: bool = False,
    ) -> list[FailureCase]:
        """Round-robin active categories by weakness without touching global RNG."""
        if count < 1 or not self._cases:
            return []
        rng = random.Random(int(seed))
        buckets: dict[str, list[FailureCase]] = {}
        for case in self._cases:
            if case.split != "train":
                continue
            if not include_review and case.review_state != "active":
                continue
            if require_evaluation and case.review_attempts == 0:
                continue
            buckets.setdefault(case.failure_kind, []).append(case)
        for bucket in buckets.values():
            rng.shuffle(bucket)
            bucket.sort(key=lambda case: (case.last_recovery_rate, -case.review_lapses, case.uses))
        kinds = sorted(buckets)
        rng.shuffle(kinds)
        eligible = sum(len(bucket) for bucket in buckets.values())
        target = min(count, eligible)
        result: list[FailureCase] = []
        while len(result) < target:
            progressed = False
            for kind in list(kinds):
                if buckets[kind]:
                    result.append(buckets[kind].pop(0))
                    progressed = True
                    if len(result) == target:
                        break
            if not progressed:
                break
        return result

    def new_cases(self, count: int, *, seed: int) -> list[FailureCase]:
        """New training cases require a baseline before entering PPO."""
        rng = random.Random(int(seed))
        cases = [
            case
            for case in self._cases
            if case.split == "train" and case.review_state == "active" and case.review_attempts == 0
        ]
        rng.shuffle(cases)
        cases.sort(key=lambda case: (case.uses, case.source_iteration))
        return cases[:count]

    def due_reviews(self, step: int, count: int, *, seed: int) -> list[FailureCase]:
        """Earliest-due reviews first; randomness only breaks scheduling ties."""
        rng = random.Random(int(seed))
        cases = [
            case
            for case in self._cases
            if case.split == "train" and case.review_state == "review" and case.due_step <= step
        ]
        rng.shuffle(cases)
        cases.sort(key=lambda case: (case.due_step, -case.review_lapses, case.review_attempts))
        return cases[:count]

    def held_out_cases(self, count: int, *, seed: int) -> list[FailureCase]:
        rng = random.Random(int(seed))
        cases = [case for case in self._cases if case.split == "held_out"]
        rng.shuffle(cases)
        cases.sort(key=lambda case: (case.review_attempts, case.last_review_step))
        return cases[:count]

    def select_exploration_arm(
        self,
        case_id: str,
        arm_names: tuple[str, ...] = EXPLORATION_ARM_NAMES,
        *,
        ucb_coef: float = 1.0,
    ) -> str:
        """Select a per-case noise intervention, covering every arm before UCB."""
        if not arm_names or len(set(arm_names)) != len(arm_names):
            raise ValueError("Exploration arms must be non-empty and unique")
        if set(arm_names) != set(EXPLORATION_ARM_NAMES):
            raise ValueError(f"Exploration arms must be {EXPLORATION_ARM_NAMES}")
        if not math.isfinite(ucb_coef) or ucb_coef < 0.0:
            raise ValueError("UCB coefficient must be finite and non-negative")
        case = next((old for old in self._cases if old.case_id == case_id), None)
        if case is None:
            raise KeyError(case_id)
        for arm in arm_names:
            if int(case.exploration_stats.get(arm, {}).get("selections", 0)) == 0:
                return arm
        total = sum(float(case.exploration_stats[arm].get("attempts", 0.0)) for arm in arm_names)
        log_total = math.log1p(max(0.0, total))

        def score(arm: str) -> float:
            stats = case.exploration_stats[arm]
            attempts = max(1e-8, float(stats.get("attempts", 0.0)))
            mean_recovery = float(stats.get("successes", 0.0)) / attempts
            return mean_recovery + ucb_coef * math.sqrt(log_total / attempts)

        return max(arm_names, key=score)

    def record_exploration(self, case_id: str, arm: str, *, success: bool, decay: float) -> dict[str, float | int]:
        """Record one training branch and discount stale intervention outcomes."""
        if arm not in EXPLORATION_ARM_NAMES:
            raise ValueError(f"Unknown exploration arm: {arm}")
        if not math.isfinite(decay) or not 0.0 < decay <= 1.0:
            raise ValueError("Exploration decay must be in (0, 1]")
        case = next((old for old in self._cases if old.case_id == case_id), None)
        if case is None:
            raise KeyError(case_id)
        if case.split != "train":
            raise ValueError("Exploration statistics are training-only")
        for stats in case.exploration_stats.values():
            stats["attempts"] = float(stats.get("attempts", 0.0)) * decay
            stats["successes"] = float(stats.get("successes", 0.0)) * decay
        stats = case.exploration_stats.setdefault(arm, {"attempts": 0.0, "successes": 0.0, "selections": 0})
        stats["attempts"] = float(stats.get("attempts", 0.0)) + 1.0
        stats["successes"] = float(stats.get("successes", 0.0)) + float(success)
        stats["selections"] = int(stats.get("selections", 0)) + 1
        return dict(stats)

    def mark_used(self, cases: list[FailureCase]) -> None:
        used = {case.case_id for case in cases}
        for case in self._cases:
            if case.case_id in used:
                case.uses += 1

    def record_evaluation(
        self,
        case_id: str,
        *,
        step: int,
        successes: int,
        branches: int,
        pass_rate: float,
        strong_rate: float,
        initial_interval: int = 1,
        growth: float = 2.0,
        max_interval: int = 32,
        schedule: bool = True,
    ) -> dict[str, Any]:
        """Apply one independent evaluation; training rollouts never call this."""
        case = next((old for old in self._cases if old.case_id == case_id), None)
        if case is None:
            raise KeyError(case_id)
        if branches < 1 or not 0 <= successes <= branches:
            raise ValueError("Evaluation requires 0 <= successes <= branches and branches > 0")
        if not 0.0 <= pass_rate <= strong_rate <= 1.0:
            raise ValueError("Require 0 <= pass_rate <= strong_rate <= 1")
        if initial_interval < 1 or max_interval < initial_interval or not math.isfinite(growth) or growth < 1.0:
            raise ValueError("Require 1 <= initial_interval <= max_interval and growth >= 1")
        rate = successes / branches
        passed = rate >= pass_rate
        strong = passed and rate >= strong_rate
        previous_state = case.review_state
        case.review_attempts += 1
        case.eval_branches += branches
        case.eval_successes += successes
        case.last_review_step = int(step)
        case.last_recovery_rate = rate
        schedule = bool(schedule and case.split == "train")
        if schedule:
            if passed:
                case.successful_reviews += 1
                if previous_state != "review" or case.review_interval < 1:
                    case.review_interval = initial_interval
                elif strong:
                    case.review_interval = min(
                        max_interval,
                        max(case.review_interval + 1, int(math.ceil(case.review_interval * growth))),
                    )
                case.review_state = "review"
                case.due_step = int(step + case.review_interval)
            else:
                if previous_state == "review":
                    case.review_lapses += 1
                case.review_state = "active"
                case.successful_reviews = 0
                case.review_interval = 0
                case.due_step = int(step)
        return {
            "case_id": case.case_id,
            "step": int(step),
            "branches": int(branches),
            "successes": int(successes),
            "recovery_rate": rate,
            "passed": passed,
            "strong": strong,
            "scheduled": schedule,
            "previous_state": previous_state,
            "state": case.review_state,
            "interval": case.review_interval,
            "next_due_step": case.due_step,
            "successful_reviews": case.successful_reviews,
            "lapses": case.review_lapses,
        }

    def record_grpo_outcome(
        self,
        case_id: str,
        *,
        det_recovered: bool,
        stoch_recoveries: int,
        stoch_branches: int,
        step: int = 0,
        grad_reviews_needed: int = 2,
        initial_interval: int = 2,
        max_interval: int = 32,
    ) -> dict[str, Any]:
        """Update per-case GRPO recovery statistics, graduation schedule, and unrecoverable strikes."""
        case = next((old for old in self._cases if old.case_id == case_id), None)
        if case is None:
            raise KeyError(case_id)
        if stoch_branches < 1 or not 0 <= stoch_recoveries <= stoch_branches:
            raise ValueError("Require stoch_branches >= 1 and 0 <= stoch_recoveries <= stoch_branches")
        stoch_rate = float(stoch_recoveries) / float(stoch_branches)
        case.uses += 1
        case.review_attempts += 1
        case.eval_branches += int(stoch_branches)
        case.eval_successes += int(stoch_recoveries)
        case.last_review_step = int(step)
        case.last_recovery_rate = stoch_rate

        if det_recovered or stoch_recoveries > 0:
            case.unrecoverable_strikes = 0
        else:
            case.unrecoverable_strikes += 1

        previous_state = case.review_state
        if case.split == "train":
            if det_recovered and stoch_rate >= 0.5:
                case.successful_reviews += 1
                if case.successful_reviews >= max(1, int(grad_reviews_needed)):
                    if previous_state != "review" or case.review_interval < 1:
                        case.review_interval = max(1, int(initial_interval))
                    else:
                        case.review_interval = min(int(max_interval), max(case.review_interval + 1, case.review_interval * 2))
                    case.review_state = "review"
                    case.due_step = int(step + case.review_interval)
            elif not det_recovered:
                if previous_state == "review":
                    case.review_lapses += 1
                case.review_state = "active"
                case.successful_reviews = 0
                case.review_interval = 0
                case.due_step = int(step)

        return {
            "case_id": case.case_id,
            "det_recovered": bool(det_recovered),
            "stoch_rate": stoch_rate,
            "unrecoverable_strikes": int(case.unrecoverable_strikes),
            "review_state": case.review_state,
            "due_step": int(case.due_step),
        }

    def sample_grpo_batch(
        self,
        count: int,
        *,
        scores_by_id: dict[str, dict[str, float]] | None = None,
        v_reqs_by_id: dict[str, float] | None = None,
        seed: int = 0,
        step: int = 0,
        frontier_frac: float = 0.15,
        max_miss_frac: float = 0.30,
        dead_thresh: float = 0.15,
        frontier_lo: float = 0.05,
        frontier_hi: float = 0.25,
        frontier_max_vreq: float = 2.5,
        max_unrecoverable_strikes: int = 2,
    ) -> tuple[list[FailureCase], set[str]]:
        """Sample an 85% regret-weighted stratified batch + 15% frontier-probe batch for GRPO.

        Non-miss own errors (``out/net/own_side/fall/foul``) are never filtered by ``dead_thresh``.
        ``missed_return`` cases in the main batch must satisfy ``p_feas >= dead_thresh`` and are
        capped at ``max_miss_frac`` of ``count``. Frontier probes sample ``missed_return`` balls in
        ``[frontier_lo, frontier_hi)`` with ``v_req <= frontier_max_vreq`` so improving policies
        continuously expand the feasible frontier.
        """
        if count < 1 or not self._cases:
            return [], set()
        if not 0.0 <= frontier_frac <= 1.0 or not 0.0 <= max_miss_frac <= 1.0:
            raise ValueError("frontier_frac and max_miss_frac must be in [0, 1]")
        rng = random.Random(int(seed))
        scores = scores_by_id or {}
        v_reqs = v_reqs_by_id or {}

        def _score_of(case: FailureCase) -> tuple[float, float, float]:
            entry = scores.get(case.case_id)
            if entry is None:
                return 0.5, 0.25, 0.0
            return (
                float(entry.get("p_feas", 0.5)),
                float(entry.get("regret", 0.25)),
                float(entry.get("v2_gap", 0.0)),
            )

        def _vreq_of(case: FailureCase) -> float:
            if case.case_id in v_reqs:
                return float(v_reqs[case.case_id])
            if case.saveability_feats is not None and case.saveability_feats.numel() >= 10:
                return float(case.saveability_feats.reshape(-1)[9].item()) * 3.0
            return 0.0

        eligible = [
            c
            for c in self._cases
            if c.split == "train" and (c.review_state == "active" or c.due_step <= step)
        ]
        if not eligible:
            return [], set()

        # Frontier candidates: boundary missed_return cases near current capability edge
        frontier_pool: list[FailureCase] = []
        for c in eligible:
            if c.failure_kind != "missed_return":
                continue
            if c.unrecoverable_strikes >= max_unrecoverable_strikes + 2:
                continue
            p_feas, _, _ = _score_of(c)
            v_req = _vreq_of(c)
            if frontier_lo <= p_feas < frontier_hi and v_req <= frontier_max_vreq:
                frontier_pool.append(c)

        rng.shuffle(frontier_pool)
        frontier_pool.sort(key=lambda c: (c.uses, -_score_of(c)[0], _vreq_of(c), -c.source_iteration))
        target_frontier = min(len(frontier_pool), int(round(count * frontier_frac)))
        frontier_selected = frontier_pool[:target_frontier]
        frontier_ids = {c.case_id for c in frontier_selected}

        # Main batch: stratified non-miss + verified-feasible regret-ranked missed_return (capped)
        target_main = count - len(frontier_selected)
        max_miss_main = int(math.floor(count * max_miss_frac))
        buckets: dict[str, list[FailureCase]] = {}
        miss_bucket: list[FailureCase] = []
        for c in eligible:
            if c.case_id in frontier_ids:
                continue
            if c.unrecoverable_strikes >= max_unrecoverable_strikes:
                continue
            if c.failure_kind == "missed_return":
                p_feas, _, _ = _score_of(c)
                if p_feas >= dead_thresh:
                    miss_bucket.append(c)
            else:
                buckets.setdefault(c.failure_kind, []).append(c)

        for bucket in buckets.values():
            rng.shuffle(bucket)
            bucket.sort(
                key=lambda c: (
                    int(c.review_state == "review"),
                    -_score_of(c)[1],
                    c.uses,
                    -c.source_iteration,
                )
            )
        rng.shuffle(miss_bucket)
        miss_bucket.sort(
            key=lambda c: (
                int(c.review_state == "review"),
                -_score_of(c)[1],
                -_score_of(c)[2],
                c.uses,
                -c.source_iteration,
            )
        )
        miss_bucket = miss_bucket[:max_miss_main]
        if miss_bucket:
            buckets["missed_return"] = miss_bucket

        kinds = sorted(buckets)
        rng.shuffle(kinds)
        main_selected: list[FailureCase] = []
        while len(main_selected) < target_main and kinds:
            progressed = False
            for kind in list(kinds):
                if buckets[kind]:
                    main_selected.append(buckets[kind].pop(0))
                    progressed = True
                    if len(main_selected) == target_main:
                        break
            if not progressed:
                break

        # If main could not fill all slots, top up with extra frontier probes if available
        if len(main_selected) + len(frontier_selected) < count and len(frontier_pool) > len(frontier_selected):
            rem = count - len(main_selected) - len(frontier_selected)
            extra = frontier_pool[len(frontier_selected) : len(frontier_selected) + rem]
            frontier_selected.extend(extra)
            frontier_ids.update(c.case_id for c in extra)

        return main_selected + frontier_selected, frontier_ids

    def stats(self, now: int | None = None) -> dict[str, int]:
        by_kind = Counter(case.failure_kind for case in self._cases)
        by_opponent = Counter(case.opponent_group for case in self._cases)
        by_window = Counter(case.window_kind for case in self._cases)
        train = [case for case in self._cases if case.split == "train"]
        result = {
            "size": len(self._cases),
            "capacity": self.capacity,
            "total_added": self.total_added,
            "total_rejected": self.total_rejected,
            "total_evicted": self.total_evicted,
            "unrecoverable": sum(case.unrecoverable_strikes >= 2 for case in train),
            "validated": sum(case.validated for case in self._cases),
            "active": sum(case.review_state == "active" for case in train),
            "review": sum(case.review_state == "review" for case in train),
            "held_out": sum(case.split == "held_out" for case in self._cases),
            "review_lapses": sum(case.review_lapses for case in train),
            "eval_branches": sum(case.eval_branches for case in self._cases),
            "eval_successes": sum(case.eval_successes for case in self._cases),
        }
        if now is not None:
            result["due"] = sum(case.review_state == "review" and case.due_step <= now for case in train)
            result["overdue"] = sum(case.review_state == "review" and case.due_step < now for case in train)
            result["new_unscored"] = sum(case.review_state == "active" and case.review_attempts == 0 for case in train)
        result.update({f"kind/{key}": value for key, value in sorted(by_kind.items())})
        result.update({f"opponent/{key}": value for key, value in sorted(by_opponent.items())})
        result.update({f"window/{key}": value for key, value in sorted(by_window.items())})
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.FORMAT,
            "capacity": self.capacity,
            "max_event_steps": self.max_event_steps,
            "held_out_fraction": self.held_out_fraction,
            "sliding_eviction": self.sliding_eviction,
            "max_miss_pool_frac": self.max_miss_pool_frac,
            "cases": list(self._cases),
            "total_added": self.total_added,
            "total_rejected": self.total_rejected,
            "total_evicted": self.total_evicted,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> FailureCasePool:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        format_name = payload.get("format")
        if format_name not in (cls.FORMAT, cls.LEGACY_FORMAT):
            raise ValueError(f"Unsupported failure pool format: {format_name}")
        # Legacy bounded FIFO pools become unlimited so migration never drops old cases.
        capacity = int(payload["capacity"]) if format_name == cls.FORMAT else 0
        pool = cls(
            0,
            int(payload["max_event_steps"]),
            float(payload.get("held_out_fraction", 0.0)),
            sliding_eviction=False,
            max_miss_pool_frac=float(payload.get("max_miss_pool_frac", 0.40)),
        )
        for case in payload["cases"]:
            if not pool.add(case, assign_split=False):
                raise ValueError(f"Invalid or duplicate failure case in {path}: {case.case_id}")
        # Apply a stored cap only after every existing case has been restored.
        pool.capacity = capacity
        pool.sliding_eviction = bool(payload.get("sliding_eviction", False))
        pool.total_added = int(payload.get("total_added", len(pool)))
        pool.total_rejected = int(payload.get("total_rejected", 0))
        pool.total_evicted = int(payload.get("total_evicted", 0))
        return pool


@dataclass
class FailureAttribution:
    any: torch.Tensor
    won: torch.Tensor
    lost: torch.Tensor
    fall: torch.Tensor
    foul: torch.Tensor
    out: torch.Tensor
    net: torch.Tensor
    own_side: torch.Tensor
    missed_return: torch.Tensor


def attribute_own_failures(
    *,
    done_mask: torch.Tensor,
    tout_mask: torch.Tensor,
    rally_loser: torch.Tensor,
    learner_side: torch.Tensor,
    learner_fell: torch.Tensor,
    serve_height_fault: torch.Tensor,
    double_hit_fault: torch.Tensor,
    out_fault: torch.Tensor,
    net_fault: torch.Tensor,
    shuttle_landed: torch.Tensor,
    last_hitter: torch.Tensor,
    racket_distance: torch.Tensor | None = None,
    max_racket_distance: float | None = None,
) -> FailureAttribution:
    """Attribute own errors, optionally requiring evidence that a missed ball was reachable."""
    valid = done_mask & ~tout_mask & (rally_loser >= 0) & (rally_loser <= 1)
    lost = valid & (rally_loser == learner_side)
    won = valid & (rally_loser != learner_side)
    foul_called = serve_height_fault | double_hit_fault
    out_called = ~foul_called & out_fault
    net_called = ~foul_called & ~out_fault & net_fault
    own_side_called = (
        shuttle_landed & (last_hitter >= 0) & (last_hitter == rally_loser) & ~(foul_called | out_fault | net_fault)
    )
    fall = valid & learner_fell
    foul = lost & foul_called
    out = lost & out_called
    net = lost & net_called
    own_side = lost & own_side_called
    missed = (
        lost
        & shuttle_landed
        & ~(foul_called | out_fault | net_fault)
        & ~own_side_called
        & (last_hitter != learner_side)
    )
    if max_racket_distance is not None:
        if racket_distance is None:
            raise ValueError("racket_distance is required when max_racket_distance is set")
        missed = missed & torch.isfinite(racket_distance) & (racket_distance <= float(max_racket_distance))
    return FailureAttribution(
        any=fall | foul | out | net | own_side | missed,
        won=won,
        lost=lost,
        fall=fall,
        foul=foul,
        out=out,
        net=net,
        own_side=own_side,
        missed_return=missed,
    )


def failure_kind_from_attribution(failure: FailureAttribution, index: int) -> str | None:
    """Return the most specific terminal failure category for one court."""
    for name in ("foul", "out", "net", "own_side", "missed_return", "fall"):
        if bool(getattr(failure, name)[index]):
            return name
    return None


def stratified_capture_ids(group_counts: tuple[int, ...], max_courts: int) -> torch.Tensor:
    """Select round-robin courts from each opponent partition without replacement."""
    if max_courts < 1 or sum(group_counts) < 1:
        return torch.empty(0, dtype=torch.long)
    groups: list[list[int]] = []
    offset = 0
    for count in group_counts:
        if count > 0:
            count = int(count)
            # Evenly spaced candidates within this opponent partition.
            indices = torch.linspace(offset, offset + count - 1, steps=count).long().tolist()
            groups.append(indices)
        offset += int(count)
    result: list[int] = []
    while len(result) < min(int(max_courts), sum(group_counts)):
        for group in groups:
            if group:
                result.append(group.pop(0))
                if len(result) == min(int(max_courts), sum(group_counts)):
                    break
    return torch.tensor(sorted(result), dtype=torch.long)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(dtype=x.dtype)
    safe_x = torch.where(mask.bool(), x, torch.zeros_like(x))
    return (safe_x * valid).sum() / valid.sum().clamp_min(1.0)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Whiten valid samples and exclude padding even when padding contains NaN."""
    valid_bool = mask.bool()
    valid = mask.to(dtype=x.dtype)
    safe_x = torch.where(valid_bool, x, torch.zeros_like(x))
    denom = valid.sum().clamp_min(1.0)
    mean = (safe_x * valid).sum() / denom
    centered = torch.where(valid_bool, safe_x - mean, torch.zeros_like(x))
    var = (centered.square() * valid).sum() / denom
    return torch.where(valid_bool, centered * torch.rsqrt(var + 1e-8), torch.zeros_like(x))


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    sample_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GAE with terminal cutoffs and NaN-safe post-terminal padding."""
    advantages = torch.zeros_like(rewards)
    next_mask = torch.ones_like(next_value, dtype=torch.bool) if sample_mask is None else sample_mask[-1].bool()
    gae = torch.zeros_like(next_value)
    for t in range(rewards.shape[0] - 1, -1, -1):
        valid_t = torch.ones_like(dones[t]) if sample_mask is None else sample_mask[t].bool()
        valid_next = next_mask
        reward = torch.where(valid_t, rewards[t], torch.zeros_like(rewards[t]))
        value = torch.where(valid_t, values[t], torch.zeros_like(values[t]))
        raw_next = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        next_v = torch.where(valid_next, raw_next, torch.zeros_like(raw_next))
        non_terminal = valid_t & valid_next & ~dones[t]
        non_terminal_f = non_terminal.to(dtype=rewards.dtype)
        delta = reward + gamma * next_v * non_terminal_f - value
        gae = delta + gamma * lam * non_terminal_f * gae
        advantages[t] = torch.where(valid_t, gae, torch.zeros_like(gae))
        next_mask = valid_t
    if sample_mask is None:
        returns = advantages + values
    else:
        safe_values = torch.where(sample_mask.bool(), values, torch.zeros_like(values))
        returns = torch.where(sample_mask.bool(), advantages + safe_values, torch.zeros_like(advantages))
    return advantages, returns


def is_actionable_branch_step(*, window_kind: str, failure_kind: str, step: int, first_contact_step: int) -> bool:
    """Whether a branch action can still affect the incoming-shot outcome."""
    return not (
        window_kind == "opponent_hit"
        and failure_kind != "fall"
        and first_contact_step >= 0
        and step > first_contact_step
    )


def counterfactual_outcome(
    *,
    failure_kind: str,
    clean_legal_hit: bool,
    stable_run: int,
    stable_target: int,
    had_failure: bool,
    is_last: bool,
    done: bool,
    newly_fell: bool,
    own_failure: bool,
    recovery_bonus: float,
    unrecovered_penalty: float,
) -> tuple[bool, bool, float]:
    """Return success, terminal and terminal reward for one specialist transition.

    Merely reaching the original time boundary is explicitly not recovery.
    """
    if failure_kind == "fall":
        success = stable_run >= stable_target and not had_failure
    elif failure_kind in FAILURE_KINDS:
        success = clean_legal_hit and not had_failure
    else:
        raise ValueError(f"Unknown failure kind: {failure_kind}")
    terminal = success or is_last or done or newly_fell or own_failure
    reward = float(recovery_bonus) if success else (float(unrecovered_penalty) if terminal else 0.0)
    return success, terminal, reward


def flatten_dual_actions(actions: torch.Tensor) -> torch.Tensor:
    """Convert a batched ``[B, 2, A]`` court action tape to ``[B, 2*A]``."""
    if actions.ndim != 3 or actions.shape[1] != 2:
        raise ValueError(f"Expected dual actions [B, 2, A], got {tuple(actions.shape)}")
    return torch.cat((actions[:, 0], actions[:, 1]), dim=-1)


def gaussian_log_prob(actions: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    var = std.square().clamp_min(1e-8)
    log_scale = torch.log(std.clamp_min(1e-6))
    return (-0.5 * ((actions - mu).square() / var + 2.0 * log_scale + math.log(2.0 * math.pi))).sum(dim=-1)


def sample_clipped_gaussian(
    mu: torch.Tensor, std: torch.Tensor, active_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample in Gaussian latent space; only the executed action is clipped.

    PPO stores and scores the latent, avoiding the incorrect continuous density at a
    clipped boundary mass. The executed action remains the policy's bounded command.
    """
    noise = torch.zeros_like(mu)
    noise[:, active_indices] = std * torch.randn((mu.shape[0], len(active_indices)), device=mu.device, dtype=mu.dtype)
    latent = mu + noise
    executed = latent.clamp(-6.0, 6.0)
    logp = gaussian_log_prob(latent[:, active_indices], mu[:, active_indices], std)
    return latent, executed, logp


_COURT_TENSOR_ATTRS = (
    "episode_length_buf",
    "reset_terminated",
    "reset_time_outs",
    "reset_buf",
    "just_hit",
    "initial_hitter",
    "next_hitter",
    "hit_count",
    "last_hitter",
    "rally_resolved",
    "rally_just_resolved",
    "rally_loser",
    "_in_contact",
    "serve_height_fault",
    "serve_contact",
    "serve_legal",
    "double_hit_fault",
    "shuttle_landed",
    "prev_shuttle_pos_w",
    "curr_shuttle_pos_w",
    "net_fault",
    "out_fault",
    "outgoing_eval_step",
    "approach_min_distance",
    "approach_event_distance",
    "approach_reward_event",
    "approach_reward_pending",
    "return_history",
    "return_history_next",
    "return_opportunity_slot",
    "return_opportunity_pending",
    "return_hit_pending",
    "agent_state",
)


def _copy_delay(buffer: Any, court_ids: torch.Tensor) -> DelayBufferState:
    return DelayBufferState(
        time_lags=buffer._time_lags.index_select(0, court_ids).clone(),
        num_pushes=buffer._num_pushes.index_select(0, court_ids).clone(),
        buffer=None if buffer._buffer is None else buffer._buffer[:, court_ids].clone(),
        pointer=int(buffer._pointer),
    )


def capture_court_state(base: Any, court_ids: torch.Tensor | None = None) -> CourtStateSnapshot:
    """Capture only selected courts and translate world positions to local court frames."""
    if court_ids is None:
        court_ids = torch.arange(base.num_envs, device=base.device, dtype=torch.long)
    court_ids = court_ids.to(device=base.device, dtype=torch.long)
    origins = base.scene.env_origins.index_select(0, court_ids)
    tensors: dict[str, torch.Tensor] = {}
    delays: dict[str, DelayBufferState] = {}
    for side, robot in enumerate(base._robots):
        prefix = f"robot_{side}"
        for name in (
            "root_state_w",
            "joint_pos",
            "joint_vel",
            "joint_pos_target",
            "joint_vel_target",
            "joint_effort_target",
        ):
            value = getattr(robot.data, name).index_select(0, court_ids).clone()
            if name == "root_state_w":
                value[:, :3] -= origins
            tensors[f"{prefix}.{name}"] = value
        for actuator_name, actuator in robot.actuators.items():
            for buffer_name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                buffer = getattr(actuator, buffer_name, None)
                if buffer is not None:
                    key = f"{prefix}.{actuator_name}.{buffer_name}"
                    delays[key] = _copy_delay(buffer, court_ids)
    shuttle_root = base._shuttle.data.root_state_w.index_select(0, court_ids).clone()
    shuttle_root[:, :3] -= origins
    tensors["shuttle.root_state_w"] = shuttle_root

    for attr in _COURT_TENSOR_ATTRS:
        value = getattr(base, attr, None)
        if value is not None:
            saved = value.index_select(0, court_ids).clone()
            if attr in ("prev_shuttle_pos_w", "curr_shuttle_pos_w"):
                saved -= origins
            tensors[f"court.{attr}"] = saved

    manager = base.action_manager
    tensors["action._action"] = manager._action.index_select(0, court_ids).clone()
    tensors["action._prev_action"] = manager._prev_action.index_select(0, court_ids).clone()
    for name, term in manager._terms.items():
        for attr in ("_raw_actions", "_processed_actions"):
            value = getattr(term, attr, None)
            if value is not None:
                tensors[f"action.{name}.{attr}"] = value.index_select(0, court_ids).clone()

    for sensor_name, sensor in base.scene.sensors.items():
        data = sensor._data
        for attr in ("net_forces_w", "net_forces_w_history", "force_matrix_w", "force_matrix_w_history"):
            value = getattr(data, attr, None)
            if value is not None:
                tensors[f"sensor.{sensor_name}.{attr}"] = value.index_select(0, court_ids).clone()

    counters = {"_sim_step_counter": int(base._sim_step_counter), "common_step_counter": int(base.common_step_counter)}
    return CourtStateSnapshot(tensors=tensors, delays=delays, counters=counters)


def _restore_delay(buffer: Any, state: DelayBufferState, court_ids: torch.Tensor) -> None:
    buffer._time_lags[court_ids] = state.time_lags.to(device=buffer._time_lags.device)
    buffer._num_pushes[court_ids] = state.num_pushes.to(device=buffer._num_pushes.device)
    if state.buffer is not None:
        saved = state.buffer.to(device=buffer._time_lags.device)
        if buffer._buffer is None:
            buffer._buffer = saved.new_zeros((saved.shape[0], buffer._batch_size, *saved.shape[2:]))
        buffer._buffer[:, court_ids] = saved
    buffer._pointer = state.pointer


def _saved_like(snapshot: CourtStateSnapshot, key: str, target: torch.Tensor) -> torch.Tensor:
    saved = snapshot.tensors[key]
    if target.shape[0] != saved.shape[0] or target.shape[1:] != saved.shape[1:] or target.dtype != saved.dtype:
        raise ValueError(
            f"Snapshot mismatch for {key}: target {target.shape}/{target.dtype}, saved {saved.shape}/{saved.dtype}"
        )
    return saved.to(device=target.device)


def restore_court_state(
    base: Any,
    snapshot: CourtStateSnapshot,
    *,
    court_ids: torch.Tensor | None = None,
    reset_sim: bool = False,
) -> None:
    """Restore local snapshots into selected target courts without consuming delay queues."""
    batch = next(iter(snapshot.tensors.values())).shape[0]
    if court_ids is None:
        if batch != base.num_envs:
            raise ValueError("court_ids are required for a local snapshot")
        court_ids = torch.arange(base.num_envs, device=base.device, dtype=torch.long)
    court_ids = court_ids.to(device=base.device, dtype=torch.long)
    if len(court_ids) != batch:
        raise ValueError(f"Need {batch} target court ids, got {len(court_ids)}")
    if reset_sim:
        base.sim.reset(soft=False)
    origins = base.scene.env_origins.index_select(0, court_ids)
    for side, robot in enumerate(base._robots):
        prefix = f"robot_{side}"
        root = _saved_like(snapshot, f"{prefix}.root_state_w", robot.data.root_state_w[court_ids]).clone()
        root[:, :3] += origins
        robot.write_root_state_to_sim(root, env_ids=court_ids)
        robot.write_joint_state_to_sim(
            _saved_like(snapshot, f"{prefix}.joint_pos", robot.data.joint_pos[court_ids]),
            _saved_like(snapshot, f"{prefix}.joint_vel", robot.data.joint_vel[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_position_target(
            _saved_like(snapshot, f"{prefix}.joint_pos_target", robot.data.joint_pos_target[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_velocity_target(
            _saved_like(snapshot, f"{prefix}.joint_vel_target", robot.data.joint_vel_target[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_effort_target(
            _saved_like(snapshot, f"{prefix}.joint_effort_target", robot.data.joint_effort_target[court_ids]),
            env_ids=court_ids,
        )
        for actuator_name, actuator in robot.actuators.items():
            for buffer_name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                key = f"{prefix}.{actuator_name}.{buffer_name}"
                if key in snapshot.delays:
                    _restore_delay(getattr(actuator, buffer_name), snapshot.delays[key], court_ids)
    shuttle_root = _saved_like(snapshot, "shuttle.root_state_w", base._shuttle.data.root_state_w[court_ids]).clone()
    shuttle_root[:, :3] += origins
    base._shuttle.write_root_state_to_sim(shuttle_root, env_ids=court_ids)

    manager = base.action_manager
    manager._action[court_ids] = _saved_like(snapshot, "action._action", manager._action[court_ids])
    manager._prev_action[court_ids] = _saved_like(snapshot, "action._prev_action", manager._prev_action[court_ids])
    for name, term in manager._terms.items():
        for attr in ("_raw_actions", "_processed_actions"):
            key = f"action.{name}.{attr}"
            if key in snapshot.tensors:
                target = getattr(term, attr)
                target[court_ids] = _saved_like(snapshot, key, target[court_ids])

    base._sim_step_counter = snapshot.counters["_sim_step_counter"]
    base.common_step_counter = snapshot.counters["common_step_counter"]
    for attr in _COURT_TENSOR_ATTRS:
        key = f"court.{attr}"
        if key in snapshot.tensors:
            target = getattr(base, attr, None)
            if target is None:
                # ManagerBasedRLEnv creates reset_* lazily on its first step. A
                # specialist restores before that step, so materialize the full
                # batch buffer and still write only the requested local courts.
                saved = snapshot.tensors[key].to(device=base.device)
                target = saved.new_zeros((base.num_envs, *saved.shape[1:]))
                setattr(base, attr, target)
            saved = _saved_like(snapshot, key, target[court_ids]).clone()
            if attr in ("prev_shuttle_pos_w", "curr_shuttle_pos_w"):
                saved += origins
            target[court_ids] = saved

    # Explicit actuators consume their delays in scene.write_data_to_sim(), so do not call it here.
    base.sim.forward()
    for sensor_name, sensor in base.scene.sensors.items():
        data = sensor._data
        for attr in ("net_forces_w", "net_forces_w_history", "force_matrix_w", "force_matrix_w_history"):
            key = f"sensor.{sensor_name}.{attr}"
            if key in snapshot.tensors and getattr(data, attr, None) is not None:
                target = getattr(data, attr)
                target[court_ids] = _saved_like(snapshot, key, target[court_ids])


def _restore_delay_batch(
    buffer: Any,
    states: list[DelayBufferState],
    court_ids: torch.Tensor,
    *,
    reset_pointer: bool,
) -> None:
    """Restore independent single-court delay snapshots into ``court_ids`` with bit-exact ring rotation."""
    dev = buffer._time_lags.device
    buffer._time_lags[court_ids] = torch.cat([s.time_lags for s in states], dim=0).to(device=dev)
    buffer._num_pushes[court_ids] = torch.cat([s.num_pushes for s in states], dim=0).to(device=dev)

    proto = next((s.buffer for s in states if s.buffer is not None), None)
    if proto is None:
        if buffer._buffer is not None:
            buffer._buffer[:, court_ids] = 0
        elif reset_pointer:
            buffer._pointer = -1
        return

    max_len = int(proto.shape[0])
    feat_shape = proto.shape[2:]
    dtype = proto.dtype
    if reset_pointer or int(buffer._pointer) < 0:
        target_pointer = 0
    else:
        target_pointer = int(buffer._pointer) % max_len

    if buffer._buffer is None:
        buffer._buffer = torch.zeros((max_len, buffer._batch_size, *feat_shape), dtype=dtype, device=dev)

    rotated_cols: list[torch.Tensor] = []
    for s in states:
        if s.buffer is None:
            rotated_cols.append(torch.zeros((max_len, 1, *feat_shape), dtype=dtype, device=dev))
        else:
            rot = s.rotated_to(target_pointer)
            assert rot is not None
            rotated_cols.append(rot.to(device=dev, dtype=dtype))
    buffer._buffer[:, court_ids] = torch.cat(rotated_cols, dim=1)
    buffer._pointer = target_pointer


def restore_court_states_batch(
    base: Any,
    snapshots: list[CourtStateSnapshot],
    court_ids: torch.Tensor,
    *,
    reset_sim: bool = True,
) -> None:
    """Restore ``M`` independent single-court snapshots into ``court_ids`` in a single vectorized GPU write.

    Each snapshot may have been captured at an arbitrary ``FastDelayBuffer._pointer``; ring buffers are
    rotated to a shared ``target_pointer`` via ``DelayBufferState.rotated_to`` so actuator delays remain
    bit-exact across heterogeneous multi-case parallel GRPO rollouts.
    """
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    court_ids = court_ids.to(device=base.device, dtype=torch.long)
    m = len(snapshots)
    if len(court_ids) != m:
        raise ValueError(f"Need {m} target court ids, got {len(court_ids)}")
    for idx, snap in enumerate(snapshots):
        batch = next(iter(snap.tensors.values())).shape[0]
        if batch != 1:
            raise ValueError(f"Each snapshot must be single-court (batch=1), got batch={batch} at index {idx}")

    if reset_sim:
        base.sim.reset(soft=False)

    def _cat_saved(key: str, target: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat([snap.tensors[key] for snap in snapshots], dim=0)
        if stacked.shape != target.shape or stacked.dtype != target.dtype:
            raise ValueError(
                f"Batched snapshot mismatch for {key}: target {target.shape}/{target.dtype}, "
                f"saved {stacked.shape}/{stacked.dtype}"
            )
        return stacked.to(device=target.device)

    origins = base.scene.env_origins.index_select(0, court_ids)
    reset_ptr = bool(reset_sim or m == base.num_envs)
    for side, robot in enumerate(base._robots):
        prefix = f"robot_{side}"
        root = _cat_saved(f"{prefix}.root_state_w", robot.data.root_state_w[court_ids]).clone()
        root[:, :3] += origins
        robot.write_root_state_to_sim(root, env_ids=court_ids)
        robot.write_joint_state_to_sim(
            _cat_saved(f"{prefix}.joint_pos", robot.data.joint_pos[court_ids]),
            _cat_saved(f"{prefix}.joint_vel", robot.data.joint_vel[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_position_target(
            _cat_saved(f"{prefix}.joint_pos_target", robot.data.joint_pos_target[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_velocity_target(
            _cat_saved(f"{prefix}.joint_vel_target", robot.data.joint_vel_target[court_ids]),
            env_ids=court_ids,
        )
        robot.set_joint_effort_target(
            _cat_saved(f"{prefix}.joint_effort_target", robot.data.joint_effort_target[court_ids]),
            env_ids=court_ids,
        )
        for actuator_name, actuator in robot.actuators.items():
            for buffer_name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                key = f"{prefix}.{actuator_name}.{buffer_name}"
                if all(key in snap.delays for snap in snapshots):
                    _restore_delay_batch(
                        getattr(actuator, buffer_name),
                        [snap.delays[key] for snap in snapshots],
                        court_ids,
                        reset_pointer=reset_ptr,
                    )

    shuttle_root = _cat_saved("shuttle.root_state_w", base._shuttle.data.root_state_w[court_ids]).clone()
    shuttle_root[:, :3] += origins
    base._shuttle.write_root_state_to_sim(shuttle_root, env_ids=court_ids)

    manager = base.action_manager
    manager._action[court_ids] = _cat_saved("action._action", manager._action[court_ids])
    manager._prev_action[court_ids] = _cat_saved("action._prev_action", manager._prev_action[court_ids])
    for name, term in manager._terms.items():
        for attr in ("_raw_actions", "_processed_actions"):
            key = f"action.{name}.{attr}"
            if all(key in snap.tensors for snap in snapshots):
                target = getattr(term, attr)
                target[court_ids] = _cat_saved(key, target[court_ids])

    if reset_ptr:
        base._sim_step_counter = snapshots[0].counters["_sim_step_counter"]
        base.common_step_counter = snapshots[0].counters["common_step_counter"]
    for attr in _COURT_TENSOR_ATTRS:
        key = f"court.{attr}"
        if all(key in snap.tensors for snap in snapshots):
            target = getattr(base, attr, None)
            if target is None:
                sample = snapshots[0].tensors[key].to(device=base.device)
                target = sample.new_zeros((base.num_envs, *sample.shape[1:]))
                setattr(base, attr, target)
            saved = _cat_saved(key, target[court_ids]).clone()
            if attr in ("prev_shuttle_pos_w", "curr_shuttle_pos_w"):
                saved += origins
            target[court_ids] = saved

    base.sim.forward()
    for sensor_name, sensor in base.scene.sensors.items():
        data = sensor._data
        for attr in ("net_forces_w", "net_forces_w_history", "force_matrix_w", "force_matrix_w_history"):
            key = f"sensor.{sensor_name}.{attr}"
            if all(key in snap.tensors for snap in snapshots) and getattr(data, attr, None) is not None:
                target = getattr(data, attr)
                target[court_ids] = _cat_saved(key, target[court_ids])


@torch.no_grad()
def warmup_gru_hidden(
    actor: Any,
    pre_obs_raw: torch.Tensor | None,
    pre_last_a: torch.Tensor | None,
    pre_resets: torch.Tensor | None,
    *,
    start_reset: bool,
    fallback_h: torch.Tensor,
) -> torch.Tensor:
    """Recompute fresh GRU hidden state at window start via R2D2-style pre-window burn-in."""
    dev = fallback_h.device
    dtype = fallback_h.dtype
    if start_reset:
        return torch.zeros_like(fallback_h)
    if pre_obs_raw is None or pre_last_a is None or pre_resets is None or int(pre_obs_raw.shape[0]) == 0:
        return fallback_h.clone()

    from badmintonlab_game.be2e_v3.e2e_gru_policy import preprocess_raw_115_to_140

    p_len = int(pre_obs_raw.shape[0])
    obs = pre_obs_raw.to(device=dev, dtype=torch.float32)
    la = pre_last_a.to(device=dev, dtype=torch.float32)
    rst = pre_resets.to(device=dev, dtype=torch.bool).reshape(p_len)
    la_eff = torch.where(rst.unsqueeze(-1), torch.zeros_like(la), la)
    feats, _ = preprocess_raw_115_to_140(obs, la_eff)
    h0 = torch.zeros_like(fallback_h, dtype=torch.float32)
    _, _, h_last, _ = actor.forward_sequence(feats.unsqueeze(1), h0, rst.unsqueeze(1), return_aux=False)
    return h_last.to(dtype=dtype).detach()


@torch.no_grad()
def warmup_gru_hidden_batch(
    actor: Any,
    cases: list[FailureCase],
    device: torch.device,
    *,
    use_ref_fallback: bool = False,
) -> torch.Tensor:
    """Vectorized R2D2-style GRU burn-in for a batch of ``FailureCase`` objects -> ``[B, H]``."""
    b = len(cases)
    if b == 0:
        return torch.empty((0, int(actor.hidden_dim)), device=device, dtype=torch.float32)

    from badmintonlab_game.be2e_v3.e2e_gru_policy import E2E_FEAT_DIM, preprocess_raw_115_to_140

    fallbacks = torch.cat(
        [c.ref_h if use_ref_fallback else c.learner_h for c in cases],
        dim=0,
    ).to(device=device, dtype=torch.float32)
    h_out = fallbacks.clone()

    burn_indices: list[int] = []
    burn_feats: list[torch.Tensor] = []
    burn_resets: list[torch.Tensor] = []
    for idx, c in enumerate(cases):
        if bool(c.court_reset.reshape(-1)[0].item()):
            h_out[idx].zero_()
            continue
        if c.pre_obs_raw is None or c.pre_last_a is None or c.pre_resets is None or int(c.pre_obs_raw.shape[0]) == 0:
            continue
        p_len = int(c.pre_obs_raw.shape[0])
        obs = c.pre_obs_raw.to(device=device, dtype=torch.float32)
        la = c.pre_last_a.to(device=device, dtype=torch.float32)
        rst = c.pre_resets.to(device=device, dtype=torch.bool).reshape(p_len)
        la_eff = torch.where(rst.unsqueeze(-1), torch.zeros_like(la), la)
        feats, _ = preprocess_raw_115_to_140(obs, la_eff)
        burn_indices.append(idx)
        burn_feats.append(feats)
        burn_resets.append(rst)

    if burn_indices:
        max_p = max(int(f.shape[0]) for f in burn_feats)
        nb = len(burn_indices)
        seq_f = torch.zeros((max_p, nb, E2E_FEAT_DIM), device=device, dtype=torch.float32)
        seq_r = torch.zeros((max_p, nb), device=device, dtype=torch.bool)
        for col, (f, r) in enumerate(zip(burn_feats, burn_resets, strict=True)):
            p_len = int(f.shape[0])
            off = max_p - p_len
            seq_f[off:, col] = f
            seq_r[off:, col] = r
            seq_r[off, col] = True  # Guarantee exact h=0 entry at the first real prefix step
        h0 = torch.zeros((nb, fallbacks.shape[-1]), device=device, dtype=torch.float32)
        _, _, h_last, _ = actor.forward_sequence(seq_f, h0, seq_r, return_aux=False)
        idx_t = torch.tensor(burn_indices, dtype=torch.long, device=device)
        h_out[idx_t] = h_last.detach()

    return h_out


def sample_ar1_clipped_gaussian(
    mu: torch.Tensor,
    std_active: torch.Tensor,
    active_indices: torch.Tensor,
    prev_eps: torch.Tensor,
    rho: torch.Tensor,
    is_init: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one step of stationary AR(1) Gaussian exploration in latent space and clip only execution.

    Maintains unit marginal variance ``Var(eps_t) == 1`` for every ``rho in [0, 0.95]`` and returns
    ``(latent, executed, exact_step_logp, eps_new)`` so PPO ratios equal 1.0 identically at
    ``mu_new == mu_old``.
    """
    b = int(mu.shape[0])
    d_act = int(len(active_indices))
    std_b = std_active.unsqueeze(0).expand(b, d_act) if std_active.ndim == 1 else std_active
    rho_col = rho.to(device=mu.device, dtype=mu.dtype).clamp(0.0, 0.95).reshape(b, 1)
    rho_eff = torch.where(is_init.to(device=mu.device, dtype=torch.bool).reshape(b, 1), torch.zeros_like(rho_col), rho_col)
    scale_innov = torch.sqrt((1.0 - rho_eff.square()).clamp_min(1e-6))

    eps_unit = torch.randn((b, d_act), device=mu.device, dtype=mu.dtype)
    eps_new = rho_eff * prev_eps.to(device=mu.device, dtype=mu.dtype) + scale_innov * eps_unit

    noise = torch.zeros_like(mu)
    noise[:, active_indices] = std_b * eps_new
    latent = mu + noise
    executed = latent.clamp(-6.0, 6.0)

    cond_std = std_b * scale_innov
    innov = std_b * (eps_new - rho_eff * prev_eps.to(device=mu.device, dtype=mu.dtype))
    var = cond_std.square().clamp_min(1e-8)
    log_scale = torch.log(cond_std.clamp_min(1e-6))
    logp = (-0.5 * (innov.square() / var + 2.0 * log_scale + math.log(2.0 * math.pi))).sum(dim=-1)
    return latent, executed, logp, eps_new


def _broadcast_ar1_params(
    t_len: int,
    b_sz: int,
    d_act: int,
    std: torch.Tensor,
    rho: torch.Tensor,
    resets: torch.Tensor,
    mask: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if std.ndim == 1:
        std_t = std.to(device=device, dtype=dtype).view(1, 1, d_act).expand(t_len, b_sz, d_act)
    elif std.ndim == 2:
        std_t = std.to(device=device, dtype=dtype).view(1, b_sz, d_act).expand(t_len, b_sz, d_act)
    else:
        std_t = std.to(device=device, dtype=dtype)

    if rho.ndim == 0:
        rho_t = rho.to(device=device, dtype=dtype).clamp(0.0, 0.95).view(1, 1, 1).expand(t_len, b_sz, 1)
    elif rho.ndim == 1:
        rho_t = rho.to(device=device, dtype=dtype).clamp(0.0, 0.95).view(1, b_sz, 1).expand(t_len, b_sz, 1)
    else:
        rho_t = rho.to(device=device, dtype=dtype).clamp(0.0, 0.95).unsqueeze(-1)

    is_init = resets.to(device=device, dtype=torch.bool).clone()
    is_init[0] = True
    if mask is not None and t_len > 1:
        is_init[1:] = is_init[1:] | (~mask[:-1].to(device=device, dtype=torch.bool))
    rho_eff = torch.where(is_init.unsqueeze(-1), torch.zeros_like(rho_t), rho_t)
    cond_std = std_t * torch.sqrt((1.0 - rho_eff.square()).clamp_min(1e-6))
    return rho_eff, cond_std, is_init


def ar1_sequence_log_prob(
    actions: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
    rho: torch.Tensor,
    resets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact conditional step log-prob ``[T, B]`` for an AR(1) Gaussian latent action sequence.

    Reduces identically to i.i.d. ``gaussian_log_prob`` when ``rho == 0`` and preserves
    ``new_logp == old_logp`` identically when ``mu == mu_old``.
    """
    t_len, b_sz, d_act = actions.shape
    rho_eff, cond_std, _ = _broadcast_ar1_params(
        t_len, b_sz, d_act, std, rho, resets, mask, actions.device, actions.dtype
    )
    e = actions - mu
    e_prev = torch.zeros_like(e)
    if t_len > 1:
        e_prev[1:] = e[:-1]
    innov = e - rho_eff * e_prev
    var = cond_std.square().clamp_min(1e-8)
    log_scale = torch.log(cond_std.clamp_min(1e-6))
    return (-0.5 * (innov.square() / var + 2.0 * log_scale + math.log(2.0 * math.pi))).sum(dim=-1)


def ar1_sequence_kl(
    mu_old: torch.Tensor,
    mu_new: torch.Tensor,
    std: torch.Tensor,
    rho: torch.Tensor,
    resets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact zero-variance analytical per-step KL ``KL(p_old || p_new)`` ``[T, B]`` for fixed-std AR(1)."""
    t_len, b_sz, d_act = mu_old.shape
    rho_eff, cond_std, _ = _broadcast_ar1_params(
        t_len, b_sz, d_act, std, rho, resets, mask, mu_old.device, mu_old.dtype
    )
    delta = mu_new - mu_old
    delta_prev = torch.zeros_like(delta)
    if t_len > 1:
        delta_prev[1:] = delta[:-1]
    diff = delta - rho_eff * delta_prev
    var = cond_std.square().clamp_min(1e-8)
    return (0.5 * diff.square() / var).sum(dim=-1)


def compute_grpo_group_advantages(
    branch_returns: torch.Tensor,
    branch_recovered: torch.Tensor,
    branch_min_dist: torch.Tensor,
    branch_fell: torch.Tensor,
    *,
    is_miss_case: torch.Tensor,
    allow_progress_shaping: torch.Tensor | None = None,
    min_dist_gain: float = 0.10,
    max_progress_dist: float = 1.50,
    min_return_std: float = 0.05,
    progress_weight: float = 0.35,
    adv_clip: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compute Critic-Free within-case GRPO advantages ``[B, G_s]`` and case weights ``[B]``.

    Enforces three strict safety gates:
      1. Zero-recovery gate: non-miss cases with 0 stochastic recoveries get ``weight = 0`` (never
         reinforce less-bad net/out/fall errors).
      2. Low-contrast gate: groups with return ``std < min_return_std`` get ``weight = 0``.
      3. Close-miss distance-progress gate: feasible ``missed_return`` cases with 0 recoveries
         only activate (at dampened ``progress_weight``) if an upright branch gets within
         ``max_progress_dist`` and improves at least ``min_dist_gain`` over the group median.
      4. Fallen branches are never assigned positive advantage.
    """
    b, g_s = branch_returns.shape
    dev = branch_returns.device
    adv = torch.zeros((b, g_s), dtype=torch.float32, device=dev)
    weights = torch.zeros((b,), dtype=torch.float32, device=dev)
    if allow_progress_shaping is None:
        allow_prog = torch.ones((b,), dtype=torch.bool, device=dev)
    else:
        allow_prog = allow_progress_shaping.to(device=dev, dtype=torch.bool)

    counts = {
        "active_recovery": 0,
        "active_progress": 0,
        "skipped_zero_recovery": 0,
        "skipped_low_contrast": 0,
    }
    if g_s < 2:
        counts["skipped_low_contrast"] = b
        return adv, weights, counts

    for idx in range(b):
        ret = branch_returns[idx].float()
        rec = branch_recovered[idx].bool()
        fell = branch_fell[idx].bool()
        dist = branch_min_dist[idx].float()
        ret_std = float(ret.std(unbiased=False).item())
        n_rec = int(rec.sum().item())

        if n_rec >= 1:
            if ret_std < float(min_return_std):
                counts["skipped_low_contrast"] += 1
                continue
            a = ((ret - ret.mean()) / (ret_std + 1e-6)).clamp(-float(adv_clip), float(adv_clip))
            a = torch.where(fell, a.clamp_max(0.0), a)
            adv[idx] = a
            weights[idx] = 1.0
            counts["active_recovery"] += 1
            continue

        if bool(is_miss_case[idx].item()) and bool(allow_prog[idx].item()):
            upright = ~fell
            if int(upright.sum().item()) >= 2 and ret_std >= float(min_return_std):
                valid_u_dist = dist[upright]
                best_u_dist = float(valid_u_dist.min().item())
                med_dist = float(torch.quantile(valid_u_dist, 0.5).item())
                if (
                    math.isfinite(best_u_dist)
                    and math.isfinite(med_dist)
                    and best_u_dist <= float(max_progress_dist)
                    and (med_dist - best_u_dist) >= float(min_dist_gain)
                ):
                    a = ((ret - ret.mean()) / (ret_std + 1e-6)).clamp(-float(adv_clip), float(adv_clip))
                    a = torch.where(fell, a.clamp_max(0.0), a)
                    adv[idx] = a
                    weights[idx] = float(progress_weight)
                    counts["active_progress"] += 1
                    continue

        counts["skipped_zero_recovery"] += 1

    return adv, weights, counts
