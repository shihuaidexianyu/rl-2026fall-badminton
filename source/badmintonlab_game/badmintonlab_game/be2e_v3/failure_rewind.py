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
    metadata: dict[str, Any] = field(default_factory=dict)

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
            metadata=dict(self.metadata),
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
        records = list(self._records)[-length:]
        start = records[0]
        if bool(start.court_fell[local_index, learner_side]):
            return None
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
        )


class FailureCasePool:
    """Persistent case library with active learning and spaced independent review.

    ``capacity=0`` means unlimited retention. A bounded pool rejects new cases when
    full rather than silently forgetting the oldest ones. Review intervals use an
    external schedule step (normally the joint cycle), never wall-clock time.
    """

    FORMAT = "be2e_v3_failure_pool_v4"
    LEGACY_FORMAT = "be2e_v3_failure_pool_v3"

    def __init__(self, capacity: int, max_event_steps: int, held_out_fraction: float = 0.0):
        if capacity < 0 or max_event_steps < 1:
            raise ValueError("Pool capacity must be >= 0 and max_event_steps must be positive")
        if not 0.0 <= held_out_fraction < 1.0:
            raise ValueError("held_out_fraction must be in [0, 1)")
        self.capacity = int(capacity)
        self.max_event_steps = int(max_event_steps)
        self.held_out_fraction = float(held_out_fraction)
        self._cases: deque[FailureCase] = deque()
        self.total_added = 0
        self.total_rejected = 0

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
        }
        for name, default in defaults.items():
            if not hasattr(case, name):
                setattr(case, name, default)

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
            # These failures are only causal when anchored to an incoming shot.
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
        if self.capacity > 0 and len(self._cases) >= self.capacity:
            self.total_rejected += 1
            return False
        # Never retain rollout GPU storage in the persistent library.
        self._cases.append(case.to(torch.device("cpu")))
        self.total_added += 1
        return True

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
            "cases": list(self._cases),
            "total_added": self.total_added,
            "total_rejected": self.total_rejected,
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
        pool = cls(0, int(payload["max_event_steps"]), float(payload.get("held_out_fraction", 0.0)))
        for case in payload["cases"]:
            if not pool.add(case, assign_split=False):
                raise ValueError(f"Invalid or duplicate failure case in {path}: {case.case_id}")
        # Apply a stored cap only after every existing case has been restored.
        pool.capacity = capacity
        pool.total_added = int(payload.get("total_added", len(pool)))
        pool.total_rejected = int(payload.get("total_rejected", 0))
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


def stratified_capture_ids(group_counts: tuple[int, int, int, int], max_courts: int) -> torch.Tensor:
    """Select round-robin courts from self/history/V2/V1 ranges without replacement."""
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
