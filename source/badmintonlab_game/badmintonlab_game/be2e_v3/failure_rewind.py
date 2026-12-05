"""Failure rewind primitives for V3 counterfactual PPO branches.

This module deliberately has no Isaac imports. The snapshot adapter uses the public
asset writers plus the small set of framework buffers that affect the next control
step, so its tensor semantics can be tested without starting Isaac Sim.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class DelayBufferState:
    time_lags: torch.Tensor
    num_pushes: torch.Tensor
    buffer: torch.Tensor | None
    pointer: int


@dataclass
class CourtStateSnapshot:
    """All Python-side state needed to continue the fast dual-court control path."""

    tensors: dict[str, torch.Tensor]
    delays: dict[str, DelayBufferState]
    counters: dict[str, int]


@dataclass
class RewindRecord:
    state: CourtStateSnapshot
    action_both: torch.Tensor
    learner_h: torch.Tensor
    learner_last_a: torch.Tensor
    ref_h: torch.Tensor
    court_reset: torch.Tensor
    court_fell: torch.Tensor
    court_min_rk_dist: torch.Tensor


class FailureRewindRing:
    """Fixed-length chronological window of pre-action states and executed actions."""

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
        # Policy/action tensors are live training buffers; owning clones is essential.
        self._records.append(
            RewindRecord(
                state=record.state,
                action_both=record.action_both.clone(),
                learner_h=record.learner_h.clone(),
                learner_last_a=record.learner_last_a.clone(),
                ref_h=record.ref_h.clone(),
                court_reset=record.court_reset.clone(),
                court_fell=record.court_fell.clone(),
                court_min_rk_dist=record.court_min_rk_dist.clone(),
            )
        )

    def window(self) -> tuple[RewindRecord, list[RewindRecord]]:
        if len(self._records) != self.capacity:
            raise RuntimeError(f"Need {self.capacity} records, have {len(self._records)}")
        records = list(self._records)
        return records[0], records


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
) -> FailureAttribution:
    """Attribute terminal events to the learner rather than to every lost rally.

    Falls count even in a won rally. A clean opponent winner is a missed return only
    when the opponent (or no one on an untouched serve) was the last hitter; an own
    shot landing on the wrong half is classified separately.
    """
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


def select_rewind_cases(
    failure_mask: torch.Tensor,
    court_age: torch.Tensor,
    *,
    min_age: int,
    max_cases: int,
    start_fell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Randomly subsample eligible courts, returning sorted IDs for stable batching."""
    if max_cases < 1:
        return failure_mask.nonzero(as_tuple=False).squeeze(-1)[:0]
    eligible = failure_mask & (court_age >= int(min_age))
    if start_fell is not None:
        eligible = eligible & ~start_fell
    ids = eligible.nonzero(as_tuple=False).squeeze(-1)
    if len(ids) > max_cases:
        order = torch.randperm(len(ids), device=ids.device)[:max_cases]
        ids = ids[order]
    return ids.sort().values


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=x.dtype)
    return (x * weights).sum() / weights.sum().clamp_min(1.0)


def masked_whiten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Whiten valid samples and leave invalid padding exactly zero."""
    valid = mask.to(dtype=x.dtype)
    denom = valid.sum().clamp_min(1.0)
    mean = (x * valid).sum() / denom
    var = ((x - mean).square() * valid).sum() / denom
    return ((x - mean) * torch.rsqrt(var + 1e-8)) * valid


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GAE for independent ``(T, B)`` sequences with terminal cutoffs."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(next_value)
    for t in range(rewards.shape[0] - 1, -1, -1):
        non_terminal = (~dones[t]).to(dtype=rewards.dtype)
        next_v = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae
    return advantages, advantages + values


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


def _copy_delay(buffer: Any) -> DelayBufferState:
    return DelayBufferState(
        time_lags=buffer._time_lags.clone(),
        num_pushes=buffer._num_pushes.clone(),
        buffer=None if buffer._buffer is None else buffer._buffer.clone(),
        pointer=int(buffer._pointer),
    )


def _restore_delay(buffer: Any, state: DelayBufferState) -> None:
    buffer._time_lags.copy_(state.time_lags)
    buffer._num_pushes.copy_(state.num_pushes)
    if state.buffer is None:
        buffer._buffer = None
    else:
        if buffer._buffer is None:
            buffer._buffer = state.buffer.clone()
        else:
            buffer._buffer.copy_(state.buffer)
    buffer._pointer = state.pointer


def capture_court_state(base: Any) -> CourtStateSnapshot:
    """Capture physics, actuator-delay, contact-history and rally state.

    PhysX root/joint writers are used on restore; internal solver warm-start data is
    not exposed by Isaac Lab and is therefore not claimed to be part of this snapshot.
    """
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
            tensors[f"{prefix}.{name}"] = getattr(robot.data, name).clone()
        for actuator_name, actuator in robot.actuators.items():
            for buffer_name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                buffer = getattr(actuator, buffer_name, None)
                if buffer is not None:
                    key = f"{prefix}.{actuator_name}.{buffer_name}"
                    delays[key] = _copy_delay(buffer)
    tensors["shuttle.root_state_w"] = base._shuttle.data.root_state_w.clone()

    for attr in _COURT_TENSOR_ATTRS:
        value = getattr(base, attr, None)
        if value is not None:
            tensors[f"court.{attr}"] = value.clone()

    manager = base.action_manager
    tensors["action._action"] = manager._action.clone()
    tensors["action._prev_action"] = manager._prev_action.clone()
    for name, term in manager._terms.items():
        for attr in ("_raw_actions", "_processed_actions"):
            value = getattr(term, attr, None)
            if value is not None:
                tensors[f"action.{name}.{attr}"] = value.clone()

    for sensor_name, sensor in base.scene.sensors.items():
        data = sensor._data
        for attr in ("net_forces_w", "net_forces_w_history", "force_matrix_w", "force_matrix_w_history"):
            value = getattr(data, attr, None)
            if value is not None:
                tensors[f"sensor.{sensor_name}.{attr}"] = value.clone()

    counters = {
        "_sim_step_counter": int(base._sim_step_counter),
        "common_step_counter": int(base.common_step_counter),
    }
    return CourtStateSnapshot(tensors=tensors, delays=delays, counters=counters)


def _restore_tensor(target: torch.Tensor, saved: torch.Tensor) -> None:
    if target.shape != saved.shape or target.dtype != saved.dtype:
        raise ValueError(f"Snapshot mismatch: target {target.shape}/{target.dtype}, saved {saved.shape}/{saved.dtype}")
    target.copy_(saved)


def restore_court_state(base: Any, snapshot: CourtStateSnapshot, *, reset_sim: bool = False) -> None:
    """Restore a snapshot captured from the same scene and refresh derived asset data.

    ``reset_sim=True`` additionally clears PhysX contact/solver caches before writing
    the snapshot. It is slower, but counterfactual branches use it to obtain a common
    reconstructed starting point rather than inheriting another branch's solver state.
    """
    if reset_sim:
        base.sim.reset(soft=False)
    tensors = snapshot.tensors
    for side, robot in enumerate(base._robots):
        prefix = f"robot_{side}"
        robot.write_root_state_to_sim(tensors[f"{prefix}.root_state_w"])
        robot.write_joint_state_to_sim(tensors[f"{prefix}.joint_pos"], tensors[f"{prefix}.joint_vel"])
        robot.set_joint_position_target(tensors[f"{prefix}.joint_pos_target"])
        robot.set_joint_velocity_target(tensors[f"{prefix}.joint_vel_target"])
        robot.set_joint_effort_target(tensors[f"{prefix}.joint_effort_target"])
        for actuator_name, actuator in robot.actuators.items():
            for buffer_name in ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer"):
                key = f"{prefix}.{actuator_name}.{buffer_name}"
                if key in snapshot.delays:
                    _restore_delay(getattr(actuator, buffer_name), snapshot.delays[key])
    base._shuttle.write_root_state_to_sim(tensors["shuttle.root_state_w"])

    manager = base.action_manager
    _restore_tensor(manager._action, tensors["action._action"])
    _restore_tensor(manager._prev_action, tensors["action._prev_action"])
    for name, term in manager._terms.items():
        for attr in ("_raw_actions", "_processed_actions"):
            key = f"action.{name}.{attr}"
            if key in tensors:
                _restore_tensor(getattr(term, attr), tensors[key])

    base._sim_step_counter = snapshot.counters["_sim_step_counter"]
    base.common_step_counter = snapshot.counters["common_step_counter"]
    for attr in _COURT_TENSOR_ATTRS:
        key = f"court.{attr}"
        if key in tensors:
            _restore_tensor(getattr(base, attr), tensors[key])

    # Root/joint writers above already target PhysX directly. Do not call
    # scene.write_data_to_sim(): explicit actuators consume their delay buffers there.
    base.sim.forward()
    for sensor_name, sensor in base.scene.sensors.items():
        data = sensor._data
        for attr in ("net_forces_w", "net_forces_w_history", "force_matrix_w", "force_matrix_w_history"):
            key = f"sensor.{sensor_name}.{attr}"
            if key in tensors and getattr(data, attr, None) is not None:
                _restore_tensor(getattr(data, attr), tensors[key])


def capture_torch_rng(device: torch.device) -> dict[str, torch.Tensor | None]:
    """Capture CPU and the active CUDA generator so branch exploration cannot change main-rollout RNG."""
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return {"cpu": torch.get_rng_state().clone(), "cuda": cuda_state}


def restore_torch_rng(state: dict[str, torch.Tensor | None], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
