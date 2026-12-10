"""Validated storage for successful donor trajectories used by V9 local repair.

The records are supervised trajectories, not PPO branches from the current Gaussian
policy.  They must therefore be consumed by a BC/DAgger-style loss (or an explicit
off-policy correction), never inserted into the on-policy PPO ratio as if the current
student had sampled them.
"""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from badmintonlab_game.be2e_v2.ready_anchor import LEG_JOINT_INDICES, UPPER_JOINT_INDICES

TEACHER_TRAJECTORY_FORMAT_VERSION = 1
TEACHER_ROLES = frozenset({"repair", "retention"})


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(slots=True)
class TeacherTrajectory:
    """One successful, fixed-context donor rollout on a saved failure state.

    For ``student_rollout`` DAgger labels, ``outcome['recovered']`` still certifies
    only this original donor rollout.  ``student_sequence_recovered`` is a separate
    audit field and is never inferred from donor success.
    """

    case_id: str
    donor: str
    donor_sha256: str
    features: torch.Tensor
    actions: torch.Tensor
    mask: torch.Tensor
    resets: torch.Tensor
    role: str
    outcome: dict[str, Any] = field(default_factory=dict)
    selection_score: float = 0.0
    raw_obs: torch.Tensor | None = None
    last_a: torch.Tensor | None = None
    alive_mask: torch.Tensor | None = None
    state_source: str = "donor_rollout"
    supervision_mode: str = "bc"

    def validate(self, *, feature_dim: int = 140, action_dim: int = 23) -> None:
        if not self.case_id or not self.donor:
            raise ValueError("case_id and donor must be non-empty")
        if len(self.donor_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.donor_sha256):
            raise ValueError("donor_sha256 must be a lowercase SHA-256 digest")
        if self.role not in TEACHER_ROLES:
            raise ValueError(f"Unknown teacher role: {self.role}")
        if self.state_source not in ("donor_rollout", "student_rollout"):
            raise ValueError("state_source must be donor_rollout or student_rollout")
        if self.supervision_mode not in ("bc", "dagger"):
            raise ValueError("supervision_mode must be bc or dagger")
        expected_mode = "bc" if self.state_source == "donor_rollout" else "dagger"
        if self.supervision_mode != expected_mode:
            raise ValueError(f"{self.state_source} requires supervision_mode={expected_mode}")
        if self.state_source == "student_rollout" and "student_sequence_recovered" not in self.outcome:
            raise ValueError("Student-state DAgger labels must audit student_sequence_recovered separately")
        if self.outcome.get("recovered") is not True:
            raise ValueError("Only an actually recovered donor rollout may become a teacher trajectory")
        if self.features.ndim != 2 or self.features.shape[1] != feature_dim:
            raise ValueError(f"features must have shape [T, {feature_dim}]")
        t_len = int(self.features.shape[0])
        if t_len < 1:
            raise ValueError("A teacher trajectory must contain at least one control step")
        if self.actions.shape != (t_len, action_dim):
            raise ValueError(f"actions must have shape [T, {action_dim}]")
        if self.mask.shape != (t_len,) or self.resets.shape != (t_len,):
            raise ValueError("mask and resets must have shape [T]")
        if self.mask.dtype != torch.bool or self.resets.dtype != torch.bool:
            raise ValueError("mask and resets must be boolean")
        if not self.mask.any():
            raise ValueError("A teacher trajectory must contain at least one trainable step")
        if not torch.isfinite(self.features).all() or not torch.isfinite(self.actions).all():
            raise ValueError("Teacher features/actions must be finite")
        if self.actions.abs().max().item() > 6.0 + 1e-6:
            raise ValueError("Teacher actions must be executable clipped 23-D commands")
        audit_fields = (self.raw_obs, self.last_a, self.alive_mask)
        if any(value is not None for value in audit_fields) and not all(value is not None for value in audit_fields):
            raise ValueError("raw_obs, last_a and alive_mask must be saved together")
        if self.raw_obs is not None:
            assert self.last_a is not None and self.alive_mask is not None
            if self.raw_obs.shape != (t_len, 115) or self.last_a.shape != (t_len, action_dim):
                raise ValueError("raw_obs/last_a must have shape [T, 115]/[T, action_dim]")
            if self.alive_mask.shape != (t_len,) or self.alive_mask.dtype != torch.bool:
                raise ValueError("alive_mask must be a boolean [T] tensor")
            if not torch.isfinite(self.raw_obs).all() or not torch.isfinite(self.last_a).all():
                raise ValueError("Teacher raw_obs/last_a audit fields must be finite")
            if torch.any(self.mask & ~self.alive_mask):
                raise ValueError("Actionable teacher steps must be alive")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "case_id": self.case_id,
            "donor": self.donor,
            "donor_sha256": self.donor_sha256,
            "features": self.features.detach().cpu().to(torch.float32).clone(),
            "actions": self.actions.detach().cpu().to(torch.float32).clone(),
            "mask": self.mask.detach().cpu().to(torch.bool).clone(),
            "resets": self.resets.detach().cpu().to(torch.bool).clone(),
            "role": self.role,
            "outcome": dict(self.outcome),
            "selection_score": float(self.selection_score),
            "raw_obs": None if self.raw_obs is None else self.raw_obs.detach().cpu().to(torch.float32).clone(),
            "last_a": None if self.last_a is None else self.last_a.detach().cpu().to(torch.float32).clone(),
            "alive_mask": None if self.alive_mask is None else self.alive_mask.detach().cpu().to(torch.bool).clone(),
            "state_source": self.state_source,
            "supervision_mode": self.supervision_mode,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TeacherTrajectory:
        record = cls(
            case_id=str(payload["case_id"]),
            donor=str(payload["donor"]),
            donor_sha256=str(payload["donor_sha256"]),
            features=torch.as_tensor(payload["features"], dtype=torch.float32).cpu(),
            actions=torch.as_tensor(payload["actions"], dtype=torch.float32).cpu(),
            mask=torch.as_tensor(payload["mask"], dtype=torch.bool).cpu(),
            resets=torch.as_tensor(payload["resets"], dtype=torch.bool).cpu(),
            role=str(payload["role"]),
            outcome=dict(payload.get("outcome", {})),
            selection_score=float(payload.get("selection_score", 0.0)),
            raw_obs=(
                None
                if payload.get("raw_obs") is None
                else torch.as_tensor(payload["raw_obs"], dtype=torch.float32).cpu()
            ),
            last_a=(
                None if payload.get("last_a") is None else torch.as_tensor(payload["last_a"], dtype=torch.float32).cpu()
            ),
            alive_mask=(
                None
                if payload.get("alive_mask") is None
                else torch.as_tensor(payload["alive_mask"], dtype=torch.bool).cpu()
            ),
            state_source=str(payload.get("state_source", "donor_rollout")),
            supervision_mode=str(payload.get("supervision_mode", "bc")),
        )
        record.validate()
        return record


class TeacherTrajectoryPool:
    """Own each source case once and index any number of donor rollouts by case ID."""

    def __init__(self, cases: Iterable[Any] = ()) -> None:
        self.cases: dict[str, Any] = {}
        self.records: list[TeacherTrajectory] = []
        self.manifest: dict[str, Any] = {}
        for case in cases:
            self.add_case(case)

    def add_case(self, case: Any) -> None:
        case_id = str(case.case_id)
        if case_id in self.cases:
            raise ValueError(f"Duplicate source case: {case_id}")
        self.cases[case_id] = case

    def add(self, record: TeacherTrajectory) -> None:
        record.validate()
        if record.case_id not in self.cases:
            raise KeyError(f"Source case must be added before its trajectory: {record.case_id}")
        self.records.append(record)

    def select(
        self,
        count: int,
        *,
        seed: int,
        roles: Sequence[str] = ("repair", "retention"),
        one_per_case: bool = True,
        training_only: bool = True,
    ) -> list[TeacherTrajectory]:
        """Sample successful records without ever averaging incompatible donor actions."""
        if count < 1:
            return []
        unknown_roles = set(roles) - TEACHER_ROLES
        if unknown_roles:
            raise ValueError(f"Unknown teacher roles: {sorted(unknown_roles)}")
        role_set = set(roles)
        candidates = []
        for record in self.records:
            if record.role not in role_set:
                continue
            case = self.cases[record.case_id]
            if training_only:
                original_split = getattr(case, "diagnostic_original_split", getattr(case, "split", "train"))
                if original_split != "train" or getattr(case, "split", "train") != "train":
                    continue
            candidates.append(record)
        if one_per_case:
            best: dict[tuple[str, str], TeacherTrajectory] = {}
            for record in candidates:
                key = (record.case_id, record.role)
                previous = best.get(key)
                record_key = (-float(record.selection_score), record.donor, record.donor_sha256)
                if previous is None:
                    best[key] = record
                    continue
                previous_key = (-float(previous.selection_score), previous.donor, previous.donor_sha256)
                if record_key < previous_key:
                    best[key] = record
            candidates = list(best.values())
        if not candidates:
            return []
        rng = random.Random(int(seed))
        if len(candidates) <= count:
            selected = list(candidates)
            rng.shuffle(selected)
            return selected
        return rng.sample(candidates, count)

    def summary(self) -> dict[str, Any]:
        by_role = {role: 0 for role in sorted(TEACHER_ROLES)}
        by_donor: dict[str, int] = {}
        for record in self.records:
            by_role[record.role] += 1
            by_donor[record.donor] = by_donor.get(record.donor, 0) + 1
        return {
            "format_version": TEACHER_TRAJECTORY_FORMAT_VERSION,
            "cases": len(self.cases),
            "records": len(self.records),
            "unique_trajectory_cases": len({r.case_id for r in self.records}),
            "by_role": by_role,
            "by_donor": dict(sorted(by_donor.items())),
        }

    def save(self, path: str | os.PathLike[str], *, manifest: Mapping[str, Any] | None = None) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": TEACHER_TRAJECTORY_FORMAT_VERSION,
            "cases": list(self.cases.values()),
            "records": [record.to_payload() for record in self.records],
            "manifest": dict(manifest or self.manifest),
            "summary": self.summary(),
        }
        fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            os.replace(tmp_name, output)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> TeacherTrajectoryPool:
        # FailureCase snapshots are trusted local experiment data and contain tensors/dataclasses.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload.get("format_version", -1)) != TEACHER_TRAJECTORY_FORMAT_VERSION:
            raise ValueError("Unsupported teacher trajectory format")
        pool = cls(payload.get("cases", ()))
        for record in payload.get("records", ()):
            pool.add(TeacherTrajectory.from_payload(record))
        pool.manifest = dict(payload.get("manifest", {}))
        return pool


def deployment_actor_parameters(student: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Match the exported actor: no auxiliary head or exploration log_std updates."""
    return [
        parameter
        for name, parameter in student.named_parameters()
        if parameter.requires_grad and name != "log_std" and not name.startswith("aux_head.")
    ]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=values.dtype).unsqueeze(-1)
    return (values * weights).sum() / weights.sum().clamp_min(1.0) / values.shape[-1]


def run_teacher_supervision_step(
    *,
    pool: TeacherTrajectoryPool,
    student: torch.nn.Module,
    ref_actor: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
    seed: int,
    retention_weight: float = 1.0,
    anchor_coef: float = 0.01,
    grad_clip: float = 1.0,
) -> dict[str, float | int]:
    """Apply one off-policy teacher BC + retention action-anchor update.

    Each sequence is re-burned through the *current student's* saved observation
    prefix.  The reference actor gets its own burn-in.  This avoids treating the
    donor's hidden state as interchangeable with the student's hidden state.
    """
    if batch_size < 1 or retention_weight < 0.0 or anchor_coef < 0.0:
        raise ValueError("Invalid teacher update configuration")
    repair_target = (int(batch_size) + 1) // 2
    retention_target = int(batch_size) // 2
    all_count = max(1, len(pool.records))
    repair_candidates = pool.select(all_count, seed=seed, roles=("repair",))
    retention_candidates = pool.select(all_count, seed=seed, roles=("retention",))
    records = repair_candidates[:repair_target] + retention_candidates[:retention_target]
    missing = int(batch_size) - len(records)
    if missing:
        records.extend(repair_candidates[repair_target : repair_target + missing])
        missing = int(batch_size) - len(records)
    if missing:
        records.extend(retention_candidates[retention_target : retention_target + missing])
    records = records[: int(batch_size)]
    random.Random(int(seed) + 7919).shuffle(records)
    if not records:
        return {"updates": 0, "records": 0}

    from badmintonlab_game.be2e_v3.failure_rewind import warmup_gru_hidden_batch

    device = torch.device(device)
    max_t = max(int(record.features.shape[0]) for record in records)
    batch = len(records)
    feat_dim = int(student.feat_dim)
    action_dim = int(student.action_dim)
    features = torch.zeros((max_t, batch, feat_dim), device=device, dtype=torch.float32)
    targets = torch.zeros((max_t, batch, action_dim), device=device, dtype=torch.float32)
    resets = torch.ones((max_t, batch), device=device, dtype=torch.bool)
    mask = torch.zeros((max_t, batch), device=device, dtype=torch.bool)
    role_repair = torch.zeros((max_t, batch), device=device, dtype=torch.bool)
    role_retention = torch.zeros((max_t, batch), device=device, dtype=torch.bool)
    cases = []
    for column, record in enumerate(records):
        record.validate(feature_dim=feat_dim, action_dim=action_dim)
        t_len = int(record.features.shape[0])
        features[:t_len, column] = record.features.to(device=device, dtype=torch.float32)
        targets[:t_len, column] = record.actions.to(device=device, dtype=torch.float32).clamp(-6.0, 6.0)
        resets[:t_len, column] = record.resets.to(device=device, dtype=torch.bool)
        valid = record.mask.to(device=device, dtype=torch.bool)
        mask[:t_len, column] = valid
        role_mask = role_repair if record.role == "repair" else role_retention
        role_mask[:t_len, column] = valid
        cases.append(pool.cases[record.case_id])

    h0 = warmup_gru_hidden_batch(student, cases, device)
    means, _, _, _ = student.forward_sequence(features, h0, resets, return_aux=False)
    active = LEG_JOINT_INDICES + UPPER_JOINT_INDICES
    squared_error = (means[..., active] - targets[..., active]).square()
    repair_count = sum(record.role == "repair" for record in records)
    retention_count = batch - repair_count
    repair_bc = _masked_mean(squared_error, role_repair)
    retention_bc = _masked_mean(squared_error, role_retention)
    retention_anchor = means.new_zeros(())
    if retention_count and anchor_coef:
        with torch.no_grad():
            ref_h0 = warmup_gru_hidden_batch(ref_actor, cases, device, use_ref_fallback=True)
            ref_means, _, _, _ = ref_actor.forward_sequence(features, ref_h0, resets, return_aux=False)
        retention_anchor = _masked_mean((means[..., active] - ref_means[..., active]).square(), role_retention)
    loss = repair_bc + retention_weight * (retention_bc + anchor_coef * retention_anchor)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite teacher supervision loss")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(deployment_actor_parameters(student), float(grad_clip))
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite teacher supervision gradient")
    optimizer.step()
    return {
        "updates": 1,
        "records": batch,
        "repair_records": repair_count,
        "retention_records": retention_count,
        "steps": int(mask.sum().item()),
        "loss": float(loss.detach().item()),
        "repair_bc": float(repair_bc.detach().item()),
        "retention_bc": float(retention_bc.detach().item()),
        "retention_anchor_mse": float(retention_anchor.detach().item()),
        "grad_norm": float(grad_norm.detach().item()),
    }
