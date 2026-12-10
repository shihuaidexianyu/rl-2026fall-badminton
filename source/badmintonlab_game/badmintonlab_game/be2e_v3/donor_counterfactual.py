"""Serial deterministic V9 donor replay on saved V3 counterfactual cases.

This module has no Isaac imports.  The executable entry point constructs the simulator
first, then passes its one-court environment and raw-observation extractor here.  Every
rollout restores the source snapshot, replays the opponent tape, and changes only the
learner action.  Successful records are off-policy BC data, never PPO rollouts.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import torch

from badmintonlab_game.be2e_v3.e2e_gru_policy import (
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    RAW_OBS_DIM,
    V3EndToEndGRUCore,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.failure_rewind import (
    CONTACT_OUTCOME_KINDS,
    FailureCase,
    attribute_own_failures,
    failure_kind_from_attribution,
    flatten_dual_actions,
    is_actionable_branch_step,
    restore_court_state,
    warmup_gru_hidden_batch,
)
from badmintonlab_game.be2e_v3.grpo_counterfactual import score_grpo_branch_returns
from badmintonlab_game.be2e_v3.rewards import (
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    serve_height_margin_penalty,
    stability_margin_penalty,
    wide_save_bonus,
)
from badmintonlab_game.be2e_v3.teacher_trajectory import TeacherTrajectory, sha256_file

V9_DONOR_PROTOCOL = "be2e_v9_serial_deterministic_donor_v1"
DONOR_NAMES = ("v8-best", "v2", "v2-coach", "v3", "v4", "v5", "v6", "v7", "v8-final")
V2_COMPONENTS = {
    "stage2a": "logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt",
    "stage2b": "logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms_v4/model_300.pt",
    "stage2c": "logs/rsl_rl/t1_be2e_v2_s2c/s2c_v2_dual_res/model_100.pt",
    "stage3": "logs/rsl_rl/t1_be2e_v2_s3/s3_v2_physx/model_175.pt",
}


def normalize_donor_order(requested: Sequence[str]) -> tuple[str, ...]:
    """Keep the V8-best base first, including for small ``--donors`` smoke runs."""
    unknown = set(requested) - set(DONOR_NAMES)
    if unknown:
        raise ValueError(f"Unknown donors: {sorted(unknown)}")
    unique = set(requested)
    return ("v8-best",) + tuple(name for name in DONOR_NAMES[1:] if name in unique)


def prepare_output_dir(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output}")
        if any(output.iterdir()):
            raise FileExistsError(f"V9 output directory must be new/empty: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    return output


def read_case_outcomes(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_zero_success_case_ids(rows: Iterable[Mapping[str, Any]], *, expected_count: int | None = 37) -> list[str]:
    """Select iteration-0 E26 train candidates with no deterministic/stochastic recovery."""
    selected: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not (
            int(row.get("iteration", -1)) == 0
            and row.get("group") == "select_train"
            and row.get("det_recovered") is False
            and int(row.get("stoch_recoveries", -1)) == 0
        ):
            continue
        if row.get("original_split") != "train":
            raise ValueError(f"Zero-success candidate is not train split: {row.get('case_id')}")
        case_id = str(row["case_id"])
        if case_id in seen:
            raise ValueError(f"Duplicate iteration-0 outcome for {case_id}")
        seen.add(case_id)
        selected.append(case_id)
    if expected_count is not None and len(selected) != int(expected_count):
        raise ValueError(f"Expected {expected_count} zero-success cases, found {len(selected)}")
    return selected


def _original_split(case: FailureCase) -> str:
    return str(getattr(case, "diagnostic_original_split", case.metadata.get("diagnostic_original_split", case.split)))


def select_v9_cases(
    source_cases: Iterable[FailureCase],
    retention_cases: Iterable[FailureCase],
    outcome_rows: Iterable[Mapping[str, Any]],
    *,
    expected_zero_cases: int | None = 37,
    expected_retention_cases: int | None = 12,
    max_cases: int | None = None,
) -> list[tuple[FailureCase, str]]:
    """Join the 37 E26 IDs to source snapshots, then append the 12 retention cases."""
    source_list = list(source_cases)
    zero_ids = select_zero_success_case_ids(outcome_rows, expected_count=expected_zero_cases)
    by_id = {case.case_id: case for case in source_list}
    if len(by_id) != len(source_list):
        raise ValueError("Duplicate source case IDs")
    missing = [case_id for case_id in zero_ids if case_id not in by_id]
    if missing:
        raise KeyError(f"Source failure pool is missing {len(missing)} selected cases; first={missing[0]}")
    retention = list(retention_cases)
    if expected_retention_cases is not None and len(retention) != int(expected_retention_cases):
        raise ValueError(f"Expected {expected_retention_cases} retention cases, found {len(retention)}")
    selected = [(by_id[case_id], "zero_success") for case_id in zero_ids]
    selected.extend((case, "retention") for case in retention)
    ids: set[str] = set()
    for case, _ in selected:
        if case.case_id in ids:
            raise ValueError(f"Duplicate V9 source case: {case.case_id}")
        ids.add(case.case_id)
        if case.split != "train" or _original_split(case) != "train":
            raise ValueError(f"V9 donors may use only original train cases: {case.case_id}")
    if max_cases is not None:
        if max_cases < 1:
            raise ValueError("max_cases must be positive when supplied")
        selected = selected[: int(max_cases)]
    return selected


def donor_component_fingerprint(components: Mapping[str, str | Path]) -> tuple[str, dict[str, Any]]:
    """Hash every V2 component and digest a canonical component-hash manifest."""
    hashes = {
        name: {"path": str(Path(path).expanduser().resolve()), "sha256": sha256_file(path)}
        for name, path in sorted(components.items())
    }
    canonical = json.dumps(
        {name: value["sha256"] for name, value in hashes.items()},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), hashes


def default_v2_components(repo_root: str | Path) -> dict[str, Path]:
    root = Path(repo_root).expanduser().resolve()
    return {name: root / relative for name, relative in V2_COMPONENTS.items()}


def warmup_metadata(case: FailureCase) -> dict[str, Any]:
    """Audit prefix initialization; reject an uninitialized non-reset branch by default."""
    fields = (case.pre_obs_raw, case.pre_last_a, case.pre_resets)
    complete = all(value is not None for value in fields)
    prefix_length = int(case.pre_obs_raw.shape[0]) if complete and case.pre_obs_raw is not None else 0
    start_reset = bool(case.court_reset.reshape(-1)[0].item())
    if not start_reset and (not complete or prefix_length < 1):
        raise ValueError("Missing warmup prefix for a non-reset donor branch")
    if complete:
        assert case.pre_last_a is not None and case.pre_resets is not None
        if case.pre_obs_raw.shape != (prefix_length, RAW_OBS_DIM):
            raise ValueError("Warmup raw observation prefix must be [P, 115]")
        if case.pre_last_a.shape != (prefix_length, E2E_ACTION_DIM):
            raise ValueError("Warmup last-action prefix must be [P, 23]")
        if tuple(case.pre_resets.reshape(-1).shape) != (prefix_length,):
            raise ValueError("Warmup reset prefix must contain P flags")
    prefix_reset_seen = bool(complete and case.pre_resets is not None and case.pre_resets.bool().any().item())
    return {
        "prefix_length": prefix_length,
        "start_reset": start_reset,
        "reset_seen": bool(start_reset or prefix_reset_seen),
        "prefix_reset_seen": prefix_reset_seen,
        "initialization_quality": "prefix_approximation",
        "original_donor_state_available": False,
    }


class DeterministicDonor(Protocol):
    name: str
    sha256: str
    kind: str
    checkpoint_manifest: dict[str, Any]

    def reset(self, case: FailureCase) -> dict[str, Any]: ...

    def act(
        self, raw: torch.Tensor, last_a: torch.Tensor, resets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class RecurrentDonorAdapter:
    """One V3-V8 actor with its own raw checkpoint, normalizer, and fresh GRU warmup."""

    kind = "gru"

    def __init__(
        self,
        name: str,
        actor: V3EndToEndGRUCore,
        sha256: str,
        *,
        checkpoint_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.name = str(name)
        self.actor = actor.eval()
        self.sha256 = str(sha256)
        self.checkpoint_manifest = dict(checkpoint_manifest or {})
        self._h: torch.Tensor | None = None
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, name: str, checkpoint_path: str | Path, device: torch.device) -> RecurrentDonorAdapter:
        path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        hidden_dim = int(checkpoint.get("hidden_dim", 256))
        actor = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(device)
        actor.load_state_dict(checkpoint["student_state_dict"], strict=True)
        return cls(
            name,
            actor,
            sha256_file(path),
            checkpoint_manifest={
                "checkpoint": str(path),
                "checkpoint_sha256": sha256_file(path),
                "iteration": int(checkpoint.get("iteration", -1)),
                "hidden_dim": hidden_dim,
                "includes_obs_normalizer": True,
            },
        )

    @property
    def device(self) -> torch.device:
        return next(self.actor.parameters()).device

    @torch.no_grad()
    def reset(self, case: FailureCase) -> dict[str, Any]:
        metadata = warmup_metadata(case)
        # Zero fallback is deliberate: case.learner_h belongs to the source student,
        # never to this donor.  Prefix burn-in is recomputed by this donor's own model.
        warmup_case = copy.copy(case)
        warmup_case.learner_h = torch.zeros_like(case.learner_h)
        warmup_case.ref_h = torch.zeros_like(case.ref_h)
        self._h = warmup_gru_hidden_batch(self.actor, [warmup_case], self.device)
        return metadata

    @torch.no_grad()
    def act(self, raw: torch.Tensor, last_a: torch.Tensor, resets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._h is None:
            raise RuntimeError("Donor reset must precede act")
        features, _ = preprocess_raw_115_to_140(raw, last_a)
        action, self._h, _ = self.actor.step_features(features, self._h, resets)
        return action.detach(), features.detach()


class V2DonorAdapter:
    """The frozen V2 hierarchy, reinitialized by a reset-anchored raw prefix burn-in."""

    kind = "v2"

    def __init__(
        self,
        name: str,
        teacher: Any,
        sha256: str,
        *,
        checkpoint_manifest: dict[str, Any],
    ) -> None:
        self.name = str(name)
        self.teacher = teacher
        self.sha256 = str(sha256)
        self.checkpoint_manifest = dict(checkpoint_manifest)

    @classmethod
    def from_default_v2(cls, name: str, device: torch.device, robot: Any, *, repo_root: str | Path) -> V2DonorAdapter:
        from badmintonlab_game.be2e_v3.v2_teacher_gpu import V2TeacherGPU

        root = Path(repo_root).expanduser().resolve()
        components = default_v2_components(root)
        digest, hashes = donor_component_fingerprint(components)
        teacher = V2TeacherGPU.from_default_v2(num_slots=1, device=device, robot=robot, repo_root=str(root))
        return cls(
            name,
            teacher,
            digest,
            checkpoint_manifest={"repo_root": str(root), "components": hashes},
        )

    @torch.no_grad()
    def reset(self, case: FailureCase) -> dict[str, Any]:
        metadata = warmup_metadata(case)
        if metadata["prefix_length"]:
            assert case.pre_obs_raw is not None and case.pre_resets is not None
            raw_prefix = case.pre_obs_raw.to(device=self.teacher.device, dtype=torch.float32).clone()
            resets = case.pre_resets.to(device=self.teacher.device, dtype=torch.bool).reshape(-1).clone()
            resets[0] = True  # Reinitialize every V2 history/latch, even when the saved prefix starts mid-rally.
            for index in range(int(raw_prefix.shape[0])):
                raw_prefix[index, 114] = resets[index].to(dtype=torch.float32)
                self.teacher.step_raw_115(raw_prefix[index : index + 1])  # Prefix actions are deliberately discarded.
        return metadata

    @torch.no_grad()
    def act(self, raw: torch.Tensor, last_a: torch.Tensor, resets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del resets  # V2 reads the reset bit from raw[114].
        action, _, _ = self.teacher.step_raw_115(raw)
        features, _ = preprocess_raw_115_to_140(raw, last_a)
        return action.detach().clamp(-6.0, 6.0), features.detach()


class V2CoachDonorAdapter(V2DonorAdapter):
    """V2 actions with existing lead/target guidance at the frozen intercept height, never physics assists."""

    kind = "v2-coach"

    @classmethod
    def from_default_v2(cls, name: str, device: torch.device, robot: Any, *, repo_root: str | Path) -> V2CoachDonorAdapter:
        adapter = super().from_default_v2(name, device, robot, repo_root=repo_root)
        adapter.checkpoint_manifest["action_coach"] = {
            "smart_intercept": False,
            "target_lead": True,
            "serve_tactic": "rule_tactical_v2",
            "target_x": 4.85,
            "target_abs_y": 1.15,
            "shot_arc": 0.45,
            "post_contact_velocity_override": False,
            "kinematic_assist": False,
        }
        return adapter

    @torch.no_grad()
    def act(self, raw: torch.Tensor, last_a: torch.Tensor, resets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del resets
        enabled = torch.ones(raw.shape[0], dtype=torch.bool, device=raw.device)
        sign = 1.0 - 2.0 * raw[:, 0]
        opp_x = raw[:, 95] * sign
        opp_y = raw[:, 96] * sign
        ball_y = raw[:, 109] * sign
        tie = torch.where((opp_x + ball_y) >= 0.0, 1.0, -1.0)
        open_side = torch.where(opp_y.abs() > 0.25, -torch.sign(opp_y), tie)
        target = torch.stack((torch.full_like(open_side, 4.85), 1.15 * open_side), dim=-1)
        arc = torch.full_like(open_side, 0.45)
        action, _, _ = self.teacher.step_raw_115(
            raw,
            target_lead_mask=enabled,
            override_target_xy=target,
            override_arc=arc,
            override_mask=enabled,
        )
        features, _ = preprocess_raw_115_to_140(raw, last_a)
        return action.detach().clamp(-6.0, 6.0), features.detach()


@dataclass(slots=True)
class DonorRolloutConfig:
    restore_hard_reset: bool = True
    source_outcome_tolerance: int = 4
    contact_deadline_extra: int = 4
    post_contact_steps: int = 20
    fall_recovery_steps: int = 25
    clean_shot_bonus: float = 0.18
    shot_net_margin_m: float = 0.20
    shot_net_margin_coef: float = -0.30
    shot_side_margin_m: float = 0.25
    shot_base_margin_m: float = 0.25
    shot_out_margin_coef: float = -0.25
    shot_own_side_coef: float = -0.20
    wide_fh_save_bonus: float = 0.14
    wide_bh_save_bonus: float = 0.22
    serve_margin_height: float = 1.08
    serve_margin_coef: float = -0.50
    tilt_margin_rad: float = 0.52
    tilt_margin_coef: float = -2.5
    height_margin_m: float = 0.49
    height_margin_coef: float = -2.5
    brake_angvel_coef: float = -0.12
    smooth_coef: float = -0.0001
    fault_penalty: float = -0.80
    out_penalty: float = -0.20
    net_penalty: float = -0.25
    own_side_landing_penalty: float = -0.18
    fall_penalty: float = -1.20

    def validate(self) -> None:
        if min(self.source_outcome_tolerance, self.contact_deadline_extra, self.post_contact_steps) < 0:
            raise ValueError("Donor timing tolerances/post-contact steps must be non-negative")
        if self.fall_recovery_steps < 1:
            raise ValueError("fall_recovery_steps must be positive")


@dataclass(slots=True)
class DonorRolloutResult:
    case_id: str
    donor: str
    donor_sha256: str
    raw_obs: torch.Tensor
    last_a: torch.Tensor
    features: torch.Tensor
    actions: torch.Tensor
    resets: torch.Tensor
    alive_mask: torch.Tensor
    mask: torch.Tensor
    outcome: dict[str, Any] = field(default_factory=dict)
    state_source: str = "donor_rollout"
    supervision_mode: str = "bc"

    @property
    def recovered(self) -> bool:
        return self.outcome.get("recovered") is True

    def to_teacher_record(self, role: str) -> TeacherTrajectory:
        if not self.recovered:
            raise ValueError("A failed donor rollout cannot become a teacher record")
        return TeacherTrajectory(
            case_id=self.case_id,
            donor=self.donor,
            donor_sha256=self.donor_sha256,
            raw_obs=self.raw_obs,
            last_a=self.last_a,
            features=self.features,
            actions=self.actions,
            resets=self.resets,
            alive_mask=self.alive_mask,
            mask=self.mask,
            role=role,
            outcome=dict(self.outcome),
            selection_score=float(self.outcome["strict_branch_return"]),
            state_source=self.state_source,
            supervision_mode=self.supervision_mode,
        )

    def coverage(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "donor": self.donor,
            "donor_sha256": self.donor_sha256,
            "outcome": "success" if self.recovered else "failure",
            **self.outcome,
            "physical_steps": int(self.actions.shape[0]),
            "actionable_steps": int(self.mask.sum().item()),
            "alive_steps": int(self.alive_mask.sum().item()),
        }


def _hash_tensor(digest: Any, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        digest.update(b"<none>")
        return
    value = tensor.detach().cpu().contiguous()
    digest.update(f"{value.dtype}:{tuple(value.shape)}".encode())
    digest.update(value.numpy().tobytes())


def failure_case_sha256(case: FailureCase) -> str:
    """Stable identity for the restored state, original tape, and warmup audit data."""
    digest = hashlib.sha256()
    scalar = {
        "case_id": case.case_id,
        "learner_side": case.learner_side,
        "failure_kind": case.failure_kind,
        "window_kind": case.window_kind,
        "learner_contact_offset": case.learner_contact_offset,
        "source_iteration": case.source_iteration,
        "source_court": case.source_court,
        "source_step": case.source_step,
        "split": case.split,
        "original_split": _original_split(case),
        "metadata": case.metadata,
        "extra_scene_writes": case.extra_scene_writes,
        "counters": case.state.counters,
    }
    digest.update(json.dumps(scalar, sort_keys=True, separators=(",", ":"), default=str).encode())
    for tensor in (
        case.action_both,
        case.learner_last_a,
        case.court_reset,
        case.court_fell,
        case.min_racket_distance,
        case.pre_obs_raw,
        case.pre_last_a,
        case.pre_resets,
    ):
        _hash_tensor(digest, tensor)
    for key, value in sorted(case.state.tensors.items()):
        digest.update(key.encode())
        _hash_tensor(digest, value)
    for key, value in sorted(case.state.delays.items()):
        digest.update(key.encode())
        _hash_tensor(digest, value.time_lags)
        _hash_tensor(digest, value.num_pushes)
        _hash_tensor(digest, value.buffer)
        digest.update(str(value.pointer).encode())
    return digest.hexdigest()


def strict_branch_verified(
    *,
    is_fall_case: bool,
    contacted: bool,
    timed_out: bool,
    post_contact_steps: int,
    required_post_contact_steps: int,
    rally_terminal_step: int,
    stable_run: int,
    required_stable_steps: int,
) -> bool:
    """Physical verification gate applied in addition to ``score_grpo_branch_returns``."""
    if timed_out:
        return False
    if is_fall_case:
        return int(stable_run) >= int(required_stable_steps)
    return bool(contacted) and (
        int(post_contact_steps) >= int(required_post_contact_steps) or int(rally_terminal_step) >= 0
    )


class SerialDonorRollout:
    """One-court exact source validation and fixed-opponent donor branch execution."""

    def __init__(self, *, raw_env: Any, base: Any, extractor: Any, config: DonorRolloutConfig) -> None:
        config.validate()
        if int(base.num_envs) != 1:
            raise ValueError("V9 serial donor generation requires exactly one court")
        self.raw_env = raw_env
        self.base = base
        self.extractor = extractor
        self.config = config
        self.device = torch.device(base.device)
        self.target = torch.tensor([0], dtype=torch.long, device=self.device)

    def _restore(self, case: FailureCase) -> None:
        restore_court_state(self.base, case.state, court_ids=self.target, reset_sim=self.config.restore_hard_reset)

    def _extra_writer(self, case: FailureCase, step: int) -> None:
        if step < case.length and case.extra_scene_writes[step]:
            self.base.scene.write_data_to_sim()
            self.base.sim.forward()

    def _raw(self, side: int, resets: torch.Tensor) -> torch.Tensor:
        raw0 = self.extractor.build_raw_115(0, resets)
        raw1 = self.extractor.build_raw_115(1, resets)
        return (raw0 if side == 0 else raw1)[self.target]

    def _fall_state(self, fell: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        robot = self.base._robots[side].data
        height = robot.root_pos_w[self.target, 2] - self.base.scene.env_origins[self.target, 2]
        tilt = torch.acos((-robot.projected_gravity_b[self.target, 2]).clamp(-1.0, 1.0))
        newly = (~fell[:, side]) & ((height < 0.45) | (tilt > 1.25))
        fell[:, side] |= newly
        return newly, height, tilt

    def _attribute(
        self, case: FailureCase, fell: torch.Tensor, done: torch.Tensor, tout: torch.Tensor, minimum: torch.Tensor
    ) -> Any:
        side = torch.tensor([case.learner_side], dtype=torch.long, device=self.device)
        return attribute_own_failures(
            done_mask=done,
            tout_mask=tout,
            rally_loser=self.base.rally_loser[self.target],
            learner_side=side,
            learner_fell=fell[:, case.learner_side],
            serve_height_fault=self.base.serve_height_fault[self.target],
            double_hit_fault=self.base.double_hit_fault[self.target],
            out_fault=self.base.out_fault[self.target],
            net_fault=self.base.net_fault[self.target],
            shuttle_landed=self.base.shuttle_landed[self.target],
            last_hitter=self.base.last_hitter[self.target],
            racket_distance=minimum,
            max_racket_distance=float(case.metadata.get("miss_max_dist", 1.5)),
        )

    def _update_source_distance(self, case: FailureCase, minimum: torch.Tensor) -> torch.Tensor:
        if bool(self.base.just_hit[0, 1 - case.learner_side]):
            minimum.fill_(9.9)
        origin = self.base.scene.env_origins[self.target]
        shuttle = self.base._shuttle.data.root_pos_w[self.target] - origin
        sign = 1.0 if case.learner_side == 0 else -1.0
        if bool(((shuttle[:, 0] * sign) < 0.0)[0]):
            sweet_id = self.extractor._sweet_ids[case.learner_side]
            racket = self.base._robots[case.learner_side].data.body_link_pos_w[self.target, sweet_id] - origin
            minimum = torch.minimum(minimum, (racket - shuttle).norm(dim=-1))
        return minimum

    @torch.no_grad()
    def validate_source(self, original_case: FailureCase) -> dict[str, Any]:
        """Replay both original streams; never mark or mutate a FailureCasePool."""
        case = original_case.to(self.device)
        self._restore(case)
        if case.window_kind == "rally_start" and case.failure_kind == "missed_return":
            if int(self.base.initial_hitter[0]) != case.learner_side or int(self.base.hit_count[0, case.learner_side]) != 0:
                return self._source_result(False, "invalid_opening_miss", -1, -1, 0)
        fell = case.court_fell.clone()
        minimum = case.min_racket_distance.clone()
        contact_step = -1
        for step in range(case.length):
            both = case.action_both[step].unsqueeze(0)
            self.raw_env.step(flatten_dual_actions(both))
            self._extra_writer(case, step)
            if bool(self.base.just_hit[0, case.learner_side]):
                contact_step = step
            minimum = self._update_source_distance(case, minimum)
            newly, _, _ = self._fall_state(fell, case.learner_side)
            if bool(newly[0]):
                if case.failure_kind == "fall":
                    accepted = step == case.length - 1
                    return self._source_result(accepted, f"new_fall@{step}", step, contact_step, step + 1)
                if contact_step < 0:
                    return self._source_result(False, f"precontact_fall@{step}", step, contact_step, step + 1)
                # Once the outgoing contact is exact, a later pose difference does
                # not invalidate an otherwise identical source shuttle outcome.
            if case.failure_kind == "fall" and bool(fell[0, case.learner_side]):
                return self._source_result(False, f"already_fallen@{step}", step, contact_step, step + 1)
            term = self.base.rally_resolved[self.target] | self.base.reset_terminated[self.target]
            tout = (~term) & self.base.reset_time_outs[self.target]
            done = term | tout
            failure = self._attribute(case, fell, done, tout, minimum)
            kind = failure_kind_from_attribution(failure, 0)
            if kind is not None:
                if kind != case.failure_kind:
                    return self._source_result(False, f"failure_mismatch:{kind}@{step}", step, contact_step, step + 1)
                tolerance = (
                    self.config.source_outcome_tolerance
                    if case.window_kind == "opponent_hit"
                    and case.failure_kind in CONTACT_OUTCOME_KINDS
                    and contact_step >= 0
                    else 0
                )
                if abs(step - (case.length - 1)) > tolerance:
                    return self._source_result(False, f"outcome_timing:{kind}@{step}", step, contact_step, step + 1)
                if case.window_kind == "opponent_hit":
                    if case.failure_kind in CONTACT_OUTCOME_KINDS and contact_step != case.learner_contact_offset:
                        reason = f"contact_mismatch:{contact_step}!={case.learner_contact_offset}"
                        return self._source_result(False, reason, step, contact_step, step + 1)
                if case.failure_kind == "missed_return" and contact_step >= 0:
                    return self._source_result(
                        False, f"miss_has_contact:{contact_step}", step, contact_step, step + 1
                    )
                return self._source_result(True, "ok", step, contact_step, step + 1)
            if bool(done[0]):
                return self._source_result(False, f"unattributed_done@{step}", step, contact_step, step + 1)
        return self._source_result(False, f"no_terminal_failure:contact={contact_step}", -1, contact_step, case.length)

    @staticmethod
    def _source_result(
        accepted: bool, reason: str, terminal_step: int, contact_step: int, physical_steps: int
    ) -> dict[str, Any]:
        return {
            "accepted": accepted,
            "outcome": "accepted" if accepted else "rejected",
            "reason": reason,
            "terminal_step": terminal_step,
            "contact_step": contact_step,
            "physical_steps": physical_steps,
        }

    @torch.no_grad()
    def run(self, original_case: FailureCase, donor: DeterministicDonor) -> DonorRolloutResult:
        case = original_case.to(self.device)
        self._restore(case)
        warmup = donor.reset(case)
        side = int(case.learner_side)
        opponent = 1 - side
        last_a = case.learner_last_a.clone().to(dtype=torch.float32)
        resets = case.court_reset.reshape(1).bool().clone()
        fell = case.court_fell.clone()
        minimum = torch.full((1,), 9.9, dtype=torch.float32, device=self.device)
        contacted = torch.zeros(1, dtype=torch.bool, device=self.device)
        clean_shot = torch.zeros(1, dtype=torch.bool, device=self.device)
        own_fault = torch.zeros(1, dtype=torch.bool, device=self.device)
        first_contact_step = -1
        post_steps = 0
        stable_run = 0
        shot_shaping = torch.zeros(1, device=self.device)
        fault_pen = torch.zeros(1, device=self.device)
        stab_pen = torch.zeros(1, device=self.device)
        smooth_pen = torch.zeros(1, device=self.device)
        raw_rows: list[torch.Tensor] = []
        last_rows: list[torch.Tensor] = []
        feature_rows: list[torch.Tensor] = []
        action_rows: list[torch.Tensor] = []
        reset_rows: list[torch.Tensor] = []
        alive_rows: list[torch.Tensor] = []
        mask_rows: list[torch.Tensor] = []
        is_fall = case.failure_kind == "fall"
        contact_deadline = case.length + self.config.contact_deadline_extra
        horizon = (
            max(case.length, self.config.fall_recovery_steps)
            if is_fall
            else contact_deadline + self.config.post_contact_steps
        )
        terminal_reason = "horizon"
        rally_terminal_step = -1
        timed_out = False
        done_now = False
        steps_taken = 0

        for step in range(horizon):
            steps_taken = step + 1
            raw = self._raw(side, resets)
            la_effective = torch.where(resets.unsqueeze(-1), torch.zeros_like(last_a), last_a)
            action, features = donor.act(raw, la_effective, resets)
            action = action.to(dtype=torch.float32).clamp(-6.0, 6.0)
            if action.shape != (1, E2E_ACTION_DIM) or not torch.isfinite(action).all():
                raise FloatingPointError(f"Donor {donor.name} produced an invalid action")
            actionable = is_actionable_branch_step(
                window_kind=case.window_kind,
                failure_kind=case.failure_kind,
                step=step,
                first_contact_step=first_contact_step,
            )
            raw_rows.append(raw.detach().cpu()[0])
            last_rows.append(la_effective.detach().cpu()[0])
            feature_rows.append(features.detach().cpu()[0])
            action_rows.append(action.detach().cpu()[0])
            reset_rows.append(resets.detach().cpu()[0])
            alive_rows.append(torch.tensor(True))
            mask_rows.append(torch.tensor(actionable))

            tape_step = min(step, case.length - 1)
            both = case.action_both[tape_step].clone().unsqueeze(0)
            both[:, side] = action
            smooth = float(self.config.smooth_coef) * (action - la_effective).square().sum(dim=-1) * (~resets).float()
            smooth_pen += smooth
            ball_z_before = (
                self.base._shuttle.data.root_pos_w[self.target, 2] - self.base.scene.env_origins[self.target, 2]
            )
            _, _, terminated, truncated, _ = self.raw_env.step(flatten_dual_actions(both))
            self._extra_writer(case, step)

            origin = self.base.scene.env_origins[self.target]
            robot = self.base._robots[side].data
            height = robot.root_pos_w[self.target, 2] - origin[:, 2]
            tilt = torch.acos((-robot.projected_gravity_b[self.target, 2]).clamp(-1.0, 1.0))
            ang_vel_xy = robot.root_ang_vel_b[self.target, :2].norm(dim=-1)
            stab_pen += stability_margin_penalty(
                height,
                tilt,
                ang_vel_xy,
                fell[:, side],
                dt=float(self.base.step_dt),
                tilt_margin_rad=self.config.tilt_margin_rad,
                tilt_coef=self.config.tilt_margin_coef,
                height_margin_m=self.config.height_margin_m,
                height_coef=self.config.height_margin_coef,
                brake_angvel_coef=self.config.brake_angvel_coef,
            )
            newly, height, tilt = self._fall_state(fell, side)

            shuttle_local = self.base._shuttle.data.root_pos_w[self.target] - origin
            sign = 1.0 if side == 0 else -1.0
            if not bool(contacted[0]) and bool(((shuttle_local[:, 0] * sign) < 0.0)[0]):
                sweet_id = self.extractor._sweet_ids[side]
                racket = robot.body_link_pos_w[self.target, sweet_id] - origin
                minimum = torch.minimum(minimum, (racket - shuttle_local).norm(dim=-1))

            learner_hit = bool(self.base.just_hit[0, side])
            first_hit = learner_hit and not bool(contacted[0])
            if first_hit:
                pos = shuttle_local.clone()
                vel = self.base._shuttle.data.root_lin_vel_w[self.target].clone()
                pos[:, :2] *= sign
                vel[:, :2] *= sign
                shot_rew, shot_info = outgoing_shot_quality_reward(
                    pos,
                    vel,
                    clean_shot_bonus=self.config.clean_shot_bonus,
                    net_margin_m=self.config.shot_net_margin_m,
                    net_margin_coef=self.config.shot_net_margin_coef,
                    side_margin_m=self.config.shot_side_margin_m,
                    base_margin_m=self.config.shot_base_margin_m,
                    out_margin_coef=self.config.shot_out_margin_coef,
                    own_side_coef=self.config.shot_own_side_coef,
                )
                shot_rew = shot_rew + wide_save_bonus(
                    pos[:, 1],
                    shot_info["clean_legal"],
                    forehand_bonus=self.config.wide_fh_save_bonus,
                    backhand_bonus=self.config.wide_bh_save_bonus,
                )
                valid_open_serve = (
                    (self.base.initial_hitter[self.target] == side)
                    & (self.base.hit_count[self.target, side] == 1)
                    & (self.base.hit_count[self.target, opponent] == 0)
                )
                ball_z_after = shuttle_local[:, 2]
                shot_rew = shot_rew + serve_height_margin_penalty(
                    valid_open_serve,
                    torch.minimum(ball_z_before, ball_z_after),
                    safe_height=self.config.serve_margin_height,
                    coef=self.config.serve_margin_coef,
                )
                foul_now = self.base.serve_height_fault[self.target] | self.base.double_hit_fault[self.target]
                shot_shaping += shot_rew
                contacted.fill_(True)
                clean_shot = shot_info["clean_legal"] & ~foul_now
                first_contact_step = step
                post_steps = 0
            elif bool(contacted[0]):
                post_steps += 1

            term = (self.base.rally_resolved[self.target] | terminated[self.target]).bool()
            tout = ((~term) & truncated[self.target]).bool()
            done = term | tout
            done_now = bool(done[0])
            timed_out = bool(tout[0])
            if bool(term[0]):
                rally_terminal_step = step
                loser = self.base.rally_loser[self.target]
                valid = (loser >= 0) & (loser <= 1)
                lost = valid & (loser == side)
                won = valid & (loser == opponent)
                foul = self.base.serve_height_fault[self.target] | self.base.double_hit_fault[self.target]
                out = (~foul) & self.base.out_fault[self.target]
                net = (~foul) & (~out) & self.base.net_fault[self.target]
                own_side = own_side_landing_loss(
                    self.base.shuttle_landed[self.target],
                    loser,
                    self.base.last_hitter[self.target],
                    foul | self.base.out_fault[self.target] | self.base.net_fault[self.target],
                )
                own_fault |= lost & (foul | out | net | own_side)
                fault_pen += float(self.config.fault_penalty) * (lost & foul).float()
                fault_pen += float(self.config.out_penalty) * (lost & out).float()
                fault_pen += float(self.config.net_penalty) * (lost & net).float()
                fault_pen += float(self.config.own_side_landing_penalty) * (lost & own_side).float()
                real_winner = won & contacted & (~fell[:, side]) & (self.base.last_hitter[self.target] == side)
                clean_shot |= real_winner

            if is_fall:
                stable = (height >= 0.50) & (tilt <= 0.65) & ~newly
                stable_run = stable_run + 1 if bool(stable[0]) else 0
            last_a = action.detach()
            resets = torch.zeros_like(resets)

            if bool(newly[0]):
                terminal_reason = "fall"
                break
            if bool(own_fault[0]):
                terminal_reason = "own_fault"
                break
            if done_now:
                terminal_reason = "time_limit" if timed_out else "rally_terminal"
                break
            if is_fall and stable_run >= self.config.fall_recovery_steps:
                terminal_reason = "stable"
                break
            if not is_fall and bool(contacted[0]) and post_steps >= self.config.post_contact_steps:
                terminal_reason = "post_contact_verified"
                break
            if not is_fall and not bool(contacted[0]) and step + 1 >= contact_deadline:
                terminal_reason = "contact_deadline"
                break

        returns, scored = score_grpo_branch_returns(
            is_fall_case=torch.tensor([is_fall], device=self.device),
            contacted=contacted,
            clean_shot=clean_shot,
            own_fault=own_fault,
            fell=fell[:, side],
            min_racket_dist=minimum,
            shot_shaping=shot_shaping,
            fault_pen=fault_pen,
            stab_pen=stab_pen,
            smooth_pen=smooth_pen,
            fall_penalty=self.config.fall_penalty,
        )
        verified = strict_branch_verified(
            is_fall_case=is_fall,
            contacted=bool(contacted[0]),
            timed_out=timed_out,
            post_contact_steps=post_steps,
            required_post_contact_steps=self.config.post_contact_steps,
            rally_terminal_step=rally_terminal_step,
            stable_run=stable_run,
            required_stable_steps=self.config.fall_recovery_steps,
        )
        recovered = bool(scored[0]) and verified
        outcome = {
            "recovered": bool(recovered),
            "label_context": "donor_rollout",
            "student_sequence_recovered": None,
            "strict_branch_return": float(returns[0].item()),
            "terminal_reason": terminal_reason,
            "terminal_step": steps_taken - 1,
            "rally_terminal_step": rally_terminal_step,
            "contact_step": first_contact_step,
            "contacted": bool(contacted[0]),
            "clean_shot": bool(clean_shot[0]),
            "own_fault": bool(own_fault[0]),
            "fell": bool(fell[0, side]),
            "post_contact_steps": int(post_steps),
            "stable_run": int(stable_run),
            "min_racket_distance": float(minimum[0].item()),
            "timed_out": bool(timed_out),
            "warmup": dict(warmup),
            "opponent_tape": "fixed_with_last_action_extension",
        }
        return DonorRolloutResult(
            case_id=case.case_id,
            donor=donor.name,
            donor_sha256=donor.sha256,
            raw_obs=torch.stack(raw_rows),
            last_a=torch.stack(last_rows),
            features=torch.stack(feature_rows),
            actions=torch.stack(action_rows),
            resets=torch.stack(reset_rows).bool(),
            alive_mask=torch.stack(alive_rows).bool(),
            mask=torch.stack(mask_rows).bool(),
            outcome=outcome,
        )


def independent_success_validation(
    engine: SerialDonorRollout, case: FailureCase, donor: DeterministicDonor, first: DonorRolloutResult
) -> tuple[DonorRolloutResult, dict[str, Any]]:
    """Repeat from a fresh restore and require a second actual strict success."""
    repeat = engine.run(case, donor)
    exact = first.actions.shape == repeat.actions.shape and bool(torch.equal(first.actions, repeat.actions))
    max_delta = (
        float((first.actions - repeat.actions).abs().max().item())
        if first.actions.shape == repeat.actions.shape
        else None
    )
    return repeat, {
        "performed": True,
        "recovered": repeat.recovered,
        "exact_action_match": exact,
        "max_action_abs_delta": max_delta,
        "repeat": repeat.outcome,
    }


@torch.no_grad()
def label_student_visited_sequence(
    *,
    donor: DeterministicDonor,
    case: FailureCase,
    successful_donor_rollout: DonorRolloutResult,
    student_raw_obs: torch.Tensor,
    student_last_a: torch.Tensor,
    student_resets: torch.Tensor,
    student_alive_mask: torch.Tensor | None = None,
    actionable_mask: torch.Tensor | None = None,
    student_sequence_recovered: bool | None = None,
) -> DonorRolloutResult:
    """Relabel a student-visited sequence without asserting student recovery.

    ``successful_donor_rollout`` certifies only the original donor-state rollout.
    This pure helper replays the donor's recurrent/hierarchical state through the
    supplied student raw115/last_a/reset sequence and returns donor actions plus
    features cached from those student states.  It performs no physics steps.
    """
    if not successful_donor_rollout.recovered:
        raise ValueError("Student-state labels require an actually successful original donor rollout")
    if successful_donor_rollout.case_id != case.case_id or successful_donor_rollout.donor_sha256 != donor.sha256:
        raise ValueError("Student-state labels must use the same case and donor as the certified rollout")
    raw = student_raw_obs.detach().to(dtype=torch.float32)
    last = student_last_a.detach().to(dtype=torch.float32)
    resets = student_resets.detach().to(dtype=torch.bool).reshape(-1)
    if raw.ndim != 2 or raw.shape[1] != RAW_OBS_DIM or raw.shape[0] < 1:
        raise ValueError("student_raw_obs must have shape [T, 115]")
    t_len = int(raw.shape[0])
    if last.shape != (t_len, E2E_ACTION_DIM) or resets.shape != (t_len,):
        raise ValueError("student_last_a/student_resets must have shape [T, 23]/[T]")
    if not torch.equal(raw[:, 114] > 0.5, resets.cpu()):
        raise ValueError("student reset flags must match raw_obs[:, 114]")
    alive = (
        torch.ones(t_len, dtype=torch.bool)
        if student_alive_mask is None
        else student_alive_mask.detach().to(dtype=torch.bool).reshape(-1).cpu()
    )
    if alive.shape != (t_len,):
        raise ValueError("student_alive_mask must have shape [T]")
    mask = alive.clone() if actionable_mask is None else actionable_mask.detach().to(dtype=torch.bool).reshape(-1).cpu()
    if mask.shape != (t_len,) or bool((mask & ~alive).any()):
        raise ValueError("actionable_mask must be [T] and imply student_alive_mask")
    device = next(donor.actor.parameters()).device if isinstance(donor, RecurrentDonorAdapter) else donor.teacher.device
    raw = raw.to(device=device)
    last = last.to(device=device)
    resets = resets.to(device=device)
    donor.reset(case)
    actions: list[torch.Tensor] = []
    features: list[torch.Tensor] = []
    for index in range(t_len):
        action, feat = donor.act(raw[index : index + 1], last[index : index + 1], resets[index : index + 1])
        actions.append(action.detach().cpu()[0].clamp(-6.0, 6.0))
        features.append(feat.detach().cpu()[0])
    outcome = {
        "recovered": True,
        "recovery_certifies": "original_donor_rollout",
        "label_context": "student_visited_sequence",
        "student_sequence_recovered": student_sequence_recovered,
        "strict_branch_return": float(successful_donor_rollout.outcome["strict_branch_return"]),
        "original_donor_outcome": dict(successful_donor_rollout.outcome),
        "terminal_reason": "not_evaluated_for_student_sequence",
        "terminal_step": -1,
        "rally_terminal_step": -1,
        "contact_step": -1,
        "warmup": dict(successful_donor_rollout.outcome.get("warmup", {})),
    }
    return DonorRolloutResult(
        case_id=case.case_id,
        donor=donor.name,
        donor_sha256=donor.sha256,
        raw_obs=raw.detach().cpu(),
        last_a=last.detach().cpu(),
        features=torch.stack(features),
        actions=torch.stack(actions),
        resets=resets.detach().cpu(),
        alive_mask=alive,
        mask=mask,
        outcome=outcome,
        state_source="student_rollout",
        supervision_mode="dagger",
    )
