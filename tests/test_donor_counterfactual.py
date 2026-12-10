from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
from badmintonlab_game.be2e_v3.donor_counterfactual import (
    DonorRolloutResult,
    RecurrentDonorAdapter,
    V2DonorAdapter,
    donor_component_fingerprint,
    failure_case_sha256,
    label_student_visited_sequence,
    normalize_donor_order,
    prepare_output_dir,
    read_case_outcomes,
    select_v9_cases,
    select_zero_success_case_ids,
    strict_branch_verified,
    warmup_metadata,
)
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore, preprocess_raw_115_to_140
from badmintonlab_game.be2e_v3.failure_rewind import CourtStateSnapshot, FailureCase
from badmintonlab_game.be2e_v3.teacher_trajectory import TeacherTrajectoryPool


def _raw(length: int, *, resets: list[bool] | None = None) -> torch.Tensor:
    raw = torch.randn(length, 115) * 0.05
    for index in (7, 69, 91, 101):
        raw[:, index] = 1.0
    raw[:, 11:14] = torch.tensor([0.0, 0.0, -1.0])
    raw[:, 114] = 0.0
    if resets is not None:
        raw[:, 114] = torch.tensor(resets, dtype=torch.float32)
    return raw


def _case(case_id: str = "case-a", *, hidden_dim: int = 8, prefix: int = 3) -> FailureCase:
    pre_obs = _raw(prefix) if prefix else None
    return FailureCase(
        case_id=case_id,
        state=CourtStateSnapshot(
            tensors={"court.episode_length_buf": torch.tensor([2])},
            delays={},
            counters={"_sim_step_counter": 4, "common_step_counter": 2},
        ),
        action_both=torch.randn(5, 2, 23).clamp(-2, 2),
        extra_scene_writes=[False] * 5,
        learner_h=torch.full((1, hidden_dim), 91.0),
        learner_last_a=torch.randn(1, 23),
        ref_h=torch.full((1, hidden_dim), 73.0),
        court_reset=torch.tensor([False]),
        court_fell=torch.zeros(1, 2, dtype=torch.bool),
        min_racket_distance=torch.tensor([0.4]),
        learner_side=0,
        opponent_group="v2",
        failure_kind="missed_return",
        source_court=1,
        source_iteration=1519,
        source_step=20,
        window_kind="opponent_hit",
        learner_contact_offset=-1,
        split="train",
        metadata={"diagnostic_original_split": "train"},
        pre_obs_raw=pre_obs,
        pre_last_a=torch.randn(prefix, 23) if prefix else None,
        pre_resets=torch.zeros(prefix, dtype=torch.bool) if prefix else None,
    )


def _successful_result(case: FailureCase, donor: RecurrentDonorAdapter) -> DonorRolloutResult:
    raw = _raw(2)
    last = torch.randn(2, 23)
    features, _ = preprocess_raw_115_to_140(raw, last)
    return DonorRolloutResult(
        case_id=case.case_id,
        donor=donor.name,
        donor_sha256=donor.sha256,
        raw_obs=raw,
        last_a=last,
        features=features,
        actions=torch.zeros(2, 23),
        resets=torch.zeros(2, dtype=torch.bool),
        alive_mask=torch.ones(2, dtype=torch.bool),
        mask=torch.tensor([True, False]),
        outcome={
            "recovered": True,
            "strict_branch_return": 1.25,
            "warmup": {"initialization_quality": "prefix_approximation"},
        },
    )


def test_donor_order_always_puts_base_first() -> None:
    assert normalize_donor_order(("v7", "v2")) == ("v8-best", "v2", "v7")
    assert normalize_donor_order(("v8-final", "v8-best", "v8-final")) == ("v8-best", "v8-final")
    with pytest.raises(ValueError, match="Unknown donors"):
        normalize_donor_order(("not-a-donor",))


def test_source_selection_requires_exact_zero_success_train_set() -> None:
    rows = []
    for index in range(48):
        zero = index < 37
        rows.append(
            {
                "iteration": 0,
                "group": "select_train",
                "case_id": f"zero-{index}" if zero else f"other-{index}",
                "original_split": "train",
                "det_recovered": not zero,
                "stoch_recoveries": 0 if zero else 2,
            }
        )
    rows.extend(
        [
            {**rows[0], "iteration": 1},
            {**rows[0], "case_id": "held", "original_split": "held_out", "group": "held_out"},
        ]
    )
    ids = select_zero_success_case_ids(rows)
    assert len(ids) == 37 and ids[0] == "zero-0"
    source = [_case(case_id) for case_id in ids]
    retention = [_case(f"retention-{index}") for index in range(12)]
    selected = select_v9_cases(source, retention, rows)
    assert len(selected) == 49
    assert [group for _, group in selected].count("zero_success") == 37
    assert [group for _, group in selected].count("retention") == 12
    assert len(select_v9_cases(source, retention, rows, max_cases=2)) == 2


def test_actual_e26_outcomes_select_37_when_available() -> None:
    path = Path(__file__).resolve().parents[1] / "logs/be2e_v3/v7_grpo_overfit_capacity_seed142/case_outcomes.jsonl"
    if not path.is_file():
        pytest.skip("Local E26 outcome inventory is not present")
    assert len(select_zero_success_case_ids(read_case_outcomes(path))) == 37


def test_warmup_rejects_missing_non_reset_prefix_and_audits_approximation() -> None:
    case = _case(prefix=0)
    with pytest.raises(ValueError, match="Missing warmup prefix"):
        warmup_metadata(case)
    case.court_reset.fill_(True)
    metadata = warmup_metadata(case)
    assert metadata["reset_seen"] is True
    assert metadata["initialization_quality"] == "prefix_approximation"
    assert metadata["original_donor_state_available"] is False


def test_strict_verification_requires_contact_or_stability_and_rejects_timeout() -> None:
    base = {
        "post_contact_steps": 20,
        "required_post_contact_steps": 20,
        "rally_terminal_step": -1,
        "stable_run": 0,
        "required_stable_steps": 8,
        "timed_out": False,
    }
    assert strict_branch_verified(is_fall_case=False, contacted=True, **base)
    assert not strict_branch_verified(is_fall_case=False, contacted=False, **base)
    assert not strict_branch_verified(is_fall_case=False, contacted=True, **{**base, "post_contact_steps": 19})
    assert strict_branch_verified(
        is_fall_case=False, contacted=True, **{**base, "post_contact_steps": 2, "rally_terminal_step": 7}
    )
    assert not strict_branch_verified(is_fall_case=False, contacted=True, **{**base, "timed_out": True})
    assert strict_branch_verified(is_fall_case=True, contacted=False, **{**base, "stable_run": 8})
    assert not strict_branch_verified(is_fall_case=True, contacted=True, **{**base, "stable_run": 7})


def test_recurrent_adapter_loads_normalizer_and_never_uses_source_hidden(tmp_path) -> None:
    torch.manual_seed(3)
    actor = V3EndToEndGRUCore(hidden_dim=8)
    actor.obs_norm.mean.fill_(0.25)
    checkpoint = tmp_path / "donor.pt"
    torch.save({"iteration": 17, "hidden_dim": 8, "student_state_dict": actor.state_dict()}, checkpoint)
    donor = RecurrentDonorAdapter.from_checkpoint("v3", checkpoint, torch.device("cpu"))
    case = _case()
    metadata = donor.reset(case)

    assert donor.actor.obs_norm.mean.eq(0.25).all()
    assert donor.checkpoint_manifest["iteration"] == 17
    assert donor.checkpoint_manifest["includes_obs_normalizer"] is True
    assert metadata["prefix_length"] == 3
    assert donor._h is not None and torch.isfinite(donor._h).all()
    assert not donor._h.eq(91.0).any()


class _FakeV2:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []

    def step_raw_115(self, raw: torch.Tensor):
        self.calls.append(raw.clone())
        action = torch.full((1, 23), float(len(self.calls)) / 100.0)
        return action, torch.zeros(1, 11), {}


def test_v2_prefix_burn_forces_first_reset_and_discards_prefix_actions() -> None:
    teacher = _FakeV2()
    donor = V2DonorAdapter("v2", teacher, "a" * 64, checkpoint_manifest={})
    case = _case(prefix=3)
    metadata = donor.reset(case)
    assert len(teacher.calls) == 3
    assert teacher.calls[0][0, 114] == 1.0
    assert teacher.calls[1][0, 114] == 0.0
    assert teacher.calls[2][0, 114] == 0.0
    assert metadata["prefix_reset_seen"] is False
    raw = _raw(1)
    action, features = donor.act(raw, torch.zeros(1, 23), torch.tensor([False]))
    assert action.shape == (1, 23) and features.shape == (1, 140)
    assert len(teacher.calls) == 4


def test_student_state_dagger_labels_do_not_claim_student_recovery() -> None:
    actor = V3EndToEndGRUCore(hidden_dim=8)
    donor = RecurrentDonorAdapter("v4", actor, "b" * 64)
    case = _case()
    original = _successful_result(case, donor)
    student_raw = _raw(4, resets=[True, False, False, False])
    student_last = torch.randn(4, 23)
    student_resets = torch.tensor([True, False, False, False])

    labels = label_student_visited_sequence(
        donor=donor,
        case=case,
        successful_donor_rollout=original,
        student_raw_obs=student_raw,
        student_last_a=student_last,
        student_resets=student_resets,
        student_sequence_recovered=False,
    )
    expected_features, _ = preprocess_raw_115_to_140(student_raw, student_last)
    assert labels.state_source == "student_rollout"
    assert labels.supervision_mode == "dagger"
    assert labels.outcome["label_context"] == "student_visited_sequence"
    assert labels.outcome["student_sequence_recovered"] is False
    assert labels.outcome["recovery_certifies"] == "original_donor_rollout"
    assert labels.outcome["original_donor_outcome"]["recovered"] is True
    torch.testing.assert_close(labels.features, expected_features)
    record = labels.to_teacher_record("repair")
    record.validate()
    assert record.state_source == "student_rollout" and record.supervision_mode == "dagger"


def test_student_labeler_rejects_uncertified_or_reset_mismatched_sequences() -> None:
    donor = RecurrentDonorAdapter("v4", V3EndToEndGRUCore(hidden_dim=8), "b" * 64)
    case = _case()
    original = _successful_result(case, donor)
    with pytest.raises(ValueError, match="reset flags"):
        label_student_visited_sequence(
            donor=donor,
            case=case,
            successful_donor_rollout=original,
            student_raw_obs=_raw(2),
            student_last_a=torch.zeros(2, 23),
            student_resets=torch.tensor([True, False]),
        )
    original.outcome["recovered"] = False
    with pytest.raises(ValueError, match="actually successful"):
        label_student_visited_sequence(
            donor=donor,
            case=case,
            successful_donor_rollout=original,
            student_raw_obs=_raw(2),
            student_last_a=torch.zeros(2, 23),
            student_resets=torch.zeros(2, dtype=torch.bool),
        )


def test_audit_schema_preserves_post_contact_frames_but_masks_bc(tmp_path) -> None:
    actor = V3EndToEndGRUCore(hidden_dim=8)
    donor = RecurrentDonorAdapter("v4", actor, "b" * 64)
    case = _case()
    result = _successful_result(case, donor)
    result.alive_mask = torch.tensor([True, True])
    result.mask = torch.tensor([True, False])
    record = result.to_teacher_record("repair")
    pool = TeacherTrajectoryPool([case])
    pool.add(record)
    path = tmp_path / "pool.pt"
    pool.save(path)
    loaded = TeacherTrajectoryPool.load(path).records[0]
    assert loaded.mask.tolist() == [True, False]
    assert loaded.alive_mask.tolist() == [True, True]
    assert loaded.raw_obs.shape == (2, 115) and loaded.last_a.shape == (2, 23)
    assert loaded.state_source == "donor_rollout" and loaded.supervision_mode == "bc"
    loaded.alive_mask[0] = False
    with pytest.raises(ValueError, match="must be alive"):
        loaded.validate()


def test_component_fingerprint_covers_every_file_and_case_hash_covers_tape(tmp_path) -> None:
    components = {}
    for name in ("stage2a", "stage2b", "stage2c", "stage3"):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        components[name] = path
    digest, manifest = donor_component_fingerprint(components)
    assert len(digest) == 64 and set(manifest) == set(components)
    components["stage2c"].write_bytes(b"changed")
    changed, _ = donor_component_fingerprint(components)
    assert changed != digest

    case = _case()
    original_hash = failure_case_sha256(case)
    assert original_hash == failure_case_sha256(case)
    case.action_both[0, 1, 0] += 1.0
    assert failure_case_sha256(case) != original_hash


def test_output_directory_must_be_new_or_empty(tmp_path) -> None:
    output = prepare_output_dir(tmp_path / "new-output")
    assert output.is_dir()
    (output / "coverage.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError, match="new/empty"):
        prepare_output_dir(output)


def test_teacher_record_donor_hash_is_a_real_digest() -> None:
    case = _case()
    donor = RecurrentDonorAdapter("v4", V3EndToEndGRUCore(hidden_dim=8), hashlib.sha256(b"v4").hexdigest())
    result = _successful_result(case, donor)
    result.to_teacher_record("repair").validate()


def test_coach_keeps_fixed_intercept_with_tactical_guidance() -> None:
    from badmintonlab_game.be2e_v3.donor_counterfactual import V2CoachDonorAdapter

    class CoachTeacher(_FakeV2):
        def step_raw_115(self, raw, **guidance):
            assert guidance.get("smart_intercept_mask") is None
            assert guidance["target_lead_mask"].all()
            assert guidance["override_mask"].all()
            return super().step_raw_115(raw)

    donor = V2CoachDonorAdapter("v2-coach", CoachTeacher(), "a" * 64, checkpoint_manifest={})
    action, features = donor.act(_raw(1), torch.zeros(1, 23), torch.tensor([False]))
    assert action.shape == (1, 23) and features.shape == (1, 140)
