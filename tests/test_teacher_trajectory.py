from __future__ import annotations

import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore
from badmintonlab_game.be2e_v3.teacher_trajectory import (
    TeacherTrajectory,
    TeacherTrajectoryPool,
    deployment_actor_parameters,
    run_teacher_supervision_step,
)


def _case(
    case_id: str,
    split: str = "train",
    original_split: str | None = None,
    hidden_dim: int = 16,
) -> SimpleNamespace:
    return SimpleNamespace(
        case_id=case_id,
        split=split,
        diagnostic_original_split=original_split if original_split is not None else split,
        learner_h=torch.zeros(1, hidden_dim),
        ref_h=torch.zeros(1, hidden_dim),
        court_reset=torch.tensor([False]),
        pre_obs_raw=None,
        pre_last_a=None,
        pre_resets=None,
    )


def _record(
    case_id: str = "case-a",
    donor: str = "v3",
    *,
    role: str = "repair",
    score: float = 0.0,
    steps: int = 5,
) -> TeacherTrajectory:
    return TeacherTrajectory(
        case_id=case_id,
        donor=donor,
        donor_sha256=hashlib.sha256(donor.encode()).hexdigest(),
        features=torch.randn(steps, 140),
        actions=torch.randn(steps, 23).clamp(-6.0, 6.0),
        mask=torch.ones(steps, dtype=torch.bool),
        resets=torch.zeros(steps, dtype=torch.bool),
        role=role,
        outcome={"recovered": True, "selection_score": score},
        selection_score=score,
    )


def test_selects_one_best_actual_donor_without_averaging() -> None:
    pool = TeacherTrajectoryPool([_case("case-a")])
    weak = _record(donor="v3", score=0.2)
    strong = _record(donor="v7", score=0.9)
    pool.add(weak)
    pool.add(strong)

    selected = pool.select(8, seed=7, roles=("repair",))

    assert len(selected) == 1
    assert selected[0].donor == "v7"
    assert torch.equal(selected[0].actions, strong.actions)
    assert not torch.equal(selected[0].actions, (weak.actions + strong.actions) / 2)


def test_training_selection_excludes_both_current_and_original_held_out() -> None:
    pool = TeacherTrajectoryPool(
        [
            _case("train"),
            _case("held", split="held_out"),
            _case("runtime-train", split="train", original_split="held_out"),
        ]
    )
    for case_id in pool.cases:
        pool.add(_record(case_id=case_id))

    selected = pool.select(10, seed=0)
    assert {record.case_id for record in selected} == {"train"}
    assert {record.case_id for record in pool.select(10, seed=0, training_only=False)} == set(pool.cases)


def test_repair_and_retention_roles_can_be_sampled_independently() -> None:
    pool = TeacherTrajectoryPool([_case("case-a")])
    pool.add(_record(role="repair"))
    pool.add(_record(role="retention", donor="v8", score=1.0))

    assert [r.role for r in pool.select(4, seed=0, roles=("repair",))] == ["repair"]
    assert [r.role for r in pool.select(4, seed=0, roles=("retention",))] == ["retention"]


def test_round_trip_preserves_sequences_case_state_and_manifest(tmp_path) -> None:
    pool = TeacherTrajectoryPool([_case("case-a")])
    record = _record(steps=7)
    pool.add(record)
    path = tmp_path / "teacher_pool.pt"
    manifest = {"source_checkpoint_sha256": "b" * 64, "seed": 142}
    pool.save(path, manifest=manifest)

    loaded = TeacherTrajectoryPool.load(path)

    assert loaded.summary()["records"] == 1
    assert loaded.manifest == manifest
    assert loaded.cases["case-a"].split == "train"
    actual = loaded.records[0]
    assert torch.equal(actual.features, record.features)
    assert torch.equal(actual.actions, record.actions)
    assert torch.equal(actual.mask, record.mask)
    assert torch.equal(actual.resets, record.resets)


def test_rejects_unexecutable_or_empty_teacher_labels() -> None:
    record = _record()
    record.actions[0, 0] = 6.1
    with pytest.raises(ValueError, match="executable clipped"):
        record.validate()

    record = _record()
    record.mask.zero_()
    with pytest.raises(ValueError, match="at least one trainable"):
        record.validate()


def test_case_must_be_registered_exactly_once() -> None:
    pool = TeacherTrajectoryPool([_case("case-a")])
    with pytest.raises(ValueError, match="Duplicate source case"):
        pool.add_case(_case("case-a"))
    with pytest.raises(KeyError, match="Source case"):
        pool.add(_record(case_id="missing"))


def test_teacher_update_changes_actor_but_not_aux_log_std_or_reference() -> None:
    torch.manual_seed(4)
    student = V3EndToEndGRUCore(hidden_dim=16)
    ref_actor = deepcopy(student).eval()
    pool = TeacherTrajectoryPool([_case("repair"), _case("retain")])
    pool.add(_record(case_id="repair", donor="v3", role="repair", steps=4))
    pool.add(_record(case_id="retain", donor="v8", role="retention", steps=7))
    optimizer = torch.optim.Adam(deployment_actor_parameters(student), lr=1e-3)
    before = {name: parameter.detach().clone() for name, parameter in student.named_parameters()}
    ref_before = {name: parameter.detach().clone() for name, parameter in ref_actor.named_parameters()}

    metrics = run_teacher_supervision_step(
        pool=pool,
        student=student,
        ref_actor=ref_actor,
        optimizer=optimizer,
        device=torch.device("cpu"),
        batch_size=8,
        seed=11,
    )

    assert metrics["updates"] == 1
    assert metrics["repair_records"] == 1
    assert metrics["retention_records"] == 1
    assert metrics["steps"] == 11
    assert metrics["repair_bc"] > 0.0
    assert torch.equal(student.log_std, before["log_std"])
    assert all(
        torch.equal(parameter, before[name])
        for name, parameter in student.named_parameters()
        if name.startswith("aux_head.")
    )
    assert any(
        not torch.equal(parameter, before[name])
        for name, parameter in student.named_parameters()
        if name != "log_std" and not name.startswith("aux_head.")
    )
    assert all(torch.equal(parameter, ref_before[name]) for name, parameter in ref_actor.named_parameters())


def test_empty_or_held_out_only_pool_performs_no_update() -> None:
    student = V3EndToEndGRUCore(hidden_dim=16)
    ref_actor = deepcopy(student)
    optimizer = torch.optim.Adam(deployment_actor_parameters(student), lr=1e-3)
    empty = TeacherTrajectoryPool()
    assert run_teacher_supervision_step(
        pool=empty,
        student=student,
        ref_actor=ref_actor,
        optimizer=optimizer,
        device=torch.device("cpu"),
        batch_size=4,
        seed=0,
    ) == {"updates": 0, "records": 0}

    held_out = TeacherTrajectoryPool([_case("held", split="held_out")])
    held_out.add(_record(case_id="held"))
    assert (
        run_teacher_supervision_step(
            pool=held_out,
            student=student,
            ref_actor=ref_actor,
            optimizer=optimizer,
            device=torch.device("cpu"),
            batch_size=4,
            seed=0,
        )["updates"]
        == 0
    )


def test_audit_fields_round_trip_and_actionable_mask_requires_alive(tmp_path) -> None:
    record = _record(steps=4)
    record.raw_obs = torch.randn(4, 115)
    record.last_a = torch.randn(4, 23)
    record.alive_mask = torch.ones(4, dtype=torch.bool)
    record.mask = torch.tensor([True, True, False, False])
    pool = TeacherTrajectoryPool([_case("case-a")])
    pool.add(record)
    path = tmp_path / "audited-teacher.pt"
    pool.save(path)

    loaded = TeacherTrajectoryPool.load(path).records[0]
    assert torch.equal(loaded.raw_obs, record.raw_obs)
    assert torch.equal(loaded.last_a, record.last_a)
    assert loaded.alive_mask.tolist() == [True, True, True, True]
    assert loaded.mask.tolist() == [True, True, False, False]
    assert loaded.state_source == "donor_rollout"
    assert loaded.supervision_mode == "bc"
    loaded.alive_mask[0] = False
    with pytest.raises(ValueError, match="must be alive"):
        loaded.validate()


def test_student_state_schema_requires_separate_recovery_audit() -> None:
    record = _record()
    record.state_source = "student_rollout"
    record.supervision_mode = "dagger"
    with pytest.raises(ValueError, match="student_sequence_recovered"):
        record.validate()
    record.outcome["student_sequence_recovered"] = False
    record.outcome["label_context"] = "student_visited_sequence"
    record.validate()
    assert record.outcome["recovered"] is True  # Certifies the original donor rollout only.


def test_every_update_batch_is_stratified_when_both_roles_exist() -> None:
    torch.manual_seed(9)
    student = V3EndToEndGRUCore(hidden_dim=16)
    ref_actor = deepcopy(student).eval()
    cases = [_case(f"case-{index}") for index in range(20)]
    pool = TeacherTrajectoryPool(cases)
    for index in range(20):
        pool.add(_record(case_id=f"case-{index}", donor=f"repair-{index}", role="repair"))
        pool.add(_record(case_id=f"case-{index}", donor=f"retention-{index}", role="retention"))
    optimizer = torch.optim.Adam(deployment_actor_parameters(student), lr=1e-3)

    metrics = run_teacher_supervision_step(
        pool=pool,
        student=student,
        ref_actor=ref_actor,
        optimizer=optimizer,
        device=torch.device("cpu"),
        batch_size=8,
        seed=23,
    )

    assert metrics["records"] == 8
    assert metrics["repair_records"] == 4
    assert metrics["retention_records"] == 4
    assert metrics["repair_bc"] > 0.0 and metrics["retention_bc"] > 0.0


def test_stratified_batch_fills_missing_role_from_available_role() -> None:
    torch.manual_seed(10)
    student = V3EndToEndGRUCore(hidden_dim=16)
    ref_actor = deepcopy(student).eval()
    pool = TeacherTrajectoryPool([_case(f"repair-{index}") for index in range(6)])
    for index in range(6):
        pool.add(_record(case_id=f"repair-{index}", role="repair"))
    optimizer = torch.optim.Adam(deployment_actor_parameters(student), lr=1e-3)

    metrics = run_teacher_supervision_step(
        pool=pool,
        student=student,
        ref_actor=ref_actor,
        optimizer=optimizer,
        device=torch.device("cpu"),
        batch_size=6,
        seed=3,
    )

    assert metrics["repair_records"] == 6
    assert metrics["retention_records"] == 0


def test_repair_uses_active_actions_and_ignores_reference_anchor() -> None:
    from badmintonlab_game.be2e_v2.ready_anchor import HEAD_JOINT_INDICES

    student = V3EndToEndGRUCore(hidden_dim=16)
    record = _record()
    with torch.no_grad():
        means, *_ = student.forward_sequence(
            record.features[:, None], torch.zeros(1, 16), record.resets[:, None], return_aux=False
        )
        record.actions = means[:, 0].clone()
        record.actions[:, HEAD_JOINT_INDICES] = 5.0
    pool = TeacherTrajectoryPool([_case("case-a")])
    pool.add(record)
    metrics = run_teacher_supervision_step(
        pool=pool,
        student=student,
        ref_actor=V3EndToEndGRUCore(hidden_dim=16),
        optimizer=torch.optim.SGD(deployment_actor_parameters(student), lr=0.001),
        device=torch.device("cpu"),
        batch_size=1,
        seed=0,
        anchor_coef=1000,
    )
    assert metrics["retention_anchor_mse"] == 0
    assert metrics["loss"] == pytest.approx(0, abs=1e-10)


def test_retention_anchor_matches_active_joint_mse_even_with_small_std() -> None:
    from badmintonlab_game.be2e_v2.ready_anchor import HEAD_JOINT_INDICES

    student = V3EndToEndGRUCore(hidden_dim=16)
    ref = deepcopy(student)
    with torch.no_grad():
        ref.fusion_head[-1].bias.add_(0.25)
        ref.fusion_head[-1].bias[list(HEAD_JOINT_INDICES)] = 4.0
        student.log_std.fill_(-5)
    pool = TeacherTrajectoryPool([_case("case-a")])
    pool.add(_record(role="retention"))
    metrics = run_teacher_supervision_step(
        pool=pool,
        student=student,
        ref_actor=ref,
        optimizer=torch.optim.SGD(deployment_actor_parameters(student), lr=0.001),
        device=torch.device("cpu"),
        batch_size=1,
        seed=0,
        anchor_coef=2,
    )
    assert metrics["retention_anchor_mse"] == pytest.approx(0.25**2)
    assert metrics["loss"] == pytest.approx(metrics["retention_bc"] + 2 * 0.25**2)
