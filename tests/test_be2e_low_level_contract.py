"""Low-level checkpoints must drive the same physical action contract in every consumer."""

from __future__ import annotations

import pytest
import torch
from badmintonlab_game.be2e.checkpoint_transfer import save_low_level_checkpoint
from badmintonlab_game.be2e.low_level_contract import (
    LOW_LEVEL_CONTRACT_KEY,
    make_low_level_contract,
    resolve_low_level_contract,
)


def _save_payload(path, payload) -> None:
    torch.save(payload, path)


def test_new_checkpoint_roundtrips_task_and_overshoot(tmp_path):
    checkpoint = tmp_path / "model_7.pt"
    contract = make_low_level_contract("T1-Be2e-Hit2C-v0", 1.5)
    save_low_level_checkpoint(
        str(checkpoint),
        lambda path: _save_payload(path, {"iter": 7, "model_state_dict": {}}),
        skill_ladder_state=None,
        low_level_contract=contract,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload[LOW_LEVEL_CONTRACT_KEY] == contract

    resolved = resolve_low_level_contract(str(checkpoint), payload=payload)
    assert resolved["task"] == "T1-Be2e-Hit2C-v0"
    assert resolved["target_overshoot_scale"] == 1.5
    assert resolved["contract_source"] == "checkpoint"
    assert not resolved["overshoot_overridden"]


def test_legacy_checkpoint_uses_same_run_env_config_and_records_override(tmp_path):
    run = tmp_path / "run"
    params = run / "params"
    params.mkdir(parents=True)
    checkpoint = run / "model_200.pt"
    _save_payload(checkpoint, {"iter": 200, "model_state_dict": {}})
    (params / "env.yaml").write_text(
        "sim:\n  dt: 0.001\nsome_tuple: !!python/tuple [1, 2]\naction_target_overshoot_scale: 0.0\n",
        encoding="utf-8",
    )

    resolved = resolve_low_level_contract(str(checkpoint))
    assert resolved["target_overshoot_scale"] == 0.0
    assert resolved["contract_source"] == "params/env.yaml"
    overridden = resolve_low_level_contract(str(checkpoint), target_overshoot_override=1.5)
    assert overridden["target_overshoot_scale"] == 1.5
    assert overridden["checkpoint_overshoot_scale"] == 0.0
    assert overridden["overshoot_overridden"]


def test_unverifiable_legacy_checkpoint_requires_explicit_overshoot(tmp_path):
    checkpoint = tmp_path / "model_0.pt"
    _save_payload(checkpoint, {"iter": 0, "model_state_dict": {}})
    with pytest.raises(ValueError, match="--ll_overshoot_scale"):
        resolve_low_level_contract(str(checkpoint))

    resolved = resolve_low_level_contract(str(checkpoint), target_overshoot_override=0.0)
    assert resolved["target_overshoot_scale"] == 0.0
    assert resolved["contract_source"] == "explicit_override"
    assert not resolved["overshoot_overridden"]


def test_contract_rejects_unknown_observation_version(tmp_path):
    checkpoint = tmp_path / "model_1.pt"
    contract = make_low_level_contract("T1-Be2e-Hit2C-v0", 1.5)
    contract["observation_version"] = "other_layout"
    _save_payload(checkpoint, {LOW_LEVEL_CONTRACT_KEY: contract})
    with pytest.raises(ValueError, match="observation contract"):
        resolve_low_level_contract(str(checkpoint))


def test_legacy_216_observation_contract_is_recognized_as_zero_extended(tmp_path):
    from badmintonlab_game.be2e.low_level_contract import (
        LEGACY_LOW_LEVEL_OBSERVATION_VERSION,
        LOW_LEVEL_OBSERVATION_VERSION,
    )

    checkpoint = tmp_path / "model_legacy.pt"
    contract = make_low_level_contract("T1-Be2e-Hit2B-v0", 1.5)
    contract["observation_version"] = LEGACY_LOW_LEVEL_OBSERVATION_VERSION
    _save_payload(checkpoint, {LOW_LEVEL_CONTRACT_KEY: contract})

    resolved = resolve_low_level_contract(str(checkpoint))
    assert resolved["observation_version"] == LOW_LEVEL_OBSERVATION_VERSION
    assert resolved["observation_migrated_from"] == LEGACY_LOW_LEVEL_OBSERVATION_VERSION


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_overshoot_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="non-negative"):
        make_low_level_contract("task", value)
    checkpoint = tmp_path / "model_0.pt"
    _save_payload(checkpoint, {"model_state_dict": {}})
    with pytest.raises(ValueError, match="non-negative"):
        resolve_low_level_contract(str(checkpoint), target_overshoot_override=value)


@pytest.mark.parametrize("stage", ["B", "C"])
def test_fast_checkpoint_uses_same_stage_1ms_evaluator(stage):
    contract = make_low_level_contract(f"T1-Be2e-Hit2{stage}Fast-v0", 1.5)
    payload = {LOW_LEVEL_CONTRACT_KEY: contract}
    resolved = resolve_low_level_contract("unused", payload=payload, stage2_eval_task=f"T1-Be2e-Hit2{stage}-v0")
    assert resolved["target_overshoot_scale"] == 1.5
    with pytest.raises(ValueError, match="does not match"):
        resolve_low_level_contract("unused", payload=payload, stage2_eval_task="T1-Be2e-Hit2BPolish-v0")


def test_only_promoted_2a_can_use_2b_evaluator():
    payload = {LOW_LEVEL_CONTRACT_KEY: make_low_level_contract("T1-Be2e-Hit2AFast-v0", 0.0)}
    with pytest.raises(ValueError, match="does not match"):
        resolve_low_level_contract("unused", payload=payload, stage2_eval_task="T1-Be2e-Hit2B-v0")
    payload["curriculum_state"] = {"in_2b_plus": True}
    resolve_low_level_contract("unused", payload=payload, stage2_eval_task="T1-Be2e-Hit2B-v0")
