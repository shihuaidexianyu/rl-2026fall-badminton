"""Launch metadata must make checkpoint provenance and gate overrides auditable."""

from __future__ import annotations

import os

import pytest
import yaml
from badmintonlab_game.be2e.launch_metadata import build_launch_metadata, write_launch_yaml
from badmintonlab_game.be2e.low_level_contract import make_low_level_contract


def _metadata(tmp_path, *, reason="intentional curriculum smoke test"):
    source = tmp_path / "source.pt"
    source.write_bytes(b"checkpoint")
    report = tmp_path / "stage2_eval.json"
    report.write_text('{"passed": false}', encoding="utf-8")
    return build_launch_metadata(
        resolved_args={"task": "T1-Be2e-SelfPlay-v0", "num_envs": 8, "headless": True},
        raw_argv=["train_stage3.py", "--num_envs", "8"],
        hydra_args=["env.selfplay.macro_steps=10"],
        seed=42,
        source_checkpoints={"low_level": str(source), "resume": None},
        source_eval_report=str(report),
        low_level_contract=make_low_level_contract("T1-Be2e-Hit2C-v0", 1.5),
        gate_values={"promote_win_rate": 0.60, "min_warmup_rallies": 100},
        gate_defaults={"promote_win_rate": 0.65, "min_warmup_rallies": 30000},
        gate_override_reason=reason,
        revision={"commit": "abc123", "dirty": False},
    )


def test_launch_metadata_records_resolved_provenance_and_gate_override(tmp_path):
    metadata = _metadata(tmp_path)
    assert metadata["revision"] == {"commit": "abc123", "dirty": False}
    assert metadata["seed"] == 42
    assert metadata["cli"]["resolved"]["num_envs"] == 8
    assert metadata["cli"]["hydra_args"] == ["env.selfplay.macro_steps=10"]
    assert metadata["source_checkpoints"]["low_level"] == os.path.abspath(tmp_path / "source.pt")
    assert metadata["source_checkpoints"]["resume"] is None
    assert metadata["source_eval_report"].endswith("stage2_eval.json")
    assert metadata["contracts"]["low_level"]["target_overshoot_scale"] == 1.5
    assert metadata["contracts"]["tactical_action_version"] == "be2e_tactical_6d_v1"
    assert metadata["acceptance_gates"]["overrides"]["promote_win_rate"] == {
        "default": 0.65,
        "actual": 0.60,
    }
    assert metadata["acceptance_gates"]["override_reason"] == "intentional curriculum smoke test"


def test_gate_override_requires_an_explicit_reason(tmp_path):
    with pytest.raises(ValueError, match="--gate_override_reason"):
        _metadata(tmp_path, reason=None)


def test_missing_source_evaluation_is_not_silently_recorded(tmp_path):
    with pytest.raises(FileNotFoundError, match="Source evaluation report"):
        build_launch_metadata(
            resolved_args={},
            raw_argv=[],
            seed=1,
            source_checkpoints={},
            source_eval_report=str(tmp_path / "missing.json"),
            revision={"commit": "abc", "dirty": False},
        )


def test_launch_yaml_is_atomically_written_as_plain_safe_yaml(tmp_path):
    metadata = _metadata(tmp_path)
    log_dir = tmp_path / "logs" / "run"
    path = write_launch_yaml(str(log_dir), metadata)
    assert path == str(log_dir / "params" / "launch.yaml")
    with open(path, encoding="utf-8") as stream:
        restored = yaml.safe_load(stream)
    assert restored == metadata
    assert not list((log_dir / "params").glob(".launch_*"))
