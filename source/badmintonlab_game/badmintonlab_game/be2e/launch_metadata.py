"""Reproducible, JSON-safe launch metadata for BE2E training runs."""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

TACTICAL_OBSERVATION_VERSION = "be2e_tactical_76_v1"
TACTICAL_ACTION_VERSION = "be2e_tactical_6d_v1"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return repr(value)


def git_revision(cwd: str | None = None) -> dict[str, Any]:
    """Return code identity without embedding user identity or a list of local file names."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": head, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def build_launch_metadata(
    *,
    resolved_args: Mapping[str, Any],
    raw_argv: list[str],
    hydra_args: list[str] | None = None,
    seed: int,
    source_checkpoints: Mapping[str, str | None],
    source_eval_report: str | None = None,
    low_level_contract: Mapping[str, Any] | None = None,
    gate_values: Mapping[str, float | int] | None = None,
    gate_defaults: Mapping[str, float | int] | None = None,
    gate_override_reason: str | None = None,
    revision: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture the resolved launch and reject unexplained acceptance-gate changes."""
    gate_values = dict(gate_values or {})
    gate_defaults = dict(gate_defaults or {})
    overrides = {
        key: {"default": gate_defaults.get(key), "actual": value}
        for key, value in gate_values.items()
        if key in gate_defaults and value != gate_defaults[key]
    }
    if overrides and not (gate_override_reason or "").strip():
        raise ValueError(
            f"Acceptance-gate overrides {sorted(overrides)} require --gate_override_reason "
            "so later evaluations can interpret the run correctly"
        )
    if source_eval_report is not None:
        source_eval_report = os.path.abspath(source_eval_report)
        if not os.path.isfile(source_eval_report):
            raise FileNotFoundError(f"Source evaluation report does not exist: {source_eval_report}")

    checkpoints = {name: os.path.abspath(path) if path else None for name, path in source_checkpoints.items()}
    contract = _json_safe(low_level_contract) if low_level_contract is not None else None
    return {
        "schema_version": 1,
        "revision": _json_safe(revision if revision is not None else git_revision()),
        "seed": int(seed),
        "cli": {
            "resolved": _json_safe(resolved_args),
            "raw_argv": list(raw_argv),
            "hydra_args": list(hydra_args or []),
        },
        "source_checkpoints": checkpoints,
        "source_eval_report": source_eval_report,
        "contracts": {
            "low_level": contract,
            "tactical_observation_version": TACTICAL_OBSERVATION_VERSION,
            "tactical_action_version": TACTICAL_ACTION_VERSION,
        },
        "acceptance_gates": {
            "actual": _json_safe(gate_values),
            "defaults": _json_safe(gate_defaults),
            "overrides": _json_safe(overrides),
            "override_reason": gate_override_reason,
        },
        "extra": _json_safe(extra or {}),
    }


def write_launch_yaml(log_dir: str, metadata: Mapping[str, Any]) -> str:
    """Atomically write ``params/launch.yaml`` beside the resolved env and agent configs."""
    params = os.path.join(os.path.abspath(log_dir), "params")
    os.makedirs(params, exist_ok=True)
    destination = os.path.join(params, "launch.yaml")
    fd, temporary = tempfile.mkstemp(prefix=".launch_", suffix=".yaml", dir=params, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            yaml.safe_dump(metadata, stream, sort_keys=False, allow_unicode=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return destination
