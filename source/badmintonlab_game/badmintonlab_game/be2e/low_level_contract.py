"""Versioned low-level observation/action metadata shared by training, evaluation, and recording."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from .action_contract import TRAIN_ACTION_SCALE

LOW_LEVEL_CONTRACT_KEY = "low_level_contract"
LOW_LEVEL_CONTRACT_VERSION = 1
LOW_LEVEL_OBSERVATION_VERSION = "be2e_actor_217_v2"
LEGACY_LOW_LEVEL_OBSERVATION_VERSION = "be2e_actor_216_v1"
LOW_LEVEL_ACTION_VERSION = "uniform_radian_pd_target_v1"


def make_low_level_contract(task: str, target_overshoot_scale: float) -> dict[str, Any]:
    """Describe the physical action contract under which a low-level checkpoint is trained."""
    overshoot = float(target_overshoot_scale)
    if not math.isfinite(overshoot) or overshoot < 0.0:
        raise ValueError(f"Low-level target overshoot must be finite and non-negative, got {overshoot}")
    return {
        "version": LOW_LEVEL_CONTRACT_VERSION,
        "task": str(task),
        "observation_version": LOW_LEVEL_OBSERVATION_VERSION,
        "action_version": LOW_LEVEL_ACTION_VERSION,
        "train_action_scale": float(TRAIN_ACTION_SCALE),
        "target_overshoot_scale": overshoot,
    }


def _legacy_overshoot_from_env_yaml(checkpoint_path: str) -> float | None:
    """Read only the scalar top-level field from Isaac Lab's Python-tagged config YAML.

    ``safe_load`` cannot parse those tags, and deserializing the full config is unnecessary for this
    one scalar. Missing legacy configs remain unknown rather than silently selecting a 1.5x chassis.
    """
    env_path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "params", "env.yaml")
    try:
        with open(env_path, encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("action_target_overshoot_scale:"):
                    value = float(line.split(":", 1)[1].strip())
                    return value if math.isfinite(value) and value >= 0.0 else None
    except (OSError, ValueError):
        return None
    return None


def resolve_low_level_contract(
    checkpoint_path: str,
    *,
    payload: dict[str, Any] | None = None,
    target_overshoot_override: float | None = None,
    stage2_eval_task: str | None = None,
) -> dict[str, Any]:
    """Resolve a checkpoint's low-level contract, recording every explicit override.

    New checkpoints carry their contract inline. Legacy checkpoints may use the exact same-run
    ``params/env.yaml``. If neither source exists, the caller must explicitly select the overshoot;
    guessing would silently evaluate a legacy 0.0x policy with the 1.5x Stage 2C actuator targets.
    """
    if payload is None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = payload.get(LOW_LEVEL_CONTRACT_KEY)
    source = "checkpoint"
    if saved is None:
        legacy_overshoot = _legacy_overshoot_from_env_yaml(checkpoint_path)
        if legacy_overshoot is not None:
            saved = make_low_level_contract(task="legacy_unknown", target_overshoot_scale=legacy_overshoot)
            source = "params/env.yaml"
        elif target_overshoot_override is not None:
            saved = make_low_level_contract(task="legacy_unknown", target_overshoot_scale=target_overshoot_override)
            source = "explicit_override"
        else:
            raise ValueError(
                f"Cannot determine low-level action contract for {checkpoint_path}: checkpoint has no "
                f"'{LOW_LEVEL_CONTRACT_KEY}' and its params/env.yaml has no action_target_overshoot_scale. "
                "Pass --ll_overshoot_scale explicitly (0.0 for legacy 2B, or the value used for training)."
            )
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid low-level contract in {checkpoint_path}: expected a dictionary")

    resolved = dict(saved)
    required = ("observation_version", "action_version", "train_action_scale", "target_overshoot_scale")
    missing = [key for key in required if key not in resolved]
    if missing:
        raise ValueError(f"Low-level contract in {checkpoint_path} is missing fields: {missing}")
    saved_observation_version = resolved["observation_version"]
    if saved_observation_version == LEGACY_LOW_LEVEL_OBSERVATION_VERSION:
        resolved["observation_version"] = LOW_LEVEL_OBSERVATION_VERSION
        resolved["observation_migrated_from"] = LEGACY_LOW_LEVEL_OBSERVATION_VERSION
    elif saved_observation_version != LOW_LEVEL_OBSERVATION_VERSION:
        raise ValueError(f"Unsupported low-level observation contract in {checkpoint_path}: {resolved}")
    if resolved["action_version"] != LOW_LEVEL_ACTION_VERSION:
        raise ValueError(f"Unsupported low-level action contract in {checkpoint_path}: {resolved}")
    if not math.isclose(float(resolved["train_action_scale"]), TRAIN_ACTION_SCALE, abs_tol=1e-12):
        raise ValueError(f"Unsupported low-level train_action_scale in {checkpoint_path}: {resolved}")
    saved_overshoot = float(resolved["target_overshoot_scale"])
    if not math.isfinite(saved_overshoot) or saved_overshoot < 0.0:
        raise ValueError(f"Invalid low-level target_overshoot_scale in {checkpoint_path}: {saved_overshoot}")

    resolved["contract_source"] = source
    resolved["checkpoint_overshoot_scale"] = saved_overshoot
    resolved["overshoot_overridden"] = False
    if target_overshoot_override is not None and source != "explicit_override":
        override = float(target_overshoot_override)
        if not math.isfinite(override) or override < 0.0:
            raise ValueError(f"Low-level target overshoot override must be finite and non-negative, got {override}")
        resolved["target_overshoot_scale"] = override
        resolved["overshoot_overridden"] = not math.isclose(override, saved_overshoot, abs_tol=1e-12)
    if stage2_eval_task is not None:
        task = resolved.get("task")
        fast_tasks = {
            "T1-Be2e-Hit2BFast-v0": "T1-Be2e-Hit2B-v0",
            "T1-Be2e-Hit2CFast-v0": "T1-Be2e-Hit2C-v0",
        }
        effective_task = fast_tasks.get(task, task)
        curriculum = payload.get("curriculum_state")
        if (
            task in ("T1-Be2e-Hit2A-v0", "T1-Be2e-Hit2AFast-v0")
            and isinstance(curriculum, dict)
            and curriculum.get("in_2b_plus") is True
        ):
            effective_task = "T1-Be2e-Hit2B-v0"
        if effective_task not in (None, "legacy_unknown", stage2_eval_task):
            raise ValueError(f"Checkpoint task {task} does not match evaluator task {stage2_eval_task}")
        resolved["stage2_eval_task"] = stage2_eval_task
    resolved["checkpoint_path"] = os.path.abspath(checkpoint_path)
    return resolved
