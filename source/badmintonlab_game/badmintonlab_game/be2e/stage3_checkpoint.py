"""Iteration-bound, atomically published Stage 3 model and PFSP-pool checkpoints."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable
from typing import Any

import torch

POOL_STATE_KEY = "pfsp_pool_state_dict"
TRAINING_STATE_KEY = "stage3_training_state"


def _checkpoint_iteration(path: str, payload: dict[str, Any]) -> int:
    iteration = int(payload.get("iter", -1))
    match = re.fullmatch(r"model_(\d+)\.pt", os.path.basename(path))
    if iteration < 0:
        raise ValueError(f"Stage 3 checkpoint has no valid 'iter': {path}")
    if match is not None and int(match.group(1)) != iteration:
        raise ValueError(f"Stage 3 checkpoint filename/model iteration mismatch: {path} vs iter={iteration}")
    return iteration


def save_stage3_checkpoint(
    path: str,
    save_model: Callable[[str], None],
    pool_state: dict[str, Any],
    training_state: dict[str, Any] | None = None,
) -> int:
    """Embed the pool in one atomically published model and write an iteration-specific sidecar.

    The embedded copy is authoritative, so a crash between the two atomic publications can never pair
    an older model with a newer pool on resume. ``save_model`` is the runner's original save method.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".stage3_model_", suffix=".pt", dir=directory)
    os.close(fd)
    sidecar = ""
    try:
        save_model(temporary)
        payload = torch.load(temporary, map_location="cpu", weights_only=False)
        iteration = _checkpoint_iteration(path, payload)
        payload[POOL_STATE_KEY] = pool_state
        if training_state is not None:
            if int(training_state.get("completed_iteration", -1)) != iteration:
                raise ValueError("Stage 3 runtime state does not belong to the model being saved")
            payload[TRAINING_STATE_KEY] = training_state
        torch.save(payload, temporary)
        os.replace(temporary, path)

        sidecar_path = os.path.join(directory, f"pfsp_pool_{iteration}.pt")
        fd, sidecar = tempfile.mkstemp(prefix=".stage3_pool_", suffix=".pt", dir=directory)
        os.close(fd)
        torch.save({"iteration": iteration, "pool_state": pool_state}, sidecar)
        os.replace(sidecar, sidecar_path)
        return iteration
    finally:
        for temporary_path in (temporary, sidecar):
            if temporary_path and os.path.exists(temporary_path):
                os.remove(temporary_path)


def load_stage3_pool(
    path: str,
    model_payload: dict[str, Any],
    *,
    legacy_pool_warmstart: bool = False,
) -> tuple[dict[str, Any], str, bool]:
    """Return ``(pool_state, source, is_warmstart)`` bound to this exact model iteration.

    New checkpoints use their embedded pool. Verified iteration-specific or metadata-tagged legacy
    sidecars remain readable. An unversioned shared ``pfsp_pool.pt`` is never selected implicitly for
    an older model: callers must explicitly request legacy_pool_warmstart=True.
    """
    iteration = _checkpoint_iteration(path, model_payload)
    if POOL_STATE_KEY in model_payload:
        return model_payload[POOL_STATE_KEY], f"{path}:{POOL_STATE_KEY}", False

    directory = os.path.dirname(os.path.abspath(path))
    numbered = os.path.join(directory, f"pfsp_pool_{iteration}.pt")
    if os.path.isfile(numbered):
        payload = torch.load(numbered, map_location="cpu", weights_only=False)
        if int(payload.get("iteration", -1)) != iteration or "pool_state" not in payload:
            raise ValueError(f"Stage 3 pool sidecar has invalid iteration metadata: {numbered}")
        return payload["pool_state"], numbered, False

    shared = os.path.join(directory, "pfsp_pool.pt")
    if os.path.isfile(shared):
        payload = torch.load(shared, map_location="cpu", weights_only=False)
        if "pool_state" in payload and int(payload.get("iteration", -1)) == iteration:
            return payload["pool_state"], shared, False
        if legacy_pool_warmstart:
            pool_state = payload.get("pool_state", payload)
            return pool_state, shared, True
        raise ValueError(
            f"Cannot verify that shared pool {shared} belongs to model iteration {iteration}. "
            "Use the matching embedded/numbered pool, or explicitly enable --legacy_pool_warmstart."
        )
    raise FileNotFoundError(f"No PFSP pool is bound to Stage 3 checkpoint {path} (iteration {iteration})")
