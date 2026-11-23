"""Pure-torch checkpoint transfer contracts for low-level Stage 1/2 training."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable

import torch

from .low_level_contract import LOW_LEVEL_CONTRACT_KEY

SKILL_LADDER_STATE_KEY = "skill_ladder_state"
CURRICULUM_STATE_KEY = "curriculum_state"


def load_actor_transfer(
    policy: torch.nn.Module,
    model_state_dict: dict[str, torch.Tensor],
    *,
    init_std: list[float] | torch.Tensor,
    min_std: list[float] | torch.Tensor,
    max_std: list[float] | torch.Tensor,
    inherit_log_std: bool = False,
) -> None:
    """Load Actor means into a fresh task while leaving its Critic and optimizer untouched.

    Exploration starts from the selected profile by default. Source ``log_std`` and persisted std bounds
    are intentionally excluded; opting into inherited std transfers only ``log_std`` and clamps it to
    the new task's bounds. Set the new bounds before loading so they cannot be overwritten by the checkpoint.
    """
    policy.set_std_bounds(init_std, min_std, max_std, reset_log_std=True)
    actor_state = {
        key: value
        for key, value in model_state_dict.items()
        if key.startswith("actor.") or (inherit_log_std and key == "log_std")
    }
    policy.load_state_dict(actor_state, strict=False)
    policy.clamp_log_std_()


def apply_resume_std_override(
    policy: torch.nn.Module,
    *,
    init_std: list[float] | torch.Tensor,
    min_std: list[float] | torch.Tensor,
    max_std: list[float] | torch.Tensor,
    override: bool,
) -> None:
    """Apply an explicitly requested profile *after* resume, preserving learned exploration std.

    The default resume path is a no-op: the complete checkpoint, including its persisted bounds, wins.
    Call this only after the runner has restored the model and optimizer state.
    """
    if override:
        policy.set_std_bounds(init_std, min_std, max_std, reset_log_std=False)
    policy.clamp_log_std_()


def save_low_level_checkpoint(
    path: str,
    save_model: Callable[[str], None],
    skill_ladder_state: dict | None,
    low_level_contract: dict | None = None,
    curriculum_state: dict | None = None,
) -> None:
    """Atomically publish a low-level model with its curriculum and physical action contract."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".be2e_model_", suffix=".pt", dir=directory)
    os.close(fd)
    try:
        save_model(temporary)
        payload = torch.load(temporary, map_location="cpu", weights_only=False)
        payload[SKILL_LADDER_STATE_KEY] = skill_ladder_state
        payload[LOW_LEVEL_CONTRACT_KEY] = low_level_contract
        payload[CURRICULUM_STATE_KEY] = curriculum_state
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
