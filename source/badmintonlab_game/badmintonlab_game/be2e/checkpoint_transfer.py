"""Pure-torch checkpoint transfer contracts for low-level Stage 1/2 training."""

from __future__ import annotations

import torch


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
