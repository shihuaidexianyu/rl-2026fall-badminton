"""Exact weight transplant from plain LayerNorm MLP actors into a :class:`~.network.SplitActor` (pure torch).

The body branch is a copy of ``body_source`` whose first layer drops the observation columns it must not see. Those
columns are pinned to ``mean_obs`` and folded into the first-layer bias, so the body branch computes exactly what
``body_source`` computes on an observation whose hidden columns are replaced by their mean (the arm-blind probe).
Its output layer keeps only the body joints' rows. The upper branch is a full copy of ``upper_source`` with only the
upper joints' output rows. No data and no training are involved.
"""

from __future__ import annotations

import torch

from .network import expand_actor_input_state_dict, infer_ln_mlp_hidden_dims
from .obs_layout import ACTOR_DIM, actor_split_indices


def hidden_actor_columns(split: str) -> list[int]:
    """Actor observation columns the body branch of ``split`` does not read."""
    body_obs, _, _ = actor_split_indices(split)
    keep = set(body_obs)
    return [c for c in range(ACTOR_DIM) if c not in keep]


def _plain_actor(state_dict: dict[str, torch.Tensor], prefix: str) -> tuple[dict[str, torch.Tensor], int]:
    actor = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not actor or "upper_act_idx" in actor:
        raise ValueError(f"Expected a plain LayerNorm MLP actor under {prefix!r}")
    actor = expand_actor_input_state_dict(actor, target_dim=ACTOR_DIM)
    hidden = infer_ln_mlp_hidden_dims(actor, prefix="")
    last = 3 * len(hidden)  # Linear, LayerNorm, activation per hidden layer, then the output Linear.
    if f"{last}.weight" not in actor or actor["0.weight"].shape[1] != ACTOR_DIM:
        raise ValueError(f"Actor under {prefix!r} is not a {ACTOR_DIM}-input build_ln_mlp")
    return actor, last


def transplant_split_actor(
    body_source: dict[str, torch.Tensor],
    upper_source: dict[str, torch.Tensor],
    split: str,
    mean_obs: torch.Tensor,
    *,
    prefix: str = "actor.",
) -> dict[str, torch.Tensor]:
    """Return the state dict (with ``prefix``) of a ``split`` SplitActor built from two plain actor state dicts."""
    body_obs, body_act, upper_act = actor_split_indices(split)
    body_actor, body_last = _plain_actor(body_source, prefix)
    upper_actor, upper_last = _plain_actor(upper_source, prefix)
    if body_last != upper_last or any(
        body_actor[k].shape != upper_actor[k].shape for k in body_actor if k in upper_actor
    ):
        raise ValueError("body_source and upper_source actors must have the same architecture")
    mean = torch.as_tensor(mean_obs, dtype=torch.float64).flatten()
    if mean.numel() != ACTOR_DIM:
        raise ValueError(f"mean_obs must have {ACTOR_DIM} entries, got {mean.numel()}")
    hidden = torch.tensor(hidden_actor_columns(split), dtype=torch.long)
    keep = torch.tensor(body_obs, dtype=torch.long)
    b_rows = torch.tensor(body_act, dtype=torch.long)
    u_rows = torch.tensor(upper_act, dtype=torch.long)

    out: dict[str, torch.Tensor] = {}
    for key, value in body_actor.items():
        idx = int(key.split(".")[0])
        if idx == 0 and key.endswith("weight"):
            value = value[:, keep]
        elif idx == 0 and key.endswith("bias"):
            w0 = body_actor["0.weight"].to(torch.float64)
            value = (value.to(torch.float64) + w0[:, hidden] @ mean[hidden]).to(value.dtype)
        elif idx == body_last:
            value = value[b_rows]
        out[f"body.{key}"] = value.detach().clone()
    for key, value in upper_actor.items():
        if int(key.split(".")[0]) == upper_last:
            value = value[u_rows]
        out[f"upper.{key}"] = value.detach().clone()
    order = torch.cat((b_rows, u_rows))
    out["body_obs_idx"] = keep.clone()
    out["body_act_idx"] = b_rows.clone()
    out["upper_act_idx"] = u_rows.clone()
    out["inv_perm"] = torch.argsort(order)
    return {f"{prefix}{k}": v for k, v in out.items()}


def blind_observation(obs: torch.Tensor, split: str, mean_obs: torch.Tensor) -> torch.Tensor:
    """``obs`` with the hidden columns of ``split`` replaced by ``mean_obs`` (the arm-blind probe input)."""
    cols = torch.tensor(hidden_actor_columns(split), dtype=torch.long, device=obs.device)
    out = obs.clone()
    out[..., cols] = torch.as_tensor(mean_obs, dtype=obs.dtype, device=obs.device)[cols]
    return out
