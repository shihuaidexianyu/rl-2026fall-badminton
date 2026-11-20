"""Function-preserving widening of the running observation normaliser of a checkpoint.

Pure torch.  ``ClippedActorCritic`` feeds ``clip((x - mean) / (std + eps), +-5)`` into the first linear layer
(RSL-RL ``EmpiricalNormalization``, eps = 1e-2).  After 2000 footwork iterations the normaliser has seen ~3.5e8
samples, so it barely moves any more, and its velocity fields were learnt at <= 1 m/s: ``lin_vel_h`` clips at
~1.5 m/s forward / ~1.0 m/s lateral and ``cmd_vel_h`` at ~1.6 / ~0.9 m/s.  A faster command or body speed would
look the same to the policy as one at the clip edge.

Scaling the denominator ``std + eps`` of a field by ``factor`` and the matching first-layer weight columns by
the same factor leaves the first-layer activation unchanged for every input inside the old clip range (mean and
bias untouched) and moves the clip edge out by ``factor``.
"""

from __future__ import annotations

import torch

NORMALIZER_EPS = 1e-2


def widen_fields(
    state_dict: dict[str, torch.Tensor],
    normalizer: str,
    first_weight: str,
    indices: list[int],
    factor: float,
    eps: float = NORMALIZER_EPS,
) -> None:
    """In place: ``std + eps`` of ``indices`` scaled by ``factor`` (``var`` kept consistent), ``W[:, indices]`` too."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    idx = torch.as_tensor(indices, dtype=torch.long)
    std = state_dict[f"{normalizer}._std"].clone()
    flat = std.view(-1)
    flat[idx] = (flat[idx] + eps) * factor - eps
    state_dict[f"{normalizer}._std"] = std
    state_dict[f"{normalizer}._var"] = std.square()
    weight = state_dict[first_weight].clone()
    weight[:, idx] *= factor
    state_dict[first_weight] = weight


def adopt_fields(
    state_dict: dict[str, torch.Tensor], normalizer: str, first_weight: str, indices: list[int], scales: list[float]
) -> None:
    """In place: give input fields that were constant in the checkpoint's training a physical-scale normaliser.

    A field the footwork stages never used has a running std of ~0, so with eps = 1e-2 any real value saturates the
    +-5 clip, and the count (~4e8 samples) is far too large for the running statistics to ever catch up.  The std
    of ``indices`` is set to ``scales`` (the mean, the old constant, is kept) and their first-layer columns are
    zeroed.  The old constant input already mapped to 0, and the zeroed columns remove the random initial weights,
    so the network computes exactly the same function until the new inputs are learnt."""
    idx = torch.as_tensor(indices, dtype=torch.long)
    std = state_dict[f"{normalizer}._std"].clone()
    std.view(-1)[idx] = torch.as_tensor(scales, dtype=std.dtype)
    state_dict[f"{normalizer}._std"] = std
    state_dict[f"{normalizer}._var"] = std.square()
    weight = state_dict[first_weight].clone()
    weight[:, idx] = 0.0
    state_dict[first_weight] = weight


def blind_fields(
    state_dict: dict[str, torch.Tensor],
    first_weight: str,
    indices: list[int],
    optimizer_state: dict | None = None,
    normalizer: str | None = None,
    first_bias: str | None = None,
    value: float = 0.0,
    eps: float = NORMALIZER_EPS,
) -> float:
    """In place: make the network ignore the input ``indices`` by zeroing their first-layer columns.

    A policy that was trained while these inputs were *constant* (a ball-free env feeds exactly ``value`` = 0) has
    been using them as a bias: ``(value - mean) / (std + eps)`` is a nonzero constant times nonzero weights.  With
    ``normalizer`` and ``first_bias`` given, that constant contribution is first folded into the bias, so the
    network computes exactly the same function on constant-input data; the running mean of those inputs is then set
    to ``value`` so the normalised input is exactly 0 from now on.

    Returns the mean absolute weight that was removed.  Adam moments of those columns are zeroed too, otherwise the
    stale moments keep moving the zeroed weights even though their gradient is now zero."""
    idx = torch.as_tensor(indices, dtype=torch.long)
    weight = state_dict[first_weight].clone()
    removed = float(weight[:, idx].abs().mean())
    if normalizer is not None and first_bias is not None:
        mean = state_dict[f"{normalizer}._mean"].clone()
        std = state_dict[f"{normalizer}._std"].view(-1)
        const = ((value - mean.view(-1)[idx]) / (std[idx] + eps)).clamp(-5.0, 5.0)
        state_dict[first_bias] = state_dict[first_bias] + weight[:, idx] @ const
        mean.view(-1)[idx] = value
        state_dict[f"{normalizer}._mean"] = mean
    weight[:, idx] = 0.0
    state_dict[first_weight] = weight
    if optimizer_state is not None:
        for entry in optimizer_state.get("state", {}).values():
            for key in ("exp_avg", "exp_avg_sq"):
                moment = entry.get(key)
                if moment is not None and moment.shape == weight.shape:
                    moment[:, idx] = 0.0
    return removed
