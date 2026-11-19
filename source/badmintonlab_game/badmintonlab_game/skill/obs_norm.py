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
