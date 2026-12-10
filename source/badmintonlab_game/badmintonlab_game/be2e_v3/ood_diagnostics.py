"""Simulator-free diagnostics for state/history distribution shift in V3 policies.

These are diagnostics, not an OOD detector with a calibrated acceptance threshold.  Normal
feature ranges can still hide behavioral covariate shift, and donor disagreement can also
reflect multiple valid badminton actions.
"""

from __future__ import annotations

from typing import Mapping

import torch


def feature_ood_stats(
    features: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    top_k: int = 8,
) -> dict[str, object]:
    """Measure *unclipped* normalized feature excursions over valid sequence steps.

    ``features`` has shape ``[T, D]`` or ``[T, B, D]``; ``mask`` has the leading
    shape and excludes padding/post-contact steps from the summary.
    """
    if features.ndim not in (2, 3) or features.shape[-1] != mean.numel():
        raise ValueError("features must be [T,D] or [T,B,D] and match mean")
    if inv_std.shape != mean.shape:
        raise ValueError("mean and inv_std must have the same shape")
    leading = features.shape[:-1]
    if mask is None:
        mask = torch.ones(leading, dtype=torch.bool, device=features.device)
    mask = mask.to(device=features.device, dtype=torch.bool)
    if mask.shape != leading:
        raise ValueError("mask must match the leading feature dimensions")
    finite = torch.isfinite(features).all(dim=-1)
    valid = mask & finite
    if not valid.any():
        return {
            "steps": 0,
            "nonfinite_steps": int((mask & ~finite).sum().item()),
            "rms_z": 0.0,
            "max_abs_z": 0.0,
            "fraction_z_gt3": 0.0,
            "fraction_z_gt5": 0.0,
            "step_rms_mean": 0.0,
            "step_rms_max": 0.0,
            "top_dimensions": [],
        }

    mean = mean.to(device=features.device, dtype=features.dtype)
    inv_std = inv_std.to(device=features.device, dtype=features.dtype)
    z = (features - mean) * inv_std
    z_valid = z[valid]
    abs_z = z_valid.abs()
    step_rms = z.square().mean(dim=-1).sqrt()[valid]
    dimension_rms = z_valid.square().mean(dim=0).sqrt()
    dimension_max = abs_z.max(dim=0).values
    ranking = dimension_rms.argsort(descending=True)[: max(0, min(int(top_k), mean.numel()))]
    top_dimensions = [
        {
            "index": int(index.item()),
            "rms_z": float(dimension_rms[index].item()),
            "max_abs_z": float(dimension_max[index].item()),
        }
        for index in ranking
    ]
    return {
        "steps": int(valid.sum().item()),
        "nonfinite_steps": int((mask & ~finite).sum().item()),
        "rms_z": float(z_valid.square().mean().sqrt().item()),
        "max_abs_z": float(abs_z.max().item()),
        "fraction_z_gt3": float((abs_z > 3.0).float().mean().item()),
        "fraction_z_gt5": float((abs_z > 5.0).float().mean().item()),
        "step_rms_mean": float(step_rms.mean().item()),
        "step_rms_max": float(step_rms.max().item()),
        "top_dimensions": top_dimensions,
    }


def donor_action_disagreement(
    actions: Mapping[str, torch.Tensor],
    *,
    mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Pairwise RMS action disagreement on identical states, without calling it an error."""
    if len(actions) < 2:
        return {"pairs": 0, "rms_mean": 0.0, "rms_max": 0.0}
    names = sorted(actions)
    reference = actions[names[0]]
    if reference.ndim != 2:
        raise ValueError("Each donor action tensor must be [T,A]")
    if mask is None:
        mask = torch.ones(reference.shape[0], dtype=torch.bool, device=reference.device)
    mask = mask.to(device=reference.device, dtype=torch.bool)
    values = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            a = actions[names[left]].to(device=reference.device, dtype=reference.dtype)
            b = actions[names[right]].to(device=reference.device, dtype=reference.dtype)
            if a.shape != reference.shape or b.shape != reference.shape:
                raise ValueError("All donor action tensors must have identical [T,A] shapes")
            if not torch.isfinite(a[mask]).all() or not torch.isfinite(b[mask]).all():
                raise ValueError("Donor actions must be finite on selected steps")
            if mask.any():
                values.append((a[mask] - b[mask]).square().mean(dim=-1).sqrt())
    if not values:
        return {"pairs": int(len(names) * (len(names) - 1) // 2), "rms_mean": 0.0, "rms_max": 0.0}
    per_step_pair_rms = torch.stack(values)
    return {
        "pairs": int(len(values)),
        "rms_mean": float(per_step_pair_rms.mean().item()),
        "rms_max": float(per_step_pair_rms.max().item()),
    }


@torch.no_grad()
def hidden_initialization_sensitivity(
    actor: torch.nn.Module,
    features: torch.Tensor,
    resets: torch.Tensor,
    h_first: torch.Tensor,
    h_second: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Measure how much two recurrent histories change actions on identical observations."""
    if features.ndim != 3 or resets.shape != features.shape[:2]:
        raise ValueError("features must be [T,B,D] and resets [T,B]")
    if mask is None:
        mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
    mask = mask.to(device=features.device, dtype=torch.bool)
    first, _, _, _ = actor.forward_sequence(features, h_first, resets, return_aux=False)
    second, _, _, _ = actor.forward_sequence(features, h_second, resets, return_aux=False)
    if not mask.any():
        return {"steps": 0, "action_rms": 0.0, "action_max": 0.0}
    delta = (first - second).abs()[mask]
    return {
        "steps": int(mask.sum().item()),
        "action_rms": float(delta.square().mean().sqrt().item()),
        "action_max": float(delta.max().item()),
    }
