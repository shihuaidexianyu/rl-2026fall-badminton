"""Pure-torch diagnostics for fixed locomotion and striking evaluations.

These summaries are deliberately separate from acceptance gates: they expose their denominators and
return ``None`` for an unobserved quantity instead of silently converting missing measurements to zero.
"""

from __future__ import annotations

import torch


def _mean(values: torch.Tensor) -> float | None:
    return float(values.mean()) if values.numel() else None


def summarize_sprint_brake(samples: torch.Tensor, *, stop_speed: float) -> dict[str, int | float | None]:
    """Summarize per-command ``[peak_speed, deadline_speed]`` samples.

    Every command contributes one peak-speed sample. Deadline metrics use only commands that actually
    reached their deadline, matching the existing S1b deadline-stability denominator. ``stopped`` is a
    translational-speed diagnostic, not a replacement for S1b's full position/velocity/hold stability test.
    """
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"Expected [commands, 2] peak/deadline speed samples, got {tuple(samples.shape)}")
    peak = samples[:, 0]
    finite_peak = peak[torch.isfinite(peak)]
    deadline_mask = torch.isfinite(samples[:, 1])
    deadline = samples[deadline_mask, 1]
    stopped = deadline <= float(stop_speed) + 1e-6
    return {
        "commands": int(samples.shape[0]),
        "peak_speed_samples": int(finite_peak.numel()),
        "mean_peak_speed_mps": _mean(finite_peak),
        "deadline_observed": int(deadline.numel()),
        "mean_deadline_speed_mps": _mean(deadline),
        "stopped_at_deadline": int(stopped.sum()),
        "stopped_at_deadline_rate": float(stopped.float().mean()) if deadline.numel() else None,
        "mean_peak_to_deadline_reduction_mps": _mean(samples[deadline_mask, 0] - deadline),
    }
