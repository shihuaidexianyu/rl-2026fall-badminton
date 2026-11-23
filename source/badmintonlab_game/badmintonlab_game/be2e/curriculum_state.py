"""Pure-torch persistence contract for the global auto-curriculum state.

``PerEnvSkillLadder`` persists its per-env mastery through ``skill_ladder_state``. Everything the stage,
expansion, distance and Loco curricula learn *outside* that ladder — promotion flags, anneal progress,
EMA statistics and per-env distance levels — is plain Python scalar or per-env tensor state. Without it
``--resume`` silently restarts the curriculum from its configured initial stage and throws away the
promotion history the run already earned, so it travels in the same checkpoint payload.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

CURRICULUM_STATE_VERSION = 1

#: Scalar attributes owned by the Loco curriculum (:class:`T1Be2eEnv`).
LOCO_CURRICULUM_SCALARS: dict[str, type] = {
    "curriculum_level": int,
    "ema_track": float,
    "ema_ready": float,
    "ema_fall": float,
    "level_episodes": int,
}

#: Scalar attributes owned by the Stage 2 hit curriculum (:class:`T1Be2eHitEnv`).
HIT_CURRICULUM_SCALARS: dict[str, type] = {
    "bridge_scale": float,
    "bridge_anneal_step": int,
    "cur_receive_dist": float,
    "cur_stage_shots": int,
    "cur_expand_shots": int,
    "ema_return": float,
    "ema_serve": float,
    "ema_serve_high": float,
    "ema_hit_fall": float,
}

#: Monotone counters that must never come back negative.
_COUNT_KEYS = ("bridge_anneal_step", "cur_stage_shots", "cur_expand_shots", "level_episodes")


def snapshot(
    owner: object,
    scalar_keys: Mapping[str, type],
    *,
    stage_attrs: bool = False,
) -> dict[str, object]:
    """Capture curriculum attributes from an env as a plain, CPU-only payload.

    ``stage_attrs`` additionally stores the 2A→2B promotion flag and the per-env distance levels.
    """
    state: dict[str, object] = {"version": CURRICULUM_STATE_VERSION}
    for key, kind in scalar_keys.items():
        state[key] = kind(getattr(owner, key))
    if stage_attrs:
        state["in_2b_plus"] = bool(owner.in_2b_plus)  # type: ignore[attr-defined]
        state["env_dist_level"] = owner.env_dist_level.detach().to("cpu").clone()  # type: ignore[attr-defined]
    return state


def restore(
    state: Mapping[str, object],
    *,
    scalar_keys: Mapping[str, type],
    num_envs: int,
    allow_resize: bool = False,
    init_dist_level: int = 0,
    max_level: int | None = None,
    max_dist_level: int | None = None,
    stage_attrs: bool = False,
) -> dict[str, object]:
    """Validate a payload and return assignable attribute values.

    A payload from another code version is rejected rather than guessed at. Opposite of :func:`snapshot`,
    ``stage_attrs`` also asks for the 2A→2B promotion flag and the per-env distance levels. When
    ``allow_resize`` is set, those levels are truncated or padded with ``init_dist_level`` so a different
    ``--num_envs`` can resume explicitly instead of silently dropping the state.
    """
    version = state.get("version")
    if version != CURRICULUM_STATE_VERSION:
        raise ValueError(f"Unsupported curriculum state version {version!r} (expected {CURRICULUM_STATE_VERSION})")
    values: dict[str, object] = {}
    for key, kind in scalar_keys.items():
        if key not in state:
            raise ValueError(f"Curriculum state is missing {key!r}")
        value = kind(state[key])
        if kind is float:
            if not math.isfinite(value):
                raise ValueError(f"Curriculum state {key!r} is not finite: {value!r}")
            if key == "bridge_scale":
                value = min(1.0, max(0.0, value))
        elif key in _COUNT_KEYS:
            value = max(0, value)
        values[key] = value
    if max_level is not None and "curriculum_level" in values:
        values["curriculum_level"] = min(values["curriculum_level"], int(max_level))
    if not stage_attrs:
        return values
    if "in_2b_plus" in state:
        values["in_2b_plus"] = bool(state["in_2b_plus"])
    levels = state.get("env_dist_level")
    if levels is not None:
        levels = torch.as_tensor(levels, dtype=torch.long).flatten()
        if levels.numel() != num_envs:
            if not allow_resize:
                raise ValueError(
                    f"Curriculum state has {levels.numel()} per-env distance levels but the env has {num_envs}; "
                    "pass --reset_curriculum_on_resize to pad or truncate explicitly"
                )
            pad = num_envs - levels.numel()
            if pad > 0:
                levels = torch.cat((levels, torch.full((pad,), int(init_dist_level), dtype=torch.long)))
            else:
                levels = levels[:num_envs]
        levels = levels.clamp_min(0)
        if max_dist_level is not None:
            levels = levels.clamp_max(int(max_dist_level))
        values["env_dist_level"] = levels
    return values
