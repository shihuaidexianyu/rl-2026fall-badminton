"""Stage 3 iteration numbering and pre-rollout runtime schedule restoration."""

from __future__ import annotations

from typing import Any

from .stage3_returns import RETURN_CLOCK_VERSION


class Stage3UpdateClock:
    """Track the update index independently of RSL-RL's externally updated iteration field.

    ``OnPolicyRunner.learn`` sets ``current_learning_iteration = it`` only *after* ``alg.update()``
    returns. A hooked update must therefore use this clock rather than reading that stale field.
    Initialize with the first rollout/update index (0 for fresh training, N+1 after ``model_N``).
    """

    def __init__(self, first_update_iteration: int) -> None:
        self.next_update_iteration = int(first_update_iteration)
        if self.next_update_iteration < 0:
            raise ValueError(f"Invalid first Stage 3 update iteration: {first_update_iteration}")

    def complete_update(self) -> int:
        """Return the just-completed update index and advance the following rollout by one."""
        completed = self.next_update_iteration
        self.next_update_iteration += 1
        return completed


def scheduled_macro_steps(
    iteration: int, *, jitter_start_iter: int, fine50hz_start_iter: int, base_macro_steps: int
) -> tuple[int, int]:
    """Return the macro-step range for a 0-based update index; 50 Hz takes precedence at boundaries."""
    if fine50hz_start_iter > 0 and iteration >= fine50hz_start_iter:
        return 1, 1
    if jitter_start_iter > 0 and iteration >= jitter_start_iter:
        return 1, max(1, int(base_macro_steps))
    base = max(1, int(base_macro_steps))
    return base, base


def capture_training_state(vec_env: Any, completed_iteration: int) -> dict[str, int]:
    """Capture runtime state for the rollout immediately following a completed model update."""
    return {
        "completed_iteration": int(completed_iteration),
        "return_clock_version": RETURN_CLOCK_VERSION,
        "macro_steps_min": int(vec_env.macro_steps_min),
        "macro_steps_max": int(vec_env.macro_steps_max),
    }


def prepare_first_rollout(
    vec_env: Any,
    *,
    next_iteration: int,
    training_state: dict[str, Any] | None,
    jitter_start_iter: int,
    fine50hz_start_iter: int,
    base_macro_steps: int,
) -> tuple[int, int]:
    """Restore shaping's iteration and macro-step range *before* the first post-resume action.

    Legacy checkpoints have no runtime payload, so their schedule is deterministically reconstructed
    from ``model_N + 1``. New checkpoints verify their saved runtime belongs to exactly model N.

    Also rebuilds the wrapper's cached observation. ``OnPolicyRunner.__init__`` reads it once, before the
    pool is restored; restoring the pool re-assigns every court's ``learner_side``, and
    ``runner.learn()`` hands that cached tensor to the first action. Without the refresh, courts whose side
    changed would act on the other player's observation for one macro-step.
    """
    next_iteration = int(next_iteration)
    if next_iteration < 0:
        raise ValueError(f"Invalid next Stage 3 iteration: {next_iteration}")
    if training_state is None:
        macro_range = scheduled_macro_steps(
            next_iteration,
            jitter_start_iter=jitter_start_iter,
            fine50hz_start_iter=fine50hz_start_iter,
            base_macro_steps=base_macro_steps,
        )
    else:
        completed = int(training_state.get("completed_iteration", -1))
        if completed != next_iteration - 1:
            raise ValueError(
                f"Stage 3 runtime state is for completed iteration {completed}, expected {next_iteration - 1}"
            )
        macro_range = (int(training_state["macro_steps_min"]), int(training_state["macro_steps_max"]))
    return_clock = (training_state or {}).get("return_clock_version")
    if return_clock is not None and return_clock != RETURN_CLOCK_VERSION:
        raise ValueError(f"Unsupported Stage 3 return clock version: {return_clock}")
    if next_iteration > 0 and return_clock is None:
        print("[Stage3] Resuming legacy weights with discount and GAE calibrated in physical time.", flush=True)
    vec_env.current_iteration = next_iteration
    vec_env.set_macro_steps_range(*macro_range)
    vec_env._refresh_hl_obs()
    return int(vec_env.macro_steps_min), int(vec_env.macro_steps_max)
