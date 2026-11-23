"""Training-time actuator delay bounds shared by the Stage 1/2 environment configs.

The official evaluator drives the T1 with a 10-40 ms command delay. Training must keep the same
lower bound: a policy trained with a 0 ms option can learn to rely on zero-latency feedback that
the evaluator never provides.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, delay_steps


def apply_delay_bounds(
    actuators: Mapping[str, Any],
    physics_dt: float,
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S,
) -> tuple[int, int]:
    """Set every actuator's delay range to ``delay_s`` expressed in physics steps.

    Returns ``(min_steps, max_steps)`` so callers can log the applied bounds.
    """
    min_steps, max_steps = delay_steps(physics_dt, delay_s)
    for actuator in actuators.values():
        actuator.min_delay = min_steps
        actuator.max_delay = max_steps
    return min_steps, max_steps
