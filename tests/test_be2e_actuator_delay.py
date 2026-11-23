"""Pure-Python tests for the shared training-time actuator delay bounds."""

from __future__ import annotations

from badmintonlab_game.be2e.actuator_delay import apply_delay_bounds
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S


class _Actuator:
    def __init__(self) -> None:
        self.min_delay = -1
        self.max_delay = -1


def test_applies_both_official_bounds_at_official_and_fast_physics_steps():
    actuators = {"hip": _Actuator(), "knee": _Actuator()}

    assert apply_delay_bounds(actuators, 0.001) == (10, 40)
    assert [(a.min_delay, a.max_delay) for a in actuators.values()] == [(10, 40), (10, 40)]

    assert apply_delay_bounds(actuators, 0.002) == (5, 20)
    assert all((a.min_delay, a.max_delay) == (5, 20) for a in actuators.values())

    assert apply_delay_bounds(actuators, 0.005) == (2, 8)
    assert all((a.min_delay, a.max_delay) == (2, 8) for a in actuators.values())


def test_custom_delay_window_is_respected():
    actuators = {"hip": _Actuator()}

    assert apply_delay_bounds(actuators, 0.001, (0.0, 0.030)) == (0, 30)
    assert (actuators["hip"].min_delay, actuators["hip"].max_delay) == (0, 30)


def test_official_delay_window_is_ten_to_forty_ms():
    assert ACTUATOR_DELAY_S == (0.010, 0.040)
