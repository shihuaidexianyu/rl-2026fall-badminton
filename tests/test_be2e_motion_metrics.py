"""Fixed motion-diagnostic summaries and their explicit denominators."""

import math

import pytest
import torch
from badmintonlab_game.be2e.motion_metrics import summarize_sprint_brake


def test_sprint_brake_uses_only_commands_that_reached_the_deadline():
    result = summarize_sprint_brake(
        torch.tensor(
            [
                [1.8, 0.05],
                [2.1, 0.40],
                [1.2, math.nan],  # unfinished command: peak counts, deadline does not
            ]
        ),
        stop_speed=0.12,
    )
    assert result == {
        "commands": 3,
        "peak_speed_samples": 3,
        "mean_peak_speed_mps": pytest.approx(1.7),
        "deadline_observed": 2,
        "mean_deadline_speed_mps": pytest.approx(0.225),
        "stopped_at_deadline": 1,
        "stopped_at_deadline_rate": pytest.approx(0.5),
        "mean_peak_to_deadline_reduction_mps": pytest.approx(1.725),
    }


def test_sprint_brake_does_not_turn_missing_deadlines_into_stops():
    result = summarize_sprint_brake(torch.tensor([[1.5, math.nan]]), stop_speed=0.12)
    assert result["commands"] == 1
    assert result["mean_peak_speed_mps"] == pytest.approx(1.5)
    assert result["deadline_observed"] == 0
    assert result["mean_deadline_speed_mps"] is None
    assert result["stopped_at_deadline_rate"] is None
    assert result["mean_peak_to_deadline_reduction_mps"] is None


def test_sprint_brake_rejects_ambiguous_columns():
    with pytest.raises(ValueError, match="commands, 2"):
        summarize_sprint_brake(torch.zeros(3), stop_speed=0.12)
