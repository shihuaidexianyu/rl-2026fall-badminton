"""来球积分与连续命令的物理和课程语义。"""

import importlib.util
from pathlib import Path

import torch

PATH = Path(__file__).resolve().parents[1] / "code/lessons.py"
SPEC = importlib.util.spec_from_file_location("pipeline_lessons", PATH)
LESSONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LESSONS)


def test_varied_incoming_reaches_the_requested_strike_with_matching_velocity():
    velocities = torch.tensor([[0., 0., 0.], [-6., 2., 1.], [-12., -3., -1.]])
    displacement, incoming = LESSONS.incoming_flight(velocities)
    strike = torch.tensor([[-3., 0., 1.], [-4., 1., 1.4], [-1.8, -.5, .8]])
    position = strike - displacement
    simulated = velocities.clone()
    for _ in range(230):
        acceleration = -0.00110 / 0.00519 * simulated.norm(dim=-1, keepdim=True) * simulated
        acceleration[:, 2] -= 9.81
        simulated += acceleration * .001
        position += simulated * .001
    torch.testing.assert_close(position, strike, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(simulated, incoming)


def test_continuous_lesson_requires_three_actual_hit_commands():
    assert LESSONS.LESSONS[15].commands >= 3
    assert LESSONS.LESSONS[15].hit_fraction == 1.
    table = LESSONS.lesson_table("cpu")
    assert table.commands[15] == 3
