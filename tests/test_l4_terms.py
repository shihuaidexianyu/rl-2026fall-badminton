"""L4 球拍目标奖励的势函数边界。"""

import importlib.util
from pathlib import Path

import torch

PATH = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/l4_terms.py"
)
SPEC = importlib.util.spec_from_file_location("l4_terms", PATH)
TERMS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TERMS)


def test_alignment_potential_increases_as_distance_shrinks():
    potential = TERMS.alignment_potential(torch.tensor([0.0, 0.15, 0.6]), sigma=0.3)
    assert potential[0] > potential[1] > potential[2]
    torch.testing.assert_close(potential[0], torch.tensor(1.0))


def test_discounted_potential_delta_compensates_reward_manager_dt():
    previous = torch.tensor([0.2, 0.8])
    current = torch.tensor([0.5, 0.4])
    delta = TERMS.discounted_potential_delta(previous, current, gamma=0.995, dt=0.02)
    torch.testing.assert_close(delta * 0.02, 0.995 * current - previous)
    assert delta[0] > 0
    assert delta[1] < 0
