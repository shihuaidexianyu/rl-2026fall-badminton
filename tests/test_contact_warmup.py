import ast
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_function(filename, name):
    tree = ast.parse((ROOT / "code" / filename).read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


approach_reward = load_function("rewards.py", "contact_approach_reward")
completed_single_contact = load_function("rewards.py", "completed_single_contact")
settlement_reward = load_function("rewards.py", "command_settlement_reward")


def test_approaching_from_far_away_has_a_clear_positive_signal():
    reward = approach_reward(torch.tensor([0.7, 0.5, 0.3]), torch.tensor([0.8, 0.6, 0.4]), 0.02)

    assert torch.all(reward > 0.4)


def test_retreat_is_penalized_and_stationary_proximity_is_bounded():
    retreat = approach_reward(torch.tensor([0.6]), torch.tensor([0.4]), 0.02)
    stationary = approach_reward(torch.tensor([0.0, 0.4, 0.8]), torch.tensor([0.0, 0.4, 0.8]), 0.02)

    assert retreat.item() < 0
    torch.testing.assert_close(stationary, torch.tensor([0.04, 0.02, 0.008]))


def test_distance_progress_does_not_pay_extra_for_back_and_forth_motion():
    distances = torch.tensor([0.6, 0.4, 0.6, 0.4])
    previous = torch.tensor([0.8, 0.6, 0.4, 0.6])

    reward = approach_reward(distances, previous, 0.0).sum()

    torch.testing.assert_close(reward, torch.tensor(4 * (0.8 - 0.4)))


def test_strict_hit_requires_the_single_contact_to_have_ended():
    hit_seen = torch.tensor([True, True, True, False])
    count = torch.tensor([1, 1, 2, 0])
    contact_open = torch.tensor([True, False, False, False])

    actual = completed_single_contact(hit_seen, count, contact_open)

    torch.testing.assert_close(actual, torch.tensor([False, True, False, False]))


def test_recovery_settlement_has_no_unavoidable_failure_penalty():
    scored = torch.tensor([True, True, True, False])
    command_ok = torch.tensor([False, True, False, False])
    recovery = torch.tensor([True, False, False, True])

    actual = settlement_reward(command_ok, scored, recovery)

    torch.testing.assert_close(actual, torch.tensor([0, 8, -4, 0]))


def test_contact_warmup_retries_after_a_short_fixed_pause():
    duration = load_function("env.py", "_hold_duration")
    env = SimpleNamespace(cfg=SimpleNamespace(contact_warmup=True, contact_warmup_level=0.0), device="cpu")

    torch.testing.assert_close(duration(env, torch.arange(3)), torch.full((3,), 0.4))
