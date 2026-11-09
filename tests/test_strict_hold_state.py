"""站稳训练状态机的基本边界。"""

import importlib.util
from pathlib import Path

import torch

STATE_FILE = (Path(__file__).resolve().parents[1] /
              "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/strict_hold_state.py")
SPEC = importlib.util.spec_from_file_location("strict_hold_state", STATE_FILE)
STATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STATE)


def make_state(window=300):
    state = STATE.StrictHoldState(1, "cpu")
    state.reset(torch.tensor([0]), torch.tensor([25]), torch.tensor([window]))
    return state


def advance(state, stable=True, fell=False, drift=0., **kwargs):
    return state.advance(torch.tensor([stable]), torch.tensor([.8]), torch.tensor([1.]),
                         torch.tensor([fell]), torch.tensor([drift]), **kwargs)


def test_confirmation_wait_and_complete_window():
    state = make_state()
    for _ in range(50):
        advance(state)
    assert state.phase.item() == STATE.WAIT
    for _ in range(25):
        advance(state)
    assert state.phase.item() == STATE.HOLD
    for _ in range(300):
        _, complete = advance(state)
    assert complete.item()
    assert state.success.item()


def test_eleven_bad_hold_steps_fail_and_fall_terminates():
    state = make_state()
    for _ in range(75):
        advance(state)
    for _ in range(11):
        advance(state, stable=False)
    assert state.phase.item() == STATE.FAIL

    state.reset(torch.tensor([0]), torch.tensor([25]), torch.tensor([300]))
    advance(state, stable=False, fell=True)
    assert state.phase.item() == STATE.FAIL


def test_disabled_replay_lesson_does_not_advance():
    state = make_state()
    advance(state, stable=False, fell=True, enabled=torch.tensor([False]))
    assert state.phase.item() == STATE.PRE
    assert state.tick.item() == 0
