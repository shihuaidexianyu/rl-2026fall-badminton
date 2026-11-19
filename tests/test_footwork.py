"""M2 footwork racket-ground failure rule (skill.footwork), pure torch."""

import torch
from badmintonlab_game.skill import footwork as F

T, Fa = True, False


def b(*v):
    return torch.tensor(v, dtype=torch.bool)


def test_racket_contact_fails_footwork_command_once():
    # envs: footwork+contact, footwork no contact, serve/receive + contact, footwork contact while falling
    racket = b(T, Fa, T, T)
    footwork = b(T, T, Fa, T)
    fallen = b(Fa, Fa, Fa, T)
    failed = b(Fa, Fa, Fa, Fa)
    event, failed = F.racket_failure(racket, footwork, fallen, failed)
    assert event.tolist() == [T, Fa, Fa, Fa]
    assert failed.tolist() == [T, Fa, Fa, Fa]  # strike tasks exempt; a fall is its own outcome
    # contact continues: no second event for the same command, the command stays failed
    event, failed = F.racket_failure(b(T, Fa, T, T), footwork, b(Fa, Fa, Fa, Fa), failed)
    assert event.tolist() == [Fa, Fa, Fa, T]
    # lifting the racket does not clear the failure (only a new command does)
    event, failed = F.racket_failure(b(Fa, Fa, Fa, Fa), footwork, fallen, failed)
    assert not event.any() and failed.tolist() == [T, Fa, Fa, T]


def _gate_inputs():
    # envs: qualified live command, live not yet qualified, between commands, velocity-like, serve
    velocity_like = b(Fa, Fa, Fa, T, Fa)
    scored = b(Fa, Fa, T, Fa, Fa)
    max_speed = torch.tensor([0.7, 0.2, 0.0, 0.8, 0.0])
    qualify = torch.tensor([0.55, 0.55, 0.0, 0.0, 0.0])
    foot = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    return velocity_like, scored, max_speed, qualify, foot


def test_goto_gate_without_contact_matches_original_rule():
    velocity_like, scored, max_speed, qualify, foot = _gate_inputs()
    original = ((~velocity_like & ~scored & (max_speed >= qualify)).float() + (~velocity_like & scored).float()) * foot
    assert torch.equal(F.goto_gate(velocity_like, scored, max_speed, qualify, foot), original)
    no_fail = torch.zeros(5, dtype=torch.bool)
    assert torch.equal(F.goto_gate(velocity_like, scored, max_speed, qualify, foot, no_fail), original)
    assert original.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]


def test_goto_gate_closed_for_failed_command():
    velocity_like, scored, max_speed, qualify, foot = _gate_inputs()
    failed = b(T, T, T, T, T)
    assert F.goto_gate(velocity_like, scored, max_speed, qualify, foot, failed).abs().sum() == 0
    # goto_pos / stop_* are weight * gate * kernel: zero gate masks them all
    kernel = torch.rand(5) + 0.5
    assert (2.5 * F.goto_gate(velocity_like, scored, max_speed, qualify, foot, failed) * kernel).abs().sum() == 0


def _arrive_inputs():
    # envs: ready to pay, already paid, hold too short, not qualified, fallen
    moving = b(T, T, T, T, T)
    paid = b(Fa, T, Fa, Fa, Fa)
    hold = torch.tensor([0.5, 0.6, 0.3, 0.5, 0.5])
    max_speed = torch.tensor([0.6, 0.6, 0.6, 0.1, 0.6])
    qualify = torch.full((5,), 0.55)
    fallen = b(Fa, Fa, Fa, Fa, T)
    return moving, paid, hold, 0.5, max_speed, qualify, fallen


def test_arrive_event_without_contact_matches_original_rule():
    args = _arrive_inputs()
    moving, paid, hold, hold_s, max_speed, qualify, fallen = args
    original = moving & ~paid & (hold >= hold_s - 1e-6) & (max_speed >= qualify) & ~fallen
    assert torch.equal(F.arrive_event(*args), original)
    assert torch.equal(F.arrive_event(*args, failed=torch.zeros(5, dtype=torch.bool)), original)
    assert original.tolist() == [T, Fa, Fa, Fa, Fa]


def test_arrive_event_masked_for_failed_command():
    assert not F.arrive_event(*_arrive_inputs(), failed=torch.ones(5, dtype=torch.bool)).any()


def test_stand_still_mask_only_covers_explicit_standing():
    # zero velocity, moving velocity, goto hold, active goto, cruise, strike, no foot, non-foot, failed
    footwork = b(T, T, T, T, T, Fa, T, T, T)
    zero = b(T, Fa, Fa, Fa, Fa, T, T, T, T)
    velocity_like = b(T, T, Fa, Fa, T, Fa, T, T, T)
    scored = b(Fa, Fa, T, Fa, T, T, Fa, Fa, Fa)
    foot = b(T, T, T, T, T, T, Fa, T, T)
    non_foot = b(Fa, Fa, Fa, Fa, Fa, Fa, Fa, T, Fa)
    failed = b(Fa, Fa, Fa, Fa, Fa, Fa, Fa, Fa, T)
    mask = F.stand_still_mask(footwork, zero, velocity_like, scored, foot, non_foot, failed)
    assert mask.tolist() == [T, Fa, T, Fa, Fa, Fa, Fa, Fa, Fa]


def test_stand_still_mask_without_racket_rule_keeps_support_condition():
    args = (b(T, T), b(T, T), b(T, T), b(Fa, Fa), b(T, T), b(Fa, T))
    assert F.stand_still_mask(*args).tolist() == [T, Fa]
    # failed=None is the A/B switch off; otherwise a failed command cannot earn the stillness reward
    assert F.stand_still_mask(*args, failed=b(T, Fa)).tolist() == [Fa, Fa]
