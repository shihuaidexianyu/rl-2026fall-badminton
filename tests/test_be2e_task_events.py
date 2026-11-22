"""Regression tests for low-level task-event timing semantics."""

from __future__ import annotations

import torch
from badmintonlab_game.be2e.task_events import early_arrival_event


def test_early_arrival_requires_stable_hold_before_deadline():
    moving = torch.ones(6, dtype=torch.bool)
    paid = torch.tensor([False, False, False, True, False, False])
    before = torch.tensor([True, True, False, True, True, True])
    fallen = torch.tensor([False, False, False, False, True, False])
    racket_failed = torch.tensor([False, False, False, False, False, True])
    arrived = early_arrival_event(
        moving=moving,
        arrive_paid=paid,
        before_deadline=before,
        stable_time=torch.full((6,), 0.20),
        required_hold_s=0.20,
        fallen=fallen,
        command_racket_failed=racket_failed,
    )
    assert arrived.tolist() == [True, True, False, False, False, False]

    # A late first hold is not early: at t=0.96 the hold is incomplete, and by t=1.02 the deadline
    # has passed. This trajectory must never emit the former late-arrival bonus event.
    stable_time = torch.zeros(1)
    arrive_paid = torch.zeros(1, dtype=torch.bool)
    events = []
    for clock in (0.96, 1.02, 1.06):
        stable_time += 0.04
        before = torch.tensor([clock <= 1.00 + 1e-9])
        arrived = early_arrival_event(
            moving=torch.tensor([True]),
            arrive_paid=arrive_paid,
            before_deadline=before,
            stable_time=stable_time,
            required_hold_s=0.08,
            fallen=torch.tensor([False]),
            command_racket_failed=torch.tensor([False]),
        )
        events.append(bool(arrived[0]))
        arrive_paid |= arrived
    assert events == [False, False, False]


def test_early_arrival_hold_must_be_contiguous_and_predeadline():
    stable_time = torch.zeros(1)
    arrive_paid = torch.zeros(1, dtype=torch.bool)
    events = []
    # Stable at 0.92 and 0.96, unstable at 1.00, then stable again after the deadline.
    for clock, stable in ((0.92, True), (0.96, True), (1.00, False), (1.04, True), (1.08, True)):
        stable_time = stable_time + 0.04 if stable else torch.zeros_like(stable_time)
        arrived = early_arrival_event(
            moving=torch.tensor([True]),
            arrive_paid=arrive_paid,
            before_deadline=torch.tensor([clock <= 1.00 + 1e-9]),
            stable_time=stable_time,
            required_hold_s=0.08,
            fallen=torch.tensor([False]),
            command_racket_failed=torch.tensor([False]),
        )
        events.append(bool(arrived[0]))
        arrive_paid |= arrived
    assert events == [False, True, False, False, False]
