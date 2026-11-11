"""Causal command delivery, reset isolation and out-of-order packet boundaries."""

import importlib.util
import math
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location("pipeline_command_test", Path(__file__).resolve().parents[1] / "code/commands.py")
COMMANDS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMANDS)


def test_stale_packets_cannot_replace_current_task_or_go_back_in_time():
    frontend = COMMANDS.CommandFrontend(2, "cpu")
    ids = torch.tensor([0, 1])
    packet = torch.ones(2, 10)
    frontend.receive(ids, packet, torch.tensor([2, 3]), torch.tensor([5., 6.]))
    accepted = frontend.receive(ids, packet*9, torch.tensor([1, 3]), torch.tensor([100., 5.]))
    assert not accepted.any()
    torch.testing.assert_close(frontend.value, packet)
    torch.testing.assert_close(frontend.packet_time, torch.tensor([5., 6.]))


def test_first_packet_initializes_immediately_but_updates_filter_without_future_leakage():
    frontend = COMMANDS.CommandFrontend(1, "cpu", tau=.06)
    ids = torch.tensor([0])
    frontend.advance(.02)
    torch.testing.assert_close(frontend.value, torch.zeros(1, 10))
    frontend.receive(ids, torch.ones(1, 10), torch.tensor([1]), torch.tensor([0.]))
    torch.testing.assert_close(frontend.value, torch.ones(1, 10))
    update = torch.full((1, 10), 3.)
    update[:, 9] = 0
    frontend.receive(ids, update, torch.tensor([1]), torch.tensor([.02]))
    torch.testing.assert_close(frontend.value[:, :9], torch.ones(1, 9))
    assert frontend.value[0, 9] == 0
    frontend.advance(.02)
    torch.testing.assert_close(frontend.value[:, :9], torch.full((1, 9), 1+2*(1-math.exp(-1/3))))
    frontend.receive(ids, update, torch.tensor([2]), torch.tensor([.04]))
    torch.testing.assert_close(frontend.value, update)


def test_partial_reset_clears_only_that_environment_and_accepts_its_new_timeline():
    frontend = COMMANDS.CommandFrontend(3, "cpu")
    ids = torch.arange(3)
    frontend.receive(ids, torch.ones(3, 10), torch.full((3,), 5), torch.full((3,), 10.))
    frontend.reset(torch.tensor([1]))
    assert frontend.task_id.tolist() == [5, -1, 5]
    assert frontend.packet_time[1].isneginf()
    torch.testing.assert_close(frontend.value[1], torch.zeros(10))
    accepted = frontend.receive(torch.tensor([1]), torch.full((1, 10), 2.), torch.tensor([0]), torch.tensor([0.]))
    assert accepted.all()
    torch.testing.assert_close(frontend.value[[0, 2]], torch.ones(2, 10))
    torch.testing.assert_close(frontend.value[1], torch.full((10,), 2.))


def test_episode_reset_monotonic_uid_rejects_packet_from_previous_episode():
    frontend = COMMANDS.CommandFrontend(1, "cpu")
    ids = torch.tensor([0])
    frontend.receive(ids, torch.ones(1, 10), torch.tensor([42]), torch.tensor([5.]))
    frontend.reset(ids)
    accepted = frontend.receive(ids, torch.full((1, 10), 9.), torch.tensor([43]), torch.tensor([.1]))
    assert accepted.all()
    accepted = frontend.receive(ids, torch.full((1, 10), 2.), torch.tensor([42]), torch.tensor([100.]))
    assert not accepted.any()
    torch.testing.assert_close(frontend.value, torch.full((1, 10), 9.))
