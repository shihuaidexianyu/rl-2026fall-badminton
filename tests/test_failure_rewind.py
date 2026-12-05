"""Simulator-free tests for V3 failure rewind and counterfactual branch accounting."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from badmintonlab_game.be2e.fast_delay_buffer import FastDelayBuffer
from badmintonlab_game.be2e_v3.failure_rewind import (
    CourtStateSnapshot,
    FailureRewindRing,
    RewindRecord,
    attribute_own_failures,
    capture_court_state,
    compute_gae,
    masked_whiten,
    restore_court_state,
    select_rewind_cases,
)


def _fake_delay() -> FastDelayBuffer:
    delay = FastDelayBuffer(history_length=3, batch_size=2, device="cpu")
    delay.set_time_lag(torch.tensor([1, 2]))
    for i in range(5):
        delay.compute(torch.full((2, 3), float(i)))
    return delay


def _fake_asset(root_value: float) -> SimpleNamespace:
    data = SimpleNamespace(
        root_state_w=torch.full((2, 13), root_value),
        joint_pos=torch.full((2, 3), root_value + 1.0),
        joint_vel=torch.full((2, 3), root_value + 2.0),
        joint_pos_target=torch.full((2, 3), root_value + 3.0),
        joint_vel_target=torch.full((2, 3), root_value + 4.0),
        joint_effort_target=torch.full((2, 3), root_value + 5.0),
    )
    asset = SimpleNamespace(data=data, actuators={"legs": SimpleNamespace(positions_delay_buffer=_fake_delay())})
    asset.write_root_state_to_sim = lambda x: data.root_state_w.copy_(x)
    asset.write_joint_state_to_sim = lambda q, v: (data.joint_pos.copy_(q), data.joint_vel.copy_(v))
    asset.set_joint_position_target = lambda x: data.joint_pos_target.copy_(x)
    asset.set_joint_velocity_target = lambda x: data.joint_vel_target.copy_(x)
    asset.set_joint_effort_target = lambda x: data.joint_effort_target.copy_(x)
    return asset


def _forbidden_scene_write() -> None:
    raise AssertionError("restore must not consume explicit actuator delays through scene.write_data_to_sim")


def _fake_base() -> SimpleNamespace:
    robots = (_fake_asset(1.0), _fake_asset(10.0))
    shuttle = _fake_asset(20.0)
    shuttle.actuators = {}
    sensor_data = SimpleNamespace(
        net_forces_w=torch.randn(2, 1, 3),
        net_forces_w_history=torch.randn(2, 4, 1, 3),
        force_matrix_w=torch.randn(2, 1, 1, 3),
        force_matrix_w_history=torch.randn(2, 4, 1, 1, 3),
    )
    base = SimpleNamespace(
        _robots=robots,
        _shuttle=shuttle,
        scene=SimpleNamespace(
            sensors={"racket": SimpleNamespace(_data=sensor_data)},
            write_data_to_sim=_forbidden_scene_write,
        ),
        sim=SimpleNamespace(forward=lambda: None),
        action_manager=SimpleNamespace(
            _action=torch.randn(2, 6),
            _prev_action=torch.randn(2, 6),
            _terms={"player_0": SimpleNamespace(_raw_actions=torch.randn(2, 3), _processed_actions=torch.randn(2, 3))},
        ),
        _sim_step_counter=41,
        common_step_counter=7,
        episode_length_buf=torch.tensor([3, 4]),
        reset_terminated=torch.tensor([False, True]),
        reset_time_outs=torch.tensor([True, False]),
        reset_buf=torch.tensor([True, True]),
        just_hit=torch.tensor([[False, True], [True, False]]),
        initial_hitter=torch.tensor([0, 1]),
        next_hitter=torch.tensor([1, 0]),
        hit_count=torch.tensor([[1, 2], [3, 4]]),
        last_hitter=torch.tensor([1, 0]),
        rally_resolved=torch.tensor([False, True]),
        rally_just_resolved=torch.tensor([False, True]),
        rally_loser=torch.tensor([-1, 0]),
        _in_contact=torch.tensor([[True, False], [False, True]]),
        serve_height_fault=torch.tensor([False, True]),
        serve_contact=torch.tensor([[True, False], [False, True]]),
        serve_legal=torch.tensor([[True, False], [False, True]]),
        double_hit_fault=torch.tensor([False, True]),
        shuttle_landed=torch.tensor([False, True]),
        prev_shuttle_pos_w=torch.randn(2, 3),
        curr_shuttle_pos_w=torch.randn(2, 3),
        net_fault=torch.tensor([False, True]),
        out_fault=torch.tensor([True, False]),
        outgoing_eval_step=torch.tensor([[1, 2], [3, 4]]),
        approach_min_distance=torch.randn(2, 2),
        approach_event_distance=torch.randn(2, 2),
        approach_reward_event=torch.tensor([[True, False], [False, True]]),
        approach_reward_pending=torch.tensor([[False, True], [True, False]]),
        return_history=torch.tensor([[[True, False], [False, True]], [[False, True], [True, False]]]),
        return_history_next=torch.tensor([[0, 1], [1, 0]]),
        return_opportunity_slot=torch.tensor([[0, -1], [-1, 1]]),
        return_opportunity_pending=torch.tensor([[True, False], [False, True]]),
        return_hit_pending=torch.tensor([[False, True], [True, False]]),
        agent_state=torch.tensor([[0, 1], [1, 0]]),
    )
    return base


def _assert_snapshots_equal(actual: CourtStateSnapshot, expected: CourtStateSnapshot) -> None:
    assert actual.tensors.keys() == expected.tensors.keys()
    for key in expected.tensors:
        assert torch.equal(actual.tensors[key], expected.tensors[key]), key
    assert actual.delays.keys() == expected.delays.keys()
    for key, delay in expected.delays.items():
        restored = actual.delays[key]
        assert torch.equal(restored.time_lags, delay.time_lags), key
        assert torch.equal(restored.num_pushes, delay.num_pushes), key
        if delay.buffer is None:
            assert restored.buffer is None, key
        else:
            assert torch.equal(restored.buffer, delay.buffer), key
        assert restored.pointer == delay.pointer
    assert actual.counters == expected.counters


def test_full_court_snapshot_restores_tensor_delay_contact_and_action_state() -> None:
    base = _fake_base()
    saved = capture_court_state(base)
    next_command = torch.tensor([[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]])
    expected_delay = base._robots[0].actuators["legs"].positions_delay_buffer.compute(next_command)

    # Mutate every kind of live state after taking the snapshot.
    for robot in (*base._robots, base._shuttle):
        robot.data.root_state_w.add_(100.0)
        robot.data.joint_pos.add_(100.0)
        robot.data.joint_vel.add_(100.0)
        robot.data.joint_pos_target.add_(100.0)
        robot.data.joint_vel_target.add_(100.0)
        robot.data.joint_effort_target.add_(100.0)
        if robot.actuators:
            robot.actuators["legs"].positions_delay_buffer.compute(next_command + 20.0)
    base.episode_length_buf.add_(50)
    base.action_manager._action.add_(50.0)
    base.scene.sensors["racket"]._data.force_matrix_w_history.add_(50.0)
    base._sim_step_counter = 999

    restore_court_state(base, saved)
    _assert_snapshots_equal(capture_court_state(base), saved)
    actual_delay = base._robots[0].actuators["legs"].positions_delay_buffer.compute(next_command)
    assert torch.equal(actual_delay, expected_delay)


def test_snapshot_restore_canonicalizes_physx_when_requested() -> None:
    base = _fake_base()
    saved = capture_court_state(base)
    reset_calls = []
    base.sim = SimpleNamespace(forward=lambda: None, reset=lambda *, soft: reset_calls.append(soft))
    restore_court_state(base, saved, reset_sim=True)
    assert reset_calls == [False]


def test_snapshot_owns_source_memory() -> None:
    base = _fake_base()
    saved = capture_court_state(base)
    expected = saved.tensors["court.episode_length_buf"].clone()
    base.episode_length_buf.add_(10)
    assert torch.equal(saved.tensors["court.episode_length_buf"], expected)


def _record(base: SimpleNamespace, marker: float) -> RewindRecord:
    return RewindRecord(
        state=capture_court_state(base),
        action_both=torch.full((2, 2, 3), marker),
        learner_h=torch.full((2, 4), marker),
        learner_last_a=torch.full((2, 3), marker),
        ref_h=torch.full((2, 4), marker),
        court_reset=torch.zeros(2, dtype=torch.bool),
        court_fell=torch.zeros(2, 2, dtype=torch.bool),
        court_min_rk_dist=torch.ones(2),
    )


def test_rewind_ring_returns_identical_shared_start_and_chronological_actions() -> None:
    base = _fake_base()
    ring = FailureRewindRing(3)
    for marker in (1.0, 2.0, 3.0):
        record = _record(base, marker)
        ring.append(record)
        record.action_both.add_(100.0)
    start, records = ring.window()
    assert [float(r.action_both[0, 0, 0]) for r in records] == [1.0, 2.0, 3.0]
    assert start is records[0]
    assert torch.equal(start.action_both, records[0].action_both)


def test_failure_attribution_separates_own_errors_from_clean_losses() -> None:
    # fall, foul, out, net, own-side, missed return, clean opponent winner, timeout
    n = 8
    learner_side = torch.zeros(n, dtype=torch.long)
    loser = torch.tensor([1, 0, 0, 0, 0, 0, 0, -1])
    landed = torch.tensor([False, False, False, False, True, True, True, False])
    last_hitter = torch.tensor([1, 0, 0, 0, 0, 1, 1, -1])
    result = attribute_own_failures(
        done_mask=torch.ones(n, dtype=torch.bool),
        tout_mask=torch.tensor([False] * 7 + [True]),
        rally_loser=loser,
        learner_side=learner_side,
        learner_fell=torch.tensor([True] + [False] * 7),
        serve_height_fault=torch.tensor([False, True] + [False] * 6),
        double_hit_fault=torch.zeros(n, dtype=torch.bool),
        out_fault=torch.tensor([False, False, True] + [False] * 5),
        net_fault=torch.tensor([False, False, False, True] + [False] * 4),
        shuttle_landed=landed,
        last_hitter=last_hitter,
    )
    assert result.any.tolist() == [True, True, True, True, True, True, True, False]
    assert result.foul.tolist() == [False, True] + [False] * 6
    assert result.out.tolist() == [False, False, True] + [False] * 5
    assert result.net.tolist() == [False, False, False, True] + [False] * 4
    assert result.own_side.tolist() == [False] * 4 + [True] + [False] * 3
    assert result.missed_return.tolist() == [False] * 5 + [True, True, False]
    # Case 0 is a won rally with a fall: it is still an own stability failure.
    assert result.won[0] and result.fall[0]


def test_rewind_case_selection_requires_complete_history_and_nonfallen_start() -> None:
    failures = torch.tensor([True, True, True, True, False])
    age = torch.tensor([10, 3, 10, 10, 10])
    start_fell = torch.tensor([False, False, True, False, False])
    ids = select_rewind_cases(failures, age, min_age=4, max_cases=4, start_fell=start_fell)
    assert ids.tolist() == [0, 3]
    assert select_rewind_cases(failures, age, min_age=4, max_cases=0).numel() == 0


def test_masked_gae_and_whitening_exclude_post_terminal_padding() -> None:
    rewards = torch.tensor([[1.0], [2.0], [100.0]])
    values = torch.zeros(3, 1)
    dones = torch.tensor([[False], [True], [False]])
    advantages, returns = compute_gae(rewards, values, dones, torch.tensor([50.0]), gamma=0.9, lam=1.0)
    assert torch.allclose(advantages[:, 0], torch.tensor([2.8, 2.0, 145.0]))
    assert torch.allclose(returns, advantages)
    mask = torch.tensor([[True], [True], [False]])
    whitened = masked_whiten(advantages, mask)
    assert abs(float(whitened[:2].mean())) < 1e-6
    assert torch.allclose(whitened[:2].var(unbiased=False), torch.tensor(1.0), atol=1e-5)
    assert whitened[2, 0] == 0.0
