"""Simulator-free tests for local failure pools and counterfactual PPO primitives."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch
from badmintonlab_game.be2e.fast_delay_buffer import FastDelayBuffer
from badmintonlab_game.be2e_v3.failure_rewind import (
    EXPLORATION_ARM_NAMES,
    CourtStateSnapshot,
    FailureCasePool,
    FailureRewindRing,
    RewindRecord,
    attribute_own_failures,
    balanced_exploration_arm,
    capture_court_state,
    compute_gae,
    counterfactual_outcome,
    failure_kind_from_attribution,
    flatten_dual_actions,
    gaussian_log_prob,
    is_actionable_branch_step,
    masked_mean,
    masked_whiten,
    restore_court_state,
    sample_clipped_gaussian,
    stratified_capture_ids,
)


def _fake_delay(batch_size: int) -> FastDelayBuffer:
    delay = FastDelayBuffer(history_length=3, batch_size=batch_size, device="cpu")
    delay.set_time_lag(torch.arange(batch_size) % 3)
    for i in range(5):
        delay.compute(torch.full((batch_size, 3), float(i)))
    return delay


def _fake_asset(batch_size: int, root_value: float, origins: torch.Tensor) -> SimpleNamespace:
    root = torch.full((batch_size, 13), root_value)
    root[:, :3] += origins
    data = SimpleNamespace(
        root_state_w=root,
        joint_pos=torch.full((batch_size, 3), root_value + 1.0),
        joint_vel=torch.full((batch_size, 3), root_value + 2.0),
        joint_pos_target=torch.full((batch_size, 3), root_value + 3.0),
        joint_vel_target=torch.full((batch_size, 3), root_value + 4.0),
        joint_effort_target=torch.full((batch_size, 3), root_value + 5.0),
    )
    asset = SimpleNamespace(
        data=data, actuators={"legs": SimpleNamespace(positions_delay_buffer=_fake_delay(batch_size))}
    )

    def ids(env_ids):
        return torch.arange(batch_size) if env_ids is None else env_ids

    asset.write_root_state_to_sim = lambda x, env_ids=None: data.root_state_w.__setitem__(ids(env_ids), x)
    asset.write_joint_state_to_sim = lambda q, v, env_ids=None: (
        data.joint_pos.__setitem__(ids(env_ids), q),
        data.joint_vel.__setitem__(ids(env_ids), v),
    )
    asset.set_joint_position_target = lambda x, env_ids=None: data.joint_pos_target.__setitem__(ids(env_ids), x)
    asset.set_joint_velocity_target = lambda x, env_ids=None: data.joint_vel_target.__setitem__(ids(env_ids), x)
    asset.set_joint_effort_target = lambda x, env_ids=None: data.joint_effort_target.__setitem__(ids(env_ids), x)
    return asset


def _forbidden_scene_write() -> None:
    raise AssertionError("restore must not consume actuator delays through scene.write_data_to_sim")


def _fake_base(batch_size: int = 2) -> SimpleNamespace:
    origins = torch.tensor([[10.0, 0.0, 1.0], [20.0, 0.0, 1.0]])[:batch_size]
    robots = (_fake_asset(batch_size, 1.0, origins), _fake_asset(batch_size, 10.0, origins))
    shuttle = _fake_asset(batch_size, 20.0, origins)
    shuttle.actuators = {}
    sensor_data = SimpleNamespace(
        net_forces_w=torch.randn(batch_size, 1, 3),
        net_forces_w_history=torch.randn(batch_size, 4, 1, 3),
        force_matrix_w=torch.randn(batch_size, 1, 1, 3),
        force_matrix_w_history=torch.randn(batch_size, 4, 1, 1, 3),
    )
    return SimpleNamespace(
        num_envs=batch_size,
        device=torch.device("cpu"),
        _robots=robots,
        _shuttle=shuttle,
        scene=SimpleNamespace(
            env_origins=origins,
            sensors={"racket": SimpleNamespace(_data=sensor_data)},
            write_data_to_sim=_forbidden_scene_write,
        ),
        sim=SimpleNamespace(forward=lambda: None),
        action_manager=SimpleNamespace(
            _action=torch.randn(batch_size, 6),
            _prev_action=torch.randn(batch_size, 6),
            _terms={
                "player_0": SimpleNamespace(
                    _raw_actions=torch.randn(batch_size, 3), _processed_actions=torch.randn(batch_size, 3)
                )
            },
        ),
        _sim_step_counter=41,
        common_step_counter=7,
        episode_length_buf=torch.tensor([3, 4])[:batch_size],
        reset_terminated=torch.tensor([False, True])[:batch_size],
        reset_time_outs=torch.tensor([True, False])[:batch_size],
        reset_buf=torch.tensor([True, True])[:batch_size],
        just_hit=torch.tensor([[False, True], [True, False]])[:batch_size],
        initial_hitter=torch.tensor([0, 1])[:batch_size],
        next_hitter=torch.tensor([1, 0])[:batch_size],
        hit_count=torch.tensor([[1, 2], [3, 4]])[:batch_size],
        last_hitter=torch.tensor([1, 0])[:batch_size],
        rally_resolved=torch.tensor([False, True])[:batch_size],
        rally_just_resolved=torch.tensor([False, True])[:batch_size],
        rally_loser=torch.tensor([-1, 0])[:batch_size],
        _in_contact=torch.tensor([[True, False], [False, True]])[:batch_size],
        serve_height_fault=torch.tensor([False, True])[:batch_size],
        serve_contact=torch.tensor([[True, False], [False, True]])[:batch_size],
        serve_legal=torch.tensor([[True, False], [False, True]])[:batch_size],
        double_hit_fault=torch.tensor([False, True])[:batch_size],
        shuttle_landed=torch.tensor([False, True])[:batch_size],
        prev_shuttle_pos_w=origins + torch.randn(batch_size, 3),
        curr_shuttle_pos_w=origins + torch.randn(batch_size, 3),
        net_fault=torch.tensor([False, True])[:batch_size],
        out_fault=torch.tensor([True, False])[:batch_size],
        outgoing_eval_step=torch.tensor([[1, 2], [3, 4]])[:batch_size],
        approach_min_distance=torch.randn(batch_size, 2),
        approach_event_distance=torch.randn(batch_size, 2),
        approach_reward_event=torch.tensor([[True, False], [False, True]])[:batch_size],
        approach_reward_pending=torch.tensor([[False, True], [True, False]])[:batch_size],
        return_history=torch.tensor([[[True, False], [False, True]], [[False, True], [True, False]]])[:batch_size],
        return_history_next=torch.tensor([[0, 1], [1, 0]])[:batch_size],
        return_opportunity_slot=torch.tensor([[0, -1], [-1, 1]])[:batch_size],
        return_opportunity_pending=torch.tensor([[True, False], [False, True]])[:batch_size],
        return_hit_pending=torch.tensor([[False, True], [True, False]])[:batch_size],
        agent_state=torch.tensor([[0, 1], [1, 0]])[:batch_size],
    )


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


def test_local_snapshot_restores_across_court_origins_without_consuming_delays() -> None:
    base = _fake_base()
    saved = capture_court_state(base, torch.tensor([1]))
    assert saved.tensors["robot_0.root_state_w"].shape[0] == 1
    assert torch.equal(saved.tensors["robot_0.root_state_w"][0, :3], torch.full((3,), 1.0))
    next_command = torch.tensor([[6.0, 7.0, 8.0]])
    expected_delay = saved.delays["robot_0.legs.positions_delay_buffer"].buffer.clone()
    for robot in (*base._robots, base._shuttle):
        robot.data.root_state_w.add_(100.0)
        robot.data.joint_pos.add_(100.0)
        robot.data.joint_vel.add_(100.0)
    base._robots[0].actuators["legs"].positions_delay_buffer.compute(next_command + 20.0)

    restore_court_state(base, saved, court_ids=torch.tensor([0]), reset_sim=False)
    _assert_snapshots_equal(capture_court_state(base, torch.tensor([0])), saved)
    assert torch.equal(expected_delay, saved.delays["robot_0.legs.positions_delay_buffer"].buffer)


def test_local_restore_materializes_lazy_manager_reset_flags() -> None:
    base = _fake_base()
    saved = capture_court_state(base, torch.tensor([1]))
    for attr in ("reset_terminated", "reset_time_outs", "reset_buf"):
        delattr(base, attr)

    restore_court_state(base, saved, court_ids=torch.tensor([0]))
    for attr in ("reset_terminated", "reset_time_outs", "reset_buf"):
        target = getattr(base, attr)
        assert target.shape == (base.num_envs,)
        assert torch.equal(target[:1], saved.tensors[f"court.{attr}"])
    _assert_snapshots_equal(capture_court_state(base, torch.tensor([0])), saved)


def test_local_restore_forwards_hard_physx_reset() -> None:
    base = _fake_base()
    saved = capture_court_state(base, torch.tensor([0]))
    reset_calls = []
    base.sim = SimpleNamespace(forward=lambda: None, reset=lambda *, soft: reset_calls.append(soft))
    restore_court_state(base, saved, court_ids=torch.tensor([0]), reset_sim=True)
    assert reset_calls == [False]


def _record(base: SimpleNamespace, marker: float) -> RewindRecord:
    return RewindRecord(
        state=capture_court_state(base),
        action_both=torch.full((2, 2, 3), marker),
        learner_h=torch.full((2, 4), marker),
        learner_last_a=torch.full((2, 3), marker),
        ref_h=torch.full((2, 4), marker + 0.5),
        court_reset=torch.zeros(2, dtype=torch.bool),
        court_fell=torch.zeros(2, 2, dtype=torch.bool),
        min_racket_distance=torch.full((2,), 9.9),
    )


def _case(
    ring: FailureRewindRing,
    index: int = 1,
    age: int = 2,
    kind: str = "out",
    *,
    window_kind: str | None = None,
    contact_offset: int | None = None,
    require_full: bool = False,
):
    if window_kind is None:
        window_kind = "opponent_hit" if kind in ("out", "net", "own_side", "missed_return") else "pre_fall"
    if contact_offset is None:
        contact_offset = 0 if window_kind == "opponent_hit" and kind != "missed_return" else -1
    return ring.make_case(
        index,
        age,
        case_id=f"case-{index}-{age}-{kind}",
        learner_side=0,
        opponent_group="v2",
        failure_kind=kind,
        source_court=index,
        source_iteration=3,
        source_step=7,
        window_kind=window_kind,
        learner_contact_offset=contact_offset,
        require_full_window=require_full,
    )


def test_ring_extracts_short_local_episode_and_extra_writer_tape() -> None:
    base = _fake_base()
    ring = FailureRewindRing(4)
    for marker in (1.0, 2.0, 3.0):
        ring.append(_record(base, marker))
        if marker == 2.0:
            ring.mark_last_scene_write()
    case = _case(ring, age=2)
    assert case is not None
    assert case.action_both[:, 0, 0].tolist() == [2.0, 3.0]
    assert case.extra_scene_writes == [True, False]
    assert case.state.tensors["robot_0.root_state_w"].shape[0] == 1
    assert case.learner_h.shape == (1, 4)
    assert case.learner_h[0, 0] == 2.0
    assert case.action_both.device.type == "cpu"
    # A fallen start is not a useful pre-failure training state.
    ring._records[-2].court_fell[1, 0] = True
    assert _case(ring, age=2) is None


def test_incoming_window_preserves_contact_and_outcome_without_truncation() -> None:
    base = _fake_base()
    ring = FailureRewindRing(4)
    for marker in (1.0, 2.0, 3.0, 4.0):
        ring.append(_record(base, marker))

    case = _case(ring, age=3, kind="out", contact_offset=1, require_full=True)
    assert case is not None
    assert case.window_kind == "opponent_hit"
    assert case.action_both[:, 0, 0].tolist() == [2.0, 3.0, 4.0]
    assert case.learner_contact_offset == 1
    assert case.control_length == 2
    assert case.length == 3  # The final frame adjudicates the already outgoing shot.

    # Never silently replace a full incoming window with its late suffix.
    assert _case(ring, age=5, contact_offset=1, require_full=True) is None
    # An outgoing-shot error without a pre-outcome learner contact is not trainable.
    assert _case(ring, age=3, kind="out", contact_offset=-1) is None
    assert _case(ring, age=3, kind="missed_return", contact_offset=0) is None

    pool = FailureCasePool(capacity=2, max_event_steps=4)
    legacy = _case(ring, age=3, kind="out", window_kind="pre_failure", contact_offset=-1)
    assert legacy is not None
    assert not pool.add(legacy)


def test_post_contact_frames_are_not_ppo_actions() -> None:
    kwargs = {"window_kind": "opponent_hit", "failure_kind": "out", "first_contact_step": 2}
    assert [is_actionable_branch_step(step=step, **kwargs) for step in range(5)] == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert is_actionable_branch_step(window_kind="opponent_hit", failure_kind="fall", step=4, first_contact_step=2)
    assert is_actionable_branch_step(window_kind="pre_fall", failure_kind="out", step=4, first_contact_step=2)


def test_pool_persists_and_samples_categories_without_global_rng(tmp_path) -> None:
    base = _fake_base()
    ring = FailureRewindRing(2)
    ring.append(_record(base, 1.0))
    pool = FailureCasePool(capacity=4, max_event_steps=2)
    for index, kind in enumerate(("out", "out", "fall")):
        case = _case(ring, index=0, age=1, kind=kind)
        case.case_id = f"{kind}-{index}"
        with patch.object(case, "to", wraps=case.to) as to_cpu:
            assert pool.add(case)
        to_cpu.assert_called_once_with(torch.device("cpu"))
    torch.manual_seed(123)
    before = torch.get_rng_state()
    sampled = pool.sample(3, seed=9)
    assert len(sampled) == 3
    assert {case.failure_kind for case in sampled} == {"out", "fall"}
    assert torch.equal(before, torch.get_rng_state())
    pool.mark_used(sampled[:1])
    assert pool.stats()["validated"] == 0
    path = tmp_path / "pool.pt"
    pool.save(path)
    loaded = FailureCasePool.load(path)
    assert loaded.stats()["size"] == 3
    assert loaded.stats()["kind/out"] == 2
    assert sum(case.uses for case in loaded.cases) == 1
    assert all(
        tensor.device.type == "cpu"
        for case in loaded.cases
        for tensor in (*case.state.tensors.values(), case.action_both, case.learner_h, case.ref_h)
    )
    assert all(
        delay.time_lags.device.type == "cpu" and (delay.buffer is None or delay.buffer.device.type == "cpu")
        for case in loaded.cases
        for delay in case.state.delays.values()
    )


def _scheduler_pool(capacity: int = 0) -> tuple[FailureCasePool, object]:
    base = _fake_base()
    ring = FailureRewindRing(2)
    ring.append(_record(base, 1.0))
    case = _case(ring, index=0, age=1, kind="out")
    pool = FailureCasePool(capacity=capacity, max_event_steps=2)
    assert pool.add(case)
    return pool, pool.cases[0]


def _record_review(pool: FailureCasePool, case_id: str, step: int, successes: int, branches: int = 4):
    return pool.record_evaluation(
        case_id,
        step=step,
        successes=successes,
        branches=branches,
        pass_rate=0.5,
        strong_rate=1.0,
        initial_interval=1,
        growth=2.0,
        max_interval=8,
    )


def test_spaced_review_grows_interval_and_lapses_back_to_active() -> None:
    pool, case = _scheduler_pool()

    first = _record_review(pool, case.case_id, step=5, successes=4)
    assert first["state"] == "review"
    assert (first["interval"], first["next_due_step"]) == (1, 6)
    assert pool.due_reviews(5, 4, seed=1) == []
    assert [old.case_id for old in pool.due_reviews(6, 4, seed=1)] == [case.case_id]

    second = _record_review(pool, case.case_id, step=6, successes=4)
    assert (second["interval"], second["next_due_step"]) == (2, 8)
    borderline = _record_review(pool, case.case_id, step=8, successes=2)
    assert borderline["passed"] and not borderline["strong"]
    assert (borderline["interval"], borderline["next_due_step"]) == (2, 10)
    third = _record_review(pool, case.case_id, step=10, successes=4)
    assert (third["interval"], third["next_due_step"]) == (4, 14)

    failed = _record_review(pool, case.case_id, step=14, successes=1)
    assert failed["state"] == "active"
    assert failed["lapses"] == 1
    assert (failed["interval"], failed["next_due_step"]) == (0, 14)
    assert pool.sample(1, seed=2, require_evaluation=True)[0].case_id == case.case_id
    # An ordinary active-learning failure is not another review lapse.
    _record_review(pool, case.case_id, step=15, successes=0)
    assert pool.cases[0].review_lapses == 1
    relearned = _record_review(pool, case.case_id, step=16, successes=4)
    assert (relearned["interval"], relearned["next_due_step"], relearned["lapses"]) == (1, 17, 1)


def test_spaced_review_interval_is_capped_and_persistent(tmp_path) -> None:
    pool, case = _scheduler_pool()
    _record_review(pool, case.case_id, step=0, successes=4)
    for step in (1, 3, 7, 15):
        event = _record_review(pool, case.case_id, step=step, successes=4)
    assert event["interval"] == 8
    assert event["next_due_step"] == 23
    assert pool.stats(now=15)["review"] == 1
    assert pool.stats(now=23)["due"] == 1

    path = tmp_path / "spaced-pool.pt"
    pool.save(path)
    loaded = FailureCasePool.load(path)
    restored = loaded.cases[0]
    assert restored.review_state == "review"
    assert restored.review_interval == 8
    assert restored.due_step == 23
    assert restored.review_attempts == 5
    assert restored.eval_successes == 20
    assert restored.last_recovery_rate == 1.0


def test_balanced_exploration_assigns_equal_branch_counts() -> None:
    assert [balanced_exploration_arm(index) for index in range(8)] == list(EXPLORATION_ARM_NAMES) * 2


def test_ucb_exploration_covers_arms_prefers_success_and_persists(tmp_path) -> None:
    pool, case = _scheduler_pool()
    outcomes = {"base": False, "upper": False, "leg": True, "both": False}
    for arm in EXPLORATION_ARM_NAMES:
        assert pool.select_exploration_arm(case.case_id, ucb_coef=1.0) == arm
        stats = pool.record_exploration(case.case_id, arm, success=outcomes[arm], decay=1.0)
        assert stats["selections"] == 1

    assert pool.select_exploration_arm(case.case_id, ucb_coef=1.0) == "leg"
    copied = case.to(torch.device("cpu"))
    copied.exploration_stats["leg"]["successes"] = 99.0
    assert case.exploration_stats["leg"]["successes"] == 1.0

    path = tmp_path / "ucb-pool.pt"
    pool.save(path)
    loaded = FailureCasePool.load(path)
    restored = loaded.cases[0]
    assert restored.exploration_stats["leg"]["selections"] == 1
    assert restored.exploration_stats["leg"]["successes"] == 1.0
    assert loaded.select_exploration_arm(restored.case_id) == "leg"

    second = restored.to(torch.device("cpu"))
    second.case_id = "independent-case"
    second.exploration_stats = {}
    assert loaded.add(second)
    assert loaded.select_exploration_arm(second.case_id) == "base"


def test_ucb_exploration_decay_discounts_old_outcomes_but_keeps_coverage() -> None:
    pool, case = _scheduler_pool()
    for arm in EXPLORATION_ARM_NAMES:
        assert pool.select_exploration_arm(case.case_id) == arm
        pool.record_exploration(case.case_id, arm, success=arm == "leg", decay=1.0)

    stats = pool.record_exploration(case.case_id, "leg", success=False, decay=0.5)
    assert stats["selections"] == 2
    assert stats["attempts"] == 1.5
    assert stats["successes"] == 0.5
    assert case.exploration_stats["upper"]["attempts"] == 0.5
    assert case.exploration_stats["upper"]["selections"] == 1
    for arm in EXPLORATION_ARM_NAMES:
        assert int(case.exploration_stats[arm]["selections"]) > 0
    assert pool.select_exploration_arm(case.case_id, ucb_coef=0.0) == "leg"


def test_bounded_pool_rejects_new_cases_without_forgetting_old_ones() -> None:
    pool, first = _scheduler_pool(capacity=1)
    base = _fake_base()
    ring = FailureRewindRing(2)
    ring.append(_record(base, 2.0))
    second = _case(ring, index=0, age=1, kind="fall")
    second.case_id = "different-case"

    assert not pool.add(second)
    assert [case.case_id for case in pool.cases] == [first.case_id]
    assert pool.stats()["total_rejected"] == 1


def test_load_preserves_existing_cases_when_saved_cap_is_smaller(tmp_path) -> None:
    pool, first = _scheduler_pool()
    base = _fake_base()
    ring = FailureRewindRing(2)
    ring.append(_record(base, 2.0))
    second = _case(ring, index=0, age=1, kind="fall")
    second.case_id = "second-case"
    assert pool.add(second)
    path = tmp_path / "over-capacity-pool.pt"
    pool.save(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["capacity"] = 1
    torch.save(payload, path)

    loaded = FailureCasePool.load(path)
    assert loaded.capacity == 1
    assert len(loaded) == 2
    third = second.to(torch.device("cpu"))
    third.case_id = "third-case"
    assert not loaded.add(third)
    assert len(loaded) == 2


def test_held_out_assignment_is_stable_for_a_source_court_iteration() -> None:
    pool, first = _scheduler_pool()
    pool.held_out_fraction = 0.999999999
    second = first.to(torch.device("cpu"))
    second.case_id = "same-source-new-failure"
    second.split = "train"

    assert pool.add(second)
    assert second.split == "held_out"
    assert pool.cases[-1].split == "held_out"


def test_held_out_evaluation_never_enters_training_or_review_schedule() -> None:
    pool, case = _scheduler_pool()
    case.split = "held_out"

    event = pool.record_evaluation(
        case.case_id,
        step=10,
        successes=0,
        branches=4,
        pass_rate=0.5,
        strong_rate=1.0,
    )
    assert not event["scheduled"]
    assert case.split == "held_out"
    assert case.review_state == "active"
    assert case.review_lapses == 0
    assert pool.sample(4, seed=1, include_review=True) == []
    assert pool.new_cases(4, seed=1) == []
    assert pool.due_reviews(100, 4, seed=1) == []
    assert [old.case_id for old in pool.held_out_cases(4, seed=1)] == [case.case_id]


def test_legacy_pool_migrates_without_capacity_loss(tmp_path) -> None:
    pool, case = _scheduler_pool(capacity=1)
    del case.review_state
    del case.review_attempts
    del case.exploration_stats
    path = tmp_path / "legacy-pool.pt"
    torch.save(
        {
            "format": FailureCasePool.LEGACY_FORMAT,
            "capacity": 1,
            "max_event_steps": 2,
            "cases": [case],
            "total_added": 1,
            "total_rejected": 0,
        },
        path,
    )

    loaded = FailureCasePool.load(path)
    assert loaded.capacity == 0
    assert loaded.cases[0].review_state == "active"
    assert loaded.cases[0].review_attempts == 0
    assert loaded.cases[0].exploration_stats == {}


def test_failure_attribution_filters_unreachable_winners_and_supports_early_faults() -> None:
    n = 4
    result = attribute_own_failures(
        done_mask=torch.ones(n, dtype=torch.bool),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.zeros(n, dtype=torch.long),
        learner_side=torch.zeros(n, dtype=torch.long),
        learner_fell=torch.tensor([False, False, True, False]),
        serve_height_fault=torch.tensor([False, False, False, True]),
        double_hit_fault=torch.zeros(n, dtype=torch.bool),
        out_fault=torch.zeros(n, dtype=torch.bool),
        net_fault=torch.zeros(n, dtype=torch.bool),
        shuttle_landed=torch.tensor([True, True, False, False]),
        last_hitter=torch.tensor([1, 1, -1, 0]),
        racket_distance=torch.tensor([0.8, 9.9, 0.0, 0.0]),
        max_racket_distance=1.5,
    )
    assert result.missed_return.tolist() == [True, False, False, False]
    assert result.fall[2]
    assert failure_kind_from_attribution(result, 0) == "missed_return"
    assert failure_kind_from_attribution(result, 1) is None
    assert failure_kind_from_attribution(result, 3) == "foul"
    # A fall followed only by timeout is captured from the immediate fall event, not terminal attribution.
    timed_out = attribute_own_failures(
        done_mask=torch.ones(1, dtype=torch.bool),
        tout_mask=torch.ones(1, dtype=torch.bool),
        rally_loser=torch.tensor([-1]),
        learner_side=torch.zeros(1, dtype=torch.long),
        learner_fell=torch.ones(1, dtype=torch.bool),
        serve_height_fault=torch.zeros(1, dtype=torch.bool),
        double_hit_fault=torch.zeros(1, dtype=torch.bool),
        out_fault=torch.zeros(1, dtype=torch.bool),
        net_fault=torch.zeros(1, dtype=torch.bool),
        shuttle_landed=torch.zeros(1, dtype=torch.bool),
        last_hitter=torch.tensor([-1]),
    )
    assert not timed_out.any[0]


def test_stratified_capture_covers_all_active_opponent_groups() -> None:
    ids = stratified_capture_ids((4, 3, 2, 1), 8)
    assert ids.numel() == 8
    assert set(ids[ids < 4].tolist()) <= {0, 1, 2, 3}
    assert ((ids >= 4) & (ids < 7)).any()
    assert ((ids >= 7) & (ids < 9)).any()
    assert (ids == 9).any()


def test_masked_gae_and_whitening_exclude_nan_padding() -> None:
    rewards = torch.tensor([[1.0], [2.0], [float("nan")]])
    values = torch.tensor([[0.0], [0.0], [float("nan")]])
    dones = torch.tensor([[False], [True], [False]])
    mask = torch.tensor([[True], [True], [False]])
    advantages, returns = compute_gae(
        rewards, values, dones, torch.tensor([float("nan")]), gamma=0.9, lam=1.0, sample_mask=mask
    )
    assert torch.allclose(advantages[:2, 0], torch.tensor([2.8, 2.0]))
    assert torch.allclose(returns[:2, 0], advantages[:2, 0])
    assert advantages[2, 0] == 0.0 and returns[2, 0] == 0.0
    whitened = masked_whiten(advantages, mask)
    assert torch.isfinite(whitened).all()
    assert abs(float(whitened[:2].mean())) < 1e-6
    assert whitened[2, 0] == 0.0
    assert torch.isfinite(masked_mean(values, mask))


def test_gae_bootstraps_a_valid_nonterminal_final_step() -> None:
    rewards = torch.tensor([[1.0], [2.0], [100.0]])
    values = torch.zeros(3, 1)
    dones = torch.zeros(3, 1, dtype=torch.bool)
    mask = torch.ones(3, 1, dtype=torch.bool)
    advantages, _ = compute_gae(rewards, values, dones, torch.tensor([50.0]), gamma=0.9, lam=1.0, sample_mask=mask)
    assert advantages[-1, 0] == 145.0


def test_dual_action_tape_preserves_batch_dimension() -> None:
    actions = torch.arange(2 * 2 * 3).reshape(2, 2, 3)
    flattened = flatten_dual_actions(actions)
    assert flattened.shape == (2, 6)
    assert torch.equal(flattened, torch.cat((actions[:, 0], actions[:, 1]), dim=-1))


def test_clipped_execution_scores_the_unclipped_latent() -> None:
    mu = torch.full((1, 2), 6.0)
    std = torch.full((2,), 0.032)
    with patch("torch.randn", return_value=torch.ones(1, 2)):
        latent, executed, logp = sample_clipped_gaussian(mu, std, torch.tensor([0, 1]))
    assert torch.all(latent > 6.0)
    assert torch.equal(executed, torch.full_like(executed, 6.0))
    assert torch.allclose(logp, gaussian_log_prob(latent, mu, std))


def test_gaussian_log_prob_uses_each_branchs_own_intervention_std() -> None:
    torch.manual_seed(7)
    actions = torch.randn(4, 2, 3)
    mu = torch.randn(4, 2, 3)
    base_std = torch.tensor([0.02, 0.03, 0.04])
    scales = torch.tensor([[1.0, 1.0, 1.0], [2.0, 1.5, 0.5]])
    per_branch_std = base_std.unsqueeze(0) * scales

    actual = gaussian_log_prob(actions, mu, per_branch_std)
    expected = torch.stack(
        [gaussian_log_prob(actions[:, index], mu[:, index], per_branch_std[index]) for index in range(2)],
        dim=1,
    )
    assert actual.shape == (4, 2)
    assert torch.allclose(actual, expected)
    assert torch.allclose(torch.exp(actual - expected), torch.ones_like(actual))


def _outcome(kind: str, **overrides):
    kwargs = {
        "failure_kind": kind,
        "clean_legal_hit": False,
        "stable_run": 0,
        "stable_target": 8,
        "had_failure": False,
        "is_last": True,
        "done": False,
        "newly_fell": False,
        "own_failure": False,
        "recovery_bonus": 1.0,
        "unrecovered_penalty": -0.5,
    }
    kwargs.update(overrides)
    return counterfactual_outcome(**kwargs)


def test_recovery_requires_verified_shot_or_stability_not_window_survival() -> None:
    assert _outcome("out") == (False, True, -0.5)
    assert _outcome("out", clean_legal_hit=True) == (True, True, 1.0)
    assert _outcome("missed_return", is_last=False) == (False, False, 0.0)
    assert _outcome("fall", stable_run=7) == (False, True, -0.5)
    assert _outcome("fall", stable_run=8, is_last=False) == (True, True, 1.0)
    assert _outcome("out", clean_legal_hit=True, had_failure=True) == (False, True, -0.5)
