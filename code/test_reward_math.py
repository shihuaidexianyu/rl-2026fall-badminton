"""Reward objectives and physics boundaries, without the simulator."""

import math

import pytest
import torch
from reward_math import (
    command_potential,
    command_tracking_scores,
    complete_episode_outcomes,
    movement_root_velocity,
    movement_swing_success,
    movement_tracking,
    outgoing_net_crossing,
    potential_progress,
    r32_action_step_cost,
    r32_distance_score,
    r32_racket_scores,
    r32_recovery_score,
    r32_root_velocity_score,
    r32_stability_step_cost,
    r32_swing_success,
    r32_window_payment,
    r33_common_progress,
    r33_continuous_rewards,
    r34_body_quality,
    r34_continuous_stability,
    racket_center_reference,
    racket_reference,
    recovery_braking_cost,
    stability_cost,
    standing_state,
    standing_streak,
    velocity_change_score,
)


def test_discounted_potential_cannot_pay_for_different_paths_or_delays():
    gamma, alpha = 0.995, 0.5
    returns = []
    for path in ((-0.6, -0.1, -0.8, 0.0), (-0.6, -0.9, -0.9, -0.8, -0.2, 0.0), (-0.6, -0.6, 0.0)):
        phi = torch.tensor(path, dtype=torch.float64)
        done = torch.zeros(len(path) - 1, dtype=torch.bool)
        done[-1] = True
        rewards = potential_progress(phi[:-1], phi[1:], done, gamma, alpha)
        returns.append(sum(gamma**i * r for i, r in enumerate(rewards)))
    assert torch.allclose(torch.stack(returns), torch.full((3,), 0.3, dtype=torch.float64))


def test_timeout_preserves_potential_while_true_terminal_zeros_it():
    before, after = torch.tensor([-0.6, -0.6]), torch.tensor([-0.4, -0.4])
    reward = potential_progress(before, after, torch.tensor([False, True]), 0.995, 0.5)
    assert reward.tolist() == pytest.approx([0.101, 0.3])


def test_swing_reference_intercepts_at_correct_box_center_and_has_consistent_velocity():
    ball = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
    normal = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    speed = torch.tensor([3.0], dtype=torch.float64)
    p, v = racket_reference(ball, normal, speed, torch.zeros(1, dtype=torch.float64))
    assert torch.allclose(p, ball - 0.03 * normal)
    assert torch.allclose(v, 3 * normal)
    for t in (0.3, 0.15, 0.05, 0.0, -0.01):
        tau = torch.tensor([t], dtype=torch.float64)
        p1, _ = racket_reference(ball, normal, speed, tau - 1e-6)
        p0, _ = racket_reference(ball, normal, speed, tau + 1e-6)
        _, reference_v = racket_reference(ball, normal, speed, tau)
        assert torch.allclose((p1 - p0) / 2e-6, reference_v, atol=1e-5)


def test_center_reference_does_not_apply_ball_offset_twice_and_keeps_tangent_zero():
    target = torch.tensor([[1.0, 0.2, 0.9]], dtype=torch.float64)
    normal = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    speed = torch.tensor([2.0], dtype=torch.float64)
    p, v = racket_center_reference(target, normal, speed, torch.zeros(1, dtype=torch.float64))
    assert torch.equal(p, target)
    assert torch.equal(v, 2 * normal)
    assert v[0, 1:].abs().sum() == 0
    for tau in (0.3, 0.15, 0.05, 0.0, -0.01):
        t = torch.tensor([tau], dtype=torch.float64)
        p1, _ = racket_center_reference(target, normal, speed, t - 1e-6)
        p0, _ = racket_center_reference(target, normal, speed, t + 1e-6)
        _, reference_v = racket_center_reference(target, normal, speed, t)
        assert torch.allclose((p1 - p0) / 2e-6, reference_v, atol=1e-5)


def test_joint_command_metric_requires_all_position_orientation_and_velocity_terms():
    normal = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    target = torch.tensor([[0.0, 0.0, 0.9]]).expand(3, -1)
    position = target.clone()
    position[1, 0] += 0.03
    face = normal.clone()
    face[2] = torch.nn.functional.normalize(torch.tensor([1.0, 0.0, 0.4]), dim=0)
    velocity = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.7, 0.0]])
    scores, errors = command_tracking_scores(
        position, velocity, face, target, 2 * normal, normal, torch.tensor([2.0, 2.0, 2.0])
    )
    assert errors["joint"].tolist() == [True, False, False]
    assert torch.allclose(scores[0][0], torch.tensor(1.0))
    assert errors["plane_angle_deg"][0] == pytest.approx(0, abs=1e-6)
    assert errors["tangent_velocity_mps"][2] == pytest.approx(0.7)


def test_potential_is_bounded_and_drops_hidden_racket_goal_after_contact():
    root = torch.zeros(3, 2)
    stand = torch.zeros_like(root)
    sweet = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [100.0, 100.0, 100.0]])
    reference = torch.zeros_like(sweet)
    normal = torch.tensor([[1.0, 0.0, 0.0]]).expand(3, -1)
    phi = command_potential(root, stand, sweet, reference, normal, torch.tensor([True] * 3))
    assert -1 <= phi.min() <= phi.max() <= 0
    assert phi[0] > phi[1] > phi[2]
    inactive = command_potential(root, stand, sweet, reference, normal, torch.tensor([False] * 3))
    assert torch.equal(inactive, torch.zeros(3))


def test_movement_progress_is_signed_and_reference_velocity_brakes_at_target():
    previous = torch.tensor([0.8, 0.4, 0.4])
    current = torch.tensor([0.6, 0.5, 0.4])
    progress, target_score = movement_tracking(previous, current)
    assert progress.tolist() == pytest.approx([0.2, -0.1, 0.0])
    assert target_score[1] > target_score[0]  # position score rewards being closer, even after a backward step
    # A there-and-back oscillation cannot accumulate positive signed progress.
    closed = movement_tracking(torch.tensor([0.6, 0.4]), torch.tensor([0.4, 0.6]))[0]
    assert closed.sum().item() == pytest.approx(0.0)

    root = torch.tensor([[0.0, 0.0], [0.45, 0.0], [0.5, 0.0]])
    target = torch.tensor([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0]])
    reference, score = movement_root_velocity(root, target, torch.zeros(3, 2))
    assert reference[:, 0].tolist() == pytest.approx([0.5, 0.05, 0.0])
    assert score[0] < score[1] < score[2]
    assert torch.allclose(reference[:, 1], torch.zeros(3))
    distances = torch.tensor([0.8, 0.6, 0.4])
    wide_scores = movement_tracking(distances, distances, wide_tail=True)[1]
    assert wide_scores[0] < wide_scores[1] < wide_scores[2]
    assert wide_scores[0] > 0.1  # the mixed-task wide tail remains informative at 0.8 m


def test_racket_component_scores_improve_independently_before_arrival():
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    target = torch.tensor([[0.0, 0.0, 0.9]])
    command_speed = torch.tensor([1.0])
    # No root/arrival input gates these component scores. A robot still away
    # from its stand target gets credit for each independent racket improvement.
    far, _ = command_tracking_scores(
        target + torch.tensor([[0.2, 0.0, 0.0]]), normal, normal, target, normal, normal, command_speed
    )
    near, _ = command_tracking_scores(target, normal, normal, target, normal, normal, command_speed)
    assert near[0][0] > far[0][0]
    tilted = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 1.0]]), dim=-1)
    bad_face, _ = command_tracking_scores(target, normal, tilted, target, normal, normal, command_speed)
    good_face, _ = command_tracking_scores(target, normal, normal, target, normal, normal, command_speed)
    assert good_face[1][0] > bad_face[1][0]
    bad_speed, _ = command_tracking_scores(target, 0.2 * normal, normal, target, normal, normal, command_speed)
    good_speed, _ = command_tracking_scores(target, normal, normal, target, normal, normal, command_speed)
    assert good_speed[2][0] > bad_speed[2][0]


def test_practical_swing_gate_rejects_old_slow_success_back_face_and_wrong_stand():
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    target = torch.tensor([[0.0, 0.0, 0.9]])
    command = torch.tensor([0.815])
    _, errors = command_tracking_scores(target, 0.257 * normal, normal, target, 0.815 * normal, normal, command)
    assert errors["joint"][0]  # historical absolute 0.6 m/s tolerance
    assert not movement_swing_success(errors, command, torch.tensor([0.0]))[0]
    exact_speed = dict(errors, normal_velocity_mps=torch.tensor([0.0]))
    assert movement_swing_success(exact_speed, command, torch.tensor([0.0]))[0]
    assert not movement_swing_success(exact_speed, command, torch.tensor([0.151]))[0]
    reversed_face = dict(exact_speed, directed_plane_angle_deg=torch.tensor([180.0]))
    assert not movement_swing_success(reversed_face, command, torch.tensor([0.0]))[0]


def test_stability_allows_normal_lean_and_crouch_but_costs_falls():
    angles = torch.deg2rad(torch.tensor([0.0, 15.0, 40.0, 100.0]))
    gravity = torch.stack((angles.sin(), torch.zeros(4), -angles.cos()), -1)
    cost = stability_cost(gravity, torch.tensor([0.7, 0.5, 0.4, 0.3]))
    assert torch.equal(cost[:2], torch.zeros(2))
    assert cost[3] > cost[2] > 0


def test_standing_requires_position_all_velocities_lean_and_height():
    count = 6
    root = torch.zeros(count, 2)
    linear = torch.zeros(count, 3)
    angular = torch.zeros(count, 3)
    gravity = torch.tensor([0.0, 0.0, -1.0]).expand(count, -1).clone()
    height = torch.full((count,), 0.70)
    root[1, 0] = 0.151  # at the target but outside the position tolerance
    linear[2, 0] = 0.201  # near the target is not standing while still sliding
    angular[3, 2] = 0.501
    angle = math.radians(20.1)
    gravity[4] = torch.tensor([math.sin(angle), 0.0, -math.cos(angle)])
    height[5] = 0.449
    valid, metrics = standing_state(root, torch.zeros_like(root), linear, angular, gravity, height)
    assert valid.tolist() == [True, False, False, False, False, False]
    assert metrics["linear_speed_mps"][2] == pytest.approx(0.201)
    assert metrics["angular_speed_radps"][3] == pytest.approx(0.501)
    assert metrics["lean_angle_deg"][4] == pytest.approx(20.1)


def test_final_hold_streak_clears_on_any_late_violation():
    streak = torch.zeros(3, dtype=torch.long)
    for _ in range(50):
        streak = standing_streak(streak, torch.ones(3, dtype=torch.bool))
    assert streak.tolist() == [50, 50, 50]
    # Reaching 50 does not settle success early. A violation in the final
    # window clears that episode even if its neighbours remain valid.
    streak = standing_streak(streak, torch.tensor([True, False, True]))
    assert streak.tolist() == [51, 0, 51]
    streak = standing_streak(streak, torch.ones(3, dtype=torch.bool))
    assert streak.tolist() == [52, 1, 52]
    hold, full = complete_episode_outcomes(torch.tensor([True, True, True]), streak, torch.tensor([False, False, True]))
    assert hold.tolist() == [True, False, False]
    assert full.tolist() == [True, False, False]
    # A target-time swing followed by a severe fall is never a full success.
    hold, full = complete_episode_outcomes(torch.tensor([True]), torch.tensor([100]), torch.tensor([True]))
    assert not hold.item() and not full.item()


def test_braking_cost_is_post_command_near_target_and_bounded():
    linear = torch.tensor([[0.4, 0.0, 0.0]]).expand(5, -1)
    angular = torch.zeros(5, 3)
    distance = torch.tensor([0.15, 0.15, 0.30, 0.225, 0.15])
    active = torch.tensor([False, True, False, False, False])
    angular[4, 0] = 2.0
    cost = recovery_braking_cost(linear, angular, distance, active)
    assert cost[0] == pytest.approx(0.5)
    assert cost[1] == 0  # no zero-root-speed requirement during a strike
    assert cost[2] == 0  # normal movement far from the stand target is allowed
    assert cost[3] == pytest.approx(0.25)
    assert 0 <= cost[4] <= 1  # each excess-speed component is clipped


def test_crossing_direction_height_width_and_exact_plane():
    previous = torch.tensor(
        [[-0.01, 0.0, 2.0], [-0.01, 0.0, 1.0], [0.01, 0.0, 2.0], [-0.01, 4.0, 2.0], [-0.01, 0.0, 2.0]]
    )
    current = previous.clone()
    current[:, 0] *= -1
    current[-1, 0] = 0
    got = outgoing_net_crossing(previous, current, 0.0, 1.524, 1.55, 3.05)
    assert got.tolist() == [True, False, False, False, True]


def test_event_rewards_prefer_legal_return_over_matching_but_outgoing_failure():
    target = torch.tensor([[14.0, 0.0, 0.0]])
    quality, error = velocity_change_score(target, target, 0.5)
    assert quality.item() == pytest.approx(1.0)
    assert error.item() == 0
    legal_return = 1 + quality.item() + 1 + 10
    over_net_then_out = 1 + quality.item() + 1 - 10
    untouched_loss = -10
    assert legal_return > over_net_then_out > untouched_loss
    assert over_net_then_out < 0
    zero_score, error = velocity_change_score(torch.zeros_like(target), target, 0.5)
    assert zero_score.item() == pytest.approx(math.exp(-4))


def test_r32_distance_matches_doc32_numeric_table_and_strictly_increases():
    distance = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.1, 0.0], dtype=torch.float64)
    expected = [0.180000, 0.250000, 0.346562, 0.534507, 0.807077, 1.000000]
    score = r32_distance_score(distance)
    assert score.tolist() == pytest.approx(expected, abs=5e-7)
    assert bool((score[1:] > score[:-1]).all())


def test_r32_target_speed_matches_doc32_numeric_table_without_stand_gate():
    normal = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    actual = torch.tensor([-1.0, 0.0, 0.3, 0.6, 1.0, 2.0], dtype=torch.float64)
    count = len(actual)
    scores, errors = r32_racket_scores(
        torch.zeros(count, 3, dtype=torch.float64),
        actual[:, None] * normal,
        normal.expand(count, -1),
        torch.zeros(count, 3, dtype=torch.float64),
        normal.expand(count, -1),
        torch.ones(count, dtype=torch.float64),
        torch.ones(count, dtype=torch.float64),
    )
    expected = [0.058824, 0.200000, 0.337838, 0.609756, 1.000000, 0.200000]
    assert scores[2].tolist() == pytest.approx(expected, abs=5e-7)
    assert (2 * scores[2]).tolist() == pytest.approx([2 * value for value in expected], abs=1e-6)
    assert scores[2][4] > scores[2][0]
    assert scores[2][4] > scores[2][-1]
    assert torch.equal(errors["actual_normal_speed_mps"], actual)


def test_r32_root_velocity_rewards_target_direction_and_smooth_braking():
    root = torch.tensor([[0.0, 0.0], [0.4, 0.0], [0.5, 0.0]])
    target = torch.tensor([[0.5, 0.0]]).expand(3, -1)
    reference, score = r32_root_velocity_score(root, target, torch.zeros(3, 2))
    assert reference[:, 0].tolist() == pytest.approx([0.5, 0.1, 0.0])
    assert score[2] > score[1] > score[0]
    toward = r32_root_velocity_score(root[:1], target[:1], torch.tensor([[0.5, 0.0]]))[1]
    away = r32_root_velocity_score(root[:1], target[:1], torch.tensor([[-0.5, 0.0]]))[1]
    stopped = r32_root_velocity_score(root[:1], target[:1], torch.zeros(1, 2))[1]
    assert toward > stopped > away


def test_r32_swing_components_are_not_gated_by_stand_and_strict_gate_is_separate():
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    target = torch.zeros(1, 3)
    _, errors = r32_racket_scores(target, normal, normal, target, normal, torch.tensor([1.0]), torch.tensor([1.0]))
    assert r32_swing_success(errors, torch.tensor([1.0]))[0]
    assert not r32_swing_success(errors, torch.tensor([1.0]), torch.tensor([0.151]))[0]
    assert r32_swing_success(errors, torch.tensor([1.0]), torch.tensor([0.15]))[0]
    slow = dict(errors, normal_velocity_mps=torch.tensor([0.815 - 0.257]))
    assert not r32_swing_success(slow, torch.tensor([0.815]))[0]
    tangent = dict(errors, tangent_velocity_mps=torch.tensor([0.501]))
    assert not r32_swing_success(tangent, torch.tensor([1.0]))[0]


def test_r32_window_budgets_are_fixed_by_plan_not_actual_length_or_preparation_time():
    for target_step in (125, 137, 150):
        move = sum(
            float(r32_window_payment(torch.ones(1), budget, target_step, torch.tensor([True])))
            for _ in range(target_step)
            for budget in (2.0, 1.0)
        )
        preparation = sum(
            float(r32_window_payment(torch.ones(1), 0.5, target_step - 10, torch.tensor([True])))
            for _ in range(target_step - 10)
        )
        acceleration = sum(float(r32_window_payment(torch.ones(1), 0.5, 10, torch.tensor([True]))) for _ in range(10))
        recovery_steps = 300 - (target_step + 13) + 1
        recovery = sum(
            float(r32_window_payment(torch.ones(1), 0.5, recovery_steps, torch.tensor([True])))
            for _ in range(recovery_steps)
        )
        swing = preparation + 1.5 + 0.5 + 2.0 + acceleration
        assert move == pytest.approx(3.0)
        assert swing == pytest.approx(5.0)
        assert recovery + 1.5 == pytest.approx(2.0)
        assert move + swing + recovery + 1.5 + 2.0 == pytest.approx(12.0)

    planned = torch.tensor([150])
    early = sum(float(r32_window_payment(torch.ones(1), 3.0, planned, torch.tensor([True]))) for _ in range(20))
    assert early == pytest.approx(3.0 * 20 / 150)
    assert float(r32_window_payment(torch.ones(1), 3.0, planned, torch.tensor([False]))) == 0.0


def test_r32_action_stability_and_recovery_caps_match_episode_budgets():
    zero = torch.zeros(300, 23)
    assert float(r32_action_step_cost(zero).sum()) == 0.0
    capped = r32_action_step_cost(torch.full_like(zero, 100.0))
    assert float(capped.sum()) == pytest.approx(0.5)
    gravity = torch.tensor([0.0, 0.0, -1.0]).expand(300, -1)
    assert float(r32_stability_step_cost(gravity, torch.full((300,), 0.45)).sum()) == 0.0
    fallen = r32_stability_step_cost(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([0.35]))
    assert float(fallen) == pytest.approx(1.0 / 300)
    distance = torch.tensor([0.0])
    recovery = r32_recovery_score(distance, torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([[0.0, 0.0, -1.0]]))
    assert recovery.item() == pytest.approx(1.0)


def r33_inputs(root=(0.0, 0.0), feet=(0.0, 0.0), previous=0.0, valid=True):
    dtype = torch.float64
    return (
        torch.tensor([root], dtype=dtype),
        torch.tensor([[0.6, 0.0]], dtype=dtype),
        torch.zeros(1, 2, dtype=dtype),
        torch.tensor([feet], dtype=dtype),
        torch.zeros(1, 2, dtype=dtype),
        torch.tensor([previous], dtype=dtype),
        torch.tensor([valid]),
    )


def test_r33_motionless_start_pays_exactly_zero_for_all_three_terms():
    new_b, increment, metrics = r33_common_progress(*r33_inputs())
    distance, velocity = r33_continuous_rewards(
        torch.zeros(1, 2, dtype=torch.float64),
        torch.tensor([[0.6, 0.0]], dtype=torch.float64),
        torch.zeros(1, 2, dtype=torch.float64),
        torch.zeros(1, 2, dtype=torch.float64),
        torch.tensor([True]),
    )
    assert new_b.item() == increment.item() == metrics["common_progress_m"].item() == 0.0
    assert distance.item() == velocity.item() == 0.0


def test_r33_root_lean_without_feet_has_no_progress_but_joint_01_pays_half():
    root_only = r33_common_progress(*r33_inputs(root=(0.1, 0.0)))
    foot_only = r33_common_progress(*r33_inputs(feet=(0.1, 0.0)))
    both = r33_common_progress(*r33_inputs(root=(0.1, 0.0), feet=(0.1, 0.0)))
    assert root_only[1].item() == foot_only[1].item() == 0.0
    assert both[0].item() == pytest.approx(0.1)
    assert (3.0 * both[1] / both[2]["initial_distance_m"]).item() == pytest.approx(0.5)
    full = r33_common_progress(*r33_inputs(root=(0.6, 0.0), feet=(0.8, 0.0)))
    assert full[0].item() == pytest.approx(0.6)
    assert (3.0 * full[1] / full[2]["initial_distance_m"]).item() == pytest.approx(3.0)


def test_r33_maximum_progress_does_not_pay_twice_after_foldback():
    first = r33_common_progress(*r33_inputs(root=(0.1, 0.0), feet=(0.1, 0.0)))
    foldback = r33_common_progress(*r33_inputs(root=(0.05, 0.0), feet=(0.05, 0.0), previous=first[0].item()))
    repeated = r33_common_progress(*r33_inputs(root=(0.1, 0.0), feet=(0.1, 0.0), previous=first[0].item()))
    extension = r33_common_progress(*r33_inputs(root=(0.15, 0.0), feet=(0.15, 0.0), previous=first[0].item()))
    assert foldback[0].item() == pytest.approx(0.1)
    assert foldback[1].item() == repeated[1].item() == 0.0
    assert extension[1].item() == pytest.approx(0.05)


def test_r33_invalid_or_fallen_state_retains_old_progress_without_adding_more():
    first = r33_common_progress(*r33_inputs(root=(0.1, 0.0), feet=(0.1, 0.0)))
    fallen = r33_common_progress(*r33_inputs(root=(0.3, 0.0), feet=(0.3, 0.0), previous=first[0].item(), valid=False))
    later_valid = r33_common_progress(
        *r33_inputs(root=(0.2, 0.0), feet=(0.2, 0.0), previous=fallen[0].item(), valid=True)
    )
    assert fallen[0].item() == pytest.approx(0.1)
    assert fallen[1].item() == 0.0
    assert later_valid[0].item() == pytest.approx(0.2)
    assert later_valid[1].item() == pytest.approx(0.1)


def test_r33_continuous_feedback_is_baseline_subtracted_directional_and_valid_gated():
    root = torch.zeros(1, 2, dtype=torch.float64)
    target = torch.tensor([[0.6, 0.0]], dtype=torch.float64)
    stopped = r33_continuous_rewards(root, target, root, torch.zeros(1, 2, dtype=torch.float64), torch.tensor([True]))
    toward = r33_continuous_rewards(
        root, target, root, torch.tensor([[0.3, 0.0]], dtype=torch.float64), torch.tensor([True])
    )
    away = r33_continuous_rewards(
        root, target, root, torch.tensor([[-0.3, 0.0]], dtype=torch.float64), torch.tensor([True])
    )
    invalid = r33_continuous_rewards(
        torch.tensor([[0.1, 0.0]], dtype=torch.float64),
        target,
        root,
        torch.tensor([[0.3, 0.0]], dtype=torch.float64),
        torch.tensor([False]),
    )
    assert stopped[0].item() == stopped[1].item() == 0.0
    assert toward[1].item() == pytest.approx(0.0027319, abs=2e-6)
    assert away[1].item() == pytest.approx(-0.000740, abs=2e-6)
    assert toward[1].item() > 0 > away[1].item()
    assert invalid[0].item() == invalid[1].item() == 0.0
    moved = r33_continuous_rewards(
        torch.tensor([[0.1, 0.0]], dtype=torch.float64),
        target,
        root,
        torch.zeros(1, 2, dtype=torch.float64),
        torch.tensor([True]),
    )
    assert moved[0].item() > 0


def r34_stability_inputs(
    common_progress=0.10,
    root=(0.0, 0.0),
    target=(0.6, 0.0),
    velocity=(0.20, 0.0),
    angular=(0.0, 0.0, 0.0),
    gravity=(0.0, 0.0, -1.0),
    height=0.67,
    not_fallen=True,
    has_movement_target=True,
):
    dtype = torch.float64
    return (
        torch.tensor([common_progress], dtype=dtype),
        torch.tensor([root], dtype=dtype),
        torch.tensor([target], dtype=dtype),
        torch.tensor([velocity], dtype=dtype),
        torch.tensor([angular], dtype=dtype),
        torch.tensor([gravity], dtype=dtype),
        torch.tensor([height], dtype=dtype),
        torch.tensor([not_fallen]),
        torch.tensor([has_movement_target]),
    )


def test_r34_body_quality_reference_values_and_yaw_exclusion():
    angles = (15.0, 30.0, 45.0)
    gravity = torch.tensor(
        [[0.0, math.sin(math.radians(angle)), -math.cos(math.radians(angle))] for angle in angles],
        dtype=torch.float64,
    )
    quality = r34_body_quality(
        gravity,
        torch.full((3,), 0.67, dtype=torch.float64),
        torch.zeros(3, 3, dtype=torch.float64),
    )
    assert quality["upright"].tolist() == pytest.approx([1.0, math.exp(-0.36), math.exp(-1.44)])
    low_height = r34_body_quality(
        torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64),
        torch.tensor([0.54], dtype=torch.float64),
        torch.zeros(1, 3, dtype=torch.float64),
    )
    assert low_height["height"].item() == pytest.approx(math.exp(-0.25))
    angular = r34_body_quality(
        torch.zeros(3, 3, dtype=torch.float64) + torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64),
        torch.full((3,), 0.67, dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float64),
    )
    assert angular["angular"].tolist() == pytest.approx([1.0, 0.5, 0.2])
    yaw_only = r34_body_quality(
        torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64),
        torch.tensor([0.67], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 100.0]], dtype=torch.float64),
    )
    assert yaw_only["angular"].item() == 1.0


def test_r34_far_motionless_start_has_no_stability_payment():
    move, goal, metrics = r34_continuous_stability(
        *r34_stability_inputs(common_progress=0.0, velocity=(0.0, 0.0))
    )
    assert move.item() == goal.item() == metrics["move_gate"].item() == metrics["goal_gate"].item() == 0.0


def test_r34_zero_distance_stand_control_cannot_collect_at_goal_payment():
    move, goal, metrics = r34_continuous_stability(
        *r34_stability_inputs(
            common_progress=0.0,
            root=(0.6, 0.0),
            velocity=(0.0, 0.0),
            has_movement_target=False,
        )
    )
    assert move.item() == goal.item() == metrics["goal_gate"].item() == 0.0


def test_r34_equal_motion_pays_more_for_higher_body_quality():
    good = r34_continuous_stability(*r34_stability_inputs(height=0.67))
    low = r34_continuous_stability(*r34_stability_inputs(height=0.54))
    assert good[2]["move_gate"].item() == low[2]["move_gate"].item() == 1.0
    assert good[0].item() > low[0].item() > 0.0


def test_r34_continuous_budgets_use_fixed_300_step_denominator():
    moving = [r34_continuous_stability(*r34_stability_inputs(common_progress=0.2, velocity=(0.3, 0.0))) for _ in range(300)]
    at_goal = [
        r34_continuous_stability(
            *r34_stability_inputs(common_progress=0.0, root=(0.6, 0.0), velocity=(0.0, 0.0))
        )
        for _ in range(300)
    ]
    assert sum(item[0].item() for item in moving) == pytest.approx(0.5)
    assert sum(item[1].item() for item in moving) == 0.0
    assert sum(item[0].item() for item in at_goal) == 0.0
    assert sum(item[1].item() for item in at_goal) == pytest.approx(0.5)


def test_r34_continuous_validity_uses_60_degree_boundary_not_r33_45_degrees():
    cases = ((45.0, 0.67, True), (60.0, 0.67, True), (61.0, 0.67, True), (0.0, 0.44, True), (0.0, 0.67, False))
    payments = []
    for angle, height, not_fallen in cases:
        gravity = (0.0, math.sin(math.radians(angle)), -math.cos(math.radians(angle)))
        move, goal, _ = r34_continuous_stability(
            *r34_stability_inputs(
                common_progress=0.2,
                velocity=(0.3, 0.0),
                gravity=gravity,
                height=height,
                not_fallen=not_fallen,
            )
        )
        payments.append((move.item(), goal.item()))
    assert payments[0][0] > 0.0 and payments[1][0] > 0.0
    assert payments[2] == payments[3] == payments[4] == (0.0, 0.0)
