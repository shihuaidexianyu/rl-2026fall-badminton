"""Destination changes must remain independent of local new-data gait features."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.gait_goal_features import (
    LEG_INDICES,
    goal_motion_step,
    local_motion_features,
    prior_gate,
    reference_motion_features,
    sample_goal_offsets,
    summarize_goal_motion,
)


def test_goal_offsets_cover_real_front_side_and_back_with_correct_distance():
    torch.manual_seed(61424)
    offsets = sample_goal_offsets(1000, .4, 1., "cpu")
    assert (offsets.norm(dim=-1) >= .4-1e-6).all()
    assert (offsets.norm(dim=-1) <= 1.+1e-6).all()
    for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        assert ((offsets[:, 0]*x > 0) & (offsets[:, 1]*y > 0)).any()
    for direction, axis in (("front", [1., 0.]), ("left", [0., 1.]),
                            ("right", [0., -1.]), ("back", [-1., 0.])):
        point = sample_goal_offsets(3, .8, .8, "cpu", direction)
        torch.testing.assert_close(point, torch.tensor(axis).expand(3, 2)*.8, atol=1e-6, rtol=0)


def test_stopping_cannot_receive_a_locomotion_prior_reward():
    distance = torch.tensor([0., .2, .25, .35, .45, 1., 1.])
    moving = torch.tensor([True, True, True, True, True, True, False])
    torch.testing.assert_close(prior_gate(distance, moving), torch.tensor([0., 0., 0., .5, 1., 1., 0.]))


def test_prior_uses_only_local_legs_and_does_not_encode_reference_root_translation():
    assert len(LEG_INDICES) == 12
    reference = {
        "joint_pos": torch.randn(3, 23), "joint_vel": torch.randn(3, 23),
        "root_quat": torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1),
        "root_pos": torch.tensor([[0., 0., .7]]).repeat(3, 1),
        "feet_local": torch.randn(3, 2, 3),
    }
    features = reference_motion_features(reference)
    assert features.shape == (3, 34)
    torch.testing.assert_close(features[:, 24:27], torch.tensor([[0., 0., -1.]]).repeat(3, 1))
    reference["root_pos"][:, :2] += 500.
    reference["joint_pos"][:, :3] += 10.  # head and shoulders are not leg motion
    torch.testing.assert_close(reference_motion_features(reference), features)
    direct = local_motion_features(reference["joint_pos"], reference["joint_vel"], features[:, 24:27],
                                   reference["root_pos"][:, 2], reference["feet_local"])
    torch.testing.assert_close(direct, features)


def test_bad_goal_and_fade_parameters_fail_before_training():
    with pytest.raises(ValueError):
        sample_goal_offsets(3, 1., .4, "cpu")
    with pytest.raises(ValueError):
        sample_goal_offsets(3, .4, 1., "cpu", "guess")
    with pytest.raises(ValueError):
        prior_gate(torch.ones(2), torch.ones(2, dtype=torch.bool), .5, .2)
    with pytest.raises(ValueError):
        sample_goal_offsets(3, .4, float("inf"), "cpu")


def test_movement_diagnostics_exclude_wait_settle_hold_scored_and_past_deadline():
    distance = torch.tensor([.8, .8, .2, .8, .8, .8, .8])
    issued = torch.tensor([1, 0, 1, 1, 1, 1, 1])
    clock = torch.tensor([1., 1., 1., 1., 1., 2.01, 2.])
    deadline = torch.full((7,), 2.)
    holding = torch.tensor([False, False, False, True, False, False, False])
    scored = torch.tensor([False, False, False, False, True, False, False])
    sums = goal_motion_step(distance, issued, clock, deadline, holding, scored,
                            torch.ones(7, 3), torch.ones(7, 2, 3), torch.ones(7, 2, dtype=torch.bool))
    torch.testing.assert_close(sums["moving_steps"], torch.tensor([1., 0., 0., 0., 0., 0., 1.]))
    metrics = summarize_goal_motion(sums, .02)
    torch.testing.assert_close(metrics["moving_duration_s"], sums["moving_steps"]*.02)
    for value in metrics.values():
        assert torch.isfinite(value).all()
        assert (value[1:6] == 0).all()


def test_grounded_speed_uses_contact_samples_and_support_uses_movement_steps():
    # Three moving steps: single support, double support, flight. A fourth holding
    # step has huge velocities and must change none of these diagnostics.
    sums = goal_motion_step(
        torch.ones(4), torch.ones(4), torch.zeros(4), torch.ones(4),
        torch.tensor([False, False, False, True]), torch.zeros(4, dtype=torch.bool),
        torch.tensor([[3., 4., 90.], [0., 2., 90.], [0., 0., 90.], [100., 100., 100.]]),
        torch.tensor([[[1., 0., 90.], [80., 0., 90.]],
                      [[3., 0., 90.], [0., 5., 90.]],
                      [[70., 0., 90.], [80., 0., 90.]],
                      [[100., 0., 90.], [100., 0., 90.]]]),
        torch.tensor([[True, False], [True, True], [False, False], [True, True]]),
    )
    # Treat the four rows as consecutive samples for a single environment.
    metrics = summarize_goal_motion({name: value.sum().unsqueeze(0) for name, value in sums.items()}, .02)
    expected = {
        "moving_steps": 3., "moving_duration_s": .06,
        "moving_grounded_contact_samples": 3., "moving_grounded_foot_speed_m_s": 3.,
        "moving_root_speed_m_s": 7./3,
        "moving_single_support_fraction": 1./3, "moving_double_support_fraction": 1./3,
    }
    for name, value in expected.items():
        torch.testing.assert_close(metrics[name], torch.tensor([value]))


def test_double_support_sliding_is_visible_without_single_support():
    sums = goal_motion_step(
        torch.ones(1), torch.ones(1), torch.zeros(1), torch.ones(1),
        torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
        torch.tensor([[.4, 0., 0.]]), torch.tensor([[[.4, 0., 0.], [.4, 0., 0.]]]),
        torch.ones(1, 2, dtype=torch.bool),
    )
    metrics = summarize_goal_motion(sums, .02)
    torch.testing.assert_close(metrics["moving_grounded_foot_speed_m_s"], torch.tensor([.4]))
    torch.testing.assert_close(metrics["moving_single_support_fraction"], torch.zeros(1))
    torch.testing.assert_close(metrics["moving_double_support_fraction"], torch.ones(1))


def goal_methods(base_class, names):
    """Execute production methods with a fake parent, avoiding Isaac imports."""
    path = Path(__file__).resolve().parents[1]/"code/gait_goal.py"
    source = ast.parse(path.read_text())
    original = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "GaitGoalEnv")
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in methods} == set(names)
    extracted = ast.ClassDef(name="ProductionGoal", bases=[ast.Name(id="Base", ctx=ast.Load())],
                             keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[extracted], type_ignores=[]))
    namespace = {"Base": base_class, "torch": torch, "sample_goal_offsets": sample_goal_offsets,
                 "summarize_goal_motion": summarize_goal_motion}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["ProductionGoal"]


def test_actual_goal_command_replaces_parent_budget_category_target_and_recovery_counts():
    class Parent:
        def _reveal_commands(self):
            ids = ((self.clock >= self.next_command_time-self.physics_dt*.1)
                   & (self.issued_commands < self.planned_commands)).nonzero().flatten()
            self.command_budget[ids] = 1.5
            self.budget_category[ids] = 2  # A real parent draw belongs to its old target/time contract.
            self.stand_target[ids] = 42.
            self.recovery_command[ids] = True
            self.recovery_commands[ids] += 1
            self.recovery_command_slots[ids, self.issued_commands[ids]] += 1
            self.issued_commands[ids] += 1
            self.next_command_time[ids] = torch.inf

    goal = goal_methods(Parent, {"_reveal_commands"})()
    goal.device, goal.physics_dt = "cpu", .001
    goal.cfg = SimpleNamespace(goal_distance=(.8, .8), goal_direction="left", goal_budget_s=12., goal_hold_s=1.)
    goal.clock = torch.tensor([.4, .2, 1.])
    goal.next_command_time = torch.tensor([.4, .4, .4])
    goal.issued_commands, goal.planned_commands = torch.tensor([0, 0, 1]), torch.ones(3, dtype=torch.long)
    goal.robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[7., 3., .7], [0., 0., .7], [0., 0., .7]])))
    goal.scene = SimpleNamespace(env_origins=torch.tensor([[10., 2., 0.], [0., 0., 0.], [0., 0., 0.]]))
    for name in ("command_budget", "initial_distance", "previous_potential", "command_issue", "deadline", "window_end"):
        setattr(goal, name, torch.full((3,), -7.))
    goal.budget_category = torch.ones(3, dtype=torch.long)
    goal.stand_target, goal.strike_target = torch.zeros(3, 2), torch.zeros(3, 3)
    goal.recovery_command = torch.zeros(3, dtype=torch.bool)
    goal.recovery_commands = torch.zeros(3, dtype=torch.long)
    goal.recovery_command_slots = torch.zeros(3, 3, dtype=torch.long)
    sent = []
    goal._send = lambda ids: sent.append((ids.clone(), goal.stand_target[ids].clone(), goal.deadline[ids].clone()))
    goal._reveal_commands()
    assert len(sent) == 1 and sent[0][0].tolist() == [0]
    torch.testing.assert_close(goal.stand_target[0], torch.tensor([-3., 1.8]))
    torch.testing.assert_close(sent[0][1][0], goal.stand_target[0])
    assert float(goal.command_budget[0]) == 12.
    assert float(goal.deadline[0]) == pytest.approx(12.4)
    assert float(goal.window_end[0]) == pytest.approx(13.7)
    assert goal.budget_category.tolist() == [0, 1, 1]
    assert goal.issued_commands.tolist() == [1, 0, 1]
    assert not goal.recovery_command.any() and not goal.recovery_commands.any()
    assert not goal.recovery_command_slots.any()
    assert goal.command_budget[1:].tolist() == [-7., -7.]
    # No new command means no accidental category or target mutation.
    goal._reveal_commands()
    assert len(sent) == 1 and goal.budget_category.tolist() == [0, 1, 1]


def test_actual_goal_episode_log_publishes_raw_matching_denominators_before_aggregation():
    class Parent:
        def _episode_log(self, ids, success, fell):
            return {"Pipeline/count/episodes": torch.tensor(len(ids))}

    goal = goal_methods(Parent, {"_episode_log", "goal_motion_metrics"})()
    goal.step_dt = .02
    goal.robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor(
        [[.1, 0., .7], [.2, 0., .7], [2., 0., .7], [999., 0., .7]])))
    goal.scene = SimpleNamespace(env_origins=torch.zeros(4, 3))
    goal.stand_target = torch.zeros(4, 2)
    goal.issued_commands = torch.tensor([1, 1, 0, 1])
    goal.initial_distance = torch.tensor([.5, 1., 0., 999.])
    goal.ready_seen = torch.tensor([True, False, True, True])
    goal.deadline_ready = torch.tensor([False, True, True, True])
    goal.goal_slip_sum, goal.goal_slip_steps = torch.tensor([1., 9., 2., 999.]), torch.tensor([2., 18., 1., 999.])
    goal.goal_motion_sums = {
        "moving_steps": torch.tensor([2., 8., 0., 999.]),
        "root_speed_sum": torch.tensor([1., 6., 0., 999.]),
        "grounded_foot_speed_sum": torch.tensor([.2, 3., 0., 999.]),
        "grounded_contact_samples": torch.tensor([2., 12., 0., 999.]),
        "single_support_steps": torch.tensor([2., 4., 0., 999.]),
        "double_support_steps": torch.tensor([0., 4., 0., 999.]),
    }
    log = goal._episode_log(torch.tensor([0, 1, 2]), torch.zeros(4, dtype=torch.bool),
                            torch.tensor([False, False, True, False]))
    expected = {
        "issued_episodes": 2., "pre_command_falls": 1., "initial_distance_sum": 1.5,
        "final_distance_sum": .3, "arrived_before_deadline": 1., "deadline_stable": 1.,
        "grounded_speed_sum": 12., "grounded_samples": 21., "moving_steps": 10.,
        "root_speed_sum": 7., "moving_grounded_speed_sum": 3.2, "moving_grounded_samples": 14.,
        "single_support_steps": 6., "double_support_steps": 4., "moving_episodes": 2., "moving_duration_sum": .2,
    }
    for name, value in expected.items():
        assert float(log[f"Goal/count/{name}"]) == pytest.approx(value), name
