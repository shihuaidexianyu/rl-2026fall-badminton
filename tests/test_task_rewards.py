"""执行真实任务奖励与逐 tick 接触判定，覆盖准备、违例、持续接触和结算。"""

import ast
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1] / "code"


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


METRICS = load_file("metrics")
NAMESPACE = {"torch": torch, "math": math, "CommandFrontend": load_file("commands").CommandFrontend}
NAMESPACE.update({name: getattr(METRICS, name) for name in (
    "movement_performance_score", "contact_performance_score", "command_performance_score", "strict_episode_success"
)})
for filename, names in (
    ("observations.py", ("fallen", "foot_support")),
    ("env.py", ("_allocate_state", "_judge_ball")),
    ("rewards.py", ("contact_approach_reward", "completed_single_contact", "update_task", "hold_rate")),
):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), NAMESPACE)


def make_env():
    env = NS(cfg=NS(shuttle_mass=0.00519), device="cpu", step_dt=0.02, physics_dt=0.001,
             hit_tail=5.0, sampler=None)
    NAMESPACE["_allocate_state"](env, 1, "cpu")
    ground = NS(data=NS(force_matrix_w=torch.zeros(1, 1, 1, 3)))
    env.scene = NS(env_origins=torch.zeros(1, 3), sensors={"racket_ground_contact_0": ground})
    env.robot = NS(data=NS(
        root_pos_w=torch.tensor([[0., 0., .7]]), root_lin_vel_w=torch.zeros(1, 3),
        root_ang_vel_w=torch.zeros(1, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]]),
        body_pos_w=torch.tensor([[[.5, 0., 1.]]]),
    ))
    env.feet_sensor = NS(data=NS(force_matrix_w=torch.tensor([[[[0., 0., 10.]], [[0., 0., 10.]]]])))
    env.sweet_id = 0
    env.lesson = torch.tensor([5])
    env.lesson_table = NS(**{k: torch.zeros(16, dtype=torch.bool) for k in (
        "direction_required", "magnitude_required", "legal_required"
    )})
    env.strike_target[:] = torch.tensor([.5, 0., 1.])
    env.deadline[:] = 1.
    env.clock[:] = 1.
    env.command_budget[:] = 1.
    env.stable_time[:] = .3
    env.ready_seen[:] = True
    env.planned_commands[:] = 1
    env.issued_commands[:] = 1
    env.hit_commands[:] = 1
    env.previous_potential[:] = 1.
    env.previous_racket_distance[:] = 0
    env.require_hit[:] = True
    env.hit_seen[:] = True
    env.hit_time[:] = 1.
    env.contact_count[:] = 1
    env.hit_event[:] = True
    env.contact_end_event[:] = True
    env.grounded_hit[:] = True
    env.hit_ready[:] = True
    env.target_delta_v[:] = torch.tensor([8., 0., 0.])
    env.measured_impulse[:] = env.target_delta_v * .00519
    return env


def settle(env):
    env.clock[:] = 6.
    env.hit_event.zero_()
    env.contact_end_event.zero_()
    return NAMESPACE["update_task"](env)


def test_prepared_hit_receives_feedback_and_success_after_recovery():
    env = make_env()
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :2], torch.tensor([4., 8.]))
    settle(env)
    assert env.successful_commands.item() == 1
    settle(env)
    assert env.successful_commands.item() == 1  # 不能重复结算


def test_unprepared_unsupported_or_high_serve_cannot_collect_contact_bonuses():
    for flag in ("hit_ready", "grounded_hit", "serve_fault"):
        env = make_env()
        getattr(env, flag)[:] = flag == "serve_fault"
        NAMESPACE["update_task"](env)
        torch.testing.assert_close(env.reward_components[0, :2], torch.zeros(2))
        settle(env)
        assert env.successful_commands.item() == 0
    assert env.reward_components[0, 2] == -4  # 违例在发生步处罚一次
    settle(env)
    assert env.reward_components[0, 2] == -4


def test_later_double_hit_revokes_paid_rewards_once():
    env = make_env()
    NAMESPACE["update_task"](env)
    assert env.reward_components[0, :2].sum() == 12
    env.hit_event.zero_()
    env.contact_end_event.zero_()
    env.double_fault[:] = True
    env.contact_count[:] = 2
    env.clock[:] = 1.04
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components[0, :3], torch.tensor([0., 0., -4.]))
    settle(env)
    torch.testing.assert_close(env.reward_components[0, :4], torch.tensor([0., 0., -4., -4.]))


def test_sustained_contact_is_not_a_completed_hit():
    env = make_env()
    env.contact_open[:] = True
    env.contact_end_event.zero_()
    NAMESPACE["update_task"](env)
    assert env.quality_reward_paid.item() == 0
    settle(env)
    assert env.successful_commands.item() == 0


def test_direction_magnitude_and_legal_conditions_remain_strict():
    for requirement in ("direction_required", "magnitude_required", "legal_required"):
        env = make_env()
        getattr(env.lesson_table, requirement)[5] = True
        if requirement == "direction_required":
            env.measured_impulse[:] = torch.tensor([0., .04, 0.])
        elif requirement == "magnitude_required":
            env.measured_impulse *= 2
        settle(env)
        assert env.successful_commands.item() == 0


def test_timing_boundary_is_symmetric_and_stable_late_in_an_episode():
    for deadline in (1., 120., 299.):
        for offset_ms in (-81, -80, 80, 81):
            env = make_env()
            env.deadline[:] = deadline
            env.hit_time[:] = deadline + offset_ms * env.physics_dt
            env.clock[:] = deadline + env.hit_tail
            NAMESPACE["update_task"](env)
            expected = int(abs(offset_ms) <= 80)
            assert env.successful_commands.item() == expected, (deadline, offset_ms)
            assert env.timely_hit_commands.item() == expected
            assert (env.contact_reward_paid.item() > 0) == bool(expected)


def test_direction_and_magnitude_boundaries_allow_roundoff_but_reject_real_excess():
    for angle in (10., 10.001):
        env = make_env()
        env.lesson_table.direction_required[5] = True
        radians = math.radians(angle)
        env.measured_impulse[:] = env.measured_impulse.norm(dim=-1)[:, None] * torch.tensor(
            [[math.cos(radians), math.sin(radians), 0.]]
        )
        settle(env)
        assert env.successful_commands.item() == int(angle == 10.)
        assert env.direction_hit_commands.item() == int(angle == 10.)
    for scale in (.8, 1.2, .799, 1.201):
        env = make_env()
        env.lesson_table.magnitude_required[5] = True
        env.measured_impulse *= scale
        settle(env)
        expected = int(scale in (.8, 1.2))
        assert env.successful_commands.item() == expected
        assert env.magnitude_hit_commands.item() == expected


def test_position_boundary_allows_world_coordinate_cancellation_but_rejects_excess():
    for x, expected in ((5.9, 1), (5.9001, 0)):
        env = make_env()
        env.hit_position_error[:] = (torch.tensor([x, 0., 1.]) - torch.tensor([5.75, 0., 1.])).norm()
        settle(env)
        assert env.successful_commands.item() == expected
        assert env.positioned_hit_commands.item() == expected


def test_exact_stability_tilt_limit_is_not_rejected_by_acos_roundoff():
    for angle, expected in ((15., 1), (15.001, 0)):
        env = make_env()
        radians = math.radians(angle)
        env.robot.data.projected_gravity_b[:] = torch.tensor([[math.sin(radians), 0., -math.cos(radians)]])
        settle(env)
        assert env.successful_commands.item() == expected


def test_readiness_at_a_long_episode_deadline_uses_the_same_clock_grid():
    env = make_env()
    env.require_hit[:] = False
    env.hit_seen[:] = False
    env.ready_seen[:] = False
    env.stable_time[:] = .28
    env.deadline[:] = torch.tensor(270.) + torch.tensor(5.)
    # One of the many pairs that differ when summed vs multiplied in float32.
    ticks = torch.arange(100000, 299000, 20)
    issued = ticks.float() * .001
    deadlines = issued + 2.
    clock = (ticks + 2000).float() * .001
    index = ((clock - deadlines) > 1e-6).nonzero()[0, 0]
    env.deadline[:] = deadlines[index]
    env.clock[:] = clock[index]
    NAMESPACE["update_task"](env)
    assert env.ready_seen.item()
    assert env.deadline_ready.item()


def trajectory_return(scenario, tail):
    """Controlled physical-state traces; equal stability except specified errors."""
    env = make_env()
    env.hit_tail = tail
    env.deadline[:] = env.command_budget[:] = 2.
    for name in ("hit_seen", "hit_event", "contact_end_event", "hit_ready", "grounded_hit", "ready_seen", "holding"):
        getattr(env, name).zero_()
    env.stable_time.zero_()
    env.contact_count.zero_()
    env.measured_impulse.zero_()
    discounted_return = 0.
    for step in range(1, round((2. + tail + .4) / env.step_dt) + 1):
        time = step * env.step_dt
        env.clock[:] = time
        env.hit_event.zero_()
        env.contact_end_event.zero_()
        env.robot.data.root_lin_vel_w.zero_()
        if scenario == "unprepared" and 1.98 <= time <= 2.:
            env.robot.data.root_lin_vel_w[:, 0] = .3
        if scenario != "miss" and step == 100:
            env.hit_seen[:] = env.hit_event[:] = env.contact_end_event[:] = True
            env.contact_count[:] = 1
            env.hit_time[:] = 2.
            env.hit_ready[:] = scenario != "unprepared"
            env.grounded_hit[:] = True
            env.measured_impulse[:] = env.target_delta_v * env.cfg.shuttle_mass
        if scenario == "net_fault" and step == round((2. + min(tail - .02, 2.)) / env.step_dt):
            env.net_fault[:] = True
        if scenario == "double_hit" and step == 110:
            env.double_fault[:] = True
            env.contact_count[:] = 2
        if scenario == "fall" and step == 110:
            env.robot.data.root_pos_w[:, 2] = .3
        _, fell = NAMESPACE["update_task"](env)
        discounted_return += .999 ** (step - 1) * float(env.step_task_reward[0])
        if fell.item():
            break
    return discounted_return, env.successful_commands.item()


def test_shot_reward_ranking_does_not_pay_failed_contact_for_extra_hold_time():
    for tail in (.6, 5.):
        outcomes = {name: trajectory_return(name, tail) for name in (
            "success", "miss", "unprepared", "net_fault", "double_hit", "fall"
        )}
        assert outcomes["success"][1] == 1
        assert all(outcomes[name][1] == 0 for name in outcomes if name != "success")
        clean_miss = outcomes["miss"][0]
        assert outcomes["success"][0] > clean_miss
        assert outcomes["unprepared"][0] <= clean_miss
        assert outcomes["net_fault"][0] < clean_miss
        assert outcomes["double_hit"][0] < clean_miss
        assert outcomes["fall"][0] < min(value[0] for name, value in outcomes.items() if name != "fall")


def test_strict_hold_metric_starts_after_hit_command_settlement():
    env = make_env()
    env.clock[:] = 1.2
    env.hit_time[:] = 1.
    env.command_scored[:] = False
    env.holding[:] = False
    env.contact_open[:] = False
    NAMESPACE["update_task"](env)
    assert env.holding.item()  # observation mode may recover during the shot tail
    assert env.hold_total_steps.item() == 0

    env.clock[:] = env.deadline + env.hit_tail
    NAMESPACE["update_task"](env)
    assert env.command_scored.item()
    assert env.hold_total_steps.item() == 1
    assert env.hold_good_steps.item() == 1

    # Later idle hold contributes normally; failed contact and clean miss share
    # the same post-settlement denominator.
    env.clock[:] += env.step_dt
    env.hit_seen.zero_()
    env.contact_count.zero_()
    NAMESPACE["update_task"](env)
    assert env.hold_total_steps.item() == 2


def test_recovery_command_does_not_receive_an_unavoidable_failure_penalty():
    env = make_env()
    env.recovery_command[:] = True
    env.require_hit[:] = False
    env.hit_seen[:] = False
    settle(env)
    assert env.reward_components[0, 3] == 0
    assert env.successful_commands.item() == 0


def test_landing_reward_is_immediate_and_not_repeated():
    env = make_env()
    env.legal_return[:] = True
    NAMESPACE["update_task"](env)
    assert env.reward_components[0, 2] == 4
    settle(env)
    assert env.reward_components[0, 2] == 4


def test_reward_breakdown_includes_the_fall_penalty():
    env = make_env()
    env.robot.data.root_pos_w[:, 2] = .3
    NAMESPACE["update_task"](env)
    torch.testing.assert_close(env.reward_components.sum(dim=-1), env.step_task_reward)
    assert env.step_task_reward.item() < -39


def test_physics_contact_edges_count_once_and_flag_double_hit():
    env = make_env()
    env.hit_seen.zero_()
    env.hit_event.zero_()
    env.contact_count.zero_()
    env.released[:] = True
    env.racket_sensor = NS(data=NS(force_matrix_w=torch.tensor([[[[2., 0., 0.]]]])))
    env.ball = NS(data=NS(root_pos_w=torch.tensor([[.5, 0., 1.]]), root_lin_vel_w=torch.zeros(1, 3)))
    env.last_hitter[:] = -1
    env.next_hitter[:] = 0
    NAMESPACE["is_net_fault"] = lambda *_: torch.tensor([False])
    NAMESPACE["is_out_of_bounds"] = lambda *_: torch.tensor([False])
    NAMESPACE["observations"] = NS(foot_support=NAMESPACE["foot_support"])
    env.cfg.court = NS()
    env.physics_dt = .001
    zero = torch.zeros(1, 3)
    for _ in range(3):
        NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.contact_count.item() == 1
    assert env.hit_ready.item()
    assert not env.double_fault.item()
    env.racket_sensor.data.force_matrix_w.zero_()
    NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.contact_end_event.item()
    assert not env.contact_open.item()
    env.racket_sensor.data.force_matrix_w.fill_(2.)
    NAMESPACE["_judge_ball"](env, zero, zero)
    assert env.double_fault.item()
    assert env.rule_resolved.item()
