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
    env = NS(cfg=NS(shuttle_mass=0.00519), device="cpu", step_dt=0.02, hit_tail=5.0, sampler=None)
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
