"""Sim-clock boundaries across 300 s, without launching Isaac Sim."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1] / "code"
NAMESPACE = {"torch": torch, "quat_apply_inverse": lambda _quaternion, vector: vector,
             "_CONTROL_DT": 0.02}
for filename, name in (("env.py", "_apply_ball_forces"), ("observations.py", "timeout"),
                       ("player_cfg.py", "_advance_control_clock"), ("player_cfg.py", "_update_command")):
    nodes = [node for node in ast.walk(ast.parse((ROOT / filename).read_text()))
             if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), NAMESPACE)


def clock_cases():
    ticks = torch.arange(0, 12000, dtype=torch.long) * 20
    budget = torch.tensor([.34, .6, 1., 2., 5., 20., 60.])
    deadline = ticks.float()[:, None] * .001 + budget
    end_ticks = ticks[:, None] + (budget / .001).round().long()
    return deadline.flatten(), end_ticks.flatten()


def test_ball_release_fires_on_the_planned_physics_tick_not_the_next_one():
    deadline, end_ticks = clock_cases()
    n = len(deadline)
    emitted = []
    quaternion = torch.zeros(n, 4)
    quaternion[:, 0] = 1
    env = NS(
        device="cpu", physics_dt=.001, deadline=deadline, clock=(end_ticks - 231).float() * .001,
        require_hit=torch.ones(n, dtype=torch.bool), released=torch.zeros(n, dtype=torch.bool),
        command_scored=torch.zeros(n, dtype=torch.bool), strike_target=torch.zeros(n, 3),
        release_offset=torch.zeros(n, 3), release_velocity=torch.zeros(n, 3), previous_ball=torch.zeros(n, 3),
        scene=NS(env_origins=torch.zeros(n, 3)),
        cfg=NS(shuttle_mass=.00519, shuttle_drag_k=.00110, gravity_z=-9.81),
        ball=NS(
            data=NS(root_lin_vel_w=torch.zeros(n, 3), root_quat_w=quaternion),
            write_root_state_to_sim=lambda _state, env_ids: emitted.append(env_ids.clone()),
            permanent_wrench_composer=NS(set_forces_and_torques=lambda **_: None),
        ),
    )
    NAMESPACE["_apply_ball_forces"](env)
    assert not env.released.any() and not emitted
    env.clock = (end_ticks - 230).float() * .001
    NAMESPACE["_apply_ball_forces"](env)
    assert env.released.all() and len(emitted) == 1 and len(emitted[0]) == n
    NAMESPACE["_apply_ball_forces"](env)
    assert len(emitted) == 1


def test_timeout_does_not_miss_the_window_end_or_fire_one_tick_early():
    deadline, end_ticks = clock_cases()
    env = NS(physics_dt=.001, clock=(end_ticks - 1).float() * .001, window_end=deadline,
             episode_length_buf=torch.zeros_like(end_ticks), max_episode_length=15000)
    assert not NAMESPACE["timeout"](env).any()
    env.clock = end_ticks.float() * .001
    assert NAMESPACE["timeout"](env).all()
    env.window_end[:] = torch.inf
    assert not NAMESPACE["timeout"](env).any()
    env.episode_length_buf[:] = env.max_episode_length
    assert NAMESPACE["timeout"](env).all()


def test_player_clock_uses_integer_ticks_and_stays_aligned_over_a_full_episode():
    ticks = torch.zeros(2, dtype=torch.long)
    clock = torch.zeros(2)
    for _ in range(15000):
        NAMESPACE["_advance_control_clock"](ticks, clock, torch.tensor([0]))
    assert ticks.tolist() == [15000, 0]
    assert clock.tolist() == [300.0, 0.0]


def test_player_shot_recovery_tail_finishes_on_the_sixth_control_tick():
    # At this clock value float32 rounds 64.12 upward when added to the hit
    # time, while 3206 * .02 rounds downward. The physics-tick epsilon bridges
    # only this representation error, far below one control step.
    observation = NS(
        side=0,
        holding=torch.tensor([False]),
        active=torch.tensor([True]),
        moving=torch.tensor([False]),
        _begin_return=lambda _env, ids: None,
        hit_seen=torch.tensor([True]),
        own_hit_time=torch.tensor([3200.0 * 0.02]),
        clock=torch.tensor([3206.0 * 0.02]),
    )
    env = NS(
        next_hitter=torch.tensor([0]),
        last_hitter=torch.tensor([1]),
        physics_dt=0.001,
    )
    NAMESPACE["_update_command"](observation, env)
    assert observation.holding.item()
    assert not observation.active.item()
