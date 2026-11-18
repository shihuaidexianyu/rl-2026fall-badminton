"""Unit tests for the pure-torch skill modules (no Isaac Sim required)."""

import math

import pytest
import torch
from badmintonlab_game.skill import contract as C
from badmintonlab_game.skill import obs_layout as L
from badmintonlab_game.skill import s1b


def make_contract():
    default = torch.tensor([0.0, 0.5, -0.2])
    scale = torch.tensor([1.0, 2.0, 0.5])
    lo = torch.tensor([-1.0, 0.0, -0.5])
    hi = torch.tensor([1.0, 1.0, 0.5])
    return C.ActionContract(default, scale, lo, hi)


def test_clock_and_delay_steps():
    assert C.PHYSICS_DT * C.DECIMATION == pytest.approx(C.POLICY_DT)
    assert C.delay_steps(0.001) == (10, 40)
    assert C.delay_steps(0.005) == (2, 8)


def test_action_contract_round_trip_inside_limits():
    c = make_contract()
    a_raw = torch.tensor([[0.3, 0.1, 0.2]])
    q_target, a_sent = c(a_raw)
    assert torch.allclose(q_target, c.default_q + c.scale * a_raw)
    assert torch.allclose(a_sent, a_raw)


def test_action_contract_clips_and_reports_sent_action():
    c = make_contract()
    a_raw = torch.tensor([[5.0, -5.0, 0.0]])
    q_target, a_sent = c(a_raw)
    assert torch.allclose(q_target, torch.tensor([[1.0, 0.0, -0.2]]))
    # official mapping of a_sent reproduces the clipped target exactly
    assert torch.allclose(c.default_q + c.scale * a_sent, q_target)
    assert not torch.allclose(a_sent, a_raw)


def test_soft_limit_excess_uses_measured_angles():
    c = make_contract()
    q = torch.tensor([[1.2, 0.5, -0.7]])
    excess = c.soft_limit_excess(q)
    assert torch.allclose(excess, torch.tensor([[0.1, 0.0, 0.2]]))


def test_heading_frame_round_trip():
    yaw = torch.tensor([0.3, -2.0])
    v = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.1, 0.0]])
    h = C.world_to_heading(v, yaw)
    assert torch.allclose(C.heading_to_world(h, yaw), v, atol=1e-6)
    assert torch.allclose(h[:, 2], v[:, 2])
    # a vector along the heading maps to +x
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
    assert torch.allclose(C.world_to_heading(fwd, yaw), torch.tensor([[1.0, 0.0], [1.0, 0.0]]), atol=1e-6)


def test_yaw_from_quat():
    yaw = torch.tensor([0.7])
    quat = torch.stack((torch.cos(yaw / 2), torch.zeros(1), torch.zeros(1), torch.sin(yaw / 2)), -1)
    assert C.yaw_from_quat(quat) == pytest.approx(0.7, abs=1e-6)


def test_observation_dims_and_slices():
    assert L.ACTOR_DIM == 203 and L.CRITIC_DIM == 222
    widths = [s.stop - s.start for s in L.ACTOR_SLICES.values()]
    assert sum(widths) == 203
    proprio = sum(
        L.ACTOR_FIELDS[k] for k in ("root_height", "gravity_b", "lin_vel_h", "ang_vel_b", "q_rel", "qd", "last_a_sent")
    )
    history = sum(L.ACTOR_FIELDS[k] for k in L.ACTOR_FIELDS if k.startswith("hist"))
    ball = sum(
        L.ACTOR_FIELDS[k] for k in ("racket_pos_h", "racket_vel_h", "racket_normal_h", "ball_pos_h", "ball_vel_h")
    )
    command = sum(L.ACTOR_FIELDS[k] for k in L.ACTOR_FIELDS if k.startswith("cmd_"))
    assert (proprio, history, ball, command) == (79, 92, 15, 17)


def test_pack_rejects_wrong_width():
    parts = {name: torch.zeros(2, width) for name, width in L.ACTOR_FIELDS.items()}
    assert L.pack_actor(parts).shape == (2, 203)
    parts["qd"] = torch.zeros(2, 22)
    with pytest.raises(ValueError):
        L.pack_actor(parts)


def test_command_fields_zero_inactive_and_clamp_tau():
    n = 3
    fields = L.command_fields(
        target_pos_h=torch.ones(n, 2),
        heading_err=torch.zeros(n),
        vel_h=torch.ones(n, 2),
        time_left=torch.full((n,), 20.0),
        intercept_h=torch.ones(n, 3),
        out_dir_h=torch.ones(n, 3),
        tau_hit=torch.tensor([-1.0, 0.5, 9.0]),
        mode=torch.tensor([0, 1, 2]),
        move_active=torch.tensor([True, False, True]),
        strike_active=torch.tensor([False, True, True]),
    )
    assert torch.all(fields["cmd_target_pos_h"][1] == 0)
    assert torch.all(fields["cmd_intercept_h"][0] == 0)
    assert torch.allclose(fields["cmd_tau_hit"][1:, 0], torch.tensor([0.5, 2.0]))
    assert fields["cmd_time_left"][0, 0] == pytest.approx(L.TIME_LEFT_MAX)
    assert torch.equal(fields["cmd_mode"].argmax(-1), torch.tensor([0, 1, 2]))


def test_serve_height_fault_applies_to_the_serve_only():
    z = torch.tensor([1.10, 1.20, 1.20, 1.29])
    is_serve = torch.tensor([True, True, False, False])
    fault = C.serve_height_fault(z, is_serve)
    # official play: only the rally's first stroke is height-limited; a high return is legal
    assert fault.tolist() == [False, True, False, False]


def test_receive_keeps_move_and_strike_commands():
    # rows: footwork (move), serve (strike, fixed stance), receive (strike while moving to the stance)
    mode = torch.tensor([L.MODE_MOVE, L.MODE_STRIKE, L.MODE_STRIKE])
    has_target = torch.tensor([True, False, True])
    move, strike = L.subcommand_masks(mode, has_target)
    assert move.tolist() == [True, False, True]
    assert strike.tolist() == [False, True, True]
    n = 3
    fields = L.command_fields(
        target_pos_h=torch.full((n, 2), 0.8),
        heading_err=torch.full((n,), 0.3),
        vel_h=torch.full((n, 2), 0.15),
        time_left=torch.full((n,), 1.2),
        intercept_h=torch.full((n, 3), 0.4),
        out_dir_h=torch.full((n, 3), 0.5),
        tau_hit=torch.full((n,), 1.3),
        mode=mode,
        move_active=move,
        strike_active=strike,
    )
    receive = {k: v[2] for k, v in fields.items()}
    for name in ("cmd_target_pos_h", "cmd_vel_h", "cmd_time_left", "cmd_intercept_h", "cmd_out_dir_h", "cmd_tau_hit"):
        assert torch.all(receive[name] != 0), name
    assert receive["cmd_mode"].argmax().item() == L.MODE_STRIKE
    # the serve still sees no move fields; footwork still sees no strike fields
    assert torch.all(fields["cmd_target_pos_h"][1] == 0) and torch.all(fields["cmd_time_left"][1] == 0)
    assert torch.all(fields["cmd_intercept_h"][0] == 0) and torch.all(fields["cmd_tau_hit"][0] == 0)


def test_history_reset_fill_and_order():
    h = L.ProprioHistory(2, "cpu")
    q0 = torch.full((2, 23), 0.1)
    h.reset(torch.tensor([0, 1]), q0, torch.zeros(2, 23))
    assert torch.allclose(h.q, q0.expand(2, 2, 23))
    h.push(torch.full((2, 23), 0.2), torch.full((2, 23), 1.0))
    f = h.fields()
    assert torch.allclose(f["hist1_q_rel"], torch.full((2, 23), 0.2))
    assert torch.allclose(f["hist2_q_rel"], q0)
    # resetting env 1 leaves env 0 untouched
    h.reset(torch.tensor([1]), torch.full((1, 23), -0.3), torch.zeros(1, 23))
    assert torch.allclose(h.q[0, 0], torch.full((23,), 0.2))
    assert torch.allclose(h.q[:, 1], torch.full((2, 23), -0.3))


def test_s1b_time_budget_matches_original_formula():
    d = torch.tensor([0.3, 1.0, 2.0])
    ref = s1b.motion_reference(d)
    expected = torch.where(d <= 1.5, 2 * torch.sqrt(d / 6), d / 3 + 0.5) + 0.34
    assert torch.allclose(ref, expected)
    tight = s1b.time_budget(d, torch.zeros(3, dtype=torch.long), torch.zeros(3))
    assert torch.allclose(tight, torch.ceil(expected * 1.05 / 0.02) * 0.02)


def test_s1b_points_and_targets_stay_in_half_court():
    torch.manual_seed(0)
    start, cell = s1b.points(4096, "cpu")
    lo = torch.tensor((s1b.BOUNDS[0], s1b.BOUNDS[2]))
    hi = torch.tensor((s1b.BOUNDS[1], s1b.BOUNDS[3]))
    assert torch.all(start >= lo) and torch.all(start <= hi)
    target, recovery = s1b.targets(start, s1b.DISTANCE[1], lower=s1b.DISTANCE[0])
    assert not recovery.any()
    assert torch.all(target >= lo - 1e-6) and torch.all(target <= hi + 1e-6)
    dist = (target - start).norm(dim=-1)
    assert dist.min() >= 0.1 - 1e-6 and dist.max() <= 2.0 + 1e-5


def test_s1b_stability_rule():
    ok = s1b.stable_now(
        torch.tensor([0.1, 0.3, 0.1]),
        torch.tensor([0.1, 0.1, 0.1]),
        torch.tensor([0.1, 0.1, 0.1]),
        torch.tensor([-1.0, -1.0, -math.cos(math.radians(20))]),
        torch.tensor([True, True, True]),
        torch.tensor([False, False, False]),
    )
    assert ok.tolist() == [True, False, False]


def test_s1b_summary_and_gate():
    nan = float("nan")
    rows = torch.tensor(
        [
            # d0, dmin, dend, budget, air, land, speed, ready, fell, stable, bearing, travel, elapsed
            [1.0, 0.1, 0.1, 2.0, 0.5, 4, 0.5, 1, 0, 1, 0, 0.7, 1.5],
            [1.5, 0.1, 0.1, 2.5, 0.5, 5, 0.6, 1, 0, 1, 90, 0.8, 1.9],
            [0.2, 0.1, 0.2, 1.0, 0.0, 0, 0.0, 1, 0, nan, 0, 0.0, 0.02],
        ]
    )
    out = s1b.summarize(rows)
    assert out["commands"] == 3
    assert out["travel_speed"] == pytest.approx(0.75)  # elapsed <= 0.05 s excluded
    assert out["deadline_stable_denominator"] == 2
    assert out["acceptance"]["passed"]
