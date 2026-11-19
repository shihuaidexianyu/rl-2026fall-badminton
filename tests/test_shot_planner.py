"""Pure-torch numerical tests for the hard-coded high-level shot planner."""

import math

import torch
from badmintonlab_game.skill import ballistics as B
from badmintonlab_game.skill import feeder
from badmintonlab_game.skill import shot_planner as P


def test_candidate_prediction_matches_reference_integrator():
    torch.manual_seed(4)
    pos = torch.tensor([[2.5, 0.3, 1.8], [3.0, -0.5, 2.0]])
    vel = torch.tensor([[-5.0, -0.2, 2.5], [-6.0, 0.1, 3.0]])
    cfg = P.ShotPlannerCfg(hit_time_s=(0.4, 1.2))
    positions, velocities, times = P.predict_candidate_states(pos, vel, cfg)
    assert positions.shape == (2, 41, 3) and velocities.shape == (2, 41, 3)
    for index in (0, 10, 40):
        expected = feeder.flight_position(pos, vel, times[index].expand(2), dt=cfg.integration_dt_s)
        assert torch.allclose(positions[:, index], expected, atol=1e-6)
    assert torch.isfinite(velocities).all()


def test_contact_solver_reconstructs_outgoing():
    incoming = torch.tensor([[-4.0, 0.3, -5.0], [0.0, 0.0, -4.36]])
    outgoing = torch.tensor([[6.0, -0.5, 4.8], [6.3687, 0.0, 4.8415]])
    hit = torch.tensor([[-2.0, 0.0, 1.0], [-2.55, 0.0, 0.95]])
    cfg = P.ShotPlannerCfg()
    result = P.solve_contact_state(hit, incoming, outgoing, cfg)
    assert torch.allclose(result["contact_predicted_outgoing"], outgoing, atol=1e-4)
    assert torch.allclose(result["racket_normal"].norm(dim=-1), torch.ones(2), atol=1e-6)
    # The sweet spot sits one (radius + clearance) behind the ball centre, on the incoming side of the face.
    offset = cfg.ball_radius_m + cfg.contact_clearance_m
    assert torch.allclose(result["racket_position"], hit - offset * result["racket_normal"], atol=1e-6)
    tangent = result["racket_velocity"] - (
        (result["racket_velocity"] * result["racket_normal"]).sum(dim=-1, keepdim=True) * result["racket_normal"]
    )
    assert tangent.norm(dim=-1).max() < 1e-5


def test_normal_gain_matches_measured_racket_collision():
    """The gain must come from the measured finite-mass collision, not the infinite-racket 1+e."""
    cfg = P.ShotPlannerCfg()
    measured_gain = 1.6588
    elastic = (1.0 + cfg.restitution) * cfg.effective_mass_kg / (cfg.effective_mass_kg + cfg.ball_mass_kg)
    assert abs(elastic - measured_gain) < 0.01
    inelastic = cfg.effective_mass_kg / (cfg.effective_mass_kg + cfg.ball_mass_kg)
    assert abs(inelastic - 0.954) < 0.01

    # A fast head-on contact is solved with the measured gain, so the closing speed exceeds dv/(1+e).
    incoming = torch.zeros((1, 3))
    outgoing = torch.tensor([[-20.0, 0.0, 0.0]])
    result = P.solve_contact_state(torch.tensor([[0.0, 0.0, 1.0]]), incoming, outgoing, cfg)
    assert abs(float(result["contact_closing_speed"][0]) - 20.0 / elastic) < 1e-3
    assert float(result["racket_speed"][0]) > 20.0 / (1.0 + cfg.restitution)

    # Below the PhysX bounce threshold the pair gains no restitution at all.
    slow_out = torch.tensor([[-0.02, 0.0, 0.0]])
    slow = P.solve_contact_state(torch.tensor([[0.0, 0.0, 1.0]]), incoming, slow_out, cfg)
    assert abs(float(slow["contact_closing_speed"][0]) - 0.02 / inelastic) < 1e-5


def assert_valid_plan(ball_pos, ball_vel, robot, landing, plan, cfg):
    assert plan["feasible"].all(), {k: v for k, v in plan.items() if k.endswith("feasible")}
    for i in range(len(robot)):
        reproduced = feeder.flight_position(
            ball_pos[i : i + 1], ball_vel[i : i + 1], plan["hit_time"][i : i + 1], dt=cfg.integration_dt_s
        )
        assert torch.allclose(reproduced, plan["hit_point"][i : i + 1], atol=2e-4)
    offset = torch.tensor(cfg.stance_offset_xy)
    assert torch.allclose(plan["move_target"], plan["hit_point"][:, :2] + offset, atol=1e-4)
    assert torch.allclose(plan["contact_predicted_outgoing"], plan["outgoing_velocity"], atol=1e-3)
    flight = B.predict_flight(plan["hit_point"], plan["outgoing_velocity"])
    assert flight["landed"].all()
    assert (flight["net_z"] > 1.55).all()
    assert (flight["land"][:, :2] - landing).norm(dim=-1).max() < cfg.landing_tolerance


def test_serve_drop_is_planned_with_same_terminal_interface():
    cfg = P.ShotPlannerCfg()
    ball_pos = torch.tensor([[-2.55, 0.0, 2.2], [-2.55, 0.4, 2.2]])
    ball_vel = torch.zeros((2, 3))
    # The serve stance is the reference sweet-spot position, i.e. the ball plus the stance offset.
    robot = ball_pos[:, :2] + torch.tensor(cfg.stance_offset_xy)
    landing = torch.tensor([[3.5, 0.0], [3.5, -0.4]])
    plan = P.plan_shot(ball_pos, ball_vel, robot, landing, cfg)
    assert_valid_plan(ball_pos, ball_vel, robot, landing, plan, cfg)
    assert ((plan["hit_time"] - 0.52).abs() <= 0.10).all()
    assert ((plan["hit_point"][:, 2] - 0.95).abs() <= 0.15).all()
    assert (plan["racket_speed"] > 0).all()
    assert not any("trajectory" in key for key in plan)


def test_unreachable_ball_is_reported_infeasible():
    """A ball far from the robot within the short flight window cannot be intercepted."""
    cfg = P.ShotPlannerCfg()
    ball_pos = torch.tensor([[-2.55, 0.0, 2.2]])
    ball_vel = torch.zeros((1, 3))
    robot = torch.tensor([[-4.2, 0.0]])  # 1.65 m from the serve stance
    landing = torch.tensor([[3.5, 0.0]])
    plan = P.plan_shot(ball_pos, ball_vel, robot, landing, cfg)
    assert not plan["feasible"].item()
    assert not plan["intercept_feasible"].item()


def test_return_plan_selects_reachable_intercept_and_legal_outgoing():
    cfg = P.ShotPlannerCfg(hit_height=(0.85, 1.25), outgoing_flight_times_s=(0.9, 1.1, 1.3, 1.5))
    robot = torch.tensor([[-4.0, 0.5], [-3.0, -1.0], [-5.5, 2.0], [-2.0, 0.0]])
    feed = feeder.sample_feed(robot, "2a", generator=torch.Generator().manual_seed(11))
    # A mid-court return keeps every row inside the physical racket-speed budget; asking a deep-corner
    # contact to land cross-court in 1.5 s needs more than max_racket_speed and is covered below.
    landing = torch.stack((torch.full((4,), 3.0), -feed["target"][:, 1] * 0.5), -1)
    plan = P.plan_shot(feed["start"], feed["velocity"], robot, landing, cfg)
    assert_valid_plan(feed["start"], feed["velocity"], robot, landing, plan, cfg)
    assert (plan["required_move_speed"] <= cfg.max_move_speed + 1e-6).all()
    assert (plan["incoming_velocity"][:, 2] < 0).all()
    assert (plan["racket_speed"] <= cfg.max_racket_speed).all()


def test_planner_prefers_the_lowest_racket_speed_shot():
    """A longer flight time arcs the same landing point with less racket speed; the planner must pick it."""
    incoming = torch.tensor([[-1.6, 0.1, -5.9]]).expand(1, 3)
    hit = torch.tensor([[-5.887, 2.035, 0.959]])
    landing = torch.tensor([[4.0, -0.5]])
    speeds = {}
    for flight in (1.0, 1.3, 1.6, 2.0):
        cfg = P.ShotPlannerCfg(outgoing_flight_times_s=(flight,))
        result = P.solve_outgoing(hit, landing, incoming, cfg)
        speeds[flight] = float(result["predicted_racket_speed"][0]) if result["outgoing_feasible"].item() else math.inf
    best_flight = min(speeds, key=speeds.get)

    cfg = P.ShotPlannerCfg(outgoing_flight_times_s=(1.0, 1.3, 1.6, 2.0))
    chosen = P.solve_outgoing(hit, landing, incoming, cfg)
    assert chosen["outgoing_feasible"].item()
    assert abs(float(chosen["outgoing_flight_time"][0]) - best_flight) < 1e-4
    assert float(chosen["predicted_racket_speed"][0]) <= min(speeds.values()) + 1e-4


def test_deep_corner_cross_court_reports_racket_speed_limit():
    """A physically impossible shot must be refused rather than silently planned."""
    cfg = P.ShotPlannerCfg(outgoing_flight_times_s=(0.5, 0.6, 0.7, 0.8))
    hit = torch.tensor([[-5.887, 2.035, 0.959]])
    incoming = torch.tensor([[-27.8761, 2.2454, 20.4515]])
    result = P.solve_outgoing(hit, torch.tensor([[4.0, -0.5]]), incoming, cfg)
    assert not result["outgoing_feasible"].item()
    assert math.isinf(float(result["outgoing_cost"][0]))


def test_impossible_ball_and_contact_speed_fail_explicitly():
    cfg = P.ShotPlannerCfg()
    ball_pos = torch.tensor([[0.5, 0.0, 0.05]])
    ball_vel = torch.tensor([[1.0, 0.0, -1.0]])
    robot = torch.tensor([[-3.0, 0.0]])
    landing = torch.tensor([[3.5, 0.0]])
    plan = P.plan_shot(ball_pos, ball_vel, robot, landing, cfg)
    assert not plan["feasible"].item()

    incoming = torch.zeros((1, 3))
    outgoing = torch.tensor([[100.0, 0.0, 0.0]])
    contact = P.solve_contact_state(torch.zeros((1, 3)), incoming, outgoing, cfg)
    assert float(contact["racket_speed"][0]) > cfg.max_racket_speed


def test_outgoing_rejects_net_fault():
    cfg = P.ShotPlannerCfg()
    hit = torch.tensor([[-0.6, 0.0, 0.9]])
    target = torch.tensor([[0.8, 0.0]])
    incoming = torch.tensor([[0.0, 0.0, -4.0]])
    result = P.solve_outgoing(hit, target, incoming, cfg)
    # A very short cross-court target may be physically solvable, but every selected plan must satisfy the checks.
    if result["outgoing_feasible"].item():
        assert result["predicted_net_z"].item() >= 1.524 + cfg.net_clearance
        assert result["landing_error"].item() <= cfg.landing_tolerance
    else:
        assert math.isinf(result["outgoing_cost"].item())
