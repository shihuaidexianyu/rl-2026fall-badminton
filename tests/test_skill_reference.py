"""Pure-torch tests for the serve reference, ballistics and kinematics (no Isaac Sim)."""

import math
from pathlib import Path

import pytest
import torch
from badmintonlab_game.skill import ballistics as B
from badmintonlab_game.skill.kinematics import T1Kinematics, grounded_root_height
from badmintonlab_game.skill.swing_reference import check_reference, default_q, fall_time, load_reference

REF = (
    Path(__file__).resolve().parents[1]
    / "source/badmintonlab_game/badmintonlab_game/skill/data/serve_reference_z095.json"
)


def test_fall_time_matches_rk4_flight():
    t, v = fall_time(0.95)
    _, t_b = B.time_to_height(torch.tensor([[0.0, 0.0, 2.2]]), torch.zeros(1, 3), 0.95, dt=0.001)
    assert t == pytest.approx(float(t_b), abs=2e-3)
    assert 0.5 < t < 0.55 and 4.0 < v < 4.6  # drag slows the 1.25 m drop slightly below free fall


def test_landing_prediction_of_a_drop():
    land, t_land = B.predict_landing(torch.tensor([[1.0, 2.0, 2.0]]), torch.zeros(1, 3))
    assert land[0, :2].tolist() == pytest.approx([1.0, 2.0])
    assert float(land[0, 2]) == pytest.approx(B.LANDING_Z, abs=1e-6)
    free_fall = math.sqrt(2 * (2.0 - B.LANDING_Z) / 9.81)
    assert float(t_land) > free_fall  # drag


def test_flight_net_crossing_and_target_serve_lands_in():
    start = torch.tensor([[-2.55, 0.0, 0.95]])  # official release x
    flight = B.predict_flight(start, torch.tensor([[6.3687, 0.0, 4.8415]]))
    assert bool(flight["landed"][0])
    assert float(flight["net_z"][0]) > 1.55  # clears the net
    assert 0.0 < float(flight["land"][0, 0]) <= 6.7  # inside the opponent half


def test_frozen_reference_passes_fk_checks():
    ref = load_reference(str(REF))
    check = check_reference(ref)
    assert check["passed"], check
    assert ref.times[2] == pytest.approx(ref.t_hit)
    assert check["sweet_z"] < 1.15


def test_reference_sampling_is_continuous_and_returns_to_ready():
    ref = load_reference(str(REF))
    names = ["Waist", "Right_Shoulder_Pitch", "Right_Elbow_Pitch"]
    t = torch.linspace(0, ref.times[-1] + 0.5, 400)
    q = ref.sample(t, names)
    assert (q[1:] - q[:-1]).abs().max() < 0.1  # cosine interpolation, no jumps
    ready = torch.tensor([ref.keyframes[0][n] for n in names])
    assert torch.allclose(q[0], ready) and torch.allclose(q[-1], ready)
    at_hit = ref.sample(torch.tensor([ref.t_hit]), names)[0]
    assert torch.allclose(at_hit, torch.tensor([ref.keyframes[2][n] for n in names]), atol=1e-5)


def test_grounded_height_puts_soles_on_the_ground():
    fk = T1Kinematics()
    q = default_q(fk)
    names = list(q)
    joints = torch.tensor([[q[n] for n in names]])
    height = grounded_root_height(fk, joints, names, torch.eye(3).unsqueeze(0))
    sole = fk.standing_height({n: torch.tensor([v], dtype=torch.float64) for n, v in q.items()})
    assert float(height) == pytest.approx(float(sole) + 0.001, abs=2e-3)


def test_feeder_hits_intercept_point_on_time():
    from badmintonlab_game.skill import feeder

    gen = torch.Generator().manual_seed(3)
    robot = torch.tensor([[-4.0, 0.5], [-3.0, -1.0], [-5.5, 2.0], [-2.0, 0.0]])
    for level in ("2a", "2b"):
        feed = feeder.sample_feed(robot, level, generator=gen)
        assert feed["residual"].max() < 0.01, (level, feed["residual"])
        pos = feeder.flight_position(feed["start"], feed["velocity"], feed["flight_time"])
        assert torch.allclose(pos, feed["target"], atol=0.01)
        # the feed must clear the net on its way in: mirror the incoming flight so it travels +x
        mirror = torch.tensor([-1.0, -1.0, 1.0])
        flight = B.predict_flight(feed["start"] * mirror, feed["velocity"] * mirror)
        assert (flight["net_z"] > 1.55).all(), flight["net_z"]
