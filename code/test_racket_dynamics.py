"""CPU checks for measurement arithmetic, independent of the PhysX experiments."""

import numpy as np
import pytest
import torch
from analyze_racket_dynamics import impact_metrics
from racket_dynamics import flight_step


def test_upstream_placement_matches_exact_ballistic_solution():
    p = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    v = torch.tensor([[4.0, -5.0, 6.0]], dtype=torch.float64)
    for dt in (0.012, -0.012):
        got_p, got_v = flight_step(p, v, dt, drag_over_mass=0.0)
        gravity = torch.tensor([[0.0, 0.0, -9.81]], dtype=torch.float64)
        assert torch.allclose(got_p, p + v * dt + 0.5 * gravity * dt**2, atol=1e-12)
        assert torch.allclose(got_v, v + gravity * dt, atol=1e-12)


def synthetic_impact(rotation):
    mass, effective_mass, e = 0.00519, 0.1, 0.75
    v = np.array([-5.0, 0.0, 0.0])
    u = np.array([3.0, 0.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    dv = 8.0 * (1 + e) * effective_mass / (mass + effective_mass) * normal
    recoil = mass / effective_mass * dv
    external = np.array([0.01, 0.02, -0.03])
    row = {
        "v_before": v,
        "racket_v_before": u,
        "face_normal": normal,
        "v_after": v + dv + external,
        "external_dv": external,
        "v_contact_after": v + dv,
        "racket_v_contact_after": u - recoil,
        "omega_ball_before": np.zeros(3),
        "normal_sensor_impulse": -mass * dv,
    }
    return {k: (rotation @ value).tolist() for k, value in row.items()}


@pytest.mark.parametrize("rotation", [np.eye(3), np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])])
def test_impact_measurement_recovers_restitution_and_mass_in_rotated_frame(rotation):
    r = impact_metrics(synthetic_impact(rotation))
    assert r["closing"] == pytest.approx(8.0)
    assert r["e_pair"] == pytest.approx(0.75)
    assert r["effective_mass"] == pytest.approx(0.1)
    assert r["gain"] == pytest.approx(1.75 * 0.1 / (0.1 + 0.00519))
    assert r["dv_tangent"] < 1e-12
    assert r["collision_impulse_balance"] < 1e-12
