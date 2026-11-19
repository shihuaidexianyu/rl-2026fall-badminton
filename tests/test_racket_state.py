"""Pure-torch tests for the specified-time stationary racket-state task."""

import math

import pytest
import torch
from badmintonlab_game.skill import racket_state as R
from badmintonlab_game.skill import racket_trajectory as T


def test_terminal_racket_errors_and_unsigned_face():
    p = torch.tensor([[1.0, 2.0, 1.0]])
    v = torch.tensor([[3.0, 4.0, 0.0]])
    n = torch.tensor([[1.0, 0.0, 0.0]])
    pe, ve, ae = R.racket_state_errors(p, v, n, p, v, -n)
    assert pe.item() == pytest.approx(0.0)
    assert ve.item() == pytest.approx(0.0)
    assert ae.item() == pytest.approx(0.0)  # either physical racket face is legal
    pe, ve, ae = R.racket_state_errors(
        p + torch.tensor([[0.03, 0.04, 0.0]]),
        v + torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
        p,
        v,
        n,
    )
    assert pe.item() == pytest.approx(0.05)
    assert ve.item() == pytest.approx(2.0)
    assert ae.item() == pytest.approx(math.pi / 2)


def test_terminal_success_requires_all_three_tolerances():
    ok = R.racket_state_success(
        torch.tensor([0.07, 0.09, 0.07, 0.07]),
        torch.tensor([1.9, 1.9, 2.1, 1.9]),
        torch.tensor([0.2, 0.2, 0.2, 0.3]),
        pos_tol=0.08,
        vel_tol=2.0,
        angle_tol_deg=15.0,
    )
    assert ok.tolist() == [True, False, False, False]


def trajectory_inputs(n=2):
    root = torch.tensor([[0.0, 0.0, 0.63], [0.1, -0.1, 0.63]])
    start = root + torch.tensor([0.15, 0.45, -0.05])
    normal = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    hit = root + torch.tensor([[0.25, 0.68, 0.32], [0.30, 0.60, 0.38]])
    direction = torch.tensor([[0.8, 0.0, 0.6], [0.7, 0.1, 0.7]])
    direction = direction / direction.norm(dim=-1, keepdim=True)
    return root, torch.tensor([1.4, 1.6]), start, normal, hit, 12 * direction, direction


def test_full_trajectory_has_exact_contact_boundary_and_ready_endpoints():
    root, hit_t, start, normal, hit, hit_v, hit_n = trajectory_inputs()
    params = {
        "swing_duration": torch.tensor([0.20, 0.24]),
        "backswing_distance": torch.tensor([0.45, 0.30]),
        "follow_duration": torch.tensor([0.16, 0.24]),
        "follow_distance": torch.tensor([0.30, 0.30]),
    }
    p0, v0, n0 = T.evaluate(torch.zeros(2), hit_t, start, normal, hit, hit_v, hit_n, **params)
    assert torch.allclose(p0, start) and torch.allclose(v0, torch.zeros_like(v0))
    assert torch.allclose((n0 * normal).sum(-1), torch.ones(2), atol=1e-6)
    p, v, n = T.evaluate(hit_t, hit_t, start, normal, hit, hit_v, hit_n, **params)
    assert torch.allclose(p, hit, atol=1e-6)
    assert torch.allclose(v, hit_v, atol=1e-6)
    assert torch.allclose((n * hit_n).sum(-1).abs(), torch.ones(2), atol=1e-6)
    end = hit_t + 0.55
    p, v, _ = T.evaluate(end, hit_t, start, normal, hit, hit_v, hit_n, **params)
    assert torch.allclose(p, start, atol=1e-6) and torch.allclose(v, torch.zeros_like(v), atol=1e-6)


def test_trajectory_cost_search_returns_finite_best_candidate():
    root, hit_t, start, normal, hit, hit_v, hit_n = trajectory_inputs()
    best = T.optimize(root, hit_t, start, normal, hit, hit_v, hit_n)
    assert torch.isfinite(best["cost"]).all()
    assert best["swing_duration"].min() >= 0.16 and best["swing_duration"].max() <= 0.28
    recost = T.trajectory_cost(
        root,
        hit_t,
        start,
        normal,
        hit,
        hit_v,
        hit_n,
        best["swing_duration"],
        best["backswing_distance"],
        best["follow_duration"],
        best["follow_distance"],
    )
    assert torch.allclose(best["cost"], recost, atol=1e-5)
