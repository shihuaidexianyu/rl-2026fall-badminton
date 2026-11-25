"""Pure-PyTorch unit tests for Stage 2 ball feeder, EventsCfg serve spawn, and 2C StratifiedBallPool."""

from __future__ import annotations

import torch
from badmintonlab_game.be2e import ball_feeder as BF
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import rewards as RW


def test_solve_launch_hits_target_under_official_drag():
    torch.manual_seed(0)
    start = torch.tensor([[3.5, 0.5, 1.5], [2.5, -1.2, 1.8], [4.8, 0.0, 1.3]])
    target = torch.tensor([[-3.0, -0.4, 1.05], [-1.5, 1.0, 0.85], [-5.2, 0.6, 1.30]])
    flight_t = torch.tensor([1.2, 1.0, 1.5])
    vel, res = BF.solve_launch(start, target, flight_t)
    assert torch.isfinite(vel).all()
    assert res.max().item() < 2e-3
    # Verify independent fine-dt forward rollout reaches target
    end_p = BF.flight_position(start, vel, flight_t, dt=0.002)
    assert (end_p - target).norm(dim=-1).max().item() < 5e-3


def test_sample_incoming_feed_clears_net_and_respects_bounds():
    gen = torch.Generator().manual_seed(42)
    robot_xy = torch.stack(
        (
            -5.0 + 3.5 * torch.rand(256, generator=gen),
            -1.8 + 3.6 * torch.rand(256, generator=gen),
        ),
        dim=-1,
    )
    feed = BF.sample_incoming_feed(
        robot_xy=robot_xy,
        dist_range=(0.0, 2.5),
        flight_time_range=(0.95, 1.75),
        hit_height_range=(0.55, 1.65),
        generator=gen,
    )
    assert torch.isfinite(feed["velocity"]).all()
    assert feed["residual"].max().item() < 0.05
    assert (feed["target"][:, 0] >= -6.2 - 1e-5).all() and (feed["target"][:, 0] <= -0.6 + 1e-5).all()
    assert (feed["target"][:, 1].abs() <= 2.35 + 1e-5).all()
    clear, _ = BF._net_clear_incoming(feed["start"], feed["velocity"])
    assert clear.float().mean().item() >= 0.98
    # Immediately after launch from x > 0 with vx < -0.5, stateless ball_incoming must be True
    inc, is_srv, _, _ = BS.compute_ball_flags(feed["start"], feed["velocity"])
    assert inc.all()
    assert not is_srv.any()


def test_events_cfg_serve_spawn_and_official_release_flags():
    gen = torch.Generator().manual_seed(7)
    xy, yaw = BF.sample_serve_spawn(1024, "cpu", jitter_xy=0.20, jitter_yaw=0.15, generator=gen)
    assert xy[:, 0].min().item() >= BF.EVENTS_CFG_SPAWN_X[0] - 0.20 - 1e-5
    assert xy[:, 0].max().item() <= BF.EVENTS_CFG_SPAWN_X[1] + 0.20 + 1e-5
    assert xy[:, 1].min().item() >= BF.EVENTS_CFG_SPAWN_Y[0] - 0.20 - 1e-5
    assert xy[:, 1].max().item() <= BF.EVENTS_CFG_SPAWN_Y[1] + 0.20 + 1e-5
    assert yaw.abs().max().item() <= BF.EVENTS_CFG_SPAWN_YAW[1] + 0.15 + 1e-5

    # Official release point (-2.55, 0, 2.2) with v=0 triggers BOTH ball_incoming=1 and is_serve=1
    rel_p = torch.tensor([BF.SERVE_RELEASE_LOCAL])
    rel_v = torch.zeros_like(rel_p)
    inc, is_srv, opp_srv, outg = BS.compute_ball_flags(rel_p, rel_v)
    assert inc.item() and is_srv.item() and (not opp_srv.item()) and (not outg.item())


def test_stratified_ball_pool_mirrors_and_balances_strata():
    gen = torch.Generator().manual_seed(11)
    # Create an intentionally skewed synthetic pool of own outgoing shots (x < 0 -> x > 0)
    # where 80% land near one corner and 20% spread across the court
    n_skew = 400
    n_spread = 200
    start_skew = torch.tensor([[-3.0, 0.0, 1.2]]).expand(n_skew, 3).clone()
    tgt_skew = torch.tensor([[3.0, 1.5, 0.03]]).expand(n_skew, 3) + torch.randn(n_skew, 3, generator=gen) * 0.2
    tgt_skew[:, 2] = 0.03
    vel_skew, _ = BF.solve_launch(start_skew, tgt_skew, torch.full((n_skew,), 1.1))

    start_sp = torch.tensor([[-3.0, 0.0, 1.2]]).expand(n_spread, 3).clone()
    tgt_sp = torch.stack(
        (
            0.8 + 5.4 * torch.rand(n_spread, generator=gen),
            -2.2 + 4.4 * torch.rand(n_spread, generator=gen),
            torch.full((n_spread,), 0.03),
        ),
        dim=-1,
    )
    t_sp = 0.8 + 1.0 * torch.rand(n_spread, generator=gen)
    vel_sp, _ = BF.solve_launch(start_sp, tgt_sp, t_sp)

    raw_pos = torch.cat((start_skew, start_sp), dim=0)
    raw_vel = torch.cat((vel_skew, vel_sp), dim=0)

    pool = BF.StratifiedBallPool(raw_pos, raw_vel, device="cpu")
    assert pool.size > 300
    assert pool.num_active_strata >= 6
    # All stored shots were mirrored into incoming frame (x > 0, vx < 0)
    assert (pool.start_pos[:, 0] > 0.0).all()
    assert (pool.start_vel[:, 0] < 0.0).all()

    s_pos, s_vel = pool.sample(2048, generator=gen)
    prev = BS.preview_ball_trajectory(s_pos, s_vel)
    assert prev["land_in_my"].all()
    # Balanced sampling lifts rare regions well above raw 20% share
    non_corner = (prev["land_p"][:, 1] > 0.0).float().mean().item()
    assert non_corner > 0.25


def test_racket_failure_and_directional_cap_helpers():
    caps = torch.tensor([2.8, 2.2, 2.0])
    dirs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    c = RW.directional_cap(dirs, caps)
    assert torch.allclose(c, caps, atol=1e-5)

    ev, failed = RW.racket_failure(
        torch.tensor([True, True, True]),
        torch.tensor([True, False, True]),
        torch.tensor([False, False, True]),
        torch.tensor([False, False, False]),
    )
    assert ev.tolist() == [True, False, False]
    assert failed.tolist() == [True, False, False]


def test_stage2a_lateral_drill_holds_without_per_env_distance_bounds():
    # 2A near-body feeds take the plain distance branch (no per-env bounds); the side request must still hold,
    # at least lateral_drill_min_dist * cos(30 deg) to the requested side, so the stroke latch is unambiguous.
    n = 64
    robot_xy = torch.tensor([[-3.5, 0.4]]).repeat(n, 1)
    side = torch.tensor([-1, 1]).repeat(n // 2)
    heading = torch.linspace(-0.6, 0.6, n)
    feed = BF.sample_incoming_feed(
        robot_xy,
        (0.15, 0.45),
        (1.10, 1.60),
        (0.85, 1.25),
        lateral_heading=heading,
        lateral_side=side,
        generator=torch.Generator().manual_seed(5),
    )
    dx, dy = (feed["target"][:, :2] - robot_xy).T
    local_y = dy * heading.cos() - dx * heading.sin()
    assert (local_y * side >= 0.15 * 0.866 - 1e-5).all()
    assert (local_y * side <= 0.45 + 1e-5).all()
