"""Unit tests & full-court coverage verification for V2-Pro Universal Anti-OOD 3D Ball Feeder."""

from __future__ import annotations

import math

import torch

from badmintonlab_game.be2e_v2pro.continuous_intercept import evaluate_continuous_intercept
from badmintonlab_game.be2e_v2pro.universal_feeder import (
    ARCH_ALL_COURT,
    ARCH_BODY_JAM,
    ARCH_FAST_DRIVE,
    ARCH_HIGH_CLEAR,
    ARCH_LETGO,
    ARCH_POWER_SMASH,
    ARCH_TIGHT_NET,
    UniversalFeederCfg,
    sample_universal_badminton_feed,
    sample_universal_serve,
)


def test_universal_feeder_full_court_3d_coverage_and_physics():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(20261210)
    n = 16384
    cfg = UniversalFeederCfg()

    x_lo, x_hi, y_lo, y_hi = cfg.spawn_bounds
    robot_xy = torch.stack(
        (
            x_lo + (x_hi - x_lo) * torch.rand(n, device=dev, generator=gen),
            y_lo + (y_hi - y_lo) * torch.rand(n, device=dev, generator=gen),
        ),
        dim=-1,
    )
    robot_yaw = (torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0) * 1.30

    feed = sample_universal_badminton_feed(robot_xy, robot_yaw, cur_receive_dist=5.80, cfg=cfg, generator=gen)

    start = feed["start"]
    vel = feed["velocity"]
    target = feed["target"]
    tf = feed["flight_time"]
    res = feed["residual"]
    arch = feed["archetype"]
    is_letgo = feed["is_letgo"]
    lg_kind = feed["letgo_kind"]
    req_face = feed["required_face"]
    net_clear = feed["net_clear"]

    assert torch.isfinite(start).all()
    assert torch.isfinite(vel).all()
    assert torch.isfinite(target).all()
    assert torch.isfinite(tf).all()

    # 1. All 7 archetypes populated
    for a in range(7):
        frac = float((arch == a).float().mean().item())
        assert frac > 0.08, f"Archetype {a} under-sampled: {frac:.3f}"

    # 2. Full opponent 3D launch coverage: tight net (<1.0m), deep baseline (>6.0m), low (<0.6m), overhead (>2.2m)
    assert float((start[:, 0] < 1.0).float().mean().item()) > 0.03
    assert float((start[:, 0] > 6.0).float().mean().item()) > 0.03
    assert float((start[:, 1].abs() > 2.3).float().mean().item()) > 0.05
    assert float((start[:, 2] < 0.65).float().mean().item()) > 0.02
    assert float((start[:, 2] > 2.20).float().mean().item()) > 0.05

    # 3. Full our-court hitting target coverage: tight net (>-0.6m), baseline (<-6.2m), sidelines (|y|>2.35m)
    hit = ~is_letgo
    assert float((target[hit, 0] > -0.60).float().mean().item()) > 0.02
    assert float((target[hit, 0] < -6.20).float().mean().item()) > 0.03
    assert float((target[hit, 1].abs() > 2.35).float().mean().item()) > 0.05
    # Full-court long chases (>2.5m) covered AND strictly inside frozen-chassis physical reachability!
    d_hit = (target[hit, :2] - robot_xy[hit]).norm(dim=-1)
    assert float((d_hit > 2.5).float().mean().item()) > 0.05
    # Physical reachability invariant: >=95% of hitting shots require <= 2.10 m/s avg chassis speed (zero dead balls!)
    d_run = (d_hit - cfg.reach_arm_m).clamp_min(0.0)
    req_spd = d_run / (tf[hit] - cfg.react_swing_s).clamp_min(0.05)
    assert float((req_spd <= 2.10).float().mean().item()) >= 0.95, f"Too many unreachable shots: {(req_spd<=2.10).float().mean():.3f}"

    # 4. Blistering fast shots (<0.70s) AND high clears (>1.40s) BOTH covered!
    assert float((tf[hit] < 0.70).float().mean().item()) > 0.10
    assert float((tf[hit] > 1.40).float().mean().item()) > 0.15

    # 5. Body-jam midline shots directly at chest with free face (required_face == 0)
    bj = arch == ARCH_BODY_JAM
    assert (req_face[bj] == 0).all()
    bj_dx = target[bj, 0] - robot_xy[bj, 0]
    bj_dy = target[bj, 1] - robot_xy[bj, 1]
    bj_local_y = bj_dy * robot_yaw[bj].cos() - bj_dx * robot_yaw[bj].sin()
    assert float((bj_local_y.abs() <= 0.28).float().mean().item()) > 0.90

    # 6. Strict 50/50 FH/BH balance on non-body-jam hitting archetypes
    non_bj_hit = hit & (~bj)
    fh_frac = float((req_face[non_bj_hit] == 1).float().mean().item())
    bh_frac = float((req_face[non_bj_hit] == -1).float().mean().item())
    assert 0.47 < fh_frac < 0.53 and 0.47 < bh_frac < 0.53

    # 7. All 3 let-go fault kinds present (OOB long, OOB wide L/R, opponent into-net)
    assert (lg_kind == 1).sum().item() > 300
    assert (lg_kind == 2).sum().item() > 300
    assert (lg_kind == 3).sum().item() > 100
    wide = lg_kind == 2
    assert float((target[wide, 1] > 2.75).float().mean().item()) > 0.40
    assert float((target[wide, 1] < -2.75).float().mean().item()) > 0.40

    # 8. High physical validity: >=98% net-clearing on must-clear shots, tiny ballistic residual, sane speeds
    must_clear = lg_kind != 3
    clear_rate = float(net_clear[must_clear].float().mean().item())
    assert clear_rate >= 0.985, f"Net clear rate too low: {clear_rate:.4f}"
    assert float((res[must_clear] < 0.08).float().mean().item()) >= 0.99
    assert float((vel.norm(dim=-1) <= cfg.max_launch_speed + 1.0).float().mean().item()) >= 0.99


def test_universal_feeder_early_curriculum_reachability():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(7)
    n = 4096
    cfg = UniversalFeederCfg()
    robot_xy = torch.stack(
        (
            -5.5 + 4.5 * torch.rand(n, device=dev, generator=gen),
            -2.2 + 4.4 * torch.rand(n, device=dev, generator=gen),
        ),
        dim=-1,
    )
    robot_yaw = torch.zeros(n, device=dev)
    feed = sample_universal_badminton_feed(robot_xy, robot_yaw, cur_receive_dist=0.75, cfg=cfg, generator=gen)
    hit = ~feed["is_letgo"]
    d = (feed["target"][hit, :2] - robot_xy[hit]).norm(dim=-1)
    # In early curriculum (0.75 m), >=98% of hitting targets must stay within comfortable reach (<= 1.05 m)!
    assert float((d <= 1.05).float().mean().item()) >= 0.98


def test_universal_serve_envelope_and_eval_play_coverage():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(20261211)
    cfg = UniversalFeederCfg(cruise_avg_speed_mps=1.70, react_swing_s=0.42)
    srv = sample_universal_serve(8192, dev, cfg=cfg, generator=gen)

    r0 = srv["regime"] == 0
    r1 = srv["regime"] == 1
    r2 = srv["regime"] == 2
    assert 0.41 < float(r0.float().mean()) < 0.49
    assert 0.31 < float(r1.float().mean()) < 0.39
    assert 0.16 < float(r2.float().mean()) < 0.24

    # 1. Regime 0 covers 100% of official eval-play spawn (x in [-3.70,-3.00], y in [-0.39,+0.39]) + exact drop (-2.55,0,2.20)
    assert float((srv["drop_pos"][r0] - torch.tensor([-2.55, 0.0, 2.20], device=dev)).abs().max()) < 1e-5
    assert float(srv["robot_xy"][r0, 0].min()) <= -3.70 and float(srv["robot_xy"][r0, 0].max()) >= -3.00
    assert float(srv["robot_xy"][r0, 1].min()) <= -0.45 and float(srv["robot_xy"][r0, 1].max()) >= 0.45
    assert float(srv["use_default_q"][r0].float().mean()) > 0.65
    assert float(srv["release_delay_s"][r0].max()) == 0.0

    # 2. Regime 1 & 2 stay strictly inside calibrated physical reachability envelope (never spawns impossible 2m serves!)
    d12 = (srv["hit_est"][~r0, :2] - srv["robot_xy"][~r0]).norm(dim=-1)
    assert float(d12.quantile(0.95)) <= 1.38
    assert float((srv["robot_xy"][~r0, 1] - srv["hit_est"][~r0, 1] > 0.2).float().mean()) > 0.20
    assert float((srv["robot_xy"][~r0, 1] - srv["hit_est"][~r0, 1] < -0.2).float().mean()) > 0.20
    assert float(srv["robot_vel_xy"][~r0].norm(dim=-1).gt(0.05).float().mean()) > 0.18

    # 3. 100% of all 3 serve regimes (including Regime 2 toss drift!) are recognized as is_serve=True by L0!
    res = evaluate_continuous_intercept(
        srv["drop_pos"],
        srv["drop_vel"],
        srv["robot_xy"],
        srv["robot_yaw"],
        torch.zeros(8192, device=dev),
        v_reach=cfg.cruise_avg_speed_mps,
        t_react=0.08,
    )
    assert bool(res["is_serve"].all()), f"Non-serve classification rate: {(~res['is_serve']).float().mean():.4f}"
    assert bool(res["should_hit"].all())

    # 4. Early curriculum (cur_receive_dist=1.20) injects ~35% warm close serves; vanishes by 3.0m!
    srv_early = sample_universal_serve(8192, dev, cur_receive_dist=1.20, cfg=cfg, generator=gen)
    warm_frac = float((srv_early["regime"] == 3).float().mean())
    assert 0.31 < warm_frac < 0.39, f"Unexpected early warm serve share: {warm_frac:.3f}"
    srv_full = sample_universal_serve(4096, dev, cur_receive_dist=3.20, cfg=cfg, generator=gen)
    assert int((srv_full["regime"] == 3).sum()) == 0
