"""Offline unit tests for the training-only 4-layer Super-V2 coach (``v2_coach_buff``).

Everything here runs without Isaac Sim: pure PyTorch math for the target lead, the capped
smooth kinematic velocity assist, the exact vectorized inverse-RK4 ballistic aiming, the 3x5
weakness heatmap with ``SaveabilityCritic`` regret targeting, the auto-difficulty governor, the
5-way court partition, and the TorchScript export-purity invariant.
"""

from __future__ import annotations

import math

import pytest
import torch
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e_v2.ballistic_solver import _rk4_step
from badmintonlab_game.be2e_v3 import V3EndToEndGRUCore, export_v3_torchscript
from badmintonlab_game.be2e_v3.rewards import partition_opponent_courts
from badmintonlab_game.be2e_v3.saveability_critic import ThreeHeadSaveabilityCritic
from badmintonlab_game.be2e_v3.v2_coach_buff import (
    DEPTH_BOUNDS,
    LAT_BOUNDS,
    NUM_CELLS,
    NUM_LEARNER_STATES,
    CoachBuffConfig,
    WeaknessTargetingCoach,
    compute_coach_kinematic_assist,
    compute_lead_target_xy,
    compute_tactical_home_xy,
    learner_pos_to_state,
    partition_5way_courts,
    select_adaptive_intercept_anchor,
    solve_ballistic_launch_vel,
)

# --------------------------------------------------------------------------------------------
# Independent reference ballistics (deliberately NOT reusing the module's own helpers)
# --------------------------------------------------------------------------------------------


def _reference_landing_and_net(
    p0: torch.Tensor, v0: torch.Tensor, *, dt: float = 0.01, steps: int = 500
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain RK4 rollout returning the exact landing point and net-tape clearance."""
    p = p0.clone()
    v = v0.clone()
    k = p.shape[0]
    land = torch.full((k, 3), float("nan"), dtype=p.dtype)
    clearance = torch.full((k,), float("nan"), dtype=p.dtype)
    for _ in range(steps):
        pn, vn = _rk4_step(p, v, dt)
        cross = (p[:, 0] <= 0.0) & (pn[:, 0] > 0.0) & torch.isnan(clearance)
        if bool(cross.any().item()):
            f = ((-p[:, 0]) / (pn[:, 0] - p[:, 0]).clamp_min(1e-9)).clamp(0.0, 1.0)
            y_c = p[:, 1] + f * (pn[:, 1] - p[:, 1])
            z_c = p[:, 2] + f * (pn[:, 2] - p[:, 2])
            clearance[cross] = (z_c - BS.net_height_at_y(y_c))[cross]
        hit = (pn[:, 2] <= BS.LANDING_Z) & torch.isnan(land[:, 0])
        if bool(hit.any().item()):
            f = ((p[:, 2] - BS.LANDING_Z) / (p[:, 2] - pn[:, 2]).clamp_min(1e-9)).clamp(0.0, 1.0)
            land[hit] = (p + f.unsqueeze(-1) * (pn - p))[hit]
        p, v = pn, vn
    return land, clearance


# (tag, elevation deg, hit height z0, hit x0)
_SHOT_TYPES = (
    ("clear", 34.0, 1.55, -3.0),
    ("drive", 18.0, 1.55, -3.0),
    ("drop", 22.0, 2.40, -2.5),
    ("smash", 5.0, 2.40, -2.5),
)


def _learner_cell_centers(coach: WeaknessTargetingCoach) -> torch.Tensor:
    return coach._clamp_learner_targets(coach._cell_centers_learner.clone())


# --------------------------------------------------------------------------------------------
# Layer 2: exact inverse-RK4 ballistic aiming
# --------------------------------------------------------------------------------------------


def test_solver_lands_within_3cm_and_clears_net_across_all_15_cells_and_4_shot_types() -> None:
    coach = WeaknessTargetingCoach(CoachBuffConfig())
    cells = _learner_cell_centers(coach)
    assert cells.shape == (NUM_CELLS, 2)
    # learner-canonical cell -> coach-canonical target is the 180-deg rotation
    targets = torch.stack((-cells[:, 0], -cells[:, 1]), dim=-1)

    for tag, elev, z0, x0 in _SHOT_TYPES:
        p0 = torch.tensor([[x0, 0.25, z0]]).expand(NUM_CELLS, 3).contiguous()
        vel, valid = solve_ballistic_launch_vel(
            p0,
            targets,
            torch.full((NUM_CELLS,), elev),
            max_speed=torch.full((NUM_CELLS,), 26.0),
            min_net_clearance=0.12,
        )
        assert bool(valid.all().item()), f"{tag}: expected all 15 cells solvable, got {int(valid.sum())}"
        assert torch.isfinite(vel).all()
        land, clearance = _reference_landing_and_net(p0, vel)
        err = (land[:, :2] - targets).norm(dim=-1)
        assert float(err.max().item()) < 0.03, f"{tag}: landing error {float(err.max().item()) * 100:.2f} cm"
        # ``clearance`` already subtracts net_height_at_y(y_cross), so it is the height above the tape.
        assert float(clearance.min().item()) >= 0.12 - 1e-4, (
            f"{tag}: min clearance above tape {float(clearance.min().item()):.3f}"
        )
        # Never out of bounds on the far half.
        assert bool((land[:, 0] > 0.15).all().item())
        assert bool((land[:, 0] < BS.COURT_HALF_LEN).all().item())
        assert bool((land[:, 1].abs() < BS.SINGLES_HALF_W).all().item())


def test_solver_respects_per_shot_speed_caps() -> None:
    coach = WeaknessTargetingCoach(CoachBuffConfig())
    cells = _learner_cell_centers(coach)
    targets = torch.stack((-cells[:, 0], -cells[:, 1]), dim=-1)
    p0 = torch.tensor([[-3.0, 0.0, 1.5]]).expand(NUM_CELLS, 3).contiguous()
    elev = torch.full((NUM_CELLS,), 24.0)
    for cap in (10.0, 14.0, 18.0, 20.0, 26.0):
        vel, valid = solve_ballistic_launch_vel(p0, targets, elev, max_speed=torch.full((NUM_CELLS,), cap))
        assert bool((vel.norm(dim=-1)[valid] <= cap + 1e-4).all().item())
        # Unsolvable shots must report invalid instead of silently exceeding the cap.
        assert not bool(valid.all().item()) or cap >= 26.0


def _solve_court_local(
    p0_local: torch.Tensor, tgt_local: torch.Tensor, elev: torch.Tensor, caps: torch.Tensor, side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Caller-side convention: canonicalize by the side sign, solve, rotate back to court-local."""
    sgn = torch.tensor([1.0, 1.0, 1.0]) if side == 0 else torch.tensor([-1.0, -1.0, 1.0])
    v_canon, ok = solve_ballistic_launch_vel(p0_local * sgn, tgt_local * sgn[:2], elev, max_speed=caps)
    return v_canon * sgn, ok


def test_solver_is_exactly_180deg_symmetric_between_sides() -> None:
    """The identical physical shot hit by side 0 and by side 1 must give 180-deg rotated launches."""
    coach = WeaknessTargetingCoach(CoachBuffConfig())
    cells = _learner_cell_centers(coach)
    # Court-local scene for a side-0 hitter: own half x < 0, target on the far half x > 0.
    p0_local = torch.tensor([[-2.8, 0.4, 1.7]]).expand(NUM_CELLS, 3).contiguous()
    tgt_local = torch.stack((-cells[:, 0], -cells[:, 1]), dim=-1)
    elev = torch.linspace(12.0, 40.0, NUM_CELLS)
    caps = torch.full((NUM_CELLS,), 24.0)

    flip3 = torch.tensor([-1.0, -1.0, 1.0])
    v0, ok0 = _solve_court_local(p0_local, tgt_local, elev, caps, side=0)
    v1, ok1 = _solve_court_local(p0_local * flip3, tgt_local * flip3[:2], elev, caps, side=1)
    assert bool(ok0.all().item())
    assert torch.equal(ok0, ok1)
    assert torch.allclose(v0 * flip3, v1, atol=1e-5, rtol=1e-5)

    # Physically integrate both COURT-LOCAL launches: landings must be 180-deg rotations.
    land0, _c0 = _reference_landing_and_net(p0_local, v0)
    land1, _c1 = _reference_landing_and_net(p0_local * flip3, v1)
    assert torch.allclose(land0 * flip3, land1, atol=1e-5)
    assert torch.allclose(land0[:, :2], tgt_local, atol=0.03)

    # Non-vacuous: forgetting the caller-side target rotation makes the side-1 problem unsolvable.
    _v_bad, ok_bad = solve_ballistic_launch_vel(p0_local * flip3, tgt_local, elev, max_speed=caps)
    assert not bool(ok_bad.any().item())


def test_sample_aimed_velocities_is_180deg_symmetric_end_to_end() -> None:
    """Same seed + 180-deg rotated court-local scene must yield 180-deg rotated court-local launches."""
    cfg = CoachBuffConfig(anti_pos_prob=0.0, explore_pick_prob=0.0)
    coach = WeaknessTargetingCoach(cfg)
    k = 24
    flip3 = torch.tensor([-1.0, -1.0, 1.0])
    # Court-local scene: coach on side 0 (x < 0), learner on side 1 (x > 0).
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.5, 4.0]]).expand(k, 3).contiguous()
    l_pelvis = torch.tensor([[3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    l_vel = torch.tensor([[-0.4, 0.1, 0.0]]).expand(k, 3).contiguous()
    l_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(k, 4).contiguous()
    l_racket = torch.tensor([[3.0, 0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    def _run(
        p0_l, vr_l, lp_l, lv_l, lq_l, lr_l, coach_side: int, learner_side: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_sgn = torch.tensor([1.0, 1.0, 1.0]) if coach_side == 0 else flip3
        l_sgn = torch.tensor([1.0, 1.0, 1.0]) if learner_side == 0 else flip3
        v_c, ok, _cells = coach.sample_aimed_velocities(
            p0_l * c_sgn,
            vr_l * c_sgn,
            lp_l * l_sgn,
            lv_l * l_sgn,
            lq_l,
            lr_l * l_sgn,
            serve,
        )
        return v_c * c_sgn, ok

    torch.manual_seed(21)
    v_a, ok_a = _run(p0, v_raw, l_pelvis, l_vel, l_quat, l_racket, coach_side=0, learner_side=1)
    torch.manual_seed(21)
    v_b, ok_b = _run(p0 * flip3, v_raw * flip3, l_pelvis * flip3, l_vel * flip3, l_quat, l_racket * flip3, 1, 0)
    assert torch.equal(ok_a, ok_b)
    assert bool(ok_a.any().item())
    assert torch.allclose(v_a * flip3, v_b, atol=1e-5, rtol=1e-5)


def test_solver_rejects_impossible_low_and_past_net_hits() -> None:
    targets = torch.tensor([[3.5, 0.5], [3.5, 0.5], [3.5, 0.5]])
    # Row 0: below the minimum aiming height; row 1: already at/past the net; row 2: tiny cap.
    p0 = torch.tensor([[-2.0, 0.0, 0.15], [0.10, 0.0, 1.4], [-2.0, 0.0, 1.4]])
    vel, valid = solve_ballistic_launch_vel(
        p0,
        targets,
        torch.tensor([20.0, 20.0, 20.0]),
        max_speed=torch.tensor([26.0, 26.0, 4.0]),
    )
    assert not bool(valid[0].item())
    assert not bool(valid[1].item())
    assert not bool(valid[2].item())
    # Invalid rows return a zero placeholder so callers must fall back to raw physics.
    assert torch.equal(vel[~valid], torch.zeros_like(vel[~valid]))


def test_solver_elevation_retry_lifts_net_clippers_into_validity() -> None:
    # A flat drive from a low contact clips the tape; the elevation retry must rescue it.
    p0 = torch.tensor([[-2.5, 0.0, 0.90]])
    target = torch.tensor([[4.0, 0.0]])
    base_elev = torch.tensor([6.0])
    v_no_retry, valid_no_retry = solve_ballistic_launch_vel(
        p0, target, base_elev, max_speed=torch.tensor([26.0]), max_elev_retries=0
    )
    v_retry, valid_retry = solve_ballistic_launch_vel(
        p0, target, base_elev, max_speed=torch.tensor([26.0]), max_elev_retries=2
    )
    assert not bool(valid_no_retry.item())
    assert bool(valid_retry.item())
    land, clearance = _reference_landing_and_net(p0, v_retry)
    assert float((land[0, :2] - target[0]).norm().item()) < 0.03
    assert float(clearance[0].item()) >= 0.12 - 1e-4
    assert float(v_retry[0, 2].item()) > float(v_no_retry[0, 2].item())


# --------------------------------------------------------------------------------------------
# Layer 1a / 1b: target lead + capped smooth kinematic assist
# --------------------------------------------------------------------------------------------


def test_lead_target_extends_only_active_rows_and_never_teleports() -> None:
    pelvis = torch.tensor([[-3.0, 0.0], [-3.0, 0.5], [-3.0, 0.0]])
    target = torch.tensor([[-1.5, 0.3], [-3.1, 0.6], [-1.5, 0.3]])
    should_hit = torch.tensor([True, True, True])

    led = compute_lead_target_xy(pelvis, target, should_hit)
    d0 = float((target[0] - pelvis[0]).norm().item())
    assert float((target[1] - pelvis[1]).norm().item()) < 0.55  # row 1 is inside min_dist
    # Row 0: far target -> lead of (d - 0.55) * 0.45 along the pelvis->target direction.
    assert float((led[0] - target[0]).norm().item()) == pytest.approx(min((d0 - 0.55) * 0.45, 0.45), abs=1e-5)
    # Row 1: within min_dist -> untouched.
    assert torch.equal(led[1], target[1])
    # Clamped inside the coach's own half.
    assert bool((led[:, 0] >= -6.45).all() and (led[:, 0] <= -0.55).all())
    assert bool((led[:, 1].abs() <= 2.50).all())

    # Inactive rows (should_hit False) and masked rows are bit-identical to the input.
    inactive = compute_lead_target_xy(pelvis, target, torch.zeros(3, dtype=torch.bool))
    assert torch.equal(inactive, target)
    masked = compute_lead_target_xy(pelvis, target, should_hit, lead_mask=torch.tensor([False, True, False]))
    assert torch.equal(masked[0], target[0])
    assert torch.equal(masked[2], target[2])
    # Explicit lead_mask=None must be bit-identical to no mask at all.
    assert torch.equal(compute_lead_target_xy(pelvis, target, should_hit, lead_mask=None), led)


def _assist_inputs() -> dict[str, torch.Tensor]:
    return {
        "root_pos_local": torch.tensor([[-3.0, 0.0, 0.66], [-3.0, 0.0, 0.66], [-3.0, 0.0, 0.40], [-3.0, 0.0, 0.66]]),
        "root_lin_vel_w": torch.tensor([[0.0, 0.0, -0.1], [1.0, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "root_ang_vel_w": torch.tensor([[0.0, 0.0, 0.5], [0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [3.0, -2.0, 0.7]]),
        "projected_gravity_b": torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.62, -0.78]]),
        "target_xy_canon": torch.tensor([[-1.5, 0.2]] * 4),
        "coach_side": torch.zeros(4, dtype=torch.long),
        "active_mask": torch.ones(4, dtype=torch.bool),
    }


def test_kinematic_assist_is_velocity_only_bounded_and_capped() -> None:
    cfg = CoachBuffConfig()
    inp = _assist_inputs()
    root_before = inp["root_pos_local"].clone()
    vel, modified = compute_coach_kinematic_assist(
        root_pos_local=inp["root_pos_local"],
        root_lin_vel_w=inp["root_lin_vel_w"],
        root_ang_vel_w=inp["root_ang_vel_w"],
        projected_gravity_b=inp["projected_gravity_b"],
        target_xy_canon=inp["target_xy_canon"],
        coach_side=inp["coach_side"],
        active_mask=inp["active_mask"],
        coach_level=0.5,
        cfg=cfg,
    )
    assert vel.shape == (4, 6)
    # Zero position mutation: the helper only ever returns velocities.
    assert torch.equal(root_before, inp["root_pos_local"])
    # Per-step speed increment is bounded by assist_max_dv.
    dv = (vel[:, :2] - inp["root_lin_vel_w"][:, :2]).norm(dim=-1)
    assert bool((dv <= cfg.assist_max_dv + 1e-6).all().item())
    # Vertical velocity and yaw rate are never touched.
    assert torch.equal(vel[:, 2], inp["root_lin_vel_w"][:, 2])
    assert torch.equal(vel[:, 5], inp["root_ang_vel_w"][:, 2])
    # Total horizontal speed on boosted rows never exceeds the level-dependent cap.
    v_cap = cfg.v_cap_min + (cfg.v_cap_max - cfg.v_cap_min) * 0.5
    boosted = modified & (inp["projected_gravity_b"][:, 2] < -0.99)
    assert bool((vel[boosted, :2].norm(dim=-1) <= v_cap + 1e-6).all().item())
    # Row 2 (h_rel 0.40 < assist_min_height) is never boosted.
    assert not bool(modified[2].item())
    assert torch.equal(vel[2], torch.cat((inp["root_lin_vel_w"][2], inp["root_ang_vel_w"][2])))


def test_kinematic_assist_no_boost_when_tilted_low_close_or_inactive() -> None:
    cfg = CoachBuffConfig()
    k = 5
    root = torch.tensor([[-3.0, 0.0, 0.66]] * k)
    lin = torch.zeros(k, 3)
    ang = torch.tensor([[0.0, 0.0, 0.4]] * k)
    # rows: 0 upright+far, 1 heavily tilted, 2 low, 3 close, 4 inactive, 5 stumbling-but-boostable
    k = 6
    root = torch.tensor([[-3.0, 0.0, 0.66]] * k)
    root[2, 2] = 0.40
    lin = torch.zeros(k, 3)
    ang = torch.tensor([[0.0, 0.0, 0.4]] * k)
    grav = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.95, -0.31],  # tilt ~1.26 rad > assist_max_tilt and > anti_stumble_tilt
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.62, -0.78],  # tilt ~0.675 rad: boostable AND stumbling
        ]
    )
    target = torch.tensor([[-1.5, 0.2], [-1.5, 0.2], [-1.5, 0.2], [-2.9, 0.1], [-1.5, 0.2], [-1.5, 0.2]])
    side = torch.zeros(k, dtype=torch.long)
    active = torch.tensor([True, True, True, True, False, True])
    vel, modified = compute_coach_kinematic_assist(root, lin, ang, grav, target, side, active, 0.5, cfg)
    assert bool(modified[0].item())
    # Row 1 is too tilted to boost, but anti-stumble damping still fires (modified == boost|stumble).
    assert bool(modified[1].item())
    assert torch.equal(vel[1, :3], lin[1])
    assert not bool(modified[2].item())
    assert not bool(modified[3].item())
    assert not bool(modified[4].item())
    assert bool(modified[5].item())
    # Rows 2/3/4 keep exact physics (low / close / inactive).
    for row in (2, 3, 4):
        assert torch.equal(vel[row, :3], lin[row])
        assert torch.equal(vel[row, 3:], ang[row])
    # Anti-stumble damping fires on row 5 while the speed boost is still applied.
    assert torch.allclose(vel[5, 3:5], ang[5, :2] * cfg.anti_stumble_damping)
    assert float(vel[5, 5].item()) == float(ang[5, 2].item())
    assert float(vel[5, :2].norm().item()) > 0.0


def test_kinematic_assist_never_brakes_an_already_fast_robot() -> None:
    cfg = CoachBuffConfig()
    root = torch.tensor([[-3.0, 0.0, 0.66]])
    # Already moving along the target direction faster than the desired speed.
    lin = torch.tensor([[2.4, 0.0, 0.0]])
    ang = torch.zeros(1, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]])
    target = torch.tensor([[-1.5, 0.0]])
    vel, modified = compute_coach_kinematic_assist(
        root, lin, ang, grav, target, torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.bool), 0.5, cfg
    )
    assert not bool(modified.item())
    assert torch.equal(vel[0, :3], lin[0])


def test_kinematic_assist_is_exactly_180deg_symmetric() -> None:
    cfg = CoachBuffConfig()
    inp = _assist_inputs()
    vel0, mod0 = compute_coach_kinematic_assist(
        inp["root_pos_local"],
        inp["root_lin_vel_w"],
        inp["root_ang_vel_w"],
        inp["projected_gravity_b"],
        inp["target_xy_canon"],
        inp["coach_side"],
        inp["active_mask"],
        0.5,
        cfg,
    )
    flip3 = torch.tensor([-1.0, -1.0, 1.0])
    flip6 = torch.tensor([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    # Same CANONICAL target; only the court-local state and the side flag rotate by 180 deg.
    vel1, mod1 = compute_coach_kinematic_assist(
        inp["root_pos_local"] * flip3,
        inp["root_lin_vel_w"] * flip3,
        inp["root_ang_vel_w"] * flip3,
        inp["projected_gravity_b"],
        inp["target_xy_canon"],
        torch.ones(4, dtype=torch.long),
        inp["active_mask"],
        0.5,
        cfg,
    )
    assert torch.equal(mod0, mod1)
    assert torch.allclose(vel0 * flip6, vel1, atol=1e-6)


def test_kinematic_assist_speed_cap_scales_with_coach_level() -> None:
    cfg = CoachBuffConfig()
    root = torch.tensor([[-5.5, 0.0, 0.66]])
    lin = torch.zeros(1, 3)
    ang = torch.zeros(1, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]])
    target = torch.tensor([[-1.0, 0.0]])
    side = torch.zeros(1, dtype=torch.long)
    active = torch.ones(1, dtype=torch.bool)
    speeds = []
    for level in (0.0, 0.5, 1.0):
        v = lin.clone()
        for _ in range(40):  # 40 x 20 ms = 0.8 s of assisted running
            v6, _ = compute_coach_kinematic_assist(root, v, ang, grav, target, side, active, level, cfg)
            v = v6[:, :3]
        speeds.append(float(v[0, :2].norm().item()))
    assert speeds[0] <= cfg.v_cap_min + 1e-6
    assert speeds[2] <= cfg.v_cap_max + 1e-6
    assert speeds[0] < speeds[1] < speeds[2]


# --------------------------------------------------------------------------------------------
# Layer 3 / 4: heatmap, regret targeting, governor, state round-trip
# --------------------------------------------------------------------------------------------


def test_point_to_cell_covers_all_15_cells_and_clamps_outside_points() -> None:
    coach = WeaknessTargetingCoach(CoachBuffConfig())
    for d_idx, (d_lo, d_hi) in enumerate(DEPTH_BOUNDS):
        for l_idx, (l_lo, l_hi) in enumerate(LAT_BOUNDS):
            center = torch.tensor([[0.5 * (d_lo + d_hi), 0.5 * (l_lo + l_hi)]])
            assert int(coach.point_to_cell(center).item()) == d_idx * len(LAT_BOUNDS) + l_idx
    outside = torch.tensor([[-30.0, 30.0], [10.0, -10.0]])
    cells = coach.point_to_cell(outside)
    assert bool((cells >= 0).all() and (cells < NUM_CELLS).all())


def test_heatmap_matches_exact_per_shot_ema_recurrence() -> None:
    cfg = CoachBuffConfig(miss_ema_decay=0.9)
    coach = WeaknessTargetingCoach(cfg)
    torch.manual_seed(7)
    n = 64
    land = torch.stack(
        (torch.empty(n).uniform_(-6.2, -1.2), torch.empty(n).uniform_(-2.44, 2.44)),
        dim=-1,
    )
    failed = torch.rand(n) < 0.6
    cells = coach.point_to_cell(land)

    reference = torch.full((NUM_CELLS,), 0.30)
    for c, f in zip(cells.tolist(), failed.float().tolist(), strict=True):
        reference[c] = 0.9 * reference[c] + 0.1 * f
    coach.record_learner_outcomes(land, failed)
    assert torch.allclose(coach.cell_miss_ema, reference, atol=1e-6)
    counts = torch.bincount(cells, minlength=NUM_CELLS)
    assert torch.equal(coach.cell_counts, counts)

    # Empty batch is a no-op.
    before = coach.cell_miss_ema.clone()
    coach.record_learner_outcomes(torch.zeros((0, 2)), torch.zeros(0, dtype=torch.bool))
    assert torch.equal(coach.cell_miss_ema, before)


def test_high_miss_cell_receives_significantly_more_targets_than_low_miss_cell() -> None:
    cfg = CoachBuffConfig(anti_pos_prob=0.0, explore_pick_prob=0.0)
    coach = WeaknessTargetingCoach(cfg)
    coach.cell_miss_ema.fill_(0.05)
    weak_cell, strong_cell = 7, 3
    coach.cell_miss_ema[weak_cell] = 0.95

    torch.manual_seed(11)
    k = 3000
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.5, 4.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    _v, valid, chosen = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    assert bool(valid.all().item())
    counts = torch.bincount(chosen, minlength=NUM_CELLS).float()
    assert float(counts[weak_cell].item()) > 3.0 * float(counts[strong_cell].item())
    # The weak cell must dominate the uniform floor of every other cell too.
    others = counts.clone()
    others[weak_cell] = 0.0
    assert float(counts[weak_cell].item()) > 2.0 * float(others.max().item())


def test_exploration_floor_prevents_cell_starvation() -> None:
    cfg = CoachBuffConfig(anti_pos_prob=0.0, explore_eps=0.15, explore_pick_prob=0.15)
    coach = WeaknessTargetingCoach(cfg)
    coach.cell_miss_ema.fill_(0.0)
    coach.cell_miss_ema[0] = 1.0  # one extremely dominant cell

    torch.manual_seed(5)
    k = 4000
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.5, 4.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    _v, _valid, chosen = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    counts = torch.bincount(chosen, minlength=NUM_CELLS)
    assert int((counts > 0).sum().item()) == NUM_CELLS, f"starved cells: {counts.tolist()}"


def test_regret_gating_suppresses_dead_cells_and_focuses_high_regret() -> None:
    """With a warm SaveabilityCritic, low-P_feas candidates are gated out and high regret wins."""
    cfg = CoachBuffConfig(anti_pos_prob=0.0, explore_pick_prob=0.0, min_p_feas=0.20, regret_gamma=1.5)
    coach = WeaknessTargetingCoach(cfg)
    coach.cell_miss_ema.fill_(0.10)

    k = 400
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.5, 4.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    class _RegretStub(torch.nn.Module):
        """Returns a per-candidate (p_pi, p_feas) pair keyed by the landing depth feature."""

        def __init__(self) -> None:
            super().__init__()
            self.seen_shapes: list[int] = []

        def has_warm_head(self, head: str) -> bool:
            return head == "pi"

        def predict_scores(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
            self.seen_shapes.append(int(feats.shape[0]))
            # feats[:, 3] = normalized landing x in the defender frame; deep balls (front rows of
            # the learner grid -> small |x|) are declared dead, deep-baseline balls high-regret.
            land_x = feats[:, 3] * BS.COURT_HALF_LEN
            dead = land_x > -2.4  # front (drop) row on the learner side -> unreachable
            p_feas = torch.where(dead, torch.full_like(land_x, 0.02), torch.full_like(land_x, 0.85))
            p_pi = torch.where(dead, torch.full_like(land_x, 0.02), torch.full_like(land_x, 0.20))
            return {"p_pi": p_pi, "p_feas": p_feas}

    stub = _RegretStub()
    torch.manual_seed(3)
    _v, valid, chosen = coach.sample_aimed_velocities(
        p0,
        v_raw,
        pelvis,
        vel,
        quat,
        racket,
        serve,
        saveability_critic=stub,  # type: ignore[arg-type]
    )
    assert float(valid.float().mean().item()) > 0.90
    assert stub.seen_shapes and stub.seen_shapes[0] == k * cfg.num_candidates
    # Hard gate: ZERO dead (depth == 0) shots are ever accepted as valid, and all-dead batches keep v_raw.
    assert not bool(((chosen[valid] // len(LAT_BOUNDS)) == 0).any().item())
    assert torch.equal(_v[~valid], v_raw[~valid])
    depth = chosen // len(LAT_BOUNDS)
    dead_share_regret = float((depth[valid] == 0).float().mean().item())

    # Baseline without the critic (same seed): the dead cells must attract a real share of shots
    # so the regret gate has something to suppress.
    torch.manual_seed(3)
    _v2, _valid2, chosen_plain = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    dead_share_plain = float(((chosen_plain // len(LAT_BOUNDS)) == 0).float().mean().item())
    assert dead_share_plain > 0.02
    assert dead_share_regret < 0.5 * dead_share_plain, (dead_share_regret, dead_share_plain)

    # And with the gate disabled the result is exactly the un-gated baseline.
    torch.manual_seed(3)
    _v3, _valid3, chosen_off = coach.sample_aimed_velocities(
        p0,
        v_raw,
        pelvis,
        vel,
        quat,
        racket,
        serve,
        saveability_critic=stub,
        use_regret=False,  # type: ignore[arg-type]
    )
    assert torch.equal(chosen_off, chosen_plain)


def test_cold_critic_is_ignored_and_aim_alpha_blend_falls_back_on_invalid() -> None:
    cfg = CoachBuffConfig(aim_alpha=0.5)
    coach = WeaknessTargetingCoach(cfg)
    k = 8
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.5, 4.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    cold = ThreeHeadSaveabilityCritic()
    assert not cold.has_warm_head("pi")
    torch.manual_seed(9)
    v_cold, _, _ = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve, saveability_critic=cold)
    torch.manual_seed(9)
    v_none, _, _ = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    assert torch.equal(v_cold, v_none)

    # Invalid shots (below min_hit_z) must keep raw physics regardless of aim_alpha.
    low = p0.clone()
    low[:, 2] = 0.10
    v_low, valid_low, _ = coach.sample_aimed_velocities(low, v_raw, pelvis, vel, quat, racket, serve)
    assert not bool(valid_low.any().item())
    assert torch.equal(v_low, v_raw)


def test_opening_serve_targets_stay_legal_and_under_serve_speed_cap() -> None:
    cfg = CoachBuffConfig()
    coach = WeaknessTargetingCoach(cfg)
    torch.manual_seed(13)
    k = 400
    p0 = torch.tensor([[-2.5, 0.0, 1.0]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[4.0, 0.0, 3.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.ones(k, dtype=torch.bool)

    v_final, valid, _cells = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    assert bool(valid.any().item()), "a 1.0 m serve contact must still produce legal aimed serves"
    # Invalid candidates keep raw physics; valid ones stay under the legal serve cap.
    assert torch.equal(v_final[~valid], v_raw[~valid])
    assert bool((v_final.norm(dim=-1) <= cfg.serve_max_speed + 1e-4).all().item())
    land, clearance = _reference_landing_and_net(p0[valid], v_final[valid])
    assert bool((land[:, 0] >= 2.2 - 0.05).all() and (land[:, 0] <= 5.6 + 0.05).all())
    assert bool((land[:, 1].abs() <= 2.1 + 0.05).all())
    assert bool((clearance >= 0.12 - 1e-4).all())


def test_difficulty_governor_steps_down_inside_and_up() -> None:
    cfg = CoachBuffConfig(init_level=0.5, level_step=0.04, min_rallies_for_update=8)
    coach = WeaknessTargetingCoach(cfg)
    assert coach.coach_level == pytest.approx(0.5)

    # Too few rallies: level must hold and the EMA must stay uninitialized.
    m = coach.update_difficulty(0.9, 3)
    assert coach.coach_level == pytest.approx(0.5)
    assert coach.ema_win_coach is None
    assert m["Coach/level"] == pytest.approx(0.5)

    # Below the lower edge -> step down.
    m = coach.update_difficulty(0.20, 20)
    assert coach.ema_win_coach == pytest.approx(0.20)
    assert coach.coach_level == pytest.approx(0.46)
    assert m["Coach/level"] == pytest.approx(0.46)

    # Inside [0.32, 0.58] -> hold.
    for _ in range(10):
        coach.update_difficulty(0.45, 20)
    held = coach.coach_level
    assert 0.32 <= coach.ema_win_coach <= 0.58
    assert coach.coach_level == pytest.approx(held)

    # Above the upper edge -> step up, clamped at max_level.
    coach.coach_level = 0.5
    coach.ema_win_coach = 0.5
    for _ in range(40):
        coach.update_difficulty(0.90, 20)
    assert coach.coach_level == pytest.approx(cfg.max_level)
    assert coach.ema_win_coach > cfg.target_win_hi

    # Clamped at min_level too.
    coach.coach_level = 0.02
    coach.ema_win_coach = 0.5
    for _ in range(40):
        coach.update_difficulty(0.05, 20)
    assert coach.coach_level == pytest.approx(cfg.min_level)


def test_governor_metrics_track_level_derived_caps_and_top_weak_cell() -> None:
    coach = WeaknessTargetingCoach(CoachBuffConfig(init_level=0.0))
    coach.cell_miss_ema.fill_(0.1)
    coach.cell_miss_ema[12] = 0.8
    m = coach.update_difficulty(0.45, 0)
    assert m["Coach/v_cap"] == pytest.approx(1.95)
    assert m["Coach/margin_m"] == pytest.approx(0.45)
    assert m["Coach/v_req_cap"] == pytest.approx(1.80)
    assert m["Coach/top_weak_cell"] == 12.0
    assert m["Coach/max_miss_ema"] == pytest.approx(0.8, abs=1e-6)

    coach.coach_level = 1.0
    m = coach.update_difficulty(0.45, 0)
    assert m["Coach/v_cap"] == pytest.approx(2.55)
    assert m["Coach/margin_m"] == pytest.approx(0.15)
    assert m["Coach/v_req_cap"] == pytest.approx(2.50)


def test_coach_state_dict_round_trip() -> None:
    coach = WeaknessTargetingCoach(CoachBuffConfig())
    torch.manual_seed(2)
    land = torch.stack(
        (torch.empty(40).uniform_(-6.2, -1.2), torch.empty(40).uniform_(-2.44, 2.44)),
        dim=-1,
    )
    coach.record_learner_outcomes(land, torch.rand(40) < 0.5)
    coach.update_difficulty(0.70, 30)

    state = coach.state_dict()
    restored = WeaknessTargetingCoach(CoachBuffConfig())
    restored.load_state_dict(state)
    assert restored.coach_level == pytest.approx(coach.coach_level)
    assert restored.ema_win_coach == pytest.approx(coach.ema_win_coach)
    assert torch.equal(restored.cell_miss_ema, coach.cell_miss_ema)
    assert torch.equal(restored.cell_counts, coach.cell_counts)
    # A fresh coach must NOT match, proving the round-trip actually carried state.
    fresh = WeaknessTargetingCoach(CoachBuffConfig())
    assert not torch.equal(fresh.cell_miss_ema, coach.cell_miss_ema)
    # None EMA survives the round-trip.
    cold = WeaknessTargetingCoach(CoachBuffConfig())
    cold.load_state_dict(cold.state_dict())
    assert cold.ema_win_coach is None


# --------------------------------------------------------------------------------------------
# Partition
# --------------------------------------------------------------------------------------------


def test_partition_5way_sums_exactly_and_matches_4way_without_coach() -> None:
    for n in (4, 8, 37, 128, 512, 4096):
        counts = partition_5way_courts(n, 0.20, 0.12, 0.35, 0.25, 0.08)
        assert sum(counts) == n
        assert all(c >= 0 for c in counts)

    # frac_coach == 0 must be exactly the untouched 4-way partition.
    for n in (4, 8, 37, 128, 512, 4096):
        for fracs in ((0.35, 0.25, 0.20, 0.20), (0.20, 0.15, 0.55, 0.10), (1.0, 0.0, 0.0, 0.0)):
            four = partition_opponent_courts(n, *fracs)
            five = partition_5way_courts(n, fracs[0], fracs[1], fracs[2], 0.0, fracs[3])
            assert five == (*four[:3], 0, four[3])

    # The V7 mix on 512 courts must give exactly 25% coach = 128 courts.
    counts = partition_5way_courts(512, 0.20, 0.12, 0.35, 0.25, 0.08)
    assert counts[3] == 128

    with pytest.raises(ValueError):
        partition_5way_courts(0, 0.2, 0.2, 0.2, 0.2, 0.2)
    with pytest.raises(ValueError):
        partition_5way_courts(16, 0.2, 0.2, 0.2, -0.1, 0.2)
    with pytest.raises(ValueError):
        partition_5way_courts(16, 0.0, 0.0, 0.0, 0.0, 0.0)


# --------------------------------------------------------------------------------------------
# Export purity
# --------------------------------------------------------------------------------------------


def test_torchscript_export_contains_no_coach_or_physics_tokens() -> None:
    core = V3EndToEndGRUCore().eval()
    core.obs_norm.update(torch.randn(64, 140) * 1.5 - 0.25)
    scripted = export_v3_torchscript(core)
    code = scripted.code.lower()
    for token in ("coach", "buff", "aimbot", "rk4", "saveability", "grpo"):
        assert token not in code, f"exported policy leaked token {token!r}"


def test_coach_module_is_not_imported_by_the_export_package() -> None:
    import badmintonlab_game.be2e_v3 as pkg
    import badmintonlab_game.be2e_v3.e2e_gru_policy as export_mod

    for mod in (pkg, export_mod):
        src = open(mod.__file__, encoding="utf-8").read()
        assert "v2_coach_buff" not in src, f"{mod.__name__} must never import the coach module"
    # Nothing from the coach module is re-exported into the package namespace.
    assert "WeaknessTargetingCoach" not in dir(pkg)
    assert "CoachBuffConfig" not in dir(pkg)
    assert "compute_coach_kinematic_assist" not in dir(pkg)
    # The training-only teacher is the only in-package module allowed to import the coach.
    import badmintonlab_game.be2e_v3.v2_teacher_gpu as teacher_mod

    assert "v2_coach_buff" in open(teacher_mod.__file__, encoding="utf-8").read()
    assert not hasattr(export_mod, "v2_coach_buff")


def test_coach_module_has_zero_isaac_imports() -> None:
    import badmintonlab_game.be2e_v3.v2_coach_buff as mod

    src = open(mod.__file__, encoding="utf-8").read()
    for token in ("isaaclab", "isaacsim", "omni.", "AppLauncher", "gymnasium"):
        assert token not in src, f"coach module must stay pure PyTorch, found {token!r}"


def test_math_helpers_are_finite_for_degenerate_batches() -> None:
    cfg = CoachBuffConfig()
    empty = torch.zeros((0, 3))
    vel, valid = solve_ballistic_launch_vel(empty, torch.zeros((0, 2)), torch.zeros(0), max_speed=torch.zeros(0))
    assert vel.shape == (0, 3) and valid.shape == (0,)
    coach = WeaknessTargetingCoach(cfg)
    v, ok, cells = coach.sample_aimed_velocities(
        empty,
        empty,
        empty,
        empty,
        torch.zeros((0, 4)),
        empty,
        torch.zeros(0, dtype=torch.bool),
    )
    assert v.shape == (0, 3) and ok.shape == (0,) and cells.shape == (0,)
    assert math.isfinite(coach.margin_m) and math.isfinite(coach.v_cap) and math.isfinite(coach.v_req_cap)


def test_exploration_never_discards_a_usable_aim() -> None:
    """Regression: the explore branch must draw only among VALID candidates.

    Picking uniformly from all ``M`` candidates used to throw away a solvable aim whenever the
    random draw landed on an invalid candidate, even though ``argmax`` had a valid one.
    """
    torch.manual_seed(3)
    cfg = CoachBuffConfig(num_candidates=6, explore_pick_prob=1.0, smash_prob=0.0)
    coach = WeaknessTargetingCoach(cfg)
    k = 2000
    # Low contact height so candidate validity is genuinely mixed (net clearance failures).
    p0 = torch.tensor([[-3.0, 0.3, 0.60]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[10.0, 1.0, 3.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.5, 0.0, 0.9]]).expand(k, 3).contiguous()
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.2, 0.3, 1.2]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    _, valid_explore, cells_explore = coach.sample_aimed_velocities(
        p0, v_raw, pelvis, torch.zeros(k, 3), quat, racket, serve
    )
    torch.manual_seed(3)
    coach_best = WeaknessTargetingCoach(CoachBuffConfig(num_candidates=6, explore_pick_prob=0.0, smash_prob=0.0))
    _, valid_best, _ = coach_best.sample_aimed_velocities(p0, v_raw, pelvis, torch.zeros(k, 3), quat, racket, serve)

    assert bool(valid_explore.any().item())
    # Full exploration must not lose availability relative to pure argmax.
    assert float(valid_explore.float().mean()) >= float(valid_best.float().mean()) - 1e-6
    # ...and must still spread across the grid rather than collapsing onto one cell.
    assert len(set(cells_explore.tolist())) >= 5


def test_aimbot_canonicalization_preserves_z_for_both_sides() -> None:
    """Regression: rotating into a canonical frame must negate x/y only, never z.

    Multiplying the whole 3-vector by the side sign flipped ``z`` as well, which pushed every
    side-1 coach contact below ``min_hit_z`` and silently disabled the aimbot on those courts.
    """
    from badmintonlab_game.be2e_v3.saveability_critic import rot_z180_quat

    # Player 0 owns court-local x<0, player 1 owns x>0. A coach on ``side`` hits from its own half.
    for side, sgn, court_local in (
        (0, 1.0, [[-2.5, 0.7, 1.8]]),
        (1, -1.0, [[2.5, 0.7, 1.8]]),
    ):
        court_local_t = torch.tensor(court_local)
        s = torch.tensor([[sgn]])
        rot = court_local_t * s
        canon = torch.cat((rot[:, :2], court_local_t[:, 2:3]), dim=-1)
        assert canon[0, 2].item() == pytest.approx(1.8), "z must survive canonicalization"
        # The hitter's own half must be x<0 in its canonical frame.
        assert canon[0, 0].item() < 0.0

        # A side-1 coach contact must still solve, not be rejected by the height gate.
        vel, valid = solve_ballistic_launch_vel(
            canon, torch.tensor([[4.0, 0.5]]), torch.tensor([24.0]), max_speed=torch.tensor([26.0])
        )
        assert bool(valid.item()), f"side-{side} coach contact must produce a usable aim"
        assert float(vel[0, 2]) > 0.0

    # The learner quaternion needs the dedicated 180-deg rotation, not a plain sign flip.
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    assert torch.allclose(rot_z180_quat(q), torch.tensor([[-1.0, 0.0, 0.0, 0.0]]))


# --------------------------------------------------------------------------------------------
# VR+ upgrades: zero abrupt braking, hard dead-ball gate, time-aware lead, bounded aiming,
# and per-court state-conditioned weakness memory
# --------------------------------------------------------------------------------------------


def test_kinematic_assist_high_speed_turn_never_abruptly_brakes() -> None:
    """Regression: a robot sprinting perpendicular to target faster than v_cap must never brake > max_dv."""
    cfg = CoachBuffConfig(v_cap_min=1.95, v_cap_max=2.55, assist_max_dv=0.12)
    root = torch.tensor([[-3.0, 0.0, 0.66]])
    # Sprinting sideways at 3.30 m/s (> v_cap=2.25) while target is straight ahead (+x)
    lin = torch.tensor([[0.0, 3.30, -0.05]])
    ang = torch.zeros(1, 3)
    grav = torch.tensor([[0.0, 0.0, -1.0]])
    target = torch.tensor([[-1.5, 0.0]])
    vel, modified = compute_coach_kinematic_assist(
        root, lin, ang, grav, target, torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.bool), 0.5, cfg
    )
    assert bool(modified.item())
    dv = float((vel[0, :2] - lin[0, :2]).norm().item())
    assert dv <= cfg.assist_max_dv + 1e-6, f"abrupt brake detected: dv={dv:.4f} > {cfg.assist_max_dv}"
    # Must not speed up beyond current speed when already over v_cap, and must nudge toward +x.
    assert float(vel[0, :2].norm().item()) <= float(lin[0, :2].norm().item()) + 1e-5
    assert float(vel[0, 0].item()) > 0.0
    assert float(vel[0, 2].item()) == pytest.approx(-0.05)


def test_regret_gating_hard_gates_all_dead_candidates_to_raw_physics() -> None:
    """Regression: when every candidate has p_feas < min_p_feas, raw velocity must stay untouched."""
    cfg = CoachBuffConfig(min_p_feas=0.20, explore_pick_prob=0.5)
    coach = WeaknessTargetingCoach(cfg)
    k = 32
    p0 = torch.tensor([[-2.6, 0.1, 1.6]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[11.0, 0.5, 5.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.zeros(k, dtype=torch.bool)

    class _AllDeadStub(torch.nn.Module):
        def has_warm_head(self, head: str) -> bool:
            return head == "pi"

        def predict_scores(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
            n = int(feats.shape[0])
            return {"p_pi": torch.full((n,), 0.01), "p_feas": torch.full((n,), 0.01)}

    v_out, valid, _cells = coach.sample_aimed_velocities(
        p0,
        v_raw,
        pelvis,
        vel,
        quat,
        racket,
        serve,
        saveability_critic=_AllDeadStub(),  # type: ignore[arg-type]
    )
    assert not bool(valid.any().item())
    assert torch.equal(v_out, v_raw)


def test_lead_target_time_aware_taper_converges_to_exact_strike_point() -> None:
    pelvis = torch.tensor([[-4.5, 0.0]] * 3)
    target = torch.tensor([[-2.0, 0.5]] * 3)
    should_hit = torch.ones(3, dtype=torch.bool)
    anchor_t = torch.tensor([0.80, 0.30, 0.10])

    full_led = compute_lead_target_xy(pelvis, target, should_hit)
    tapered = compute_lead_target_xy(pelvis, target, should_hit, anchor_t=anchor_t)

    # Early in flight (0.80 s >= 0.47 s): full lead.
    assert torch.allclose(tapered[0], full_led[0], atol=1e-6)
    # Mid-flight (0.30 s): strictly partial lead.
    d_full = float((full_led[0] - target[0]).norm().item())
    d_mid = float((tapered[1] - target[1]).norm().item())
    assert 0.2 * d_full < d_mid < 0.8 * d_full
    # Near impact (0.10 s <= 0.12 s): zero overshoot, exact strike point.
    assert torch.equal(tapered[2], target[2])


def test_bounded_natural_aiming_polishes_in_bounds_and_rejects_wild_deflections() -> None:
    cfg = CoachBuffConfig(
        max_aim_angle_deg=14.0,
        max_aim_speed_rel=0.22,
        num_candidates=4,
        explore_pick_prob=0.0,
        anti_pos_prob=0.0,
    )
    coach = WeaknessTargetingCoach(cfg)
    p0 = torch.tensor([[-2.5, 0.0, 1.8]])
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]])
    vel = torch.zeros(1, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    racket = torch.tensor([[-3.0, -0.3, 0.9]])
    serve = torch.zeros(1, dtype=torch.bool)

    # 1. Construct a physical raw shot heading slightly out of bounds (y = +2.80 > singles sideline 2.59).
    v_wide, ok_wide = solve_ballistic_launch_vel(
        p0, torch.tensor([[4.6, 2.80]]), torch.tensor([20.0]), max_speed=torch.tensor([24.0])
    )
    assert bool(ok_wide.item())
    torch.manual_seed(7)
    v_pol, ok_pol, _ = coach.sample_aimed_velocities(p0, v_wide, pelvis, vel, quat, racket, serve)
    assert bool(ok_pol.item()), "near-raw in-bounds polish should rescue a slightly wide physical swing"
    cos_a = float((v_pol * v_wide).sum() / (v_pol.norm() * v_wide.norm()).clamp_min(1e-6))
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    rel_spd = abs(float(v_pol.norm().item()) - float(v_wide.norm().item())) / float(v_wide.norm().item())
    assert ang_deg <= 14.0 + 1e-3, f"deflection {ang_deg:.2f} deg exceeded 14 deg"
    assert rel_spd <= 0.22 + 1e-4, f"speed change {rel_spd:.3f} exceeded 0.22"
    land, clearance = _reference_landing_and_net(p0, v_pol)
    assert float(land[0, 0].item()) > 0.5 and float(land[0, 0].item()) < BS.COURT_HALF_LEN
    assert abs(float(land[0, 1].item())) < BS.SINGLES_HALF_W
    assert float(clearance[0].item()) >= cfg.min_net_clearance_m - 1e-3

    # 2. Planned pre-contact target aligned with v_raw lands right on the planned target.
    plan_c = torch.tensor([[4.4, -1.8]])
    v_aligned, ok_al = solve_ballistic_launch_vel(
        p0, torch.tensor([[4.7, -1.5]]), torch.tensor([22.0]), max_speed=torch.tensor([24.0])
    )
    assert bool(ok_al.item())
    coach.cell_miss_ema.fill_(0.05)
    plan_cell = int(coach.point_to_cell(torch.tensor([[-4.4, 1.8]])).item())
    coach.cell_miss_ema[plan_cell] = 0.95
    v_hit, ok_hit, _ = coach.sample_aimed_velocities(
        p0, v_aligned, pelvis, vel, quat, racket, serve, planned_target_xy_coach=plan_c
    )
    assert bool(ok_hit.item())
    land_h, _ = _reference_landing_and_net(p0, v_hit)
    assert float((land_h[0, :2] - plan_c[0]).norm().item()) < 0.05

    # 3. Backward shank and steep downward net-smash fault must NOT be rescued.
    p0_bad = torch.tensor([[-2.5, 0.0, 1.6], [-2.5, 0.0, 0.8]])
    v_bad = torch.tensor([[-4.0, 1.0, 2.0], [10.0, 0.0, -5.0]])
    v_out, ok_bad, _ = coach.sample_aimed_velocities(
        p0_bad,
        v_bad,
        pelvis.expand(2, 3),
        vel.expand(2, 3),
        quat.expand(2, 4),
        racket.expand(2, 3),
        serve.expand(2),
    )
    assert not bool(ok_bad.any().item())
    assert torch.equal(v_out, v_bad)


def test_per_court_conditional_memory_adapts_independently_and_round_trips() -> None:
    cfg = CoachBuffConfig(anti_pos_prob=0.0, explore_eps=0.0, explore_pick_prob=0.0, court_cond_decay=0.80)
    coach = WeaknessTargetingCoach(cfg, num_courts=2)

    # Verify learner_pos_to_state covers all 6 (2 depth x 3 lateral) states cleanly.
    probes = torch.tensor(
        [
            [-2.0, -1.5],  # front-fh -> 0
            [-2.0, 0.0],  # front-mid -> 1
            [-2.0, 1.5],  # front-bh -> 2
            [-4.8, -1.5],  # back-fh -> 3
            [-4.8, 0.0],  # back-mid -> 4
            [-4.8, 1.5],  # back-bh -> 5
        ]
    )
    assert learner_pos_to_state(probes).tolist() == list(range(NUM_LEARNER_STATES))

    # Court 0: when learner is front-fh ([-2.8, -0.8]), fails cell 12 (deep-mid) and saves cell 10 (deep-fh).
    # Court 1: opposite! Fails cell 10 and saves cell 12 from the exact same stance (both reachable <= v_req_cap).
    # Court 0: when learner is back-bh ([-4.8, 1.5]), fails cell 8 (mid-bh).
    n_rep = 12
    front_fh = torch.tensor([[-2.8, -0.8]]).expand(n_rep, 2)
    back_bh = torch.tensor([[-4.8, 1.5]]).expand(n_rep, 2)
    xy_c12 = torch.tensor([[-5.3, 0.0]]).expand(n_rep, 2)
    xy_c10 = torch.tensor([[-5.3, -2.0]]).expand(n_rep, 2)
    xy_c8 = torch.tensor([[-3.4, 1.0]]).expand(n_rep, 2)
    s0 = torch.zeros(n_rep, dtype=torch.long)
    s1 = torch.ones(n_rep, dtype=torch.long)
    trues = torch.ones(n_rep, dtype=torch.bool)
    falses = torch.zeros(n_rep, dtype=torch.bool)

    coach.record_conditional_outcomes(xy_c12, front_fh, trues, court_slots=s0)
    coach.record_conditional_outcomes(xy_c10, front_fh, falses, court_slots=s0)
    coach.record_conditional_outcomes(xy_c10, front_fh, trues, court_slots=s1)
    coach.record_conditional_outcomes(xy_c12, front_fh, falses, court_slots=s1)
    coach.record_conditional_outcomes(xy_c8, back_bh, trues, court_slots=s0)

    eff = coach.effective_miss_ema(
        torch.tensor([[-2.8, -0.8], [-2.8, -0.8], [-4.8, 1.5]]),
        court_slots=torch.tensor([0, 1, 0]),
    )
    assert float(eff[0, 12].item()) > 0.75 and float(eff[0, 10].item()) < 0.15
    assert float(eff[1, 10].item()) > 0.75 and float(eff[1, 12].item()) < 0.15
    assert float(eff[2, 8].item()) > 0.75

    # Pre-contact target selection obeys V2's tactical contract and respects per-court weaknesses.
    torch.manual_seed(17)
    k = 600
    tgt_0, arc_0, cells_0 = coach.select_pre_contact_targets(
        torch.tensor([[-2.8, -0.8]]).expand(k, 2), court_slots=torch.zeros(k, dtype=torch.long)
    )
    tgt_1, arc_1, cells_1 = coach.select_pre_contact_targets(
        torch.tensor([[-2.8, -0.8]]).expand(k, 2), court_slots=torch.ones(k, dtype=torch.long)
    )
    for tgt, arc in ((tgt_0, arc_0), (tgt_1, arc_1)):
        assert bool((tgt[:, 0] >= 0.80).all() and (tgt[:, 0] <= 6.20).all())
        assert bool((tgt[:, 1].abs() <= 2.30).all())
        assert bool((arc.abs() <= 1.0).all())
    assert int((cells_0 == 12).sum().item()) > 2 * int((cells_1 == 12).sum().item())
    assert int((cells_1 == 10).sum().item()) > 2 * int((cells_0 == 10).sum().item())

    # State dict round-trip preserves exact conditional tables and handles mismatched num_courts safely.
    sd = coach.state_dict()
    same_n = WeaknessTargetingCoach(cfg, num_courts=2)
    same_n.load_state_dict(sd)
    assert torch.equal(same_n.cond_miss_ema, coach.cond_miss_ema)
    assert torch.equal(same_n.cond_counts, coach.cond_counts)
    assert torch.equal(same_n.court_cond_miss_ema, coach.court_cond_miss_ema)
    assert torch.equal(same_n.court_cond_counts, coach.court_cond_counts)

    diff_n = WeaknessTargetingCoach(cfg, num_courts=4)
    diff_n.load_state_dict(sd)
    assert torch.equal(diff_n.cond_miss_ema, coach.cond_miss_ema)
    assert diff_n.court_cond_miss_ema.shape == (4, NUM_LEARNER_STATES, NUM_CELLS)


# --------------------------------------------------------------------------------------------
# Zero-obs-distortion teacher upgrades: tactical home_xy, adaptive 4-height intercept,
# in-cone 8-candidate search, wrong-footing, and mixed pro serves + level-coupled aggression
# --------------------------------------------------------------------------------------------


def test_tactical_home_xy_shades_forward_after_drops_deep_after_clears_and_respects_mask() -> None:
    targets = torch.tensor([[1.4, 1.8], [5.8, -1.8], [3.5, 0.0]])
    ball_pos = torch.tensor([[-2.0, 0.0, 1.5], [-2.0, 0.0, 1.5], [-2.0, 0.0, 1.5]])
    should_hit = torch.tensor([True, True, True])
    default_home = torch.tensor([[-3.35, 0.0], [-3.35, 0.0], [-3.10, 0.25]])
    mask = torch.tensor([True, True, False])

    home = compute_tactical_home_xy(targets, ball_pos, should_hit, default_home_xy=default_home, mask=mask)
    # Row 0 (front drop to +y): pushes forward and shades slightly toward +y straight line.
    assert float(home[0, 0].item()) > -2.85 and float(home[0, 1].item()) > 0.25
    # Row 1 (deep clear to -y): recovers deeper and shades slightly toward -y straight line.
    assert float(home[1, 0].item()) < -3.65 and float(home[1, 1].item()) < -0.25
    # Row 2 (mask=False): pure V2 slot remains bit-identical to default_home.
    assert torch.equal(home[2], default_home[2])
    # Strictly inside V2 Stage-3 tactical home range [-5.2, -1.5] x [-1.6, 1.6].
    assert bool((home[:, 0] >= -5.2).all() and (home[:, 0] <= -1.5).all())
    assert bool((home[:, 1].abs() <= 1.6).all())


def test_adaptive_intercept_anchor_attacks_early_overhead_and_rescues_low_when_stretched() -> None:
    # Row 0: coach is close -> can reach 1.65 m early overhead intercept.
    # Row 1: coach is stretched far -> only 0.75 m low rescue fits the reach budget.
    pelvis = torch.tensor([[-3.0, 0.0], [-5.5, -2.0]])
    land_xy = torch.tensor([[-2.9, 0.1], [-2.0, 1.5]])
    t_land = torch.tensor([0.90, 1.50])
    preds_4h = {
        1.65: {
            "reached_target": torch.tensor([True, True]),
            "p_imp": torch.tensor([[-2.9, 0.1, 1.65], [-2.4, 1.2, 1.65]]),
            "t_imp": torch.tensor([0.45, 0.55]),
        },
        1.40: {
            "reached_target": torch.tensor([True, True]),
            "p_imp": torch.tensor([[-2.9, 0.1, 1.40], [-2.3, 1.3, 1.40]]),
            "t_imp": torch.tensor([0.55, 0.70]),
        },
        1.05: {
            "reached_target": torch.tensor([True, True]),
            "p_imp": torch.tensor([[-2.9, 0.1, 1.05], [-2.2, 1.4, 1.05]]),
            "t_imp": torch.tensor([0.68, 0.85]),
        },
        0.75: {
            "reached_target": torch.tensor([True, True]),
            "p_imp": torch.tensor([[-2.9, 0.1, 0.75], [-2.1, 1.5, 0.75]]),
            "t_imp": torch.tensor([0.80, 2.20]),
        },
    }
    anc, at = select_adaptive_intercept_anchor(preds_4h, pelvis, land_xy, t_land, v_reach=2.35)
    assert float(at[0].item()) == pytest.approx(0.45), "close coach should attack early at 1.65 m"
    assert torch.allclose(anc[0], preds_4h[1.65]["p_imp"][0, :2])
    assert float(at[1].item()) == pytest.approx(2.20), "stretched coach should drop to 0.75 m low rescue"
    assert torch.allclose(anc[1], preds_4h[0.75]["p_imp"][1, :2])


def test_in_cone_8_candidate_search_steers_unplanned_champion_shot_within_14deg_cone() -> None:
    """Champion-VR+ (no planned target) searches the <=14 deg wrist-flick cone toward weak zones."""
    cfg = CoachBuffConfig(
        num_candidates=8,
        max_aim_angle_deg=14.0,
        max_aim_speed_rel=0.22,
        explore_pick_prob=0.0,
        anti_pos_prob=0.0,
        wrong_foot_weight=0.0,
    )
    coach = WeaknessTargetingCoach(cfg)
    # Learner-side +y (lat indices 3,4 -> coach-side -y) is weak; center/forehand is strong.
    coach.cell_miss_ema.fill_(0.05)
    for d in range(3):
        coach.cell_miss_ema[d * 5 + 3] = 0.95
        coach.cell_miss_ema[d * 5 + 4] = 0.95

    p0 = torch.tensor([[-2.5, 0.0, 1.8]])
    v_center, ok_c = solve_ballistic_launch_vel(
        p0, torch.tensor([[4.0, 0.0]]), torch.tensor([22.0]), max_speed=torch.tensor([24.0])
    )
    assert bool(ok_c.item())
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]])
    vel = torch.zeros(1, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    racket = torch.tensor([[-3.0, -0.3, 0.9]])
    serve = torch.zeros(1, dtype=torch.bool)

    torch.manual_seed(19)
    v_out, ok_out, _ = coach.sample_aimed_velocities(p0, v_center, pelvis, vel, quat, racket, serve)
    assert bool(ok_out.item())
    cos_a = float((v_out * v_center).sum() / (v_out.norm() * v_center.norm()).clamp_min(1e-6))
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    rel_spd = abs(float(v_out.norm().item()) - float(v_center.norm().item())) / float(v_center.norm().item())
    assert ang_deg <= 14.0 + 1e-3
    assert rel_spd <= 0.22 + 1e-4
    land, clearance = _reference_landing_and_net(p0, v_out)
    # Steered meaningfully toward coach -y (learner +y weak zone) while staying strictly inside 14 deg!
    assert float(land[0, 1].item()) < -0.55, f"expected lateral steer toward weak side, got y={land[0, 1].item():.3f}"
    assert float(clearance[0].item()) >= cfg.min_net_clearance_m - 1e-3


def test_wrong_foot_bonus_exploits_learner_horizontal_momentum_symmetrically() -> None:
    cfg = CoachBuffConfig(
        num_candidates=8,
        max_aim_angle_deg=14.0,
        max_aim_speed_rel=0.22,
        explore_pick_prob=0.0,
        anti_pos_prob=0.0,
        wrong_foot_weight=0.80,
    )
    coach = WeaknessTargetingCoach(cfg)
    coach.cell_miss_ema.fill_(0.30)  # uniform heatmap -> wrong-foot bonus decides direction cleanly

    p0 = torch.tensor([[-2.5, 0.0, 1.8]]).expand(2, 3).contiguous()
    v_center, ok_c = solve_ballistic_launch_vel(
        p0[:1], torch.tensor([[4.0, 0.0]]), torch.tensor([22.0]), max_speed=torch.tensor([24.0])
    )
    assert bool(ok_c.item())
    v_raw = v_center.expand(2, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(2, 3).contiguous()
    # Row 0: learner sprinting toward +y_l -> wrong-foot hits toward -y_l (coach +y).
    # Row 1: learner sprinting toward -y_l -> wrong-foot hits toward +y_l (coach -y).
    vel = torch.tensor([[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(2, 3).contiguous()
    serve = torch.zeros(2, dtype=torch.bool)

    torch.manual_seed(23)
    v_out, ok_out, _ = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    assert bool(ok_out.all().item())
    land, _ = _reference_landing_and_net(p0, v_out)
    assert float(land[0, 1].item()) > 0.50, f"expected wrong-foot to coach +y, got {land[0, 1].item():.3f}"
    assert float(land[1, 1].item()) < -0.50, f"expected wrong-foot to coach -y, got {land[1, 1].item():.3f}"


def test_mixed_pro_serves_cover_short_and_flick_zones_and_level_scales_aggression() -> None:
    cfg = CoachBuffConfig(anti_pos_prob=0.30, anti_pos_prob_max=0.65, smash_prob=0.35, smash_prob_max=0.55)
    coach = WeaknessTargetingCoach(cfg)
    coach.coach_level = 0.0
    assert coach.effective_anti_pos_prob == pytest.approx(0.30)
    assert coach.effective_smash_prob == pytest.approx(0.35)
    coach.coach_level = 1.0
    assert coach.effective_anti_pos_prob == pytest.approx(0.65)
    assert coach.effective_smash_prob == pytest.approx(0.55)

    zero_coach = WeaknessTargetingCoach(CoachBuffConfig(anti_pos_prob=0.0, smash_prob=0.0, init_level=1.0))
    assert zero_coach.effective_anti_pos_prob == 0.0
    assert zero_coach.effective_smash_prob == 0.0

    # Opening serves produce both short serves (x < 3.0) and deep flick serves (x > 4.2) inside legal box.
    torch.manual_seed(31)
    k = 300
    p0 = torch.tensor([[-2.5, 0.0, 1.0]]).expand(k, 3).contiguous()
    v_raw = torch.tensor([[6.0, 0.0, 4.0]]).expand(k, 3).contiguous()
    pelvis = torch.tensor([[-3.2, 0.0, 0.66]]).expand(k, 3).contiguous()
    vel = torch.zeros(k, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(k, 4).contiguous()
    racket = torch.tensor([[-3.0, -0.3, 0.9]]).expand(k, 3).contiguous()
    serve = torch.ones(k, dtype=torch.bool)
    v_srv, ok_srv, _ = coach.sample_aimed_velocities(p0, v_raw, pelvis, vel, quat, racket, serve)
    assert float(ok_srv.float().mean().item()) > 0.70
    land, clearance = _reference_landing_and_net(p0[ok_srv], v_srv[ok_srv])
    assert bool((land[:, 0] >= 2.2 - 0.05).all() and (land[:, 0] <= 5.6 + 0.05).all())
    assert bool((land[:, 1].abs() <= 2.1 + 0.05).all())
    assert bool((clearance >= 0.12 - 1e-4).all())
    n_short = int((land[:, 0] < 3.0).sum().item())
    n_flick = int((land[:, 0] > 4.2).sum().item())
    assert n_short > 30 and n_flick > 30, f"expected mixed short/flick serves, got short={n_short}, flick={n_flick}"
