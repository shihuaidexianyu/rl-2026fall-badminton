"""Offline unit & ballistics verification tests for ``AdaptiveWeaknessCoach`` and precision sparring assist."""

from __future__ import annotations

import torch

from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.ball_state import net_height_at_y, preview_ball_trajectory_fast
from badmintonlab_game.be2e.tactical import decode_tactical_action
from badmintonlab_game.be2e_v2pro.adaptive_coach import (
    MODE_ANTI_BIAS_CAMP,
    MODE_OPEN_CORNER_PUNISHER,
    MODE_TWO_SHOT_DIAGONAL,
    MODE_WEAKNESS_SNIPER,
    MODE_WRONG_FOOT,
    NUM_ZONES,
    AdaptiveWeaknessCoach,
    compute_precision_assist_velocity,
    zone_index_from_target_xy,
)


def _make_hl_obs(
    *,
    lx: float = 3.3,
    ly: float = 0.0,
    lvx: float = 0.0,
    lvy: float = 0.0,
    ball_y: float = 0.0,
    is_serve: bool = False,
    n: int = 8,
) -> torch.Tensor:
    obs = torch.zeros((n, OL.HL_DIM), dtype=torch.float32)
    s_opp = OL.HL_SLICES["opp_hist"]
    s_ball = OL.HL_SLICES["ball_hist"]
    s_sem = OL.HL_SLICES["semantics"]
    obs[:, s_opp.start + 0] = lx / 6.7
    obs[:, s_opp.start + 1] = ly / 2.6
    obs[:, s_opp.start + 4] = lvx / 3.0
    obs[:, s_opp.start + 5] = lvy / 3.0
    obs[:, s_ball.start + 1] = ball_y / 2.6
    obs[:, s_sem.start + 1] = 1.0 if is_serve else 0.0
    return obs


def test_weakness_memory_concentrates_on_high_failure_zones_with_floor() -> None:
    coach = AdaptiveWeaknessCoach(num_courts=64, device="cpu", ema_alpha=0.20, pfsp_power=2.0, pfsp_floor=0.06)
    # Learner fails 100% on back_wide_pos (5.6, +2.0) and front_center (1.6, 0.0), succeeds 100% on mid_center (3.4, 0.0)
    z_back_pos = int(zone_index_from_target_xy(torch.tensor([[5.6, 2.0]])).item())
    z_front_ctr = int(zone_index_from_target_xy(torch.tensor([[1.6, 0.0]])).item())
    z_mid_ctr = int(zone_index_from_target_xy(torch.tensor([[3.4, 0.0]])).item())
    assert len({z_back_pos, z_front_ctr, z_mid_ctr}) == 3

    pts = torch.tensor([[5.6, 2.0]] * 10 + [[1.6, 0.0]] * 10 + [[3.4, 0.0]] * 10)
    fails = torch.tensor([True] * 20 + [False] * 10)
    for _ in range(20):
        coach.record_zone_trials(pts, fails)

    assert coach.zone_loss_ema[z_back_pos] > 0.90
    assert coach.zone_loss_ema[z_front_ctr] > 0.90
    assert coach.zone_loss_ema[z_mid_ctr] < 0.10

    probs = coach.zone_sampling_probs()
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    assert probs[z_back_pos] > 8.0 * probs[z_mid_ctr]
    assert probs[z_front_ctr] > 8.0 * probs[z_mid_ctr]
    # Anti-collapse floor keeps every zone alive
    assert float(probs.min().item()) > 0.01


def test_coach_four_tactical_modes_and_roundtrip_bounds() -> None:
    coach = AdaptiveWeaknessCoach(num_courts=16, device="cpu")
    cids = torch.arange(8)

    # 1. Open-corner anti-creep punisher: forward-creeping Learner (lx=2.5, ly=+1.0) -> deep back opposite (-y)
    coach.court_mode[cids] = MODE_OPEN_CORNER_PUNISHER
    raw_front = coach.act_raw(_make_hl_obs(lx=2.5, ly=1.0, n=8), cids)
    tgt_f, arc_f, home_f, _, _ = decode_tactical_action(raw_front)
    assert (tgt_f[:, 0] > 5.2).all() and (tgt_f[:, 1] < -1.5).all() and (arc_f > 0.5).all()
    assert (home_f[:, 0] < -3.0).all()

    # Deep-camping Learner (lx=5.0, ly=-1.0) -> crisp front drop opposite (+y)
    raw_deep = coach.act_raw(_make_hl_obs(lx=5.0, ly=-1.0, n=8), cids)
    tgt_d, arc_d, _, _, _ = decode_tactical_action(raw_deep)
    assert (tgt_d[:, 0] < 2.2).all() and (tgt_d[:, 1] > 1.4).all() and (arc_d < 0.0).all()

    # 2. Wrong-foot momentum punisher: Learner sprinting right (+lvy) -> fire left (-y)
    coach.court_mode[cids] = MODE_WRONG_FOOT
    raw_wf = coach.act_raw(_make_hl_obs(lx=3.5, ly=0.0, lvx=1.5, lvy=1.8, n=8), cids)
    tgt_wf, _, _, _, _ = decode_tactical_action(raw_wf)
    assert (tgt_wf[:, 1] < -1.5).all()

    # 3. Two-shot diagonal drill: after back-right (5.5, +1.9) -> must flip to front-left (<2.2, <-1.5)
    coach.court_mode[cids] = MODE_TWO_SHOT_DIAGONAL
    coach.last_target_xy[cids] = torch.tensor([5.5, 1.9])
    coach.has_last_target[cids] = True
    raw_2s = coach.act_raw(_make_hl_obs(lx=3.5, ly=0.0, n=8), cids)
    tgt_2s, arc_2s, _, _, _ = decode_tactical_action(raw_2s)
    assert (tgt_2s[:, 0] < 2.2).all() and (tgt_2s[:, 1] < -1.5).all() and (arc_2s < 0.0).all()

    # 4. Serve override stays strictly legal across all modes
    coach.court_mode[cids] = MODE_WEAKNESS_SNIPER
    raw_srv = coach.act_raw(_make_hl_obs(lx=3.5, ly=0.0, is_serve=True, n=8), cids)
    tgt_s, _, _, _, _ = decode_tactical_action(raw_srv)
    assert (tgt_s[:, 0] >= 3.5).all() and (tgt_s[:, 0] <= 5.8).all() and (tgt_s[:, 1].abs() <= 2.2).all()

    # 5. Anti-Bias Flank Camper: tracks Learner's favorite spam side & camps on it (leaving opposite flank wide open!)
    coach_ab = AdaptiveWeaknessCoach(num_courts=256, device="cpu", ema_alpha=0.25)
    for _ in range(15):
        coach_ab.record_learner_attack_y(torch.full((32,), 1.5))  # Learner spams Coach's +y flank
    assert coach_ab.learner_attack_y_ema > 1.0
    all_ids = torch.arange(256)
    coach_ab.reset_courts(all_ids)
    # ~70% of courts camp on Learner's favorite (+y) flank, ~30% on opposite (-y) flank -> bilateral coverage!
    pos_frac = float((coach_ab.court_camp_sign > 0).float().mean().item())
    assert 0.55 <= pos_frac <= 0.85, f"Expected ~0.70 bias-camp ratio, got {pos_frac:.2f}"
    coach_ab.court_mode[:] = MODE_ANTI_BIAS_CAMP
    raw_ab = coach_ab.act_raw(_make_hl_obs(lx=3.5, ly=0.0, n=256), all_ids)
    _, _, home_ab, _, _ = decode_tactical_action(raw_ab)
    flank_mask = home_ab[:, 1].abs() > 1.2
    net_mask = home_ab[:, 0] > -2.3
    deep_mask = home_ab[:, 0] < -4.7
    assert 0.55 <= float(flank_mask.float().mean().item()) <= 0.85
    assert float(net_mask.float().mean().item()) >= 0.05
    assert float(deep_mask.float().mean().item()) >= 0.05
    assert (flank_mask | net_mask | deep_mask).all()


def test_precision_assist_respects_physical_envelope_and_improves_accuracy() -> None:
    torch.manual_seed(20261210)
    # Test across all 15 zones from realistic Coach contact locations
    coach = AdaptiveWeaknessCoach(num_courts=15, device="cpu")
    tgts = torch.stack((coach.zone_cx, coach.zone_cy), dim=-1).repeat(4, 1)  # 60 shots
    arcs = coach.zone_arc.repeat(4)
    n = tgts.shape[0]

    hit_pos = torch.stack(
        (
            torch.empty(n).uniform_(-4.6, -1.6),
            torch.empty(n).uniform_(-1.6, 1.6),
            torch.empty(n).uniform_(0.85, 1.85),
        ),
        dim=-1,
    )
    # Deliberately noisy real robot post-contact velocity (off-target by ~1.5-2.5 m)
    phys_vel = torch.stack(
        (
            torch.empty(n).uniform_(12.0, 18.0),
            torch.empty(n).uniform_(-4.0, 4.0),
            torch.empty(n).uniform_(3.5, 9.0),
        ),
        dim=-1,
    )

    v_out, applied = compute_precision_assist_velocity(
        hit_pos,
        phys_vel,
        tgts,
        arcs,
        assist_alpha=0.70,
        max_speed_mps=28.0,
        min_net_clearance_m=0.10,
    )
    assert float(applied.float().mean().item()) >= 0.85, f"Expected >=85% realizable assists, got {applied.float().mean():.2f}"

    # Every applied assist MUST respect real T1 speed cap, legal net clearance, and singles bounds!
    v_app = v_out[applied]
    p_app = hit_pos[applied]
    t_app = tgts[applied]
    speeds = v_app.norm(dim=-1)
    assert torch.isfinite(v_app).all()
    assert float(speeds.max().item()) <= 28.001
    assert float(speeds.min().item()) >= 7.499

    pv = preview_ball_trajectory_fast(p_app, v_app)
    net_h = net_height_at_y(pv["net_y_out"])
    assert pv["crossed_out"].all()
    assert (pv["net_z_out"] >= net_h + 0.095).all()
    land = pv["land_p"][:, :2]
    assert (land[:, 0] >= 0.74).all() and (land[:, 0] <= 6.46).all()
    assert (land[:, 1].abs() <= 2.49).all()

    # Accuracy strictly better than raw noisy phys_vel
    err_out = (land - t_app).norm(dim=-1).mean().item()
    pv_raw = preview_ball_trajectory_fast(p_app, phys_vel[applied])
    err_raw = (pv_raw["land_p"][:, :2] - t_app).norm(dim=-1).mean().item()
    assert err_out < 0.75 and err_out < 0.55 * err_raw, f"err_out={err_out:.3f} vs err_raw={err_raw:.3f}"


def test_precision_assist_rejects_impossible_superhuman_shots_cleanly() -> None:
    # From extreme deep corner (-5.8, -2.0, 0.5) to far back corner (6.0, +2.2) with tight speed cap 12 m/s -> impossible!
    hit_pos = torch.tensor([[-5.8, -2.0, 0.5], [-5.5, 2.0, 0.45]])
    phys_vel = torch.tensor([[10.0, 1.0, 6.0], [11.0, -1.0, 5.5]])
    tgt = torch.tensor([[6.0, 2.2], [6.0, -2.2]])
    arc = torch.tensor([0.5, 0.5])

    v_out, applied = compute_precision_assist_velocity(
        hit_pos, phys_vel, tgt, arc, assist_alpha=0.80, max_speed_mps=12.0
    )
    assert not applied.any()
    assert torch.allclose(v_out, phys_vel)
