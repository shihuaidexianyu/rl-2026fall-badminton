"""Pure-PyTorch unit tests for Stage 3 tactical self-play modules (no Isaac Sim required)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e import tactical as TAC
from badmintonlab_game.be2e.network import Be2eActorCritic
from badmintonlab_game.be2e.pfsp_pool import MATCH_BASE, MATCH_HIST, MATCH_SELF, PFSPOpponentPool
from badmintonlab_game.be2e.ppo import Be2ePPO
from badmintonlab_game.be2e.selfplay_env import SelfPlayHierarchicalVecEnv, _quat_rotate_x
from badmintonlab_game.be2e.stage3_eval import eval_matchup
from badmintonlab_game.be2e.tactical_baseline import (
    NUM_BASELINE_STYLES,
    STYLE_BACKHAND_LOCK,
    STYLE_CORNERS,
    STYLE_NET_RUSH,
    STYLE_WRONG_FOOT,
    RuleTacticalBaseline,
)
from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading, yaw_from_quat
from tensordict import TensorDict


def _quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    return torch.stack((torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)), dim=-1)


def test_tactical_action_decode_encode_and_zero_center():
    # Zero raw action maps cleanly to center-court target (3.5, 0), arc 0, home (-3.35, 0), intercept=True
    z = torch.zeros((4, OL.HL_ACT_DIM))
    tgt, arc, home, inc_gate, u = TAC.decode_tactical_action(z)
    assert torch.allclose(tgt, torch.tensor([[3.5, 0.0]]).expand(4, 2), atol=1e-6)
    assert torch.allclose(arc, torch.zeros(4), atol=1e-6)
    assert torch.allclose(home, torch.tensor([[-3.35, 0.0]]).expand(4, 2), atol=1e-6)
    assert inc_gate.all()
    assert torch.allclose(u, torch.zeros(4, OL.HL_ACT_DIM), atol=1e-6)

    # Extreme raw actions stay strictly inside legal singles court bounds & toggle intercept_gate
    extreme = torch.tensor(
        [[-100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]]
    )
    tgt_e, arc_e, home_e, inc_e, _ = TAC.decode_tactical_action(extreme)
    assert (tgt_e[:, 0] >= 0.8 - 1e-5).all() and (tgt_e[:, 0] <= 6.2 + 1e-5).all()
    assert (tgt_e[:, 1].abs() <= 2.3 + 1e-5).all()
    assert (arc_e.abs() <= 1.0 + 1e-5).all()
    assert (home_e[:, 0] >= -5.2 - 1e-5).all() and (home_e[:, 0] <= -1.5 + 1e-5).all()
    assert (home_e[:, 1].abs() <= 1.6 + 1e-5).all()
    assert (not bool(inc_e[0].item())) and bool(inc_e[1].item())

    # Exact 6D roundtrip for interior commands
    raw = torch.randn((16, OL.HL_ACT_DIM)) * 0.8
    t, a, h, _, u_rt = TAC.decode_tactical_action(raw)
    raw_rt = TAC.encode_tactical_action(t, a, h, u_rt[:, 5])
    assert torch.allclose(raw, raw_rt, atol=1e-4)


def test_180_degree_mirror_symmetry_low_and_high_level():
    """Rotating robots + shuttle by 180 deg around Z must give IDENTICAL 217-dim LL & 76-dim HL obs."""
    n = 6
    torch.manual_seed(7)
    p0_pos = torch.stack(
        (torch.empty(n).uniform_(-5.0, -1.0), torch.empty(n).uniform_(-2.0, 2.0), torch.full((n,), 0.68)), dim=-1
    )
    p0_vel = torch.randn((n, 3)) * 0.8
    p0_yaw = torch.empty(n).uniform_(-0.5, 0.5)
    p0_q = _quat_from_yaw(p0_yaw)
    grav_b = torch.tensor([[0.05, -0.03, -0.998]]).expand(n, 3)

    opp_pos = torch.stack(
        (torch.empty(n).uniform_(1.0, 5.0), torch.empty(n).uniform_(-2.0, 2.0), torch.full((n,), 0.68)), dim=-1
    )
    opp_vel = torch.randn((n, 3)) * 0.8
    opp_yaw = torch.empty(n).uniform_(math.pi - 0.5, math.pi + 0.5)

    ball_p = torch.stack(
        (torch.empty(n).uniform_(-3.0, 3.0), torch.empty(n).uniform_(-2.0, 2.0), torch.empty(n).uniform_(0.6, 2.5)),
        dim=-1,
    )
    ball_v = torch.randn((n, 3)) * 4.0
    racket_offset_w = torch.randn((n, 3)) * 0.3
    racket_vel_w = torch.randn((n, 3)) * 2.0
    racket_q = _quat_from_yaw(p0_yaw + 0.3)

    # Rotate EVERYTHING by 180 deg around Z for side 1
    def rot180(v: torch.Tensor) -> torch.Tensor:
        return torch.stack((-v[:, 0], -v[:, 1], v[:, 2]), dim=-1)

    p1_pos = rot180(p0_pos)
    p1_vel = rot180(p0_vel)
    p1_yaw = TAC.wrap_to_pi(p0_yaw + math.pi)
    p1_q = _quat_from_yaw(p1_yaw)
    opp1_pos = rot180(opp_pos)
    opp1_vel = rot180(opp_vel)
    opp1_yaw = TAC.wrap_to_pi(opp_yaw + math.pi)
    ball1_p = rot180(ball_p)
    ball1_v = rot180(ball_v)
    racket1_q = _quat_from_yaw(p1_yaw + 0.3)

    # Compare 76-dim HL obs
    h0 = TAC.TacticalHistory(n, "cpu")
    h1 = TAC.TacticalHistory(n, "cpu")
    sf0 = TAC.pack_agent_frame_7d(
        TAC.canonicalize_pos(p0_pos, 0), TAC.canonicalize_vel(p0_vel, 0), TAC.canonicalize_yaw(p0_yaw, 0), grav_b
    )
    of0 = TAC.pack_agent_frame_7d(
        TAC.canonicalize_pos(opp_pos, 0), TAC.canonicalize_vel(opp_vel, 0), TAC.canonicalize_yaw(opp_yaw, 0), grav_b
    )
    bf0 = TAC.pack_ball_frame_6d(TAC.canonicalize_pos(ball_p, 0), TAC.canonicalize_vel(ball_v, 0))
    h0.reset(torch.arange(n), sf0, of0, bf0)

    sf1 = TAC.pack_agent_frame_7d(
        TAC.canonicalize_pos(p1_pos, 1), TAC.canonicalize_vel(p1_vel, 1), TAC.canonicalize_yaw(p1_yaw, 1), grav_b
    )
    of1 = TAC.pack_agent_frame_7d(
        TAC.canonicalize_pos(opp1_pos, 1), TAC.canonicalize_vel(opp1_vel, 1), TAC.canonicalize_yaw(opp1_yaw, 1), grav_b
    )
    bf1 = TAC.pack_ball_frame_6d(TAC.canonicalize_pos(ball1_p, 1), TAC.canonicalize_vel(ball1_v, 1))
    h1.reset(torch.arange(n), sf1, of1, bf1)

    bp0_c, bv0_c = TAC.canonicalize_pos(ball_p, 0), TAC.canonicalize_vel(ball_v, 0)
    bp1_c, bv1_c = TAC.canonicalize_pos(ball1_p, 1), TAC.canonicalize_vel(ball1_v, 1)
    hl0 = TAC.build_stage3_hl_obs(h0, BS.preview_ball_trajectory(bp0_c, bv0_c), *BS.compute_ball_flags(bp0_c, bv0_c))
    hl1 = TAC.build_stage3_hl_obs(h1, BS.preview_ball_trajectory(bp1_c, bv1_c), *BS.compute_ball_flags(bp1_c, bv1_c))
    assert hl0.shape == (n, OL.HL_DIM)
    assert torch.allclose(hl0, hl1, atol=1e-5)

    # Compare 217-dim LL obs (heading-frame vectors and latched stroke must be invariant).
    z_j = torch.zeros((n, NUM_JOINTS))
    z_ang = torch.zeros((n, 3))
    tgt = torch.tensor([[4.5, -1.2]]).expand(n, 2)
    home = torch.tensor([[-3.4, 0.2]]).expand(n, 2)
    arc = torch.full((n,), 0.4)

    ll0 = OL.build_actor_obs(
        root_pos_court=TAC.canonicalize_pos(p0_pos, 0),
        yaw=TAC.canonicalize_yaw(yaw_from_quat(p0_q), 0),
        gravity_b=grav_b,
        lin_vel_h=world_to_heading(p0_vel, yaw_from_quat(p0_q)),
        ang_vel_b=z_ang,
        q_rel=z_j,
        qd=z_j,
        last_a_sent=z_j,
        hist1_q_rel=z_j,
        hist1_a_sent=z_j,
        hist2_q_rel=z_j,
        hist2_a_sent=z_j,
        racket_pos_h=world_to_heading(racket_offset_w, yaw_from_quat(p0_q)),
        racket_vel_h=world_to_heading(racket_vel_w, yaw_from_quat(p0_q)),
        racket_normal_h=world_to_heading(_quat_rotate_x(racket_q), yaw_from_quat(p0_q)),
        ball_pos_court=bp0_c,
        ball_vel_court=bv0_c,
        preview=BS.preview_ball_trajectory(bp0_c, bv0_c),
        home_pos_court=home,
        home_heading_err=TAC.wrap_to_pi(-TAC.canonicalize_yaw(yaw_from_quat(p0_q), 0)),
        target_landing_court=tgt,
        shot_arc=arc,
        ball_incoming=BS.compute_ball_flags(bp0_c, bv0_c)[0],
        is_serve=BS.compute_ball_flags(bp0_c, bv0_c)[1],
        req_stroke=torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
    )
    ll1 = OL.build_actor_obs(
        root_pos_court=TAC.canonicalize_pos(p1_pos, 1),
        yaw=TAC.canonicalize_yaw(yaw_from_quat(p1_q), 1),
        gravity_b=grav_b,
        lin_vel_h=world_to_heading(p1_vel, yaw_from_quat(p1_q)),
        ang_vel_b=z_ang,
        q_rel=z_j,
        qd=z_j,
        last_a_sent=z_j,
        hist1_q_rel=z_j,
        hist1_a_sent=z_j,
        hist2_q_rel=z_j,
        hist2_a_sent=z_j,
        racket_pos_h=world_to_heading(rot180(racket_offset_w), yaw_from_quat(p1_q)),
        racket_vel_h=world_to_heading(rot180(racket_vel_w), yaw_from_quat(p1_q)),
        racket_normal_h=world_to_heading(_quat_rotate_x(racket1_q), yaw_from_quat(p1_q)),
        ball_pos_court=bp1_c,
        ball_vel_court=bv1_c,
        preview=BS.preview_ball_trajectory(bp1_c, bv1_c),
        home_pos_court=home,
        home_heading_err=TAC.wrap_to_pi(-TAC.canonicalize_yaw(yaw_from_quat(p1_q), 1)),
        target_landing_court=tgt,
        shot_arc=arc,
        ball_incoming=BS.compute_ball_flags(bp1_c, bv1_c)[0],
        is_serve=BS.compute_ball_flags(bp1_c, bv1_c)[1],
        req_stroke=torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
    )
    assert ll0.shape == (n, OL.ACTOR_DIM)
    assert torch.allclose(ll0, ll1, atol=1e-5)


def test_rule_tactical_baseline_all_styles():
    base = RuleTacticalBaseline()
    obs = torch.zeros((4, OL.HL_DIM))
    s_opp = OL.HL_SLICES["opp_hist"]
    # Case 0: opponent crowded forward-left (x=2.0, y=+1.5) -> corners should hit deep-right with high arc
    obs[0, s_opp.start + 0] = 2.0 / 6.7
    obs[0, s_opp.start + 1] = 1.5 / 2.6
    # Case 1: opponent deep-right (x=5.0, y=-1.5) -> corners should drop short-left with low arc
    obs[1, s_opp.start + 0] = 5.0 / 6.7
    obs[1, s_opp.start + 1] = -1.5 / 2.6
    # Case 2: opponent sprinting toward +y (opp_vy=+1.8 m/s) -> wrong_foot hits behind them (-y)
    obs[2, s_opp.start + 0] = 3.0 / 6.7
    obs[2, s_opp.start + 1] = -0.5 / 2.6
    obs[2, s_opp.start + 5] = 1.8 / 3.0
    # Case 3: opening serve
    obs[3, OL.HL_SLICES["semantics"].start + 1] = 1.0

    tgt, arc, home, inc_sc = base.act_commands(obs, style_ids=STYLE_CORNERS)
    assert tgt[0, 0] > 4.5 and tgt[0, 1] < -1.0 and arc[0] > 0.3
    assert tgt[1, 0] < 2.2 and tgt[1, 1] > 1.0 and arc[1] < -0.2
    assert tgt[3, 0] > 4.0 and arc[3] > 0.3
    assert (inc_sc > 0.0).all()

    # Clearly out-of-bounds incoming ball -> baseline leaves it (intercept_score < INTERCEPT_THRESHOLD)
    obs_out = obs.clone()
    s_prev = OL.HL_SLICES["preview_court"]
    s_sem = OL.HL_SLICES["semantics"]
    obs_out[0, s_sem.start + 0] = 1.0  # ball_incoming
    obs_out[0, s_prev.start + 8] = -7.2 / 6.7  # land_x deep out
    obs_out[0, s_prev.start + 11] = 0.0  # land_in_my = False
    obs_out[1, s_sem.start + 0] = 1.0
    obs_out[1, s_prev.start + 8] = -4.0 / 6.7  # in bounds
    obs_out[1, s_prev.start + 11] = 1.0  # land_in_my = True
    _, _, _, inc_out = base.act_commands(obs_out, style_ids=STYLE_CORNERS)
    assert inc_out[0].item() < TAC.INTERCEPT_THRESHOLD and inc_out[1].item() > TAC.INTERCEPT_THRESHOLD

    tgt_wf, _, _, _ = base.act_commands(obs, style_ids=STYLE_WRONG_FOOT)
    assert tgt_wf[2, 1] < -1.0  # hits behind opponent's +y sprint

    tgt_bh, _, _, _ = base.act_commands(obs, style_ids=STYLE_BACKHAND_LOCK)
    assert tgt_bh[0, 1] < -1.0  # opp over-shifted to +y=1.5 -> switches down the line to -y
    assert tgt_bh[1, 1] > 1.0  # opp at -y=-1.5 -> pins backhand +y flank

    tgt_nr, arc_nr, home_nr, _ = base.act_commands(obs, style_ids=STYLE_NET_RUSH)
    assert tgt_nr[1, 0] < 1.6 and arc_nr[1] < -0.4 and home_nr[1, 0] > -2.6  # deep opp -> tight net drop & rush forward

    # All 8 styles produce valid finite bounded 6D actions
    styles = torch.arange(NUM_BASELINE_STYLES, dtype=torch.long)
    obs8 = obs.repeat(2, 1)
    raw = base.act_raw(obs8, style_ids=styles)
    assert raw.shape == (8, OL.HL_ACT_DIM) and torch.isfinite(raw).all()
    assert NUM_BASELINE_STYLES == 8


def test_pfsp_pool_warmup_promotion_and_priority():
    pool = PFSPOpponentPool(
        num_courts=20,
        device="cpu",
        initial_phase="auto",
        promote_win_rate=0.65,
        min_warmup_rallies=40,
        pfsp_power=2.0,
        pfsp_floor=0.05,
        ema_alpha=0.25,
    )
    assert not pool.in_selfplay
    assert (pool.match_type == MATCH_BASE).all()

    dummy_actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    ids = torch.arange(20)
    # 1. First 20 rallies at 50% win rate -> NOT enough rallies & too low win rate
    win_half = torch.where(ids < 10, pool.learner_side, 1 - pool.learner_side)
    assert not pool.record_outcomes(ids, win_half, actor_for_promotion=dummy_actor, iteration=1)
    assert not pool.in_selfplay

    # 2. High win rate with bad quality (too many falls) must NOT promote!
    assert not pool.record_outcomes(
        ids,
        pool.learner_side.clone(),
        actor_for_promotion=dummy_actor,
        iteration=2,
        serve_fault_rate=0.0,
        self_fall_rate=0.25,
        mean_rally_hits=4.0,
    )
    assert not pool.in_selfplay

    # 3. Clean quality + >= 65% win rate over >= 40 rallies -> promotes!
    promoted = False
    for it in (3, 4, 5, 6, 7):
        promoted |= pool.record_outcomes(
            ids,
            pool.learner_side.clone(),
            actor_for_promotion=dummy_actor,
            iteration=it,
            serve_fault_rate=0.005,
            self_fall_rate=0.01,
            mean_rally_hits=4.2,
        )
    assert promoted and pool.in_selfplay
    assert len(pool.snapshots) == 1
    # match_type must NOT change retroactively for courts that haven't reset yet: every court is still
    # mid-rally against its warmup-phase opponent at the instant promotion happens.
    assert (pool.match_type == MATCH_BASE).all()
    # Completed rallies unlock the final mix, which each court picks up on its next reset.
    while pool.selfplay_ramp_progress < 1.0:
        pool.record_outcomes(ids, pool.learner_side.clone())
    pool.assign_on_reset(ids)
    assert (pool.match_type[: pool.n_self] == MATCH_SELF).all()
    assert (pool.match_type[pool.n_self : pool.n_self + pool.n_hist] == MATCH_HIST).all()
    assert (pool.match_type[pool.n_self + pool.n_hist :] == MATCH_BASE).all()
    assert (pool.hist_slot[pool.n_self : pool.n_self + pool.n_hist] >= 0).all()

    # 3. Harder snapshot gets strictly higher PFSP sampling probability than easy snapshot
    pool.add_snapshot(dummy_actor, iteration=100, tag="hard")
    pool.snapshots[0].ema_learner_win = 0.90  # easy opponent
    pool.snapshots[1].ema_learner_win = 0.20  # hard opponent
    probs = pool.sampling_probs()
    assert probs[1] > probs[0] * 5.0

    # 4. State dict roundtrip preserves phase, EMAs, and snapshot weights
    sd = pool.state_dict()
    pool2 = PFSPOpponentPool(num_courts=20, device="cpu", initial_phase="auto")
    pool2.load_state_dict(sd)
    assert pool2.in_selfplay and len(pool2.snapshots) == 2
    assert math.isclose(pool2.snapshots[1].ema_learner_win, 0.20, rel_tol=1e-6)

    # 5. Adaptive win-rate archiving respects cooldown and triggers on win_vs_hist >= thresh or fallback
    pool2.last_archive_iter = 100
    pool2.ema_win_hist = 0.72
    entry, _ = pool2.maybe_archive_snapshot(
        dummy_actor, iteration=105, min_interval=8, max_interval=25, win_rate_thresh=0.65
    )
    assert entry is None  # inside 8-iter cooldown
    entry, reason = pool2.maybe_archive_snapshot(
        dummy_actor, iteration=108, min_interval=8, max_interval=25, win_rate_thresh=0.65
    )
    assert entry is not None and "win_hist" in reason and pool2.last_archive_iter == 108
    assert math.isclose(pool2.ema_win_hist, 0.5, rel_tol=1e-6)
    entry2, reason2 = pool2.maybe_archive_snapshot(
        dummy_actor, iteration=133, min_interval=8, max_interval=25, win_rate_thresh=0.65
    )
    assert entry2 is not None and "periodic" in reason2 and pool2.last_archive_iter == 133


def test_pfsp_pool_actor_out_dim_matches_tactical_contract():
    """Default actor_out_dim must track the live 6D tactical contract, not a stale width."""
    pool = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", frac_self=0.5, frac_hist=0.3, frac_base=0.2)
    assert pool.actor_out_dim == OL.HL_ACT_DIM
    actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    pool.add_snapshot(actor, iteration=1)
    pool.assign_on_reset(torch.arange(10))
    out = pool.act_historical(torch.randn(10, OL.HL_DIM), pool.hist_slot)
    assert out.shape == (10, OL.HL_ACT_DIM)

    # A mismatched-width actor must fail loudly at archive time, not corrupt act_historical later.
    pool5 = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", actor_out_dim=5)
    bad_actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    try:
        pool5.add_snapshot(bad_actor, iteration=1)
        raise AssertionError("expected ValueError for mismatched actor_out_dim")
    except ValueError:
        pass

    pool_bad_input = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", actor_in_dim=OL.HL_DIM - 1)
    try:
        pool_bad_input.add_snapshot(actor, iteration=1)
        raise AssertionError("expected ValueError for mismatched actor_in_dim")
    except ValueError:
        pass

    legacy_5d = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", actor_out_dim=5)
    legacy_5d.add_snapshot(TAC.build_ln_mlp(OL.HL_DIM, 5, (64, 64)), iteration=1)
    before = pool.snapshots[0]
    try:
        pool.load_state_dict(legacy_5d.state_dict())
        raise AssertionError("expected 5D checkpoint pool to be rejected by the 6D contract")
    except ValueError as exc:
        assert "76->5" in str(exc) and "76->6" in str(exc)
    assert pool.snapshots == [before]  # a failed load must not clear the existing archive


def _assert_historical_calls_match_snapshot(pool: PFSPOpponentPool, calls: list[tuple[torch.Tensor, ...]]):
    assert calls, "the historical-opponent branch was never exercised"
    for obs, slots, actual in calls:
        assert obs.shape == (len(slots), OL.HL_DIM)
        assert actual.shape == (len(slots), OL.HL_ACT_DIM)
        assert (slots >= 0).all()
        for slot in slots.unique().tolist():
            mask = slots == slot
            with torch.no_grad():
                expected = pool.snapshots[int(slot)].actor(obs[mask])
            assert torch.allclose(actual[mask], expected, atol=1e-6)


def _spy_historical_actions(pool: PFSPOpponentPool) -> list[tuple[torch.Tensor, ...]]:
    calls: list[tuple[torch.Tensor, ...]] = []
    original = pool.act_historical

    def spy(obs, slots):
        actual = original(obs, slots)
        calls.append((obs.detach().clone(), slots.detach().clone(), actual.detach().clone()))
        return actual

    pool.act_historical = spy
    return calls


def test_pfsp_pool_mid_rally_opponent_identity_is_stable():
    """match_type/hist_slot for a court must never change except at that court's own assign_on_reset."""
    pool = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", frac_self=0.5, frac_hist=0.3, frac_base=0.2)
    pool.assign_on_reset(torch.arange(10))
    mt_before = pool.match_type.clone()
    style_before = pool.baseline_style.clone()

    # Archiving the first-ever snapshot while every court is mid-rally must not retroactively flip any
    # court's match_type/baseline_style/hist_slot.
    actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    pool.add_snapshot(actor, iteration=50)
    assert torch.equal(pool.match_type, mt_before)
    assert torch.equal(pool.baseline_style, style_before)

    # Only courts actually passed to assign_on_reset pick up the new snapshot's availability.
    pool.assign_on_reset(torch.arange(10))
    hist_slice = slice(pool.n_self, pool.n_self + pool.n_hist)
    assert (pool.match_type[hist_slice] == MATCH_HIST).all()
    assert (pool.hist_slot[hist_slice] >= 0).all()


def test_pfsp_pool_promotion_does_not_disturb_live_courts():
    """Auto-promotion must not change match_type for courts that have not reset since promotion."""
    pool = PFSPOpponentPool(
        num_courts=20,
        device="cpu",
        initial_phase="auto",
        promote_win_rate=0.65,
        min_warmup_rallies=40,
        pfsp_power=2.0,
        pfsp_floor=0.05,
        ema_alpha=0.25,
    )
    pool.assign_on_reset(torch.arange(20))
    mt_before = pool.match_type.clone()
    dummy_actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    ids = torch.arange(20)
    for it in (1, 2, 3, 4, 5, 6, 7):
        pool.record_outcomes(
            ids,
            pool.learner_side.clone(),
            actor_for_promotion=dummy_actor,
            iteration=it,
            serve_fault_rate=0.005,
            self_fall_rate=0.01,
            mean_rally_hits=4.2,
        )
    assert pool.in_selfplay
    assert torch.equal(pool.match_type, mt_before)


def _mlp():
    return TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))


def test_pfsp_auto_ramp_unlocks_only_reset_courts_and_survives_resume():
    ids = torch.arange(20)
    pool = PFSPOpponentPool(len(ids), "cpu", min_warmup_rallies=len(ids))
    assert pool.record_outcomes(ids, pool.learner_side.clone(), actor_for_promotion=_mlp(), mean_rally_hits=2.0)
    assert pool.in_selfplay and pool.selfplay_ramp_progress == 0.0
    pool.assign_on_reset(ids)
    assert (pool.match_type == MATCH_BASE).all()

    for _ in range(2):
        pool.record_outcomes(ids, pool.learner_side.clone())
    assert pool.selfplay_ramp_progress == 0.5
    reset = torch.tensor([0, 5, 10, 13, 19])
    pool.assign_on_reset(reset)
    assert pool.match_type[reset].tolist() == [MATCH_SELF, MATCH_BASE, MATCH_HIST, MATCH_BASE, MATCH_BASE]
    assert (pool.match_type[torch.tensor([1, 11])] == MATCH_BASE).all()

    state = pool.state_dict()
    resumed = PFSPOpponentPool(len(ids), "cpu")
    resumed.load_state_dict(state)
    assert resumed.selfplay_ramp_progress == 0.5
    assert (resumed.match_type == MATCH_SELF).sum() == 5
    assert (resumed.match_type == MATCH_HIST).sum() == 3
    for _ in range(2):
        resumed.record_outcomes(ids, resumed.learner_side.clone())
    assert resumed.selfplay_ramp_progress == 1.0
    assert (resumed.match_type == MATCH_SELF).sum() == 5
    resumed.assign_on_reset(ids)
    assert (resumed.match_type == MATCH_SELF).sum() == 10
    assert (resumed.match_type == MATCH_HIST).sum() == 6

    fixed = PFSPOpponentPool(len(ids), "cpu", initial_phase="selfplay", selfplay_ramp_rallies=0)
    fixed.load_state_dict(state)
    assert fixed.selfplay_ramp_progress == 1.0
    assert (fixed.match_type == MATCH_SELF).sum() == 10

    state.pop("selfplay_ramp_start")
    state.pop("selfplay_ramp_rallies")
    resumed.load_state_dict(state)
    assert resumed.selfplay_ramp_progress == 1.0
    assert (resumed.match_type == MATCH_SELF).sum() == 10


def test_pfsp_pool_eviction_never_retargets_live_courts_but_stops_sampling_them():
    """A snapshot a mid-rally court plays against is retired, not deleted, and is never sampled again."""
    pool = PFSPOpponentPool(
        10, "cpu", initial_phase="selfplay", frac_self=0.5, frac_hist=0.3, frac_base=0.2, max_snapshots=2
    )
    for _ in range(2):
        pool.add_snapshot(_mlp(), iteration=1)
    pool.assign_on_reset(torch.arange(10))
    hist = torch.arange(pool.n_self, pool.n_self + pool.n_hist)
    pool.hist_slot[hist] = torch.arange(len(hist)) % 2  # both snapshots are in use (sampling alone is random)
    slot_before = pool.hist_slot.clone()
    actors_before = [pool.snapshots[int(i)].actor for i in slot_before[slot_before >= 0]]

    pool.add_snapshot(_mlp(), iteration=10)
    assert pool.num_active_snapshots == 2  # the sampling pool honours max_snapshots
    assert len(pool.snapshots) == 3  # the retired one stays until its courts reset
    assert torch.equal(pool.hist_slot, slot_before)
    assert [pool.snapshots[int(i)].actor for i in slot_before[slot_before >= 0]] == actors_before
    retired = [i for i, snap in enumerate(pool.snapshots) if snap.retired]
    assert retired == [1]  # the oldest snapshot is the anchor, so the other one is the victim
    assert pool.sampling_probs()[1] == 0.0

    # Once every court has reset, the retired snapshot is gone and nobody ever drew it again.
    pool.assign_on_reset(torch.arange(10))
    assert len(pool.snapshots) == 2 and not any(snap.retired for snap in pool.snapshots)
    assert (pool.hist_slot[pool.n_self : pool.n_self + pool.n_hist] >= 0).all()


def test_pfsp_pool_sampling_pool_stays_bounded_with_every_court_live():
    """Production shape: many courts, all busy, many archives. The pool must not grow with the archive count."""
    pool = PFSPOpponentPool(
        200, "cpu", initial_phase="selfplay", frac_self=0.5, frac_hist=0.3, frac_base=0.2, max_snapshots=5
    )
    pool.add_snapshot(_mlp(), iteration=0)
    pool.assign_on_reset(torch.arange(200))
    for it in range(1, 41):
        pool.add_snapshot(_mlp(), iteration=it)
        assert pool.num_active_snapshots <= 5
        live = set(pool.hist_slot[pool.hist_slot >= 0].tolist())
        assert max(live) < len(pool.snapshots)
        # A retired snapshot exists only because some live court still plays it.
        assert all(i in live for i, snap in enumerate(pool.snapshots) if snap.retired)
        # Only a handful of courts reset per iteration, like real asynchronous episode ends.
        pool.assign_on_reset(torch.randperm(200)[:20])
    pool.assign_on_reset(torch.arange(200))
    assert len(pool.snapshots) == 5 and not any(snap.retired for snap in pool.snapshots)
    assert pool.snapshots[0].iteration == 0  # the oldest snapshot is never evicted


def test_pfsp_pool_state_dict_skips_retired_and_load_assigns_hist_slots():
    pool = PFSPOpponentPool(
        10, "cpu", initial_phase="selfplay", frac_self=0.5, frac_hist=0.3, frac_base=0.2, max_snapshots=2
    )
    for it in range(2):
        pool.add_snapshot(_mlp(), iteration=it)
    pool.assign_on_reset(torch.arange(10))
    live = torch.arange(pool.n_self, pool.n_self + pool.n_hist)
    pool.hist_slot[live] = torch.arange(len(live)) % 2
    pool.add_snapshot(_mlp(), iteration=5)  # retires snapshot 1, which live courts still reference
    assert len(pool.snapshots) == 3 and pool.snapshots[1].retired
    saved = pool.state_dict()
    assert len(saved["snapshots"]) == 2

    resumed = PFSPOpponentPool(
        10, "cpu", initial_phase="auto", frac_self=0.5, frac_hist=0.3, frac_base=0.2, max_snapshots=2
    )
    resumed.load_state_dict(saved)
    hist = slice(resumed.n_self, resumed.n_self + resumed.n_hist)
    assert (resumed.match_type[hist] == MATCH_HIST).all()
    # Before the fix these stayed at -1 and act_historical() returned all-zero actions for every hist court.
    assert (resumed.hist_slot[hist] >= 0).all()
    acts = resumed.act_historical(torch.randn(resumed.n_hist, OL.HL_DIM), resumed.hist_slot[hist])
    assert acts.abs().sum() > 0.0


def test_pfsp_pool_load_state_dict_trims_oversized_archive():
    big = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", max_snapshots=6)
    for it in range(6):
        big.add_snapshot(_mlp(), iteration=it)
    small = PFSPOpponentPool(10, "cpu", initial_phase="selfplay", max_snapshots=3)
    small.load_state_dict(big.state_dict())
    assert len(small.snapshots) == 3 and small.num_active_snapshots == 3
    assert small.snapshots[0].iteration == 0  # the oldest snapshot stays as the anchor
    assert int(small.hist_slot.max()) < 3


def test_pfsp_pool_zero_rally_hits_does_not_bypass_quality_gate():
    """A learner that genuinely never touches the shuttle must NOT auto-promote to self-play.

    ema_rally_hits is seeded straight from the first real mean_rally_hits batch (see `first_batch`
    in record_outcomes), so it is never a "not measured yet" sentinel once outcomes are being
    recorded at all -- an EMA fed all-zero mean_rally_hits converges to, and stays at, exactly 0.0.
    The promotion quality gate must therefore treat ema_rally_hits == 0.0 as "zero valid rallies",
    the serve-cheese/kamikaze-fall exploit case it exists to block, not as a free pass.
    """
    pool = PFSPOpponentPool(
        20,
        "cpu",
        initial_phase="auto",  # "warmup" sets auto_promote=False and would pass vacuously
        min_warmup_rallies=40,
        promote_win_rate=0.65,
        promote_min_rally_hits=1.5,
        ema_alpha=0.25,
    )
    dummy_actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (64, 64))
    ids = torch.arange(20)
    promoted = False
    for it in range(1, 6):
        # 100% win rate, clean serve/fall quality, but zero contacts on every rally.
        promoted |= pool.record_outcomes(
            ids,
            pool.learner_side.clone(),
            actor_for_promotion=dummy_actor,
            iteration=it,
            serve_fault_rate=0.0,
            self_fall_rate=0.0,
            mean_rally_hits=0.0,
        )
    assert pool.ema_rally_hits == 0.0
    assert not promoted and not pool.in_selfplay


class _MockRobot:
    def __init__(self, n: int, side: int):
        self.joint_names = [f"Joint_{i}" for i in range(NUM_JOINTS)]
        pos = torch.zeros((n, 3))
        pos[:, 0] = -2.85 if side == 0 else 2.85
        pos[:, 2] = 0.68
        yaw = torch.full((n,), 0.0 if side == 0 else math.pi)
        quat = _quat_from_yaw(yaw)
        self.data = SimpleNamespace(
            default_joint_pos=torch.zeros((n, NUM_JOINTS)),
            soft_joint_pos_limits=torch.stack(
                (torch.full((n, NUM_JOINTS), -1.5), torch.full((n, NUM_JOINTS), 1.5)), dim=-1
            ),
            joint_pos=torch.zeros((n, NUM_JOINTS)),
            joint_vel=torch.zeros((n, NUM_JOINTS)),
            root_pos_w=pos,
            root_quat_w=quat,
            root_lin_vel_w=torch.zeros((n, 3)),
            root_ang_vel_b=torch.zeros((n, 3)),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, 3).clone(),
            body_link_pos_w=pos.unsqueeze(1).repeat(1, 2, 1),
            body_com_lin_vel_w=torch.zeros((n, 2, 3)),
            body_link_quat_w=quat.unsqueeze(1).repeat(1, 2, 1),
        )

    def find_bodies(self, name: str):
        return ([0 if name == "racket_sweet_spot" else 1], [name])


class _MockDualEnv:
    step_dt = 0.02

    def __init__(self, n: int = 8):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.max_episode_length = 200
        self.defer_reset = False
        self.cfg = SimpleNamespace()
        self.scene = SimpleNamespace(env_origins=torch.zeros((n, 3)))
        self._robots = (_MockRobot(n, 0), _MockRobot(n, 1))
        self._shuttle = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=torch.tensor([[-2.55, 0.0, 1.5]]).expand(n, 3).clone(),
                root_lin_vel_w=torch.tensor([[0.0, 0.0, -2.0]]).expand(n, 3).clone(),
            )
        )
        self.rally_resolved = torch.zeros(n, dtype=torch.bool)
        self.rally_loser = torch.full((n,), -1, dtype=torch.long)
        self.hit_count = torch.zeros((n, 2), dtype=torch.long)
        self.initial_hitter = torch.zeros(n, dtype=torch.long)
        self.serve_contact = torch.zeros((n, 2), dtype=torch.bool)
        self.serve_legal = torch.zeros((n, 2), dtype=torch.bool)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long)
        self.net_fault = torch.zeros(n, dtype=torch.bool)
        self.out_fault = torch.zeros(n, dtype=torch.bool)
        self.serve_height_fault = torch.zeros(n, dtype=torch.bool)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool)
        self.substep_calls = 0
        self.reset_calls: list[list[int]] = []

    @property
    def unwrapped(self):
        return self

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs))
        return {}, {}

    def _reset_idx(self, env_ids: torch.Tensor):
        self.reset_calls.append(env_ids.tolist())
        self.rally_resolved[env_ids] = False
        self.rally_loser[env_ids] = -1
        self.hit_count[env_ids] = 0
        self.serve_contact[env_ids] = False
        self.serve_legal[env_ids] = False

    def step(self, action: torch.Tensor):
        assert action.shape == (self.num_envs, 2 * NUM_JOINTS)
        self.substep_calls += 1
        # Simulate court 0 resolving mid-macro-step (on substep 3) with loser = side 1 -> side 0 wins!
        if self.substep_calls == 3:
            self.rally_resolved[0] = True
            self.rally_loser[0] = 1
            self.hit_count[0, 0] = 2
            self.serve_contact[0, 0] = True
            self.serve_legal[0, 0] = True
        # Simulate court 1 timing out on substep 7
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.substep_calls == 7:
            truncated[1] = True
        terminated = self.rally_resolved.clone()
        return {}, torch.zeros(self.num_envs), terminated, truncated, {}

    def close(self):
        pass


def test_selfplay_hierarchical_vecenv_macro_latch_and_ppo_step():
    n = 8
    mock = _MockDualEnv(n)
    ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (64, 64))
    sp_cfg = SimpleNamespace(
        macro_steps=10,
        macro_steps_min=10,
        macro_steps_max=10,
        win_reward=1.0,
        self_fall_penalty=-0.15,
        fall_height_thresh=0.45,
        fall_tilt_rad=1.25,
        early_cross_bonus=0.0,
        early_cross_cap=3,
        early_cross_anneal_iters=100,
        action_smooth_coef=-0.02,
        action_sat_coef=0.0,
        initial_phase="auto",
        promote_win_rate=0.65,
        min_warmup_rallies=100,
        both_sides_selfplay=False,
    )
    vec = SelfPlayHierarchicalVecEnv(mock, ll_actor, selfplay_cfg=sp_cfg)
    assert mock.defer_reset is True
    assert vec.num_envs == n and vec.num_actions == OL.HL_ACT_DIM
    mock.reset_calls.clear()

    # Force learner onto side 0 on every court so the latched outcome mapping is deterministic.
    vec.pool.learner_side[:] = 0
    obs = vec.get_observations()
    assert obs["policy"].shape == (n, OL.HL_DIM)

    # One synchronous 5 Hz macro-step (10 x 50 Hz low-level steps)
    next_obs, rew, dones, extras = vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    assert mock.substep_calls == 10
    # Deferred reset ran ONCE at the macro-step boundary for courts [0, 1] (NOT mid-step!)
    assert mock.reset_calls == [[0, 1]]
    assert math.isclose(rew[0].item(), 1.0, abs_tol=1e-5)
    assert dones[0].item() == 1 and dones[1].item() == 1 and dones[2].item() == 0
    assert bool(extras["time_outs"][1].item()) is True and bool(extras["time_outs"][0].item()) is False
    assert "terminal_obs" in extras
    # Acceptance must use latched match facts, not reward signs or post-reset learner_side values.
    done_stats = vec.last_done_stats
    assert done_stats["done_ids"].tolist() == [0, 1]
    assert done_stats["winner"].tolist() == [0, -1]
    assert done_stats["learner_side"].tolist() == [0, 0]
    assert done_stats["timeout"].tolist() == [False, True]
    assert done_stats["serve_contact"].tolist() == [True, False]
    assert done_stats["serve_legal"].tolist() == [True, False]
    assert done_stats["learner_fall"].tolist() == [False, False]
    assert math.isclose(extras["log"]["SP/serve_fault_rate"].item(), 0.5, abs_tol=1e-6)
    assert math.isclose(extras["log"]["SP/serve_contact_rate"].item(), 0.5, abs_tol=1e-6)
    assert extras["log"]["Reward_Transition/rally_outcome"].item() == pytest.approx(1 / n)
    _assert_reward_breakdown(rew, extras)

    # Zero reward coefficient must disable only the penalty, never fall-event collection.
    zero_fall_cfg = SimpleNamespace(**(vars(sp_cfg) | {"self_fall_penalty": 0.0}))
    fall_mock = _MockDualEnv(2)
    fall_mock._robots[0].data.root_pos_w[:, 2] = 0.20
    fall_vec = SelfPlayHierarchicalVecEnv(fall_mock, ll_actor, selfplay_cfg=zero_fall_cfg)
    fall_vec.pool.learner_side[:] = 0
    _, zero_fall_rew, _, _ = fall_vec.step(torch.zeros((2, OL.HL_ACT_DIM)))
    assert math.isclose(zero_fall_rew[0].item(), 1.0, abs_tol=1e-5)
    assert fall_vec.last_done_stats["fall"].tolist() == [True, True]
    assert fall_vec.last_done_stats["learner_fall"].tolist() == [True, True]

    # Verify high-level intercept_gate actually masks ball_incoming sent to low-level actor on opponent shots
    seen_ll_obs: list[torch.Tensor] = []

    class _SpyLL(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_ll_obs.append(x.detach().clone())
            return torch.zeros((x.shape[0], NUM_JOINTS))

    mock_gate = _MockDualEnv(4)
    # Place an incoming opponent ball flying toward side 0 (not a serve!)
    mock_gate._shuttle.data.root_pos_w[:] = torch.tensor([-2.0, 0.0, 1.5])
    mock_gate._shuttle.data.root_lin_vel_w[:] = torch.tensor([-6.0, 0.0, -1.0])
    vec_gate = SelfPlayHierarchicalVecEnv(mock_gate, _SpyLL(), selfplay_cfg=sp_cfg)
    vec_gate.pool.learner_side[:] = 0
    act_leave = torch.zeros((4, OL.HL_ACT_DIM))
    act_leave[:2, 5] = -2.0  # courts 0,1: leave out-of-bounds ball -> inc = 0
    act_leave[2:, 5] = +2.0  # courts 2,3: intercept ball -> inc = 1
    _, _, _, ex_gate = vec_gate.step(act_leave)
    ll_inc_idx = OL.ACTOR_SLICES["ball_incoming"].start
    side0_inc = seen_ll_obs[0][:4, ll_inc_idx]
    assert (side0_inc[:2] == 0.0).all() and (side0_inc[2:] == 1.0).all()
    assert float(ex_gate["log"]["SP/leave_rate"].item()) > 0.0

    # Regression test: terminal win/loss rewards MUST use pre-reset learner_side on ALL resolving courts
    # (never clobbered by assign_on_reset re-randomizing learner_side!)
    mock_all = _MockDualEnv(n)
    orig_step = mock_all.step

    def _resolve_all_step(action: torch.Tensor):
        out = orig_step(action)
        if mock_all.substep_calls == 2:
            mock_all.rally_resolved[:] = True
            mock_all.rally_loser[:] = 1  # side 0 wins on EVERY court!
            mock_all.hit_count[:, 0] = 2
            return out[0], out[1], mock_all.rally_resolved.clone(), torch.zeros(n, dtype=torch.bool), out[4]
        return out

    mock_all.step = _resolve_all_step
    vec_all = SelfPlayHierarchicalVecEnv(mock_all, ll_actor, selfplay_cfg=sp_cfg)
    # Assign half learner=0 (win -> +1.0) and half learner=1 (lose -> -1.0)
    expected_side = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    vec_all.pool.learner_side.copy_(expected_side)
    _, rew_all, done_all, _ = vec_all.step(torch.zeros((n, OL.HL_ACT_DIM)))
    expected_rew = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    assert done_all.bool().all()
    assert torch.allclose(rew_all, expected_rew, atol=1e-5)

    # Plug straight into Be2eActorCritic (76->256->256->6) + Be2ePPO for a full rollout & update
    ac = Be2eActorCritic(
        obs=next_obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=OL.HL_ACT_DIM,
        actor_hidden_dims=(64, 64),
        critic_hidden_dims=(64, 64),
    )
    ppo = Be2ePPO(
        ac,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=3e-4,
        critic_learning_rate=5e-4,
        desired_kl=0.015,
        max_kl=0.05,
        device="cpu",
    )
    ppo.init_storage("rl", n, 4, next_obs, [OL.HL_ACT_DIM])
    cur = next_obs
    for _ in range(4):
        act = ppo.act(cur)
        cur, r, d, ex = vec.step(act)
        ppo.process_env_step(cur, r, d, ex)
    ppo.compute_returns(cur)
    stats = ppo.update()
    assert all(math.isfinite(v) for v in stats.values())


def test_physx_wrapper_promotion_resume_and_async_historical_routing():
    n = 10
    sp_cfg = SimpleNamespace(
        macro_steps=2,
        macro_steps_min=2,
        macro_steps_max=2,
        initial_phase="auto",
        min_warmup_rallies=1,
        max_snapshots=1,
        early_cross_bonus=0.0,
        action_smooth_coef=0.0,
        action_sat_coef=0.0,
        self_fall_penalty=0.0,
        both_sides_selfplay=False,
    )
    ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (32, 32))
    vec = SelfPlayHierarchicalVecEnv(_MockDualEnv(n), ll_actor, selfplay_cfg=sp_cfg)
    actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (32, 32))
    ids = torch.arange(n)
    assert vec.pool.record_outcomes(
        ids,
        vec.pool.learner_side.clone(),
        actor_for_promotion=actor,
        iteration=1,
        serve_fault_rate=0.0,
        self_fall_rate=0.0,
        mean_rally_hits=4.0,
    )
    vec._reset_wrapper_buffers(ids)
    assert (vec.pool.match_type == MATCH_BASE).all()
    for _ in range(3):
        vec.pool.record_outcomes(ids, vec.pool.learner_side.clone())
    vec._reset_wrapper_buffers(ids)
    hist_ids = (vec.pool.match_type == MATCH_HIST).nonzero(as_tuple=False).squeeze(-1)
    assert len(hist_ids) == 2 and (vec.pool.hist_slot[hist_ids] >= 0).all()

    calls = _spy_historical_actions(vec.pool)
    vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(vec.pool, calls)

    # A full pool and an asynchronous one-court reset must not retarget any other live court.
    slots_before = vec.pool.hist_slot.clone()
    vec.pool.add_snapshot(TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (32, 32)), iteration=2)
    assert len(vec.pool.snapshots) == 2 and vec.pool.num_active_snapshots == 1  # in-use slot only retired
    assert torch.equal(vec.pool.hist_slot, slots_before)
    vec._reset_wrapper_buffers(hist_ids[:1])
    assert torch.equal(vec.pool.hist_slot[hist_ids[1:]], slots_before[hist_ids[1:]])
    vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(vec.pool, calls[-1:])

    # Reproduce the train-entry resume order: load the pool, assign every fresh episode, then act.
    saved = vec.pool.state_dict()
    resumed = SelfPlayHierarchicalVecEnv(_MockDualEnv(n), ll_actor, selfplay_cfg=sp_cfg)
    resumed.pool.load_state_dict(saved)
    resumed._reset_wrapper_buffers(ids)
    resumed_calls = _spy_historical_actions(resumed.pool)
    resumed.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(resumed.pool, resumed_calls)


def test_fast_wrapper_promotion_resume_and_async_historical_routing():
    from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv

    n = 10
    cfg = FastSelfPlayCfg(
        num_courts=n,
        initial_phase="auto",
        min_warmup_rallies=1,
        max_snapshots=1,
        macro_steps=1,
        macro_steps_min=1,
        macro_steps_max=1,
        early_cross_bonus=0.0,
    )
    vec = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu")
    actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (32, 32))
    ids = torch.arange(n)
    assert vec.pool.record_outcomes(
        ids,
        vec.pool.learner_side.clone(),
        actor_for_promotion=actor,
        iteration=1,
        serve_fault_rate=0.0,
        self_fall_rate=0.0,
        mean_rally_hits=4.0,
    )
    vec._reset_courts(ids)
    assert (vec.pool.match_type == MATCH_BASE).all()
    for _ in range(3):
        vec.pool.record_outcomes(ids, vec.pool.learner_side.clone())
    vec._reset_courts(ids)
    hist_ids = (vec.pool.match_type == MATCH_HIST).nonzero(as_tuple=False).squeeze(-1)
    assert len(hist_ids) == 2 and (vec.pool.hist_slot[hist_ids] >= 0).all()

    calls = _spy_historical_actions(vec.pool)
    vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(vec.pool, calls)

    slots_before = vec.pool.hist_slot.clone()
    vec.pool.add_snapshot(TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (32, 32)), iteration=2)
    assert len(vec.pool.snapshots) == 2 and vec.pool.num_active_snapshots == 1
    assert torch.equal(vec.pool.hist_slot, slots_before)
    vec._reset_courts(hist_ids[:1])
    assert torch.equal(vec.pool.hist_slot[hist_ids[1:]], slots_before[hist_ids[1:]])
    vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(vec.pool, calls[-1:])

    saved = vec.pool.state_dict()
    resumed = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu")
    resumed.pool.load_state_dict(saved)
    resumed._reset_courts(ids)
    resumed_calls = _spy_historical_actions(resumed.pool)
    resumed.step(torch.zeros((n, OL.HL_ACT_DIM)))
    _assert_historical_calls_match_snapshot(resumed.pool, resumed_calls)


_EVAL_SP_CFG = SimpleNamespace(
    macro_steps=1,
    macro_steps_min=1,
    macro_steps_max=1,
    win_reward=1.0,
    self_fall_penalty=0.0,
    early_cross_bonus=0.0,
    action_smooth_coef=0.0,
    action_sat_coef=0.0,
    initial_phase="warmup",
    both_sides_selfplay=False,
)


class _ScriptedCourts(_MockDualEnv):
    """Mock courts whose rallies end on a fixed substep with a fixed outcome.

    ``script[court] = (substep, "win0" | "win1" | "timeout" | "serve_only")``. A court absent from the script never ends.
    Substeps are counted per court since its last reset, so the same script replays for every wave.
    """

    def __init__(self, n: int, script: dict[int, tuple[int, str]]):
        super().__init__(n)
        self.script = script
        self.age = torch.zeros(n, dtype=torch.long)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.age[env_ids] = 0

    def step(self, action):
        self.substep_calls += 1
        self.age += 1
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        for court, (substep, kind) in self.script.items():
            if int(self.age[court]) != substep:
                continue
            if kind == "timeout":
                truncated[court] = True
                continue
            if kind == "serve_only":  # a legal opening serve that never resolves the rally
                self.hit_count[court, int(self.initial_hitter[court])] = 1
                self.serve_contact[court, int(self.initial_hitter[court])] = True
                self.serve_legal[court, int(self.initial_hitter[court])] = True
                continue
            self.rally_resolved[court] = True
            self.rally_loser[court] = 1 if kind == "win0" else 0
            self.hit_count[court, 0] = 2
            self.serve_contact[court, int(self.initial_hitter[court])] = True
            self.serve_legal[court, int(self.initial_hitter[court])] = True
        return {}, torch.zeros(self.num_envs), self.rally_resolved.clone(), truncated, {}


def _eval_vec(n: int, script: dict[int, tuple[int, str]]):
    ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (16, 16))
    vec = SelfPlayHierarchicalVecEnv(_ScriptedCourts(n, script), ll_actor, selfplay_cfg=_EVAL_SP_CFG)
    hl_actor = TAC.build_ln_mlp(OL.HL_DIM, OL.HL_ACT_DIM, (16, 16))
    return vec, hl_actor


def test_eval_matchup_counts_every_trial_and_uses_the_pre_reset_learner_side():
    # Courts alternate learner side (0,1,0,1). Side 0 always wins on court 0/1/2, a timeout hits court 3,
    # so the learner (side = court % 2) wins only where it is side 0, i.e. court 0 and court 2.
    n = 4
    vec, hl = _eval_vec(n, {0: (2, "win0"), 1: (2, "win0"), 2: (3, "win0"), 3: (4, "timeout")})
    res = eval_matchup(vec, hl, mode="baseline", style_id=0, macro_steps=1, target_rallies=n, max_macro_steps=10)
    assert res["rallies"] == 4 and res["finished"] == 4 and res["unfinished"] == 0
    assert res["decided"] == 3 and res["timeouts"] == 1
    assert res["win_rate"] == 0.5  # court 0 and court 2 won out of ALL four trials
    assert res["decided_win_rate"] == 2 / 3
    assert res["timeout_rate"] == 0.25
    assert res["serve_contacts"] == 3 and res["legal_serves"] == 3
    assert res["serve_legal_rate"] == 0.75  # the timed-out court has no serve, but stays in the denominator


def test_eval_matchup_keeps_unfinished_courts_in_the_denominator_and_ignores_later_episodes():
    # Court 1 serves legally but never finishes; court 0 finishes after 2 substeps and is then auto-reset and
    # replayed. The replayed second episode must not replace court 0's first-episode result, and court 1's
    # sticky serve/hit facts must survive the budget boundary instead of being zeroed.
    n = 2
    vec, hl = _eval_vec(n, {0: (2, "win0"), 1: (1, "serve_only")})
    res = eval_matchup(vec, hl, mode="baseline", style_id=0, macro_steps=1, target_rallies=n, max_macro_steps=6)
    assert res["rallies"] == 2 and res["finished"] == 1 and res["unfinished"] == 1
    assert res["win_rate"] == 0.5 and res["decided"] == 1
    assert res["timeout_rate"] == 0.0  # unfinished is reported separately and is not a timeout
    assert res["serve_opportunities"] == 2
    assert res["serve_contacts"] == 2 and res["legal_serves"] == 2
    assert res["mean_rally_hits"] == 1.5  # court 0 finished with 2 hits, court 1 is still in the rally with 1


def test_eval_matchup_loss_is_not_a_win_and_serve_fault_comes_from_real_events():
    n = 2
    vec, hl = _eval_vec(n, {0: (2, "win1"), 1: (2, "win0")})
    res = eval_matchup(vec, hl, mode="baseline", style_id=0, macro_steps=1, target_rallies=n, max_macro_steps=5)
    # court 0: learner side 0, side 1 won -> loss. court 1: learner side 1, side 0 won -> loss.
    assert res["win_rate"] == 0.0 and res["decided"] == 2
    assert res["mean_rally_hits"] == 2.0 and res["double_hit_rate"] == 0.0
    assert res["serve_high_fault_rate"] == 0.0


def _timeout_latch_run(macro_steps: int, timeout_substep: int | None, n: int = 4):
    """One macro-step on mock courts whose shuttle keeps moving; court 1 times out on ``timeout_substep``."""

    class _Marker(_MockDualEnv):
        def step(self, action):
            self.substep_calls += 1
            self._shuttle.data.root_pos_w[:, 2] += 0.10  # the observation changes on every substep
            truncated = torch.zeros(self.num_envs, dtype=torch.bool)
            if timeout_substep is not None and self.substep_calls == timeout_substep:
                truncated[1] = True
            return {}, torch.zeros(self.num_envs), torch.zeros(self.num_envs, dtype=torch.bool), truncated, {}

    cfg = SimpleNamespace(
        **(
            vars(_EVAL_SP_CFG)
            | {"macro_steps": macro_steps, "macro_steps_min": macro_steps, "macro_steps_max": macro_steps}
        )
    )
    torch.manual_seed(0)
    ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (16, 16))
    vec = SelfPlayHierarchicalVecEnv(_Marker(n), ll_actor, selfplay_cfg=cfg)
    vec.pool.learner_side[:] = 0
    return vec, vec.step(torch.zeros((n, OL.HL_ACT_DIM)))


def test_timeout_terminal_obs_is_latched_on_the_timeout_substep_not_the_macro_boundary():
    # Reference A: the macro-step ends exactly on the timeout substep, so nothing can have moved afterwards.
    _, (_, _, _, extras_at) = _timeout_latch_run(macro_steps=2, timeout_substep=2)
    expected = extras_at["terminal_obs"]["policy"][1]
    # Reference B: what a fresh read at the macro boundary would give (4 more substeps of a live rally).
    _, (stale_obs, _, _, _) = _timeout_latch_run(macro_steps=6, timeout_substep=None)
    stale = stale_obs["policy"][1]
    assert not torch.allclose(expected, stale, atol=1e-6), "stub must make the two instants distinguishable"

    # Subject: court 1 times out on substep 2 of a 6-substep macro-step.
    _, (_, _, dones, extras) = _timeout_latch_run(macro_steps=6, timeout_substep=2)
    assert dones.tolist() == [0, 1, 0, 0] and extras["time_outs"].tolist() == [False, True, False, False]
    latched = extras["terminal_obs"]["policy"][1]
    assert torch.allclose(latched, expected, atol=1e-6)
    assert not torch.allclose(latched, stale, atol=1e-6)


def test_resume_first_rollout_observation_matches_the_restored_learner_sides():
    """OnPolicyRunner caches the wrapper obs before the pool is restored; the first action must not use it."""
    from badmintonlab_game.be2e.stage3_schedule import prepare_first_rollout

    cfg = SimpleNamespace(**(vars(_EVAL_SP_CFG) | {"initial_phase": "auto"}))

    def build():
        ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (16, 16))
        return SelfPlayHierarchicalVecEnv(_ScriptedCourts(64, {}), ll_actor, selfplay_cfg=cfg)

    torch.manual_seed(1)
    saved_pool = build().pool.state_dict()
    resumed = build()
    resumed.get_observations()  # OnPolicyRunner.__init__ reads this once, before any resume logic
    sides_before = resumed.pool.learner_side.clone()
    resumed.pool.load_state_dict(saved_pool)
    assert (resumed.pool.learner_side != sides_before).any(), "setup must actually re-assign some learner sides"

    prepare_first_rollout(
        resumed, next_iteration=5, training_state=None, jitter_start_iter=0, fine50hz_start_iter=0, base_macro_steps=1
    )
    handed_to_first_action = resumed.get_observations()["policy"]  # what runner.learn() reads next
    assert torch.equal(handed_to_first_action, resumed._refresh_hl_obs()["policy"])


def test_both_sides_selfplay_1p5n_and_checkpoint_loader(tmp_path):
    # 1. Verify both_sides_selfplay=True exposes exact 1.5N strictly on-policy batch
    n = 10
    mock = _MockDualEnv(n)
    ll_actor = TAC.build_ln_mlp(OL.ACTOR_DIM, NUM_JOINTS, (32, 32))
    sp_cfg = SimpleNamespace(
        macro_steps=4,
        macro_steps_min=4,
        macro_steps_max=4,
        win_reward=1.0,
        self_fall_penalty=-0.15,
        fall_height_thresh=0.45,
        fall_tilt_rad=1.25,
        early_cross_bonus=0.03,
        early_cross_cap=3,
        early_cross_anneal_iters=100,
        action_smooth_coef=-0.02,
        action_sat_coef=-0.002,
        action_sat_margin=2.2,
        initial_phase="selfplay",
        frac_self=0.50,
        frac_hist=0.30,
        frac_base=0.20,
        both_sides_selfplay=True,
    )
    vec = SelfPlayHierarchicalVecEnv(mock, ll_actor, selfplay_cfg=sp_cfg)
    assert vec.num_envs == 15  # 2 * 5 self-vs-self + 3 hist + 2 base
    obs, rew, dones, _ = vec.step(torch.zeros((15, OL.HL_ACT_DIM)))
    assert obs["policy"].shape == (15, OL.HL_DIM)
    assert rew.shape == (15,) and dones.shape == (15,)

    # 2. Verify load_frozen_actor_mlp roundtrip preserves exact outputs & freezes grads
    dummy_obs = TensorDict(
        {"policy": torch.randn((3, OL.ACTOR_DIM)), "critic": torch.randn((3, OL.CRITIC_DIM))},
        batch_size=[3],
    )
    ac = Be2eActorCritic(
        obs=dummy_obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=NUM_JOINTS,
        actor_hidden_dims=(64, 32),
        critic_hidden_dims=(64, 32),
    ).eval()
    ckpt = tmp_path / "model_test.pt"
    torch.save({"model_state_dict": ac.state_dict()}, ckpt)
    loaded = TAC.load_frozen_actor_mlp(
        str(ckpt), device="cpu", expected_in_dim=OL.ACTOR_DIM, expected_out_dim=NUM_JOINTS
    )
    assert all(not p.requires_grad for p in loaded.parameters())
    with torch.inference_mode():
        assert torch.allclose(ac.actor(dummy_obs["policy"]), loaded(dummy_obs["policy"]), atol=1e-6)


def _fast_latch_run(macro_steps: int, timeout_at: int | None, n: int = 4):
    """One macro-step where court 1 times out on substep ``timeout_at`` and the rest keep playing."""
    from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv

    torch.manual_seed(0)
    cfg = FastSelfPlayCfg(
        num_courts=n,
        episode_length_s=2.0,  # 100 substeps, so only the court we age by hand can time out
        dt=0.02,
        macro_steps=macro_steps,
        macro_steps_min=macro_steps,
        macro_steps_max=macro_steps,
        early_cross_bonus=0.0,
        initial_phase="auto",
        min_warmup_rallies=10**9,
    )
    vec = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu")
    vec.pool.learner_side[:] = 0
    if timeout_at is not None:
        vec.sim_step[1] = vec.max_sim_steps - timeout_at
    result = vec.step(torch.zeros((n, OL.HL_ACT_DIM)))
    boundary = vec._compute_hl_obs_both()[0]  # learner side is 0 on every court
    return vec, result, boundary


def test_fast_wrapper_latches_timeout_obs_on_the_timeout_substep_not_the_macro_boundary():
    _, (_, _, dones, extras), _ = _fast_latch_run(macro_steps=6, timeout_at=2)
    assert dones.tolist() == [0, 1, 0, 0] and extras["time_outs"].tolist() == [False, True, False, False]
    latched = extras["terminal_obs"]["policy"][1]

    # Same instant with fewer remaining substeps: a macro-boundary read would drift with the length.
    _, (_, _, _, extras_short), _ = _fast_latch_run(macro_steps=3, timeout_at=2)
    assert extras_short["time_outs"].tolist() == [False, True, False, False]
    torch.testing.assert_close(extras_short["terminal_obs"]["policy"][1], latched, atol=1e-6, rtol=0)

    # A live court read at the macro boundary is a genuinely different instant (80 ms of extra flight).
    _, _, boundary_live = _fast_latch_run(macro_steps=6, timeout_at=None)
    assert not torch.allclose(boundary_live[1], latched, atol=1e-6)


def test_fast_wrapper_first_rollout_observation_matches_the_restored_learner_sides():
    """OnPolicyRunner caches the wrapper obs before the pool is restored; the first action must not use it."""
    from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv
    from badmintonlab_game.be2e.stage3_schedule import prepare_first_rollout

    cfg = FastSelfPlayCfg(num_courts=64, initial_phase="auto", macro_steps=1, macro_steps_min=1, macro_steps_max=1)
    torch.manual_seed(1)
    saved_pool = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu").pool.state_dict()
    resumed = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu")
    resumed.get_observations()  # OnPolicyRunner.__init__ reads this once, before any resume logic
    sides_before = resumed.pool.learner_side.clone()
    resumed.pool.load_state_dict(saved_pool)
    assert (resumed.pool.learner_side != sides_before).any(), "setup must actually re-assign some learner sides"

    prepare_first_rollout(
        resumed, next_iteration=5, training_state=None, jitter_start_iter=0, fine50hz_start_iter=0, base_macro_steps=1
    )
    handed_to_first_action = resumed.get_observations()["policy"]  # what runner.learn() reads next
    assert torch.equal(handed_to_first_action, resumed._refresh_hl_obs()["policy"])


def test_fast_surrogate_selfplay_env_rules_symmetry_and_ppo():
    from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv

    torch.manual_seed(123)
    cfg = FastSelfPlayCfg(num_courts=64, initial_phase="auto", min_warmup_rallies=5000)
    env = FastTacticalSelfPlayVecEnv(cfg=cfg, device="cpu")
    obs = env.get_observations()
    assert obs["policy"].shape == (64, OL.HL_DIM) and torch.isfinite(obs["policy"]).all()

    # Step 25 macro-steps (5 seconds of real-time badminton) and confirm rallies resolve with real physics
    rallies = 0
    hits_seen = 0.0
    for _ in range(25):
        obs, rew, dones, extras = env.step(torch.zeros((64, OL.HL_ACT_DIM)))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
        _assert_reward_breakdown(rew, extras)
        if dones.any():
            rallies += int(dones.sum().item())
            hits_seen += float(extras["log"].get("SP/mean_rally_hits", 0.0)) * int(dones.sum().item())
    assert rallies > 10 and hits_seen / max(rallies, 1) >= 1.5

    # Verify full PPO rollout + update compatibility
    ac = Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=OL.HL_ACT_DIM,
        actor_hidden_dims=(64, 64),
        critic_hidden_dims=(64, 64),
    )
    ppo = Be2ePPO(ac, num_learning_epochs=2, num_mini_batches=2, device="cpu")
    ppo.init_storage("rl", 64, 4, obs, [OL.HL_ACT_DIM])
    cur = obs
    for _ in range(4):
        act = ppo.act(cur)
        cur, r, d, ex = env.step(act)
        _assert_reward_breakdown(r, ex)
        ppo.process_env_step(cur, r, d, ex)
    ppo.compute_returns(cur)
    stats = ppo.update()
    assert all(math.isfinite(v) for v in stats.values())


def _assert_reward_breakdown(reward, extras):
    log = extras["log"]
    prefix = "Reward_Transition/"
    parts = ("action_smooth", "action_saturation", "net_cross", "self_fall", "rally_outcome")
    torch.testing.assert_close(sum(log[prefix + name] for name in parts), reward.mean(), atol=1e-6, rtol=0)
    torch.testing.assert_close(log[prefix + "total"], reward.mean())
    duration = extras["stage3_transition_steps"].float().mean() * extras["stage3_step_seconds"]
    torch.testing.assert_close(log[prefix + "duration_s"], duration)


def test_pfsp_includes_timeout_attempts_in_win_rates_and_resume():
    from badmintonlab_game.be2e.pfsp_pool import PFSPOpponentPool

    pool = PFSPOpponentPool(10, "cpu", min_warmup_rallies=1, promote_win_rate=0.65, initial_phase="auto")
    ids = torch.arange(10)
    winners = torch.full((10,), -1, dtype=torch.long)
    winners[0] = pool.learner_side[0]
    assert not pool.record_outcomes(ids, winners, serve_fault_rate=0.0, self_fall_rate=0.0, mean_rally_hits=4.0)
    assert pool.warmup_rallies == 10
    assert pool.ema_win_base == pytest.approx(0.10)
    assert pool.ema_timeout == pytest.approx(0.90)
    saved = pool.state_dict()
    pool.load_state_dict(saved)
    assert pool.completed_rallies == 10
    assert pool.ema_timeout == pytest.approx(0.90)
