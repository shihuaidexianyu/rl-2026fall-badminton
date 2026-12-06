"""Offline unit tests for the online 3-head Saveability Critic and dual-side shot tracker."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from badmintonlab_game.be2e_v3.failure_rewind import capture_court_state
from badmintonlab_game.be2e_v3.saveability_critic import (
    POL_LEARNER,
    POL_V2,
    SAVEABILITY_FEAT_DIM,
    OnlineSaveabilityTracker,
    ThreeHeadSaveabilityCritic,
    canonicalize_defender_state,
    compute_roc_auc,
    extract_saveability_features_batch,
    extract_saveability_features_from_snapshot,
    rot_z180_quat,
)


def test_canonical_180_invariance_of_all_30_features() -> None:
    torch.manual_seed(42)
    n = 16
    sh_p0 = torch.stack(
        (
            torch.empty(n).uniform_(0.5, 4.5),
            torch.empty(n).uniform_(-2.0, 2.0),
            torch.empty(n).uniform_(1.4, 2.6),
        ),
        dim=-1,
    )
    sh_v0 = torch.stack(
        (
            torch.empty(n).uniform_(-10.0, -5.0),
            torch.empty(n).uniform_(-2.0, 2.0),
            torch.empty(n).uniform_(2.0, 6.0),
        ),
        dim=-1,
    )
    rb_p0 = torch.stack(
        (
            torch.empty(n).uniform_(-4.5, -1.5),
            torch.empty(n).uniform_(-1.5, 1.5),
            torch.empty(n).uniform_(0.60, 0.72),
        ),
        dim=-1,
    )
    rb_v0 = torch.randn(n, 3) * 0.8
    rb_q0 = torch.randn(n, 4)
    rb_q0 = rb_q0 / rb_q0.norm(dim=-1, keepdim=True)
    rk_p0 = rb_p0 + torch.tensor([0.25, -0.30, 0.35])

    # Rotate the entire physical scene 180 deg around Z so the identical shot is defended by side 1
    flip_xy = torch.tensor([-1.0, -1.0, 1.0])
    sh_p1 = sh_p0 * flip_xy
    sh_v1 = sh_v0 * flip_xy
    rb_p1 = rb_p0 * flip_xy
    rb_v1 = rb_v0 * flip_xy
    rb_q1 = rot_z180_quat(rb_q0)
    rk_p1 = rk_p0 * flip_xy

    c0 = canonicalize_defender_state(sh_p0, sh_v0, rb_p0, rb_v0, rb_q0, rk_p0, 0)
    c1 = canonicalize_defender_state(sh_p1, sh_v1, rb_p1, rb_v1, rb_q1, rk_p1, 1)
    f0, in0, v0 = extract_saveability_features_batch(*c0)
    f1, in1, v1 = extract_saveability_features_batch(*c1)

    assert f0.shape == (n, SAVEABILITY_FEAT_DIM)
    assert torch.equal(in0, in1)
    assert torch.allclose(f0, f1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v0, v1, atol=1e-5, rtol=1e-5)

    # Also test mixed-side tensor canonicalization
    sides = torch.tensor([0, 1] * (n // 2), dtype=torch.long)
    sh_pm = torch.where((sides == 0).unsqueeze(-1), sh_p0, sh_p1)
    sh_vm = torch.where((sides == 0).unsqueeze(-1), sh_v0, sh_v1)
    rb_pm = torch.where((sides == 0).unsqueeze(-1), rb_p0, rb_p1)
    rb_vm = torch.where((sides == 0).unsqueeze(-1), rb_v0, rb_v1)
    rb_qm = torch.where((sides == 0).unsqueeze(-1), rb_q0, rb_q1)
    rk_pm = torch.where((sides == 0).unsqueeze(-1), rk_p0, rk_p1)
    fm, inm, vm = extract_saveability_features_batch(
        *canonicalize_defender_state(sh_pm, sh_vm, rb_pm, rb_vm, rb_qm, rk_pm, sides)
    )
    assert torch.equal(inm, in0)
    assert torch.allclose(fm, f0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(vm, v0, atol=1e-5, rtol=1e-5)


def test_rk4_features_distinguish_in_bounds_net_fault_out_and_vreq() -> None:
    # 0: Easy center clear right to defender (in-bounds, low v_req)
    # 1: Fast far wide corner shot (in-bounds, high v_req)
    # 2: Low ball straight into net (not in-bounds)
    # 3: Way-out sideline shot (not in-bounds)
    sh_p = torch.tensor(
        [
            [2.5, 0.0, 2.2],
            [1.5, 0.0, 2.4],
            [1.5, 0.0, 0.8],
            [2.0, 0.0, 2.2],
        ]
    )
    sh_v = torch.tensor(
        [
            [-8.0, 0.0, 5.5],
            [-11.0, -4.5, 1.5],
            [-8.0, 0.0, -1.0],
            [-7.0, -9.0, 4.5],
        ]
    )
    rb_p = torch.tensor(
        [
            [-3.0, 0.0, 0.68],
            [-2.5, 1.5, 0.68],
            [-3.0, 0.0, 0.68],
            [-3.0, 0.0, 0.68],
        ]
    )
    rb_v = torch.zeros(4, 3)
    rb_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4)
    rk_p = rb_p + torch.tensor([0.2, -0.2, 0.3])

    feats, in_b, v_req = extract_saveability_features_batch(sh_p, sh_v, rb_p, rb_v, rb_q, rk_p)
    assert torch.isfinite(feats).all()
    assert bool(in_b[0])
    assert bool(in_b[1])
    assert not bool(in_b[2])
    assert not bool(in_b[3])
    assert float(v_req[1]) > float(v_req[0]) + 1.0
    # Feature index 9 stores v_req / 3.0 exactly
    assert torch.allclose(feats[:, 9] * 3.0, v_req, atol=1e-6)


def test_online_tracker_dual_side_simultaneous_returns_and_post_contact_fall() -> None:
    dev = torch.device("cpu")
    n = 3
    tracker = OnlineSaveabilityTracker(n, dev, post_contact_steps=3)

    rb_p0 = torch.tensor([[-3.0, 0.0, 0.68]] * n)
    rb_p1 = torch.tensor([[3.0, 0.0, 0.68]] * n)
    rb_v = (torch.zeros(n, 3), torch.zeros(n, 3))
    rb_q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)
    rb_q1 = rot_z180_quat(rb_q0)
    rk_p0 = rb_p0 + torch.tensor([0.2, -0.2, 0.3])
    rk_p1 = rb_p1 + torch.tensor([-0.2, 0.2, 0.3])
    pol_ids = torch.tensor([[POL_LEARNER, POL_V2]] * n, dtype=torch.long)

    # Step 0: Player 1 hits an in-bounds ball toward Player 0 on all 3 courts
    sh_p_inc = torch.tensor([[2.5, 0.0, 2.2]] * n)
    sh_v_inc = torch.tensor([[-8.0, 0.0, 5.5]] * n)
    em0 = tracker.step(
        just_hit=torch.tensor([[False, True]] * n),
        court_fell=torch.zeros((n, 2), dtype=torch.bool),
        done_mask=torch.zeros(n, dtype=torch.bool),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.full((n,), -1, dtype=torch.long),
        foul_mask=torch.zeros(n, dtype=torch.bool),
        sh_pos_local=sh_p_inc,
        sh_vel=sh_v_inc,
        rb_pos_local=(rb_p0, rb_p1),
        rb_vel=rb_v,
        rb_quat=(rb_q0, rb_q1),
        rk_pos_local=(rk_p0, rk_p1),
        side_pol_ids=pol_ids,
    )
    assert em0 is None
    assert tracker.active[:, 0].all()
    assert (~tracker.active[:, 1]).all()

    # Step 1:
    #   Court 0: Player 0 returns cleanly -> starts 3-step upright check on side 0 AND simultaneously
    #            registers a new incoming shot on side 1 (V2)!
    #   Court 1: Player 0 returns cleanly, will fall on step 2!
    #   Court 2: Player 0 misses and loses rally (rally_loser=0, done=True) -> emits (clean=0, contact=0)
    sh_p_ret = torch.tensor([[-2.5, 0.0, 2.2]] * n)
    sh_v_ret = torch.tensor([[8.0, 0.0, 5.5]] * n)
    em1 = tracker.step(
        just_hit=torch.tensor([[True, False], [True, False], [False, False]]),
        court_fell=torch.zeros((n, 2), dtype=torch.bool),
        done_mask=torch.tensor([False, False, True]),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.tensor([-1, -1, 0], dtype=torch.long),
        foul_mask=torch.zeros(n, dtype=torch.bool),
        sh_pos_local=sh_p_ret,
        sh_vel=sh_v_ret,
        rb_pos_local=(rb_p0, rb_p1),
        rb_vel=rb_v,
        rb_quat=(rb_q0, rb_q1),
        rk_pos_local=(rk_p0, rk_p1),
        side_pol_ids=pol_ids,
    )
    assert em1 is not None
    assert em1.pol_ids.tolist() == [POL_LEARNER]
    assert em1.clean_save.tolist() == [0.0]
    assert em1.contact.tolist() == [0.0]
    # Dual-side check: BOTH side 0 (post-contact check) AND side 1 (new incoming V2 shot) are active on courts 0 & 1!
    assert tracker.active[0, 0] and tracker.active[0, 1]
    assert tracker.active[1, 0] and tracker.active[1, 1]
    assert not tracker.active[2, 0] and not tracker.active[2, 1]

    # Step 2: Court 1 Player 0 falls during post-contact verification -> emits clean=0, contact=1!
    em2 = tracker.step(
        just_hit=torch.zeros((n, 2), dtype=torch.bool),
        court_fell=torch.tensor([[False, False], [True, False], [False, False]]),
        done_mask=torch.zeros(n, dtype=torch.bool),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.full((n,), -1, dtype=torch.long),
        foul_mask=torch.zeros(n, dtype=torch.bool),
        sh_pos_local=sh_p_ret,
        sh_vel=sh_v_ret,
        rb_pos_local=(rb_p0, rb_p1),
        rb_vel=rb_v,
        rb_quat=(rb_q0, rb_q1),
        rk_pos_local=(rk_p0, rk_p1),
        side_pol_ids=pol_ids,
    )
    assert em2 is not None
    assert em2.pol_ids.tolist() == [POL_LEARNER]
    assert em2.clean_save.tolist() == [0.0]
    assert em2.contact.tolist() == [1.0]

    # Step 3 & 4: Court 0 Player 0 completes 3 upright post-contact steps -> emits clean=1, contact=1!
    # Meanwhile Court 0 Player 1 (V2) misses and loses on step 4 -> emits POL_V2 clean=0, contact=0!
    em3 = tracker.step(
        just_hit=torch.zeros((n, 2), dtype=torch.bool),
        court_fell=torch.zeros((n, 2), dtype=torch.bool),
        done_mask=torch.zeros(n, dtype=torch.bool),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.full((n,), -1, dtype=torch.long),
        foul_mask=torch.zeros(n, dtype=torch.bool),
        sh_pos_local=sh_p_ret,
        sh_vel=sh_v_ret,
        rb_pos_local=(rb_p0, rb_p1),
        rb_vel=rb_v,
        rb_quat=(rb_q0, rb_q1),
        rk_pos_local=(rk_p0, rk_p1),
        side_pol_ids=pol_ids,
    )
    assert em3 is None

    em4 = tracker.step(
        just_hit=torch.zeros((n, 2), dtype=torch.bool),
        court_fell=torch.zeros((n, 2), dtype=torch.bool),
        done_mask=torch.tensor([True, False, False]),
        tout_mask=torch.zeros(n, dtype=torch.bool),
        rally_loser=torch.tensor([1, -1, -1], dtype=torch.long),
        foul_mask=torch.zeros(n, dtype=torch.bool),
        sh_pos_local=sh_p_ret,
        sh_vel=sh_v_ret,
        rb_pos_local=(rb_p0, rb_p1),
        rb_vel=rb_v,
        rb_quat=(rb_q0, rb_q1),
        rk_pos_local=(rk_p0, rk_p1),
        side_pol_ids=pol_ids,
    )
    assert em4 is not None
    assert em4.pol_ids.tolist() == [POL_LEARNER, POL_V2]
    assert em4.clean_save.tolist() == [1.0, 0.0]
    assert em4.contact.tolist() == [1.0, 0.0]


def test_three_head_critic_cold_start_learning_breakthrough_and_roundtrip() -> None:
    torch.manual_seed(7)
    critic = ThreeHeadSaveabilityCritic(min_head_samples=32, lr=5e-3)

    # Cold-start safe neutral estimates
    probe = torch.randn(5, SAVEABILITY_FEAT_DIM)
    cold = critic.predict_scores(probe)
    assert torch.allclose(cold["p_feas"], torch.full((5,), 0.5))
    assert torch.allclose(cold["regret"], torch.full((5,), 0.25))

    # Create separable dataset:
    #   easy (x[:, 0] > 0.5): both pi and V2 save
    #   blindspot (x[:, 0] < -0.5 and x[:, 1] > 0.5): V2 saves, pi fails!
    #   dead (x[:, 0] < -0.5 and x[:, 1] < -0.5): neither saves initially
    n = 400
    x = torch.randn(n, SAVEABILITY_FEAT_DIM)
    y_pi = (x[:, 0] > 0.0).float()
    y_v2 = ((x[:, 0] > 0.0) | (x[:, 1] > 0.5)).float()

    critic.add_online_samples(x, torch.full((n,), POL_LEARNER, dtype=torch.long), y_pi, y_pi)
    critic.add_online_samples(x, torch.full((n,), POL_V2, dtype=torch.long), y_v2, y_v2)

    metrics = critic.train_online(steps=120, batch_size=128)
    assert metrics["SaveCrit/auc_pi"] > 0.90
    assert metrics["SaveCrit/auc_v2"] > 0.90

    # Blind-spot test point: x0 = -2.0, x1 = +2.5 -> V2 saves, pi misses -> high p_feas & high regret!
    blind = torch.zeros(1, SAVEABILITY_FEAT_DIM)
    blind[0, 0] = -2.0
    blind[0, 1] = 2.5
    dead = torch.zeros(1, SAVEABILITY_FEAT_DIM)
    dead[0, 0] = -2.0
    dead[0, 1] = -2.5

    scores_before = critic.predict_scores(torch.cat((blind, dead), dim=0))
    assert float(scores_before["p_v2"][0]) > 0.75
    assert float(scores_before["p_pi"][0]) < 0.25
    assert float(scores_before["p_feas"][0]) > 0.75
    assert float(scores_before["v2_gap"][0]) > 0.45
    assert float(scores_before["p_feas"][1]) < 0.20

    # Feed GRPO breakthrough recoveries near the dead/frontier point -> lifts best_head & p_feas!
    bt = dead.repeat(60, 1) + 0.05 * torch.randn(60, SAVEABILITY_FEAT_DIM)
    critic.add_grpo_breakthroughs(bt, repeats=3)
    critic.train_online(steps=80, batch_size=128)
    scores_after = critic.predict_scores(dead)
    assert float(scores_after["p_best"][0]) > float(scores_before["p_best"][1]) + 0.30
    assert float(scores_after["p_feas"][0]) > float(scores_before["p_feas"][1]) + 0.30

    # Checkpoint bundle round-trip preserves exact weights, norm stats, and buffers
    bundle = critic.state_dict_bundle()
    restored = ThreeHeadSaveabilityCritic(min_head_samples=32)
    restored.load_state_dict_bundle(bundle)
    assert len(restored.pi_buf) == len(critic.pi_buf)
    assert len(restored.v2_buf) == len(critic.v2_buf)
    assert len(restored.best_buf) == len(critic.best_buf)
    s_orig = critic.predict_scores(probe)
    s_rest = restored.predict_scores(probe)
    for k in s_orig:
        assert torch.allclose(s_orig[k], s_rest[k], atol=1e-6)


def test_compute_roc_auc_and_snapshot_fallback() -> None:
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert compute_roc_auc(y, torch.tensor([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert compute_roc_auc(y, torch.tensor([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert math.isnan(compute_roc_auc(torch.ones(4), torch.arange(4.0)))

    # Fallback snapshot extraction
    origins = torch.zeros(1, 3)
    sh_root = torch.tensor([[2.5, 0.0, 2.2, 1.0, 0.0, 0.0, 0.0, -8.0, 0.0, 5.5, 0.0, 0.0, 0.0]])
    rb0_root = torch.tensor([[-3.0, 0.0, 0.68, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    rb1_root = torch.tensor([[3.0, 0.0, 0.68, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    def _mk(root):
        return SimpleNamespace(
            data=SimpleNamespace(
                root_state_w=root,
                joint_pos=torch.zeros(1, 3),
                joint_vel=torch.zeros(1, 3),
                joint_pos_target=torch.zeros(1, 3),
                joint_vel_target=torch.zeros(1, 3),
                joint_effort_target=torch.zeros(1, 3),
            ),
            actuators={},
        )

    fake_base = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        _robots=(_mk(rb0_root), _mk(rb1_root)),
        _shuttle=_mk(sh_root),
        scene=SimpleNamespace(env_origins=origins, sensors={}),
        action_manager=SimpleNamespace(_action=torch.zeros(1, 6), _prev_action=torch.zeros(1, 6), _terms={}),
        _sim_step_counter=1,
        common_step_counter=1,
    )
    snap = capture_court_state(fake_base, torch.tensor([0]))
    feat, in_b, v_req = extract_saveability_features_from_snapshot(snap, learner_side=0)
    assert feat.shape == (SAVEABILITY_FEAT_DIM,)
    assert torch.isfinite(feat).all()
    assert in_b
    assert v_req >= 0.0
