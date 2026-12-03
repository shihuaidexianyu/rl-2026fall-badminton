"""Pure-PyTorch CPU unit tests for ``be2e_v2`` Stage 2B observations, offsets, history, and Multi-Critic rewards."""

from __future__ import annotations

import pytest
import torch
from badmintonlab_game.be2e_v2 import (
    INTERCEPT_HEIGHTS_2B,
    NUM_UPPER_JOINTS,
    READY_ROOT_Z,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2B_CRITIC_DIM,
    STAGE2B_GROUP_NAMES,
    STAGE2B_TERM_NAMES,
    MultiCriticActorCritic,
    RewardStatsTracker,
    Stage2BRewardWeights,
    UpperHistoryBuffer,
    V2ActionContract,
    build_stage2b_actor_obs,
    build_stage2b_critic_obs,
    compute_stage2b_rewards,
    decode_stage2b_offset,
    pack_multi_height_intercepts,
    per_stage2b_std_bounds,
)
from badmintonlab_game.skill.contract import NUM_JOINTS


def test_stage2b_obs_offset_decoder_and_history():
    n = 6
    assert STAGE2B_ACTION_DIM == 13
    assert STAGE2B_ACTOR_DIM == 185
    assert STAGE2B_CRITIC_DIM == 205

    # 1. Std bounds cover 9 upper + 4 offset dims cleanly
    for prof in ("default", "polish", "explore"):
        init_s, lo_s, hi_s = per_stage2b_std_bounds(prof)
        assert len(init_s) == len(lo_s) == len(hi_s) == STAGE2B_ACTION_DIM
        assert all(0.0 < lo <= init <= hi for lo, init, hi in zip(lo_s, init_s, hi_s))

    # 2. Offset decoder bounds and strict non-strike zeroing
    a_off = torch.tensor(
        [
            [10.0, -10.0, 10.0, 10.0],
            [-10.0, 10.0, -10.0, -10.0],
            [5.0, 5.0, 5.0, -5.0],
        ]
    )
    non_strike = torch.tensor([False, False, True])
    dxy, dyaw, h = decode_stage2b_offset(
        a_off, max_xy=0.65, max_yaw=1.25, h_min=0.54, h_max=0.70, non_strike_mask=non_strike
    )
    assert float(dxy[0, 0]) <= 0.65 + 1e-6 and float(dxy[0, 0]) > 0.64
    assert float(dxy[0, 1]) >= -0.65 - 1e-6 and float(dxy[0, 1]) < -0.64
    assert float(dyaw[0]) <= 1.25 + 1e-6 and float(dyaw[1]) >= -1.25 - 1e-6
    assert float(h[0]) <= 0.70 + 1e-6 and float(h[1]) >= 0.54 - 1e-6
    torch.testing.assert_close(dxy[2], torch.zeros(2))
    torch.testing.assert_close(dyaw[2], torch.tensor(0.0))
    torch.testing.assert_close(h[2], torch.tensor(READY_ROOT_Z))

    # 3. Upper 3-frame ring buffer shift & reset
    hist = UpperHistoryBuffer(n, "cpu")
    q0 = torch.full((n, NUM_UPPER_JOINTS), 0.25)
    hist.reset(torch.arange(n), q0)
    torch.testing.assert_close(hist.q[0], q0)
    torch.testing.assert_close(hist.q[2], q0)
    hist.push(torch.full((n, NUM_UPPER_JOINTS), 0.5), torch.ones((n, STAGE2B_ACTION_DIM)))
    torch.testing.assert_close(hist.q[0], torch.full((n, NUM_UPPER_JOINTS), 0.5))
    torch.testing.assert_close(hist.q[1], q0)
    torch.testing.assert_close(hist.a[0], torch.ones((n, STAGE2B_ACTION_DIM)))
    torch.testing.assert_close(hist.a[1], torch.zeros((n, STAGE2B_ACTION_DIM)))

    # 4. Multi-height intercept packing (real RK4 solver keys) masks invalid rows to zero
    preds = {
        float(hv): {
            "p_imp": torch.tensor([[-2.0, 0.5, hv]] * n),
            "t_imp": torch.full((n,), 0.6),
            "reached_target": torch.tensor([True, False, True, False, True, True]),
        }
        for hv in INTERCEPT_HEIGHTS_2B
    }
    pelvis_l = torch.tensor([[-3.5, 0.0, READY_ROOT_Z]] * n)
    pyaw = torch.zeros(n)
    feat = pack_multi_height_intercepts(preds, pelvis_l, pyaw)
    assert feat.shape == (n, len(INTERCEPT_HEIGHTS_2B) * 5)
    torch.testing.assert_close(feat[1], torch.zeros(len(INTERCEPT_HEIGHTS_2B) * 5))
    assert float(feat[0, 4]) == 1.0

    # 5. Actor & Critic builders produce exact 185D / 205D finite tensors compatible with MultiCriticActorCritic
    actor_obs = build_stage2b_actor_obs(
        root_z_local=torch.full((n,), READY_ROOT_Z),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        pelvis_lin_vel_w=torch.zeros(n, 3),
        pelvis_yaw=pyaw,
        ang_vel_b=torch.zeros(n, 3),
        q_rel_ready=torch.zeros(n, NUM_JOINTS),
        qd=torch.zeros(n, NUM_JOINTS),
        last_a_2b=torch.zeros(n, STAGE2B_ACTION_DIM),
        hist1_q_upper=hist.q[0],
        hist1_a_2b=hist.a[0],
        hist2_q_upper=hist.q[1],
        hist2_a_2b=hist.a[1],
        hist3_q_upper=hist.q[2],
        hist3_a_2b=hist.a[2],
        pelvis_pos_local=pelvis_l,
        racket_pos_local=pelvis_l + torch.tensor([[0.4, -0.3, 0.4]] * n),
        racket_vel_w=torch.zeros(n, 3),
        racket_face_x_w=torch.tensor([[1.0, 0.0, 0.0]] * n),
        ball_pos_local=torch.tensor([[1.0, 0.2, 1.5]] * n),
        ball_vel_w=torch.tensor([[-8.0, 0.0, -1.0]] * n),
        ball_active=torch.ones(n, dtype=torch.bool),
        intercepts_4h=feat,
        ball_land_xy_local=torch.tensor([[-3.0, 0.2]] * n),
        ball_t_land=torch.full((n,), 0.8),
        target_landing_court=torch.tensor([[3.5, 1.0]] * n),
        shot_arc=torch.zeros(n),
        home_xy_local=torch.tensor([[-3.6, 0.0]] * n),
        is_serve=torch.zeros(n, dtype=torch.bool),
        i_non_strike=torch.zeros(n, dtype=torch.bool),
        g_ready=torch.zeros(n),
        latched=torch.zeros(n, dtype=torch.bool),
        has_contact=torch.zeros(n, dtype=torch.bool),
        required_face=torch.ones(n, dtype=torch.int8),
    )
    critic_obs = build_stage2b_critic_obs(
        actor_obs=actor_obs,
        foot_contact=torch.ones(n, 2),
        foot_force_bw=torch.full((n, 2), 0.5),
        actuator_delays_norm=torch.full((n, 5), 0.5),
        racket_to_ball_p=torch.zeros(n, 3),
        min_rb_dist=torch.ones(n),
        target_normal_p=torch.tensor([[1.0, 0.0, 0.0]] * n),
        ball_speed=torch.full((n,), 8.0),
        subtask_onehot=torch.tensor([[0.0, 1.0, 0.0]] * n),
    )
    assert actor_obs.shape == (n, STAGE2B_ACTOR_DIM)
    assert critic_obs.shape == (n, STAGE2B_CRITIC_DIM)
    assert torch.isfinite(actor_obs).all() and torch.isfinite(critic_obs).all()

    # 6. When i_non_strike == True (post-hit / OOB let-go), all ball obs slices must be identically zero
    from badmintonlab_game.be2e_v2 import STAGE2B_ACTOR_SLICES

    ns_obs = build_stage2b_actor_obs(
        root_z_local=torch.full((n,), READY_ROOT_Z),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        pelvis_lin_vel_w=torch.zeros(n, 3),
        pelvis_yaw=pyaw,
        ang_vel_b=torch.zeros(n, 3),
        q_rel_ready=torch.zeros(n, NUM_JOINTS),
        qd=torch.zeros(n, NUM_JOINTS),
        last_a_2b=torch.zeros(n, STAGE2B_ACTION_DIM),
        hist1_q_upper=hist.q[0],
        hist1_a_2b=hist.a[0],
        hist2_q_upper=hist.q[1],
        hist2_a_2b=hist.a[1],
        hist3_q_upper=hist.q[2],
        hist3_a_2b=hist.a[2],
        pelvis_pos_local=pelvis_l,
        racket_pos_local=pelvis_l + torch.tensor([[0.4, -0.3, 0.4]] * n),
        racket_vel_w=torch.zeros(n, 3),
        racket_face_x_w=torch.tensor([[1.0, 0.0, 0.0]] * n),
        ball_pos_local=torch.tensor([[5.0, 1.5, 2.5]] * n),
        ball_vel_w=torch.tensor([[15.0, 2.0, -1.0]] * n),
        ball_active=torch.ones(n, dtype=torch.bool),
        intercepts_4h=feat,
        ball_land_xy_local=torch.tensor([[4.0, 1.0]] * n),
        ball_t_land=torch.full((n,), 1.2),
        target_landing_court=torch.tensor([[3.5, 1.0]] * n),
        shot_arc=torch.zeros(n),
        home_xy_local=torch.tensor([[-3.6, 0.0]] * n),
        is_serve=torch.zeros(n, dtype=torch.bool),
        i_non_strike=torch.ones(n, dtype=torch.bool),
        g_ready=torch.ones(n),
        latched=torch.zeros(n, dtype=torch.bool),
        has_contact=torch.ones(n, dtype=torch.bool),
        required_face=torch.zeros(n, dtype=torch.int8),
    )
    for key in ("ball_pos_p", "ball_vel_p", "ball_active", "intercepts_4h", "ball_land_p"):
        torch.testing.assert_close(ns_obs[:, STAGE2B_ACTOR_SLICES[key]], torch.zeros_like(ns_obs[:, STAGE2B_ACTOR_SLICES[key]]))

    net = MultiCriticActorCritic(
        obs={"policy": actor_obs, "critic": critic_obs},
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=STAGE2B_ACTION_DIM,
        num_critics=3,
    )
    assert net.act_inference({"policy": actor_obs}).shape == (n, STAGE2B_ACTION_DIM)
    assert net.evaluate({"critic": critic_obs}).shape == (n, 3)


def test_stage2b_rewards_multicritic_gating_and_symmetry():
    w = Stage2BRewardWeights()
    contract = V2ActionContract()
    q_up_ready = contract.q_ready[contract.upper_idx]
    n = 4

    def _base_kwargs(n_rows: int):
        return dict(
            w=w,
            dt=0.02,
            approach_step_score=torch.zeros(n_rows),
            wrong_face_score=torch.zeros(n_rows),
            required_stroke_active=torch.ones(n_rows, dtype=torch.bool),
            in_approach_window=torch.ones(n_rows, dtype=torch.bool),
            best_approach_kern=torch.zeros(n_rows),
            legal_contact_new=torch.zeros(n_rows, dtype=torch.bool),
            sweet_hit=torch.zeros(n_rows, dtype=torch.bool),
            contact_local_yz=torch.zeros(n_rows, 2),
            contact_face_score=torch.ones(n_rows),
            contact_face_mult=torch.ones(n_rows),
            contact_face_match=torch.ones(n_rows, dtype=torch.bool),
            is_serve=torch.zeros(n_rows, dtype=torch.bool),
            contact_z_w=torch.full((n_rows,), 1.0),
            due_40=torch.zeros(n_rows, dtype=torch.bool),
            hit_x=torch.full((n_rows,), -3.0),
            pred_land_p=torch.tensor([[3.5, 0.5, 0.03]] * n_rows),
            pred_net_y_out=torch.zeros(n_rows),
            pred_net_z_out=torch.full((n_rows,), 2.2),
            pred_crossed_out=torch.ones(n_rows, dtype=torch.bool),
            pred_net_clear=torch.ones(n_rows, dtype=torch.bool),
            pred_land_in_opp=torch.ones(n_rows, dtype=torch.bool),
            pred_t_land=torch.full((n_rows,), 0.90),
            ball_vel_out_x=torch.full((n_rows,), 12.0),
            ball_vel_out_z=torch.full((n_rows,), 2.0),
            target_landing_court=torch.tensor([[3.5, 0.5]] * n_rows),
            shot_arc=torch.zeros(n_rows),
            chase_dist=torch.ones(n_rows),
            min_chase_dist=torch.ones(n_rows),
            chase_active=torch.zeros(n_rows, dtype=torch.bool),
            miss_event=torch.zeros(n_rows, dtype=torch.bool),
            fault_new=torch.zeros(n_rows, dtype=torch.bool),
            fallen=torch.zeros(n_rows, dtype=torch.bool),
            shot_paid=torch.zeros(n_rows),
            g_ready=torch.zeros(n_rows),
            q_upper_actual=q_up_ready.unsqueeze(0).expand(n_rows, -1).clone(),
            q_upper_ready=q_up_ready,
            qd_upper=torch.zeros(n_rows, NUM_UPPER_JOINTS),
            a_2b=torch.zeros(n_rows, STAGE2B_ACTION_DIM),
            prev_a_2b=torch.zeros(n_rows, STAGE2B_ACTION_DIM),
            hard_limit_excess_upper=torch.zeros(n_rows, NUM_UPPER_JOINTS),
        )

    # 1. When g_ready == 0, attractor head is identically zero even at exact ready pose
    kw = _base_kwargs(n)
    tot, grp, terms, _, _, _ = compute_stage2b_rewards(**kw)
    assert set(terms.keys()) == set(STAGE2B_TERM_NAMES)
    assert torch.all(grp[:, 1] == 0.0)
    torch.testing.assert_close(tot, grp.sum(dim=-1))

    # 2. When g_ready == 1, ready pose + zero offset strictly outperforms deviated upper pose + nonzero offset
    kw2 = _base_kwargs(2)
    kw2["g_ready"] = torch.ones(2)
    kw2["q_upper_actual"][1] = q_up_ready + 0.8
    kw2["a_2b"][1, 9:13] = 1.0
    _, grp2, terms2, _, _, _ = compute_stage2b_rewards(**kw2)
    assert float(terms2["attr_upper_pose"][0]) > 2.0 * float(terms2["attr_upper_pose"][1])
    assert float(terms2["attr_offset_zero"][0]) > 3.0 * float(terms2["attr_offset_zero"][1])
    assert float(grp2[0, 1]) > float(grp2[1, 1])

    # 3. Correct-face sweet contact + 40 ms landing beats wrong-face contact & clawback fires on fall
    kw3 = _base_kwargs(3)
    kw3["legal_contact_new"] = torch.tensor([True, True, False])
    kw3["sweet_hit"] = torch.tensor([True, True, False])
    kw3["contact_face_match"] = torch.tensor([True, False, True])
    kw3["contact_face_mult"] = torch.tensor([1.0, 0.0, 1.0])
    kw3["due_40"] = torch.tensor([True, True, False])
    kw3["fallen"] = torch.tensor([False, False, True])
    kw3["shot_paid"] = torch.tensor([0.0, 0.0, 20.0])
    tot3, _, terms3, _, _, _ = compute_stage2b_rewards(**kw3)
    assert float(tot3[0]) > float(tot3[1]) + 10.0
    assert float(terms3["task_contact"][1]) < 0.0
    assert float(terms3["task_fall"][2]) == pytest.approx(w.fall_penalty - w.clawback_cap)

    # 4. Serve height warning in (1.08, 1.15] fires only on high legal serves
    kw4 = _base_kwargs(2)
    kw4["legal_contact_new"] = torch.tensor([True, True])
    kw4["is_serve"] = torch.tensor([True, True])
    kw4["contact_z_w"] = torch.tensor([0.95, 1.14])
    _, _, terms4, _, _, _ = compute_stage2b_rewards(**kw4)
    assert float(terms4["task_fault"][0]) == 0.0
    assert float(terms4["task_fault"][1]) < 0.0

    # A single confirmed prediction earns the extra return credit. A serve,
    # out ball, fallen player, or step after settlement cannot collect it.
    returns = _base_kwargs(5)
    returns["due_40"] = torch.tensor([True, True, True, True, False])
    returns["is_serve"][1] = True
    returns["pred_land_in_opp"][2] = False
    returns["fallen"][3] = True
    _, _, default_terms, _, _, default_credit = compute_stage2b_rewards(**returns)
    returns["w"] = Stage2BRewardWeights(legal_return_bonus=4.0, receive_accuracy_scale=0.25)
    _, _, legal_terms, _, _, legal_credit = compute_stage2b_rewards(**returns)
    torch.testing.assert_close(legal_terms["task_legal_return"], torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(legal_terms["task_land_acc"][0], 0.25 * default_terms["task_land_acc"][0])
    torch.testing.assert_close(legal_terms["task_land_acc"][1], default_terms["task_land_acc"][1])
    torch.testing.assert_close(
        legal_credit,
        default_credit + legal_terms["task_legal_return"] + legal_terms["task_land_acc"] - default_terms["task_land_acc"],
    )

    # 5. Tracker accepts exact STAGE2B_TERM_NAMES and STAGE2B_GROUP_NAMES
    tracker = RewardStatsTracker(STAGE2B_TERM_NAMES, STAGE2B_GROUP_NAMES, "cpu")
    tracker.record(terms, grp)
    stats = tracker.flush()
    assert "GroupMean/task" in stats and "RewMean/attr_upper_pose" in stats
