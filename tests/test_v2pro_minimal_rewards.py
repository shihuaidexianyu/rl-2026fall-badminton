"""Unit tests for 4-pillar verified minimal V2-Pro Stage 2A (B3-Drive-S) & Stage 2B/2C (M3-UltraClean) rewards."""

from __future__ import annotations

import torch

from badmintonlab_game.be2e_v2pro.rewards_2a_minimal import (
    MINIMAL_2A_TERM_NAMES,
    Stage2AMinimalRewardWeights,
    compute_stage2a_minimal_rewards,
)
from badmintonlab_game.be2e_v2pro.rewards_2b_minimal import (
    MINIMAL_2B_TERM_NAMES,
    Stage2BMinimalRewardWeights,
    compute_stage2b_minimal_rewards,
)


def _base_2b_kwargs(n: int = 4) -> dict:
    return {
        "w": Stage2BMinimalRewardWeights(),
        "dt": 0.02,
        "approach_step_score": torch.zeros(n),
        "wrong_face_score": torch.zeros(n),
        "required_stroke_active": torch.ones(n, dtype=torch.bool),
        "in_approach_window": torch.zeros(n, dtype=torch.bool),
        "best_approach_kern": torch.zeros(n),
        "legal_contact_new": torch.zeros(n, dtype=torch.bool),
        "sweet_hit": torch.ones(n, dtype=torch.bool),
        "contact_face_score": torch.ones(n),
        "contact_face_mult": torch.ones(n),
        "contact_face_match": torch.ones(n, dtype=torch.bool),
        "is_serve": torch.zeros(n, dtype=torch.bool),
        "is_letgo": torch.zeros(n, dtype=torch.bool),
        "contact_z_w": torch.full((n,), 1.05),
        "tilt_rad": torch.full((n,), 0.15),
        "due_40": torch.zeros(n, dtype=torch.bool),
        "pred_land_p": torch.tensor([[4.2, 0.5, 0.0]] * n),
        "pred_net_clear": torch.ones(n, dtype=torch.bool),
        "pred_land_in_opp": torch.ones(n, dtype=torch.bool),
        "pred_t_land": torch.full((n,), 1.00),
        "target_landing_court": torch.tensor([[4.2, 0.5]] * n),
        "shot_arc": torch.full((n,), 0.0),
        "home_dist": torch.full((n,), 1.5),
        "min_home_dist": torch.full((n,), 1.5),
        "recover_active": torch.zeros(n, dtype=torch.bool),
        "recover_paid": torch.zeros(n),
        "miss_event": torch.zeros(n, dtype=torch.bool),
        "fault_new": torch.zeros(n, dtype=torch.bool),
        "high_serve_fault_new": torch.zeros(n, dtype=torch.bool),
        "letgo_clean_event": torch.zeros(n, dtype=torch.bool),
        "letgo_touch_event": torch.zeros(n, dtype=torch.bool),
        "fallen": torch.zeros(n, dtype=torch.bool),
        "shot_paid": torch.zeros(n),
        "shot_fault_paid": torch.zeros(n, dtype=torch.bool),
        "g_ready": torch.zeros(n),
        "q_upper_actual": torch.zeros(n, 9),
        "q_upper_ready": torch.zeros(n, 9),
        "qd_upper": torch.zeros(n, 9),
        "a_2b": torch.zeros(n, 13),
        "prev_a_2b": torch.zeros(n, 13),
        "hard_limit_excess_upper": torch.zeros(n, 9),
        "pelvis_vel_p": torch.zeros(n, 3),
        "lfoot_rel_p": torch.tensor([[0.0, 0.12, -0.65]] * n),
        "rfoot_rel_p": torch.tensor([[0.0, -0.12, -0.65]] * n),
        "trunk_pitch_rad": torch.zeros(n),
        "anchor_dist": torch.full((n,), 2.0),
    }


def test_2a_minimal_braking_envelope_and_anti_crab():
    w = Stage2AMinimalRewardWeights()
    tot, grp, terms, _ = compute_stage2a_minimal_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.tensor([[2.5, 0.0, 0.0], [2.5, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        e_pos_p=torch.tensor([[2.5, 0.0], [2.5, 0.0], [0.04, 0.0], [3.0, 0.0]]),
        pelvis_yaw=torch.tensor([0.0, 1.50, 0.0, 0.0]),
        target_pelvis_yaw=torch.zeros(4),
        root_z_local=torch.full((4,), 0.655),
        target_h=torch.full((4,), 0.655),
        tilt_rad=torch.full((4,), 0.10),
        trunk_pitch_rad=torch.zeros(4),
        q_leg_actual=torch.zeros(4, 12),
        q_leg_ready=torch.zeros(4, 12),
        qd_leg=torch.zeros(4, 12),
        hard_limit_excess_leg=torch.zeros(4, 12),
        a_leg=torch.zeros(4, 12),
        prev_a_leg=torch.zeros(4, 12),
        left_sole_z=torch.zeros(4),
        right_sole_z=torch.zeros(4),
        lfoot_rel_p=torch.zeros(4, 3),
        rfoot_rel_p=torch.zeros(4, 3),
        g_ready=torch.zeros(4),
        active_move=torch.ones(4, dtype=torch.bool),
        min_dist_so_far=torch.tensor([2.55, 2.55, 0.04, 3.0]),
        arrived_event=torch.zeros(4, dtype=torch.bool),
        fallen=torch.zeros(4, dtype=torch.bool),
    )
    assert set(terms.keys()) == set(MINIMAL_2A_TERM_NAMES)
    assert grp.shape == (4, 3) and torch.isfinite(tot).all()
    assert terms["task_speed"][0] > 3.0 * terms["task_speed"][1]
    assert terms["task_speed"][2].item() == 0.0
    assert tot[0] > 5.0 * tot[3]


def test_2a_minimal_anti_bunny_hop_and_alternating_gait():
    w = Stage2AMinimalRewardWeights()
    # [0] clean alternating L<->R runner touchdown (single stance + alt touch + z=0.65m)
    # [1] scissored athletic running flight (both air 0.08s, |dLR|=0.32m -> ZERO kangaroo hop penalty!)
    # [2] in-phase kangaroo hop (both air 0.06s, |dLR|=0.02m, z=0.76m -> strong negative penalty!)
    # [3] bilateral double-stance stomp + dual touchdown slam (L+R glued -> strong negative penalty!)
    # [4] high-knee marching in place (v=0 -> exact 0 gait!)
    tot, _, terms, _ = compute_stage2a_minimal_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.tensor([[2.2, 0.0, 0.0], [2.2, 0.0, 0.0], [1.6, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        e_pos_p=torch.tensor([[2.5, 0.0]] * 5),
        pelvis_yaw=torch.zeros(5),
        target_pelvis_yaw=torch.zeros(5),
        root_z_local=torch.tensor([0.65, 0.65, 0.76, 0.64, 0.655]),
        target_h=torch.full((5,), 0.655),
        tilt_rad=torch.full((5,), 0.10),
        trunk_pitch_rad=torch.full((5,), 0.10),
        q_leg_actual=torch.zeros(5, 12),
        q_leg_ready=torch.zeros(5, 12),
        qd_leg=torch.zeros(5, 12),
        hard_limit_excess_leg=torch.zeros(5, 12),
        a_leg=torch.zeros(5, 12),
        prev_a_leg=torch.zeros(5, 12),
        left_sole_z=torch.tensor([0.0, 0.08, 0.10, 0.0, 0.0]),
        right_sole_z=torch.tensor([0.08, 0.08, 0.10, 0.0, 0.10]),
        lfoot_rel_p=torch.tensor([[0.15, 0.10, -0.65], [0.18, 0.10, -0.58], [0.01, 0.10, -0.58], [0.0, 0.10, -0.64], [0.0, 0.10, -0.65]]),
        rfoot_rel_p=torch.tensor([[-0.15, -0.10, -0.65], [-0.14, -0.10, -0.58], [-0.01, -0.10, -0.58], [0.0, -0.10, -0.64], [0.0, -0.10, -0.65]]),
        g_ready=torch.zeros(5),
        active_move=torch.ones(5, dtype=torch.bool),
        min_dist_so_far=torch.full((5,), 2.55),
        arrived_event=torch.zeros(5, dtype=torch.bool),
        fallen=torch.zeros(5, dtype=torch.bool),
        foot_contact=torch.tensor([[True, False], [False, False], [False, False], [True, True], [True, False]]),
        both_air_time=torch.tensor([0.0, 0.08, 0.06, 0.0, 0.0]),
        alt_touch_air=torch.tensor([0.22, 0.0, 0.0, 0.0, 0.22]),
        dual_touchdown=torch.tensor([False, False, False, True, False]),
    )
    assert terms["task_gait"][0].item() > 0.65
    assert terms["task_gait"][1].item() > 0.0   # scissored Olympic running flight earns clean_stride credit (0 hop penalty!)
    assert terms["diag_kangaroo_hop_frac"][1].item() == 0.0
    assert terms["task_gait"][2].item() < -0.10  # in-phase kangaroo hop: crushed!
    assert terms["diag_kangaroo_hop_frac"][2].item() == 1.0
    assert terms["task_gait"][3].item() < -0.60  # double-stance stomp + dual slam: crushed!
    assert terms["task_gait"][4].item() == 0.0
    assert terms["task_height"][0].item() > terms["task_height"][2].item()
    assert tot[0].item() > tot[2].item() + 0.8


def test_2b_m3_oob_letgo_hard_zero_and_unified_loss():
    kw = _base_2b_kwargs(2)
    kw["is_letgo"] = torch.tensor([True, True])
    kw["in_approach_window"] = torch.tensor([True, True])
    kw["approach_step_score"] = torch.tensor([0.0, 0.95])
    kw["legal_contact_new"] = torch.tensor([False, True])
    kw["due_40"] = torch.tensor([False, True])
    kw["letgo_clean_event"] = torch.tensor([True, False])
    kw["letgo_touch_event"] = torch.tensor([False, True])
    tot, grp, terms, *_ = compute_stage2b_minimal_rewards(**kw)
    assert set(terms.keys()) == set(MINIMAL_2B_TERM_NAMES)
    assert grp.shape == (2, 3)
    assert terms["task_approach"][1].item() == 0.0
    assert tot[0].item() == 14.0 and tot[1].item() == -8.0


def test_2b_m3_anti_bunt_anti_kamikaze_single_fault_and_recover_cap():
    kw = _base_2b_kwargs(3)
    kw["due_40"] = torch.tensor([True, True, False])
    kw["pred_net_clear"] = torch.tensor([True, False, True])
    kw["pred_land_in_opp"] = torch.tensor([True, False, True])
    kw["legal_contact_new"] = torch.tensor([True, True, False])
    kw["fallen"] = torch.tensor([False, False, True])
    kw["shot_paid"] = torch.tensor([0.0, 0.0, 20.0])
    tot, _, _, *_ = compute_stage2b_minimal_rewards(**kw)
    assert tot[0].item() > 25.0
    # Full approach (+4.5) + contact bridge (+1.2) + unified point_loss (-8.0) = -2.30 (strictly negative!)
    assert tot[1].item() < -2.0
    assert tot[2].item() <= -35.0

    # Single-pay fault guard
    kw2 = _base_2b_kwargs(1)
    kw2["fault_new"] = torch.tensor([True])
    kw2["shot_fault_paid"] = torch.tensor([True])
    tot2, _, terms2, *_ = compute_stage2b_minimal_rewards(**kw2)
    assert terms2["task_outcome"].item() == 0.0 and tot2.item() == 0.0

    # Recovery cap check
    kw3 = _base_2b_kwargs(1)
    kw3["recover_active"] = torch.tensor([True])
    kw3["min_home_dist"] = torch.tensor([3.5])
    kw3["home_dist"] = torch.tensor([0.25])
    kw3["recover_paid"] = torch.tensor([4.5])
    _, _, terms3, *_ = compute_stage2b_minimal_rewards(**kw3)
    assert abs(terms3["task_recover"].item() - 1.5) < 1e-5  # capped at 6.0 - 4.5 = 1.5!


def test_2b_m3_early_high_smash_beats_wait_drop_low_and_smooth_high_serve():
    # Distance-aware tempo beats waiting for low drop (ZERO low_rescue_bonus cheese!)
    kw = _base_2b_kwargs(2)
    kw["due_40"] = torch.tensor([True, True])
    kw["target_landing_court"] = torch.tensor([[3.5, 0.0], [3.5, 0.0]])
    kw["pred_land_p"] = torch.tensor([[3.5, 0.0, 0.0], [3.5, 0.0, 0.0]])
    kw["hit_x"] = torch.tensor([-2.0, -2.0])
    kw["shot_arc"] = torch.tensor([-0.80, -0.80])
    kw["contact_z_w"] = torch.tensor([1.68, 0.65])
    kw["pred_t_land"] = torch.tensor([0.82, 1.42])  # fast high smash vs slow lifted low drop
    tot, _, _, *_ = compute_stage2b_minimal_rewards(**kw)
    assert tot[0].item() > tot[1].item() + 2.0

    # Serve anti-hack ordering: high_fault(1.35m) < high_fault(1.20m) < legal_height_miss < legal_height_net << legal_in
    kw_s = _base_2b_kwargs(4)
    kw_s["is_serve"] = torch.ones(4, dtype=torch.bool)
    kw_s["in_approach_window"] = torch.tensor([False, False, True, True])  # ball_z > 1.15m masked out!
    kw_s["approach_step_score"] = torch.tensor([0.0, 0.0, 0.80, 1.00])
    kw_s["high_serve_fault_new"] = torch.tensor([True, True, False, False])
    kw_s["fault_new"] = torch.tensor([True, True, False, False])
    kw_s["contact_z_w"] = torch.tensor([1.35, 1.20, 0.0, 0.95])
    kw_s["miss_event"] = torch.tensor([False, False, True, False])
    kw_s["legal_contact_new"] = torch.tensor([False, False, False, True])
    kw_s["due_40"] = torch.tensor([False, False, False, True])
    kw_s["pred_net_clear"] = torch.tensor([False, False, False, False])
    kw_s["pred_land_in_opp"] = torch.tensor([False, False, False, False])
    tot_s, _, _, *_ = compute_stage2b_minimal_rewards(**kw_s)
    assert tot_s[0].item() < tot_s[1].item() < tot_s[2].item() < tot_s[3].item() < 0.0


def test_2b_m4_pure_laplace_backcourt_pull_soft_oob_and_letgo_preserved():
    w = Stage2BMinimalRewardWeights()
    # [0] pinpoint corner (e=0.36m), [1] lazy middle (e=2.2m), [2] 20cm edge OOB, [3] wild 3.5m OOB, [4] clean OOB let-go
    kw = _base_2b_kwargs(5)
    kw["w"] = w
    kw["due_40"] = torch.tensor([True, True, True, True, False])
    kw["pred_land_in_opp"] = torch.tensor([True, True, False, False, True])
    kw["target_landing_court"] = torch.tensor([[5.6, 1.9], [5.6, 1.9], [5.6, 1.9], [5.6, 1.9], [3.5, 0.0]])
    kw["pred_land_p"] = torch.tensor([[5.4, 1.6, 0.0], [3.6, 1.0, 0.0], [5.8, 2.0, 0.0], [2.2, 1.0, 0.0], [0.0, 0.0, 0.0]])
    kw["hit_x"] = torch.full((5,), -3.4)
    kw["pred_t_land"] = torch.tensor([1.45, 1.22, 1.45, 1.20, 1.00])
    kw["shot_arc"] = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.0])
    kw["in_approach_window"] = torch.tensor([False, False, True, True, False])
    kw["approach_step_score"] = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0])
    kw["legal_contact_new"] = torch.tensor([False, False, True, True, False])
    kw["is_letgo"] = torch.tensor([False, False, False, False, True])
    kw["letgo_clean_event"] = torch.tensor([False, False, False, False, True])
    tot, _, _, *_ = compute_stage2b_minimal_rewards(**kw)
    assert tot[0].item() > tot[1].item() + 7.0  # strong deep-corner margin over lazy middle!
    assert tot[2].item() < 0.0                  # even 20cm edge OOB at full iter-0 approach is strictly negative!
    assert tot[2].item() > tot[3].item() + 1.5  # smooth Laplace pullback gradient from wild OOB back toward line!
    assert abs(tot[4].item() - 14.0) < 1e-5     # clean OOB let-go stays full +14.0!
