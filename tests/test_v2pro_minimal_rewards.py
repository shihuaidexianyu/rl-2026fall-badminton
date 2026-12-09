"""Unit tests for 4-pillar verified minimal 6-term V2-Pro Stage 2A & Stage 2B/2C rewards."""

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
        "pred_net_z_out": torch.full((n,), 2.15),
        "pred_net_clear": torch.ones(n, dtype=torch.bool),
        "pred_land_in_opp": torch.ones(n, dtype=torch.bool),
        "pred_t_land": torch.full((n,), 0.78),
        "ball_vel_out_x": torch.full((n,), 16.0),
        "ball_vel_out_z": torch.full((n,), 4.0),
        "target_landing_court": torch.tensor([[4.2, 0.5]] * n),
        "shot_arc": torch.full((n,), 0.10),
        "chase_dist": torch.full((n,), 1.5),
        "min_chase_dist": torch.full((n,), 1.5),
        "chase_active": torch.zeros(n, dtype=torch.bool),
        "home_dist": torch.full((n,), 1.5),
        "min_home_dist": torch.full((n,), 1.5),
        "recover_active": torch.zeros(n, dtype=torch.bool),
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
    # Env 0: fast aligned sprint; Env 1: 90-deg crab walk; Env 2: overshooting at d=0.04; Env 3: frozen statue at d=3m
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
    # Aligned sprint dominates crab-walk (>3x speed credit) and statue (>5x total)
    assert terms["task_speed"][0] > 3.0 * terms["task_speed"][1]
    assert terms["task_speed"][2].item() == 0.0  # Braking envelope clamps to 0 at d=0.04m!
    assert tot[0] > 5.0 * tot[3]


def test_2b_minimal_oob_letgo_hard_zero_and_clean_bonus():
    kw = _base_2b_kwargs(2)
    # Env 0: clean OOB let-go; Env 1: tries to smash OOB let-go ball (even if it lands in opponent court!)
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
    # All approach & strike rewards MUST be strictly 0 on OOB let-go!
    assert terms["task_approach"][1].item() == 0.0
    assert terms["task_strike"][1].item() == 0.0
    assert tot[0].item() > 10.0 and tot[1].item() < -5.0


def test_2b_minimal_anti_bunt_anti_kamikaze_and_single_fault_pay():
    kw = _base_2b_kwargs(3)
    # Env 0: legal upright return; Env 1: into-net / own-court bunt; Env 2: kamikaze dive-hit falling with shot_paid=20
    kw["due_40"] = torch.tensor([True, True, False])
    kw["pred_net_clear"] = torch.tensor([True, False, True])
    kw["pred_land_in_opp"] = torch.tensor([True, False, True])
    kw["legal_contact_new"] = torch.tensor([True, True, False])
    kw["fallen"] = torch.tensor([False, False, True])
    kw["shot_paid"] = torch.tensor([0.0, 0.0, 20.0])
    tot, _, terms, *_ = compute_stage2b_minimal_rewards(**kw)
    assert tot[0].item() > 20.0
    # Full approach (+2.2) + sweet contact (+1.2) + hit_fault (-7.0) = -3.60 (strictly negative -> zero bunt profit!)
    assert tot[1].item() < -3.0
    assert tot[2].item() <= -35.0  # Fall (-18) + 100% clawback (-20) = -38!

    # Single-pay fault guard: subsequent physical fault_new MUST NOT double-penalize!
    kw2 = _base_2b_kwargs(1)
    kw2["fault_new"] = torch.tensor([True])
    kw2["shot_fault_paid"] = torch.tensor([True])
    tot2, _, terms2, *_ = compute_stage2b_minimal_rewards(**kw2)
    assert terms2["task_rules"].item() == 0.0 and tot2.item() == 0.0


def test_2b_minimal_high_serve_smooth_gradient():
    kw = _base_2b_kwargs(2)
    # Env 0: slightly high serve (1.20m) vs Env 1: full miss
    kw["is_serve"] = torch.tensor([True, True])
    kw["high_serve_fault_new"] = torch.tensor([True, False])
    kw["fault_new"] = torch.tensor([True, False])
    kw["contact_z_w"] = torch.tensor([1.20, 0.0])
    kw["miss_event"] = torch.tensor([False, True])
    tot, _, _, *_ = compute_stage2b_minimal_rewards(**kw)
    assert tot[0].item() < 0.0
    assert tot[0].item() > tot[1].item()  # Smooth serve-lowering gradient gentler than miss!
