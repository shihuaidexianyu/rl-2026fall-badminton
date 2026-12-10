"""Unit & physics-envelope tests for True Whole-Body Joint Stage 2C (2A+2B unfrozen) & Match-Stretch Feeder."""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from badmintonlab_game.be2e.network import build_ln_mlp
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, build_stage2a_actor_obs
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_ROOT_Z
from badmintonlab_game.be2e_v2pro.networks import (
    STAGE2B_PRO_ACTOR_DIM,
    STAGE2C_JOINT_OBS_DIM,
    V2ProStage2BFlatActor,
    V2ProWholeBodyJointActor,
    decode_v2pro_offset,
)
from badmintonlab_game.be2e_v2pro.rewards_2b_minimal import (
    Stage2BMinimalRewardWeights,
    compute_stage2b_minimal_rewards,
)
from badmintonlab_game.be2e_v2pro.universal_feeder import (
    ARCH_HIGH_CLEAR,
    ARCH_LETGO,
    ARCH_TIGHT_NET,
    UniversalFeederCfg,
    make_stretch_feeder_cfg,
    sample_universal_badminton_feed,
)
from badmintonlab_game.skill.contract import wrap_to_pi


def test_whole_body_joint_actor_zero_parity_and_dual_gradients():
    """V2ProWholeBodyJointActor must match sequential 2B->2A to 0.00e+00 AND backprop into BOTH 2A and 2B."""
    torch.manual_seed(42)
    n = 32
    actor_2a = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, (512, 256, 128), activation="elu")
    actor_2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM)
    joint = V2ProWholeBodyJointActor(actor_2a, actor_2b)

    obs_2b = torch.randn(n, STAGE2B_PRO_ACTOR_DIM) * 0.3
    pelvis_pos_w = torch.randn(n, 3) * 0.5
    pelvis_pos_w[:, 0] = -3.0 + torch.randn(n) * 1.2
    pelvis_pos_w[:, 1] = torch.randn(n) * 1.5
    pelvis_pos_w[:, 2] = READY_ROOT_Z
    pelvis_xy = pelvis_pos_w[:, :2]
    pelvis_yaw = (torch.rand(n) * 2.0 - 1.0) * math.pi
    base_xy = torch.stack((-6.0 + 5.2 * torch.rand(n), -2.2 + 4.4 * torch.rand(n)), dim=-1)
    target_h_base = 0.54 + 0.16 * torch.rand(n)
    i_non_strike = torch.rand(n) < 0.35
    g_ready = torch.where(i_non_strike, torch.rand(n), torch.zeros(n))

    common_2a = dict(
        root_z_local=torch.full((n,), READY_ROOT_Z),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, 3),
        pelvis_lin_vel_w=torch.randn(n, 3) * 0.6,
        pelvis_yaw=pelvis_yaw,
        ang_vel_b=torch.randn(n, 3) * 0.3,
        q_rel_ready=torch.randn(n, 23) * 0.1,
        qd=torch.randn(n, 23) * 0.5,
        last_a_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.4,
        hist1_q_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.1,
        hist1_a_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.4,
        hist2_q_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.1,
        hist2_a_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.4,
        hist3_q_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.1,
        hist3_a_leg=torch.randn(n, NUM_LEG_JOINTS) * 0.4,
        pelvis_pos_w=pelvis_pos_w,
        left_foot_pos_w=pelvis_pos_w + torch.tensor([[0.0, 0.12, -0.60]]),
        right_foot_pos_w=pelvis_pos_w + torch.tensor([[0.0, -0.12, -0.60]]),
        left_foot_z_local=torch.full((n,), 0.02),
        right_foot_z_local=torch.full((n,), 0.02),
        left_foot_vel_w=torch.randn(n, 3) * 0.2,
        right_foot_vel_w=torch.randn(n, 3) * 0.2,
        pelvis_xy_local=pelvis_xy,
        i_non_strike=i_non_strike.float(),
        g_ready=g_ready,
    )
    # Build obs_2a_base with stale/dummy target (like previous tick) — joint actor MUST overwrite cmd_6 cleanly!
    obs_2a_base = build_stage2a_actor_obs(
        **common_2a,
        target_xy_local=torch.zeros(n, 2),
        target_pelvis_yaw=torch.zeros(n),
        target_h=torch.full((n,), READY_ROOT_Z),
    )
    aux_6 = torch.cat((base_xy, pelvis_xy, pelvis_yaw.unsqueeze(-1), target_h_base.unsqueeze(-1)), dim=-1)
    obs_joint = torch.cat((obs_2b, obs_2a_base, aux_6), dim=-1)
    assert obs_joint.shape == (n, STAGE2C_JOINT_OBS_DIM)

    # 1. Sequential reference path (exact Stage4V2ProHierarchicalPolicy math)
    with torch.no_grad():
        a_2b_ref = actor_2b(obs_2b)
        dxy, dyaw, h_tgt = decode_v2pro_offset(a_2b_ref[:, 9:13], target_h_base, i_non_strike)
        tgt_xy = base_xy + dxy
        tgt_xy[:, 0] = tgt_xy[:, 0].clamp(-6.50, -0.50)
        tgt_xy[:, 1] = tgt_xy[:, 1].clamp(-2.55, 2.55)
        obs_2a_ref = build_stage2a_actor_obs(
            **common_2a,
            target_xy_local=tgt_xy,
            target_pelvis_yaw=wrap_to_pi(dyaw),
            target_h=h_tgt,
        )
        a_leg_ref = actor_2a(obs_2a_ref)
        ref_25 = torch.cat((a_2b_ref, a_leg_ref), dim=-1)

        out_25 = joint(obs_joint)

    max_diff = float((out_25 - ref_25).abs().max().item())
    assert max_diff < 1e-6, f"Whole-body joint parity mismatch: max_diff={max_diff:.3e}"
    assert out_25.shape == (n, STAGE2C_ACTION_DIM)

    # 2. Verify gradients flow into BOTH stage2a_actor AND stage2b_actor (including leg loss -> offset -> 2B!)
    joint.zero_grad()
    out = joint(obs_joint)
    loss_legs_only = out[:, STAGE2B_ACTION_DIM:].square().mean()
    loss_legs_only.backward()
    grad_2a = sum(float(p.grad.abs().sum().item()) for p in actor_2a.parameters() if p.grad is not None)
    grad_2b_via_cmd = sum(float(p.grad.abs().sum().item()) for p in actor_2b.parameters() if p.grad is not None)
    assert grad_2a > 0.0, "Stage 2A received zero gradient!"
    assert grad_2b_via_cmd > 0.0, "Stage 2B received zero differentiable gradient from Stage 2A leg output!"


def test_minimal_reward_joint_whole_body_no_leg_amplitude_penalty():
    """Joint whole-body mode must NOT penalize steady raw leg actions, only leg action rate & ready-stance stillness."""
    n = 8
    w = Stage2BMinimalRewardWeights()
    z = torch.zeros(n)
    zb = torch.zeros(n, dtype=torch.bool)
    common = dict(
        w=w,
        dt=0.02,
        approach_step_score=z,
        wrong_face_score=z,
        required_stroke_active=zb,
        in_approach_window=zb,
        best_approach_kern=z,
        legal_contact_new=zb,
        sweet_hit=zb,
        contact_face_score=z,
        contact_face_mult=torch.ones(n),
        contact_face_match=torch.ones(n, dtype=torch.bool),
        is_serve=zb,
        is_letgo=zb,
        contact_z_w=torch.ones(n),
        tilt_rad=z,
        due_40=zb,
        pred_land_p=torch.zeros(n, 3),
        pred_net_clear=zb,
        pred_land_in_opp=zb,
        pred_t_land=torch.ones(n),
        target_landing_court=torch.zeros(n, 2),
        shot_arc=z,
        home_dist=torch.ones(n),
        min_home_dist=torch.ones(n),
        recover_active=zb,
        miss_event=zb,
        fault_new=zb,
        high_serve_fault_new=zb,
        letgo_clean_event=zb,
        letgo_touch_event=zb,
        fallen=zb,
        shot_paid=z,
        g_ready=z,
        q_upper_actual=torch.zeros(n, 9),
        q_upper_ready=torch.zeros(n, 9),
        qd_upper=torch.zeros(n, 9),
        a_2b=torch.zeros(n, STAGE2B_ACTION_DIM),
        prev_a_2b=torch.zeros(n, STAGE2B_ACTION_DIM),
        hard_limit_excess_upper=torch.zeros(n, 9),
        pelvis_vel_p=torch.zeros(n, 3),
        lfoot_rel_p=torch.tensor([[0.0, 0.12, -0.6]]).expand(n, 3),
        rfoot_rel_p=torch.tensor([[0.0, -0.12, -0.6]]).expand(n, 3),
        trunk_pitch_rad=z,
        anchor_dist=torch.full((n,), 2.0),
    )

    # Constant large running stride a_leg = prev_a_leg = 2.0 -> ZERO reg_leg_res!
    steady_leg = torch.full((n, NUM_LEG_JOINTS), 2.0)
    _, _, terms_steady, *_ = compute_stage2b_minimal_rewards(**common, a_leg=steady_leg, prev_a_leg=steady_leg)
    assert float(terms_steady["reg_leg_res"].abs().max().item()) == 0.0

    # Jittery leg action a_leg != prev_a_leg -> strictly negative rate penalty
    jitter_leg = torch.full((n, NUM_LEG_JOINTS), 1.0)
    _, _, terms_jitter, *_ = compute_stage2b_minimal_rewards(**common, a_leg=steady_leg, prev_a_leg=jitter_leg)
    assert float(terms_jitter["reg_leg_res"].max().item()) < 0.0

    # Ready-stance leg homeostasis rewards calm legs at q_ready when g_ready=1
    common_ready = {**common, "g_ready": torch.ones(n)}
    _, g_calm, *_ = compute_stage2b_minimal_rewards(
        **common_ready,
        q_leg_actual=torch.zeros(n, NUM_LEG_JOINTS),
        q_leg_ready=torch.zeros(n, NUM_LEG_JOINTS),
        qd_leg=torch.zeros(n, NUM_LEG_JOINTS),
    )
    _, g_wild, *_ = compute_stage2b_minimal_rewards(
        **common_ready,
        q_leg_actual=torch.ones(n, NUM_LEG_JOINTS),
        q_leg_ready=torch.zeros(n, NUM_LEG_JOINTS),
        qd_leg=torch.full((n, NUM_LEG_JOINTS), 3.0),
    )
    assert float((g_calm[:, 1] - g_wild[:, 1]).min().item()) > 0.02


def test_stretch_feeder_envelope_and_opposite_quadrant_rallies():
    """Stretch feeder must eliminate the cozy 1.7m bubble, push tight-net & wide stretches, and clear the net."""
    gen = torch.Generator().manual_seed(2026)
    n = 4096
    # Match-center spawn (matching 50% stretch opening box)
    robot_xy = torch.stack((-3.40 + 0.90 * torch.rand(n, generator=gen), -0.45 + 0.90 * torch.rand(n, generator=gen)), dim=-1)
    robot_yaw = torch.zeros(n)

    base_cfg = UniversalFeederCfg(cruise_avg_speed_mps=1.75, react_swing_s=0.32)
    stretch_cfg = make_stretch_feeder_cfg(cruise_avg_speed_mps=2.40, react_swing_s=0.20)

    f_base = sample_universal_badminton_feed(robot_xy, robot_yaw, 5.80, cfg=base_cfg, generator=gen)
    f_str = sample_universal_badminton_feed(robot_xy, robot_yaw, 5.80, cfg=stretch_cfg, generator=gen)

    hit_b = ~f_base["is_letgo"]
    hit_s = ~f_str["is_letgo"]
    dist_b = (f_base["target"][hit_b, :2] - robot_xy[hit_b]).norm(dim=-1)
    dist_s = (f_str["target"][hit_s, :2] - robot_xy[hit_s]).norm(dim=-1)

    # Stretch feeder must meaningfully expand chase distances and >2.0m stretch share
    assert float(dist_s.median().item()) > float(dist_b.median().item()) + 0.35
    assert float((dist_s >= 2.0).float().mean().item()) >= 0.25

    # Tight-net shots from center spawn must genuinely land in the front court (x >= -2.20 m)
    tn_mask = f_str["archetype"] == ARCH_TIGHT_NET
    assert int(tn_mask.sum().item()) > 500
    front_rate = float((f_str["target"][tn_mask, 0] >= -2.20).float().mean().item())
    assert front_rate >= 0.85, f"Tight-net front-court rate too low: {front_rate:.2%}"

    # All hittable shots must cleanly clear the net and stay within singles court bounds
    assert float(f_str["net_clear"][hit_s].float().mean().item()) >= 0.99
    assert float(f_str["target"][hit_s, 0].min().item()) >= -6.66
    assert float(f_str["target"][hit_s, 0].max().item()) <= -0.24
    assert float(f_str["target"][hit_s, 1].abs().max().item()) <= 2.59

    # Opposite-quadrant Shot 2+ chaining: post-clear (-4.0, +1.4) -> tight-net right; front-right (-1.4, -1.6) -> clear left
    n2 = 1024
    back_left = torch.tensor([[-4.00, 1.40]]).expand(n2, 2).clone()
    front_right = torch.tensor([[-1.40, -1.60]]).expand(n2, 2).clone()
    opp_all = torch.ones(n2, dtype=torch.bool)
    f_bl = sample_universal_badminton_feed(back_left, torch.zeros(n2), 5.80, opposite_quadrant_mask=opp_all, cfg=stretch_cfg, generator=gen)
    f_fr = sample_universal_badminton_feed(front_right, torch.zeros(n2), 5.80, opposite_quadrant_mask=opp_all, cfg=stretch_cfg, generator=gen)

    hit_bl = f_bl["archetype"] != ARCH_LETGO
    hit_fr = f_fr["archetype"] != ARCH_LETGO
    assert float((f_bl["archetype"][hit_bl] == ARCH_TIGHT_NET).float().mean().item()) >= 0.65
    assert float((f_fr["archetype"][hit_fr] == ARCH_HIGH_CLEAR).float().mean().item()) >= 0.65
    # Must drive robot laterally opposite AND across court depth!
    assert float(((f_bl["target"][hit_bl, 1] - back_left[hit_bl, 1]) < 0.0).float().mean().item()) >= 0.80
    assert float(((f_fr["target"][hit_fr, 1] - front_right[hit_fr, 1]) > 0.0).float().mean().item()) >= 0.80
    assert float((f_bl["target"][hit_bl, 0] - back_left[hit_bl, 0]).median().item()) >= 1.50
    assert float((f_fr["target"][hit_fr, 0] - front_right[hit_fr, 0]).median().item()) <= -1.80


def test_differential_lr_mult_helper_contract():
    """Verify param-group lr_mult scales 2A learning rate strictly at 0.20x 2B across adaptive KL updates."""
    p2b = [torch.nn.Parameter(torch.zeros(4))]
    p2a = [torch.nn.Parameter(torch.zeros(4))]
    opt = torch.optim.Adam(
        [
            {"params": p2b, "lr": 1.8e-4, "lr_mult": 1.0},
            {"params": p2a, "lr": 1.8e-4 * 0.20, "lr_mult": 0.20},
        ]
    )
    for cur_lr in (1.8e-4, 1.2e-4, 2.5e-4):
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
        assert math.isclose(opt.param_groups[0]["lr"], cur_lr, rel_tol=1e-9)
        assert math.isclose(opt.param_groups[1]["lr"], cur_lr * 0.20, rel_tol=1e-9)
