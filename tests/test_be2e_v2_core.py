"""Simulator-free unit tests for the ``be2e_v2`` Phase 1 foundation."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from badmintonlab_game.be2e_v2 import (
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    MODE_EXPLOSIVE_SWING,
    MODE_READY,
    NUM_HEAD_JOINTS,
    NUM_LEG_JOINTS,
    NUM_UPPER_JOINTS,
    READY_PITCH_RAD,
    STAGE2A_ACTOR_DIM,
    STAGE2A_ACTOR_SLICES,
    STAGE2A_CRITIC_DIM,
    UPPER_JOINT_INDICES,
    LegHistoryBuffer,
    MultiCriticActorCritic,
    MultiCriticPPO,
    MultiCriticRolloutStorage,
    RewardStatsTracker,
    Stage2ARewardWeights,
    UpperDisturbanceGenerator,
    V2ActionContract,
    build_stage2a_actor_obs,
    build_stage2a_critic_obs,
    compute_ready_gate,
    compute_stage2a_rewards,
    per_leg_std_bounds,
    predict_multi_height_intercepts,
    solve_shuttle_decision,
)
from badmintonlab_game.be2e_v2.multi_critic_ppo import MultiCriticTransition, stage2a_actor_reference_weight
from badmintonlab_game.be2e_v2.rewards_2a import (
    anticipated_brake_quality,
    brake_completion_quality,
    braking_pitch_excess,
    braking_support_impulse_excess,
    smooth_braking_reference,
)
from badmintonlab_game.skill.contract import NUM_JOINTS, wrap_to_pi
from tensordict import TensorDict


def test_ready_anchor_partition_head_lock_and_official_roundtrip():
    assert sorted(HEAD_JOINT_INDICES + UPPER_JOINT_INDICES + LEG_JOINT_INDICES) == list(range(NUM_JOINTS))
    contract = V2ActionContract()
    assert contract.head_idx.numel() == NUM_HEAD_JOINTS == 2
    assert contract.upper_idx.numel() == NUM_UPPER_JOINTS == 9
    assert contract.leg_idx.numel() == NUM_LEG_JOINTS == 12
    assert torch.all(contract.q_anchor[contract.head_idx] == 0.0)

    a_leg = torch.randn(8, NUM_LEG_JOINTS) * 0.8
    a_upper = torch.randn(8, NUM_UPPER_JOINTS) * 0.8
    q_leg = contract.leg_action_to_target(a_leg)
    q_upper = contract.upper_action_to_target(a_upper)
    full = contract.compose_full_targets(q_leg, q_upper)
    assert full.shape == (8, NUM_JOINTS)
    assert torch.all(full[:, contract.head_idx] == 0.0)

    a_eval = contract.to_official_action(full)
    recon = contract.from_official_action(a_eval)
    torch.testing.assert_close(recon, full, atol=1e-6, rtol=1e-6)

    # Zero-action leg output lands directly on calibrated q_anchor (Head strictly 0)
    full_zero = contract.compose_full_targets(contract.leg_action_to_target(torch.zeros(4, NUM_LEG_JOINTS)))
    torch.testing.assert_close(full_zero, contract.q_anchor.unsqueeze(0).expand(4, -1), atol=1e-6, rtol=1e-6)


def test_overshoot_headroom_and_actual_only_hard_limit_excess():
    contract = V2ActionContract(target_overshoot_scale=2.2)
    # Pushing |a_leg| = 1.5 achieves huge PD error without clipping against soft/hard target limits
    q_leg_push = contract.leg_action_to_target(torch.full((2, NUM_LEG_JOINTS), 1.4))
    assert float((q_leg_push - contract.q_anchor[contract.leg_idx]).abs().max()) > 1.2

    # hard_limit_excess is strictly 0 at q_ready and only rises near physical hard limits
    exc_ready = contract.hard_limit_excess(contract.q_ready.unsqueeze(0), margin_frac=0.04)
    assert torch.all(exc_ready == 0.0)

    q_near = contract.hard_upper.unsqueeze(0).clone()
    exc_hi = contract.hard_limit_excess(q_near, margin_frac=0.04)
    torch.testing.assert_close(exc_hi, torch.ones_like(exc_hi), atol=1e-5, rtol=1e-5)

    for profile in ("default", "polish", "unleash"):
        init_s, min_s, max_s = per_leg_std_bounds(profile)
        assert len(init_s) == len(min_s) == len(max_s) == NUM_LEG_JOINTS


def test_ballistic_solver_decisions_and_margins():
    pos = torch.tensor(
        [
            [-2.55, 0.0, 2.00],  # 0: opening serve drop
            [1.00, 0.0, 1.90],   # 1: clean incoming landing inbounds
            [1.00, 0.0, 1.90],   # 2: fast flat drive sailing out past baseline (-6.98 m)
            [1.00, 2.40, 1.90],  # 3: sideline out
            [0.80, 0.0, 1.20],   # 4: into net (low & gentle)
            [-2.00, 0.0, 1.10],  # 5: outgoing after our strike
            [1.00, 0.0, 1.90],   # 6: clean incoming but just_struck=True
        ],
        dtype=torch.float32,
    )
    vel = torch.tensor(
        [
            [0.0, 0.0, -0.4],
            [-8.5, 0.0, 2.0],
            [-35.0, 0.0, 5.0],
            [-8.5, 2.2, 2.0],
            [-6.0, 0.0, 1.5],
            [10.0, 0.0, 3.0],
            [-8.5, 0.0, 2.0],
        ],
        dtype=torch.float32,
    )
    just_struck = torch.tensor([False, False, False, False, False, False, True])
    res = solve_shuttle_decision(pos, vel, just_struck=just_struck, out_margin_m=0.025, net_margin_m=0.015)

    assert bool(res["is_serve"][0]) and bool(res["should_hit"][0])
    assert bool(res["should_hit"][1]) and not bool(res["is_serve"][1])
    assert bool(res["will_out_fault"][2]) and not bool(res["should_hit"][2])
    assert bool(res["will_out_fault"][3]) and not bool(res["should_hit"][3])
    assert bool(res["will_net_fault"][4]) and not bool(res["should_hit"][4])
    assert not bool(res["should_hit"][5]) and not bool(res["incoming"][5])
    assert not bool(res["should_hit"][6])
    assert res["edge_signed_dist"].shape == (7, 4)
    assert bool((res["edge_signed_dist"][1] > 0.0).all())

    # Conservative 2.5 cm margin: borderline -6.71 m (within 2.5 cm past -6.70) still triggers hit
    border = solve_shuttle_decision(
        torch.tensor([[1.0, 0.0, 1.90]]),
        torch.tensor([[-17.5, 0.0, 4.92]]),
        out_margin_m=0.025,
    )
    if -6.724 <= float(border["land_xy"][0, 0]) <= -6.70:
        assert bool(border["should_hit"][0])

    # Multi-height intercept wrapper includes 1.65 m
    mh = predict_multi_height_intercepts(pos[1:2], vel[1:2], heights=(0.75, 1.05, 1.40, 1.65))
    assert set(mh.keys()) == {0.75, 1.05, 1.40, 1.65}
    assert mh[1.65]["p_imp"].shape == (1, 3)


def test_obs_v2_dims_pelvis_invariance_and_ready_gate():
    n = 4
    pelvis_yaw = torch.tensor([0.3, -0.7, 1.2, -1.8])
    hist = LegHistoryBuffer(n, "cpu")
    init_q = torch.ones(n, NUM_LEG_JOINTS) * 0.05
    hist.reset(torch.arange(n), init_q)
    torch.testing.assert_close(hist.q[0], init_q)
    hist.push(init_q * 2.0, torch.ones(n, NUM_LEG_JOINTS) * 0.25)
    torch.testing.assert_close(hist.q[0], init_q * 2.0)
    torch.testing.assert_close(hist.q[1], init_q)

    # Rotate world pelvis velocity & foot vectors along pelvis_yaw; cmd_pos_p must be invariant to trunk yaw!
    target_world_delta = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-0.5, 0.5], [0.2, -0.8]])
    pelvis_xy = torch.zeros(n, 2)
    target_xy = target_world_delta
    pelvis_pos_w = torch.zeros(n, 3)
    foot_l = torch.stack((0.0 * pelvis_yaw, 0.12 * torch.ones(n), torch.full((n,), 0.05)), dim=-1)
    foot_r = torch.stack((0.0 * pelvis_yaw, -0.12 * torch.ones(n), torch.full((n,), 0.05)), dim=-1)
    vel_w = torch.zeros(n, 3)

    g = compute_ready_gate(
        torch.tensor([1.0, 1.0, 0.0, 1.0]),
        torch.tensor([0.0, 0.25, 0.0, 1.0]),
        torch.tensor([0.0, 0.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(g[0], torch.tensor(1.0))
    torch.testing.assert_close(g[1], torch.tensor(math.exp(-1.0)), atol=1e-5, rtol=1e-5)
    assert float(g[2]) == 0.0
    assert float(g[3]) < 1e-6

    g_spd = compute_ready_gate(
        torch.ones(2),
        torch.zeros(2),
        torch.zeros(2),
        speed=torch.tensor([0.0, 1.5]),
    )
    torch.testing.assert_close(g_spd[0], torch.tensor(1.0))
    assert float(g_spd[1]) < 0.01

    actor_obs = build_stage2a_actor_obs(
        root_z_local=torch.full((n,), 0.654816),
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        pelvis_lin_vel_w=vel_w,
        pelvis_yaw=pelvis_yaw,
        ang_vel_b=vel_w,
        q_rel_ready=torch.zeros(n, NUM_JOINTS),
        qd=torch.zeros(n, NUM_JOINTS),
        last_a_leg=torch.zeros(n, NUM_LEG_JOINTS),
        hist1_q_leg=hist.q[0],
        hist1_a_leg=hist.a[0],
        hist2_q_leg=hist.q[1],
        hist2_a_leg=hist.a[1],
        hist3_q_leg=hist.q[2],
        hist3_a_leg=hist.a[2],
        pelvis_pos_w=pelvis_pos_w,
        left_foot_pos_w=foot_l,
        right_foot_pos_w=foot_r,
        left_foot_z_local=torch.zeros(n),
        right_foot_z_local=torch.zeros(n),
        left_foot_vel_w=vel_w,
        right_foot_vel_w=vel_w,
        target_xy_local=target_xy,
        pelvis_xy_local=pelvis_xy,
        target_pelvis_yaw=pelvis_yaw,
        target_h=torch.full((n,), 0.654816),
        i_non_strike=torch.ones(n),
        g_ready=g,
    )
    assert actor_obs.shape == (n, STAGE2A_ACTOR_DIM)
    # target_pelvis_yaw == pelvis_yaw -> cos=1, sin=0 regardless of pelvis_yaw
    yaw_sc = actor_obs[:, STAGE2A_ACTOR_SLICES["cmd_yaw_sc"]]
    torch.testing.assert_close(yaw_sc, torch.tensor([[1.0, 0.0]] * n), atol=1e-5, rtol=1e-5)

    critic_obs = build_stage2a_critic_obs(
        actor_obs=actor_obs,
        foot_contact=torch.ones(n, 2),
        foot_force_bw=torch.full((n, 2), 0.5),
        foot_slip_speed=torch.zeros(n, 2),
        actuator_delays_norm=torch.full((n, 5), 0.5),
        upper_cmd_delta=torch.zeros(n, NUM_UPPER_JOINTS),
        disturb_state=torch.zeros(n, 4),
    )
    assert critic_obs.shape == (n, STAGE2A_CRITIC_DIM)


def test_trunk_pitch_roll_recovery_from_projected_gravity():
    # Verify exact Euler R_y(pitch) @ R_x(roll) projection of world (0,0,-1) -> (sin(p), -cos(p)sin(r), -cos(p)cos(r))
    pitch = torch.tensor([READY_PITCH_RAD, -0.25, 0.30])
    roll = torch.tensor([0.0, 0.15, -0.20])
    gx = torch.sin(pitch)
    gy = -torch.cos(pitch) * torch.sin(roll)
    gz = -torch.cos(pitch) * torch.cos(roll)
    rec_pitch = torch.atan2(gx, torch.hypot(gy, gz).clamp_min(1e-6))
    rec_roll = torch.atan2(-gy, (-gz).clamp_min(1e-6))
    torch.testing.assert_close(rec_pitch, pitch, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(rec_roll, roll, atol=1e-6, rtol=1e-6)


def test_multi_critic_ppo_zero_var_safety_and_update():
    n, steps, k = 16, 6, 3
    obs = TensorDict(
        {"policy": torch.randn(n, STAGE2A_ACTOR_DIM), "critic": torch.randn(n, STAGE2A_CRITIC_DIM)},
        batch_size=[n],
    )
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = MultiCriticActorCritic(
        obs=obs,
        obs_groups=obs_groups,
        num_actions=NUM_LEG_JOINTS,
        actor_hidden_dims=(64, 64),
        critic_hidden_dims=(64, 64),
        num_critics=k,
    )
    assert not hasattr(policy, "critic")
    assert policy.evaluate(obs).shape == (n, k)

    # Zero-variance head in storage must stay finite and output 0 advantage for that head
    storage = MultiCriticRolloutStorage("rl", n, steps, obs, [NUM_LEG_JOINTS], num_critics=k, device="cpu")
    for t in range(steps):
        tr = MultiCriticTransition()
        tr.observations = obs
        tr.actions = torch.zeros(n, NUM_LEG_JOINTS)
        tr.rewards = torch.zeros(n)
        # Head 0 varies with env, Head 2 is strictly constant 0
        rg = torch.zeros(n, k)
        rg[:, 0] = torch.linspace(-1.0, 1.0, n)
        rg[:, 1] = 0.25 * torch.sin(torch.arange(n, dtype=torch.float32) + t)
        tr.rewards_multi = rg
        tr.dones = torch.zeros(n)
        tr.values = torch.zeros(n, k)
        tr.actions_log_prob = torch.zeros(n)
        tr.action_mean = torch.zeros(n, NUM_LEG_JOINTS)
        tr.action_sigma = torch.ones(n, NUM_LEG_JOINTS) * 0.3
        storage.add_transitions(tr)
    evs = storage.compute_returns_multi(
        torch.zeros(n, k), torch.tensor([0.99, 0.98, 0.98]), 0.95, torch.tensor([1.0, 0.45, 0.20])
    )
    assert len(evs) == k
    assert torch.isfinite(storage.advantages).all()
    assert torch.all(storage.per_head_advantages[..., 2] == 0.0)

    # End-to-end MultiCriticPPO rollout + update + optimizer state dict roundtrip
    alg = MultiCriticPPO(policy, num_learning_epochs=2, num_mini_batches=2, device="cpu")
    reference = deepcopy(policy.actor)
    alg.set_actor_reference(reference, coefficient=20.0)
    alg.init_storage("rl", n, steps, obs, [NUM_LEG_JOINTS])
    for t in range(steps):
        act = alg.act(obs)
        assert act.shape == (n, NUM_LEG_JOINTS)
        rg = torch.randn(n, k) * torch.tensor([1.0, 0.2, 0.01])
        time_outs = torch.zeros(n, dtype=torch.bool)
        extras = {"reward_groups": rg, "time_outs": time_outs}
        if t == steps - 1:
            time_outs[0] = True
            extras["terminal_obs"] = {"policy": obs["policy"].clone(), "critic": obs["critic"].clone()}
        alg.process_env_step(obs, rg.sum(dim=-1), time_outs.long(), extras)
    alg.compute_returns(obs)
    losses = alg.update()
    assert set(("value_function", "value_task", "value_attractor", "value_reg", "critic_ev", "surrogate")).issubset(losses)
    assert all(math.isfinite(float(v)) for v in losses.values())
    assert losses["actor_reference"] > 0.0
    assert all(param.grad is None and not param.requires_grad for param in reference.parameters())

    sd = alg.optimizer.state_dict()
    alg.optimizer.load_state_dict(sd)


def test_brake_quality_favors_a_smooth_approach_at_stopping_distance():
    distance = torch.tensor([0.90, 0.90, 2.00, 0.30, 0.30])
    closing_speed = torch.tensor([2.4, 2.4, 2.4, 0.0, -2.4])
    pitch_change = torch.tensor([0.10, 0.90, 0.10, 0.10, 0.10])
    quality = anticipated_brake_quality(distance, closing_speed, pitch_change, deceleration=5.0)

    assert quality[0] > quality[1] > 0.0
    torch.testing.assert_close(quality[2:], torch.zeros(3))


def test_brake_excess_and_actor_reference_protect_start_and_stance():
    actor_obs = torch.zeros(5, STAGE2A_ACTOR_DIM)
    actor_obs[:, STAGE2A_ACTOR_SLICES["cmd_dist"]] = torch.tensor([[0.30], [0.30], [1.20], [0.025], [0.30]])
    velocity_start = STAGE2A_ACTOR_SLICES["pelvis_lin_vel_p"].start
    actor_obs[1:, velocity_start] = 1.0 / 3.0
    actor_obs[-1, STAGE2A_ACTOR_SLICES["cmd_h"]] = 0.3
    torch.testing.assert_close(stage2a_actor_reference_weight(actor_obs), torch.tensor([1.0, 0.1, 1.0, 1.0, 1.0]))
    torch.testing.assert_close(
        braking_pitch_excess(torch.tensor([0.1, 0.25, 0.75, 3.0])), torch.tensor([0.0, 0.0, 0.25, 4.0])
    )


def test_brake_support_impulse_excess_preserves_normal_weight_bearing():
    reference_impulse = 5.60
    impulses = reference_impulse * torch.tensor([0.0, 1.0, 1.5, 2.0, 2.5, 4.0])
    cost = braking_support_impulse_excess(impulses, reference_impulse, limit_bw=1.5)
    torch.testing.assert_close(cost, torch.tensor([0.0, 0.0, 0.0, 0.25, 1.0, 4.0]))
    linear_cost = braking_support_impulse_excess(impulses, reference_impulse, limit_bw=1.5, linear_tail=True)
    torch.testing.assert_close(linear_cost, cost)
    extreme = reference_impulse * torch.tensor([4.0, 5.0])
    torch.testing.assert_close(
        braking_support_impulse_excess(extreme, reference_impulse, limit_bw=1.5, linear_tail=True),
        torch.tensor([4.0, 6.0]),
    )


def test_smooth_braking_speed_and_deceleration_share_continuous_envelope():
    cap, peak, dead_zone = 3.5, 6.5, 0.02
    length = 0.75 * cap**2 / peak
    distance = dead_zone + length * torch.linspace(-0.1, 1.1, 121, dtype=torch.float64)
    speed_cap = torch.full_like(distance, cap)
    speed, deceleration = smooth_braking_reference(distance, speed_cap, peak, dead_zone)

    assert torch.all(torch.diff(speed) >= 0.0)
    assert speed[0] == deceleration[0] == deceleration[-1] == 0.0
    assert speed[-1] == cap
    torch.testing.assert_close(deceleration.max(), torch.tensor(peak, dtype=deceleration.dtype))

    midpoint = torch.linspace(dead_zone + 0.01, dead_zone + length - 0.01, 11, dtype=torch.float64)
    h = 1e-5
    v0, _ = smooth_braking_reference(midpoint - h, torch.full_like(midpoint, cap), peak, dead_zone)
    v1, _ = smooth_braking_reference(midpoint + h, torch.full_like(midpoint, cap), peak, dead_zone)
    _, a = smooth_braking_reference(midpoint, torch.full_like(midpoint, cap), peak, dead_zone)
    torch.testing.assert_close(a, (v1.square() - v0.square()) / (4.0 * h), atol=1e-7, rtol=1e-7)


def test_brake_completion_requires_timely_stable_arrival_and_prefers_smaller_peaks():
    quality = brake_completion_quality(
        sample_count=torch.tensor([20, 20, 20, 20, 20, 0]),
        sum_squared_pitch_change=torch.full((6,), 2.0),
        peak_pitch_change=torch.tensor([0.4, 1.0, 0.4, 0.4, 0.4, 0.4]),
        initial_distance=torch.full((6,), 3.5),
        elapsed=torch.tensor([2.50, 2.50, 2.76, 2.50, 2.50, 2.50]),
        arrived_event=torch.tensor([True, True, True, False, True, True]),
        fallen=torch.tensor([False, False, False, False, True, False]),
    )

    assert quality[0] > quality[1] > 0.0
    torch.testing.assert_close(quality[2:], torch.zeros(4))


def test_rewards_2a_gating_stats_and_upper_disturbance():
    n = 8
    w = Stage2ARewardWeights()
    contract = V2ActionContract()
    q_leg_ready = contract.q_ready[contract.leg_idx]

    # When g_ready == 0, attractor group must be identically 0 even at exact ready pose!
    tot, grp, terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.zeros(n, 3),
        e_pos_p=torch.ones(n, 2),
        speed_caps=torch.tensor([[4.2, 3.2, 2.8]] * n),
        pelvis_yaw=torch.zeros(n),
        target_pelvis_yaw=torch.zeros(n),
        root_z_local=torch.full((n,), 0.654816),
        target_h=torch.full((n,), 0.654816),
        root_ang_vel_w=torch.zeros(n, 3),
        tilt_rad=torch.full((n,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((n,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(n),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(n, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(n, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(n, NUM_LEG_JOINTS),
        a_leg=torch.zeros(n, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(n, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(n),
        right_sole_z=torch.zeros(n),
        g_ready=torch.zeros(n),
        active_move=torch.ones(n, dtype=torch.bool),
        min_dist_so_far=torch.ones(n),
        arrived_event=torch.zeros(n, dtype=torch.bool),
        fallen=torch.zeros(n, dtype=torch.bool),
    )
    assert torch.all(grp[:, 1] == 0.0)
    assert torch.all(grp[:, 2] == 0.0)
    assert torch.all(terms["attr_pin"] == 0.0)
    torch.testing.assert_close(tot, grp.sum(dim=-1))

    # attr_pin strongly rewards 0.005 m over 0.04 m when g_ready == 1
    e_pin = torch.zeros(2, 2)
    e_pin[0, 0] = 0.005
    e_pin[1, 0] = 0.04
    _, _, pin_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.zeros(2, 3),
        e_pos_p=e_pin,
        speed_caps=torch.tensor([[4.2, 3.2, 2.8]] * 2),
        pelvis_yaw=torch.zeros(2),
        target_pelvis_yaw=torch.zeros(2),
        root_z_local=torch.full((2,), 0.654816),
        target_h=torch.full((2,), 0.654816),
        root_ang_vel_w=torch.zeros(2, 3),
        tilt_rad=torch.full((2,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((2,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(2),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(2, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(2, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(2, NUM_LEG_JOINTS),
        a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(2),
        right_sole_z=torch.zeros(2),
        g_ready=torch.ones(2),
        active_move=torch.zeros(2, dtype=torch.bool),
        min_dist_so_far=torch.zeros(2),
        arrived_event=torch.zeros(2, dtype=torch.bool),
        fallen=torch.zeros(2, dtype=torch.bool),
    )
    assert float(pin_terms["attr_pin"][0]) > 2.5 * float(pin_terms["attr_pin"][1])

    # Deep lunge height reward strongly increases from 0.6548 -> 0.55 when target_h=0.55 and exceeds nominal delta
    _, _, h_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.zeros(4, 3),
        e_pos_p=torch.zeros(4, 2),
        speed_caps=torch.tensor([[4.2, 3.2, 2.8]] * 4),
        pelvis_yaw=torch.zeros(4),
        target_pelvis_yaw=torch.zeros(4),
        root_z_local=torch.tensor([0.654816, 0.55, 0.654816, 0.55]),
        target_h=torch.tensor([0.55, 0.55, 0.654816, 0.654816]),
        root_ang_vel_w=torch.zeros(4, 3),
        tilt_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(4),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(4, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(4, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(4, NUM_LEG_JOINTS),
        a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(4),
        right_sole_z=torch.zeros(4),
        g_ready=torch.zeros(4),
        active_move=torch.zeros(4, dtype=torch.bool),
        min_dist_so_far=torch.zeros(4),
        arrived_event=torch.zeros(4, dtype=torch.bool),
        fallen=torch.zeros(4, dtype=torch.bool),
    )
    lunge_delta = float(h_terms["task_height"][1] - h_terms["task_height"][0])
    nominal_delta = float(h_terms["task_height"][2] - h_terms["task_height"][3])
    assert float(h_terms["task_height"][1]) > 3.0 * float(h_terms["task_height"][0])
    assert lunge_delta > 2.5 * nominal_delta

    # 1. Sprint height release: at dist=2.0 m with nominal target_h, extension z=0.73 gets full task_height;
    #    whereas active lunge target_h=0.55 still strongly penalizes z=0.73.
    _, _, spr_h_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.zeros(4, 3),
        e_pos_p=torch.tensor([[2.0, 0.0]] * 4),
        speed_caps=torch.tensor([[4.5, 3.6, 3.3]] * 4),
        pelvis_yaw=torch.zeros(4),
        target_pelvis_yaw=torch.zeros(4),
        root_z_local=torch.tensor([0.654816, 0.73, 0.55, 0.73]),
        target_h=torch.tensor([0.654816, 0.654816, 0.55, 0.55]),
        root_ang_vel_w=torch.zeros(4, 3),
        tilt_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(4),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(4, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(4, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(4, NUM_LEG_JOINTS),
        a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(4),
        right_sole_z=torch.zeros(4),
        g_ready=torch.zeros(4),
        active_move=torch.ones(4, dtype=torch.bool),
        min_dist_so_far=torch.full((4,), 2.0),
        arrived_event=torch.zeros(4, dtype=torch.bool),
        fallen=torch.zeros(4, dtype=torch.bool),
    )
    torch.testing.assert_close(spr_h_terms["task_height"][0], spr_h_terms["task_height"][1], atol=1e-4, rtol=1e-4)
    assert float(spr_h_terms["task_height"][2]) > 5.0 * float(spr_h_terms["task_height"][3])

    # 2. Equal speed (2.0 m/s) fwd vs back gives equal raw_speed incentive (no 1/cap dilution); 3.0 > 2.0 m/s.
    _, _, spd_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.tensor([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        e_pos_p=torch.tensor([[4.0, 0.0], [-4.0, 0.0], [4.0, 0.0]]),
        speed_caps=torch.tensor([[4.5, 3.6, 3.3]] * 3),
        pelvis_yaw=torch.zeros(3),
        target_pelvis_yaw=torch.zeros(3),
        root_z_local=torch.full((3,), 0.654816),
        target_h=torch.full((3,), 0.654816),
        root_ang_vel_w=torch.zeros(3, 3),
        tilt_rad=torch.full((3,), 0.40),
        trunk_pitch_rad=torch.full((3,), 0.40),
        trunk_roll_rad=torch.zeros(3),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(3, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(3, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(3, NUM_LEG_JOINTS),
        a_leg=torch.zeros(3, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(3, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(3),
        right_sole_z=torch.zeros(3),
        g_ready=torch.zeros(3),
        active_move=torch.ones(3, dtype=torch.bool),
        min_dist_so_far=torch.full((3,), 4.0),
        arrived_event=torch.zeros(3, dtype=torch.bool),
        fallen=torch.zeros(3, dtype=torch.bool),
    )
    # Only the raw_speed component matches cleanly; adaptive vel_track differs slightly with cap_along -> verify 3.0 >> 2.0
    # and check raw linear parity via vel_raw_speed * 2.0 * dt:
    w_raw = Stage2ARewardWeights(vel_track_narrow=0.0, vel_track_wide=0.0, vel_perp_track=0.0)
    _, _, raw_only, _ = compute_stage2a_rewards(
        w=w_raw,
        dt=0.02,
        pelvis_vel_p=torch.tensor([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]),
        e_pos_p=torch.tensor([[4.0, 0.0], [-4.0, 0.0]]),
        speed_caps=torch.tensor([[4.5, 3.6, 3.3]] * 2),
        pelvis_yaw=torch.zeros(2),
        target_pelvis_yaw=torch.zeros(2),
        root_z_local=torch.full((2,), 0.654816),
        target_h=torch.full((2,), 0.654816),
        root_ang_vel_w=torch.zeros(2, 3),
        tilt_rad=torch.full((2,), 0.40),
        trunk_pitch_rad=torch.full((2,), 0.40),
        trunk_roll_rad=torch.zeros(2),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(2, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(2, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(2, NUM_LEG_JOINTS),
        a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(2),
        right_sole_z=torch.zeros(2),
        g_ready=torch.zeros(2),
        active_move=torch.ones(2, dtype=torch.bool),
        min_dist_so_far=torch.full((2,), 4.0),
        arrived_event=torch.zeros(2, dtype=torch.bool),
        fallen=torch.zeros(2, dtype=torch.bool),
    )
    torch.testing.assert_close(raw_only["task_vel"][0], raw_only["task_vel"][1], atol=1e-6, rtol=1e-6)
    assert float(spd_terms["task_vel"][2]) > float(spd_terms["task_vel"][0])

    # 3. early_arrival_bonus rewards faster arrival (1.0 s vs 2.5 s for 3.0 m sprint).
    _, _, arr_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=torch.zeros(2, 3),
        e_pos_p=torch.zeros(2, 2),
        speed_caps=torch.tensor([[4.5, 3.6, 3.3]] * 2),
        pelvis_yaw=torch.zeros(2),
        target_pelvis_yaw=torch.zeros(2),
        root_z_local=torch.full((2,), 0.654816),
        target_h=torch.full((2,), 0.654816),
        root_ang_vel_w=torch.zeros(2, 3),
        tilt_rad=torch.full((2,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((2,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(2),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(2, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(2, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(2, NUM_LEG_JOINTS),
        a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(2, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(2),
        right_sole_z=torch.zeros(2),
        g_ready=torch.ones(2),
        active_move=torch.ones(2, dtype=torch.bool),
        min_dist_so_far=torch.zeros(2),
        arrived_event=torch.ones(2, dtype=torch.bool),
        fallen=torch.zeros(2, dtype=torch.bool),
        cmd_init_dist=torch.tensor([3.0, 3.0]),
        cmd_elapsed_s=torch.tensor([1.0, 2.5]),
    )
    assert float(arr_terms["task_arrive"][0]) > float(arr_terms["task_arrive"][1])

    # Sprint touchdown air-time reward fires only for dist > 0.80, v_along > 1.20, and |yaw_err| < 0.60
    stride_vel = torch.zeros(4, 3)
    stride_vel[:, 0] = torch.tensor([2.0, 2.0, 0.5, 2.0])
    stride_epos = torch.zeros(4, 2)
    stride_epos[:, 0] = torch.tensor([2.0, 0.2, 2.0, 2.0])
    _, _, stride_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=stride_vel,
        e_pos_p=stride_epos,
        speed_caps=torch.tensor([[3.5, 3.5, 3.5]] * 4),
        pelvis_yaw=torch.tensor([0.0, 0.0, 0.0, 1.5]),
        target_pelvis_yaw=torch.zeros(4),
        root_z_local=torch.full((4,), 0.654816),
        target_h=torch.full((4,), 0.654816),
        root_ang_vel_w=torch.zeros(4, 3),
        tilt_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((4,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(4),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(4, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(4, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(4, NUM_LEG_JOINTS),
        a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(4, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(4),
        right_sole_z=torch.zeros(4),
        g_ready=torch.zeros(4),
        active_move=torch.ones(4, dtype=torch.bool),
        min_dist_so_far=stride_epos[:, 0].clone(),
        arrived_event=torch.zeros(4, dtype=torch.bool),
        fallen=torch.zeros(4, dtype=torch.bool),
        air_time_on_land=torch.tensor([[0.20, 0.0], [0.20, 0.0], [0.20, 0.0], [0.20, 0.0]]),
    )
    assert float(stride_terms["task_stride"][0]) > 0.0
    assert float(stride_terms["task_stride"][1]) == 0.0
    assert float(stride_terms["task_stride"][2]) == 0.0
    assert float(stride_terms["task_stride"][3]) == 0.0

    # Pelvis yaw tracking stays full-strength at all distances and strictly prefers forward over 180-deg backward sprint
    yaw_epos = torch.tensor([[0.0, 0.0], [2.5, 0.0], [-2.5, 0.0]])
    yaw_vel = torch.tensor([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-2.2, 0.0, 0.0]])
    yaw_tot, _, yaw_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=yaw_vel,
        e_pos_p=yaw_epos,
        speed_caps=torch.tensor([[3.5, 3.5, 3.5]] * 3),
        pelvis_yaw=torch.tensor([0.0, 0.0, math.pi]),
        target_pelvis_yaw=torch.zeros(3),
        root_z_local=torch.full((3,), 0.654816),
        target_h=torch.full((3,), 0.654816),
        root_ang_vel_w=torch.zeros(3, 3),
        tilt_rad=torch.full((3,), READY_PITCH_RAD),
        trunk_pitch_rad=torch.full((3,), READY_PITCH_RAD),
        trunk_roll_rad=torch.zeros(3),
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(3, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(3, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(3, NUM_LEG_JOINTS),
        a_leg=torch.zeros(3, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(3, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(3),
        right_sole_z=torch.zeros(3),
        g_ready=torch.zeros(3),
        active_move=torch.ones(3, dtype=torch.bool),
        min_dist_so_far=yaw_epos.norm(dim=-1),
        arrived_event=torch.zeros(3, dtype=torch.bool),
        fallen=torch.zeros(3, dtype=torch.bool),
        air_time_on_land=torch.tensor([[0.0, 0.0], [0.20, 0.0], [0.20, 0.0]]),
    )
    torch.testing.assert_close(yaw_terms["task_yaw"][0], yaw_terms["task_yaw"][1])
    torch.testing.assert_close(yaw_terms["task_vel"][1], yaw_terms["task_vel"][2])
    assert float(yaw_tot[1]) > float(yaw_tot[2])

    # Inertia counter-lean: forward takeoff prefers +20 deg pitch, forward braking prefers -18 deg pitch,
    # left takeoff prefers -18 deg roll, left braking prefers +18 deg roll.
    lean_epos = torch.tensor([
        [3.0, 0.0], [3.0, 0.0],     # forward takeoff (+20 vs -10 deg pitch)
        [0.4, 0.0], [0.4, 0.0],     # forward braking (-18 vs +15 deg pitch)
        [0.0, 2.5], [0.0, 2.5],     # left takeoff (-18 vs +12 deg roll)
        [0.0, 0.4], [0.0, 0.4],     # left braking (+18 vs -15 deg roll)
    ])
    lean_vel = torch.tensor([
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0], [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [0.0, 1.9, 0.0], [0.0, 1.9, 0.0],
    ])
    lean_pitch = torch.tensor([
        math.radians(20.0), math.radians(-10.0),
        math.radians(-18.0), math.radians(15.0),
        READY_PITCH_RAD, READY_PITCH_RAD,
        READY_PITCH_RAD, READY_PITCH_RAD,
    ])
    lean_roll = torch.tensor([
        0.0, 0.0,
        0.0, 0.0,
        math.radians(-18.0), math.radians(12.0),
        math.radians(18.0), math.radians(-15.0),
    ])
    _, _, lean_terms, _ = compute_stage2a_rewards(
        w=w,
        dt=0.02,
        pelvis_vel_p=lean_vel,
        e_pos_p=lean_epos,
        speed_caps=torch.tensor([[3.5, 3.5, 3.5]] * 8),
        pelvis_yaw=torch.zeros(8),
        target_pelvis_yaw=torch.zeros(8),
        root_z_local=torch.full((8,), 0.654816),
        target_h=torch.full((8,), 0.654816),
        root_ang_vel_w=torch.zeros(8, 3),
        tilt_rad=torch.hypot(lean_pitch, lean_roll),
        trunk_pitch_rad=lean_pitch,
        trunk_roll_rad=lean_roll,
        q_leg_actual=q_leg_ready.unsqueeze(0).expand(8, -1),
        q_leg_ready=q_leg_ready,
        qd_leg=torch.zeros(8, NUM_LEG_JOINTS),
        hard_limit_excess_leg=torch.zeros(8, NUM_LEG_JOINTS),
        a_leg=torch.zeros(8, NUM_LEG_JOINTS),
        prev_a_leg=torch.zeros(8, NUM_LEG_JOINTS),
        left_sole_z=torch.zeros(8),
        right_sole_z=torch.zeros(8),
        g_ready=torch.zeros(8),
        active_move=torch.ones(8, dtype=torch.bool),
        min_dist_so_far=lean_epos.norm(dim=-1),
        arrived_event=torch.zeros(8, dtype=torch.bool),
        fallen=torch.zeros(8, dtype=torch.bool),
    )
    assert float(lean_terms["task_lean"][0]) > 3.0 * float(lean_terms["task_lean"][1])
    assert float(lean_terms["task_lean"][2]) > 3.0 * float(lean_terms["task_lean"][3])
    assert float(lean_terms["task_lean"][4]) > 3.0 * float(lean_terms["task_lean"][5])
    assert float(lean_terms["task_lean"][6]) > 3.0 * float(lean_terms["task_lean"][7])

    # RewardStatsTracker exact mean & std
    tracker = RewardStatsTracker(tuple(terms.keys()), ("task", "attractor", "reg"), "cpu")
    tracker.record(terms, grp)
    tracker.record({k: v + 1.0 for k, v in terms.items()}, grp + 1.0)
    stats = tracker.flush()
    assert abs(stats["GroupStd/reg"] - 0.5) < 1e-6

    # UpperDisturbanceGenerator covers Waist full swings while ready mode stays at anchor
    gen = UpperDisturbanceGenerator(n, "cpu")
    modes = torch.tensor([MODE_READY, MODE_READY, MODE_EXPLOSIVE_SWING, MODE_EXPLOSIVE_SWING, MODE_EXPLOSIVE_SWING, MODE_EXPLOSIVE_SWING, MODE_EXPLOSIVE_SWING, MODE_EXPLOSIVE_SWING])
    gen.reset(torch.arange(n), modes)
    max_waist = 0.0
    for step in range(80):
        q_up = gen.step(torch.full((n,), step * 0.02))
        torch.testing.assert_close(q_up[:2], gen.q_anchor_upper.unsqueeze(0).expand(2, -1))
        waist_col = q_up[2:, 2]  # index 2 in UPPER_JOINT_NAMES is Waist
        max_waist = max(max_waist, float(waist_col.abs().max()))
    assert max_waist > 0.75
    assert float(wrap_to_pi(torch.tensor(4.0)).abs()) <= math.pi
