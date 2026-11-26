"""Pure-PyTorch unit tests for the clean-sheet be2e core modules (no Isaac Sim required)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from badmintonlab_game.be2e import action_contract as AC
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import curriculum_state as CS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e.network import Be2eActorCritic
from badmintonlab_game.be2e.ppo import Be2ePPO
from badmintonlab_game.be2e.termination import episode_end_flags
from badmintonlab_game.skill.contract import world_to_heading
from tensordict import TensorDict


def test_side_decision_uses_heading_frame_not_court_y():
    """One side definition for the whole shot: the required-stroke latch reads the heading frame y_h.

    A robot yawed +60 deg (open stance toward court-left) sees a ball that is court-left of it as being on
    its RIGHT in body frame (y_h < 0), so the shot needs a forehand. Reading court y instead would demand a
    backhand for a ball on the robot's racket side.
    """
    yaw = torch.tensor([0.0, math.pi / 3.0, -math.pi / 3.0])
    ball_rel_w = torch.tensor([[0.60, 0.50], [0.60, 0.50], [0.60, 0.50]])  # ahead and court-left
    rel_h = world_to_heading(ball_rel_w, yaw)

    assert rel_h[0, 1].item() > 0.0  # facing the net: court-left is body-left
    assert rel_h[1, 1].item() < 0.0  # yawed +60 deg: the same ball is body-RIGHT
    assert rel_h[2, 1].item() > 0.0  # yawed -60 deg: body-left again
    # Court-frame reading (the old bug) disagrees with the body-frame reading exactly when yawed.
    assert (ball_rel_w[:, 1] > 0).all()


def test_stateless_ball_flags_all_regimes():
    # 5 canonical regimes:
    # 0: own opening serve dropping at (-2.55, 0, 1.5) -> incoming=1, is_serve=1
    # 1: own opening serve low at z=0.40 -> incoming=1, is_serve=1 (must stay True down to 0.30!)
    # 2: just hit by me, still in my half x=-2.0, vx=+15 -> incoming=0, outgoing=1 (NO double-hit chase!)
    # 3: opponent return flying toward me x=+3.0, vx=-12 -> incoming=1, is_serve=0
    # 4: opponent opening drop at (+2.55, 0, 1.8) -> incoming=0, opp_is_serve=1
    # 5: slow drop just over net x=-0.5, vx=-0.1, vz=-3.0 -> incoming=1, is_serve=0
    pos = torch.tensor(
        [
            [-2.55, 0.0, 1.50],
            [-2.55, 0.02, 0.40],
            [-2.00, 0.10, 1.00],
            [3.00, -0.50, 2.00],
            [2.55, 0.00, 1.80],
            [-0.50, 0.20, 1.20],
        ]
    )
    vel = torch.tensor(
        [
            [0.0, 0.0, -3.5],
            [0.0, 0.0, -5.0],
            [15.0, 0.5, 4.0],
            [-12.0, 1.0, 3.0],
            [0.0, 0.0, -2.0],
            [-0.1, 0.0, -3.0],
        ]
    )
    inc, srv, opp_srv, out = BS.compute_ball_flags(pos, vel)
    assert inc.tolist() == [True, True, False, True, False, True]
    assert srv.tolist() == [True, True, False, False, False, False]
    assert opp_srv.tolist() == [False, False, False, False, True, False]
    assert out.tolist() == [False, False, True, False, False, False]


def test_rk4_preview_accuracy_and_boundaries():
    # Compare 3.0 s preview against fine dt=0.005 reference on a high defensive clear (>2.2 s flight)
    pos = torch.tensor(
        [
            [4.5, 0.3, 0.9],  # rising high clear from opponent backcourt (starts below 1.05 rising!)
            [-2.55, 0.0, 2.2],  # official vertical serve drop
            [-2.0, 0.0, 0.6],  # already below 1.05 & 0.75, falling
            [-2.5, 0.0, 0.9],  # outgoing drive toward opponent court
        ]
    )
    vel = torch.tensor(
        [
            [-15.0, -0.5, 16.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, -4.0],
            [18.0, 0.2, 8.0],
        ]
    )
    prev = BS.preview_ball_trajectory(pos, vel)
    ref = BS.preview_ball_trajectory(pos, vel, dt=0.005, steps=600)
    assert (prev["land_p"] - ref["land_p"]).norm(dim=-1).max().item() < 0.005
    assert (prev["t_land"] - ref["t_land"]).abs().max().item() < 0.005

    # Row 0 started at z=0.90 RISING: t105 MUST be > 1.0 s (future descending crossing), NOT 0!
    assert prev["t105"][0].item() > 1.0
    assert prev["t14"][0].item() > 0.8
    assert prev["t_land"][0].item() > 1.5

    # Row 1 vertical drop from 2.2 m: 1.05 m around ~0.50 s, 0.75 m around ~0.57 s, land ~0.72 s
    assert 0.45 < prev["t105"][1].item() < 0.56
    assert 0.52 < prev["t075"][1].item() < 0.63
    assert 0.68 < prev["t_land"][1].item() < 0.76

    # Row 2 already below 1.05 and falling -> t105 == 0, t075 == 0
    assert prev["t105"][2].item() == 0.0
    assert prev["t075"][2].item() == 0.0

    # Row 3 outgoing drive clears net and lands in opponent court
    assert bool(prev["net_clear"][3])
    assert bool(prev["land_in_opp"][3])


def test_obs_layout_dimensions_and_clamping():
    n = 8
    root = torch.tensor([[-3.0, 0.2, 0.63]]).expand(n, 3).clone()
    yaw = torch.zeros(n)
    z3 = torch.zeros((n, 3))
    z23 = torch.zeros((n, 23))
    ball_p = torch.tensor([[-2.55, 0.0, 1.8]]).expand(n, 3).clone()
    ball_v = torch.tensor([[0.0, 0.0, -2.0]]).expand(n, 3).clone()
    prev = BS.preview_ball_trajectory(ball_p, ball_v)
    inc = torch.tensor([True, False] * 4)
    srv = torch.tensor([True, False] * 4)

    actor = OL.build_actor_obs(
        root_pos_court=root,
        yaw=yaw,
        gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(n, 3),
        lin_vel_h=z3,
        ang_vel_b=z3,
        q_rel=z23,
        qd=z23,
        last_a_sent=z23,
        hist1_q_rel=z23,
        hist1_a_sent=z23,
        hist2_q_rel=z23,
        hist2_a_sent=z23,
        racket_pos_h=z3,
        racket_vel_h=z3,
        racket_normal_h=torch.tensor([[0.0, 1.0, 0.0]]).expand(n, 3),
        ball_pos_court=ball_p,
        ball_vel_court=ball_v,
        preview=prev,
        home_pos_court=torch.zeros((n, 2)),
        home_heading_err=torch.zeros(n),
        target_landing_court=torch.tensor([[3.5, 0.0]]).expand(n, 2),
        shot_arc=torch.zeros(n),
        ball_incoming=inc,
        is_serve=srv,
        req_stroke=torch.tensor([1.0, -1.0] * 4),
    )
    assert actor.shape == (n, OL.ACTOR_DIM)
    assert torch.equal(actor[:, OL.ACTOR_SLICES["req_stroke"]].squeeze(-1), torch.tensor([1.0, -1.0] * 4))
    assert actor.abs().max().item() <= OL.OBS_CLIP + 1e-6
    # When ball_incoming is False (odd rows), ball & preview slices must be strictly zero
    assert actor[1::2, OL.ACTOR_SLICES["ball_pos_h"]].abs().max().item() == 0.0
    assert actor[1::2, OL.ACTOR_SLICES["preview_p105_h"]].abs().max().item() == 0.0
    assert actor[1::2, OL.ACTOR_SLICES["target_landing_h"]].abs().max().item() == 0.0

    critic = OL.build_critic_obs(
        actor,
        true_lin_vel_h=z3,
        foot_contact=torch.ones((n, 2)),
        foot_force_norm=torch.full((n, 2), 0.5),
        racket_ang_vel_h=z3,
        actuator_delays_norm=torch.full((n, 5), 0.5),
        stage_task_onehot=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4),
        shot_progress_priv=torch.zeros((n, 5)),
    )
    assert critic.shape == (n, OL.CRITIC_DIM)

    hl = OL.build_hl_obs(
        self_hist=torch.zeros((n, 14)),
        opp_hist=torch.zeros((n, 14)),
        ball_hist=torch.zeros((n, 30)),
        preview=prev,
        ball_incoming=inc,
        is_serve=srv,
        opp_is_serve=torch.zeros(n, dtype=torch.bool),
        ball_outgoing=torch.zeros(n, dtype=torch.bool),
    )
    assert hl.shape == (n, 76)


def test_legacy_actor_critic_checkpoint_zero_extends_req_stroke_input():
    old_obs = TensorDict(
        {"policy": torch.randn(4, OL.ACTOR_DIM - 1), "critic": torch.randn(4, OL.CRITIC_DIM - 1)},
        batch_size=[4],
    )
    new_obs = TensorDict(
        {"policy": torch.randn(4, OL.ACTOR_DIM), "critic": torch.randn(4, OL.CRITIC_DIM)}, batch_size=[4]
    )
    old_policy = Be2eActorCritic(
        obs=old_obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=23,
        actor_hidden_dims=(32, 16),
        critic_hidden_dims=(32, 16),
    ).eval()
    new_policy = Be2eActorCritic(
        obs=new_obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=23,
        actor_hidden_dims=(32, 16),
        critic_hidden_dims=(32, 16),
    ).eval()
    new_policy.load_state_dict(old_policy.state_dict(), strict=True)

    actor_input = torch.randn(8, OL.ACTOR_DIM - 1)
    actor_input_new = torch.cat((actor_input, torch.zeros((8, 1))), dim=-1)
    old_critic_input = torch.randn(8, OL.CRITIC_DIM - 1)
    new_critic_input = torch.cat(
        (
            old_critic_input[:, : OL.ACTOR_DIM - 1],
            torch.zeros((8, 1)),
            old_critic_input[:, OL.ACTOR_DIM - 1 :],
        ),
        dim=-1,
    )
    with torch.inference_mode():
        torch.testing.assert_close(new_policy.actor(actor_input_new), old_policy.actor(actor_input))
        torch.testing.assert_close(new_policy.critic(new_critic_input), old_policy.critic(old_critic_input))


def test_action_contract_roundtrip_and_oob_penalty():
    default_q = torch.zeros(23)
    official_scale = torch.linspace(1.0, 1.8, 23)
    soft_lo = torch.full((23,), -0.4)
    soft_hi = torch.full((23,), 0.6)
    contract = AC.Be2eActionContract(default_q, official_scale, soft_lo, soft_hi, train_scale=0.5)

    # Strictly inside limits -> oob == 0 and official mapping reproduces q_target
    a_in = torch.full((4, 23), 0.2)  # dq = +0.1 rad
    q_t, a_sent, q_raw = contract(a_in)
    assert torch.allclose(default_q + official_scale * a_sent, q_t, atol=1e-6)
    assert contract.oob_penalty(q_raw, q_t).max().item() == 0.0

    # Outside limits -> clipped to soft_hi and positive quadratic penalty
    a_out = torch.full((4, 23), 2.0)  # dq = +1.0 rad > 0.6 -> excess 0.4 per joint
    q_t2, a_sent2, q_raw2 = contract(a_out)
    assert torch.allclose(q_t2, soft_hi.expand_as(q_t2), atol=1e-6)
    assert torch.allclose(default_q + official_scale * a_sent2, q_t2, atol=1e-6)
    assert math.isclose(contract.oob_penalty(q_raw2, q_t2)[0].item(), 23 * 0.4**2, rel_tol=1e-5)

    # PD torque-overshoot mode (matching official eval-play clip=None): legs/arms pass through, Head stays clamped
    names = ["AAHead_yaw", "Head_pitch"] + [f"Joint_{i}" for i in range(21)]
    mask = AC.action_overshoot_mask(names)
    c_over = AC.Be2eActionContract(
        default_q, official_scale, soft_lo, soft_hi, train_scale=0.5, target_overshoot_scale=1.5, overshoot_mask=mask
    )
    q_t3, a_sent3, q_raw3 = c_over(a_out)  # dq = +1.0 rad
    assert torch.allclose(q_t3[:, :2], soft_hi[:2].expand(4, 2), atol=1e-6)  # Head stays clamped to soft_hi
    assert torch.allclose(q_t3[:, 2:], q_raw3[:, 2:], atol=1e-6)  # non-Head passes through for full PD torque!
    assert torch.allclose(default_q + official_scale * a_sent3, q_t3, atol=1e-6)
    assert math.isclose(c_over.oob_penalty(q_raw3, q_t3)[0].item(), 2 * 0.4**2, rel_tol=1e-5)


def test_rewards_anti_hacking_properties():
    # 1. Monotonic best-distance progress cannot be hacked by oscillating back and forth
    d_min = torch.tensor([2.0])
    active = torch.tensor([True])
    total = 0.0
    for d in (1.5, 1.9, 1.5, 1.9, 1.2, 1.6, 0.2):
        r, d_min = RW.best_distance_progress(torch.tensor([d]), d_min, active, weight_per_meter=2.0)
        total += r.item()
    # Must telescope strictly to 2.0 * (2.0 - 0.2) = 3.6
    assert math.isclose(total, 3.6, rel_tol=1e-5)

    # 2. Smooth clawback decays linearly to 0 at window_s with no cliff
    fell = torch.tensor([True, True, True])
    hit = torch.tensor([True, True, True])
    dt_hit = torch.tensor([0.0, 0.75, 1.50])
    paid = torch.tensor([12.0, 12.0, 12.0])  # capped at 10.0
    cb = RW.smooth_fall_clawback(fell, hit, dt_hit, paid, c_max=1.0, window_s=1.5, cap_paid=10.0)
    assert torch.allclose(cb, torch.tensor([-10.0, -5.0, 0.0]), atol=1e-5)

    # 3. 40 ms land_acc gives pullback gradient even when slightly out of bounds (net_clear=True)
    land_near = torch.tensor([[4.0, 0.0], [7.0, 0.0], [9.0, 0.0]])  # 0m, 3m (long OOB), 5m error
    target = torch.tensor([[4.0, 0.0]]).expand(3, 2)
    r_acc = RW.landing_accuracy_reward(land_near, target, torch.tensor([True, True, True]))
    assert r_acc[0] > r_acc[1] > r_acc[2]

    # 3b. Dual-kernel position bell keeps a clear slope at 0.8 m and peaks at 0 m
    k_pos = RW.interval_approach_kernel(torch.tensor([0.0, 0.30, 0.80, 1.50]))
    assert k_pos[0] > k_pos[1] > k_pos[2] > k_pos[3] and k_pos[2].item() > 0.15
    assert math.isclose(k_pos[0].item(), 1.0, rel_tol=1e-6)

    # 3c. Best-so-far progress telescopes to weight * best score, a backswing never costs anything
    best_k = torch.tensor([0.0])
    tot_app = 0.0
    for d in (1.10, 0.80, 1.20, 0.45, 0.90, 0.20, 0.60):
        score = RW.interval_approach_kernel(torch.tensor([d]))
        step_r, best_k = RW.best_score_progress(
            torch.tensor([True]), score, best_k, torch.tensor([False]), torch.tensor([0.0]), weight=8.0
        )
        assert step_r.item() >= 0.0
        tot_app += step_r.item()
    expected_app = 8.0 * RW.interval_approach_kernel(torch.tensor([0.20])).item()
    assert math.isclose(tot_app, expected_app, rel_tol=1e-5)
    # A clean contact tops the shot up to the contact score at once
    hit_r, best_k = RW.best_score_progress(
        torch.tensor([False]), torch.tensor([0.0]), best_k, torch.tensor([True]), torch.tensor([1.0]), weight=8.0
    )
    assert math.isclose(tot_app + hit_r.item(), 8.0, rel_tol=1e-5)
    # Outside the window nothing is paid; a wrong-face contact (contact score 0) pays nothing; NaN pays nothing
    idle_r, idle_k = RW.best_score_progress(
        torch.tensor([False, False, True]),
        torch.tensor([0.9, 0.9, float("nan")]),
        torch.zeros(3),
        torch.tensor([False, True, False]),
        torch.tensor([0.0, 0.0, 0.0]),
        weight=8.0,
    )
    assert idle_r.abs().max().item() == 0.0 and idle_k.abs().max().item() == 0.0

    # 4. Positive alive baseline (default) + signed linear gradient + sway cancellation under subtracted mode
    v_ref = torch.tensor([[0.85, 0.0], [0.85, 0.0], [0.85, 0.0], [0.85, 0.0], [0.0, 0.0]])
    v_h = torch.tensor([[0.0, 0.0], [0.0, 0.3], [-0.25, 0.0], [0.25, 0.0], [0.0, 0.0]])
    vel_pos, k_pos = RW.adaptive_vel_track(v_h, v_ref)
    assert vel_pos[0].item() > 0.15  # positive alive baseline at v=0 (prevents suicide diving)
    assert vel_pos[3].item() > vel_pos[0].item() + 0.35  # strong positive forward slope right at v=0
    assert vel_pos[2].item() < vel_pos[0].item()  # backward drift strictly penalized relative to v=0
    assert k_pos[0].item() < 1e-3  # narrow track kernel still ~0 at standstill (no false L0 promotion)
    stepped = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    vel_r, k_n = RW.adaptive_vel_track(v_h, v_ref, subtract_zero_baseline=True, gauss_gate=stepped)
    assert vel_r[0].item() == 0.0 and k_n[0].item() == 0.0
    assert vel_r[1].item() == 0.0 and k_n[1].item() == 0.0
    assert math.isclose(vel_r[2].item() + vel_r[3].item(), 0.0, abs_tol=1e-5)  # +0.25 / -0.25 sway cancels to 0!
    assert vel_r[4].item() > 4.0  # standing still on v_ref=0 pays full hold score


def test_speed_shaping_kernel_and_travel_phase_select():
    # Default narrow sigma is unchanged (0.20 * |v_ref|, floor 0.22).
    v_ref = torch.tensor([[2.8, 0.0]])
    slow, fast = torch.tensor([[0.8, 0.0]]), torch.tensor([[1.3, 0.0]])
    base_slow, _ = RW.adaptive_vel_track(slow, v_ref, 3.5, 1.5, 1.2)
    base_fast, _ = RW.adaptive_vel_track(fast, v_ref, 3.5, 1.5, 1.2)
    explicit, _ = RW.adaptive_vel_track(slow, v_ref, 3.5, 1.5, 1.2, sigma_narrow_frac=0.20, sigma_narrow_min=0.22)
    assert torch.allclose(base_slow, explicit)
    # The wider kernel plus a stronger linear term gives a larger 0.8 -> 1.3 m/s gain at a 2.8 m/s reference.
    wide_slow, _ = RW.adaptive_vel_track(slow, v_ref, 3.5, 1.5, 3.0, sigma_narrow_frac=0.35)
    wide_fast, _ = RW.adaptive_vel_track(fast, v_ref, 3.5, 1.5, 3.0, sigma_narrow_frac=0.35)
    assert (wide_fast - wide_slow).item() > 2.0 * (base_fast - base_slow).item()

    travel = torch.tensor([True, False])
    assert torch.allclose(RW.phase_select(travel, 0.18, None), torch.tensor([0.18, 0.18]))
    assert torch.allclose(RW.phase_select(travel, 0.18, 0.30), torch.tensor([0.30, 0.18]))


def test_task_completion_is_terminal_but_external_timeout_bootstraps():
    fallen = torch.tensor([False, False, False, True, True])
    task_done = torch.tensor([True, False, True, False, True])
    external = torch.tensor([False, True, True, True, False])
    terminated, time_outs = episode_end_flags(fallen, task_done, external)
    assert terminated.tolist() == [True, False, True, True, True]
    assert time_outs.tolist() == [False, True, False, False, False]

    # Stage 1 continuing-locomotion semantics: random hold window_end truncates and bootstraps; only falls terminate.
    loco_term, loco_tout = episode_end_flags(fallen, task_done, external, task_done_is_terminal=False)
    assert loco_term.tolist() == [False, False, False, True, True]
    assert loco_tout.tolist() == [True, True, True, False, False]

    # Scalar PPO path: the task-completion reward is unchanged, while the external-timeout reward
    # receives exactly gamma * V(terminal_obs). This guards the semantics consumed by Be2eVecEnv.
    obs = TensorDict({"policy": torch.randn(2, OL.ACTOR_DIM), "critic": torch.randn(2, OL.CRITIC_DIM)}, batch_size=[2])
    policy = Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=4,
        actor_hidden_dims=(32, 32),
        critic_hidden_dims=(32, 32),
    )
    ppo = Be2ePPO(policy=policy, num_learning_epochs=1, num_mini_batches=1, device="cpu")
    ppo.init_storage("rl", 2, 1, obs, (4,))
    ppo.act(obs)
    term, tout = episode_end_flags(
        torch.tensor([False, False]), torch.tensor([True, False]), torch.tensor([False, True])
    )
    with torch.no_grad():
        expected_bootstrap = ppo.gamma * policy.evaluate(obs[1:2]).squeeze(-1)[0]
    raw_rewards = torch.tensor([2.0, 3.0])
    ppo.process_env_step(obs, raw_rewards, term.long(), {"time_outs": tout, "terminal_obs": obs})
    stored = ppo.storage.rewards[0, :, 0]
    assert torch.allclose(stored, torch.tensor([2.0, 3.0 + expected_bootstrap]))


def test_timeout_land_fallback_only_pays_on_the_episode_length_cut():
    max_len = 500
    # Rows: 0 pays; 1 too early; 2 mid-episode; 3 previews out; 4 faulted; 5 fallen; 6 already paid; 7 no contact.
    buf = torch.tensor([max_len - 1, max_len - 2, 10, max_len - 1, max_len - 1, max_len - 1, max_len - 1, max_len - 1])
    paid_flag = RW.timeout_land_fallback(
        buf,
        max_len,
        has_contact=torch.tensor([True, True, True, True, True, True, True, False]),
        land_paid=torch.tensor([False, False, False, False, False, False, True, False]),
        fault=torch.tensor([False, False, False, False, True, False, False, False]),
        fallen=torch.tensor([False, False, False, False, False, True, False, False]),
        land_in_opp=torch.tensor([True, True, True, False, True, True, True, True]),
    )
    assert paid_flag.dtype == torch.bool
    assert paid_flag.tolist() == [True, False, False, False, False, False, False, False]


def test_landing_fallback_is_paid_once_and_never_by_shot_end_task_done():
    # ``shot_end_time`` is only set after the shuttle has landed (or faulted), so pairing the fallback
    # with ``task_done`` could only double-pay or bypass the fault exclusion. Guard the call site.
    source = (
        Path(__file__).resolve().parents[1]
        / "source"
        / "badmintonlab_game"
        / "badmintonlab_game"
        / "tasks"
        / "direct"
        / "t1_be2e"
        / "be2e_hit_env.py"
    ).read_text(encoding="utf-8")
    assert "RW.timeout_land_fallback(" in source
    offenders = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.BoolOp) or not isinstance(node.op, ast.Or):
            continue
        attrs = {child.attr for child in ast.walk(node) if isinstance(child, ast.Attribute)}
        if "task_done" in attrs and "episode_length_buf" in attrs:
            offenders.append(node.lineno)
    assert offenders == [], f"shot-end task_done reintroduced into the episode-timeout mask at lines {offenders}"


class _CurriculumStub:
    curriculum_level = 2
    ema_track = 0.61
    ema_ready = 0.43
    ema_fall = 0.02
    level_episodes = 777
    bridge_scale = 0.4
    bridge_anneal_step = 1200
    cur_receive_dist = 1.85
    cur_stage_shots = 24000
    cur_expand_shots = 500
    ema_return = 0.83
    ema_serve = 0.71
    ema_serve_high = 0.004
    ema_hit_fall = 0.01
    in_2b_plus = True

    def __init__(self) -> None:
        self.env_dist_level = torch.tensor([0, 3, 7, 2])


def test_curriculum_state_roundtrip_keeps_stage_and_distance_levels():
    stub = _CurriculumStub()
    state = CS.snapshot(stub, CS.LOCO_CURRICULUM_SCALARS)
    state.update(CS.snapshot(stub, CS.HIT_CURRICULUM_SCALARS, stage_attrs=True))
    assert state["version"] == CS.CURRICULUM_STATE_VERSION
    assert state["in_2b_plus"] is True and state["env_dist_level"].tolist() == [0, 3, 7, 2]

    loco = CS.restore(state, scalar_keys=CS.LOCO_CURRICULUM_SCALARS, num_envs=4, max_level=2)
    assert loco == {
        "curriculum_level": 2,
        "ema_track": 0.61,
        "ema_ready": 0.43,
        "ema_fall": 0.02,
        "level_episodes": 777,
    }
    hit = CS.restore(
        state,
        scalar_keys={**CS.LOCO_CURRICULUM_SCALARS, **CS.HIT_CURRICULUM_SCALARS},
        num_envs=4,
        init_dist_level=0,
        max_dist_level=7,
        stage_attrs=True,
    )
    assert hit["in_2b_plus"] is True and hit["env_dist_level"].dtype == torch.long
    assert hit["env_dist_level"].tolist() == [0, 3, 7, 2]
    assert hit["cur_receive_dist"] == 1.85 and hit["cur_stage_shots"] == 24000


def test_curriculum_state_rejects_bad_payloads_and_clamps_ranges():
    good = CS.snapshot(_CurriculumStub(), CS.LOCO_CURRICULUM_SCALARS)
    bad_version = dict(good, version=CS.CURRICULUM_STATE_VERSION + 1)
    for state in (bad_version, {k: v for k, v in good.items() if k != "ema_track"}):
        try:
            CS.restore(state, scalar_keys=CS.LOCO_CURRICULUM_SCALARS, num_envs=4)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {state}")
    nan_state = dict(good, ema_track=float("nan"))
    try:
        CS.restore(nan_state, scalar_keys=CS.LOCO_CURRICULUM_SCALARS, num_envs=4)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite EMA must be rejected")

    clamped = CS.restore(
        dict(good, curriculum_level=9, level_episodes=-3),
        scalar_keys=CS.LOCO_CURRICULUM_SCALARS,
        num_envs=4,
        max_level=2,
    )
    assert clamped["curriculum_level"] == 2 and clamped["level_episodes"] == 0
    bridge = CS.restore(
        {"version": CS.CURRICULUM_STATE_VERSION, "bridge_scale": 3.0},
        scalar_keys={"bridge_scale": float},
        num_envs=4,
    )
    assert bridge["bridge_scale"] == 1.0


def test_curriculum_distance_levels_resize_only_with_explicit_opt_in():
    state = CS.snapshot(_CurriculumStub(), CS.HIT_CURRICULUM_SCALARS, stage_attrs=True)
    try:
        CS.restore(state, scalar_keys=CS.HIT_CURRICULUM_SCALARS, num_envs=2, stage_attrs=True)
    except ValueError as exc:
        assert "reset_curriculum_on_resize" in str(exc)
    else:
        raise AssertionError("a num_envs mismatch must not silently drop per-env levels")
    shrunk = CS.restore(state, scalar_keys=CS.HIT_CURRICULUM_SCALARS, num_envs=2, allow_resize=True, stage_attrs=True)
    assert shrunk["env_dist_level"].tolist() == [0, 3]
    grown = CS.restore(
        state,
        scalar_keys=CS.HIT_CURRICULUM_SCALARS,
        num_envs=6,
        allow_resize=True,
        init_dist_level=0,
        stage_attrs=True,
    )
    assert grown["env_dist_level"].tolist() == [0, 3, 7, 2, 0, 0]
    capped = CS.restore(
        state,
        scalar_keys=CS.HIT_CURRICULUM_SCALARS,
        num_envs=4,
        allow_resize=True,
        max_dist_level=5,
        stage_attrs=True,
    )
    assert capped["env_dist_level"].tolist() == [0, 3, 5, 2]


def test_be2e_actor_critic_and_ppo_lifecycle():
    n, t = 16, 8
    obs = TensorDict({"policy": torch.randn(n, OL.ACTOR_DIM), "critic": torch.randn(n, OL.CRITIC_DIM)}, batch_size=[n])
    joint_names = (
        [f"Hip_{i}" for i in range(9)]
        + [f"Ankle_{i}" for i in range(4)]
        + [f"Shoulder_{i}" for i in range(8)]
        + ["Head_0", "Head_1"]
    )
    init_s, min_s, max_s = AC.per_joint_std_bounds(joint_names)
    assert init_s[0] > init_s[9] > init_s[-1]  # Hip > Ankle > Head physical exploration envelope
    policy = Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=23,
        init_std_per_joint=init_s,
        min_std_per_joint=min_s,
        max_std_per_joint=max_s,
    )
    assert isinstance(policy.actor_obs_normalizer, torch.nn.Identity)
    # Clamping enforces per-joint bounds
    with torch.no_grad():
        policy.log_std.fill_(5.0)
    policy.clamp_log_std_()
    assert torch.allclose(policy.log_std.exp(), torch.tensor(max_s), atol=1e-5)

    # Test PPO with Critic warmup (dynamic EV unfreeze) + Actor LR warmup + KL early stop + save/load
    ppo = Be2ePPO(
        policy=policy,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-4,
        critic_learning_rate=3e-4,
        max_kl=0.015,
        critic_unfreeze_ev=0.99,  # force wait until max cap
        critic_warmup_max_iterations=2,
        actor_warmup_iterations=4,
        device="cpu",
    )
    ppo.init_storage("rl", n, t, obs, (23,))

    actor_w0 = policy.actor[0].weight.detach().clone()
    critic_w0 = policy.critic[0].weight.detach().clone()

    def fill_and_update():
        for _ in range(t):
            ppo.act(obs)
            ppo.process_env_step(obs, torch.ones(n), torch.zeros(n), {})
        ppo.compute_returns(obs)
        return ppo.update()

    # Iter 1: Actor frozen (warmup_iters=1 < 2), Critic updates WITHOUT clipping stall on large returns
    m1 = fill_and_update()
    assert m1["actor_lr"] == 0.0
    assert torch.equal(policy.actor[0].weight, actor_w0)
    assert not torch.equal(policy.critic[0].weight, critic_w0)

    # Iter 2: reaches critic_warmup_max_iterations=2 -> unfreezes with linear LR warmup step 1/4
    m2 = fill_and_update()
    assert math.isclose(m2["actor_lr"], 1e-4 * 0.25, rel_tol=1e-5)
    assert not torch.equal(policy.actor[0].weight, actor_w0)

    # Save/load SplitOptimizer state_dict round-trip
    sd = ppo.optimizer.state_dict()
    ppo.optimizer.load_state_dict(sd)
    assert ppo.optimizer.meta["unfrozen"] is True


def test_torchscript_ball_preview_and_actor_batch_independence():
    scripted_flags = torch.jit.script(BS.compute_ball_flags)
    scripted_prev = torch.jit.script(BS.preview_ball_trajectory)
    pos = torch.tensor([[-2.55, 0.0, 1.8], [3.0, -0.5, 1.5], [-1.0, 0.3, 0.9]])
    vel = torch.tensor([[0.0, 0.0, -1.5], [-12.0, 1.0, 4.0], [10.0, 0.0, 5.0]])
    f_eager = BS.compute_ball_flags(pos, vel)
    f_jit = scripted_flags(pos, vel)
    for a, b in zip(f_eager, f_jit):
        assert torch.equal(a, b)
    p_eager = BS.preview_ball_trajectory(pos, vel)
    p_jit = scripted_prev(pos, vel)
    for k in p_eager:
        assert torch.allclose(p_eager[k].float(), p_jit[k].float(), atol=1e-5)

    # LayerNorm actor TorchScript + batch independence across B=1, 2, 16
    obs = TensorDict({"policy": torch.randn(2, OL.ACTOR_DIM), "critic": torch.randn(2, OL.CRITIC_DIM)}, batch_size=[2])
    policy = Be2eActorCritic(obs=obs, obs_groups={"policy": ["policy"], "critic": ["critic"]}, num_actions=23).eval()
    scripted_actor = torch.jit.script(policy.actor)
    x = torch.randn(16, OL.ACTOR_DIM)
    with torch.inference_mode():
        y16 = scripted_actor(x)
        y1 = torch.cat([scripted_actor(x[i : i + 1]) for i in range(16)], dim=0)
        y2 = torch.cat([scripted_actor(x[i : i + 2]) for i in range(0, 16, 2)], dim=0)
    assert torch.isfinite(y16).all()
    assert torch.allclose(y16, y1, atol=1e-5)
    assert torch.allclose(y16, y2, atol=1e-5)


def test_triton_rk4_exact_parity_and_per_env_feeder():
    from badmintonlab_game.be2e import ball_feeder as BF

    # Per-env max distance sampling respects per-row upper bounds
    rxy = torch.tensor([[-3.5, 0.0]] * 64)
    dmax = torch.cat([torch.full((32,), 0.45), torch.full((32,), 2.40)])
    feed = BF.sample_incoming_feed(rxy, (0.0, 2.80), (1.0, 1.5), (0.8, 1.2), dist_max_per_env=dmax)
    rad = (feed["target"][:, :2] - rxy).norm(dim=-1)
    assert rad[:32].max().item() <= 0.45 + 1e-4
    assert rad[32:].max().item() > 0.80

    # CUDA Triton RK4 kernels match pure-PyTorch reference within 1e-5
    if torch.cuda.is_available():
        pos = torch.randn(256, 3, device="cuda") * 2.0
        pos[:, 2] = pos[:, 2].abs() + 0.5
        vel = torch.randn(256, 3, device="cuda") * 8.0
        ref = BS.preview_ball_trajectory(pos, vel)
        fast = BS.preview_ball_trajectory_fast(pos, vel)
        for k in ref:
            if ref[k].dtype == torch.bool:
                assert torch.equal(ref[k], fast[k]), k
            else:
                assert torch.allclose(ref[k], fast[k], atol=1e-4), k
        st = torch.tensor([[3.5, 0.0, 1.8]], device="cuda").expand(128, 3).contiguous()
        vl = torch.tensor([[-9.0, 0.5, 5.5]], device="cuda").expand(128, 3).contiguous()
        tt = torch.linspace(0.6, 2.0, 128, device="cuda")
        f_trit = BF.flight_position(st, vl, tt, dt=0.04)
        f_cpu = BF.flight_position(st.cpu(), vl.cpu(), tt.cpu(), dt=0.04).cuda()
        assert torch.allclose(f_trit, f_cpu, atol=1e-4)
        ok_t, nz_t = BF._net_clear_incoming(st, vl, dt=0.04, steps=50)
        ok_c, nz_c = BF._net_clear_incoming(st.cpu(), vl.cpu(), dt=0.04, steps=50)
        assert torch.equal(ok_t, ok_c.cuda()) and torch.allclose(nz_t, nz_c.cuda(), atol=1e-4)


def test_phase_joint_power_cost_biomechanics():
    # 4 joints: [knee (130 Nm), right_shoulder (38 Nm), right_elbow (38 Nm), head (7 Nm)]
    rated = torch.tensor([130.0, 38.0, 38.0, 7.0])
    right_arm = torch.tensor([False, True, True, False])

    # 1. Positive mechanical work costs 4x more than negative braking work (neg_work_scale=0.25)
    tau = torch.tensor([[65.0, 0.0, 0.0, 0.0], [65.0, 0.0, 0.0, 0.0]])
    qd = torch.tensor([[4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]])
    swing = torch.tensor([False, False])
    c, w = RW.phase_joint_power_cost(tau, qd, rated, swing, right_arm, neg_work_scale=0.25)
    assert math.isclose(w[0].item(), 260.0, rel_tol=1e-5)
    assert math.isclose(w[1].item(), 65.0, rel_tol=1e-5)
    assert math.isclose(c[0].item() / c[1].item(), 4.0, rel_tol=1e-5)

    # 2. Swing window relaxes right-arm power to 0.15x (preserves smash explosiveness) while idle non-racket is 1.35x
    tau_arm = torch.tensor([[0.0, 19.0, 0.0, 0.0], [0.0, 19.0, 0.0, 0.0]])
    qd_arm = torch.tensor([[0.0, 4.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
    c_arm, _ = RW.phase_joint_power_cost(
        tau_arm, qd_arm, rated, torch.tensor([True, False]), right_arm, swing_arm_scale=0.15
    )
    assert math.isclose(c_arm[0].item() / c_arm[1].item(), 0.15, rel_tol=1e-5)
    tau_leg = torch.tensor([[65.0, 0.0, 0.0, 0.0], [65.0, 0.0, 0.0, 0.0]])
    qd_leg = torch.tensor([[4.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
    c_leg, _ = RW.phase_joint_power_cost(
        tau_leg, qd_leg, rated, torch.tensor([True, False]), right_arm, idle_non_racket_mult=1.35
    )
    assert math.isclose(c_leg[1].item() / c_leg[0].item(), 1.35, rel_tol=1e-5)

    # 3. Dimensionless normalization treats 50%-torque knee and 50%-torque head identically
    tau_eq = torch.tensor([[65.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 3.5]])
    qd_eq = torch.tensor([[4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    c_eq, w_eq = RW.phase_joint_power_cost(tau_eq, qd_eq, rated, torch.tensor([False, False]), right_arm)
    assert math.isclose(c_eq[0].item(), c_eq[1].item(), rel_tol=1e-5)
    assert w_eq[0].item() > w_eq[1].item() * 15.0  # raw Watts reflect physical scale (260 W vs 14 W)

    # 4. Three-phase chase_mask relaxes sprinting legs to 0.35x while idle legs stay 1.35x
    leg_mask = torch.tensor([True, False, False, False])
    c_chase, _ = RW.phase_joint_power_cost(
        tau_leg,
        qd_leg,
        rated,
        torch.tensor([False, False]),
        right_arm,
        chase_mask=torch.tensor([True, False]),
        leg_mask=leg_mask,
        chase_leg_scale=0.35,
        idle_non_racket_mult=1.35,
    )
    assert math.isclose(c_chase[0].item() / c_chase[1].item(), 0.35 / 1.35, rel_tol=1e-5)


def test_stage2c_turbo_elastic_and_head_gimbal_rewards():
    # 1. Chase velocity reward fires ONLY outside radius_floor and rewards fast approach toward anchor
    root_xy = torch.tensor([[-4.0, 0.0], [-4.0, 0.0], [-2.1, 0.0]])
    anchor_xy = torch.tensor([[-2.0, 0.0], [-2.0, 0.0], [-2.0, 0.0]])
    vel_xy = torch.tensor([[3.4, 0.0], [-2.0, 0.0], [3.4, 0.0]])
    active = torch.tensor([True, True, True])
    r_ch = RW.chase_velocity_reward(root_xy, vel_xy, anchor_xy, active, v_target=3.4, radius_floor=0.65, weight=2.5)
    assert math.isclose(r_ch[0].item(), 2.5, rel_tol=1e-5)  # full sprint toward far anchor
    assert r_ch[1].item() < 0.0  # retreating is negative
    assert r_ch[2].item() == 0.0  # inside 0.65 m hitting zone -> masked off!

    # 2. Elastic height deadband gives zero penalty inside crouch band [0.53, 0.65], quadratic outside
    z = torch.tensor([0.48, 0.53, 0.59, 0.65, 0.70])
    hc = RW.elastic_height_cost(z, nominal_z=0.63, band=(0.53, 0.65))
    assert hc[1].item() == 0.0 and hc[2].item() == 0.0 and hc[3].item() == 0.0
    assert math.isclose(hc[0].item(), 0.05**2, rel_tol=1e-5)
    assert math.isclose(hc[4].item(), 0.05**2, rel_tol=1e-5)

    # 3. Soft foot impact excess is strictly zero for elastic strides <= 2.5 BW and clamped on extreme spikes
    forces = torch.tensor([[150.0, 240.0], [450.0, 0.0], [2000.0, 0.0]])
    imp = RW.foot_impact_soft_cost(forces, robot_weight=100.0, bw_thresh=2.5, max_excess=5.0)
    assert imp[0].item() == 0.0  # 1.5 and 2.4 <= 2.5 BW
    assert math.isclose(imp[1].item(), (4.5 - 2.5) ** 2, rel_tol=1e-5)
    assert math.isclose(imp[2].item(), 25.0, rel_tol=1e-5)  # clamped at max_excess=5.0

    # 4. Positive Gaussian elastic reward stays strictly in (0, weight] (zero suicide incentive!)
    pos_r = RW.positive_elastic_reward(torch.tensor([0.0, 1.0, 100.0]), weight=0.45, scale=1.0)
    assert math.isclose(pos_r[0].item(), 0.45, rel_tol=1e-5)
    assert 0.0 < pos_r[1].item() < 0.45 and pos_r[2].item() >= 0.0

    # 4. Head gimbal lock cost
    hq = RW.head_gimbal_cost(
        torch.tensor([[0.0, 0.0], [0.5, -0.5]]),
        torch.tensor([[0.0, 0.0], [2.0, 2.0]]),
        torch.tensor([[0.0, 0.0], [4.0, 0.0]]),
    )
    assert hq[0].item() == 0.0 and hq[1].item() > 1.5

    # 5. Phase-decoupled mechanical power gives 0.0 leg penalty when chase_leg_scale=0.0 during sprint/recovery
    tau = torch.tensor([[50.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    qd = torch.tensor([[4.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    rated = torch.tensor([100.0, 40.0, 40.0])
    leg_m = torch.tensor([True, False, False])
    rarm_m = torch.tensor([False, True, False])
    p_cost, _ = RW.phase_joint_power_cost(
        tau,
        qd,
        rated,
        swing_mask=torch.tensor([False, False]),
        right_arm_mask=rarm_m,
        chase_mask=torch.tensor([True, False]),
        leg_mask=leg_m,
        chase_leg_scale=0.0,
        idle_non_racket_mult=1.65,
    )
    assert p_cost[0].item() == 0.0  # sprinting/recovering legs pay ZERO mechanical power cost!
    assert p_cost[1].item() > 0.0  # standing idle still pays idle power cost!

    # 6. Stratified 4-bucket distance feeder covers near, mid, sprint, and extreme corner shots inside court
    from badmintonlab_game.be2e import ball_feeder as BF

    gen = torch.Generator().manual_seed(7)
    rxy = torch.tensor([[-4.8, -1.6], [-2.0, 1.5]]).repeat(250, 1)  # 500 envs across court
    buckets = ((0.25, 1.20, 0.15), (1.20, 2.20, 0.25), (2.20, 3.30, 0.35), (3.30, 4.50, 0.25))
    feed = BF.sample_incoming_feed(
        rxy,
        dist_range=(0.0, 4.5),
        flight_time_range=(0.85, 1.45),
        hit_height_range=(0.6, 1.6),
        max_req_move_speed=3.5,
        min_time_margin=0.22,
        dist_buckets=buckets,
        generator=gen,
    )
    real_d = (feed["target"][:, :2] - rxy).norm(dim=-1)
    assert ((real_d >= 0.20) & (real_d < 1.25)).float().mean().item() > 0.10
    assert ((real_d >= 2.20) & (real_d < 3.30)).float().mean().item() > 0.25
    assert (real_d >= 3.30).float().mean().item() > 0.18

    # 7. Turn-to-sprint forward bonus, Scheme A tempo jump-smash arc reward, and airborne takeoff reward
    r_crab = RW.chase_velocity_reward(
        torch.tensor([[-4.0, 0.0]]),
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[-1.5, 0.0]]),
        torch.tensor([True]),
        v_target=3.4,
        weight=10.0,
        v_fwd_h=torch.tensor([0.0]),  # sideways crab-shuffle
        turn_boost=0.45,
    )
    r_turn = RW.chase_velocity_reward(
        torch.tensor([[-4.0, 0.0]]),
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[-1.5, 0.0]]),
        torch.tensor([True]),
        v_target=3.4,
        weight=10.0,
        v_fwd_h=torch.tensor([2.0]),  # turned body to sprint forward (+X_heading)
        turn_boost=0.45,
    )
    assert r_turn.item() > r_crab.item() + 2.0

    # Scheme A tempo_arc_match_reward: shot_arc = -1.0 strongly prefers high-point downward smash over slow lob
    r_smash_vs_lob = RW.tempo_arc_match_reward(
        pred_net_z=torch.tensor([1.60, 3.40]),
        pred_t_land=torch.tensor([0.45, 1.30]),
        v_out_z=torch.tensor([-4.0, 5.0]),
        contact_z=torch.tensor([2.05, 1.05]),
        shot_arc=torch.tensor([-1.0, -1.0]),
        net_clear_pred=torch.tensor([True, True]),
        legal_pred=torch.tensor([True, True]),
    )
    assert r_smash_vs_lob[0].item() > r_smash_vs_lob[1].item() + 4.0

    # Near-range jump-smash drills strictly sample 0.15-1.05 m horizontal distance & 1.65-1.95 m height
    js_m = torch.ones(64, dtype=torch.bool)
    feed_js = BF.sample_incoming_feed(
        torch.tensor([[-3.5, 0.0]]).repeat(64, 1),
        dist_range=(0.0, 4.5),
        flight_time_range=(0.90, 1.95),
        hit_height_range=(0.55, 1.65),
        high_intercept_height=(1.65, 1.95),
        jump_smash_drill_mask=js_m,
        generator=torch.Generator().manual_seed(11),
    )
    js_d = (feed_js["target"][:, :2] - torch.tensor([[-3.5, 0.0]])).norm(dim=-1)
    assert (js_d >= 0.14).all() and (js_d <= 1.06).all()
    assert (feed_js["target"][:, 2] >= 1.64).all() and (feed_js["target"][:, 2] <= 1.96).all()

    # Pure target-tracking placement reward (sigma=1.2, w_exp=11.0, w_lin=0.6):
    # exact hit gets +11.0, 3 m lazy center lob loses > 11 pts, wild 5 m miss stays > -3.0 (never discourages contact)
    r_tgt = RW.landing_accuracy_reward(
        pred_land_xy=torch.tensor([[5.8, 2.2], [2.8, 2.2], [0.8, 2.2]]),
        target_land_xy=torch.tensor([[5.8, 2.2], [5.8, 2.2], [5.8, 2.2]]),
        net_clear_pred=torch.tensor([True, True, True]),
        w_exp=11.0,
        w_lin=0.6,
        sigma=1.2,
    )
    assert math.isclose(r_tgt[0].item(), 11.0, abs_tol=1e-5)
    assert r_tgt[0].item() - r_tgt[1].item() > 11.5
    assert r_tgt[2].item() > -3.0

    # Unconditional chase anchor extends past singles lines (-6.70 / ±2.59) while preserving 0.40 m net clearance
    fake_prev = {
        "t105": torch.tensor([0.5, 0.5]),
        "p105": torch.tensor([[-7.0, 2.9, 1.05], [-0.1, -3.5, 1.05]]),
        "t075": torch.tensor([0.7, 0.7]),
        "p075": torch.tensor([[-7.0, 2.9, 0.75], [-0.1, -3.5, 0.75]]),
        "t_land": torch.tensor([1.0, 1.0]),
        "land_p": torch.tensor([[-7.0, 2.9, 0.03], [-0.1, -3.5, 0.03]]),
    }
    _, anc = BS.causal_intercept_anchor(fake_prev)
    assert math.isclose(anc[0, 0].item(), -7.0, abs_tol=1e-5)
    assert math.isclose(anc[0, 1].item(), 2.9, abs_tol=1e-5)
    assert math.isclose(anc[1, 0].item(), -0.40, abs_tol=1e-5)
    assert math.isclose(anc[1, 1].item(), -3.20, abs_tol=1e-5)


def test_stage2c_clean_precision_contract():
    # Strictly contact-coupled airborne score:
    #   0) Low grounded hit after early bunny-hop (1.21 m, 0.67 m) -> 0.0
    #   1) Standing overhead reach (1.75 m, 0.68 m, grounded) -> gentle bridge (0.16)
    #   2) Synchronized rising airborne smash (1.85 m, 0.75 m, both_air) -> strong reward (1.0)
    #   3) Peak airborne jump-smash (1.90 m, 0.82 m, both_air) -> max upside (1.32)
    score, in_air = RW.airborne_contact_score(
        contact_z=torch.tensor([1.21, 1.75, 1.85, 1.90]),
        root_z=torch.tensor([0.67, 0.68, 0.75, 0.82]),
        both_air=torch.tensor([False, False, True, True]),
    )
    assert score[0].item() == 0.0 and not in_air[0].item()
    assert math.isclose(score[1].item(), 0.16, abs_tol=1e-5) and not in_air[1].item()
    assert math.isclose(score[2].item(), 1.0, abs_tol=1e-5) and in_air[2].item()
    assert score[3].item() > 1.30 and in_air[3].item()

    # Unified per_joint_std_bounds profiles cover default, finetune, precision, athletic, and stroke cleanly
    sample_joints = ["Left_Hip_Pitch", "Left_Ankle_Pitch", "Right_Shoulder_Pitch", "AAHead_yaw"]
    for prof in ("default", "finetune", "precision", "athletic", "stroke"):
        i_s, lo_s, hi_s = AC.per_joint_std_bounds(sample_joints, profile=prof)
        assert all(lo < i <= hi for i, lo, hi in zip(i_s, lo_s, hi_s))
        assert i_s[0] >= i_s[1] > i_s[3] and i_s[2] > i_s[3]
    assert (
        AC.per_joint_std_bounds(sample_joints, "precision")[2][0]
        < AC.per_joint_std_bounds(sample_joints, "default")[2][0]
    )

    try:
        from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eHit2CPPOAlgorithmCfg
        from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eHit2CFastEnvCfg
    except ModuleNotFoundError:
        return

    ppo_cfg = Be2eHit2CPPOAlgorithmCfg()
    assert ppo_cfg.entropy_coef <= 0.0002
    assert ppo_cfg.desired_kl <= 0.018 and ppo_cfg.max_kl <= 0.042

    env_cfg = T1Be2eHit2CFastEnvCfg()
    hr = env_cfg.hit_rewards
    assert hr.airborne_contact_bonus == 0.0
    assert env_cfg.hit_curriculum.use_skill_ladder
    assert hr.land_in == 0.0 and hr.miss == 0.0
    assert hr.net_cross >= 5.0 and hr.land_acc_exp >= 16.0 and hr.clawback_cap >= 20.0


def test_struck_face_is_the_side_of_the_racket_plane_the_shuttle_touches():
    normal = torch.tensor([[0.5, 0.0, -0.86], [0.5, 0.0, -0.86], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    offset = torch.tensor([[0.02, 0.0, -0.03], [-0.02, 0.0, 0.03], [0.3, 0.04, 0.1], [0.3, -0.04, 0.1]])
    assert RW.struck_racket_face(offset, normal).tolist() == [RW.FOREHAND, RW.BACKHAND, RW.FOREHAND, RW.BACKHAND]


def _unit_dir(elev_deg: float, heading_deg: float = 0.0) -> list[float]:
    e, h = math.radians(elev_deg), math.radians(heading_deg)
    return [math.cos(e) * math.cos(h), math.cos(e) * math.sin(h), math.sin(e)]


def test_face_court_aim_telemetry_measures_how_far_the_normal_misses_the_opponent_court():
    contact = torch.tensor(
        [
            [-3.0, 0.0, 1.0],  # 2A height, face lifted 20 deg: ray clears the net
            [-3.0, 0.0, 1.0],  # same contact, face flat: ray meets the net (needs ~10 deg up)
            [-3.0, 0.0, 1.0],  # full_nov20_p3200 forehand: face ~60 deg at the floor
            [-0.8, 0.0, 0.9],  # low contact close to the net, face lifted 20 deg: hits the net
            [-1.5, 0.0, 2.2],  # high contact, smash 20 deg down: ray still clears the net
            [-1.0, 0.0, 2.5],  # jump smash 40 deg down from 2.5 m, 1 m from the net
            [-1.0, 0.0, 2.5],  # same contact 70 deg down: into the net
            [-3.0, -2.0, 1.0],  # cross-court lift from the right side toward the far left
            [-3.0, 0.0, 1.0],  # edge-on face pointing sideways
            [-3.0, 0.0, 1.0],  # face turned to the sky (75 deg)
            [-3.0, 0.0, 1.0],  # face pointing back at our own baseline
        ]
    )
    dirs = [
        _unit_dir(20.0),
        _unit_dir(0.0),
        _unit_dir(-60.0),
        _unit_dir(20.0),
        _unit_dir(-20.0),
        _unit_dir(-40.0),
        _unit_dir(-70.0),
        _unit_dir(25.0, 45.0),
        _unit_dir(0.0, 90.0),
        _unit_dir(75.0),
        _unit_dir(20.0, 180.0),
    ]
    normal = torch.tensor(dirs)
    sign = torch.ones(len(dirs), dtype=torch.int8)
    off, elev = RW.face_court_aim(contact, normal, sign, max_up_deg=60.0)
    assert torch.allclose(elev[:3], torch.tensor([20.0, 0.0, -60.0]), atol=1e-3)
    assert off[0] == 0.0 and 8.0 < off[1] < 12.0 and off[2] >= 20.0
    assert off[3] > 16.0  # below the net and close to it: only a steep lift goes over
    assert off[4] == 0.0 and off[5] == 0.0 and off[6] >= 20.0  # smash allowed when it clears the net
    assert off[7] == 0.0
    assert off[8] >= 20.0 and abs(off[9] - 15.0) < 0.02 and off[10] >= 20.0
    # The -X face is judged by its own outward normal: flipping both the normal and the face changes nothing.
    off_bh, _ = RW.face_court_aim(contact, -normal, -sign, max_up_deg=60.0)
    assert torch.allclose(off_bh, off, atol=1e-4)


def test_contact_face_terms_bind_struck_face_to_required_stroke():
    struck = torch.tensor([1, -1, 1, -1, -1], dtype=torch.int8)
    required = torch.tensor([1, 1, -1, -1, -1], dtype=torch.int8)
    serve = torch.tensor([False, False, True, False, False])
    n_t = torch.tensor([[1.0, 0.0, 0.0]]).expand(5, 3)
    axis_x = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    match, err, score, mult = RW.contact_face_terms(struck, required, serve, axis_x, n_t, wrong_face_scale=0.0)
    assert match.tolist() == [True, False, True, True, True]
    # forehand face on the normal; serve judged by the closer face (-X here); backhand -X on the normal; 90 deg off
    assert torch.allclose(err, torch.tensor([0.0, math.pi, 0.0, 0.0, math.pi / 2]), atol=1e-3)
    assert torch.allclose(score[[0, 2, 3]], torch.ones(3), atol=1e-6)
    assert score[1].item() == 0.0  # wrong face: no quality
    assert 0.15 < score[4].item() < 0.30  # right face, 90 deg off the normal: still a slope
    assert mult.tolist() == [1.0, 0.0, 1.0, 1.0, 1.0]
    q = RW.hit_quality_bonus(torch.zeros(5, 2), score, match, center_weight=1.5, normal_weight=2.0)
    assert math.isclose(q[0].item(), 3.5, rel_tol=1e-6) and q[1].item() == 0.0
    assert RW.judged_face(torch.tensor([True, False, True]), torch.tensor([False, False, True])).tolist() == [1, -1, 0]

    try:
        from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eHit2AFastEnvCfg
    except ModuleNotFoundError:
        return
    cfg = T1Be2eHit2AFastEnvCfg()
    hr = cfg.hit_rewards
    assert hr.face_from_latched_side and hr.side_dead_zone_m == 0.0 and hr.forehand_y_bias == 0.0
    assert cfg.hit.lateral_drill_2a and 0.0 < cfg.hit.lateral_drill_min_dist < cfg.hit.receive_dist_start
    assert hr.wrong_face_reward_scale == 0.0 and hr.wrong_face_penalty < 0.0
    assert hr.hit_center_bonus > 0.0 and hr.hit_normal_bonus > 0.0
    assert 45.0 <= hr.face_aim_max_up_deg < 90.0
    assert hr.target_normal_sigma < hr.target_normal_sigma_wide


def test_target_face_normal_is_the_impulse_direction_and_faces_the_ball():
    gen = torch.Generator().manual_seed(3)
    v_in = torch.randn(64, 3, generator=gen) * 4.0
    v_out = torch.randn(64, 3, generator=gen) * 8.0
    n = RW.target_face_normal(v_in, v_out)
    assert torch.allclose(n.norm(dim=-1), torch.ones(64), atol=1e-5)
    # Delta v is along n, so v_out = v_in + j n with j > 0 (the face pushes the shuttle)
    j = ((v_out - v_in) * n).sum(-1)
    assert (j > 0).all() and torch.allclose(v_in + j.unsqueeze(-1) * n, v_out, atol=1e-4)
    # A typical receive: shuttle descending toward the robot, returned high to the far court.
    # The normal faces the incoming shuttle and leans up toward the shot.
    v_in1 = torch.tensor([[-5.0, 0.3, -3.0]])
    v_out1 = torch.tensor([[9.0, 0.0, 6.0]])
    n1 = RW.target_face_normal(v_in1, v_out1)
    assert (n1 * v_in1).sum().item() < 0.0 and n1[0, 0] > 0.0 and n1[0, 2] > 0.0
    # quat_axis_x is the first column of the rotation matrix
    q = torch.nn.functional.normalize(torch.randn(16, 4, generator=gen), dim=-1)
    w, x, y, z = q.unbind(-1)
    col0 = torch.stack((w * w + x * x - y * y - z * z, 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1)
    assert torch.allclose(RW.quat_axis_x(q), col0, atol=1e-5)


def test_target_normal_kernel_has_a_slope_over_the_whole_half_turn():
    ang = torch.deg2rad(torch.arange(0.0, 181.0, 10.0))
    k = RW.target_normal_kernel(ang)
    assert math.isclose(k[0].item(), 1.0, rel_tol=1e-6)
    assert (k[1:] < k[:-1]).all()  # strictly decreasing from 0 to 180 deg
    assert 0.15 < k[9].item() < 0.30  # 90 deg
    assert k[-1].item() < 0.03  # 180 deg (the wrong face turned exactly onto the normal)
    slope = (k[:-1] - k[1:]) / math.radians(10.0)
    assert slope[9:15].min().item() > 0.02  # still learning which way to turn at 90-150 deg

    # Position and orientation must hold together: the wrong face at the ball earns ~1% of the right one
    d = torch.tensor([0.0, 0.0, 0.5, 2.0])
    a = torch.tensor([0.0, math.pi, 0.0, 0.0])
    sc = RW.racket_target_score(d, a)
    assert math.isclose(sc[0].item(), 1.0, rel_tol=1e-6)
    assert sc[1].item() < 0.02 and sc[0] > sc[2] > sc[3] > 0.0


def test_face_approach_rewards_required_face_and_penalizes_opposite_face():
    distance = torch.full((1, 3), 0.20)
    axis_x = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    required = torch.tensor([1, 1, 0], dtype=torch.int8)
    target = torch.tensor([[1.0, 0.0, 0.0]]).expand(3, 3)

    correct, wrong = RW.racket_face_approach_step(distance, axis_x, required, target)
    assert correct[0] > 0.0
    assert wrong[1] > 0.0
    assert torch.count_nonzero(correct[1:]) == 0
    assert torch.count_nonzero(wrong[[0, 2]]) == 0

    penalty = RW.wrong_face_approach_penalty(
        wrong,
        torch.tensor([True, True, False]),
        torch.ones(3, dtype=torch.bool),
        weight=4.0,
        dt=0.02,
    )
    assert penalty[0].item() == 0.0
    assert penalty[1] < 0.0
    assert penalty[2].item() == 0.0
    inactive = RW.wrong_face_approach_penalty(
        wrong, torch.ones(3), torch.zeros(3, dtype=torch.bool), weight=4.0, dt=0.02
    )
    assert torch.count_nonzero(inactive) == 0


def test_wrong_face_approach_survives_out_of_window_and_correct_face_substeps():
    # Two courts each see a near, wrong-face approach. The second substep is outside the
    # window at court 0 (10 m sentinel) and a near, correct-face approach at court 1.
    distance = torch.tensor([[0.20, 0.20], [10.0, 0.20]])
    axis_x = torch.tensor([[[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    required = torch.ones(2, dtype=torch.int8)
    target = torch.tensor([[1.0, 0.0, 0.0]]).expand(2, 3)

    correct, wrong = RW.racket_face_approach_step(distance, axis_x, required, target)
    _, wrong_near = RW.racket_face_approach_step(distance[:1], axis_x[:1], required, target)
    assert correct[0] == 0.0 and correct[1] > 0.0
    torch.testing.assert_close(wrong, wrong_near)
    active = torch.ones(2, dtype=torch.bool)
    assert (RW.wrong_face_approach_penalty(wrong, active, active) < 0.0).all()


def test_contact_center_score_is_one_at_the_head_centre_and_zero_at_the_frame():
    yz = torch.tensor([[0.0, 0.0], [0.035, 0.0], [0.0, 0.10], [0.07, 0.0], [0.08, 0.08], [float("nan"), 0.0]])
    c = RW.contact_center_score(yz, half_y=0.07, half_z=0.10)
    assert torch.allclose(c, torch.tensor([1.0, 0.5, 0.0, 0.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(c, RW.contact_center_score(yz * torch.tensor([-1.0, 1.0])), atol=1e-6)


def test_ideal_return_velocity_lands_on_target_with_the_slowest_launch():
    from badmintonlab_game.be2e import ball_feeder as BF

    hit = torch.tensor([[-3.0, 0.5, 1.05], [-5.5, -1.5, 1.05], [-1.5, 0.0, 1.05]])
    target = torch.tensor([[4.0, -1.0], [5.5, 2.0], [2.5, 0.0]])
    v = BF.ideal_return_velocity(hit, target)
    pv = BS.preview_ball_trajectory(hit, v, dt=0.01, steps=400)
    assert pv["landed"].all() and pv["net_clear"].all()
    assert torch.allclose(pv["land_p"][:, :2], target, atol=0.15)
    # No single flight-time candidate that also lands reaches the target more slowly
    for t in BF.IDEAL_FLIGHT_TIMES:
        land = torch.cat((target, torch.full((3, 1), BS.LANDING_Z)), dim=-1)
        v_t, res = BF.solve_launch(hit, land, torch.full((3,), t), iters=5)
        ok = res <= 0.10
        assert (v.norm(dim=-1)[ok] <= v_t.norm(dim=-1)[ok] + 1e-4).all()
    # An arc command picks the candidate whose net crossing is closest to the commanded height
    net_hi = torch.tensor([4.5, 4.5, float("nan")])
    v_arc = BF.ideal_return_velocity(hit, target, net_hi)
    z_lo = BS.preview_ball_trajectory(hit, v, dt=0.01, steps=400)["net_z_out"]
    z_hi = BS.preview_ball_trajectory(hit, v_arc, dt=0.01, steps=400)["net_z_out"]
    assert (z_hi[:2] > z_lo[:2] + 0.5).all() and torch.allclose(v_arc[2], v[2])


def _mirror(v: torch.Tensor) -> torch.Tensor:
    return v * torch.tensor([1.0, -1.0, 1.0])


def test_forehand_and_its_mirrored_backhand_earn_identical_rewards():
    """Mirror every shot across the robot's sagittal plane: a forehand becomes a backhand and every term pays
    the same. The racket frame mirrors as X' = -M X (the other face), Y' = M Y, Z' = M Z, a proper rotation.
    """
    from badmintonlab_game.be2e import ball_feeder as BF

    gen = torch.Generator().manual_seed(11)
    n = 256
    root = torch.stack((-3.0 + torch.rand(n, generator=gen), torch.zeros(n), torch.full((n,), 0.68)), dim=-1)
    lat = (0.15 + 0.6 * torch.rand(n, generator=gen)) * torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    hit = root + torch.stack((0.3 * torch.rand(n, generator=gen), lat, torch.full((n,), 0.37)), dim=-1)
    v_in = torch.stack(
        (-4.0 - 3.0 * torch.rand(n, generator=gen), torch.randn(n, generator=gen), -3.0 * torch.ones(n)), -1
    )
    target = torch.stack((2.0 + 3.0 * torch.rand(n, generator=gen), 3.6 * torch.rand(n, generator=gen) - 1.8), -1)
    arc = torch.where(torch.rand(n, generator=gen) < 0.5, RW.arc_net_height(torch.rand(n, generator=gen)), float("nan"))

    # Required stroke: ball right of the robot (y_h <= 0, robot facing +x) -> forehand
    fh = (hit[:, 1] - root[:, 1]) <= 0.0
    serve = torch.rand(n, generator=gen) < 0.2

    # Racket state per substep: S substeps, axis and distance
    s_steps = 5
    axis = torch.nn.functional.normalize(torch.randn(s_steps, n, 3, generator=gen), dim=-1)
    width = torch.nn.functional.normalize(torch.cross(axis, torch.randn(s_steps, n, 3, generator=gen), dim=-1), dim=-1)
    dist = 1.2 * torch.rand(s_steps, n, generator=gen)
    best0 = 0.3 * torch.rand(n, generator=gen)
    contact = torch.rand(n, generator=gen) < 0.5
    offset = torch.randn(n, 3, generator=gen) * 0.05
    local_yz = torch.stack(
        ((offset * width[-1]).sum(-1), (offset * torch.cross(axis[-1], width[-1], dim=-1)).sum(-1)), -1
    )

    def terms(hit, v_in, target, arc, fh, axis, width, offset, local_yz):
        v_out = BF.ideal_return_velocity(hit, target, arc)
        n_t = RW.target_face_normal(v_in, v_out)
        face = RW.judged_face(fh, serve)
        step = RW.racket_target_step(dist, axis, face, n_t)
        app, best = RW.best_score_progress(
            torch.ones(n, dtype=torch.bool), step, best0, torch.zeros_like(contact), step
        )
        struck = RW.struck_racket_face(offset, axis[-1])
        required = torch.where(fh, RW.FOREHAND, RW.BACKHAND).to(torch.int8)
        match, err, score, mult = RW.contact_face_terms(struck, required, serve, axis[-1], n_t)
        top, _ = RW.best_score_progress(torch.zeros_like(contact), step, best, contact, score)
        quality = RW.hit_quality_bonus(local_yz, score, match)
        return dict(
            v_out=v_out,
            n_t=n_t,
            face=face,
            step=step,
            app=app,
            struck=struck,
            match=match,
            err=err,
            score=score,
            mult=mult,
            top=top,
            quality=quality,
        )

    a = terms(hit, v_in, target, arc, fh, axis, width, offset, local_yz)
    # Mirror: points and velocities by M, the racket frame by (X, Y) -> (-M X, M Y), required side flips
    b = terms(
        _mirror(hit),
        _mirror(v_in),
        target * torch.tensor([1.0, -1.0]),
        arc,
        ~fh,
        -_mirror(axis),
        _mirror(width),
        _mirror(offset),
        local_yz,
    )
    # Local (y, z) of the shuttle on the mirrored racket is unchanged: (M o).(M Y) = o.Y, (M o).(-M X x M Y) = o.Z
    mz = torch.cross(-_mirror(axis[-1]), _mirror(width[-1]), dim=-1)
    yz_b = torch.stack(((_mirror(offset) * _mirror(width[-1])).sum(-1), (_mirror(offset) * mz).sum(-1)), -1)
    assert torch.allclose(yz_b, local_yz, atol=1e-6)

    assert torch.allclose(b["v_out"], _mirror(a["v_out"]), atol=1e-3)
    assert torch.allclose(b["n_t"], _mirror(a["n_t"]), atol=1e-4)
    assert torch.equal(b["face"], -a["face"]) and torch.equal(b["struck"], -a["struck"])
    assert torch.equal(b["match"], a["match"]) and torch.equal(b["mult"], a["mult"])
    for key in ("step", "app", "err", "score", "top", "quality"):
        assert torch.allclose(b[key], a[key], atol=1e-4), key
    # Both strokes are actually exercised, with and without the arc command
    assert fh.any() and (~fh).any() and torch.isnan(arc).any() and (~torch.isnan(arc)).any()
    assert a["match"].any() and (~a["match"]).any() and (a["app"] > 0).any()


def test_per_env_skill_ladder_and_anti_forgetting_replay():
    from badmintonlab_game.be2e import ball_feeder as BF
    from badmintonlab_game.be2e.skill_ladder import PerEnvSkillLadder, SkillLadderCfg

    ladder = PerEnvSkillLadder(1, "cpu", cfg=SkillLadderCfg(replay_prob=0.0))
    ids = torch.tensor([0])

    def attempt(**overrides):
        ladder.sample_episode_levels(ids)
        values = dict(
            net_clear=True,
            missed=False,
            fault=False,
            fallen=False,
            land_err=0.5,
            peak_speed=2.15,
            contact_y_h=-0.30,
            contact_yaw_abs=0.30,
            contact_face_nx=0.85,
            arc_command=-0.8,
            actual_net_z=1.76,
            flight_s=0.54,
            uses_tempo_arc=True,
            chase_initial_dist=2.4,
            chase_progress=1.2,
            rally_complete=True,
        )
        values.update(overrides)
        return bool(
            ladder.update(
                ids,
                **{key: value if key == "uses_tempo_arc" else torch.tensor([value]) for key, value in values.items()},
            )[0]
        )

    assert not attempt(contact_face_nx=-0.80)
    assert attempt() and ladder.level.item() == 0
    assert attempt() and ladder.level.item() == 0
    saved = ladder.state_dict()
    ladder.load_state_dict(saved)
    assert attempt(contact_y_h=0.35, contact_face_nx=-0.85) and ladder.level.item() == 1
    assert not attempt(actual_net_z=3.44)
    assert not attempt(flight_s=1.26)
    assert attempt() and ladder.level.item() == 1
    assert attempt(arc_command=0.8, actual_net_z=3.44, flight_s=1.26) and ladder.level.item() == 2
    assert not attempt(chase_progress=0.10)
    assert not attempt(peak_speed=1.70)
    assert attempt() and ladder.level.item() == 3
    assert attempt(chase_initial_dist=3.4, chase_progress=1.5, peak_speed=2.4) and ladder.level.item() == 4
    assert not attempt(rally_complete=False)
    assert not attempt(fallen=True)
    assert ladder.catastrophic_failures.item() == 1 and ladder.level.item() == 4

    # Replay updates telemetry but leaves evidence, streak and mastery unchanged.
    ladder.cfg = SkillLadderCfg(replay_prob=1.0)
    previous_streak = ladder.fail_streak.clone()
    assert not attempt(missed=True)
    assert ladder.is_replay.item() and ladder.level.item() == 4
    assert torch.equal(ladder.fail_streak, previous_streak)

    # Ball feeder respects per-env [dist_min_per_env, dist_max_per_env] strictly
    rxy = torch.tensor([[-3.5, 0.0]]).repeat(64, 1)
    d_lo = torch.cat([torch.full((32,), 0.30), torch.full((32,), 3.20)])
    d_hi = torch.cat([torch.full((32,), 1.20), torch.full((32,), 4.30)])
    feed = BF.sample_incoming_feed(
        rxy,
        dist_range=(0.0, 4.5),
        flight_time_range=(0.90, 1.95),
        hit_height_range=(0.55, 1.72),
        dist_min_per_env=d_lo,
        dist_max_per_env=d_hi,
        generator=torch.Generator().manual_seed(9),
    )
    fd = (feed["target"][:, :2] - rxy).norm(dim=-1)
    assert fd[:32].mean().item() < 1.25 and fd[32:].mean().item() > 3.00


def test_fault_settles_signed_shot_ledger_once():
    from badmintonlab_game.be2e import rewards as rw

    paid = torch.tensor([10.0, -2.0, 4.0])
    event, remaining = rw.settle_shot_fault(torch.tensor([True, True, False]), paid, -5.0)
    torch.testing.assert_close(paid + event, torch.tensor([-5.0, -5.0, 4.0]))
    torch.testing.assert_close(remaining, torch.tensor([0.0, 0.0, 4.0]))
    next_event, _ = rw.settle_shot_fault(torch.zeros(3, dtype=torch.bool), remaining, -5.0)
    assert not next_event.any()


def test_stage3_ppo_uses_elapsed_time_and_substep_reward_order():
    obs = TensorDict({"policy": torch.randn(3, 8), "critic": torch.randn(3, 8)}, batch_size=[3])
    policy = Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=2,
        actor_hidden_dims=(16,),
        critic_hidden_dims=(16,),
    )
    gamma, lam = 0.985, 0.95
    ppo = Be2ePPO(policy=policy, gamma=gamma, lam=lam, num_mini_batches=1, device="cpu")
    ppo.init_storage("rl", 3, 2, obs, (2,))
    terminal = obs.clone()
    terminal["critic"] += 0.4
    terminal_value = float(policy.evaluate(terminal)[1, 0])
    with torch.no_grad():
        ppo.act(obs)
        first = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 99.0, 99.0, 99.0], [3.0, 0.0, 0.0, 0.0, 0.0]])
        ppo.process_env_step(
            obs,
            first.sum(1),
            torch.tensor([0, 1, 1]),
            {
                "stage3_substep_rewards": first,
                "stage3_transition_steps": torch.tensor([5, 2, 1]),
                "stage3_step_seconds": 0.02,
                "time_outs": torch.tensor([False, True, False]),
                "terminal_obs": terminal,
            },
        )
        next_obs = obs.clone()
        next_obs["critic"] *= 1.7
        ppo.act(next_obs)
        second = torch.zeros((3, 10))
        second[:, 9] = 1.0
        ppo.process_env_step(
            next_obs,
            second.sum(1),
            torch.zeros(3, dtype=torch.long),
            {
                "stage3_substep_rewards": second,
                "stage3_transition_steps": torch.full((3,), 10),
                "stage3_step_seconds": 0.02,
            },
        )
        last = policy.evaluate(terminal)
        ppo._compute_rollout_returns(last, normalize_advantage=False)
    v1 = ppo.storage.values[1, :, 0]
    r1 = gamma**0.9 + gamma * last[:, 0]
    r0_continue = gamma**0.1 + gamma**0.5 * (v1[0] + lam**0.5 * (r1[0] - v1[0]))
    expected = torch.stack((r0_continue, torch.tensor(2 * gamma**0.1 + gamma**0.2 * terminal_value), torch.tensor(3.0)))
    torch.testing.assert_close(ppo.storage.returns[0, :, 0], expected)
    torch.testing.assert_close(ppo.storage.returns[1, :, 0], r1)


def test_racket_ready_kernel_keeps_gradient_at_official_hanging_pose():
    """Wide+narrow ready bell stays steep at the official hanging pose where a narrow bell is flat."""
    hanging = {
        "Right_Shoulder_Pitch": 0.20,
        "Right_Shoulder_Roll": 1.30,
        "Right_Elbow_Pitch": 0.00,
        "Right_Elbow_Yaw": 0.50,
    }
    names = sorted(RW.RACKET_READY_RIGHT_ARM)
    q_hang = torch.tensor([hanging[n] for n in names], dtype=torch.float64, requires_grad=True)
    q_ready = torch.tensor([RW.RACKET_READY_RIGHT_ARM[n] for n in names], dtype=torch.float64)

    mse = (q_hang - q_ready).square().mean()
    narrow_val = RW.gauss(mse, 0.30).item()
    dual_val = RW.racket_ready_kernel(mse, sigma=0.25, sigma_wide=1.10)
    dual_val.backward()

    assert narrow_val < 0.005  # Single narrow bell is virtually flat at the hanging pose
    assert 0.30 < dual_val.item() < 0.40
    assert q_hang.grad.norm().item() > 0.20  # Strong non-zero pull toward lifted ready pose
    # Monotonicity from 0 error to far away, peaking at 1.0
    grid = torch.linspace(0.0, 1.5, 16).square()
    vals = RW.racket_ready_kernel(grid)
    assert abs(vals[0].item() - 1.0) < 1e-6
    assert torch.all(vals[:-1] > vals[1:])


def test_stage2_arm_guard_reward_gates_serve_swing_and_fall():
    """Stage 2 arm guard pays when ready outside serve/swing windows, stays zero during serve/swing, and lifts hanging arms."""
    hanging = {
        "Right_Shoulder_Pitch": 0.20,
        "Right_Shoulder_Roll": 1.30,
        "Right_Elbow_Pitch": 0.00,
        "Right_Elbow_Yaw": 0.50,
    }
    names = sorted(RW.RACKET_READY_RIGHT_ARM)
    q_hang = torch.tensor([hanging[n] for n in names], dtype=torch.float64)
    q_ready = torch.tensor([RW.RACKET_READY_RIGHT_ARM[n] for n in names], dtype=torch.float64)
    hang_err_sq = (q_hang - q_ready).square().mean()

    # Cases:
    # 0: ready, upright, no incoming ball -> full weight (0.35)
    # 1: ready, serve drop active (ball_inc & is_serve) -> 0.0
    # 2: ready, pre-swing window (ball_inc & t_pred_hit < 0.45) -> 0.0
    # 3: ready, post-contact follow-through (has_contact & 0 <= dt_hit <= 0.55) -> 0.0
    # 4: ready, fallen -> 0.0
    # 5: ready, large tilt (>= 0.55 rad) -> 0.0
    # 6: ready, post-hit recovery (has_contact & dt_hit > 0.55 & ~ball_inc) -> full weight
    # 7: ready, far chase (ball_inc & ~is_serve & t_pred_hit >= 0.45) -> full weight
    # 8: hanging pose, active & upright -> strictly in (0, weight)
    n = 9
    arm_err_sq = torch.zeros(n, dtype=torch.float64)
    arm_err_sq[8] = hang_err_sq
    tilt = torch.zeros(n, dtype=torch.float64)
    tilt[5] = 0.60
    fallen = torch.zeros(n, dtype=torch.bool)
    fallen[4] = True
    ball_inc = torch.tensor([False, True, True, False, False, False, False, True, False])
    is_serve = torch.tensor([False, True, False, False, False, False, False, False, False])
    t_pred_hit = torch.tensor([1.0, 0.8, 0.30, 1.0, 1.0, 1.0, 1.0, 0.75, 1.0], dtype=torch.float64)
    has_contact = torch.tensor([False, False, False, True, False, False, True, False, False])
    dt_hit = torch.tensor([-1.0, -1.0, -1.0, 0.25, -1.0, -1.0, 0.70, -1.0, -1.0], dtype=torch.float64)

    rew = RW.stage2_arm_guard_reward(
        arm_err_sq,
        tilt,
        fallen,
        ball_inc,
        is_serve,
        t_pred_hit,
        has_contact,
        dt_hit,
        weight=0.35,
    )
    assert rew[0].item() == pytest.approx(0.35)
    for idx in (1, 2, 3, 4, 5):
        assert rew[idx].item() == pytest.approx(0.0), f"expected zero at case {idx}"
    assert rew[6].item() == pytest.approx(0.35)
    assert rew[7].item() == pytest.approx(0.35)
    assert 0.08 < rew[8].item() < 0.16

    # Non-trivial positive gradient pulling hanging pose toward RACKET_READY_RIGHT_ARM
    q_var = q_hang.clone().requires_grad_(True)
    err_sq = (q_var - q_ready).square().mean().unsqueeze(0)
    r_hang = RW.stage2_arm_guard_reward(
        err_sq,
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool),
        torch.ones(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1,), -1.0, dtype=torch.float64),
        weight=0.35,
    )
    r_hang.sum().backward()
    assert q_var.grad.norm().item() > 0.05


def test_predict_intercept_at_height_accuracy_and_parity():
    pos = torch.tensor(
        [
            [4.5, 0.3, 0.90],  # rising high clear crossing 1.65 m and 1.05 m
            [-2.55, 0.0, 2.20],  # official serve drop
            [4.0, -0.4, 0.80],  # low rising shot whose apex (~1.1 m) stays below target_z=1.65 m
            [-2.0, 0.2, 0.70],  # already below target_z and descending -> t_imp == 0
            [-2.5, 0.0, 0.90],  # outgoing smash / drive crossing net and landing in opponent court
        ]
    )
    vel = torch.tensor(
        [
            [-15.0, -0.5, 16.0],
            [0.0, 0.0, 0.0],
            [-10.0, 0.2, 3.0],
            [-1.0, 0.0, -4.0],
            [18.0, 0.2, 8.0],
        ]
    )
    target_z = torch.tensor([1.65, 1.05, 1.65, 1.05, 1.40])

    pred = BS.predict_intercept_at_height(pos, vel, target_z)
    ref = BS.predict_intercept_at_height(pos, vel, target_z, dt=0.001, steps=3000)
    assert (pred["p_imp"] - ref["p_imp"]).norm(dim=-1).max().item() < 0.002
    assert (pred["t_imp"] - ref["t_imp"]).abs().max().item() < 0.002
    assert (pred["land_p"] - ref["land_p"]).norm(dim=-1).max().item() < 0.002
    assert (pred["t_land"] - ref["t_land"]).abs().max().item() < 0.002

    assert pred["reached_target"].tolist() == [True, True, False, True, True]
    # Low rising shot whose apex stays below target_z falls back to apex (t_imp == t_peak > 0)
    assert pred["t_peak"][2].item() > 0.05
    torch.testing.assert_close(pred["t_imp"][2], pred["t_peak"][2])
    torch.testing.assert_close(pred["p_imp"][2], pred["peak_p"][2])
    # Already below descending -> immediate intercept (t_imp == 0)
    assert pred["t_imp"][3].item() == 0.0
    torch.testing.assert_close(pred["p_imp"][3], pos[3])
    # Outgoing drive clears net and lands in opponent half
    assert bool(pred["net_clear"][4]) and bool(pred["land_in_opp"][4])

    # Exact match against preview_ball_trajectory at 1.40 / 1.05 / 0.75 for descending crossings
    for h_val, p_key, t_key in ((1.40, "p14", "t14"), (1.05, "p105", "t105"), (0.75, "p075", "t075")):
        tz_h = torch.full((pos.shape[0],), h_val)
        pv = BS.preview_ball_trajectory(pos, vel, dt=0.03, steps=100)
        ih = BS.predict_intercept_at_height(pos, vel, tz_h, dt=0.03, steps=100)
        crossed_mask = ih["reached_target"]
        torch.testing.assert_close(ih["p_imp"][crossed_mask], pv[p_key][crossed_mask], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ih["t_imp"][crossed_mask], pv[t_key][crossed_mask], atol=1e-5, rtol=1e-5)

    # TorchScript batched-reduction export matches sequential reference identically
    scripted = torch.jit.script(BS.predict_intercept_at_height_export)
    eager_exp = BS.predict_intercept_at_height_export(pos, vel, target_z)
    jit_exp = scripted(pos, vel, target_z)
    for out in (eager_exp, jit_exp):
        for k, val in pred.items():
            if val.dtype == torch.bool:
                assert torch.equal(out[k], val), k
            else:
                torch.testing.assert_close(out[k], val, atol=2e-5, rtol=2e-5, msg=k)

    # CUDA Triton kernel matches pure-PyTorch reference across randomized states
    if torch.cuda.is_available():
        gen = torch.Generator(device="cuda").manual_seed(17)
        c_pos = torch.empty((256, 3), device="cuda")
        c_pos[:, 0].uniform_(-5.0, 5.0, generator=gen)
        c_pos[:, 1].uniform_(-2.5, 2.5, generator=gen)
        c_pos[:, 2].uniform_(0.2, 3.0, generator=gen)
        c_vel = torch.empty((256, 3), device="cuda")
        c_vel[:, 0].uniform_(-18.0, 18.0, generator=gen)
        c_vel[:, 1].uniform_(-6.0, 6.0, generator=gen)
        c_vel[:, 2].uniform_(-8.0, 16.0, generator=gen)
        c_tz = torch.empty((256,), device="cuda").uniform_(0.60, 1.85, generator=gen)

        c_ref = BS.predict_intercept_at_height(c_pos, c_vel, c_tz)
        c_fast = BS.predict_intercept_at_height_fast(c_pos, c_vel, c_tz)
        for k, val in c_ref.items():
            if val.dtype == torch.bool:
                assert torch.equal(c_fast[k], val), k
            else:
                torch.testing.assert_close(c_fast[k], val, atol=1e-4, rtol=1e-4, msg=k)
