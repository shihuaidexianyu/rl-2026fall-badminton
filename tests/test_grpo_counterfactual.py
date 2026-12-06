"""Offline unit tests for vectorized Critic-Free GRPO counterfactual primitives and invariants."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from badmintonlab_game.be2e.fast_delay_buffer import FastDelayBuffer
from badmintonlab_game.be2e_v2.ready_anchor import (
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    UPPER_JOINT_INDICES,
)
from badmintonlab_game.be2e_v3 import (
    E2E_ACTION_DIM,
    RAW_OBS_DIM,
    V3EndToEndGRUCore,
    V3PrivilegedCritic,
    export_v3_torchscript,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.failure_rewind import (
    FailureCasePool,
    FailureRewindRing,
    RewindRecord,
    ar1_sequence_kl,
    ar1_sequence_log_prob,
    capture_court_state,
    compute_grpo_group_advantages,
    gaussian_log_prob,
    restore_court_state,
    restore_court_states_batch,
    sample_ar1_clipped_gaussian,
    warmup_gru_hidden,
    warmup_gru_hidden_batch,
)
from badmintonlab_game.be2e_v3.grpo_counterfactual import (
    GrpoCounterfactualConfig,
    build_branch_exploration_plan,
    score_grpo_branch_returns,
    update_actor_grpo_critic_free,
)


def _make_fake_base(batch_size: int = 4, *, history_len: int = 3) -> SimpleNamespace:
    origins = torch.stack(
        [torch.tensor([10.0 * (i + 1), 0.0, 1.0]) for i in range(batch_size)],
        dim=0,
    )

    def _mk_asset(offset: float) -> SimpleNamespace:
        root = torch.full((batch_size, 13), offset)
        root[:, :3] += origins
        data = SimpleNamespace(
            root_state_w=root,
            joint_pos=torch.full((batch_size, 3), offset + 1.0),
            joint_vel=torch.full((batch_size, 3), offset + 2.0),
            joint_pos_target=torch.full((batch_size, 3), offset + 3.0),
            joint_vel_target=torch.full((batch_size, 3), offset + 4.0),
            joint_effort_target=torch.full((batch_size, 3), offset + 5.0),
        )
        delay = FastDelayBuffer(history_length=history_len, batch_size=batch_size, device="cpu")
        delay.set_time_lag(torch.arange(batch_size) % (history_len + 1))
        asset = SimpleNamespace(
            data=data,
            actuators={"legs": SimpleNamespace(positions_delay_buffer=delay)},
        )

        def ids(env_ids):
            return torch.arange(batch_size) if env_ids is None else env_ids

        asset.write_root_state_to_sim = lambda x, env_ids=None: data.root_state_w.__setitem__(ids(env_ids), x)
        asset.write_joint_state_to_sim = lambda q, v, env_ids=None: (
            data.joint_pos.__setitem__(ids(env_ids), q),
            data.joint_vel.__setitem__(ids(env_ids), v),
        )
        asset.set_joint_position_target = lambda x, env_ids=None: data.joint_pos_target.__setitem__(ids(env_ids), x)
        asset.set_joint_velocity_target = lambda x, env_ids=None: data.joint_vel_target.__setitem__(ids(env_ids), x)
        asset.set_joint_effort_target = lambda x, env_ids=None: data.joint_effort_target.__setitem__(ids(env_ids), x)
        return asset

    robots = (_mk_asset(1.0), _mk_asset(10.0))
    shuttle = _mk_asset(20.0)
    shuttle.actuators = {}
    sensor_data = SimpleNamespace(
        net_forces_w=torch.randn(batch_size, 1, 3),
        net_forces_w_history=torch.randn(batch_size, 4, 1, 3),
        force_matrix_w=torch.randn(batch_size, 1, 1, 3),
        force_matrix_w_history=torch.randn(batch_size, 4, 1, 1, 3),
    )
    return SimpleNamespace(
        num_envs=batch_size,
        device=torch.device("cpu"),
        _robots=robots,
        _shuttle=shuttle,
        scene=SimpleNamespace(
            env_origins=origins,
            sensors={"racket": SimpleNamespace(_data=sensor_data)},
            write_data_to_sim=lambda: (_ for _ in ()).throw(AssertionError("must not consume delays")),
        ),
        sim=SimpleNamespace(forward=lambda: None, reset=lambda *, soft=False: None),
        action_manager=SimpleNamespace(
            _action=torch.randn(batch_size, 6),
            _prev_action=torch.randn(batch_size, 6),
            _terms={
                "player_0": SimpleNamespace(
                    _raw_actions=torch.randn(batch_size, 3), _processed_actions=torch.randn(batch_size, 3)
                )
            },
        ),
        _sim_step_counter=17,
        common_step_counter=3,
        episode_length_buf=torch.arange(batch_size),
        reset_terminated=torch.zeros(batch_size, dtype=torch.bool),
        reset_time_outs=torch.zeros(batch_size, dtype=torch.bool),
        reset_buf=torch.zeros(batch_size, dtype=torch.bool),
        just_hit=torch.zeros((batch_size, 2), dtype=torch.bool),
        initial_hitter=torch.zeros(batch_size, dtype=torch.long),
        next_hitter=torch.ones(batch_size, dtype=torch.long),
        hit_count=torch.zeros((batch_size, 2), dtype=torch.long),
        last_hitter=torch.full((batch_size,), -1, dtype=torch.long),
        rally_resolved=torch.zeros(batch_size, dtype=torch.bool),
        rally_just_resolved=torch.zeros(batch_size, dtype=torch.bool),
        rally_loser=torch.full((batch_size,), -1, dtype=torch.long),
        _in_contact=torch.zeros((batch_size, 2), dtype=torch.bool),
        serve_height_fault=torch.zeros(batch_size, dtype=torch.bool),
        serve_contact=torch.zeros((batch_size, 2), dtype=torch.bool),
        serve_legal=torch.zeros((batch_size, 2), dtype=torch.bool),
        double_hit_fault=torch.zeros(batch_size, dtype=torch.bool),
        shuttle_landed=torch.zeros(batch_size, dtype=torch.bool),
        prev_shuttle_pos_w=origins + torch.randn(batch_size, 3),
        curr_shuttle_pos_w=origins + torch.randn(batch_size, 3),
        net_fault=torch.zeros(batch_size, dtype=torch.bool),
        out_fault=torch.zeros(batch_size, dtype=torch.bool),
        outgoing_eval_step=torch.zeros((batch_size, 2), dtype=torch.long),
    )


def test_restore_court_states_batch_rotates_heterogeneous_delay_pointers_bit_exact() -> None:
    """Snapshots captured at different FastDelayBuffer._pointer values must replay bit-identically."""
    torch.manual_seed(11)
    # Create 4 single-court snapshots captured at different push counts (0, 2, 5, 7 -> pointers -1, 1, 0, 2)
    snapshots = []
    push_counts = (0, 2, 5, 7)
    lags = (2, 1, 3, 2)
    for idx, (n_push, lag) in enumerate(zip(push_counts, lags, strict=True)):
        src = _make_fake_base(batch_size=1, history_len=3)
        delay = src._robots[0].actuators["legs"].positions_delay_buffer
        delay.set_time_lag(torch.tensor([lag]))
        for step in range(n_push):
            delay.compute(torch.full((1, 3), float(idx * 100 + step + 1)))
        snapshots.append(capture_court_state(src, torch.tensor([0])))

    # Reference outputs: restore each snapshot individually into a 1-court env and step 6 times
    future_cmds = [torch.randn(4, 3) for _ in range(6)]
    expected_per_court = []
    for idx, snap in enumerate(snapshots):
        ref_env = _make_fake_base(batch_size=1, history_len=3)
        restore_court_state(ref_env, snap, court_ids=torch.tensor([0]), reset_sim=True)
        ref_delay = ref_env._robots[0].actuators["legs"].positions_delay_buffer
        outs = [ref_delay.compute(cmd[idx : idx + 1]) for cmd in future_cmds]
        expected_per_court.append(torch.cat(outs, dim=0))  # [6, 3]

    # Batched restore into 4 courts simultaneously
    batched = _make_fake_base(batch_size=4, history_len=3)
    restore_court_states_batch(batched, snapshots, torch.arange(4), reset_sim=True)
    b_delay = batched._robots[0].actuators["legs"].positions_delay_buffer
    actual_steps = [b_delay.compute(cmd) for cmd in future_cmds]  # 6 x [4, 3]
    for idx in range(4):
        actual_c = torch.stack([s[idx] for s in actual_steps], dim=0)
        assert torch.equal(actual_c, expected_per_court[idx]), f"Delay mismatch on court {idx}"


def test_warmup_gru_hidden_batch_matches_online_rollout_and_updates_on_weight_change() -> None:
    torch.manual_seed(3)
    actor = V3EndToEndGRUCore(hidden_dim=64).eval()
    base = _make_fake_base(batch_size=2)
    ring = FailureRewindRing(capacity=20)

    # Simulate 14 steps with a rally reset at step 4 on court 0
    h = torch.zeros(2, 64)
    last_a = torch.zeros(2, E2E_ACTION_DIM)
    saved_h_at_step_10 = None
    for t in range(14):
        raw = torch.randn(2, RAW_OBS_DIM)
        raw[:, 0] = torch.tensor([0.0, 1.0])
        rst = torch.tensor([t == 0 or t == 4, t == 0], dtype=torch.bool)
        raw[:, 114] = rst.float()
        if t == 10:
            saved_h_at_step_10 = h.clone()
        la_in = torch.where(rst.unsqueeze(-1), torch.zeros_like(last_a), last_a)
        h_in = torch.where(rst.unsqueeze(-1), torch.zeros_like(h), h)
        feats, _ = preprocess_raw_115_to_140(raw, la_in)
        mu, h_next, _ = actor.step_features(feats, h_in, rst)
        ring.append(
            RewindRecord(
                state=capture_court_state(base),
                action_both=torch.zeros(2, 2, E2E_ACTION_DIM),
                learner_h=h_in,
                learner_last_a=la_in,
                ref_h=h_in * 0.5,
                court_reset=rst,
                court_fell=torch.zeros(2, 2, dtype=torch.bool),
                min_racket_distance=torch.full((2,), 9.9),
                learner_raw_obs=raw,
            )
        )
        h = h_next.detach()
        last_a = mu.detach()

    # Window starts at step 10 (length = 4); court 0 had reset at step 4 (6 steps before step 10),
    # so prefix_steps=10 captures the exact rally start -> burned-in h MUST match online h to 1e-5!
    case0 = ring.make_case(
        0,
        4,
        case_id="c0",
        learner_side=0,
        opponent_group="v2",
        failure_kind="out",
        source_court=0,
        source_iteration=1,
        source_step=13,
        window_kind="opponent_hit",
        learner_contact_offset=1,
        prefix_steps=10,
    )
    assert case0 is not None
    assert case0.pre_obs_raw is not None
    assert case0.pre_obs_raw.shape == (6, RAW_OBS_DIM)  # Truncated cleanly at rally reset step 4!
    assert bool(case0.pre_resets[0])

    h_single = warmup_gru_hidden(
        actor,
        case0.pre_obs_raw,
        case0.pre_last_a,
        case0.pre_resets,
        start_reset=bool(case0.court_reset[0]),
        fallback_h=torch.zeros(1, 64),
    )
    assert saved_h_at_step_10 is not None
    assert torch.allclose(h_single[0], saved_h_at_step_10[0], atol=1e-5)

    # Legacy case without prefix falls back cleanly; start_reset=True yields zeros
    case_legacy = case0.to(torch.device("cpu"))
    case_legacy.case_id = "c_legacy"
    case_legacy.pre_obs_raw = None
    case_reset = case0.to(torch.device("cpu"))
    case_reset.case_id = "c_reset"
    case_reset.court_reset = torch.tensor([True])

    h_batch = warmup_gru_hidden_batch(actor, [case0, case_legacy, case_reset], torch.device("cpu"))
    assert torch.allclose(h_batch[0], h_single[0], atol=1e-6)
    assert torch.equal(h_batch[1], case_legacy.learner_h[0])
    assert torch.equal(h_batch[2], torch.zeros(64))

    # Mutating actor weights changes burned-in h (preventing stale hidden-state mismatch!)
    with torch.no_grad():
        actor.gru_cell.bias_hh.add_(0.25)
    h_updated = warmup_gru_hidden_batch(actor, [case0], torch.device("cpu"))
    assert (h_updated[0] - h_single[0]).abs().max().item() > 1e-2


def test_ar1_exact_log_prob_ratio_one_kl_zero_iid_equivalence_and_mc_kl() -> None:
    torch.manual_seed(19)
    t_len, b_sz, a_dim = 16, 4, 10
    active_idx = torch.arange(8, dtype=torch.long)
    mu_old = torch.randn(t_len, b_sz, a_dim) * 0.5
    std_act = torch.linspace(0.02, 0.08, 8).unsqueeze(0).expand(b_sz, 8)
    rho = torch.tensor([0.0, 0.5, 0.80, 0.95])
    resets = torch.zeros((t_len, b_sz), dtype=torch.bool)
    resets[0] = True
    resets[7, 2] = True
    mask = torch.ones((t_len, b_sz), dtype=torch.bool)
    mask[12:, 3] = False

    prev_eps = torch.zeros(b_sz, 8)
    latents = []
    step_logps = []
    for t in range(t_len):
        is_init = resets[t] | (torch.zeros(b_sz, dtype=torch.bool) if t == 0 else (~mask[t - 1]))
        lat, ex, lp, prev_eps = sample_ar1_clipped_gaussian(mu_old[t], std_act, active_idx, prev_eps, rho, is_init)
        assert torch.all(ex.abs() <= 6.0)
        latents.append(lat)
        step_logps.append(lp)
    lat_seq = torch.stack(latents, dim=0)
    old_lp = torch.stack(step_logps, dim=0)

    # 1. Exact ratio == 1.0 at mu_new == mu_old
    new_lp = ar1_sequence_log_prob(lat_seq[..., active_idx], mu_old[..., active_idx], std_act, rho, resets, mask=mask)
    assert torch.allclose(new_lp[mask], old_lp[mask], atol=1e-5, rtol=1e-5)

    # 2. Exact equivalence to i.i.d. gaussian_log_prob when rho == 0 (column 0)
    iid_lp = gaussian_log_prob(lat_seq[:, 0, active_idx], mu_old[:, 0, active_idx], std_act[0])
    assert torch.allclose(new_lp[:, 0], iid_lp, atol=1e-5)

    # 3. Exact analytical KL == 0 at mu_new == mu_old
    kl_zero = ar1_sequence_kl(mu_old[..., active_idx], mu_old[..., active_idx], std_act, rho, resets, mask=mask)
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero), atol=1e-7)

    # 4. Monte Carlo verification of analytical AR(1) KL across 4000 sequences
    n_mc = 4000
    t_mc = 6
    d_mc = 3
    std_mc = torch.tensor([0.04, 0.06, 0.05]).unsqueeze(0).expand(n_mc, d_mc)
    rho_mc = torch.full((n_mc,), 0.80)
    rst_mc = torch.zeros((t_mc, n_mc), dtype=torch.bool)
    rst_mc[0] = True
    mu0 = torch.zeros(t_mc, n_mc, d_mc)
    delta = torch.linspace(0.01, 0.03, t_mc).view(t_mc, 1, 1).expand(t_mc, n_mc, d_mc)
    mu1 = mu0 + delta
    act_mc_idx = torch.arange(d_mc)
    pe = torch.zeros(n_mc, d_mc)
    acts_mc = []
    for t in range(t_mc):
        lat, _, _, pe = sample_ar1_clipped_gaussian(mu0[t], std_mc, act_mc_idx, pe, rho_mc, rst_mc[t])
        acts_mc.append(lat)
    acts_mc_t = torch.stack(acts_mc, dim=0)
    lp0 = ar1_sequence_log_prob(acts_mc_t, mu0, std_mc, rho_mc, rst_mc)
    lp1 = ar1_sequence_log_prob(acts_mc_t, mu1, std_mc, rho_mc, rst_mc)
    mc_kl = float((lp0 - lp1).sum(dim=0).mean().item())
    exact_kl = float(ar1_sequence_kl(mu0, mu1, std_mc, rho_mc, rst_mc).sum(dim=0).mean().item())
    assert abs(mc_kl - exact_kl) < 0.05 * max(1.0, exact_kl)

    # 5. Gradient along a positive correlated drift aligns positively with drift direction
    drift_mu = torch.zeros(t_mc, 1, d_mc, requires_grad=True)
    drift_act = torch.full((t_mc, 1, d_mc), 0.10)
    lp_drift = ar1_sequence_log_prob(
        drift_act,
        drift_mu,
        torch.full((1, d_mc), 0.05),
        torch.tensor([0.80]),
        torch.tensor([[True]] + [[False]] * (t_mc - 1)),
    )
    lp_drift.sum().backward()
    assert drift_mu.grad is not None
    assert (drift_mu.grad > 0.0).all()


def test_compute_grpo_group_advantages_enforces_all_safety_gates() -> None:
    # 5 cases x 4 stochastic branches:
    #   0: non-miss 0/4 recovered -> MUST get weight=0 (zero-recovery gate)
    #   1: non-miss 4/4 identical recoveries -> MUST get weight=0 (low-contrast gate)
    #   2: non-miss 2/4 recovered + 1 fell -> weight=1.0, recovered > 0, fallen <= 0
    #   3: feasible missed_return 0/4 recovered, upright branch gains 0.25m & <= 1.5m -> weight=0.35, fallen <= 0
    #   4: unfeasible missed_return 0/4 recovered -> weight=0
    ret = torch.tensor(
        [
            [-1.2, -1.5, -0.8, -1.1],
            [1.10, 1.11, 1.10, 1.12],
            [1.15, 1.05, -0.80, -2.10],
            [-1.30, -1.50, -1.60, -2.50],
            [-1.30, -1.50, -1.60, -2.50],
        ]
    )
    rec = torch.tensor(
        [
            [False, False, False, False],
            [True, True, True, True],
            [True, True, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ]
    )
    dist = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.4, 0.6],
            [0.70, 0.95, 1.05, 0.60],  # branch 3 got closer (0.60) BUT FELL! Branch 0 is upright 0.70 vs med 0.95
            [0.70, 0.95, 1.05, 0.60],
        ]
    )
    fell = torch.tensor(
        [
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, True],
            [False, False, False, True],
            [False, False, False, True],
        ]
    )
    is_miss = torch.tensor([False, False, False, True, True])
    allow_prog = torch.tensor([False, False, False, True, False])

    adv, weights, counts = compute_grpo_group_advantages(
        ret, rec, dist, fell, is_miss_case=is_miss, allow_progress_shaping=allow_prog, progress_weight=0.35
    )
    assert torch.allclose(weights, torch.tensor([0.0, 0.0, 1.0, 0.35, 0.0]), atol=1e-6)
    assert torch.equal(adv[0], torch.zeros(4))
    assert torch.equal(adv[1], torch.zeros(4))
    assert adv[2, 0] > 0.0 and adv[2, 1] > 0.0 and adv[2, 3] <= 0.0
    assert adv[3, 0] > 0.0 and adv[3, 3] <= 0.0
    assert torch.equal(adv[4], torch.zeros(4))
    assert counts["active_recovery"] == 1
    assert counts["active_progress"] == 1
    assert counts["skipped_low_contrast"] == 1
    assert counts["skipped_zero_recovery"] == 2


def test_sliding_pool_eviction_and_85_15_grpo_sampler(tmp_path) -> None:
    base = _make_fake_base(batch_size=1)
    ring = FailureRewindRing(capacity=4)
    ring.append(
        RewindRecord(
            state=capture_court_state(base),
            action_both=torch.zeros(1, 2, 3),
            learner_h=torch.zeros(1, 4),
            learner_last_a=torch.zeros(1, 3),
            ref_h=torch.zeros(1, 4),
            court_reset=torch.zeros(1, dtype=torch.bool),
            court_fell=torch.zeros(1, 2, dtype=torch.bool),
            min_racket_distance=torch.full((1,), 9.9),
        )
    )

    def _mk_case(cid: str, kind: str, it: int, v_req: float = 1.0):
        c = ring.make_case(
            0,
            1,
            case_id=cid,
            learner_side=0,
            opponent_group="v2",
            failure_kind=kind,
            source_court=0,
            source_iteration=it,
            source_step=1,
            window_kind="opponent_hit" if kind != "fall" else "pre_fall",
            learner_contact_offset=0 if kind in ("out", "net", "own_side", "foul") else -1,
        )
        assert c is not None
        f = torch.zeros(30)
        f[9] = v_req / 3.0
        c.saveability_feats = f
        return c

    pool = FailureCasePool(capacity=10, max_event_steps=4, sliding_eviction=True, max_miss_pool_frac=0.40)
    # Add 6 missed_return cases -> quota caps train missed_return at floor(10 * 0.40) = 4!
    for i in range(6):
        assert pool.add(_mk_case(f"miss-{i}", "missed_return", i))
    assert pool.stats()["kind/missed_return"] == 4
    assert pool.total_evicted == 2

    # Fill remaining 6 slots with out/net/fall
    for i, kind in enumerate(("out", "out", "net", "net", "fall", "fall")):
        assert pool.add(_mk_case(f"{kind}-{i}", kind, 10 + i))
    assert len(pool) == 10

    # Mark out-0 as unrecoverable (2 strikes) -> adding a new case evicts out-0 first!
    pool.record_grpo_outcome("out-0", det_recovered=False, stoch_recoveries=0, stoch_branches=7, step=1)
    pool.record_grpo_outcome("out-0", det_recovered=False, stoch_recoveries=0, stoch_branches=7, step=2)
    assert next(c for c in pool.cases if c.case_id == "out-0").unrecoverable_strikes == 2
    assert pool.add(_mk_case("net-new", "net", 50))
    assert "out-0" not in {c.case_id for c in pool.cases}

    # Test 85/15 sampler with Saveability scores:
    #   miss-2: dead (p_feas=0.02 -> excluded from BOTH main and frontier)
    #   miss-3: frontier probe (p_feas=0.12, v_req=1.5 -> eligible for frontier!)
    #   miss-4: impossible frontier speed (p_feas=0.12, v_req=4.0 -> excluded from frontier!)
    #   miss-5: feasible high regret (p_feas=0.80, regret=0.70 -> main!)
    scores = {
        "miss-2": {"p_feas": 0.02, "regret": 0.02, "v2_gap": 0.0},
        "miss-3": {"p_feas": 0.12, "regret": 0.10, "v2_gap": 0.05},
        "miss-4": {"p_feas": 0.12, "regret": 0.10, "v2_gap": 0.05},
        "miss-5": {"p_feas": 0.80, "regret": 0.70, "v2_gap": 0.60},
    }
    vreqs = {"miss-2": 3.5, "miss-3": 1.5, "miss-4": 4.0, "miss-5": 1.2}
    sampled, frontier_ids = pool.sample_grpo_batch(
        6,
        scores_by_id=scores,
        v_reqs_by_id=vreqs,
        seed=5,
        step=3,
        frontier_frac=0.15,
        max_miss_frac=0.30,
        dead_thresh=0.15,
        frontier_lo=0.05,
        frontier_hi=0.25,
        frontier_max_vreq=2.5,
    )
    sampled_ids = {c.case_id for c in sampled}
    assert "miss-2" not in sampled_ids
    assert "miss-4" not in sampled_ids
    assert "miss-3" in frontier_ids and "miss-3" in sampled_ids
    assert "miss-5" in sampled_ids and "miss-5" not in frontier_ids

    # Persistence round-trip preserves sliding_eviction and unrecoverable_strikes
    path = tmp_path / "sliding_pool.pt"
    pool.save(path)
    loaded = FailureCasePool.load(path)
    assert loaded.sliding_eviction is True
    assert loaded.max_miss_pool_frac == 0.40


def test_3tier_returns_monotonicity_critic_free_ppo_isolation_and_export_purity() -> None:
    # 1. Strict 3-tier return ordering + fall-voiding
    returns, recovered = score_grpo_branch_returns(
        is_fall_case=torch.tensor([False, False, False, False, True, True]),
        contacted=torch.tensor([True, True, True, False, False, False]),
        clean_shot=torch.tensor([True, True, False, False, False, False]),
        own_fault=torch.tensor([False, False, True, False, False, False]),
        fell=torch.tensor([False, True, False, False, False, True]),
        min_racket_dist=torch.tensor([0.1, 0.1, 0.2, 0.5, 9.9, 9.9]),
        shot_shaping=torch.tensor([0.16, 0.16, -0.40, 0.0, 0.0, 0.0]),
        fault_pen=torch.tensor([0.0, 0.0, -0.45, 0.0, 0.0, 0.0]),
        stab_pen=torch.zeros(6),
        smooth_pen=torch.zeros(6),
        fall_penalty=-1.20,
    )
    # Index 0: Tier 3 clean upright (recovered=True)
    # Index 1: Clean shot BUT FELL post-contact -> Tier 2 (recovered=False!)
    # Index 2: Contacted net fault upright -> Tier 2 (recovered=False)
    # Index 3: Never contacted upright (0.5m away) -> Tier 1 (recovered=False)
    # Index 4: Fall case stayed upright -> recovered=True
    # Index 5: Fall case fell -> recovered=False
    assert recovered.tolist() == [True, False, False, False, True, False]
    assert float(returns[0]) > float(returns[2]) > float(returns[3])
    assert float(returns[0]) > float(returns[1]) + 2.0
    assert float(returns[4]) > float(returns[5]) + 2.0

    # 2. Critic-Free GRPO PPO update leaves log_std, aux_head, and critic 100% untouched
    torch.manual_seed(23)
    student = V3EndToEndGRUCore(hidden_dim=64)
    critic = V3PrivilegedCritic(hidden_dim=64)
    leg_idx = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long)
    upper_idx = torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long)
    head_idx = torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long)
    active_idx = torch.tensor(sorted(list(LEG_JOINT_INDICES) + list(UPPER_JOINT_INDICES)), dtype=torch.long)

    log_std_before = student.log_std.detach().clone()
    aux_before = {k: v.detach().clone() for k, v in student.aux_head.state_dict().items()}
    critic_before = {k: v.detach().clone() for k, v in critic.state_dict().items()}
    fusion_before = student.fusion_head[-1].weight.detach().clone()

    plan_scales, plan_rho, plan_det = build_branch_exploration_plan(8, leg_idx, upper_idx, active_idx)
    assert bool(plan_det[0]) and not bool(plan_det[1:].any())

    t_len, n_seq = 8, 7
    feats = torch.randn(t_len, n_seq, 140)
    resets = torch.zeros((t_len, n_seq), dtype=torch.bool)
    resets[0] = True
    h0 = torch.zeros(n_seq, 64)
    base_std = torch.full((E2E_ACTION_DIM,), 0.04)
    branch_std_act = plan_scales[1:] * base_std[active_idx].unsqueeze(0)
    branch_rho = plan_rho[1:]
    mask = torch.ones((t_len, n_seq), dtype=torch.bool)

    with torch.no_grad():
        old_mu, _, _, _ = student.forward_sequence(feats, h0, resets, return_aux=False)
        ref_mu = old_mu.clone()
        pe = torch.zeros(n_seq, len(active_idx))
        lats = []
        lps = []
        for t in range(t_len):
            lat, _, lp, pe = sample_ar1_clipped_gaussian(old_mu[t], branch_std_act, active_idx, pe, branch_rho, resets[t])
            lats.append(lat)
            lps.append(lp)
        latent_seq = torch.stack(lats, dim=0)
        old_lp = torch.stack(lps, dim=0)

    seq_adv = torch.tensor([1.5, 1.0, -0.5, -0.8, -0.4, -0.4, -0.4])
    seq_weight = torch.ones(n_seq)
    cfg = GrpoCounterfactualConfig(epochs=2, minibatch_seqs=7, lr=1e-4, target_kl=0.05)

    m = update_actor_grpo_critic_free(
        student,
        feats=feats,
        resets=resets,
        h0=h0,
        latent_actions=latent_seq,
        old_mu=old_mu,
        old_logp=old_lp,
        ref_mu=ref_mu,
        mask=mask,
        seq_adv=seq_adv,
        seq_weight=seq_weight,
        branch_std_act=branch_std_act,
        branch_rho=branch_rho,
        base_std=base_std,
        leg_idx=leg_idx,
        upper_idx=upper_idx,
        head_idx=head_idx,
        active_idx=active_idx,
        cfg=cfg,
    )
    assert m["GRPO/updates"] >= 1.0
    assert (student.fusion_head[-1].weight.detach() - fusion_before).abs().max().item() > 1e-6
    assert torch.equal(student.log_std.detach(), log_std_before)
    for k, v in student.aux_head.state_dict().items():
        assert torch.equal(v, aux_before[k]), f"aux_head.{k} was unexpectedly mutated"
    for k, v in critic.state_dict().items():
        assert torch.equal(v, critic_before[k]), f"critic.{k} was unexpectedly mutated"

    # 3. Exported TorchScript policy remains 100% pure single-GRU (zero Saveability/RK4/GRPO)
    scripted = export_v3_torchscript(student)
    code_str = str(scripted.code).lower()
    for forbidden in ("saveability", "rk4", "grpo", "counterfactual", "6.70", "2.59"):
        assert forbidden not in code_str, f"Forbidden token {forbidden!r} leaked into exported TorchScript!"
