"""In-process 512-court vectorized Critic-Free GRPO counterfactual learning engine.

Training-only module (never exported into ``policy.pt`` and free of top-level Isaac Sim imports so
exploration plans, 3-tier V6-aligned branch returns, and Critic-Free GRPO PPO updates can be
unit-tested offline).

Key design invariants fixing every failure mode of serial critic-based counterfactual training:
  1. Single vectorized GPU restore (``restore_court_states_batch``) runs ``B x G`` courts (e.g.
     ``64 x 8 = 512``) in parallel inside the existing PFSP env (~25-35 s, zero Isaac Sim restarts).
  2. Branch ``g = 0`` is a deterministic zero-noise probe (measuring exact recovery & graduation,
     excluded from PPO). Branches ``g = 1..G-1`` mix i.i.d. and exact AR(1) correlated exploration.
  3. Fresh R2D2-style GRU burn-in (``warmup_gru_hidden_batch``) keeps ``student`` and ``ref_actor``
     hidden states 100% matched to current weights.
  4. 3-tier monotonic V6-aligned returns + 20-step post-contact upright verification prevent
     dive-shanks and contact-frame blind spots.
  5. Critic-Free GRPO group-relative advantages with hard zero-recovery, low-contrast, and
     feasible close-miss progress gates never touch ``critic``, ``critic_opt``, ``log_std``, or
     PFSP's ``actor_opt`` momentum, and enforce dual ``kl_leg`` + ``kl_upper`` anchoring.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch

from badmintonlab_game.be2e_v3.e2e_gru_policy import (
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.failure_rewind import (
    FailureCase,
    FailureCasePool,
    ar1_sequence_kl,
    ar1_sequence_log_prob,
    compute_grpo_group_advantages,
    masked_mean,
    restore_court_states_batch,
    sample_ar1_clipped_gaussian,
    warmup_gru_hidden_batch,
)
from badmintonlab_game.be2e_v3.rewards import (
    dynamic_placement_reward,
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    serve_height_margin_penalty,
    stability_margin_penalty,
    wide_save_bonus,
)
from badmintonlab_game.be2e_v3.saveability_critic import (
    ThreeHeadSaveabilityCritic,
    extract_saveability_features_from_snapshot,
)


@dataclass
class GrpoCounterfactualConfig:
    """Configuration for one in-process vectorized Critic-Free GRPO counterfactual update."""

    branches: int = 8
    post_contact_steps: int = 20
    fall_recovery_steps: int = 25
    ar1_rho: float = 0.80
    leg_scale: float = 1.35
    upper_scale: float = 1.45

    # Sampling & Saveability Critic gating
    frontier_frac: float = 0.15
    max_miss_frac: float = 0.30
    dead_thresh: float = 0.15
    frontier_lo: float = 0.05
    frontier_hi: float = 0.25
    frontier_max_vreq: float = 2.5
    max_unrecoverable_strikes: int = 2
    min_cases: int = 2

    # Group advantage gates
    min_dist_gain: float = 0.10
    max_progress_dist: float = 1.50
    min_return_std: float = 0.05
    progress_weight: float = 0.35
    adv_clip: float = 3.0

    # Critic-Free PPO update hyperparams
    epochs: int = 2
    minibatch_seqs: int = 64
    lr: float = 3.5e-6
    clip_param: float = 0.12
    kl_leg: float = 0.01
    kl_upper: float = 0.005
    head_anchor_coef: float = 2.0
    target_kl: float = 0.008
    max_grad_norm: float = 1.0

    # Saveability Critic breakthrough feedback
    breakthrough_repeats: int = 2
    breakthrough_p_pi_thresh: float = 0.50

    # V6-aligned reward shaping weights
    fault_penalty: float = -0.80
    out_penalty: float = -0.35
    net_penalty: float = -0.45
    own_side_landing_penalty: float = -0.32
    fall_penalty: float = -1.20
    clean_shot_bonus: float = 0.16
    placement_bonus: float = 0.0
    shot_net_margin_m: float = 0.42
    shot_net_margin_coef: float = -0.60
    shot_side_margin_m: float = 0.50
    shot_base_margin_m: float = 0.40
    shot_out_margin_coef: float = -0.40
    shot_own_side_coef: float = -0.38
    wide_fh_save_bonus: float = 0.10
    wide_bh_save_bonus: float = 0.08
    tilt_margin_rad: float = 0.38
    tilt_margin_coef: float = -3.5
    height_margin_m: float = 0.54
    height_margin_coef: float = -3.5
    brake_angvel_coef: float = -0.18
    serve_margin_height: float = 1.08
    serve_margin_coef: float = -0.50
    smooth_coef: float = -0.0001


def build_branch_exploration_plan(
    branches: int,
    leg_idx: torch.Tensor,
    upper_idx: torch.Tensor,
    active_idx: torch.Tensor,
    *,
    ar1_rho: float = 0.80,
    leg_scale: float = 1.35,
    upper_scale: float = 1.45,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct per-branch exploration scales ``[G, D_act]``, AR(1) ``rho [G]``, and ``is_det [G]``.

    Branch 0 is always a deterministic zero-noise probe. Stochastic branches ``1..G-1`` cycle
    across baseline i.i.d., leg-focused AR(1), upper-focused AR(1), and whole-body AR(1) profiles.
    """
    g = int(branches)
    if g < 3:
        raise ValueError(f"GRPO requires at least 3 branches (1 det probe + >=2 stochastic), got {g}")
    dev = device if device is not None else active_idx.device
    active_list = [int(x) for x in active_idx.detach().cpu().tolist()]
    leg_set = {int(x) for x in leg_idx.detach().cpu().tolist()}
    upper_set = {int(x) for x in upper_idx.detach().cpu().tolist()}
    d_act = len(active_list)

    leg_pos = [i for i, j in enumerate(active_list) if j in leg_set]
    upper_pos = [i for i, j in enumerate(active_list) if j in upper_set]

    scales = torch.ones((g, d_act), dtype=torch.float32, device=dev)
    rho = torch.zeros((g,), dtype=torch.float32, device=dev)
    is_det = torch.zeros((g,), dtype=torch.bool, device=dev)
    is_det[0] = True

    rho_clamped = max(0.0, min(0.95, float(ar1_rho)))
    l_sc = max(0.1, float(leg_scale))
    u_sc = max(0.1, float(upper_scale))
    both_u_sc = min(l_sc, u_sc)

    # 7-slot diverse stochastic template for g = 1..G-1
    profiles = (
        (1.0, 1.0, 0.0),  # g=1: baseline i.i.d.
        (1.0, 1.0, 0.0),  # g=2: baseline i.i.d.
        (l_sc, 1.0, rho_clamped),  # g=3: leg-correlated AR(1) footwork/lunge
        (l_sc, 1.0, rho_clamped),  # g=4: leg-correlated AR(1) footwork/lunge
        (1.0, u_sc, 0.6 * rho_clamped),  # g=5: upper-correlated AR(1) swing/angle
        (1.0, u_sc, 0.6 * rho_clamped),  # g=6: upper-correlated AR(1) swing/angle
        (l_sc, both_u_sc, 0.8 * rho_clamped),  # g=7: coordinated whole-body AR(1)
    )
    for b_idx in range(1, g):
        pl, pu, pr = profiles[(b_idx - 1) % len(profiles)]
        if leg_pos:
            scales[b_idx, leg_pos] = pl
        if upper_pos:
            scales[b_idx, upper_pos] = pu
        rho[b_idx] = pr

    return scales, rho, is_det


def score_grpo_branch_returns(
    *,
    is_fall_case: torch.Tensor,
    contacted: torch.Tensor,
    clean_shot: torch.Tensor,
    own_fault: torch.Tensor,
    fell: torch.Tensor,
    min_racket_dist: torch.Tensor,
    shot_shaping: torch.Tensor,
    fault_pen: torch.Tensor,
    stab_pen: torch.Tensor,
    smooth_pen: torch.Tensor,
    fall_penalty: float = -1.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strict 3-tier monotonic V6-aligned scalar branch returns and verified recovery mask.

    For non-fall cases:
      - Tier 3 (clean legal contact + no own fault + stayed upright post-contact):
        ``+1.0 + shot_shaping + stab_pen + smooth_pen`` (``recovered = True``)
      - Tier 2 (contacted, but faulted or fell):
        ``-0.3 + shot_shaping + fault_pen + stab_pen + fall_penalty * fell + smooth_pen``
      - Tier 1 (never contacted):
        ``-1.0 - 0.6 * clamp(min_racket_dist, 0, 2.5) + stab_pen + fall_penalty * fell + smooth_pen``

    For fall cases:
      - Survived upright without own fault: ``+1.0 + stab_pen + smooth_pen + shot_shaping``
      - Fell or faulted: ``fall_penalty + stab_pen + smooth_pen + shot_shaping + fault_pen``
    """
    is_fall = is_fall_case.bool()
    cont = contacted.bool()
    clean = clean_shot.bool()
    fault = own_fault.bool()
    fell_b = fell.bool()
    fell_f = fell_b.float()
    fp = float(fall_penalty)

    fall_rec = (~fell_b) & (~fault)
    non_fall_rec = cont & clean & (~fault) & (~fell_b)
    recovered = torch.where(is_fall, fall_rec, non_fall_rec)

    ret_fall = (
        torch.where(fall_rec, torch.ones_like(stab_pen), torch.full_like(stab_pen, fp))
        + stab_pen
        + smooth_pen
        + shot_shaping
        + fault_pen
    )

    ret_t3 = 1.0 + shot_shaping + stab_pen + smooth_pen
    ret_t2 = -0.3 + shot_shaping + fault_pen + stab_pen + fp * fell_f + smooth_pen
    ret_t1 = -1.0 - 0.6 * min_racket_dist.float().clamp(0.0, 2.5) + stab_pen + fp * fell_f + smooth_pen

    ret_non_fall = torch.where(non_fall_rec, ret_t3, torch.where(cont, ret_t2, ret_t1))
    returns = torch.where(is_fall, ret_fall, ret_non_fall)
    return returns, recovered


def _ensure_case_saveability_feats(cases: list[FailureCase]) -> torch.Tensor:
    """Return ``[N, 30]`` CPU float32 saveability features for cases, filling legacy cases lazily."""
    rows: list[torch.Tensor] = []
    for c in cases:
        if c.saveability_feats is None:
            feat, _, _ = extract_saveability_features_from_snapshot(c.state, c.learner_side)
            c.saveability_feats = feat.detach().cpu().float()
        rows.append(c.saveability_feats.reshape(1, -1).float().cpu())
    return torch.cat(rows, dim=0)


def update_actor_grpo_critic_free(
    student: V3EndToEndGRUCore,
    *,
    feats: torch.Tensor,
    resets: torch.Tensor,
    h0: torch.Tensor,
    latent_actions: torch.Tensor,
    old_mu: torch.Tensor,
    old_logp: torch.Tensor,
    ref_mu: torch.Tensor,
    mask: torch.Tensor,
    seq_adv: torch.Tensor,
    seq_weight: torch.Tensor,
    branch_std_act: torch.Tensor,
    branch_rho: torch.Tensor,
    base_std: torch.Tensor,
    leg_idx: torch.Tensor,
    upper_idx: torch.Tensor,
    head_idx: torch.Tensor,
    active_idx: torch.Tensor,
    cfg: GrpoCounterfactualConfig,
) -> dict[str, float]:
    """Run Critic-Free GRPO PPO update strictly on ``student`` actor weights (frozen ``log_std``).

    Never touches ``critic``, ``critic_opt``, ``student.log_std``, ``student.aux_head``, or
    external PFSP optimizer state. Uses exact AR(1) conditional log-prob and analytical KL.
    """
    t_len, n_seqs, _ = feats.shape
    dev = feats.device
    if n_seqs == 0 or t_len == 0 or not bool(mask.any().item()):
        return {
            "GRPO/updates": 0.0,
            "GRPO/pi_loss": 0.0,
            "GRPO/approx_kl": 0.0,
            "GRPO/clip_frac": 0.0,
            "GRPO/leg_kl_ref": 0.0,
            "GRPO/up_kl_ref": 0.0,
        }

    actor_net_params = [
        p
        for n, p in student.named_parameters()
        if p.requires_grad and (not n.startswith("aux_head.")) and (n != "log_std")
    ]
    cf_opt = torch.optim.AdamW(actor_net_params, lr=float(cfg.lr), weight_decay=1e-5)

    leg_std_sq = base_std[leg_idx].detach().square().clamp_min(1e-6)
    up_std_sq = base_std[upper_idx].detach().square().clamp_min(1e-6)

    was_training = student.training
    student.train()
    pi_loss_sum = 0.0
    kl_sum = 0.0
    clip_sum = 0.0
    leg_kl_sum = 0.0
    up_kl_sum = 0.0
    n_upd = 0
    n_kl = 0
    early_stop = False
    mb = max(1, min(int(cfg.minibatch_seqs), n_seqs))

    try:
        for _ep in range(max(1, int(cfg.epochs))):
            if early_stop:
                break
            ep_kl_sum = 0.0
            ep_kl_cnt = 0
            perm = torch.randperm(n_seqs, device=dev)
            for start in range(0, n_seqs, mb):
                idx = perm[start : start + mb]
                f_mb = feats[:, idx]
                r_mb = resets[:, idx]
                h0_mb = h0[idx]
                a_mb = latent_actions[:, idx]
                old_mu_mb = old_mu[:, idx]
                old_lp_mb = old_logp[:, idx]
                ref_mb = ref_mu[:, idx]
                m_mb = mask[:, idx]
                adv_mb = seq_adv[idx].unsqueeze(0).expand(t_len, -1)
                sw_mb = seq_weight[idx].unsqueeze(0).expand(t_len, -1)
                std_mb = branch_std_act[idx]
                rho_mb = branch_rho[idx]

                if not bool(m_mb.any().item()):
                    continue

                mu_mb, _, _, _ = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=False)
                new_lp = ar1_sequence_log_prob(
                    a_mb[..., active_idx],
                    mu_mb[..., active_idx],
                    std_mb,
                    rho_mb,
                    r_mb,
                    mask=m_mb,
                )
                log_ratio = (new_lp - old_lp_mb).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    kl_step = ar1_sequence_kl(
                        old_mu_mb[..., active_idx],
                        mu_mb[..., active_idx],
                        std_mb,
                        rho_mb,
                        r_mb,
                        mask=m_mb,
                    )
                    kl_val = float(masked_mean(kl_step, m_mb).item())
                    clip_frac = float(masked_mean(((ratio - 1.0).abs() > float(cfg.clip_param)).float(), m_mb).item())

                if n_upd > 0 and kl_val > float(cfg.target_kl) * 3.0:
                    early_stop = True
                    break

                w_tok = m_mb.float() * sw_mb
                w_denom = w_tok.sum().clamp_min(1.0)
                surr1 = adv_mb * ratio
                surr2 = adv_mb * ratio.clamp(1.0 - float(cfg.clip_param), 1.0 + float(cfg.clip_param))
                pi_loss = -(torch.minimum(surr1, surr2) * w_tok).sum() / w_denom

                diff_sq = (mu_mb - ref_mb).square()
                leg_kl_ref = masked_mean((0.5 * diff_sq[..., leg_idx] / leg_std_sq).sum(dim=-1), m_mb)
                up_kl_ref = masked_mean((0.5 * diff_sq[..., upper_idx] / up_std_sq).sum(dim=-1), m_mb)
                head_mse_ref = masked_mean(diff_sq[..., head_idx].sum(dim=-1), m_mb)
                anchor_loss = (
                    float(cfg.kl_leg) * leg_kl_ref
                    + float(cfg.kl_upper) * up_kl_ref
                    + float(cfg.head_anchor_coef) * head_mse_ref
                )

                total_loss = pi_loss + anchor_loss
                cf_opt.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_net_params, float(cfg.max_grad_norm))
                cf_opt.step()

                pi_loss_sum += float(pi_loss.item())
                clip_sum += clip_frac
                leg_kl_sum += float(leg_kl_ref.item())
                up_kl_sum += float(up_kl_ref.item())
                if n_upd > 0:
                    kl_sum += kl_val
                    ep_kl_sum += kl_val
                    ep_kl_cnt += 1
                    n_kl += 1
                n_upd += 1

            if (not early_stop) and ep_kl_cnt > 0:
                ep_kl = ep_kl_sum / float(ep_kl_cnt)
                if ep_kl > float(cfg.target_kl) * 2.5:
                    early_stop = True
                elif ep_kl > float(cfg.target_kl) * 1.5:
                    for pg in cf_opt.param_groups:
                        pg["lr"] *= 0.5
    finally:
        if not was_training:
            student.eval()

    return {
        "GRPO/updates": float(n_upd),
        "GRPO/pi_loss": pi_loss_sum / max(1, n_upd),
        "GRPO/approx_kl": kl_sum / max(1, n_kl),
        "GRPO/clip_frac": clip_sum / max(1, n_upd),
        "GRPO/leg_kl_ref": leg_kl_sum / max(1, n_upd),
        "GRPO/up_kl_ref": up_kl_sum / max(1, n_upd),
    }


def run_vectorized_grpo_step(
    *,
    raw_env: Any,
    base: Any,
    extractor: Any,
    student: V3EndToEndGRUCore,
    ref_actor: V3EndToEndGRUCore,
    base_std: torch.Tensor,
    leg_idx: torch.Tensor,
    upper_idx: torch.Tensor,
    head_idx: torch.Tensor,
    active_idx: torch.Tensor,
    failure_pool: FailureCasePool,
    saveability_critic: ThreeHeadSaveabilityCritic | None,
    cfg: GrpoCounterfactualConfig,
    iteration: int,
    seed: int,
) -> dict[str, float]:
    """Execute one full in-process vectorized 512-court Critic-Free GRPO counterfactual step.

    Caller MUST reset PFSP courts and desynchronize after this returns because this function
    restores failure snapshots directly onto ``base`` courts ``0..B*G-1``.
    """
    t0 = time.time()
    dev = torch.device(base.device)
    n_envs = int(base.num_envs)
    g = int(cfg.branches)
    max_cases = n_envs // g
    if max_cases < cfg.min_cases or len(failure_pool) < cfg.min_cases:
        return {"GRPO/skipped": 1.0, "GRPO/cases": 0.0}

    # 1. Score all train cases with the online 3-head Saveability Critic (cold-start safe)
    train_cases = [c for c in failure_pool.cases if c.split == "train"]
    if len(train_cases) < cfg.min_cases:
        return {"GRPO/skipped": 1.0, "GRPO/cases": 0.0}

    all_feats = _ensure_case_saveability_feats(train_cases)
    scores_by_id: dict[str, dict[str, float]] = {}
    v_reqs_by_id: dict[str, float] = {}
    if saveability_critic is not None:
        pred = saveability_critic.predict_scores(all_feats)
        p_pi_np = pred["p_pi"].detach().cpu().tolist()
        p_v2_np = pred["p_v2"].detach().cpu().tolist()
        p_best_np = pred["p_best"].detach().cpu().tolist()
        p_feas_np = pred["p_feas"].detach().cpu().tolist()
        regret_np = pred["regret"].detach().cpu().tolist()
        v2_gap_np = pred["v2_gap"].detach().cpu().tolist()
        for idx, c in enumerate(train_cases):
            scores_by_id[c.case_id] = {
                "p_pi": float(p_pi_np[idx]),
                "p_v2": float(p_v2_np[idx]),
                "p_best": float(p_best_np[idx]),
                "p_feas": float(p_feas_np[idx]),
                "regret": float(regret_np[idx]),
                "v2_gap": float(v2_gap_np[idx]),
            }
            v_reqs_by_id[c.case_id] = float(all_feats[idx, 9].item()) * 3.0
    else:
        for idx, c in enumerate(train_cases):
            v_reqs_by_id[c.case_id] = float(all_feats[idx, 9].item()) * 3.0

    # 2. Sample 85% regret-weighted stratified batch + 15% frontier probes
    cases, frontier_ids = failure_pool.sample_grpo_batch(
        max_cases,
        scores_by_id=scores_by_id,
        v_reqs_by_id=v_reqs_by_id,
        seed=int(seed),
        step=int(iteration),
        frontier_frac=cfg.frontier_frac,
        max_miss_frac=cfg.max_miss_frac,
        dead_thresh=cfg.dead_thresh,
        frontier_lo=cfg.frontier_lo,
        frontier_hi=cfg.frontier_hi,
        frontier_max_vreq=cfg.frontier_max_vreq,
        max_unrecoverable_strikes=cfg.max_unrecoverable_strikes,
    )
    b = len(cases)
    if b < cfg.min_cases:
        return {"GRPO/skipped": 1.0, "GRPO/cases": float(b)}

    m = b * g
    active_courts = torch.arange(m, dtype=torch.long, device=dev)

    # 3. Single vectorized GPU restore of all B * G courts with bit-exact rotated delay buffers
    expanded_snapshots = [c.state for c in cases for _ in range(g)]
    restore_court_states_batch(base, expanded_snapshots, active_courts, reset_sim=True)

    # 4. Fresh R2D2-style GRU burn-in for both student and ref_actor
    student.eval()
    ref_actor.eval()
    h0_cases = warmup_gru_hidden_batch(student, cases, dev, use_ref_fallback=False)
    ref_h0_cases = warmup_gru_hidden_batch(ref_actor, cases, dev, use_ref_fallback=True)
    h_cur = h0_cases.repeat_interleave(g, dim=0)
    ref_h_cur = ref_h0_cases.repeat_interleave(g, dim=0)
    h0_init = h_cur.clone()

    cur_reset = torch.tensor(
        [bool(c.court_reset.reshape(-1)[0].item()) for c in cases for _ in range(g)],
        dtype=torch.bool,
        device=dev,
    )
    learner_last_a = torch.cat([c.learner_last_a for c in cases], dim=0).to(device=dev, dtype=torch.float32)
    learner_last_a = learner_last_a.repeat_interleave(g, dim=0)
    learner_side = torch.tensor(
        [int(c.learner_side) for c in cases for _ in range(g)],
        dtype=torch.long,
        device=dev,
    )
    opp_side = 1 - learner_side
    is_fall_case = torch.tensor(
        [c.failure_kind == "fall" for c in cases for _ in range(g)],
        dtype=torch.bool,
        device=dev,
    )
    case_lengths = torch.tensor(
        [int(c.length) for c in cases for _ in range(g)],
        dtype=torch.long,
        device=dev,
    )
    # Non-fall cases get up to L + 4 steps to make contact (plus post_contact_steps after contact);
    # fall cases run max(L, fall_recovery_steps) steps to verify upright survival.
    non_fall_contact_deadline = case_lengths + 4
    fall_target_steps = torch.clamp(case_lengths, min=int(cfg.fall_recovery_steps))
    max_rollout_steps = int(
        max(
            int((case_lengths + 4 + int(cfg.post_contact_steps)).max().item()),
            int(fall_target_steps.max().item()),
        )
    )

    # Pre-pack opponent action tapes onto GPU [max_tape_len, M, A] for zero-overhead lookup
    max_tape_len = max(int(c.length) for c in cases)
    opp_tape = torch.zeros((max_tape_len, m, E2E_ACTION_DIM), dtype=torch.float32, device=dev)
    for c_idx, c in enumerate(cases):
        o_side = 1 - int(c.learner_side)
        tape_c = c.action_both[:, o_side].to(device=dev, dtype=torch.float32)  # [L, A]
        t_c = int(c.length)
        lo = c_idx * g
        hi = lo + g
        opp_tape[:t_c, lo:hi] = tape_c.unsqueeze(1)
        if t_c < max_tape_len:
            opp_tape[t_c:, lo:hi] = tape_c[-1:].unsqueeze(1)

    # 5. Build per-branch exploration plan (g=0 det probe, g=1..G-1 i.i.d. + AR(1))
    plan_scales, plan_rho, plan_is_det = build_branch_exploration_plan(
        g,
        leg_idx,
        upper_idx,
        active_idx,
        ar1_rho=cfg.ar1_rho,
        leg_scale=cfg.leg_scale,
        upper_scale=cfg.upper_scale,
        device=dev,
    )
    std_act_base = base_std[active_idx].detach()
    branch_std_act = (plan_scales * std_act_base.unsqueeze(0)).repeat(b, 1)  # [M, D_act]
    branch_rho = plan_rho.repeat(b)  # [M]
    branch_is_det = plan_is_det.repeat(b)  # [M]

    # Pre-allocate rollout buffers [max_rollout_steps, M, ...]
    buf_feats = torch.empty((max_rollout_steps, m, E2E_FEAT_DIM), dtype=torch.float32, device=dev)
    buf_resets = torch.empty((max_rollout_steps, m), dtype=torch.bool, device=dev)
    buf_latent = torch.empty((max_rollout_steps, m, E2E_ACTION_DIM), dtype=torch.float32, device=dev)
    buf_old_mu = torch.empty((max_rollout_steps, m, E2E_ACTION_DIM), dtype=torch.float32, device=dev)
    buf_old_logp = torch.empty((max_rollout_steps, m), dtype=torch.float32, device=dev)
    buf_ref_mu = torch.empty((max_rollout_steps, m, E2E_ACTION_DIM), dtype=torch.float32, device=dev)
    buf_mask = torch.zeros((max_rollout_steps, m), dtype=torch.bool, device=dev)

    # Per-branch outcome trackers
    branch_done = torch.zeros(m, dtype=torch.bool, device=dev)
    contacted = torch.zeros(m, dtype=torch.bool, device=dev)
    clean_shot = torch.zeros(m, dtype=torch.bool, device=dev)
    own_fault = torch.zeros(m, dtype=torch.bool, device=dev)
    fell = torch.zeros(m, dtype=torch.bool, device=dev)
    post_steps = torch.zeros(m, dtype=torch.long, device=dev)
    min_rk_dist = torch.full((m,), 9.9, dtype=torch.float32, device=dev)
    acc_shot_shaping = torch.zeros(m, dtype=torch.float32, device=dev)
    acc_fault_pen = torch.zeros(m, dtype=torch.float32, device=dev)
    acc_stab_pen = torch.zeros(m, dtype=torch.float32, device=dev)
    acc_smooth_pen = torch.zeros(m, dtype=torch.float32, device=dev)
    placement_score_sum = 0.0
    placement_reward_sum = 0.0
    placement_d_open_sum = 0.0
    placement_v_req_sum = 0.0
    placement_eligible = 0
    prev_eps = torch.zeros((m, len(active_idx)), dtype=torch.float32, device=dev)

    reset_full = torch.zeros(n_envs, dtype=torch.bool, device=dev)
    full_action_both = torch.zeros((n_envs, 2, E2E_ACTION_DIM), dtype=torch.float32, device=dev)
    actual_steps = 0
    step_dt = float(base.step_dt)

    # 6. Parallel 512-court rollout with exact AR(1) exploration + 20-step post-contact verification
    with torch.no_grad():
        for step in range(max_rollout_steps):
            if bool(branch_done.all().item()):
                break
            actual_steps = step + 1
            live_before = ~branch_done

            reset_full.zero_()
            reset_full[:m] = cur_reset
            raw0 = extractor.build_raw_115(0, reset_full)[:m]
            raw1 = extractor.build_raw_115(1, reset_full)[:m]
            raw_both = torch.stack((raw0, raw1), dim=1)
            l_raw = raw_both[active_courts, learner_side]

            if bool(cur_reset.any().item()):
                h_cur = torch.where(cur_reset.unsqueeze(-1), torch.zeros_like(h_cur), h_cur)
                learner_last_a = torch.where(cur_reset.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a)
                ref_h_cur = torch.where(cur_reset.unsqueeze(-1), torch.zeros_like(ref_h_cur), ref_h_cur)

            feats, _ = preprocess_raw_115_to_140(l_raw, learner_last_a)
            mu, h_next, _ = student.step_features(feats, h_cur, cur_reset)
            ref_mu, ref_h_next, _ = ref_actor.step_features(feats, ref_h_cur, cur_reset)

            is_ar1_init = (step == 0) | cur_reset
            latent, exec_act, logp, prev_eps = sample_ar1_clipped_gaussian(
                mu, branch_std_act, active_idx, prev_eps, branch_rho, is_ar1_init
            )
            # Branch g=0 is exact zero-noise deterministic probe
            det_act = mu.clamp(-6.0, 6.0)
            latent = torch.where(branch_is_det.unsqueeze(-1), det_act, latent)
            exec_act = torch.where(branch_is_det.unsqueeze(-1), det_act, exec_act)
            logp = torch.where(branch_is_det, torch.zeros_like(logp), logp)

            # Record transition before stepping physics
            buf_feats[step] = feats
            buf_resets[step] = cur_reset
            buf_latent[step] = latent
            buf_old_mu[step] = mu
            buf_old_logp[step] = logp
            buf_ref_mu[step] = ref_mu
            buf_mask[step] = live_before

            # Smoothness shaping (only on live branches, non-reset steps)
            smooth_step = (
                float(cfg.smooth_coef)
                * (exec_act - learner_last_a).square().sum(dim=-1)
                * (~cur_reset).float()
                * live_before.float()
            )
            acc_smooth_pen += smooth_step

            # Assemble dual-agent actions: learner executes live action, opponent replays tape
            tape_idx = min(step, max_tape_len - 1)
            opp_act = opp_tape[tape_idx]
            full_action_both.zero_()
            full_action_both[active_courts, learner_side] = exec_act
            full_action_both[active_courts, opp_side] = opp_act

            origins = base.scene.env_origins[:m]
            ball_z_before = base._shuttle.data.root_pos_w[:m, 2] - origins[:, 2]

            _, _, terminated, truncated, _ = raw_env.step(
                torch.cat((full_action_both[:, 0], full_action_both[:, 1]), dim=-1)
            )

            # Stability & fall detection (V6-identical thresholds)
            origins = base.scene.env_origins[:m]
            newly_fell = torch.zeros(m, dtype=torch.bool, device=dev)
            learner_tilt = torch.zeros(m, dtype=torch.float32, device=dev)
            for s in (0, 1):
                ms = (learner_side == s) & live_before
                if not bool(ms.any().item()):
                    continue
                rd = base._robots[s].data
                h_rel = rd.root_pos_w[:m, 2] - origins[:, 2]
                tilt = torch.acos((-rd.projected_gravity_b[:m, 2]).clamp(-1.0, 1.0))
                learner_tilt = torch.where(ms, tilt, learner_tilt)
                ang_vel_xy = rd.root_ang_vel_b[:m, :2].norm(dim=-1)
                stab_s = stability_margin_penalty(
                    h_rel,
                    tilt,
                    ang_vel_xy,
                    fell,
                    dt=step_dt,
                    tilt_margin_rad=cfg.tilt_margin_rad,
                    tilt_coef=cfg.tilt_margin_coef,
                    height_margin_m=cfg.height_margin_m,
                    height_coef=cfg.height_margin_coef,
                    brake_angvel_coef=cfg.brake_angvel_coef,
                )
                acc_stab_pen += stab_s * ms.float()
                fell_s = (~fell) & ((h_rel < 0.45) | (tilt > 1.25)) & ms
                newly_fell |= fell_s
            fell |= newly_fell

            # Track min racket-to-shuttle distance while incoming ball is on learner's half (pre-contact)
            sh_loc = base._shuttle.data.root_pos_w[:m] - origins
            sgn = torch.where(learner_side == 0, 1.0, -1.0)
            in_own_half = (sh_loc[:, 0] * sgn) < 0.0
            rk_pos = torch.empty((m, 3), dtype=torch.float32, device=dev)
            for s in (0, 1):
                ms = learner_side == s
                if bool(ms.any().item()):
                    rk_pos[ms] = base._robots[s].data.body_link_pos_w[:m][ms, extractor._sweet_ids[s]] - origins[ms]
            rk_dist = (rk_pos - sh_loc).norm(dim=-1)
            track_dist = live_before & (~contacted) & in_own_half
            min_rk_dist = torch.where(track_dist, torch.minimum(min_rk_dist, rk_dist), min_rk_dist)

            # Detect learner contact & evaluate V6 zero-delay outgoing shot quality
            learner_jh = base.just_hit[:m][active_courts, learner_side] & live_before
            first_hit = learner_jh & (~contacted)
            if bool(first_hit.any().item()):
                hids = first_hit.nonzero(as_tuple=False).squeeze(-1)
                sh_p_c = sh_loc[hids].clone()
                sh_v_c = base._shuttle.data.root_lin_vel_w[:m][hids].clone()
                hsgn = torch.where(learner_side[hids] == 0, 1.0, -1.0).unsqueeze(-1)
                sh_p_c[:, :2] *= hsgn
                sh_v_c[:, :2] *= hsgn
                shot_rew, shot_info = outgoing_shot_quality_reward(
                    sh_p_c,
                    sh_v_c,
                    clean_shot_bonus=cfg.clean_shot_bonus,
                    net_margin_m=cfg.shot_net_margin_m,
                    net_margin_coef=cfg.shot_net_margin_coef,
                    side_margin_m=cfg.shot_side_margin_m,
                    base_margin_m=cfg.shot_base_margin_m,
                    out_margin_coef=cfg.shot_out_margin_coef,
                    own_side_coef=cfg.shot_own_side_coef,
                )
                est_z = torch.minimum(ball_z_before[hids], sh_loc[hids, 2])
                valid_open_serve = (
                    (base.initial_hitter[:m][hids] == learner_side[hids])
                    & (base.hit_count[:m][hids, learner_side[hids]] == 1)
                    & (base.hit_count[:m][hids, opp_side[hids]] == 0)
                )
                foul_imm = base.serve_height_fault[:m][hids] | base.double_hit_fault[:m][hids]
                shot_rew = shot_rew + wide_save_bonus(
                    sh_p_c[:, 1],
                    shot_info["clean_legal"],
                    forehand_bonus=cfg.wide_fh_save_bonus,
                    backhand_bonus=cfg.wide_bh_save_bonus,
                )
                if cfg.serve_margin_coef != 0.0:
                    shot_rew = shot_rew + serve_height_margin_penalty(
                        valid_open_serve,
                        est_z,
                        safe_height=cfg.serve_margin_height,
                        coef=cfg.serve_margin_coef,
                    )
                place_rew, place_info = dynamic_placement_reward(
                    shot_info,
                    feats[hids, 112:114],
                    feats[hids, 117:119],
                    est_z,
                    learner_tilt[hids],
                    (~valid_open_serve) & (~foul_imm) & (~fell[hids]),
                    placement_bonus=cfg.placement_bonus,
                )
                shot_rew = shot_rew + place_rew
                place_valid = place_info["eligible"]
                placement_eligible += int(place_valid.sum().item())
                placement_score_sum += float(place_info["placement_score"][place_valid].sum().item())
                placement_reward_sum += float(place_rew.sum().item())
                placement_d_open_sum += float(place_info["d_open"][place_valid].sum().item())
                placement_v_req_sum += float(place_info["v_req"][place_valid].sum().item())
                acc_shot_shaping[hids] += shot_rew
                contacted[hids] = True
                clean_shot[hids] = shot_info["clean_legal"] & (~foul_imm)
                post_steps[hids] = 0

            # Advance post-contact upright verification counter (only for branches already contacted earlier)
            post_active = live_before & contacted & (~first_hit)
            post_steps[post_active] += 1

            # Check terminal rally outcomes (exact V6 fault penalties)
            term_mask = (base.rally_resolved[:m] | terminated[:m]) & live_before
            tout_mask = (~term_mask) & truncated[:m] & live_before
            done_mask = term_mask | tout_mask
            if bool(term_mask.any().item()):
                loser = base.rally_loser[:m]
                valid = term_mask & (loser >= 0) & (loser <= 1)
                lost = valid & (loser == learner_side)
                won = valid & (loser == opp_side)
                foul_t = base.serve_height_fault[:m] | base.double_hit_fault[:m]
                out_t = (~foul_t) & base.out_fault[:m]
                net_t = (~foul_t) & (~out_t) & base.net_fault[:m]
                onside_t = own_side_landing_loss(
                    base.shuttle_landed[:m],
                    loser,
                    base.last_hitter[:m],
                    foul_t | out_t | net_t,
                )
                own_fault_now = lost & (foul_t | out_t | net_t | onside_t)
                own_fault |= own_fault_now
                acc_fault_pen += float(cfg.fault_penalty) * (lost & foul_t).float()
                acc_fault_pen += float(cfg.out_penalty) * (lost & out_t).float()
                acc_fault_pen += float(cfg.net_penalty) * (lost & net_t).float()
                acc_fault_pen += float(cfg.own_side_landing_penalty) * (lost & onside_t).float()
                # Net-cord winners judged legal by PhysX after learner contact count as clean
                real_winner = won & contacted & (~fell) & (base.last_hitter[:m] == learner_side)
                clean_shot |= real_winner

            # Determine which live branches finish on this step
            non_fall_done = (~is_fall_case) & (
                done_mask
                | fell
                | (contacted & (post_steps >= int(cfg.post_contact_steps)))
                | ((~contacted) & ((step + 1) >= non_fall_contact_deadline))
            )
            fall_done = is_fall_case & (done_mask | fell | ((step + 1) >= fall_target_steps))
            branch_done |= live_before & (non_fall_done | fall_done)

            h_cur = h_next.detach()
            learner_last_a = exec_act.detach()
            ref_h_cur = ref_h_next.detach()
            cur_reset = torch.zeros_like(cur_reset)

    # 7. Compute 3-tier monotonic returns and Critic-Free GRPO group advantages (stochastic g=1..G-1 only)
    branch_returns, branch_recovered = score_grpo_branch_returns(
        is_fall_case=is_fall_case,
        contacted=contacted,
        clean_shot=clean_shot,
        own_fault=own_fault,
        fell=fell,
        min_racket_dist=min_rk_dist,
        shot_shaping=acc_shot_shaping,
        fault_pen=acc_fault_pen,
        stab_pen=acc_stab_pen,
        smooth_pen=acc_smooth_pen,
        fall_penalty=cfg.fall_penalty,
    )

    ret_2d = branch_returns.view(b, g)
    rec_2d = branch_recovered.view(b, g)
    dist_2d = min_rk_dist.view(b, g)
    fell_2d = fell.view(b, g)

    det_rec = rec_2d[:, 0]  # [B] deterministic probe
    stoch_ret = ret_2d[:, 1:]  # [B, G-1]
    stoch_rec = rec_2d[:, 1:]  # [B, G-1]
    stoch_dist = dist_2d[:, 1:]  # [B, G-1]
    stoch_fell = fell_2d[:, 1:]  # [B, G-1]

    is_miss_case = torch.tensor([c.failure_kind == "missed_return" for c in cases], dtype=torch.bool, device=dev)
    allow_prog = torch.tensor(
        [
            (c.failure_kind == "missed_return")
            and ((c.case_id in frontier_ids) or (scores_by_id.get(c.case_id, {}).get("p_feas", 0.5) >= cfg.dead_thresh))
            for c in cases
        ],
        dtype=torch.bool,
        device=dev,
    )

    adv_stoch, case_weights, gate_counts = compute_grpo_group_advantages(
        stoch_ret,
        stoch_rec,
        stoch_dist,
        stoch_fell,
        is_miss_case=is_miss_case,
        allow_progress_shaping=allow_prog,
        min_dist_gain=cfg.min_dist_gain,
        max_progress_dist=cfg.max_progress_dist,
        min_return_std=cfg.min_return_std,
        progress_weight=cfg.progress_weight,
        adv_clip=cfg.adv_clip,
    )

    # 8. Update pool outcomes & feed frontier/surprise breakthroughs back into Saveability Critic
    breakthrough_feats: list[torch.Tensor] = []
    kind_det_ok: Counter[str] = Counter()
    kind_tot: Counter[str] = Counter()
    kind_stoch_ok: Counter[str] = Counter()
    n_frontier_det_ok = 0
    n_frontier_stoch_ok = 0
    g_s = g - 1
    for b_idx, c in enumerate(cases):
        d_ok = bool(det_rec[b_idx].item())
        s_ok = int(stoch_rec[b_idx].sum().item())
        failure_pool.record_grpo_outcome(
            c.case_id,
            det_recovered=d_ok,
            stoch_recoveries=s_ok,
            stoch_branches=g_s,
            step=int(iteration),
        )
        kind_tot[c.failure_kind] += 1
        kind_det_ok[c.failure_kind] += int(d_ok)
        kind_stoch_ok[c.failure_kind] += s_ok
        is_front = c.case_id in frontier_ids
        if is_front:
            n_frontier_det_ok += int(d_ok)
            n_frontier_stoch_ok += int(s_ok > 0)
        p_pi_c = scores_by_id.get(c.case_id, {}).get("p_pi", 0.5)
        if (
            saveability_critic is not None
            and c.failure_kind == "missed_return"
            and (d_ok or s_ok > 0)
            and (is_front or p_pi_c < cfg.breakthrough_p_pi_thresh)
            and c.saveability_feats is not None
        ):
            breakthrough_feats.append(c.saveability_feats.reshape(1, -1))

    n_breakthroughs = len(breakthrough_feats)
    if saveability_critic is not None and breakthrough_feats:
        saveability_critic.add_grpo_breakthroughs(
            torch.cat(breakthrough_feats, dim=0), repeats=cfg.breakthrough_repeats
        )

    # 9. Critic-Free GRPO PPO update strictly on active cases' stochastic branches (g = 1..G-1)
    active_case_ids = (case_weights > 0.0).nonzero(as_tuple=False).squeeze(-1)
    if len(active_case_ids) > 0 and actual_steps > 0:
        sel_cols: list[int] = []
        sel_adv_list: list[torch.Tensor] = []
        sel_w_list: list[torch.Tensor] = []
        for c_id_t in active_case_ids:
            ci = int(c_id_t.item())
            base_m = ci * g
            for br in range(1, g):
                sel_cols.append(base_m + br)
            sel_adv_list.append(adv_stoch[ci])
            sel_w_list.append(case_weights[ci].expand(g_s))
        sel_t = torch.tensor(sel_cols, dtype=torch.long, device=dev)
        seq_adv = torch.cat(sel_adv_list, dim=0)
        seq_weight = torch.cat(sel_w_list, dim=0)

        ppo_metrics = update_actor_grpo_critic_free(
            student,
            feats=buf_feats[:actual_steps, sel_t],
            resets=buf_resets[:actual_steps, sel_t],
            h0=h0_init[sel_t],
            latent_actions=buf_latent[:actual_steps, sel_t],
            old_mu=buf_old_mu[:actual_steps, sel_t],
            old_logp=buf_old_logp[:actual_steps, sel_t],
            ref_mu=buf_ref_mu[:actual_steps, sel_t],
            mask=buf_mask[:actual_steps, sel_t],
            seq_adv=seq_adv,
            seq_weight=seq_weight,
            branch_std_act=branch_std_act[sel_t],
            branch_rho=branch_rho[sel_t],
            base_std=base_std,
            leg_idx=leg_idx,
            upper_idx=upper_idx,
            head_idx=head_idx,
            active_idx=active_idx,
            cfg=cfg,
        )
    else:
        ppo_metrics = {
            "GRPO/updates": 0.0,
            "GRPO/pi_loss": 0.0,
            "GRPO/approx_kl": 0.0,
            "GRPO/clip_frac": 0.0,
            "GRPO/leg_kl_ref": 0.0,
            "GRPO/up_kl_ref": 0.0,
        }

    elapsed = time.time() - t0
    metrics: dict[str, float] = {
        "GRPO/skipped": 0.0,
        "GRPO/cases": float(b),
        "GRPO/branches": float(g),
        "GRPO/frontier_cases": float(len(frontier_ids)),
        "GRPO/frontier_breakthroughs": float(n_frontier_stoch_ok),
        "GRPO/frontier_det_ok": float(n_frontier_det_ok),
        "GRPO/breakthroughs": float(n_breakthroughs),
        "GRPO/active_recovery_cases": float(gate_counts["active_recovery"]),
        "GRPO/active_progress_cases": float(gate_counts["active_progress"]),
        "GRPO/skipped_zero_recovery": float(gate_counts["skipped_zero_recovery"]),
        "GRPO/skipped_low_contrast": float(gate_counts["skipped_low_contrast"]),
        "GRPO/det_recovery_rate": float(det_rec.float().mean().item()),
        "GRPO/stoch_recovery_rate": float(stoch_rec.float().mean().item()),
        "GRPO/any_stoch_recovery_rate": float(stoch_rec.any(dim=-1).float().mean().item()),
        "GRPO/fall_rate": float(fell_2d[:, 1:].float().mean().item()),
        "GRPO/mean_return": float(stoch_ret.mean().item()),
        "GRPO/rollout_steps": float(actual_steps),
        "GRPO/placement_score": placement_score_sum / float(max(1, placement_eligible)),
        "GRPO/placement_reward": placement_reward_sum / float(max(1, placement_eligible)),
        "GRPO/placement_d_open": placement_d_open_sum / float(max(1, placement_eligible)),
        "GRPO/placement_v_req": placement_v_req_sum / float(max(1, placement_eligible)),
        "GRPO/placement_eligible": float(placement_eligible),
        "GRPO/elapsed_sec": float(elapsed),
        **ppo_metrics,
    }
    for kind, tot in sorted(kind_tot.items()):
        metrics[f"GRPO/det_rec/{kind}"] = float(kind_det_ok[kind]) / float(max(1, tot))
        metrics[f"GRPO/stoch_rec/{kind}"] = float(kind_stoch_ok[kind]) / float(max(1, tot * g_s))
    return metrics
