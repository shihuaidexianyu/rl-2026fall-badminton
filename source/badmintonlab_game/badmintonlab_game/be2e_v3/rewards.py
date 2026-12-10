"""Event-based and dense stability reward helpers for V3 self-play."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e_v2.ballistic_solver import _rk4_step


def own_side_landing_loss(
    shuttle_landed: torch.Tensor,
    rally_loser: torch.Tensor,
    last_hitter: torch.Tensor,
    has_called_fault: torch.Tensor,
) -> torch.Tensor:
    """Identify shots that land on the hitter's own half without an explicit fault call."""
    return shuttle_landed & (last_hitter >= 0) & (last_hitter == rally_loser) & ~has_called_fault


def stability_margin_penalty(
    h_rel: torch.Tensor,
    tilt_rad: torch.Tensor,
    ang_vel_xy_norm: torch.Tensor,
    already_fell: torch.Tensor,
    dt: float = 0.02,
    *,
    tilt_margin_rad: float = 0.65,
    tilt_coef: float = 0.0,
    height_margin_m: float = 0.50,
    height_coef: float = 0.0,
    brake_tilt_thresh: float = 0.55,
    brake_angvel_margin: float = 3.5,
    brake_angvel_coef: float = 0.0,
) -> torch.Tensor:
    """Zero-at-ideal dense pre-fall stability shaping (masked once already fallen).

    All coefficients are non-positive (matching ``train_rl_v3`` penalty conventions).
    Normal upright play and athletic lunges (``tilt <= 0.65 rad``, ``h_rel >= 0.50 m``)
    incur exactly zero penalty; dangerous lean, collapse, or high-tilt rotational spikes
    during post-hit recovery and braking receive smooth quadratic gradients before
    crossing the binary fall cliff.
    """
    active = (~already_fell).float()
    pen = torch.zeros_like(h_rel, dtype=torch.float32)
    if tilt_coef != 0.0:
        tilt_excess = (tilt_rad - tilt_margin_rad).clamp(0.0, 0.65)
        pen = pen + (tilt_coef * dt) * tilt_excess.square() * active
    if height_coef != 0.0:
        h_excess = ((height_margin_m - h_rel) / 0.10).clamp(0.0, 2.0)
        pen = pen + (height_coef * dt) * h_excess.square() * active
    if brake_angvel_coef != 0.0:
        av_excess = (ang_vel_xy_norm - brake_angvel_margin).clamp(0.0, 5.0)
        leaning = (tilt_rad > brake_tilt_thresh).float()
        pen = pen + (brake_angvel_coef * dt) * leaning * av_excess.square() * active
    return pen


def rally_win_loss_reward(
    won: torch.Tensor,
    lost: torch.Tensor,
    learner_fell: torch.Tensor,
    *,
    win_reward: float = 1.0,
    void_win_on_fall: bool = False,
) -> torch.Tensor:
    """Compute rally outcome reward, optionally voiding win credit when the learner fell."""
    eff_won = won & (~learner_fell) if void_win_on_fall else won
    return win_reward * (eff_won.float() - lost.float())


def serve_height_margin_penalty(
    valid_opening_serve: torch.Tensor,
    est_contact_z: torch.Tensor,
    *,
    safe_height: float = 1.08,
    margin_span: float = 0.10,
    coef: float = 0.0,
) -> torch.Tensor:
    """One-shot quadratic warning penalty when a legal opening serve approaches the 1.15 m ceiling."""
    if coef == 0.0:
        return torch.zeros_like(est_contact_z, dtype=torch.float32)
    excess = ((est_contact_z - safe_height) / max(margin_span, 1e-4)).clamp(0.0, 2.0)
    return coef * valid_opening_serve.float() * excess.square()


def compute_ballistic_aux_loss(
    aux_pred: torch.Tensor,
    priv_feats: torch.Tensor,
    *,
    hit_weight: float = 0.5,
    phys_weight: float = 0.5,
    sample_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Phase-2 auxiliary ballistic loss on ``h_t`` directly from privileged critic targets.

    Uses only the 4 pure-physics targets already computed in ``build_privileged_critic_feats``:
      - ``priv_feats[..., 0:2]``: normalized ``land_xy / 6.7``
      - ``priv_feats[..., 2]``: normalized ``t_land / 2.5``
      - ``priv_feats[..., 3]``: ``should_hit`` binary target
      - ``priv_feats[..., 4:6]``: ``(is_serve, incoming)`` mask for landing regression

    Intentionally excludes V2 tactical placement targets (``aux_pred[..., 4:11]``) so Phase-2 RL
    retains exact court-line / drag awareness without being pulled back toward V2's tactics.
    """
    sh_target = priv_feats[..., 3]
    valid_bool = torch.ones_like(sh_target, dtype=torch.bool) if sample_mask is None else sample_mask.bool()
    valid = valid_bool.to(dtype=sh_target.dtype)
    valid_denom = valid.sum().clamp_min(1.0)
    safe_aux_hit = torch.where(valid_bool, aux_pred[..., 3], torch.zeros_like(sh_target))
    safe_sh_target = torch.where(valid_bool, sh_target, torch.zeros_like(sh_target))
    hit_map = F.binary_cross_entropy_with_logits(safe_aux_hit, safe_sh_target, reduction="none")
    loss_hit = torch.where(valid_bool, hit_map, torch.zeros_like(hit_map)).sum() / valid_denom
    inc_bool = ((priv_feats[..., 4] > 0.5) | (priv_feats[..., 5] > 0.5)) & valid_bool
    inc_mask = inc_bool.to(dtype=sh_target.dtype).unsqueeze(-1)
    inc_denom = inc_mask.sum().clamp_min(1.0)
    safe_aux_phys = torch.where(inc_bool.unsqueeze(-1), aux_pred[..., 0:3], torch.zeros_like(aux_pred[..., 0:3]))
    safe_priv_phys = torch.where(inc_bool.unsqueeze(-1), priv_feats[..., 0:3], torch.zeros_like(priv_feats[..., 0:3]))
    phys_map = F.smooth_l1_loss(safe_aux_phys, safe_priv_phys, beta=0.1, reduction="none")
    loss_phys = torch.where(inc_bool.unsqueeze(-1), phys_map, torch.zeros_like(phys_map)).sum() / (3.0 * inc_denom)
    loss_aux = hit_weight * loss_hit + phys_weight * loss_phys
    with torch.no_grad():
        hit_map_correct = (aux_pred[..., 3] > 0.0) == (sh_target > 0.5)
        hit_acc = (
            torch.where(valid_bool, hit_map_correct, torch.zeros_like(hit_map_correct)).to(dtype=sh_target.dtype).sum()
            / valid_denom
        )
    return loss_aux, hit_acc


def partition_opponent_courts(
    num_courts: int,
    frac_self: float,
    frac_hist: float,
    frac_v2: float,
    frac_v1: float,
) -> tuple[int, int, int, int]:
    """Partition ``num_courts`` into ``(n_self, n_hist, n_v2, n_v1)`` summing exactly to ``num_courts``."""
    fracs = (float(frac_self), float(frac_hist), float(frac_v2), float(frac_v1))
    if num_courts <= 0:
        raise ValueError("num_courts must be positive")
    if any(f < 0.0 for f in fracs):
        raise ValueError(f"Opponent fractions must be non-negative, got {fracs}")
    total = sum(fracs)
    if total <= 0.0:
        raise ValueError("At least one opponent fraction must be positive")
    norm = [f / total for f in fracs]
    exact = [p * num_courts for p in norm]
    counts = [int(x) for x in exact]
    remainder = num_courts - sum(counts)
    if remainder > 0:
        order = sorted(range(4), key=lambda i: (exact[i] - counts[i], norm[i]), reverse=True)
        for i in order[:remainder]:
            counts[i] += 1
    return counts[0], counts[1], counts[2], counts[3]


@torch.no_grad()
def outgoing_shot_quality_reward(
    ball_pos_canon: torch.Tensor,
    ball_vel_canon: torch.Tensor,
    *,
    clean_shot_bonus: float = 0.0,
    net_margin_m: float = 0.16,
    net_margin_coef: float = 0.0,
    side_margin_m: float = 0.30,
    base_margin_m: float = 0.30,
    out_margin_coef: float = 0.0,
    own_side_coef: float = 0.0,
    dt: float = 0.01,
    max_steps: int = 250,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Training-only zero-delay shot-quality reward evaluated at the exact moment of learner contact.

    Predicts the outgoing shuttle trajectory in the canonical learner frame (own court ``x < 0``,
    opponent court ``x > 0``, net at ``x = 0``, singles lines ``|x| <= 6.70``, ``|y| <= 2.59``)
    using the exact aerodynamic RK4 ODE, providing instant contact-frame credit assignment to cut
    unforced net faults, sideline/baseline outs, and own-side shanks without discouraging swings.

    All margin/error coefficients are non-positive; ``clean_shot_bonus`` is non-negative.
    Never exported into ``policy.pt``.
    """
    k = ball_pos_canon.shape[0]
    dev = ball_pos_canon.device
    if k == 0:
        empty_f = torch.empty((0,), device=dev, dtype=torch.float32)
        empty_b = torch.empty((0,), device=dev, dtype=torch.bool)
        return empty_f, {
            "clean_legal": empty_b,
            "will_net_fault": empty_b,
            "will_out_fault": empty_b,
            "will_own_side": empty_b,
            "land_xy": torch.empty((0, 2), device=dev, dtype=torch.float32),
            "t_land": empty_f,
            "landed": empty_b,
            "net_clearance": empty_f,
        }

    half_len = float(BS.COURT_HALF_LEN)
    singles_w = float(BS.SINGLES_HALF_W)
    doubles_w = float(BS.DOUBLES_HALF_W)
    landing_z = float(BS.LANDING_Z)

    p = ball_pos_canon.float().clone()
    v = ball_vel_canon.float().clone()

    landed = p[:, 2] <= landing_z
    land_p = p.clone()
    t_land = torch.zeros(k, dtype=torch.float32, device=dev)
    crossed_net = torch.zeros(k, dtype=torch.bool, device=dev)
    will_net_fault = torch.zeros(k, dtype=torch.bool, device=dev)
    net_clearance = torch.full((k,), 1.0, dtype=torch.float32, device=dev)

    max_abs_x = p[:, 0].abs().clone()
    max_abs_y = p[:, 1].abs().clone()
    will_out_fault = (max_abs_x > half_len) | (max_abs_y > singles_w)

    t_now = 0.0
    for step_idx in range(max_steps):
        stopped = landed | will_net_fault | will_out_fault
        if step_idx % 8 == 0 and bool(stopped.all()):
            break
        live = ~stopped
        p_new, v_new = _rk4_step(p, v, dt)

        # Outgoing net crossing (-x -> +x at x = 0)
        cross_out = live & (~crossed_net) & (p[:, 0] <= 0.0) & (p_new[:, 0] > 0.0)
        if bool(cross_out.any()):
            dx = (p_new[:, 0] - p[:, 0]).clamp_min(1e-9)
            f_n = ((-p[:, 0]) / dx).clamp(0.0, 1.0)
            y_c = p[:, 1] + f_n * (p_new[:, 1] - p[:, 1])
            z_c = p[:, 2] + f_n * (p_new[:, 2] - p[:, 2])
            net_h = BS.net_height_at_y(y_c)
            clr = z_c - net_h
            crossed_net = crossed_net | cross_out
            net_clearance = torch.where(cross_out, clr, net_clearance)
            fault_now = cross_out & (y_c.abs() <= doubles_w) & (z_c < net_h)
            will_net_fault = will_net_fault | fault_now

        # Ground landing (z <= landing_z)
        live_after_net = live & (~will_net_fault)
        hit_g = live_after_net & (p_new[:, 2] <= landing_z)
        if bool(hit_g.any()):
            dz = (p[:, 2] - p_new[:, 2]).clamp_min(1e-9)
            f_g = ((p[:, 2] - landing_z) / dz).clamp(0.0, 1.0)
            p_g = p + f_g.unsqueeze(-1) * (p_new - p)
            land_p = torch.where(hit_g.unsqueeze(-1), p_g, land_p)
            t_land = torch.where(hit_g, t_now + f_g * dt, t_land)
            max_abs_x = torch.where(hit_g, torch.maximum(max_abs_x, p_g[:, 0].abs()), max_abs_x)
            max_abs_y = torch.where(hit_g, torch.maximum(max_abs_y, p_g[:, 1].abs()), max_abs_y)
            oob_g = hit_g & ((p_g[:, 0].abs() > half_len) | (p_g[:, 1].abs() > singles_w))
            will_out_fault = will_out_fault | oob_g
            landed = landed | hit_g

        still_live = live_after_net & (~landed)
        if bool(still_live.any()):
            max_abs_x = torch.where(still_live, torch.maximum(max_abs_x, p_new[:, 0].abs()), max_abs_x)
            max_abs_y = torch.where(still_live, torch.maximum(max_abs_y, p_new[:, 1].abs()), max_abs_y)
            oob_s = still_live & ((p_new[:, 0].abs() > half_len) | (p_new[:, 1].abs() > singles_w))
            will_out_fault = will_out_fault | oob_s

        p = torch.where(live.unsqueeze(-1), p_new, p)
        v = torch.where(live.unsqueeze(-1), v_new, v)
        t_now += dt

    land_p = torch.where(landed.unsqueeze(-1), land_p, p)
    t_land = torch.where(landed, t_land, torch.full_like(t_land, dt * float(max_steps)))
    land_x = land_p[:, 0]
    land_y = land_p[:, 1]

    will_own_side = (~crossed_net) & (~will_net_fault) & (~will_out_fault) & (land_x <= 0.0)
    clean_legal = (
        crossed_net
        & (~will_net_fault)
        & (~will_out_fault)
        & (land_x > 0.15)
        & (land_x < half_len)
        & (land_y.abs() < singles_w)
    )

    rew = torch.zeros(k, dtype=torch.float32, device=dev)
    if clean_shot_bonus != 0.0:
        rew = rew + float(clean_shot_bonus) * clean_legal.float()
    if net_margin_coef != 0.0:
        shortfall = ((float(net_margin_m) - net_clearance) / max(float(net_margin_m), 1e-4)).clamp(0.0, 1.5)
        rew = rew + float(net_margin_coef) * crossed_net.float() * shortfall.square()
    if out_margin_coef != 0.0:
        side_safe = max(0.0, singles_w - float(side_margin_m))
        base_safe = max(0.0, half_len - float(base_margin_m))
        side_exc = ((max_abs_y - side_safe) / max(float(side_margin_m), 1e-4)).clamp(0.0, 1.5)
        base_exc = ((max_abs_x - base_safe) / max(float(base_margin_m), 1e-4)).clamp(0.0, 1.5)
        out_exc = torch.maximum(side_exc, base_exc)
        rew = rew + float(out_margin_coef) * (crossed_net | will_out_fault).float() * out_exc.square()
    if own_side_coef != 0.0:
        rew = rew + float(own_side_coef) * will_own_side.float()

    info = {
        "clean_legal": clean_legal,
        "will_net_fault": will_net_fault,
        "will_out_fault": will_out_fault,
        "will_own_side": will_own_side,
        "land_xy": land_p[:, :2],
        "t_land": t_land,
        "landed": landed,
        "net_clearance": net_clearance,
    }
    return rew, info


def dynamic_placement_reward(
    shot_info: dict[str, torch.Tensor],
    opponent_xy_canon: torch.Tensor,
    opponent_vel_xy_canon: torch.Tensor,
    contact_z: torch.Tensor,
    tilt_rad: torch.Tensor,
    eligible: torch.Tensor,
    *,
    placement_bonus: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reward legal outgoing shots that move the predicted opponent away from the landing point.

    Coordinates use the canonical learner frame (opponent court ``x > 0``). ``eligible`` must
    exclude non-contact samples, opening serves, and fallen learners. Near/far telemetry identifies
    front-court (``land_x < 2.0``) and back-court (``land_x > 4.5``) landings; lateral telemetry
    identifies landings on the opposite side of the centerline from the predicted opponent. Rates
    are normalized by the number of eligible, clean, landed shots and are zero for an empty set.
    """
    if placement_bonus < 0.0:
        raise ValueError(f"placement_bonus must be non-negative, got {placement_bonus}")

    land_xy = shot_info["land_xy"].float()
    t_land = shot_info["t_land"].float()
    landed = shot_info["landed"].bool()
    clean_legal = shot_info["clean_legal"].bool()
    net_clearance = shot_info["net_clearance"].float()
    opponent_xy = opponent_xy_canon.float()
    opponent_vel_xy = opponent_vel_xy_canon.float()
    contact_z = contact_z.float()
    tilt_rad = tilt_rad.float()

    p_hat = opponent_xy + 0.30 * opponent_vel_xy
    p_hat = torch.stack(
        (p_hat[:, 0].clamp(0.40, 6.50), p_hat[:, 1].clamp(-2.45, 2.45)),
        dim=-1,
    )
    d_open = torch.linalg.vector_norm(land_xy - p_hat, dim=-1)
    v_req = (d_open - 0.85).clamp_min(0.0) / (t_land - 0.15).clamp_min(0.20)
    placement_score = 0.5 * (d_open / 5.0).clamp(0.0, 1.0) + 0.5 * (v_req / 2.5).clamp(0.0, 1.0)

    finite = (
        torch.isfinite(land_xy).all(dim=-1)
        & torch.isfinite(t_land)
        & torch.isfinite(net_clearance)
        & torch.isfinite(p_hat).all(dim=-1)
        & torch.isfinite(contact_z)
        & torch.isfinite(tilt_rad)
    )
    valid = clean_legal & landed & eligible.bool() & finite
    contact_gate = ((contact_z - 0.75) / 0.55).clamp(0.0, 1.0)
    balance_gate = ((1.05 - tilt_rad) / 0.40).clamp(0.0, 1.0)
    land_x, land_y = land_xy.unbind(dim=-1)
    edge_gate = (torch.minimum(6.70 - land_x, 2.59 - land_y.abs()) / 0.25).clamp(0.0, 1.0)
    net_gate = (net_clearance / 0.12).clamp(0.0, 1.0)
    reward = float(placement_bonus) * placement_score * valid.float()
    reward = reward * contact_gate * balance_gate * edge_gate * net_gate
    reward = torch.where(valid, reward, torch.zeros_like(reward))

    near_mask = valid & (land_x < 2.0)
    far_mask = valid & (land_x > 4.5)
    lateral_mask = valid & (land_y * p_hat[:, 1] < 0.0)
    valid_denom = valid.float().sum().clamp_min(1.0)
    info = {
        "d_open": d_open,
        "v_req": v_req,
        "placement_score": placement_score,
        "eligible": valid,
        "near_mask": near_mask,
        "far_mask": far_mask,
        "lateral_mask": lateral_mask,
        "near_rate": near_mask.float().sum() / valid_denom,
        "far_rate": far_mask.float().sum() / valid_denom,
        "lateral_rate": lateral_mask.float().sum() / valid_denom,
    }
    return reward, info


def wide_save_bonus(
    hit_y_canon: torch.Tensor,
    clean_legal: torch.Tensor,
    *,
    wide_y_thresh: float = 1.0,
    forehand_bonus: float = 0.0,
    backhand_bonus: float = 0.0,
) -> torch.Tensor:
    """Extra contact-frame bonus for cleanly returning wide sideline balls.

    In canonical Player-0 court coordinates (facing +x toward the net), ``y < 0`` is the
    right-hand forehand side and ``y > 0`` is the left-hand backhand side.
    """
    rew = torch.zeros_like(hit_y_canon, dtype=torch.float32)
    if forehand_bonus != 0.0:
        is_wide_fh = clean_legal & (hit_y_canon < -float(wide_y_thresh))
        rew = rew + float(forehand_bonus) * is_wide_fh.float()
    if backhand_bonus != 0.0:
        is_wide_bh = clean_legal & (hit_y_canon > float(wide_y_thresh))
        rew = rew + float(backhand_bonus) * is_wide_bh.float()
    return rew


def miss_proximity_penalty(
    missed_incoming: torch.Tensor,
    min_racket_dist: torch.Tensor,
    land_y_canon: torch.Tensor,
    *,
    coef: float = 0.0,
    forehand_y_thresh: float = 0.9,
    forehand_mult: float = 1.5,
    backhand_mult: float = 1.0,
    dist_deadzone_m: float = 0.15,
    dist_clip_m: float = 2.0,
) -> torch.Tensor:
    """Terminal distance-to-shuttle penalty on standing misses, with side-specific weighting.

    Gives direct credit assignment to close the final ~30 cm gap on wide forehand/backhand
    sideline balls without injecting per-step distance-shaping noise during normal swings.
    """
    if coef == 0.0:
        return torch.zeros_like(min_racket_dist, dtype=torch.float32)
    excess = (min_racket_dist - float(dist_deadzone_m)).clamp(0.0, float(dist_clip_m))
    weight = torch.where(
        land_y_canon < -float(forehand_y_thresh),
        torch.full_like(excess, float(forehand_mult)),
        torch.where(
            land_y_canon > float(forehand_y_thresh),
            torch.full_like(excess, float(backhand_mult)),
            torch.ones_like(excess),
        ),
    )
    return float(coef) * missed_incoming.float() * weight * excess
