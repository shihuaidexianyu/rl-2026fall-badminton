"""Event-based and dense stability reward helpers for V3 self-play."""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
    loss_hit = F.binary_cross_entropy_with_logits(aux_pred[..., 3], sh_target)
    inc_mask = ((priv_feats[..., 4] > 0.5) | (priv_feats[..., 5] > 0.5)).float().unsqueeze(-1)
    inc_denom = inc_mask.sum().clamp_min(1.0)
    loss_phys = (
        F.smooth_l1_loss(aux_pred[..., 0:3], priv_feats[..., 0:3], beta=0.1, reduction="none") * inc_mask
    ).sum() / (3.0 * inc_denom)
    loss_aux = hit_weight * loss_hit + phys_weight * loss_phys
    with torch.no_grad():
        hit_acc = ((aux_pred[..., 3] > 0.0) == (sh_target > 0.5)).float().mean()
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
