"""Pure-torch reward primitives for Stage 1 locomotion and Stage 2 ball-intercept hitting (plan_ac.md §4–5).

Every function is simulator-free so all anti-hacking properties (monotonic progress, smooth
boundaries, linear-decay clawback, backswing-invariant approach, forehand/backhand mirror symmetry)
are unit-tested directly. Terms are additive; the one kernel x kernel product is
:func:`racket_target_score`, where position and face orientation must hold together.
"""

from __future__ import annotations

import torch

from .ball_state import net_height_at_y


def gauss(err_sq: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
    return torch.exp(-err_sq / (sigma * sigma))


# Verified cliff-free right-arm ready posture (Waist=0, grip_z=0.86 m, sweet_z=1.35 m, +X elev=+14.4 deg).
# Keeps CoM centered (margin 9.5 cm) and unlocks gradient-cliff-free access to both mid/high forehand & backhand.
RACKET_READY_RIGHT_ARM: dict[str, float] = {
    "Right_Shoulder_Pitch": -0.62,
    "Right_Shoulder_Roll": 1.31,
    "Right_Elbow_Pitch": -0.76,
    "Right_Elbow_Yaw": 1.55,
}

BH_GUARD: dict[str, float] = {
    "Right_Shoulder_Pitch": -0.22,
    "Right_Shoulder_Roll": 1.43,
    "Right_Elbow_Pitch": 0.83,
    "Right_Elbow_Yaw": 1.83,
}


def racket_ready_kernel(
    err_sq: torch.Tensor,
    sigma: float = 0.25,
    sigma_wide: float = 1.10,
) -> torch.Tensor:
    """Wide + narrow bell on mean-squared right-arm joint error ``mean(dq^2)`` (rad^2).

    A single narrow bell (``sigma=0.30``) collapses to ~0.0015 at the official hanging pose
    (RMS 0.77 rad from ``RACKET_READY_RIGHT_ARM``), leaving zero gradient to lift the arm.
    With ``sigma_wide=1.10`` the wide bell's steepest slope (``sigma_wide / sqrt(2) = 0.78 rad``)
    lands directly on the hanging pose while ``sigma=0.25`` refines precision once lifted.
    """
    return 0.55 * gauss(err_sq, sigma_wide) + 0.45 * gauss(err_sq, sigma)


def stage2_arm_guard_reward(
    arm_err_sq: torch.Tensor,
    tilt: torch.Tensor,
    fallen: torch.Tensor,
    ball_inc: torch.Tensor,
    is_serve: torch.Tensor,
    t_pred_hit: torch.Tensor,
    has_contact: torch.Tensor,
    dt_hit: torch.Tensor,
    *,
    weight: float = 0.35,
    sigma: float = 0.25,
    sigma_wide: float = 1.10,
    release_s: float = 0.45,
    post_swing_s: float = 0.55,
    tilt_full: float = 0.30,
    tilt_zero: float = 0.55,
) -> torch.Tensor:
    """Lightweight non-swing racket-ready guard reward for Stage 2.

    Strictly gated OFF during serve drop (avoiding >1.15 m high-serve faults), backswing/swing
    lead-in (``t_pred_hit < release_s``), post-contact follow-through (``0 <= dt_hit <= post_swing_s``),
    and falls. Uses an athletic tilt gate (``0.30..0.55 rad``) so forward sprint lean keeps full credit.
    """
    if weight <= 0.0:
        return torch.zeros_like(arm_err_sq)
    upright = (1.0 - (tilt - tilt_full) / max(tilt_zero - tilt_full, 1e-4)).clamp(0.0, 1.0)
    pre_swing = ball_inc & ((t_pred_hit < release_s) | is_serve)
    post_swing = has_contact & (dt_hit >= 0.0) & (dt_hit <= post_swing_s)
    active = (~fallen) & (~pre_swing) & (~post_swing)
    kern = racket_ready_kernel(arm_err_sq, sigma=sigma, sigma_wide=sigma_wide)
    return weight * upright * active.to(dtype=arm_err_sq.dtype) * kern


def directional_cap(direction_h: torch.Tensor, caps: torch.Tensor) -> torch.Tensor:
    """Elliptical speed cap from shared or per-environment ``(fwd, lat, back)`` limits."""
    u = direction_h / direction_h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    cx = torch.where(u[:, 0] >= 0.0, caps[..., 0], caps[..., 2])
    return 1.0 / ((u[:, 0] / cx).square() + (u[:, 1] / caps[..., 1]).square()).sqrt().clamp_min(1e-9)


def racket_failure(
    racket_on_ground: torch.Tensor, active: torch.Tensor, fallen: torch.Tensor, failed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-shot racket-ground failure mask during non-hitting locomotion commands."""
    event = racket_on_ground & active & (~fallen) & (~failed)
    return event, failed | event


# ------------------------------------------------------------------ Stage 1 primitives
def braking_vel_ref(
    e_p: torch.Tensor,
    cap_along: torch.Tensor,
    a_brake: float = 2.5,
    r_dead: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Braking-envelope target velocity ``v_ref (N, 2)`` and its speed magnitude ``(N,)``.

    ``v_mag(d) = min(cap_along, sqrt(2 * a_brake * max(d - r_dead, 0)))``.
    """
    dist = e_p.norm(dim=-1)
    env_speed = torch.sqrt((2.0 * a_brake * (dist - r_dead).clamp_min(0.0)))
    speed = torch.minimum(cap_along, env_speed)
    direction = e_p / dist.clamp_min(1e-6).unsqueeze(-1)
    return direction * speed.unsqueeze(-1), speed


def phase_select(travel: torch.Tensor, base: float, travel_value: float | None) -> torch.Tensor:
    """Per-env float: ``travel_value`` where ``travel`` is set (if configured), else the global ``base``."""
    base_t = torch.full(travel.shape, float(base), device=travel.device)
    if travel_value is None:
        return base_t
    return torch.where(travel, torch.full_like(base_t, float(travel_value)), base_t)


def adaptive_vel_track(
    v_h: torch.Tensor,
    v_ref: torch.Tensor,
    w_narrow: float = 3.0,
    w_wide: float = 1.5,
    w_lin: float = 1.0,
    subtract_zero_baseline: bool = False,
    moving_thresh: float = 0.15,
    gauss_gate: torch.Tensor | None = None,
    sigma_narrow_frac: float = 0.20,
    sigma_narrow_min: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Narrow + wide Gaussian + SIGNED linear forward-projection velocity tracking.

    * By default (``subtract_zero_baseline=False``), Gaussian tracking provides a positive
      alive baseline (preventing suicide diving under gentle fall penalties) while the
      signed linear projection ``w_lin * clip((v_h . u_ref) / |v_ref|, -1, 1)`` adds a
      strong forward gradient at ``v = 0`` whose integral over zero-displacement torso sway is 0.
    * When ``subtract_zero_baseline=True``, the zero-velocity Gaussian value is subtracted
      and optional ``gauss_gate`` scales the Gaussian terms during moving commands.
    * ``sigma_narrow_frac``/``sigma_narrow_min`` set the narrow kernel width ``max(frac * |v_ref|, min)``.
      At high ``|v_ref|`` a 0.20 fraction leaves the narrow kernel ~0 below 60% of the reference, so a
      walking policy sees no narrow-kernel gradient toward running speed; a wider fraction restores it.
    """
    ref_speed = v_ref.norm(dim=-1)
    err_sq = (v_h - v_ref).square().sum(dim=-1)
    sig_n = (sigma_narrow_frac * ref_speed).clamp_min(sigma_narrow_min)
    sig_w = (0.50 * ref_speed).clamp_min(0.60)
    k_n = gauss(err_sq, sig_n)
    k_w = gauss(err_sq, sig_w)
    moving = ref_speed > moving_thresh
    u_ref = v_ref / ref_speed.clamp_min(1e-6).unsqueeze(-1)
    v_along_signed = (v_h * u_ref).sum(dim=-1)
    lin_term = (
        w_lin * (v_along_signed / ref_speed.clamp_min(0.30)).clamp(-1.0, 1.0)
        if w_lin != 0.0
        else torch.zeros_like(ref_speed)
    )
    if subtract_zero_baseline:
        ref_sq = ref_speed.square()
        k_n_eff = torch.where(moving, (k_n - gauss(ref_sq, sig_n)).clamp_min(0.0), k_n)
        k_w_eff = torch.where(moving, (k_w - gauss(ref_sq, sig_w)).clamp_min(0.0), k_w)
        fwd_pos = (~moving) | (v_along_signed > 0.0)
        k_n_eff = k_n_eff * fwd_pos.float()
        k_w_eff = k_w_eff * fwd_pos.float()
        if gauss_gate is not None:
            g = torch.where(moving, gauss_gate, torch.ones_like(gauss_gate))
            k_n_eff = k_n_eff * g
            k_w_eff = k_w_eff * g
        rew = w_narrow * k_n_eff + w_wide * k_w_eff + torch.where(moving, lin_term, torch.zeros_like(lin_term))
        return rew, k_n_eff
    rew = w_narrow * k_n + w_wide * k_w + torch.where(moving, lin_term, torch.zeros_like(lin_term))
    return rew, k_n


def best_distance_progress(
    dist: torch.Tensor,
    min_dist_so_far: torch.Tensor,
    active: torch.Tensor,
    weight_per_meter: float = 2.0,
    radius_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Monotonic best-distance progress event reward (unhackable by oscillation).

    Telescopes strictly to ``weight_per_meter * max(0, d_0 - max(d_final, radius_floor))``.
    Returns ``(reward_event, updated_min_dist)``.
    """
    eff_dist = dist.clamp_min(radius_floor)
    delta = (min_dist_so_far - eff_dist).clamp_min(0.0)
    updated = torch.where(active, torch.minimum(min_dist_so_far, eff_dist), min_dist_so_far)
    reward = weight_per_meter * delta * active.float()
    return reward, updated


def early_arrival_bonus(
    just_arrived: torch.Tensor,
    t_ref: torch.Tensor,
    t_elapsed: torch.Tensor,
    base_bonus: float = 2.0,
    speed_bonus: float = 2.0,
) -> torch.Tensor:
    """One-shot reward on completing 0.30 s continuous stability; faster arrival pays more."""
    ratio = (t_ref / t_elapsed.clamp_min(0.2)).clamp(0.0, 1.5)
    return (base_bonus + speed_bonus * ratio) * just_arrived.float()


# ------------------------------------------------------------------ Stage 2 primitives
def interval_approach_kernel(
    dist: torch.Tensor,
    sigma: float = 0.30,
    sigma_wide: float = 0.95,
) -> torch.Tensor:
    """Dual-kernel racket-ball proximity score in ``(0, 1]`` (wide arm-reach + narrow sweet-spot)."""
    d_sq = dist.square()
    return 0.55 * gauss(d_sq, sigma_wide) + 0.45 * gauss(d_sq, sigma)


def best_score_progress(
    active: torch.Tensor,
    score: torch.Tensor,
    best: torch.Tensor,
    contact_now: torch.Tensor,
    contact_score: torch.Tensor,
    weight: float | torch.Tensor = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Telescoping best-so-far progress in ``[0, 1]``: pays ``weight * max(0, score - best)``.

    Pulling back (a backswing) never costs anything and oscillating cannot farm: the total over a shot is
    ``weight * final_best``. On the contact step the score is ``contact_score`` instead, so a clean contact
    tops the shot up to that value at once. Returns ``(reward_event, updated_best)``.
    """
    k_now = torch.where(contact_now, contact_score, score)
    k_now = torch.nan_to_num(k_now, nan=0.0).clamp(0.0, 1.0)
    elig = active | contact_now
    delta = (k_now - best).clamp_min(0.0) * elig.float()
    updated = torch.where(elig, torch.maximum(best, k_now), best)
    return weight * delta, updated


def out_progress_reward(
    hit_x: torch.Tensor,
    pred_land_x: torch.Tensor,
    pred_net_y: torch.Tensor,
    pred_net_z: torch.Tensor,
    v_out_x: torch.Tensor,
    crossed_out: torch.Tensor,
    weight: float = 2.5,
) -> torch.Tensor:
    """40 ms post-contact physical bridge reward: forward progress + smooth net-clearance kernel."""
    forward_prog = ((pred_land_x - hit_x) / 6.0).clamp(0.0, 1.0)
    target_z = net_height_at_y(pred_net_y) + 0.15
    deficit = (target_z - pred_net_z).clamp_min(0.0)
    net_kern = gauss(deficit.square(), 0.80) * (crossed_out & (v_out_x > 1.0)).float()
    return weight * (0.5 * forward_prog + 0.5 * net_kern)


def landing_accuracy_reward(
    pred_land_xy: torch.Tensor,
    target_land_xy: torch.Tensor,
    net_clear_pred: torch.Tensor,
    w_exp: float = 6.0,
    w_lin: float = 0.5,
    sigma: float = 1.5,
) -> torch.Tensor:
    """40 ms placement reward for any predicted net-clearing shot (smooth pullback even if long/wide)."""
    d = (pred_land_xy - target_land_xy).norm(dim=-1)
    raw = w_exp * torch.exp(-d / max(float(sigma), 1e-3)) - w_lin * d.clamp(0.0, 5.0)
    return raw * net_clear_pred.float()


def arc_net_height(shot_arc: torch.Tensor, tempo: bool = False) -> torch.Tensor:
    """Net crossing height (m) a ``shot_arc in [-1, 1]`` command asks for (flat drive -> high clear)."""
    return 2.60 + 1.05 * shot_arc if tempo else 2.65 + 1.0 * shot_arc


def arc_match_reward(
    pred_net_z: torch.Tensor,
    shot_arc: torch.Tensor,
    legal_pred: torch.Tensor,
    weight: float = 2.0,
    sigma: float = 0.65,
) -> torch.Tensor:
    """40 ms net-clearance height match for ``shot_arc in [-1, 1]`` (1.65 m flat <-> 3.65 m high)."""
    z_target = arc_net_height(shot_arc)
    return weight * gauss((pred_net_z - z_target).square(), sigma) * legal_pred.float()


def tempo_arc_match_reward(
    pred_net_z: torch.Tensor,
    pred_t_land: torch.Tensor,
    v_out_z: torch.Tensor,
    contact_z: torch.Tensor,
    shot_arc: torch.Tensor,
    net_clear_pred: torch.Tensor,
    legal_pred: torch.Tensor,
    *,
    weight: float = 2.5,
    smash_weight: float = 3.5,
    sigma_z: float = 0.65,
    sigma_t: float = 0.30,
) -> torch.Tensor:
    """Scheme A Tempo / Smash-to-Lob reward for ``shot_arc in [-1, 1]`` (zero interface change).

    * ``shot_arc = -1.0`` (Jump-Smash / Fast Drive): tight net clearance (~1.55 m), minimum
      flight time to floor (``t_target = 0.45 s``), downward outgoing ``v_out_z < 0``, and
      high-point airborne interception ``contact_z > 1.45 m``.
    * ``shot_arc = +1.0`` (High Defensive Clear): high net clearance (~3.65 m) and long
      hang-time (``t_target = 1.35 s``).
    """
    z_target = arc_net_height(shot_arc, tempo=True)
    t_target = 0.90 + 0.45 * shot_arc
    z_k = gauss((pred_net_z - z_target).square(), sigma_z)
    t_k = gauss((pred_t_land - t_target).square(), sigma_t)
    tempo = weight * (0.55 * z_k + 0.45 * t_k) * legal_pred.float()

    smash_ask = (-shot_arc - 0.20).clamp(0.0, 0.80) / 0.80
    high_gain = ((contact_z - 1.45) / 0.65).clamp(0.0, 1.2)
    down_gain = ((2.0 - v_out_z) / 8.0).clamp(0.0, 1.2)
    smash_bonus = smash_weight * smash_ask * (0.55 * high_gain + 0.45 * down_gain) * net_clear_pred.float()
    return tempo + smash_bonus


def airborne_contact_score(
    contact_z: torch.Tensor,
    root_z: torch.Tensor,
    both_air: torch.Tensor,
    *,
    z_floor: float = 1.35,
    z_span: float = 0.50,
    root_floor: float = 0.68,
    root_span: float = 0.14,
    true_air_z: float = 0.74,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly contact-coupled airborne high-point jump-smash score & true-airborne mask.

    * Pays 0.0 whenever ``contact_z <= z_floor`` (1.35 m) — eliminates early bunny-hop & land-then-hit hacks!
    * Smooth gradient pulling BOTH ``contact_z`` (1.35 -> 1.95 m) and pelvis lift at contact (0.68 -> 0.82 m)
      plus true airborne clearance (``both_air & root_z >= 0.74``) into exact temporal synchronization.
    """
    high_frac = ((contact_z - z_floor) / max(float(z_span), 1e-3)).clamp(0.0, 1.2)
    lift_at_hit = ((root_z - root_floor) / max(float(root_span), 1e-3)).clamp(0.0, 1.2)
    in_air_hit = both_air & (root_z >= true_air_z)
    score = high_frac * (0.20 + 0.40 * lift_at_hit + 0.60 * in_air_hit.to(dtype=contact_z.dtype))
    return score, in_air_hit


FOREHAND = 1
BACKHAND = -1


def struck_racket_face(ball_offset_w: torch.Tensor, face_normal_w: torch.Tensor) -> torch.Tensor:
    """Which physical racket face touched the shuttle: ``+1`` = ``+X`` (forehand), ``-1`` = ``-X`` (backhand).

    ``ball_offset_w`` is shuttle centre minus racket centre at the contact substep and ``face_normal_w`` the
    racket ``+X`` axis. A shuttle resting on a face lies on that face's side of the racket plane, so the sign
    of the projection names the face. No threshold, no robot yaw, no court direction.
    """
    side = (ball_offset_w * face_normal_w).sum(-1)
    return torch.where(side >= 0.0, FOREHAND, BACKHAND).to(torch.int8)


def face_court_aim(
    contact_pos: torch.Tensor,
    face_normal_w: torch.Tensor,
    face_sign: torch.Tensor,
    *,
    max_up_deg: float = 60.0,
    net_half_width: float = 3.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Does a racket face point into the opponent's court? Returns ``(off_deg, elev_deg)``.

    ``contact_pos`` is the contact point in the court frame (robot on ``x < 0``, net at ``x = 0``),
    ``face_normal_w`` the racket ``+X`` axis and ``face_sign`` the face (``+1`` = ``+X``, ``-1`` = ``-X``).
    The face points into the opponent's court when the ray along its outward normal from the contact point

    * passes the net plane between the posts (``|y| <= net_half_width``),
    * passes it above the net top, and
    * is not steeper than ``max_up_deg`` (a face turned to the sky sends the shuttle up, not across).

    There is no preferred shot: a contact below the net needs an upward face, a contact high above it
    may point down (smash) as long as the ray still clears the net. ``off_deg`` is how many degrees the
    normal lies outside that set (0 inside; the largest of the lateral, net and sky violations) and
    ``elev_deg`` the outward normal's elevation (negative = downward).
    """
    n = face_normal_w * face_sign.to(face_normal_w.dtype).unsqueeze(-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    elev = torch.rad2deg(torch.atan2(n[:, 2], n[:, :2].norm(dim=-1)))
    heading = torch.atan2(n[:, 1], n[:, 0])  # 0 = straight at the opponent (+x)
    d_net = (-contact_pos[:, 0]).clamp_min(0.05)
    y_c = contact_pos[:, 1]
    hi = torch.atan2(float(net_half_width) - y_c, d_net)
    lo = torch.atan2(-float(net_half_width) - y_c, d_net)
    lateral_off = torch.rad2deg((heading - hi).clamp_min(0.0) + (lo - heading).clamp_min(0.0))
    cos_h = torch.cos(heading).clamp_min(0.05)
    y_net = (y_c + d_net * torch.tan(heading.clamp(-1.52, 1.52))).clamp(-float(net_half_width), float(net_half_width))
    clear_elev = torch.rad2deg(torch.atan2(net_height_at_y(y_net) - contact_pos[:, 2], d_net / cos_h))
    net_off = (clear_elev - elev).clamp_min(0.0)
    sky_off = (elev - float(max_up_deg)).clamp_min(0.0)
    off = torch.maximum(lateral_off, torch.maximum(net_off, sky_off))
    return off, elev


def quat_axis_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """First column of the rotation matrix of ``(w, x, y, z)`` quaternions: the racket's ``+X`` face normal."""
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)


def target_face_normal(v_in: torch.Tensor, v_out: torch.Tensor) -> torch.Tensor:
    """Racket-face normal that turns the incoming shuttle velocity ``v_in`` into ``v_out``.

    A frictionless racket changes the shuttle velocity only along its face normal, so the face has to be
    normal to ``v_out - v_in`` however fast it swings: the swing speed sets how far the shuttle flies, not
    which way the face points. The normal faces the incoming shuttle and leans toward the shot.
    """
    d = v_out - v_in
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def face_normal_error(face_axis_x: torch.Tensor, face_sign: torch.Tensor, target_normal: torch.Tensor) -> torch.Tensor:
    """Angle in ``[0, pi]`` rad between a racket face's outward normal and the target normal.

    ``face_axis_x`` is the racket ``+X`` axis, ``face_sign`` the face judged: ``+1`` the ``+X`` face (forehand),
    ``-1`` the ``-X`` face (backhand), ``0`` whichever face is closer (serves name no face).
    """
    cos = (face_axis_x * target_normal).sum(-1)
    cos = torch.where(face_sign == 0, cos.abs(), face_sign.to(cos.dtype) * cos)
    return torch.acos(cos.clamp(-1.0, 1.0))


def target_normal_kernel(angle: torch.Tensor, sigma: float = 0.50, sigma_wide: float = 1.60) -> torch.Tensor:
    """Wide + narrow bell on the face-normal error (rad): 1 at 0, ~0.21 at 90 deg, ~0.01 at 180 deg.

    The wide bell keeps a slope over the whole half-turn, so a face far off still learns which way to turn;
    the narrow one asks for precision near the target. Both act at once, nothing is annealed.
    """
    a_sq = angle.square()
    return 0.55 * gauss(a_sq, sigma_wide) + 0.45 * gauss(a_sq, sigma)


def racket_target_score(
    dist: torch.Tensor,
    angle: torch.Tensor,
    *,
    sigma: float = 0.30,
    sigma_wide: float = 0.95,
    normal_sigma: float = 0.50,
    normal_sigma_wide: float = 1.60,
) -> torch.Tensor:
    """Target racket state in ``(0, 1]``: the sweet spot on the shuttle and the required face along the target
    normal, at the same instant.

    ``dist`` is sweet spot to shuttle centre, so being at the hit point too early or too late is simply far
    from the shuttle. The product is deliberate: approaching with the wrong face (the shuttle would have to
    pass through the racket to reach the required face) scores about 1% of a correct approach, and both
    kernels keep a wide component so neither factor is ever flat.
    """
    pos = interval_approach_kernel(dist, sigma=sigma, sigma_wide=sigma_wide)
    return pos * target_normal_kernel(angle, sigma=normal_sigma, sigma_wide=normal_sigma_wide)


def contact_center_score(local_yz: torch.Tensor, half_y: float = 0.07, half_z: float = 0.10) -> torch.Tensor:
    """1 at the racket-head centre, falling linearly to 0 at the frame edge (elliptic radius); NaN -> 0."""
    r = ((local_yz[..., 0] / half_y).square() + (local_yz[..., 1] / half_z).square()).sqrt()
    return torch.nan_to_num((1.0 - r).clamp(0.0, 1.0), nan=0.0)


def judged_face(prefer_forehand: torch.Tensor, is_serve: torch.Tensor) -> torch.Tensor:
    """Face the approach is judged on: ``+1`` forehand, ``-1`` backhand, ``0`` either (serves name no face)."""
    face = torch.where(prefer_forehand, FOREHAND, BACKHAND).to(torch.int8)
    return torch.where(is_serve, torch.zeros_like(face), face)


def racket_target_step(
    sub_dist: torch.Tensor,
    sub_axis_x: torch.Tensor,
    face: torch.Tensor,
    target_normal: torch.Tensor,
    **sigmas: float,
) -> torch.Tensor:
    """Best :func:`racket_target_score` over a control step's substeps, ``(N,)``.

    ``sub_dist`` ``(S, N)`` is sweet spot to shuttle per substep (large outside the hitting window),
    ``sub_axis_x`` ``(S, N, 3)`` the racket ``+X`` axis per substep, ``face`` ``(N,)`` the judged face.
    """
    err = face_normal_error(sub_axis_x, face.unsqueeze(0), target_normal.unsqueeze(0))
    return racket_target_score(sub_dist, err, **sigmas).amax(dim=0)


def racket_face_approach_step(
    sub_dist: torch.Tensor,
    sub_axis_x: torch.Tensor,
    required_face: torch.Tensor,
    target_normal: torch.Tensor,
    *,
    sigma: float = 0.30,
    sigma_wide: float = 0.95,
    normal_sigma: float = 0.50,
    normal_sigma_wide: float = 1.60,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the peak correct-face score and peak wrong-face severity for a control step.

    ``required_face`` uses ``+1`` for forehand, ``-1`` for backhand and ``0`` when neither is required.
    Position proximity weights the signed face contrast at each substep. Reduce each sign separately so
    a distant or correctly aligned substep cannot hide a wrong-face approach at another substep.
    """
    req = required_face.unsqueeze(0)
    other = -req
    target = target_normal.unsqueeze(0)
    required_err = face_normal_error(sub_axis_x, req, target)
    other_err = face_normal_error(sub_axis_x, other, target)
    required_score = target_normal_kernel(required_err, sigma=normal_sigma, sigma_wide=normal_sigma_wide)
    other_score = target_normal_kernel(other_err, sigma=normal_sigma, sigma_wide=normal_sigma_wide)
    contrast = required_score - other_score
    position = interval_approach_kernel(sub_dist, sigma=sigma, sigma_wide=sigma_wide)
    contrast = contrast * position * (required_face != 0).unsqueeze(0).to(position.dtype)
    return contrast.clamp_min(0.0).amax(dim=0), (-contrast).clamp_min(0.0).amax(dim=0)


def wrong_face_approach_penalty(
    wrong_face_score: torch.Tensor,
    side_strength: torch.Tensor,
    active: torch.Tensor,
    *,
    weight: float = 4.0,
    dt: float = 0.02,
) -> torch.Tensor:
    """Dense per-second penalty while the opposite face is better aligned near the shuttle."""
    scale = side_strength.to(wrong_face_score.dtype) * active.to(wrong_face_score.dtype)
    return -float(weight) * wrong_face_score * scale * float(dt)


def contact_face_terms(
    struck: torch.Tensor,
    required: torch.Tensor,
    is_serve: torch.Tensor,
    axis_x: torch.Tensor,
    target_normal: torch.Tensor,
    *,
    normal_sigma: float = 0.50,
    normal_sigma_wide: float = 1.60,
    wrong_face_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The forehand/backhand binding at contact: ``(match, normal_err_rad, face_score, face_mult)``.

    ``match``: the face that struck is the face the shot requires (serves always match). ``normal_err_rad``:
    angle of the struck face (serves: the closer face) to the target normal. ``face_score``: ``match`` x
    :func:`target_normal_kernel`. ``face_mult``: what the contact and outcome rewards are multiplied by,
    1 for a match and ``wrong_face_scale`` otherwise.
    """
    match = (struck == required) | is_serve
    err = face_normal_error(axis_x, torch.where(is_serve, torch.zeros_like(struck), struck), target_normal)
    score = match.to(err.dtype) * target_normal_kernel(err, sigma=normal_sigma, sigma_wide=normal_sigma_wide)
    mult = float(wrong_face_scale) + (1.0 - float(wrong_face_scale)) * match.to(err.dtype)
    return match, err, score, mult


def hit_quality_bonus(
    local_yz: torch.Tensor,
    face_score: torch.Tensor,
    eligible: torch.Tensor,
    *,
    center_weight: float = 1.5,
    normal_weight: float = 2.0,
    half_y: float = 0.07,
    half_z: float = 0.10,
) -> torch.Tensor:
    """Contact quality for an eligible (required-face) hit: shuttle near the head centre + face along the target
    normal. Only racket-frame quantities, so a forehand and its mirrored backhand score the same."""
    quality = center_weight * contact_center_score(local_yz, half_y, half_z) + normal_weight * face_score
    return torch.where(eligible, quality, torch.zeros_like(quality))


def serve_height_warning_penalty(
    contact_z: torch.Tensor,
    is_serve_contact: torch.Tensor,
    warn_z: float = 1.08,
    limit_z: float = 1.15,
    max_pen: float = 2.0,
) -> torch.Tensor:
    """Smooth warning penalty in ``(1.08, 1.15]`` before the hard 1.15 m fault."""
    in_band = is_serve_contact & (contact_z > warn_z) & (contact_z <= limit_z)
    frac = ((contact_z - warn_z) / (limit_z - warn_z)).clamp(0.0, 1.0)
    return -max_pen * frac * in_band.float()


def settle_shot_fault(new_fault: torch.Tensor, paid: torch.Tensor, penalty: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Settle the signed shot ledger exactly once, before any fall clawback."""
    zero = torch.zeros_like(paid)
    return torch.where(new_fault, penalty - paid, zero), torch.where(new_fault, zero, paid)


def smooth_fall_clawback(
    fell: torch.Tensor,
    has_contact: torch.Tensor,
    time_since_hit: torch.Tensor,
    shot_paid: torch.Tensor,
    c_max: float = 1.0,
    window_s: float = 1.5,
    cap_paid: float = 10.0,
) -> torch.Tensor:
    """Linearly decaying post-hit fall clawback (negative tensor), zero discontinuity at ``window_s``."""
    decay = (1.0 - time_since_hit / window_s).clamp(0.0, 1.0)
    active = fell & has_contact & (time_since_hit >= 0.0) & (time_since_hit < window_s)
    return -c_max * decay * shot_paid.clamp(0.0, cap_paid) * active.float()


def timeout_land_fallback(
    episode_length_buf: torch.Tensor,
    max_episode_length: int,
    has_contact: torch.Tensor,
    land_paid: torch.Tensor,
    fault: torch.Tensor,
    fallen: torch.Tensor,
    land_in_opp: torch.Tensor,
) -> torch.Tensor:
    """Episode-length-cut landing fallback for the one-shot ``land_in`` event.

    The episode is cut before the shuttle's actual landing can be observed, so a hit whose preview
    still lands in the opponent court is paid immediately. Only the external episode-length cut may
    trigger this: shot-end ``task_done`` fires after the shuttle has already landed (or faulted), so
    the real event or its exclusion has already been settled and including it would pay twice.
    """
    will_timeout = (episode_length_buf >= max_episode_length - 1) & (~fallen)
    return will_timeout & has_contact & (~land_paid) & (~fault) & land_in_opp


def phase_joint_power_cost(
    applied_torque: torch.Tensor,
    joint_vel: torch.Tensor,
    rated_torque: torch.Tensor,
    swing_mask: torch.Tensor,
    right_arm_mask: torch.Tensor,
    *,
    chase_mask: torch.Tensor | None = None,
    leg_mask: torch.Tensor | None = None,
    omega_ref: float = 8.0,
    neg_work_scale: float = 0.25,
    swing_arm_scale: float = 0.15,
    swing_other_scale: float = 0.50,
    chase_leg_scale: float = 0.35,
    idle_non_racket_mult: float = 1.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Three-phase normalized mechanical power cost & total effective motor power in Watts.

    * Positive mechanical work ``max(tau * qd, 0)`` is weighted 1.0x; eccentric/braking negative
      work ``|min(tau * qd, 0)|`` is weighted ``neg_work_scale`` (default 0.25x).
    * Per-joint normalization by ``rated_torque * omega_ref`` puts high-torque legs (130 N·m)
      and light arms/head (7–38 N·m) on equal dimensionless footing.
    * Three causal phases ("work hard when needed, stay effortless otherwise"):
      1. **Swing burst** (``swing_mask``): right arm relaxed to ``swing_arm_scale`` (0.15x) and
         legs/torso to ``swing_other_scale`` (0.50x) to preserve explosive swings & kinetic transfer.
      2. **Active chase/sprint** (``chase_mask``): leg joints relaxed to ``chase_leg_scale`` (0.35x)
         so full-court sprinting stays uninhibited while upper body stays tidy (1.0x).
      3. **Idle / recovery / stance**: non-racket joints penalized at ``idle_non_racket_mult`` (1.35x)
         and right arm at 1.0x to prune wasted twitching and flailing.
    Returns ``(normalized_power_cost (N,), raw_effective_watts (N,))``.
    """
    power = applied_torque * joint_vel
    eff_power = power.clamp_min(0.0) + neg_work_scale * (-power).clamp_min(0.0)
    raw_watts = eff_power.sum(dim=-1)

    denom = (rated_torque.to(device=power.device, dtype=power.dtype).clamp_min(1.0) * omega_ref).unsqueeze(0)
    norm_p = eff_power / denom

    arm_m = right_arm_mask.to(device=power.device, dtype=power.dtype).unsqueeze(0)
    in_sw = swing_mask.to(device=power.device, dtype=power.dtype).unsqueeze(-1)
    if chase_mask is not None and leg_mask is not None:
        in_ch = (chase_mask & (~swing_mask)).to(device=power.device, dtype=power.dtype).unsqueeze(-1)
        in_idle = (1.0 - in_sw) * (1.0 - in_ch)
        leg_m = leg_mask.to(device=power.device, dtype=power.dtype).unsqueeze(0)
        other_m = (1.0 - arm_m - leg_m).clamp_min(0.0)
        w_arm = in_sw * swing_arm_scale + (1.0 - in_sw) * 1.0
        w_leg = in_sw * swing_other_scale + in_ch * chase_leg_scale + in_idle * idle_non_racket_mult
        w_other = in_sw * swing_other_scale + in_ch * 1.0 + in_idle * idle_non_racket_mult
        weights = arm_m * w_arm + leg_m * w_leg + other_m * w_other
    else:
        w_arm = in_sw * swing_arm_scale + (1.0 - in_sw) * 1.0
        w_other = in_sw * 1.0 + (1.0 - in_sw) * idle_non_racket_mult
        weights = arm_m * w_arm + (1.0 - arm_m) * w_other
    return (norm_p * weights).mean(dim=-1), raw_watts


def chase_velocity_reward(
    root_xy: torch.Tensor,
    vel_xy: torch.Tensor,
    anchor_xy: torch.Tensor,
    active: torch.Tensor,
    *,
    v_target: float = 3.4,
    radius_floor: float = 0.65,
    weight: float = 2.5,
    turbo_boost: float = 0.0,
    v_fwd_h: torch.Tensor | None = None,
    turn_radius: float = 1.05,
    turn_boost: float = 0.0,
) -> torch.Tensor:
    """Signed sprint velocity projection toward incoming intercept anchor outside arm-reach radius.

    Zero-integral under oscillation, strictly masked off once within ``radius_floor`` so hitting
    alignment is never disturbed, and provides immediate 20 ms sprint acceleration gradients.
    When ``turn_boost > 0`` and ``v_fwd_h`` (forward speed in heading frame) is provided, also
    rewards pivoting the body to sprint forward toward far balls (``dist > turn_radius``) instead
    of slow sideways crab-shuffling.
    """
    delta = anchor_xy - root_xy
    dist = delta.norm(dim=-1)
    u = delta / dist.clamp_min(1e-6).unsqueeze(-1)
    v_toward = (vel_xy * u).sum(dim=-1)
    far = active & (dist > radius_floor)
    scaled = (v_toward / max(v_target, 1e-3)).clamp(-0.5, 1.0)
    if turbo_boost > 0.0:
        turbo = ((v_toward - 1.4) / max(v_target - 1.4, 0.5)).clamp(0.0, 1.5).square()
        scaled = scaled + float(turbo_boost) * turbo
    if turn_boost > 0.0 and v_fwd_h is not None:
        far_turn = active & (dist > turn_radius) & (v_toward > 0.25)
        fwd_term = (v_fwd_h.clamp_min(0.0) / max(v_target, 1e-3)).clamp(0.0, 1.2)
        scaled = scaled + float(turn_boost) * fwd_term * far_turn.to(dtype=vel_xy.dtype)
    return weight * scaled * far.to(dtype=vel_xy.dtype)


def elastic_height_cost(
    root_z: torch.Tensor,
    nominal_z: float,
    band: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Quadratic root-height deviation; when ``band=(lo, hi)`` is set, zero penalty inside crouch band."""
    if band is None:
        return (root_z - nominal_z).square()
    lo, hi = float(band[0]), float(band[1])
    below = (lo - root_z).clamp_min(0.0)
    above = (root_z - hi).clamp_min(0.0)
    return below.square() + above.square()


def foot_impact_soft_cost(
    foot_normal_force: torch.Tensor,
    robot_weight: float,
    *,
    bw_thresh: float = 2.5,
    max_excess: float = 5.0,
) -> torch.Tensor:
    """Clamped soft landing impact excess above ``bw_thresh`` body-weights per foot.

    Zero cost for compliant elastic strides (<= 2.5x BW), smoothly penalizes stiff-legged
    stomping force spikes while clamping 1 ms PhysX numerical peaks so gradients stay bounded.
    """
    bw = foot_normal_force / max(float(robot_weight), 1.0)
    excess = (bw - float(bw_thresh)).clamp(0.0, float(max_excess))
    return excess.square().sum(dim=-1)


def head_gimbal_cost(
    q_head_rel: torch.Tensor,
    qd_head: torch.Tensor,
    dq_head: torch.Tensor,
    *,
    pos_weight: float = 2.0,
    vel_weight: float = 0.35,
    rate_weight: float = 0.25,
    rate_scale: float = 4.0,
) -> torch.Tensor:
    """Dedicated head gimbal error (used inside positive exp(-cost) reward for zero suicide bias)."""
    pos_term = pos_weight * q_head_rel.square().sum(dim=-1)
    vel_term = vel_weight * qd_head.square().sum(dim=-1)
    rate_term = rate_weight * (dq_head / max(float(rate_scale), 1e-3)).square().sum(dim=-1)
    return pos_term + vel_term + rate_term


def positive_elastic_reward(cost: torch.Tensor, weight: float, scale: float = 1.0) -> torch.Tensor:
    """Strictly positive bounded Gaussian reward ``weight * exp(-cost / scale)`` in ``(0, weight]``.

    Preserves the exact same physical optimum (``cost -> 0``) as a negative penalty while
    mathematically eliminating suicide-diving incentives during long multi-shot rallies.
    """
    return float(weight) * torch.exp(-cost.clamp_min(0.0) / max(float(scale), 1e-6))
