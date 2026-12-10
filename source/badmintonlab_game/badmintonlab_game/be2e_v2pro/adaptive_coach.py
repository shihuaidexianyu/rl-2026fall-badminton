"""Adaptive Weakness-Memory Coach & Physical-Envelope Precision Sparring Assist for Stage 4 ``V2-Pro``.

Zero-hack training discipline:
  - The Learner (submitted policy) NEVER receives privileged observations or physics assistance;
    it strictly consumes the official 115-D raw obs + frozen Stage 2A/2B execution stack.
  - Only the dedicated training Coach courts (e.g. 20% of courts alongside 40% Self + 30% PFSP Hist +
    10% 8-style RuleBase) use this module to (1) maintain an EMA failure heatmap over the 15 canonical
    court zones where the Learner loses rallies, (2) actively target high-failure zones, open corners
    against forward-creeping/deep-camping, wrong-foot momentum, and 2-shot diagonal drills, and
    (3) apply an optional post-contact ballistic precision blend STRICTLY AFTER the Coach robot makes
    real physical racket contact, clamped inside the real Booster T1 outgoing speed & legal court envelope.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.ball_feeder import ideal_return_velocity
from badmintonlab_game.be2e.ball_state import net_height_at_y, preview_ball_trajectory_fast
from badmintonlab_game.be2e.tactical import encode_tactical_action

# 3 depth bands x 5 lateral bands = 15 canonical target zones (in Coach canonical frame: target x > 0)
DEPTH_EDGES: tuple[float, float, float, float] = (0.85, 2.55, 4.35, 6.20)
LAT_EDGES: tuple[float, float, float, float, float, float] = (-2.35, -1.45, -0.50, 0.50, 1.45, 2.35)

DEPTH_NAMES: tuple[str, str, str] = ("front", "mid", "back")
LAT_NAMES: tuple[str, str, str, str, str] = ("wide_neg", "half_neg", "center", "half_pos", "wide_pos")
ZONE_NAMES: tuple[str, ...] = tuple(f"{d}_{l}" for d in DEPTH_NAMES for l in LAT_NAMES)
NUM_ZONES: int = len(ZONE_NAMES)  # 15

# Default (x_center, y_center, arc) per zone for crisp, physically realistic shots
_DEPTH_CENTERS: tuple[float, float, float] = (1.75, 3.45, 5.45)
_DEPTH_ARCS: tuple[float, float, float] = (-0.30, -0.45, 0.55)
_LAT_CENTERS: tuple[float, float, float, float, float] = (-1.92, -0.98, 0.0, 0.98, 1.92)

# Coach tactical mode IDs
MODE_WEAKNESS_SNIPER: int = 0
MODE_OPEN_CORNER_PUNISHER: int = 1
MODE_WRONG_FOOT: int = 2
MODE_TWO_SHOT_DIAGONAL: int = 3
MODE_ANTI_BIAS_CAMP: int = 4
MODE_PROBS: tuple[float, float, float, float, float] = (0.30, 0.20, 0.12, 0.08, 0.30)


def zone_index_from_target_xy(target_xy: torch.Tensor) -> torch.Tensor:
    """Map canonical target ``(x in [0, 6.7], y in [-2.6, 2.6])`` to zone index ``0..14``."""
    x = target_xy[:, 0]
    y = target_xy[:, 1]
    d_idx = torch.where(x < DEPTH_EDGES[1], 0, torch.where(x < DEPTH_EDGES[2], 1, 2))
    l_idx = torch.where(
        y < LAT_EDGES[1],
        0,
        torch.where(
            y < LAT_EDGES[2],
            1,
            torch.where(y < LAT_EDGES[3], 2, torch.where(y < LAT_EDGES[4], 3, 4)),
        ),
    )
    return (d_idx * 5 + l_idx).long()


def compute_precision_assist_velocity(
    hit_pos_canon: torch.Tensor,
    phys_vel_canon: torch.Tensor,
    target_xy_canon: torch.Tensor,
    arc_cmd: torch.Tensor,
    *,
    assist_alpha: float = 0.70,
    max_speed_mps: float = 28.0,
    min_speed_mps: float = 7.5,
    min_net_clearance_m: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend Coach's real post-contact velocity toward a physically realizable RK4 trajectory to ``target_xy``.

    Guarantees:
      1. Purely post-contact: only adjusts outgoing velocity from the robot's actual contact position.
      2. Realizable T1 envelope: output speed is strictly bounded in ``[min_speed_mps, max_speed_mps]``.
      3. Legal ballistics check: assisted velocity MUST cross the net above ``net_height + min_net_clearance_m``
         and land strictly inside legal singles boundaries ``x in [0.75, 6.45], |y| <= 2.48``; otherwise
         gracefully falls back to ``phys_vel_canon`` untouched.
    """
    n = hit_pos_canon.shape[0]
    if n == 0 or assist_alpha <= 0.0:
        return phys_vel_canon, torch.zeros((n,), dtype=torch.bool, device=hit_pos_canon.device)

    alpha = float(max(0.0, min(1.0, assist_alpha)))
    dev, dtype = hit_pos_canon.device, hit_pos_canon.dtype
    tgt = torch.stack(
        (target_xy_canon[:, 0].clamp(0.95, 6.15), target_xy_canon[:, 1].clamp(-2.32, 2.32)),
        dim=-1,
    )
    # Map arc in [-1, 1] to physically realistic net-crossing height [1.72, 2.95] m
    # Deep shots (> 4.5 m) naturally get slightly higher clearance so they stay within realistic T1 speed bounds.
    depth_lift = ((tgt[:, 0] - 4.0).clamp_min(0.0) * 0.22).clamp(0.0, 0.55)
    net_z_tgt = (2.10 + 0.55 * arc_cmd.clamp(-1.0, 1.0) + depth_lift).clamp(1.70, 3.15)

    # Solve drag-exact ideal outgoing velocity from real contact point
    v_ideal = ideal_return_velocity(
        hit_pos_canon,
        tgt,
        net_z_target=net_z_tgt,
        flight_times=(0.60, 0.80, 1.00, 1.25, 1.55, 1.85, 2.15),
        max_residual=0.15,
    )
    # If requested arc made v_ideal too fast (> max_speed_mps), retry minimum-speed lofted launch!
    speed_ideal = v_ideal.norm(dim=-1)
    too_fast = (~torch.isfinite(speed_ideal)) | (speed_ideal > max_speed_mps)
    if too_fast.any():
        v_slow = ideal_return_velocity(
            hit_pos_canon[too_fast],
            tgt[too_fast],
            net_z_target=None,
            flight_times=(0.85, 1.10, 1.35, 1.65, 1.95, 2.25),
            max_residual=0.20,
        )
        v_ideal = v_ideal.clone()
        v_ideal[too_fast] = v_slow

    v_blend = (1.0 - alpha) * phys_vel_canon + alpha * v_ideal

    def _is_realizable_legal(v_cand: torch.Tensor) -> torch.Tensor:
        spd = v_cand.norm(dim=-1)
        finite_spd = torch.isfinite(v_cand).all(dim=-1) & (spd >= min_speed_mps) & (spd <= max_speed_mps)
        pv = preview_ball_trajectory_fast(hit_pos_canon, v_cand)
        net_h = net_height_at_y(pv["net_y_out"])
        net_ok = pv["crossed_out"] & (pv["net_z_out"] >= net_h + min_net_clearance_m)
        land = pv["land_p"][:, :2]
        in_ok = (land[:, 0] >= 0.75) & (land[:, 0] <= 6.45) & (land[:, 1].abs() <= 2.48)
        return finite_spd & net_ok & in_ok

    blend_ok = _is_realizable_legal(v_blend)
    ideal_ok = _is_realizable_legal(v_ideal)
    # Prefer smooth blend when legal; else use clean realizable ideal; else keep physical velocity untouched
    use_blend = blend_ok
    use_ideal = (~blend_ok) & ideal_ok
    applied = use_blend | use_ideal
    vel_out = torch.where(
        use_blend.unsqueeze(-1),
        v_blend,
        torch.where(use_ideal.unsqueeze(-1), v_ideal, phys_vel_canon),
    )
    return vel_out, applied


class AdaptiveWeaknessCoach(nn.Module):
    """Stateful 15-zone weakness-memory tactical sparring Coach with optional post-contact precision assist."""

    def __init__(
        self,
        num_courts: int,
        device: torch.device | str,
        *,
        ema_alpha: float = 0.04,
        pfsp_power: float = 2.0,
        pfsp_floor: float = 0.06,
        assist_alpha: float = 0.70,
        max_assist_speed_mps: float = 28.0,
    ) -> None:
        super().__init__()
        self.num_courts = int(num_courts)
        self.device = torch.device(device)
        self.ema_alpha = float(ema_alpha)
        self.pfsp_power = float(pfsp_power)
        self.pfsp_floor = float(pfsp_floor)
        self.assist_alpha = float(assist_alpha)
        self.max_assist_speed_mps = float(max_assist_speed_mps)

        self._s_opp = OL.HL_SLICES["opp_hist"]
        self._s_ball = OL.HL_SLICES["ball_hist"]
        self._s_sem = OL.HL_SLICES["semantics"]

        # Precompute 15-zone center coordinates & default arcs
        cx = torch.tensor([_DEPTH_CENTERS[i // 5] for i in range(NUM_ZONES)], device=self.device)
        cy = torch.tensor([_LAT_CENTERS[i % 5] for i in range(NUM_ZONES)], device=self.device)
        carc = torch.tensor([_DEPTH_ARCS[i // 5] for i in range(NUM_ZONES)], device=self.device)
        self.register_buffer("zone_cx", cx)
        self.register_buffer("zone_cy", cy)
        self.register_buffer("zone_arc", carc)
        self.register_buffer("mode_probs", torch.tensor(MODE_PROBS, device=self.device))

        # Persistent weakness memory across rallies
        self.register_buffer("zone_loss_ema", torch.full((NUM_ZONES,), 0.50, device=self.device))
        self.register_buffer("zone_trials", torch.zeros((NUM_ZONES,), device=self.device))
        # Tracks Learner's outgoing landing lateral bias (in Coach's half: y > 0 = Learner hit right/Coach left,
        # y < 0 = Learner hit left/Coach right). Anti-bias camper stands on Learner's favorite flank!
        self.learner_attack_y_ema: float = 0.0
        self.ema_win_vs_coach: float = 0.50
        self.assist_applied_total: int = 0
        self.assist_attempt_total: int = 0
        self.assist_speed_ema: float = 0.0

        # Per-court episode state
        self.register_buffer("court_mode", torch.zeros((self.num_courts,), dtype=torch.long, device=self.device))
        self.register_buffer("court_zone", torch.zeros((self.num_courts,), dtype=torch.long, device=self.device))
        self.register_buffer("court_jitter", torch.zeros((self.num_courts, 2), device=self.device))
        self.register_buffer("court_camp_sign", torch.ones((self.num_courts,), device=self.device))
        self.register_buffer("court_camp_depth_x", torch.full((self.num_courts,), -3.35, device=self.device))
        self.register_buffer("last_target_xy", torch.zeros((self.num_courts, 2), device=self.device))
        self.last_target_xy[:, 0] = 3.50
        self.register_buffer("has_last_target", torch.zeros((self.num_courts,), dtype=torch.bool, device=self.device))
        self.register_buffer("assisted_this_shot", torch.zeros((self.num_courts,), dtype=torch.bool, device=self.device))

        self.reset_courts(torch.arange(self.num_courts, device=self.device))

    @torch.no_grad()
    def zone_sampling_probs(self) -> torch.Tensor:
        """PFSP-style weakness distribution: higher Learner loss EMA -> quadratically more Coach pressure."""
        weights = self.zone_loss_ema.clamp(0.02, 0.98).pow(self.pfsp_power) + self.pfsp_floor
        return weights / weights.sum().clamp_min(1e-8)

    @torch.no_grad()
    def reset_courts(self, court_ids: torch.Tensor) -> None:
        m = int(court_ids.numel())
        if m == 0:
            return
        modes = torch.multinomial(self.mode_probs, m, replacement=True)
        zones = torch.multinomial(self.zone_sampling_probs(), m, replacement=True)
        jitter = torch.empty((m, 2), device=self.device)
        jitter[:, 0].uniform_(-0.35, 0.35)
        jitter[:, 1].uniform_(-0.28, 0.28)
        self.court_mode[court_ids] = modes
        self.court_zone[court_ids] = zones
        self.court_jitter[court_ids] = jitter
        # Anti-bias flank camper: 70% camps directly on Learner's favorite attack flank (if |bias|>0.20m),
        # 30% camps on the opposite flank so Learner MUST read opponent position on BOTH sides!
        rand_sign = torch.where(torch.rand(m, device=self.device) < 0.5, 1.0, -1.0)
        if abs(self.learner_attack_y_ema) > 0.20:
            fav_sign = 1.0 if self.learner_attack_y_ema > 0.0 else -1.0
            camp_sign = torch.where(
                torch.rand(m, device=self.device) < 0.70,
                torch.full((m,), fav_sign, device=self.device),
                -torch.full((m,), fav_sign, device=self.device),
            )
        else:
            camp_sign = rand_sign
        self.court_camp_sign[court_ids] = camp_sign
        # 70% lateral flank camper (x=-3.35, y=+-1.50) + 30% depth camper (net x=-1.85 / deep x=-5.15, y=0)
        # Forces Learner to read BOTH lateral and depth opponent position (positive lat_away & dep_away shift!)
        u_depth = torch.rand(m, device=self.device)
        camp_dx = torch.where(
            u_depth < 0.15,
            torch.full((m,), -1.85, device=self.device),
            torch.where(u_depth < 0.30, torch.full((m,), -5.15, device=self.device), torch.full((m,), -3.35, device=self.device)),
        )
        self.court_camp_depth_x[court_ids] = camp_dx
        self.last_target_xy[court_ids, 0] = 3.50
        self.last_target_xy[court_ids, 1] = 0.0
        self.has_last_target[court_ids] = False
        self.assisted_this_shot[court_ids] = False

    @torch.no_grad()
    def resample_next_shot_target(self, court_ids: torch.Tensor) -> None:
        """Rotate per-court target after each Coach hit so multi-shot rallies drill varied & diagonal transitions."""
        m = int(court_ids.numel())
        if m == 0:
            return
        zones = torch.multinomial(self.zone_sampling_probs(), m, replacement=True)
        jitter = torch.empty((m, 2), device=self.device)
        jitter[:, 0].uniform_(-0.35, 0.35)
        jitter[:, 1].uniform_(-0.28, 0.28)
        self.court_zone[court_ids] = zones
        self.court_jitter[court_ids] = jitter

    @torch.no_grad()
    def act_commands(
        self,
        opp_hl_obs: torch.Tensor,
        court_ids: torch.Tensor,
        *,
        tie_sign: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute bounded ``(target_xy (M,2), arc (M,), home_xy (M,2), intercept_score (M,))`` for Coach courts."""
        m = opp_hl_obs.shape[0]
        dev, dtype = opp_hl_obs.device, opp_hl_obs.dtype
        if m == 0:
            z2 = torch.zeros((0, 2), device=dev, dtype=dtype)
            z1 = torch.zeros((0,), device=dev, dtype=dtype)
            return z2, z1, z2, z1

        # From Coach's canonical frame, ``opp`` IS the Learner!
        opp = opp_hl_obs[:, self._s_opp]
        ball = opp_hl_obs[:, self._s_ball]
        sem = opp_hl_obs[:, self._s_sem]

        lx = opp[:, 0] * 6.7
        ly = opp[:, 1] * 2.6
        lvx = opp[:, 4] * 3.0
        lvy = opp[:, 5] * 3.0
        ball_y = ball[:, 1] * 2.6
        is_serve = sem[:, 1] > 0.5
        opp_is_serve = sem[:, 2] > 0.5

        if tie_sign is None:
            tie_sign = torch.where((lx + ball_y) >= 0.0, 1.0, -1.0).to(dtype=dtype)
        open_side = torch.where(ly.abs() > 0.25, -torch.sign(ly), tie_sign)

        modes = self.court_mode[court_ids]
        zones = self.court_zone[court_ids]
        jit = self.court_jitter[court_ids].to(dtype=dtype)

        # Mode 0: Weakness-Memory Sniper (draws directly from 15-zone Learner failure heatmap!)
        tx_0 = (self.zone_cx[zones] + jit[:, 0]).clamp(1.10, 6.05)
        ty_0 = (self.zone_cy[zones] + jit[:, 1]).clamp(-2.25, 2.25)
        arc_0 = self.zone_arc[zones]

        # Mode 1: Open-Corner Anti-Creep Punisher (strictly punishes forward-creep with deep lobs & deep-camp with drops!)
        creep_front = lx < 3.40
        tx_1 = torch.where(creep_front, torch.full_like(lx, 5.75), torch.full_like(lx, 1.70))
        ty_1 = open_side * torch.where(creep_front, torch.full_like(lx, 1.95), torch.full_like(lx, 1.85))
        arc_1 = torch.where(creep_front, torch.full_like(lx, 0.70), torch.full_like(lx, -0.35))

        # Mode 2: Wrong-Foot Momentum Punisher ("打回头球" against Learner's velocity vector!)
        pred_x = (lx + 0.45 * lvx).clamp(1.0, 6.2)
        pred_y = (ly + 0.45 * lvy).clamp(-2.4, 2.4)
        wf_front = pred_x < 3.45
        tx_2 = torch.where(wf_front, torch.full_like(lx, 5.55), torch.full_like(lx, 1.95))
        wf_side = torch.where(lvy.abs() > 0.35, -torch.sign(lvy), open_side)
        ty_2 = wf_side * 1.95
        arc_2 = torch.where(wf_front, torch.full_like(lx, 0.55), torch.full_like(lx, -0.35))

        # Mode 3: Two-Shot Opposite-Diagonal Drill (forces back<->front & wide-FH<->wide-BH recovery!)
        prev = self.last_target_xy[court_ids].to(dtype=dtype)
        has_prev = self.has_last_target[court_ids]
        go_back = torch.where(has_prev, prev[:, 0] < 3.50, lx < 3.40)
        go_side = torch.where(has_prev, torch.where(prev[:, 1] >= 0.0, -1.0, 1.0), open_side)
        tx_3 = torch.where(go_back, torch.full_like(lx, 5.60), torch.full_like(lx, 1.75))
        ty_3 = go_side * 1.98
        arc_3 = torch.where(go_back, torch.full_like(lx, 0.65), torch.full_like(lx, -0.35))

        # Mode 4: Anti-Bias Flank Camper — camps wide on one side (70% on Learner's favorite spam corner),
        # leaving the opposite corner wide open; immediately punishes predictable hits back into open corner!
        tx_4 = torch.where(lx < 3.45, torch.full_like(lx, 5.60), torch.full_like(lx, 2.05))
        ty_4 = open_side * 1.98
        arc_4 = torch.where(lx < 3.45, torch.full_like(lx, 0.60), torch.full_like(lx, -0.30))

        tx = torch.where(
            modes == MODE_WEAKNESS_SNIPER,
            tx_0,
            torch.where(
                modes == MODE_OPEN_CORNER_PUNISHER,
                tx_1,
                torch.where(modes == MODE_WRONG_FOOT, tx_2, torch.where(modes == MODE_TWO_SHOT_DIAGONAL, tx_3, tx_4)),
            ),
        )
        ty = torch.where(
            modes == MODE_WEAKNESS_SNIPER,
            ty_0,
            torch.where(
                modes == MODE_OPEN_CORNER_PUNISHER,
                ty_1,
                torch.where(modes == MODE_WRONG_FOOT, ty_2, torch.where(modes == MODE_TWO_SHOT_DIAGONAL, ty_3, ty_4)),
            ),
        )
        arc = torch.where(
            modes == MODE_WEAKNESS_SNIPER,
            arc_0,
            torch.where(
                modes == MODE_OPEN_CORNER_PUNISHER,
                arc_1,
                torch.where(
                    modes == MODE_WRONG_FOOT, arc_2, torch.where(modes == MODE_TWO_SHOT_DIAGONAL, arc_3, arc_4)
                ),
            ),
        )

        # Varied legal serves (alternating deep flicks & corner serves within official rules)
        srv_deep = (modes % 2) == 0
        srv_tx = torch.where(srv_deep, torch.full_like(lx, 5.30), torch.full_like(lx, 3.90))
        srv_ty = tie_sign * 1.35
        srv_arc = torch.where(srv_deep, torch.full_like(lx, 0.45), torch.full_like(lx, 0.05))
        tx = torch.where(is_serve, srv_tx, tx).clamp(0.95, 6.15)
        ty = torch.where(is_serve, srv_ty, ty).clamp(-2.30, 2.30)
        arc = torch.where(is_serve, srv_arc, arc).clamp(-1.0, 1.0)

        # Balanced neutral Coach defense for modes 0..3; deliberate flank/depth camping for mode 4 (anti-bias unlock!)
        hx_std = torch.full_like(lx, -3.35)
        camp_dx = self.court_camp_depth_x[court_ids].to(dtype=dtype)
        is_depth_camp = (camp_dx - (-3.35)).abs() > 0.20
        hx_camp = torch.where(opp_is_serve, hx_std, camp_dx)
        hx = torch.where(modes == MODE_ANTI_BIAS_CAMP, hx_camp, hx_std)
        hy_std = torch.where(opp_is_serve, torch.zeros_like(lx), (0.18 * ball_y).clamp(-0.65, 0.65))
        hy_camp = torch.where(
            opp_is_serve | is_depth_camp,
            torch.zeros_like(lx),
            (self.court_camp_sign[court_ids].to(dtype=dtype) * 1.50).clamp(-1.55, 1.55),
        )
        hy = torch.where(modes == MODE_ANTI_BIAS_CAMP, hy_camp, hy_std)
        intercept_score = torch.full_like(lx, 0.85)
        return torch.stack((tx, ty), dim=-1), arc, torch.stack((hx, hy), dim=-1), intercept_score

    @torch.no_grad()
    def act_raw(
        self,
        opp_hl_obs: torch.Tensor,
        court_ids: torch.Tensor,
        *,
        tie_sign: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt, arc, home, ic = self.act_commands(opp_hl_obs, court_ids, tie_sign=tie_sign)
        return encode_tactical_action(tgt, arc, home, ic)

    @torch.no_grad()
    def record_zone_trials(self, target_xy_canon: torch.Tensor, failed_mask: torch.Tensor) -> None:
        """Update per-zone conditional failure EMA ``P(Learner fails to return | shot targeted zone z)``.

        ``target_xy_canon`` is the incoming shot's landing point expressed in Coach's canonical target frame
        (``x in [0, 6.7], y in [-2.6, 2.6]``, i.e. ``-land_xy_learner``). ``failed_mask`` is True when the
        Learner lost the point on that shot and False when the Learner cleanly returned it across the net.
        """
        if target_xy_canon.numel() == 0:
            return
        in_court = (
            (target_xy_canon[:, 0] >= 0.10)
            & (target_xy_canon[:, 0] <= 6.75)
            & (target_xy_canon[:, 1].abs() <= 2.65)
        )
        if not in_court.any():
            return
        z_ids = zone_index_from_target_xy(target_xy_canon[in_court])
        fail_f = failed_mask[in_court].float()
        counts = torch.bincount(z_ids, minlength=NUM_ZONES).float()
        fail_sum = torch.zeros((NUM_ZONES,), device=self.device)
        fail_sum.scatter_add_(0, z_ids, fail_f)
        seen = counts > 0.0
        if seen.any():
            batch_fail_rate = fail_sum[seen] / counts[seen]
            self.zone_loss_ema[seen] = (1.0 - self.ema_alpha) * self.zone_loss_ema[seen] + (
                self.ema_alpha * batch_fail_rate
            )
            self.zone_trials[seen] += counts[seen]

    @torch.no_grad()
    def record_coach_match_outcomes(
        self,
        is_coach_done: torch.Tensor,
        learner_won: torch.Tensor,
        learner_lost: torch.Tensor,
    ) -> None:
        """Update EMA win-rate specifically on dedicated Coach courts."""
        valid_c = is_coach_done & (learner_won | learner_lost)
        if valid_c.any():
            w_rate = float(learner_won[valid_c].float().mean().item())
            self.ema_win_vs_coach = (1.0 - self.ema_alpha) * self.ema_win_vs_coach + self.ema_alpha * w_rate

    @torch.no_grad()
    def record_learner_attack_y(self, ball_y_in_opp_canon: torch.Tensor) -> None:
        """Track where Learner consistently attacks laterally (expressed in opponent/Coach's own canonical y)."""
        if ball_y_in_opp_canon.numel() == 0:
            return
        mean_y = float(ball_y_in_opp_canon.clamp(-2.5, 2.5).mean().item())
        self.learner_attack_y_ema = (1.0 - self.ema_alpha) * self.learner_attack_y_ema + self.ema_alpha * mean_y

    @torch.no_grad()
    def record_assist_stats(self, attempted: int, applied: int, applied_speeds: torch.Tensor | None = None) -> None:
        self.assist_attempt_total += int(attempted)
        self.assist_applied_total += int(applied)
        if applied_speeds is not None and applied_speeds.numel() > 0:
            mean_s = float(applied_speeds.mean().item())
            if self.assist_speed_ema <= 0.0:
                self.assist_speed_ema = mean_s
            else:
                self.assist_speed_ema = 0.90 * self.assist_speed_ema + 0.10 * mean_s

    @torch.no_grad()
    def telemetry(self) -> dict[str, float]:
        ema = self.zone_loss_ema
        top_z = int(ema.argmax().item())
        assist_rate = (
            float(self.assist_applied_total) / float(max(1, self.assist_attempt_total))
            if self.assist_attempt_total > 0
            else 0.0
        )
        return {
            "Coach/win_vs_coach": float(self.ema_win_vs_coach),
            "Coach/assist_apply_rate": assist_rate,
            "Coach/assist_speed_mps": float(self.assist_speed_ema),
            "Coach/max_zone_loss_ema": float(ema.max().item()),
            "Coach/min_zone_loss_ema": float(ema.min().item()),
            "Coach/front_loss_ema": float(ema[0:5].mean().item()),
            "Coach/mid_loss_ema": float(ema[5:10].mean().item()),
            "Coach/back_loss_ema": float(ema[10:15].mean().item()),
            "Coach/top_weak_zone_id": float(top_z),
            "Coach/learner_attack_y_ema": float(self.learner_attack_y_ema),
        }
