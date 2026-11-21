"""Multi-style hardcoded rule-based tactical opponents for Stage 3 warmup & anchor evaluation.

Reads ONLY the public 76-dim stateless tactical observation (zero private referee fields) and
outputs bounded 5D tactical commands ``(target_x, target_y, shot_arc, home_x, home_y)`` or
pre-tanh ``a_raw (N, 5)`` for drop-in parity with the learned high-level policy.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import obs_layout as OL
from .tactical import encode_tactical_action

STYLE_CORNERS: int = 0
STYLE_AGGRESSIVE_DRIVE: int = 1
STYLE_DEEP_LOB: int = 2
STYLE_WRONG_FOOT: int = 3

STYLE_NAMES: tuple[str, ...] = (
    "corners",
    "aggressive_drive",
    "deep_lob_grind",
    "wrong_foot_reactive",
)
NUM_BASELINE_STYLES: int = len(STYLE_NAMES)


class RuleTacticalBaseline(nn.Module):
    """Batched GPU/CPU multi-style rule-based badminton tactical opponent.

    Styles:
      0. ``corners`` (standard benchmark anchor): targets the opponent's farthest open corner,
         lifts high deep clears when opponent crowds the net (``opp_x < 3.4``) and plays crisp
         front-court drops when opponent sits deep (``opp_x >= 3.4``); recovers near ``(-3.45, 0)``.
      1. ``aggressive_drive``: fast flat drives & tight front-court angles (low ``shot_arc``)
         paired with an aggressive forward base ``home_x = -2.85``.
      2. ``deep_lob_grind``: high-margin deep baseline clears pulling opponent side-to-side to
         test stamina and footwork recovery, with occasional front drops when opponent retreats past 4.8 m.
      3. ``wrong_foot_reactive``: predicts opponent movement via ``(opp_vx, opp_vy)`` and plays
         behind their momentum ("打回头球") to punish over-commitment.
    """

    def __init__(self) -> None:
        super().__init__()
        self._s_self = OL.HL_SLICES["self_hist"]
        self._s_opp = OL.HL_SLICES["opp_hist"]
        self._s_ball = OL.HL_SLICES["ball_hist"]
        self._s_sem = OL.HL_SLICES["semantics"]

    @torch.no_grad()
    def act_commands(
        self,
        hl_obs: torch.Tensor,
        style_ids: torch.Tensor | int = STYLE_CORNERS,
        tie_sign: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return decoded ``(target_landing_xy (N, 2), shot_arc (N,), home_pos_xy (N, 2))``."""
        n = hl_obs.shape[0]
        dev, dtype = hl_obs.device, hl_obs.dtype

        if isinstance(style_ids, int):
            sid = torch.full((n,), style_ids, dtype=torch.long, device=dev)
        else:
            sid = style_ids.to(device=dev, dtype=torch.long)

        # Unpack current-frame (slot 0) physical states from the fixed-scale 76-dim obs
        opp = hl_obs[:, self._s_opp]  # [x/6.7, y/2.6, cos, sin, vx/3, vy/3, tilt, ...]
        ball = hl_obs[:, self._s_ball]  # [x/6.7, y/2.6, z/4, vx/15, vy/15, vz/15, ...]
        sem = hl_obs[:, self._s_sem]  # [ball_incoming, is_serve, opp_is_serve, ball_outgoing]

        opp_x = opp[:, 0] * 6.7
        opp_y = opp[:, 1] * 2.6
        opp_vx = opp[:, 4] * 3.0
        opp_vy = opp[:, 5] * 3.0
        ball_y = ball[:, 1] * 2.6
        is_serve = sem[:, 1] > 0.5
        opp_is_serve = sem[:, 2] > 0.5

        if tie_sign is None:
            # Deterministic sign alternation from self x / ball y parity when opponent stands centered
            tie_sign = torch.where((opp_x + ball_y) >= 0.0, 1.0, -1.0).to(dtype=dtype)
        else:
            tie_sign = tie_sign.to(device=dev, dtype=dtype)

        # Open lateral side opposite opponent's current y (fallback to tie_sign when near centerline)
        open_side = torch.where(opp_y.abs() > 0.25, -torch.sign(opp_y), tie_sign)

        # --- Style 0: corners (standard four-corner rally anchor) ---
        opp_front = opp_x < 3.40
        tx0 = torch.where(opp_front, torch.full((n,), 5.45, device=dev, dtype=dtype), torch.full((n,), 1.65, device=dev, dtype=dtype))
        ty0 = open_side * 1.95
        arc0 = torch.where(opp_front, torch.full((n,), 0.65, device=dev, dtype=dtype), torch.full((n,), -0.55, device=dev, dtype=dtype))
        hx0 = torch.full((n,), -3.45, device=dev, dtype=dtype)
        hy0 = (0.22 * ball_y).clamp(-0.65, 0.65)

        # --- Style 1: aggressive_drive (low-arc fast drives & tight net attacks) ---
        opp_very_deep = opp_x > 4.20
        tx1 = torch.where(opp_very_deep, torch.full((n,), 1.35, device=dev, dtype=dtype), torch.full((n,), 4.65, device=dev, dtype=dtype))
        ty1 = open_side * 1.85
        arc1 = torch.where(opp_very_deep, torch.full((n,), -0.75, device=dev, dtype=dtype), torch.full((n,), -0.45, device=dev, dtype=dtype))
        hx1 = torch.full((n,), -2.85, device=dev, dtype=dtype)
        hy1 = (0.28 * ball_y).clamp(-0.80, 0.80)

        # --- Style 2: deep_lob_grind (high-clearance deep baseline corner pressure) ---
        opp_back_wall = opp_x > 4.90
        tx2 = torch.where(opp_back_wall, torch.full((n,), 1.85, device=dev, dtype=dtype), torch.full((n,), 5.70, device=dev, dtype=dtype))
        ty2 = open_side * 2.05
        arc2 = torch.where(opp_back_wall, torch.full((n,), -0.35, device=dev, dtype=dtype), torch.full((n,), 0.78, device=dev, dtype=dtype))
        hx2 = torch.full((n,), -3.85, device=dev, dtype=dtype)
        hy2 = (0.18 * ball_y).clamp(-0.55, 0.55)

        # --- Style 3: wrong_foot_reactive (counter opponent velocity momentum) ---
        # Predict where opponent is moving in 0.45 s and hit behind their momentum!
        pred_opp_x = (opp_x + 0.45 * opp_vx).clamp(0.8, 6.2)
        pred_opp_y = (opp_y + 0.45 * opp_vy).clamp(-2.4, 2.4)
        fast_lat = opp_vy.abs() > 0.55
        # Hit behind lateral momentum when moving fast; otherwise target open side of predicted y
        wf_side = torch.where(fast_lat, -torch.sign(opp_vy), torch.where(pred_opp_y.abs() > 0.25, -torch.sign(pred_opp_y), tie_sign))
        pred_front = pred_opp_x < 3.55
        tx3 = torch.where(pred_front, torch.full((n,), 5.35, device=dev, dtype=dtype), torch.full((n,), 1.55, device=dev, dtype=dtype))
        ty3 = wf_side * 1.90
        arc3 = torch.where(pred_front, torch.full((n,), 0.35, device=dev, dtype=dtype), torch.full((n,), -0.60, device=dev, dtype=dtype))
        hx3 = torch.full((n,), -3.30, device=dev, dtype=dtype)
        hy3 = (0.25 * ball_y).clamp(-0.70, 0.70)

        # Select per-court style via gather
        tx = torch.stack((tx0, tx1, tx2, tx3), dim=1).gather(1, sid.clamp(0, 3).unsqueeze(1)).squeeze(1)
        ty = torch.stack((ty0, ty1, ty2, ty3), dim=1).gather(1, sid.clamp(0, 3).unsqueeze(1)).squeeze(1)
        arc = torch.stack((arc0, arc1, arc2, arc3), dim=1).gather(1, sid.clamp(0, 3).unsqueeze(1)).squeeze(1)
        hx = torch.stack((hx0, hx1, hx2, hx3), dim=1).gather(1, sid.clamp(0, 3).unsqueeze(1)).squeeze(1)
        hy = torch.stack((hy0, hy1, hy2, hy3), dim=1).gather(1, sid.clamp(0, 3).unsqueeze(1)).squeeze(1)

        # Safe, varied legal opening serves (all styles keep high serve clearance & in-bounds margin)
        srv_tx = torch.where(sid == STYLE_AGGRESSIVE_DRIVE, torch.full((n,), 4.30, device=dev, dtype=dtype), torch.full((n,), 5.00, device=dev, dtype=dtype))
        srv_ty = tie_sign * torch.where(sid == STYLE_DEEP_LOB, torch.full((n,), 1.45, device=dev, dtype=dtype), torch.full((n,), 1.05, device=dev, dtype=dtype))
        srv_arc = torch.where(sid == STYLE_AGGRESSIVE_DRIVE, torch.full((n,), 0.15, device=dev, dtype=dtype), torch.full((n,), 0.50, device=dev, dtype=dtype))

        tx = torch.where(is_serve, srv_tx, tx).clamp(0.8, 6.2)
        ty = torch.where(is_serve, srv_ty, ty).clamp(-2.3, 2.3)
        arc = torch.where(is_serve, srv_arc, arc).clamp(-1.0, 1.0)
        # While opponent prepares opening serve, hold centered mid-court receive stance (don't retreat deep!)
        hx = torch.where(opp_is_serve, torch.full((n,), -2.75, device=dev, dtype=dtype), hx).clamp(-5.2, -1.5)
        hy = torch.where(opp_is_serve, torch.zeros((n,), device=dev, dtype=dtype), hy).clamp(-1.6, 1.6)
        return torch.stack((tx, ty), dim=-1), arc, torch.stack((hx, hy), dim=-1)

    @torch.no_grad()
    def act_raw(
        self,
        hl_obs: torch.Tensor,
        style_ids: torch.Tensor | int = STYLE_CORNERS,
        tie_sign: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return pre-tanh 5D action tensor matching ``decode_tactical_action``."""
        tgt, arc, home = self.act_commands(hl_obs, style_ids=style_ids, tie_sign=tie_sign)
        return encode_tactical_action(tgt, arc, home)
