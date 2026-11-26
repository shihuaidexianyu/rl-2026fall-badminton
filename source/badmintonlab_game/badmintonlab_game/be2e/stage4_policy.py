"""Stateful, canonical 50 Hz hierarchical policy for official TorchScript play.

The raw 116-D input is defined by ``RAW_FIELDS`` below and produced by the matching exported
``player_cfg.py``. All coordinates are court-local/world (not pre-mirrored); this module performs the
side rotation, fixed observation scaling, history updates, tactical decode/gating, and official action
conversion internally. ``reset`` is a one-shot, per-player reset-event marker produced by the observation config.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn

from badmintonlab_game.skill.contract import world_to_heading, wrap_to_pi, yaw_from_quat

from . import ball_state as BS
from . import obs_layout as OL
from .tactical import decode_tactical_action, pack_agent_frame_7d, pack_ball_frame_6d

RAW_FIELDS: OrderedDict[str, int] = OrderedDict(
    [
        ("side", 1),
        ("root_pos", 3),
        ("root_vel", 3),
        ("root_quat", 4),
        ("gravity_b", 3),
        ("ang_vel_b", 3),
        ("q_rel", 23),
        ("qd", 23),
        ("last_a_sent", 23),
        ("racket_pos", 3),
        ("racket_vel", 3),
        ("racket_quat", 4),
        ("opp_pos", 3),
        ("opp_vel", 3),
        ("opp_quat", 4),
        ("opp_gravity_b", 3),
        ("ball_pos", 3),
        ("ball_vel", 3),
        ("reset", 1),
    ]
)
RAW_OBS_DIM = sum(RAW_FIELDS.values())
assert RAW_OBS_DIM == 116

# Live Isaac Lab / PhysX articulation order (defined with the observation layout it indexes).
OFFICIAL_T1_JOINT_NAMES = OL.OFFICIAL_T1_JOINT_NAMES


def _quat_rotate_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)


class Stage4HierarchicalPolicy(nn.Module):
    """One deterministic policy instance per official player, with independent per-row state."""

    def __init__(
        self,
        low_level_actor: nn.Module,
        high_level_actor: nn.Module,
        *,
        default_q: torch.Tensor,
        official_scale: torch.Tensor,
        target_lower: torch.Tensor,
        target_upper: torch.Tensor,
        legacy_5d: bool = False,
        high_level_period: int = 1,
    ) -> None:
        super().__init__()
        if high_level_period < 1:
            raise ValueError(f"high_level_period must be positive, got {high_level_period}")
        self.low_level_actor = low_level_actor
        self.high_level_actor = high_level_actor
        # The successful 2026-11-21 PhysX self-play lineage used a 5D tactical actor held for ten
        # 20 ms ticks. Later 6D actors run every tick by default; keep both contracts explicit.
        self.legacy_5d = legacy_5d
        self.high_level_period = high_level_period
        self.register_buffer("default_q", default_q.detach().clone().float())
        self.register_buffer("official_scale", official_scale.detach().clone().float())
        self.register_buffer("target_lower", target_lower.detach().clone().float())
        self.register_buffer("target_upper", target_upper.detach().clone().float())
        self.register_buffer("q_hist", torch.zeros(2, 0, 23))
        self.register_buffer("a_hist", torch.zeros(2, 0, 23))
        self.register_buffer("self_hist", torch.zeros(0, 2, 7))
        self.register_buffer("opp_hist", torch.zeros(0, 2, 7))
        self.register_buffer("ball_hist", torch.zeros(0, 5, 6))
        self.register_buffer("high_action", torch.zeros(0, 6))
        self.register_buffer("high_tick", torch.zeros((), dtype=torch.long))
        self.register_buffer("stroke_side", torch.zeros(0, dtype=torch.int8))
        self.register_buffer("stroke_was_incoming", torch.zeros(0, dtype=torch.bool))
        self.batch_size = 0

    def _allocate(self, batch_size: int, reference: torch.Tensor) -> None:
        self.q_hist = torch.zeros((2, batch_size, 23), device=reference.device, dtype=reference.dtype)
        self.a_hist = torch.zeros((2, batch_size, 23), device=reference.device, dtype=reference.dtype)
        self.self_hist = torch.zeros((batch_size, 2, 7), device=reference.device, dtype=reference.dtype)
        self.opp_hist = torch.zeros((batch_size, 2, 7), device=reference.device, dtype=reference.dtype)
        self.ball_hist = torch.zeros((batch_size, 5, 6), device=reference.device, dtype=reference.dtype)
        self.high_action = torch.zeros((batch_size, 6), device=reference.device, dtype=reference.dtype)
        self.high_tick = torch.zeros((), device=reference.device, dtype=torch.long)
        self.stroke_side = torch.zeros((batch_size,), device=reference.device, dtype=torch.int8)
        self.stroke_was_incoming = torch.zeros((batch_size,), device=reference.device, dtype=torch.bool)
        self.batch_size = batch_size

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != 116:
            raise ValueError("Expected official Stage 4 raw observations with shape (N, 116)")
        # Tiny court batches take less time on the host than launching the RK4 tensor ops one by one on
        # CUDA. Keeping feature construction on the host also avoids CUDA TensorExpr compilation at play
        # time. Both actors and the final PD target conversion stay on the caller's inference device.
        inference_device = raw.device
        raw = raw.cpu()
        n = raw.shape[0]
        fresh_allocation = n != self.batch_size
        if fresh_allocation:
            self._allocate(n, raw)
        reset = raw[:, 115] > 0.5
        if fresh_allocation:
            reset = torch.ones_like(reset)

        side = raw[:, 0]
        root_pos_w = raw[:, 1:4]
        root_vel_w = raw[:, 4:7]
        root_quat = raw[:, 7:11]
        gravity_b = raw[:, 11:14]
        ang_vel_b = raw[:, 14:17]
        q_rel = raw[:, 17:40]
        qd = raw[:, 40:63]
        last_a = torch.where(reset.unsqueeze(-1), torch.zeros_like(q_rel), raw[:, 63:86])
        racket_pos_w = raw[:, 86:89]
        racket_vel_w = raw[:, 89:92]
        racket_quat = raw[:, 92:96]
        opp_pos_w = raw[:, 96:99]
        opp_vel_w = raw[:, 99:102]
        opp_quat = raw[:, 102:106]
        opp_gravity_b = raw[:, 106:109]
        ball_pos_w = raw[:, 109:112]
        ball_vel_w = raw[:, 112:115]

        side_scale = (1.0 - 2.0 * side).unsqueeze(-1)
        canonical_scale = torch.cat((side_scale, side_scale, torch.ones_like(side_scale)), dim=-1).unsqueeze(1)
        canonical = (
            torch.stack((root_pos_w, root_vel_w, opp_pos_w, opp_vel_w, ball_pos_w, ball_vel_w), dim=1) * canonical_scale
        )
        root_pos = canonical[:, 0]
        ball_pos = canonical[:, 4]
        ball_vel = canonical[:, 5]
        yaw_pair_w = yaw_from_quat(torch.stack((root_quat, opp_quat), dim=1).reshape(2 * n, 4)).reshape(n, 2)
        yaw_pair = wrap_to_pi(yaw_pair_w - side.unsqueeze(-1) * math.pi)
        yaw_w = yaw_pair_w[:, 0]
        yaw = yaw_pair[:, 0]

        agent_pv = canonical[:, 0:4].reshape(2 * n, 2, 3)
        agent_gravity = torch.stack((gravity_b, opp_gravity_b), dim=1).reshape(2 * n, 3)
        agent_frames = pack_agent_frame_7d(
            agent_pv[:, 0], agent_pv[:, 1], yaw_pair.reshape(2 * n), agent_gravity
        ).reshape(n, 2, 7)
        self_f = agent_frames[:, 0]
        opp_f = agent_frames[:, 1]
        ball_f = pack_ball_frame_6d(ball_pos, ball_vel)
        reset_self = reset[:, None, None]
        shifted_self = torch.cat((self_f.unsqueeze(1), self.self_hist[:, :-1]), dim=1)
        shifted_opp = torch.cat((opp_f.unsqueeze(1), self.opp_hist[:, :-1]), dim=1)
        shifted_ball = torch.cat((ball_f.unsqueeze(1), self.ball_hist[:, :-1]), dim=1)
        self.self_hist = torch.where(reset_self, self_f.unsqueeze(1).expand(-1, 2, -1), shifted_self)
        self.opp_hist = torch.where(reset_self, opp_f.unsqueeze(1).expand(-1, 2, -1), shifted_opp)
        self.ball_hist = torch.where(reset_self, ball_f.unsqueeze(1).expand(-1, 5, -1), shifted_ball)

        flags = BS.compute_ball_flags(ball_pos, ball_vel)
        preview = BS.preview_ball_trajectory_export(ball_pos, ball_vel)
        hl_obs = OL.build_hl_obs(
            self_hist=self.self_hist.reshape(n, -1),
            opp_hist=self.opp_hist.reshape(n, -1),
            ball_hist=self.ball_hist.reshape(n, -1),
            preview=preview,
            ball_incoming=flags[0],
            is_serve=flags[1],
            opp_is_serve=flags[2],
            ball_outgoing=flags[3],
        )
        if self.high_level_period > 1:
            refresh_high = ((self.high_tick % self.high_level_period) == 0) | reset
            if bool(refresh_high.any()):
                high_new = self.high_level_actor(hl_obs.to(inference_device)).cpu()
                if self.legacy_5d:
                    # Legacy 5D has no leave-out logit. A fixed positive sixth output preserves its
                    # unconditional intercept behavior while sharing the current tactical decoder.
                    high_new = torch.cat((high_new, torch.full((n, 1), 0.85, dtype=high_new.dtype)), dim=-1)
                self.high_action = torch.where(refresh_high.unsqueeze(-1), high_new, self.high_action)
            high_raw = self.high_action
            self.high_tick += 1
        else:
            high_raw = self.high_level_actor(hl_obs.to(inference_device)).cpu()
            if self.legacy_5d:
                high_raw = torch.cat((high_raw, torch.full((n, 1), 0.85, dtype=high_raw.dtype)), dim=-1)
        target, shot_arc, home, intercept_gate, _ = decode_tactical_action(high_raw)
        effective_incoming = (flags[0] & intercept_gate) | flags[1]

        self.stroke_side = torch.where(reset, torch.zeros_like(self.stroke_side), self.stroke_side)
        self.stroke_was_incoming = torch.where(
            reset, torch.zeros_like(self.stroke_was_incoming), self.stroke_was_incoming
        )
        receiving = effective_incoming & (~flags[1])
        newly_incoming = receiving & (~self.stroke_was_incoming)
        _, anchor_xy = BS.causal_intercept_anchor(preview)
        anchor_h = world_to_heading(anchor_xy - root_pos[:, :2], yaw)
        internal_side = torch.where(anchor_h[:, 1] <= 0.0, -1, 1).to(torch.int8)
        self.stroke_side = torch.where(newly_incoming, internal_side, self.stroke_side)
        self.stroke_was_incoming = receiving
        req_stroke = -self.stroke_side.float()

        # Reset states are initialized before constructing the current low-level observation.
        reset_q = reset.unsqueeze(0).unsqueeze(-1)
        self.q_hist = torch.where(reset_q, q_rel.unsqueeze(0), self.q_hist)
        self.a_hist = torch.where(reset_q, torch.zeros_like(self.a_hist), self.a_hist)
        heading_vectors = torch.stack(
            (root_vel_w, racket_pos_w - root_pos_w, racket_vel_w, _quat_rotate_x(racket_quat)), dim=1
        )
        heading_rotated = world_to_heading(heading_vectors, yaw_w.unsqueeze(1))
        racket_pos_h = heading_rotated[:, 1]
        racket_vel_h = heading_rotated[:, 2]
        racket_normal_h = heading_rotated[:, 3]
        ll_obs = OL.build_actor_obs(
            root_pos_court=root_pos,
            yaw=yaw,
            gravity_b=gravity_b,
            lin_vel_h=heading_rotated[:, 0],
            ang_vel_b=ang_vel_b,
            q_rel=q_rel,
            qd=qd,
            last_a_sent=last_a,
            hist1_q_rel=self.q_hist[0],
            hist1_a_sent=self.a_hist[0],
            hist2_q_rel=self.q_hist[1],
            hist2_a_sent=self.a_hist[1],
            racket_pos_h=racket_pos_h,
            racket_vel_h=racket_vel_h,
            racket_normal_h=racket_normal_h,
            ball_pos_court=ball_pos,
            ball_vel_court=ball_vel,
            preview=preview,
            home_pos_court=home,
            home_heading_err=wrap_to_pi(-yaw),
            target_landing_court=target,
            shot_arc=shot_arc,
            ball_incoming=effective_incoming,
            is_serve=flags[1],
            req_stroke=req_stroke,
        )
        a_raw = self.low_level_actor(ll_obs.to(inference_device))
        q_target = torch.maximum(torch.minimum(self.default_q + 0.5 * a_raw, self.target_upper), self.target_lower)
        a_sent = (q_target - self.default_q) / self.official_scale

        # The next call observes these as t-20 ms; reset rows keep both slots at the reset pose/zero action.
        self.q_hist = torch.where(
            reset_q,
            q_rel.unsqueeze(0).expand(2, -1, -1),
            torch.cat((q_rel.unsqueeze(0), self.q_hist[0:1]), dim=0),
        )
        self.a_hist = torch.where(
            reset_q,
            torch.zeros_like(self.a_hist),
            torch.cat((last_a.unsqueeze(0), self.a_hist[0:1]), dim=0),
        )
        return a_sent
