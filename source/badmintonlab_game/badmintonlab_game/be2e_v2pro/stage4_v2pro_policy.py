"""Bit-exact, TorchScriptable single-file ``V2-Pro`` hierarchical policy for ``eval-play`` & Clinical Benchmark v2.0.

Replaces the prototype placeholder in ``networks.py`` with 100% exact observation & action-contract parity
matching ``T1V2ProStage2AEnv`` (160-D -> 12-D) and ``T1V2ProStage2BEnv`` (205-D -> 13-D / 25-D dual-residual):
  1. Exact 180-deg canonical Z-rotation for side == 1 (``0.00e+00`` symmetry error).
  2. L0-Front (``V2ProContinuousIntercept.step_front``): objective RK4 ball scan, OOB/net-fault let-go gate,
     post-contact detection, and objective reachability summary ``l0_obj (10-D)``.
  3. L2 Brain (5 Hz): either ``RuleTacticalActorV2Pro`` (zero-shot 4-corner tactical baseline) or learned
     ``V2ProBrainMLP`` (4-frame explicit 0.80 s history + 10-D ``l0_obj`` -> 74-D -> 5-D).
  4. L0-Back (``V2ProContinuousIntercept.step_back``): continuous ``0.35-2.00 m`` optimal intercept,
     ``0.35 s`` final-phase latch, 5-frame local SE(2)-invariant trajectory strip (35-D), and height-linked
     base lunge pelvis target ``target_h_base in [0.54, 0.70] m``.
  5. L1-2B (+ optional Stage 2C 25-D Dual-Residual adapter): exact 205-D observation (165-D body obs matching
     ``obs_2b.build_stage2b_actor_obs`` minus legacy 20-D 4h block + 35-D strip + 5-D opt_feat) -> 9 upper +
     4 widened offsets (``+-0.90 m / +-95 deg / target_h_base +- 0.10 m``).
  6. L1-2A: exact 160-D observation -> 12 leg actions -> exact ``V2ActionContract`` -> official 23-D ``eval-play`` action.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.tactical import (
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM
from badmintonlab_game.be2e_v2.ready_anchor import (
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    NUM_LEG_JOINTS,
    NUM_UPPER_JOINTS,
    READY_ROOT_Z,
    UPPER_JOINT_INDICES,
    V2ActionContract,
)
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .continuous_intercept import V2ProContinuousIntercept
from .networks import (
    L2_BRAIN_FRAME_DIM,
    L2_BRAIN_HIST_FRAMES,
    V2PRO_OFFSET_H_MAX,
    V2PRO_OFFSET_H_MIN,
    V2PRO_OFFSET_MAX_XY,
    V2PRO_OFFSET_MAX_YAW,
    V2ProBrainMLP,
    decode_v2pro_offset,
)


def _quat_rotate_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)


class RuleTacticalBrainV2Pro(nn.Module):
    """TorchScriptable zero-shot 4-corner opponent-aware tactical brain matching ``V2ProBrainMLP`` signature.

    Consumes the exact 74-D L2 Brain observation (4 x 16-D motion frames + 10-D ``l0_obj``) and returns
    ``(target_xy (N,2), arc (N,), home_xy (N,2))``.
    """

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Newest frame is frame index 3 -> slice [48:64]:
        #   self_xy [48:50], self_v [50:52], self_cs [52:54], self_tilt [54]
        #   opp_xy  [55:57], opp_v  [57:59], opp_tilt [59]
        #   ball_xy [60:62], ball_v [62:64]
        # l0_obj [64:74]: land_xy[64:66], t_land[66], should_hit[67], is_serve[68], z_max[69], ...
        opp_x = obs[:, 55] * 6.7
        opp_y = obs[:, 56] * 2.6
        ball_x = obs[:, 60] * 6.7
        ball_y = obs[:, 61] * 2.6
        is_serve = obs[:, 68] > 0.5
        z_max_reach = obs[:, 69] * 2.0
        should_hit = obs[:, 67] > 0.5
        opp_is_serve = (~should_hit) & (ball_x > 1.5) & (obs[:, 62].abs() < 0.05)

        tie = torch.where((opp_x + ball_y) >= 0.0, torch.ones_like(opp_x), -torch.ones_like(opp_x))
        open_side = torch.where(opp_y.abs() > 0.25, -torch.sign(opp_y), tie)

        # Opponent forward -> deep high clear to open back corner; opponent deep -> sharp smash/drop to open front/mid!
        opp_front = opp_x < 3.40
        can_attack = z_max_reach > 1.38
        tx = torch.where(
            opp_front,
            torch.full_like(opp_x, 5.45),
            torch.where(can_attack, torch.full_like(opp_x, 3.85), torch.full_like(opp_x, 2.25)),
        )
        ty = open_side * 1.92
        arc = torch.where(
            opp_front,
            torch.full_like(opp_x, 0.60),
            torch.where(can_attack, torch.full_like(opp_x, -0.75), torch.full_like(opp_x, -0.25)),
        )
        # Keep neutral center base (-3.35, 0) so both deep flicks and tight drops stay reachable with zero warmup drift.
        hx = torch.full_like(opp_x, -3.35)
        hy = torch.where(opp_is_serve, torch.zeros_like(opp_x), (0.15 * ball_y).clamp(-0.55, 0.55))

        tx = torch.where(is_serve, torch.full_like(opp_x, 4.55), tx).clamp(0.85, 6.15)
        ty = torch.where(is_serve, tie * 1.15, ty).clamp(-2.30, 2.30)
        arc = torch.where(is_serve, torch.full_like(opp_x, 0.30), arc).clamp(-1.0, 1.0)
        hx = hx.clamp(-4.80, -2.10)
        hy = hy.clamp(-1.45, 1.45)
        return torch.stack((tx, ty), dim=-1), arc, torch.stack((hx, hy), dim=-1)


class CoopRallyBrainV2Pro(nn.Module):
    """TorchScriptable cooperative self-play L2 brain optimized for the 8-point self-play rubric.

    Instead of attacking open corners, both players cooperate as a stable harmonic rally oscillator:
    - Legal, high-clearance, slow serves aimed straight into the partner's golden mid-court zone.
    - Gentle, high-arc rally returns softly blended toward the partner's current position (contracting
      back toward center) so neither player needs desperate lunges or high-torque sprints.
    - Calm centered recovery to ``(home_x, 0.0)`` for upright athletic balance and long 3+ shot rallies.
    """

    def __init__(
        self,
        serve_tx: float = 3.45,
        serve_ty: float = 0.0,
        serve_arc: float = 0.65,
        rally_tx: float = 3.45,
        rally_arc: float = 0.70,
        home_x: float = -3.35,
        opp_track_x: float = 0.30,
        opp_track_y: float = 0.40,
    ) -> None:
        super().__init__()
        self.serve_tx = float(serve_tx)
        self.serve_ty = float(serve_ty)
        self.serve_arc = float(serve_arc)
        self.rally_tx = float(rally_tx)
        self.rally_arc = float(rally_arc)
        self.home_x = float(home_x)
        self.opp_track_x = float(opp_track_x)
        self.opp_track_y = float(opp_track_y)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        opp_x = obs[:, 55] * 6.7
        opp_y = obs[:, 56] * 2.6
        is_serve = obs[:, 68] > 0.5

        tx_rally = ((1.0 - self.opp_track_x) * self.rally_tx + self.opp_track_x * opp_x).clamp(2.95, 4.15)
        ty_rally = (self.opp_track_y * opp_y).clamp(-0.65, 0.65)
        arc_rally = torch.full_like(opp_x, self.rally_arc).clamp(-1.0, 1.0)

        tx = torch.where(is_serve, torch.full_like(opp_x, self.serve_tx), tx_rally).clamp(2.40, 4.60)
        ty = torch.where(is_serve, torch.full_like(opp_x, self.serve_ty), ty_rally).clamp(-0.90, 0.90)
        arc = torch.where(is_serve, torch.full_like(opp_x, self.serve_arc), arc_rally).clamp(-1.0, 1.0)

        hx = torch.full_like(opp_x, self.home_x).clamp(-4.60, -2.30)
        hy = torch.zeros_like(opp_x)
        return torch.stack((tx, ty), dim=-1), arc, torch.stack((hx, hy), dim=-1)


class ZeroResidualActorV2Pro(nn.Module):
    """TorchScriptable no-op Stage 2C residual adapter."""

    def forward(self, obs_2b: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs_2b.shape[0], 25), device=obs_2b.device, dtype=obs_2b.dtype)


class ZeroHL76ActorV2Pro(nn.Module):
    """TorchScriptable placeholder when Stage 4 76-D tactical actor is disabled."""

    def forward(self, hl_obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((hl_obs.shape[0], 6), device=hl_obs.device, dtype=hl_obs.dtype)


class Stage4V2ProHierarchicalPolicy(nn.Module):
    """Production single-file TorchScript ``V2-Pro`` policy (``(N, 115) -> (N, 23)``)."""

    def __init__(
        self,
        stage2a_actor: nn.Module,
        stage2b_actor: nn.Module,
        brain_actor: nn.Module | None = None,
        *,
        contract: V2ActionContract,
        hl76_actor: nn.Module | None = None,
        residual_actor: nn.Module | None = None,
        brain_decimation: int = 10,
        latch_time_s: float = 0.35,
        v_reach: float = 2.25,
        t_react: float = 0.08,
        upper_residual_scale: float = 0.0,
        offset_residual_scale: float = 0.0,
        leg_residual_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.l0 = V2ProContinuousIntercept(latch_time_s=latch_time_s, v_reach=v_reach, t_react=t_react)
        self.brain: nn.Module = brain_actor if brain_actor is not None else RuleTacticalBrainV2Pro()
        self.use_hl76 = hl76_actor is not None
        self.hl76_actor: nn.Module = hl76_actor if hl76_actor is not None else ZeroHL76ActorV2Pro()
        self.stage2b_actor = stage2b_actor
        self.stage2a_actor = stage2a_actor
        self.use_dual_residual = residual_actor is not None
        self.residual_actor: nn.Module = residual_actor if residual_actor is not None else ZeroResidualActorV2Pro()
        self.brain_decimation = max(1, int(brain_decimation))
        self.upper_residual_scale = float(upper_residual_scale)
        self.offset_residual_scale = float(offset_residual_scale)
        self.leg_residual_scale = float(leg_residual_scale)
        self.ready_root_z = float(READY_ROOT_Z)
        self.sole_offset = float(SOLE_OFFSET)

        # Official V2ActionContract buffers
        self.register_buffer("q_ready", contract.q_ready.detach().clone().float())
        self.register_buffer("q_anchor", contract.q_anchor.detach().clone().float())
        self.register_buffer("default_q", contract.default_q.detach().clone().float())
        self.register_buffer("action_scale", contract.action_scale.detach().clone().float())
        self.register_buffer("official_scale", contract.official_scale.detach().clone().float())
        self.register_buffer("target_lower", contract.target_lower.detach().clone().float())
        self.register_buffer("target_upper", contract.target_upper.detach().clone().float())
        self.register_buffer("leg_idx", torch.tensor(LEG_JOINT_INDICES, dtype=torch.long))
        self.register_buffer("upper_idx", torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long))
        self.register_buffer("head_idx", torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long))

        # Stateful buffers (allocated dynamically on batch size change)
        self.register_buffer("leg_q_hist", torch.zeros(3, 0, NUM_LEG_JOINTS))
        self.register_buffer("leg_a_hist", torch.zeros(3, 0, NUM_LEG_JOINTS))
        self.register_buffer("last_a_leg", torch.zeros(0, NUM_LEG_JOINTS))
        self.register_buffer("upper_q_hist", torch.zeros(3, 0, NUM_UPPER_JOINTS))
        self.register_buffer("upper_a_hist", torch.zeros(3, 0, STAGE2B_ACTION_DIM))
        self.register_buffer("last_a_2b", torch.zeros(0, STAGE2B_ACTION_DIM))

        self.register_buffer("brain_step_cnt", torch.zeros(0, dtype=torch.long))
        self.register_buffer("brain_hist", torch.zeros(0, L2_BRAIN_HIST_FRAMES, L2_BRAIN_FRAME_DIM))
        self.register_buffer("self_hist76", torch.zeros(0, 2, 7))
        self.register_buffer("opp_hist76", torch.zeros(0, 2, 7))
        self.register_buffer("ball_hist76", torch.zeros(0, 5, 6))
        self.register_buffer("hl76_action", torch.zeros(0, 6))
        self.register_buffer("hl_target", torch.zeros(0, 2))
        self.register_buffer("hl_arc", torch.zeros(0))
        self.register_buffer("hl_home", torch.zeros(0, 2))
        self.register_buffer("shot_was_active", torch.zeros(0, dtype=torch.bool))
        self.register_buffer("shot_req_face", torch.zeros(0, dtype=torch.int8))
        self.batch_size = 0

    def _allocate(self, n: int, ref: torch.Tensor) -> None:
        dev, dt = ref.device, ref.dtype
        self.leg_q_hist = torch.zeros((3, n, 12), device=dev, dtype=dt)
        self.leg_a_hist = torch.zeros((3, n, 12), device=dev, dtype=dt)
        self.last_a_leg = torch.zeros((n, 12), device=dev, dtype=dt)
        self.upper_q_hist = torch.zeros((3, n, 9), device=dev, dtype=dt)
        self.upper_a_hist = torch.zeros((3, n, 13), device=dev, dtype=dt)
        self.last_a_2b = torch.zeros((n, 13), device=dev, dtype=dt)
        self.brain_step_cnt = torch.zeros((n,), device=dev, dtype=torch.long)
        self.brain_hist = torch.zeros((n, 4, 16), device=dev, dtype=dt)
        self.self_hist76 = torch.zeros((n, 2, 7), device=dev, dtype=dt)
        self.opp_hist76 = torch.zeros((n, 2, 7), device=dev, dtype=dt)
        self.ball_hist76 = torch.zeros((n, 5, 6), device=dev, dtype=dt)
        self.hl76_action = torch.zeros((n, 6), device=dev, dtype=dt)
        self.hl_target = torch.zeros((n, 2), device=dev, dtype=dt)
        self.hl_target[:, 0] = 3.5
        self.hl_arc = torch.zeros((n,), device=dev, dtype=dt)
        self.hl_home = torch.zeros((n, 2), device=dev, dtype=dt)
        self.hl_home[:, 0] = -3.45
        self.shot_was_active = torch.zeros((n,), device=dev, dtype=torch.bool)
        self.shot_req_face = torch.zeros((n,), device=dev, dtype=torch.int8)
        self.batch_size = n

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != 115:
            raise ValueError("Expected Stage 4 raw observations with shape (N, 115)")
        output_device = raw.device
        model_device = self.q_ready.device
        raw_cpu = raw.to(device=torch.device("cpu"), dtype=torch.float32)
        n = raw_cpu.shape[0]
        fresh = n != self.batch_size
        if fresh:
            self._allocate(n, raw_cpu)
        reset = raw_cpu[:, 114] > 0.5
        if fresh:
            reset = torch.ones_like(reset)

        side = raw_cpu[:, 0]
        root_pos_w = raw_cpu[:, 1:4]
        root_vel_w = raw_cpu[:, 4:7]
        root_quat_w = raw_cpu[:, 7:11]
        gravity_b = raw_cpu[:, 11:14]
        ang_vel_b = raw_cpu[:, 14:17]
        q_rel_default = raw_cpu[:, 17:40]
        qd = raw_cpu[:, 40:63]
        pelvis_pos_w = raw_cpu[:, 63:66]
        pelvis_vel_w = raw_cpu[:, 66:69]
        pelvis_quat_w = raw_cpu[:, 69:73]
        lfoot_pos_w = raw_cpu[:, 73:76]
        rfoot_pos_w = raw_cpu[:, 76:79]
        lfoot_vel_w = raw_cpu[:, 79:82]
        rfoot_vel_w = raw_cpu[:, 82:85]
        racket_pos_w = raw_cpu[:, 85:88]
        racket_vel_w = raw_cpu[:, 88:91]
        racket_quat_w = raw_cpu[:, 91:95]
        opp_pos_w = raw_cpu[:, 95:98]
        opp_vel_w = raw_cpu[:, 98:101]
        opp_quat_w = raw_cpu[:, 101:105]
        opp_gravity_b = raw_cpu[:, 105:108]
        ball_pos_w = raw_cpu[:, 108:111]
        ball_vel_w = raw_cpu[:, 111:114]

        # Exact 180-deg canonical Z-rotation for side == 1
        s_sign = (1.0 - 2.0 * side).unsqueeze(-1)
        xy_scale = torch.cat((s_sign, s_sign, torch.ones_like(s_sign)), dim=-1)
        root_pos = root_pos_w * xy_scale
        root_vel = root_vel_w * xy_scale
        pelvis_pos = pelvis_pos_w * xy_scale
        pelvis_vel = pelvis_vel_w * xy_scale
        lfoot_pos = lfoot_pos_w * xy_scale
        rfoot_pos = rfoot_pos_w * xy_scale
        lfoot_vel = lfoot_vel_w * xy_scale
        rfoot_vel = rfoot_vel_w * xy_scale
        racket_pos = racket_pos_w * xy_scale
        racket_vel = racket_vel_w * xy_scale
        racket_face_x = _quat_rotate_x(racket_quat_w) * xy_scale
        opp_pos = opp_pos_w * xy_scale
        opp_vel = opp_vel_w * xy_scale
        ball_pos = ball_pos_w * xy_scale
        ball_vel = ball_vel_w * xy_scale
        yaw_trio = yaw_from_quat(torch.stack((root_quat_w, pelvis_quat_w, opp_quat_w), dim=1).reshape(3 * n, 4)).reshape(n, 3)
        yaw_canon = wrap_to_pi(yaw_trio - side.unsqueeze(-1) * math.pi)
        root_yaw = yaw_canon[:, 0]
        pelvis_yaw = yaw_canon[:, 1]
        opp_yaw = yaw_canon[:, 2]

        # 1. L0-Front: Strictly objective RK4 physics scan & OOB/net-fault gate
        l0_obj, should_hit, is_serve, land_xy, t_land = self.l0.step_front(
            ball_pos, ball_vel, racket_pos, pelvis_pos[:, :2], pelvis_yaw, reset
        )

        # 2. L2 Brain (5 Hz): either learned 76-D Stage 4 PFSP actor or 74-D Rule/V2ProBrainMLP
        if bool(reset.any()):
            self.brain_step_cnt = torch.where(reset, torch.zeros_like(self.brain_step_cnt), self.brain_step_cnt)
            self.shot_was_active = torch.where(reset, torch.zeros_like(self.shot_was_active), self.shot_was_active)
            self.shot_req_face = torch.where(reset, torch.zeros_like(self.shot_req_face), self.shot_req_face)

        brain_tick = reset | ((self.brain_step_cnt % self.brain_decimation) == 0)
        if self.use_hl76:
            self_f = pack_agent_frame_7d(root_pos, root_vel, root_yaw, gravity_b)
            opp_f = pack_agent_frame_7d(opp_pos, opp_vel, opp_yaw, opp_gravity_b)
            ball_f = pack_ball_frame_6d(ball_pos, ball_vel)
            reset_3 = reset[:, None, None]
            self.self_hist76 = torch.where(
                reset_3,
                self_f.unsqueeze(1).expand(-1, 2, -1),
                torch.cat((self_f.unsqueeze(1), self.self_hist76[:, :-1]), dim=1),
            )
            self.opp_hist76 = torch.where(
                reset_3,
                opp_f.unsqueeze(1).expand(-1, 2, -1),
                torch.cat((opp_f.unsqueeze(1), self.opp_hist76[:, :-1]), dim=1),
            )
            self.ball_hist76 = torch.where(
                reset_3,
                ball_f.unsqueeze(1).expand(-1, 5, -1),
                torch.cat((ball_f.unsqueeze(1), self.ball_hist76[:, :-1]), dim=1),
            )
            if bool(brain_tick.any()):
                hl_flags = BS.compute_ball_flags(ball_pos, ball_vel)
                hl_preview = BS.preview_ball_trajectory_export(ball_pos, ball_vel)
                hl_obs = OL.build_hl_obs(
                    self_hist=self.self_hist76.reshape(n, -1),
                    opp_hist=self.opp_hist76.reshape(n, -1),
                    ball_hist=self.ball_hist76.reshape(n, -1),
                    preview=hl_preview,
                    ball_incoming=hl_flags[0],
                    is_serve=hl_flags[1],
                    opp_is_serve=hl_flags[2],
                    ball_outgoing=hl_flags[3],
                )
                hl_new = self.hl76_actor(hl_obs.to(model_device)).cpu()
                if hl_new.shape[1] == 5:
                    hl_new = torch.cat((hl_new, torch.full((n, 1), 0.85, dtype=hl_new.dtype)), dim=-1)
                self.hl76_action = torch.where(brain_tick.unsqueeze(-1), hl_new, self.hl76_action)
                b_tgt, b_arc, b_home, _, _ = decode_tactical_action(self.hl76_action)
                self.hl_target = torch.where(brain_tick.unsqueeze(-1), b_tgt, self.hl_target)
                self.hl_arc = torch.where(brain_tick, b_arc, self.hl_arc)
                self.hl_home = torch.where(brain_tick.unsqueeze(-1), b_home, self.hl_home)
        else:
            self_tilt = torch.acos((-gravity_b[:, 2]).clamp(-1.0, 1.0))
            opp_tilt = torch.acos((-opp_gravity_b[:, 2]).clamp(-1.0, 1.0))
            cur_frame = torch.cat(
                (
                    (pelvis_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                    (pelvis_vel[:, :2] / 4.0).clamp(-2.0, 2.0),
                    torch.cos(pelvis_yaw).unsqueeze(-1),
                    torch.sin(pelvis_yaw).unsqueeze(-1),
                    (self_tilt / 1.5).unsqueeze(-1),
                    (opp_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                    (opp_vel[:, :2] / 4.0).clamp(-2.0, 2.0),
                    (opp_tilt / 1.5).unsqueeze(-1),
                    (ball_pos[:, :2] / 6.7).clamp(-2.0, 2.0),
                    (ball_vel[:, :2] / 15.0).clamp(-2.0, 2.0),
                ),
                dim=-1,
            )
            if bool(reset.any()):
                rep_f = cur_frame.unsqueeze(1).expand(n, 4, 16)
                self.brain_hist = torch.where(reset.unsqueeze(-1).unsqueeze(-1), rep_f, self.brain_hist)
            if bool(brain_tick.any()):
                shifted = torch.cat((self.brain_hist[:, 1:, :], cur_frame.unsqueeze(1)), dim=1)
                self.brain_hist = torch.where(brain_tick.unsqueeze(-1).unsqueeze(-1), shifted, self.brain_hist)
                b_obs = torch.cat((self.brain_hist.reshape(n, -1), l0_obj), dim=-1).to(model_device)
                b_tgt_d, b_arc_d, b_home_d = self.brain(b_obs)
                self.hl_target = torch.where(brain_tick.unsqueeze(-1), b_tgt_d.cpu(), self.hl_target)
                self.hl_arc = torch.where(brain_tick, b_arc_d.cpu(), self.hl_arc)
                self.hl_home = torch.where(brain_tick.unsqueeze(-1), b_home_d.cpu(), self.hl_home)
        self.brain_step_cnt = self.brain_step_cnt + 1

        # 3. L0-Back: Continuous 0.35-2.00m intercept + 0.35s latch + 5-frame strip + height-linked lunge
        p_star, t_star, slack_star, strip_flat, target_h_base, eff_target, eff_arc, latched = self.l0.step_back(
            ball_pos, ball_vel, pelvis_pos[:, :2], pelvis_yaw, should_hit, self.hl_target, self.hl_arc
        )
        i_non_strike = ~should_hit
        act_f = should_hit.to(dtype=raw_cpu.dtype)
        act_3 = act_f.unsqueeze(-1)

        # Assign required FH/BH face once on shot start (body-jam |dy_p|<0.30m -> free face 0; serve -> 0)
        newly_active = should_hit & (~self.shot_was_active)
        anchor_rel_p = world_to_heading(p_star[:, :2] - pelvis_pos[:, :2], pelvis_yaw)
        face_auto = torch.where(
            anchor_rel_p[:, 1].abs() < 0.30,
            torch.zeros((n,), dtype=torch.int8),
            torch.where(anchor_rel_p[:, 1] <= 0.0, torch.ones((n,), dtype=torch.int8), -torch.ones((n,), dtype=torch.int8)),
        )
        face_new = torch.where(is_serve, torch.zeros((n,), dtype=torch.int8), face_auto)
        self.shot_req_face = torch.where(newly_active, face_new, self.shot_req_face)
        self.shot_req_face = torch.where(i_non_strike, torch.zeros_like(self.shot_req_face), self.shot_req_face)
        self.shot_was_active = should_hit

        # Exact speed-gated g_ready funnel (matches obs_v2.compute_ready_gate)
        pos_err_home = torch.linalg.vector_norm(self.hl_home - pelvis_pos[:, :2], dim=-1)
        yaw_err_home = wrap_to_pi(-pelvis_yaw).abs()
        speed_xy = torch.linalg.vector_norm(pelvis_vel[:, :2], dim=-1)
        g_ready = (
            i_non_strike.to(dtype=raw_cpu.dtype)
            * torch.exp(-(pos_err_home / 0.25).square())
            * torch.exp(-(yaw_err_home / 0.25).square())
            * torch.exp(-(speed_xy / 0.55).square())
        )

        # Joint state & history resets
        default_q_cpu = self.default_q.cpu()
        q_ready_cpu = self.q_ready.cpu()
        leg_idx_cpu = self.leg_idx.cpu()
        upper_idx_cpu = self.upper_idx.cpu()

        q_actual = q_rel_default + default_q_cpu
        q_rel_ready = q_actual - q_ready_cpu
        q_leg_rel = q_rel_ready.index_select(1, leg_idx_cpu)
        q_upper_rel = q_rel_ready.index_select(1, upper_idx_cpu)

        reset_1 = reset.unsqueeze(-1)
        reset_h = reset.unsqueeze(0).unsqueeze(-1)
        self.last_a_2b = torch.where(reset_1, torch.zeros_like(self.last_a_2b), self.last_a_2b)
        self.last_a_leg = torch.where(reset_1, torch.zeros_like(self.last_a_leg), self.last_a_leg)
        self.upper_q_hist = torch.where(reset_h, q_upper_rel.unsqueeze(0).expand(3, -1, -1), self.upper_q_hist)
        self.upper_a_hist = torch.where(reset_h, torch.zeros_like(self.upper_a_hist), self.upper_a_hist)
        self.leg_q_hist = torch.where(reset_h, q_leg_rel.unsqueeze(0).expand(3, -1, -1), self.leg_q_hist)
        self.leg_a_hist = torch.where(reset_h, torch.zeros_like(self.leg_a_hist), self.leg_a_hist)

        # 4. Assemble exact 205-D Stage 2B-Pro observation (bit-for-bit match to T1V2ProStage2BEnv!)
        pelvis_vel_p = world_to_heading(pelvis_vel, pelvis_yaw)
        racket_pos_p = world_to_heading(racket_pos - pelvis_pos, pelvis_yaw)
        racket_vel_p = world_to_heading(racket_vel, pelvis_yaw)
        racket_face_x_p = world_to_heading(racket_face_x, pelvis_yaw)
        ball_pos_p = world_to_heading(ball_pos - pelvis_pos, pelvis_yaw) * act_3
        ball_vel_p = world_to_heading(ball_vel, pelvis_yaw) * act_3
        land_rel_xy = world_to_heading(land_xy - pelvis_pos[:, :2], pelvis_yaw) * act_3
        ball_land_p = torch.cat((land_rel_xy / 3.0, (t_land.clamp(0.0, 2.5) / 1.5 * act_f).unsqueeze(-1)), dim=-1)
        home_xy_p = world_to_heading(self.hl_home - pelvis_pos[:, :2], pelvis_yaw)
        cmd_target_norm = torch.stack(((eff_target[:, 0] - 3.5) / 3.5, eff_target[:, 1] / 2.6), dim=-1)

        body_165 = torch.cat(
            (
                ((root_pos[:, 2] - self.ready_root_z) / 0.20).unsqueeze(-1),
                gravity_b,
                pelvis_vel_p / 3.0,
                ang_vel_b / 4.0,
                q_rel_ready,
                qd / 10.0,
                self.last_a_2b / 2.0,
                self.upper_q_hist[0],
                self.upper_a_hist[0] / 2.0,
                self.upper_q_hist[1],
                self.upper_a_hist[1] / 2.0,
                self.upper_q_hist[2],
                self.upper_a_hist[2] / 2.0,
                racket_pos_p,
                racket_vel_p / 10.0,
                racket_face_x_p,
                ball_pos_p / 3.0,
                ball_vel_p / 15.0,
                act_f.unsqueeze(-1),
                ball_land_p,
                cmd_target_norm,
                eff_arc.unsqueeze(-1),
                home_xy_p / 3.0,
                is_serve.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                i_non_strike.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                g_ready.unsqueeze(-1),
                latched.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                self.l0._has_contact.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                self.shot_req_face.to(dtype=raw_cpu.dtype).unsqueeze(-1),
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)

        opt_dp = world_to_heading(p_star[:, :2] - pelvis_pos[:, :2], pelvis_yaw)
        opt_feat_5 = (
            torch.cat(
                (
                    (opt_dp / 3.0).clamp(-3.0, 3.0),
                    ((p_star[:, 2] - 1.0) / 1.0).clamp(-2.0, 2.0).unsqueeze(-1),
                    (t_star / 2.0).clamp(0.0, 2.0).unsqueeze(-1),
                    (slack_star / 2.5).clamp(-1.5, 1.5).unsqueeze(-1),
                ),
                dim=-1,
            )
            * act_3
        )
        obs_2b = torch.cat((body_165, strip_flat * act_3, opt_feat_5), dim=-1)

        obs_2b_dev = obs_2b.to(model_device)
        a_2b_dev = self.stage2b_actor(obs_2b_dev)
        delta_leg_dual = torch.zeros((n, 12), device=model_device, dtype=a_2b_dev.dtype)
        if self.use_dual_residual:
            res_dev = self.residual_actor(obs_2b_dev)
            act_dev = act_3.to(model_device)
            delta_up = torch.tanh(res_dev[:, 0:9]) * self.upper_residual_scale * act_dev
            delta_off = torch.tanh(res_dev[:, 9:13]) * self.offset_residual_scale * act_dev
            delta_leg_dual = torch.tanh(res_dev[:, 13:25]) * self.leg_residual_scale * act_dev
            a_2b_dev = a_2b_dev + torch.cat((delta_up, delta_off), dim=-1)
        a_2b_cpu = a_2b_dev.cpu()

        self.upper_q_hist = torch.cat((q_upper_rel.unsqueeze(0), self.upper_q_hist[0:2]), dim=0)
        self.upper_a_hist = torch.cat((self.last_a_2b.unsqueeze(0), self.upper_a_hist[0:2]), dim=0)
        self.last_a_2b = a_2b_cpu[:, :13]

        # 5. Decode widened V2-Pro 4D offsets around height-linked lunge base -> Stage 2A commands
        delta_xy, delta_yaw, h_target = decode_v2pro_offset(a_2b_cpu[:, 9:13], target_h_base, i_non_strike)
        base_xy = torch.where(i_non_strike.unsqueeze(-1), self.hl_home, p_star[:, :2])
        tgt_xy_raw = base_xy + delta_xy
        target_xy_2a = torch.stack((tgt_xy_raw[:, 0].clamp(-6.50, -0.50), tgt_xy_raw[:, 1].clamp(-2.55, 2.55)), dim=-1)
        target_yaw_2a = wrap_to_pi(delta_yaw)

        # 6. Assemble exact 160-D Stage 2A actor observation (bit-for-bit match to T1V2ProStage2AEnv!)
        l_rel_xy_p = world_to_heading((lfoot_pos - pelvis_pos)[:, :2], pelvis_yaw)
        r_rel_xy_p = world_to_heading((rfoot_pos - pelvis_pos)[:, :2], pelvis_yaw)
        l_pos_p = torch.cat((l_rel_xy_p, (lfoot_pos[:, 2] - self.sole_offset).unsqueeze(-1)), dim=-1)
        r_pos_p = torch.cat((r_rel_xy_p, (rfoot_pos[:, 2] - self.sole_offset).unsqueeze(-1)), dim=-1)
        l_vel_p = world_to_heading(lfoot_vel, pelvis_yaw)
        r_vel_p = world_to_heading(rfoot_vel, pelvis_yaw)

        delta_2a = target_xy_2a - pelvis_pos[:, :2]
        dist_2a = torch.linalg.vector_norm(delta_2a, dim=-1)
        cmd_pos_p = world_to_heading(delta_2a, pelvis_yaw).clamp(-4.0, 4.0)
        d_yaw_2a = wrap_to_pi(target_yaw_2a - pelvis_yaw)

        obs_2a = torch.cat(
            (
                ((root_pos[:, 2] - self.ready_root_z) / 0.20).unsqueeze(-1),
                gravity_b,
                pelvis_vel_p / 3.0,
                ang_vel_b / 4.0,
                q_rel_ready,
                qd / 10.0,
                self.last_a_leg / 2.0,
                self.leg_q_hist[0],
                self.leg_a_hist[0] / 2.0,
                self.leg_q_hist[1],
                self.leg_a_hist[1] / 2.0,
                self.leg_q_hist[2],
                self.leg_a_hist[2] / 2.0,
                l_pos_p / 0.5,
                r_pos_p / 0.5,
                l_vel_p / 3.0,
                r_vel_p / 3.0,
                cmd_pos_p / 2.0,
                (dist_2a.clamp(max=5.0) / 2.0).unsqueeze(-1),
                torch.cos(d_yaw_2a).unsqueeze(-1),
                torch.sin(d_yaw_2a).unsqueeze(-1),
                ((h_target - self.ready_root_z) / 0.15).unsqueeze(-1),
                i_non_strike.to(dtype=raw_cpu.dtype).unsqueeze(-1),
                g_ready.unsqueeze(-1),
            ),
            dim=-1,
        ).clamp(-5.0, 5.0)

        a_leg_dev = self.stage2a_actor(obs_2a.to(model_device))
        if self.use_dual_residual:
            a_leg_dev = a_leg_dev + delta_leg_dual
        elif self.leg_residual_scale > 0.0 and a_2b_dev.shape[1] >= 25:
            delta_a_leg_dev = torch.tanh(a_2b_dev[:, 13:25]) * self.leg_residual_scale * act_3.to(model_device)
            a_leg_dev = a_leg_dev + delta_a_leg_dev
        a_leg_cpu = a_leg_dev.cpu()

        self.leg_q_hist = torch.cat((q_leg_rel.unsqueeze(0), self.leg_q_hist[0:2]), dim=0)
        self.leg_a_hist = torch.cat((self.last_a_leg.unsqueeze(0), self.leg_a_hist[0:2]), dim=0)
        self.last_a_leg = a_leg_cpu

        # 7. Map through exact V2ActionContract to official eval-play 23-D action
        q_target = self.q_anchor.unsqueeze(0).expand(n, -1).clone()
        q_leg_raw = self.q_anchor.index_select(0, self.leg_idx) + self.action_scale.index_select(0, self.leg_idx) * a_leg_dev
        q_leg = torch.maximum(
            torch.minimum(q_leg_raw, self.target_upper.index_select(0, self.leg_idx)),
            self.target_lower.index_select(0, self.leg_idx),
        )
        q_up_raw = self.q_anchor.index_select(0, self.upper_idx) + self.action_scale.index_select(0, self.upper_idx) * a_2b_dev[:, :9]
        q_up = torch.maximum(
            torch.minimum(q_up_raw, self.target_upper.index_select(0, self.upper_idx)),
            self.target_lower.index_select(0, self.upper_idx),
        )
        q_target.index_copy_(1, self.leg_idx, q_leg)
        q_target.index_copy_(1, self.upper_idx, q_up)
        q_target.index_fill_(1, self.head_idx, 0.0)
        return ((q_target - self.default_q) / self.official_scale).to(output_device)


__all__ = [
    "RuleTacticalBrainV2Pro",
    "Stage4V2ProHierarchicalPolicy",
    "V2ProBrainMLP",
    "ZeroResidualActorV2Pro",
]
