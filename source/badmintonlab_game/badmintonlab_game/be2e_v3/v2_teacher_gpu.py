"""GPU-batched V2-50Hz teacher, raw 115/116-D obs builders, and privileged critic feature builders.

Runs the full frozen ``be2e_v2`` 50 Hz hierarchy (Stage 3 + Triton RK4 ballistic solver +
Stage 2B + dual-frozen Stage 2C residual + Stage 2A + V2ActionContract) entirely on GPU so
4096-court online DAgger distillation and Phase 2 PFSP RL fine-tuning run at full Isaac Lab speed.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn as nn

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims
from badmintonlab_game.be2e.tactical import (
    TacticalHistory,
    build_stage3_hl_obs,
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from badmintonlab_game.be2e_v2.ballistic_solver import (
    predict_multi_height_intercepts,
    solve_shuttle_decision_fast,
)
from badmintonlab_game.be2e_v2.obs_2b import (
    INTERCEPT_HEIGHTS_2B,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    UpperHistoryBuffer,
    build_stage2b_actor_obs,
    decode_dual_residual,
    decode_stage2b_offset,
    pack_multi_height_intercepts,
)
from badmintonlab_game.be2e_v2.obs_v2 import (
    STAGE2A_ACTOR_DIM,
    LegHistoryBuffer,
    build_stage2a_actor_obs,
    compute_ready_gate,
)
from badmintonlab_game.be2e_v2.ready_anchor import (
    NUM_LEG_JOINTS,
    OFFICIAL_T1_JOINT_NAMES,
    READY_ROOT_Z,
    V2ActionContract,
)
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .e2e_gru_policy import AUX_TARGET_DIM, PRIV_CRITIC_EXTRA_DIM, RAW_OBS_DIM
from .v2_coach_buff import compute_lead_target_xy, select_adaptive_intercept_anchor


def _quat_rotate_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        dim=-1,
    )


def _load_frozen_ln_actor(ckpt_path: str, in_dim: int, out_dim: int, device: torch.device) -> tuple[nn.Module, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    infos = payload.get("infos") if isinstance(payload, dict) and isinstance(payload.get("infos"), dict) else {}
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(in_dim, out_dim, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, infos


class CourtRawObsExtractor:
    """Extracts official 115-D (V2/V3) and 116-D (V1) raw observations directly on GPU from ``DualAgentBadmintonEnv``."""

    def __init__(self, base_env: Any) -> None:
        self.base = base_env
        self.device = torch.device(base_env.device)
        self.num_courts = int(base_env.num_envs)
        self._robots = base_env._robots
        self._shuttle = base_env._shuttle
        self._waist_ids = tuple(int(r.find_bodies("Waist")[0][0]) for r in self._robots)
        self._lfoot_ids = tuple(int(r.find_bodies("left_foot_link")[0][0]) for r in self._robots)
        self._rfoot_ids = tuple(int(r.find_bodies("right_foot_link")[0][0]) for r in self._robots)
        self._sweet_ids = tuple(int(r.find_bodies("racket_sweet_spot")[0][0]) for r in self._robots)
        self._racket_ids = tuple(int(r.find_bodies("racket_link")[0][0]) for r in self._robots)

    def build_raw_115(self, side: int, reset_flags: torch.Tensor) -> torch.Tensor:
        """Exact bit-for-bit match to ``player_cfg.py`` (115-D) on GPU for all courts."""
        origins = self.base.scene.env_origins
        r = self._robots[side].data
        opp = self._robots[1 - side].data
        sh = self._shuttle.data
        n = self.num_courts

        w_id = self._waist_ids[side]
        lf_id = self._lfoot_ids[side]
        rf_id = self._rfoot_ids[side]
        sw_id = self._sweet_ids[side]
        rk_id = self._racket_ids[side]

        raw = torch.cat(
            (
                torch.full((n, 1), float(side), device=self.device),
                r.root_pos_w - origins,
                r.root_lin_vel_w,
                r.root_quat_w,
                r.projected_gravity_b,
                r.root_ang_vel_b,
                r.joint_pos - r.default_joint_pos,
                r.joint_vel - r.default_joint_vel,
                r.body_link_pos_w[:, w_id] - origins,
                r.body_com_lin_vel_w[:, w_id],
                r.body_link_quat_w[:, w_id],
                r.body_link_pos_w[:, lf_id] - origins,
                r.body_link_pos_w[:, rf_id] - origins,
                r.body_com_lin_vel_w[:, lf_id],
                r.body_com_lin_vel_w[:, rf_id],
                r.body_link_pos_w[:, sw_id] - origins,
                r.body_com_lin_vel_w[:, sw_id],
                r.body_link_quat_w[:, rk_id],
                opp.root_pos_w - origins,
                opp.root_lin_vel_w,
                opp.root_quat_w,
                opp.projected_gravity_b,
                sh.root_pos_w - origins,
                sh.root_lin_vel_w,
                reset_flags.to(dtype=torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )
        assert raw.shape == (n, RAW_OBS_DIM), raw.shape
        return raw

    def build_raw_116_v1(
        self,
        side: int,
        last_action_sent: torch.Tensor,
        reset_flags: torch.Tensor,
        court_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Exact bit-for-bit match to V1 ``player_cfg.py`` (116-D) on a court subset."""
        origins = self.base.scene.env_origins[court_ids]
        r = self._robots[side].data
        opp = self._robots[1 - side].data
        sh = self._shuttle.data
        k = len(court_ids)
        sw_id = self._sweet_ids[side]
        rk_id = self._racket_ids[side]

        return torch.cat(
            (
                torch.full((k, 1), float(side), device=self.device),
                r.root_pos_w[court_ids] - origins,
                r.root_lin_vel_w[court_ids],
                r.root_quat_w[court_ids],
                r.projected_gravity_b[court_ids],
                r.root_ang_vel_b[court_ids],
                r.joint_pos[court_ids] - r.default_joint_pos[court_ids],
                r.joint_vel[court_ids] - r.default_joint_vel[court_ids],
                last_action_sent,
                r.body_link_pos_w[court_ids, sw_id] - origins,
                r.body_com_lin_vel_w[court_ids, sw_id],
                r.body_link_quat_w[court_ids, rk_id],
                opp.root_pos_w[court_ids] - origins,
                opp.root_lin_vel_w[court_ids],
                opp.root_quat_w[court_ids],
                opp.projected_gravity_b[court_ids],
                sh.root_pos_w[court_ids] - origins,
                sh.root_lin_vel_w[court_ids],
                reset_flags[court_ids].to(dtype=torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )


def reset_v1_side_pose(base_env: Any, court_ids: torch.Tensor, side: int) -> None:
    """Reset one side's robot to V1's exact default standing spawn pose (for realistic V1 opponent play)."""
    if len(court_ids) == 0:
        return
    robot = base_env._robots[side]
    k = len(court_ids)
    dev = robot.device
    half_len = float(base_env._half_len)
    singles_w = float(base_env._bounds_half_w)

    x_center = -0.5 * half_len if side == 0 else 0.5 * half_len
    x = x_center + (torch.rand(k, device=dev) * 0.70 - 0.35)
    y = (torch.rand(k, device=dev) * 0.30 - 0.15) * singles_w
    z_off = torch.rand(k, device=dev) * 0.02 - 0.01
    yaw_base = 0.0 if side == 0 else math.pi
    yaw = yaw_base + (torch.rand(k, device=dev) * 0.24 - 0.12)

    root_state = robot.data.default_root_state[court_ids].clone()
    root_state[:, 0] = base_env.scene.env_origins[court_ids, 0] + x
    root_state[:, 1] = base_env.scene.env_origins[court_ids, 1] + y
    root_state[:, 2] = base_env.scene.env_origins[court_ids, 2] + root_state[:, 2] + z_off
    half_yaw = 0.5 * yaw
    root_state[:, 3] = torch.cos(half_yaw)
    root_state[:, 4] = 0.0
    root_state[:, 5] = 0.0
    root_state[:, 6] = torch.sin(half_yaw)
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state, env_ids=court_ids)

    q_def = robot.data.default_joint_pos[court_ids]
    scale = 0.95 + 0.10 * torch.rand_like(q_def)
    q0 = q_def * scale
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, env_ids=court_ids)


class V2TeacherGPU:
    """Fast 100%-GPU stateful V2-50Hz teacher running on ``M`` independent trajectory slots.

    Produces official 23-D ``eval-play`` actions (exact match to ``Stage4V2HierarchicalPolicy``)
    plus dense 11-D auxiliary physics/tactical supervision targets for pure-GRU distillation.
    """

    def __init__(
        self,
        num_slots: int,
        device: torch.device,
        *,
        stage2a_ckpt: str,
        stage2b_ckpt: str,
        stage2c_ckpt: str,
        stage3_ckpt: str,
        contract: V2ActionContract,
        latch_time_s: float = 0.28,
        offset_max_xy: float = 0.65,
        offset_max_yaw: float = 1.25,
        offset_h_min: float = 0.54,
        offset_h_max: float = 0.70,
        upper_residual_scale: float = 0.25,
        offset_residual_scale: float = 0.25,
        leg_residual_scale: float = 0.25,
    ) -> None:
        self.num_slots = int(num_slots)
        self.device = torch.device(device)
        self.contract = contract.to(self.device)
        self.leg_idx = self.contract.leg_idx
        self.upper_idx = self.contract.upper_idx

        self.latch_time_s = float(latch_time_s)
        self.offset_max_xy = float(offset_max_xy)
        self.offset_max_yaw = float(offset_max_yaw)
        self.offset_h_min = float(offset_h_min)
        self.offset_h_max = float(offset_h_max)
        self.upper_residual_scale = float(upper_residual_scale)
        self.offset_residual_scale = float(offset_residual_scale)
        self.leg_residual_scale = float(leg_residual_scale)

        self.stage2a_actor, _ = _load_frozen_ln_actor(stage2a_ckpt, STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, self.device)
        self.stage2b_actor, _ = _load_frozen_ln_actor(stage2b_ckpt, STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, self.device)
        self.residual_actor, s2c_infos = _load_frozen_ln_actor(stage2c_ckpt, STAGE2B_ACTOR_DIM, 25, self.device)
        if "upper_residual_scale" in s2c_infos:
            self.upper_residual_scale = float(s2c_infos["upper_residual_scale"])
        if "offset_residual_scale" in s2c_infos:
            self.offset_residual_scale = float(s2c_infos["offset_residual_scale"])
        if "leg_residual_scale" in s2c_infos:
            self.leg_residual_scale = float(s2c_infos["leg_residual_scale"])
        self.stage3_actor, _ = _load_frozen_ln_actor(stage3_ckpt, 76, 6, self.device)

        m = self.num_slots
        self._a_leg = torch.zeros((m, NUM_LEG_JOINTS), device=self.device)
        self._a_2b = torch.zeros((m, STAGE2B_ACTION_DIM), device=self.device)
        self._leg_hist = LegHistoryBuffer(m, self.device)
        self._upper_hist = UpperHistoryBuffer(m, self.device)
        self._tactical_hist = TacticalHistory(m, self.device)
        self._shot_was_active = torch.zeros(m, dtype=torch.bool, device=self.device)
        self._shot_has_contact = torch.zeros(m, dtype=torch.bool, device=self.device)
        self._shot_latched = torch.zeros(m, dtype=torch.bool, device=self.device)
        self._shot_req_face = torch.zeros(m, dtype=torch.int8, device=self.device)
        self._latched_target = torch.zeros((m, 2), device=self.device)
        self._latched_target[:, 0] = 3.5
        self._latched_arc = torch.zeros(m, device=self.device)
        self._prev_ball_vel = torch.zeros((m, 3), device=self.device)

    @classmethod
    def from_default_v2(
        cls,
        num_slots: int,
        device: torch.device,
        robot: Any,
        repo_root: str = "/personal_fast_storage/BadmintonLab-Game",
    ) -> V2TeacherGPU:
        if tuple(robot.joint_names) != OFFICIAL_T1_JOINT_NAMES:
            raise ValueError(f"Joint order mismatch: {robot.joint_names}")
        limits = robot.data.joint_pos_limits[0]
        contract = V2ActionContract(
            default_q=robot.data.default_joint_pos[0].clone().to(device),
            hard_lower=limits[:, 0].clone().to(device),
            hard_upper=limits[:, 1].clone().to(device),
            target_overshoot_scale=2.2,
        )
        return cls(
            num_slots=num_slots,
            device=device,
            stage2a_ckpt=os.path.join(repo_root, "logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt"),
            stage2b_ckpt=os.path.join(repo_root, "logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms_v4/model_300.pt"),
            stage2c_ckpt=os.path.join(repo_root, "logs/rsl_rl/t1_be2e_v2_s2c/s2c_v2_dual_res/model_100.pt"),
            stage3_ckpt=os.path.join(repo_root, "logs/rsl_rl/t1_be2e_v2_s3/s3_v2_physx/model_175.pt"),
            contract=contract,
        )

    @torch.no_grad()
    def step_raw_115(
        self,
        raw: torch.Tensor,
        *,
        target_lead_mask: torch.Tensor | None = None,
        target_lead_min_dist: float = 0.55,
        target_lead_gain: float = 0.45,
        target_lead_max_m: float = 0.45,
        override_target_xy: torch.Tensor | None = None,
        override_arc: torch.Tensor | None = None,
        override_home_xy: torch.Tensor | None = None,
        override_mask: torch.Tensor | None = None,
        override_home_mask: torch.Tensor | None = None,
        smart_intercept_mask: torch.Tensor | None = None,
        smart_intercept_v_reach: float = 2.35,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Advance V2-50Hz teacher on all ``M`` slots from 115-D raw obs.

        ``target_lead_mask``, ``override_{target_xy,arc,home_xy,mask}``, and ``smart_intercept_mask``
        are opt-in training-only coach buffs: slots where the masks are False (or None) are
        **bit-identical** to the plain V2 teacher.

        Returns ``(action_23 (M, 23), aux_targets (M, 11), info_dict)``.
        """
        m = raw.shape[0]
        if m != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} slots, got {m}")
        dev = self.device
        reset = raw[:, 114] > 0.5

        side = raw[:, 0]
        root_pos_w = raw[:, 1:4]
        root_vel_w = raw[:, 4:7]
        root_quat_w = raw[:, 7:11]
        gravity_b = raw[:, 11:14]
        ang_vel_b = raw[:, 14:17]
        q_rel_default = raw[:, 17:40]
        qd = raw[:, 40:63]
        pelvis_pos_w = raw[:, 63:66]
        pelvis_vel_w = raw[:, 66:69]
        pelvis_quat_w = raw[:, 69:73]
        lfoot_pos_w = raw[:, 73:76]
        rfoot_pos_w = raw[:, 76:79]
        lfoot_vel_w = raw[:, 79:82]
        rfoot_vel_w = raw[:, 82:85]
        racket_pos_w = raw[:, 85:88]
        racket_vel_w = raw[:, 88:91]
        racket_quat_w = raw[:, 91:95]
        opp_pos_w = raw[:, 95:98]
        opp_vel_w = raw[:, 98:101]
        opp_quat_w = raw[:, 101:105]
        opp_gravity_b = raw[:, 105:108]
        ball_pos_w = raw[:, 108:111]
        ball_vel_w = raw[:, 111:114]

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

        yaw_trio = yaw_from_quat(torch.stack((root_quat_w, pelvis_quat_w, opp_quat_w), dim=1).reshape(3 * m, 4)).reshape(
            m, 3
        )
        yaw_canon = wrap_to_pi(yaw_trio - side.unsqueeze(-1) * math.pi)
        root_yaw = yaw_canon[:, 0]
        pelvis_yaw = yaw_canon[:, 1]
        opp_yaw = yaw_canon[:, 2]

        # 1. Tactical 50 Hz history & Stage 3 actor
        self_f = pack_agent_frame_7d(root_pos, root_vel, root_yaw, gravity_b)
        opp_f = pack_agent_frame_7d(opp_pos, opp_vel, opp_yaw, opp_gravity_b)
        ball_f = pack_ball_frame_6d(ball_pos, ball_vel)
        self._tactical_hist.push(self_f, opp_f, ball_f)
        if reset.any():
            r_ids = reset.nonzero(as_tuple=False).squeeze(-1)
            self._tactical_hist.reset(r_ids, self_f[r_ids], opp_f[r_ids], ball_f[r_ids])

        hl_flags = BS.compute_ball_flags(ball_pos, ball_vel)
        hl_preview = BS.preview_ball_trajectory_fast(ball_pos, ball_vel)
        hl_obs = build_stage3_hl_obs(self._tactical_hist, hl_preview, *hl_flags)
        hl_raw = self.stage3_actor(hl_obs)
        hl_target, hl_arc, home_xy, _, _ = decode_tactical_action(hl_raw)
        if override_mask is not None:
            ov_m = override_mask.bool()
            if override_target_xy is not None:
                hl_target = torch.where(ov_m.unsqueeze(-1), override_target_xy.to(dtype=hl_target.dtype), hl_target)
            if override_arc is not None:
                hl_arc = torch.where(ov_m, override_arc.to(dtype=hl_arc.dtype), hl_arc)
        home_ov_m = override_home_mask if override_home_mask is not None else override_mask
        if home_ov_m is not None and override_home_xy is not None:
            home_xy = torch.where(
                home_ov_m.bool().unsqueeze(-1), override_home_xy.to(dtype=home_xy.dtype), home_xy
            )

        # 2. Triton RK4 ballistic solver + exact should_hit gate
        decision = solve_shuttle_decision_fast(ball_pos, ball_vel, dt=0.02, max_steps=125)
        is_serve = decision["is_serve"]
        should_hit_raw = decision["should_hit"]
        land_xy = decision["land_xy"]
        t_land = decision["t_land"]
        incoming = decision["incoming"]

        if reset.any():
            r_ids = reset.nonzero(as_tuple=False).squeeze(-1)
            self._shot_was_active[r_ids] = False
            self._shot_has_contact[r_ids] = False
            self._shot_latched[r_ids] = False
            self._shot_req_face[r_ids] = 0
            self._latched_target[r_ids, 0] = 3.5
            self._latched_target[r_ids, 1] = 0.0
            self._latched_arc[r_ids] = 0.0
            self._prev_ball_vel[r_ids] = ball_vel[r_ids]

        rb_dist = (ball_pos - racket_pos).norm(dim=-1)
        dv_mag = (ball_vel - self._prev_ball_vel).norm(dim=-1)
        impulse_hit = self._shot_was_active & (~self._shot_has_contact) & (rb_dist < 0.55) & (dv_mag > 2.5)
        outgoing_hit = self._shot_was_active & (~self._shot_has_contact) & (ball_vel[:, 0] > 0.35) & (ball_pos[:, 0] < 0.5)
        self._shot_has_contact |= (~reset) & (impulse_hit | outgoing_hit)

        fresh_opp = self._shot_has_contact & (ball_vel[:, 0] < -0.5) & (ball_pos[:, 0] > -0.2)
        self._shot_has_contact &= ~fresh_opp
        self._shot_latched &= ~fresh_opp
        self._prev_ball_vel.copy_(ball_vel)

        should_hit = should_hit_raw & (~self._shot_has_contact)
        i_non_strike = ~should_hit

        intercepts_feat = torch.zeros((m, len(INTERCEPT_HEIGHTS_2B) * 5), device=dev)
        anchor_xy = home_xy.clone()
        anchor_t = torch.full((m,), 2.5, device=dev)
        if should_hit.any():
            ids = should_hit.nonzero(as_tuple=False).squeeze(-1)
            preds_4h = predict_multi_height_intercepts(
                ball_pos[ids], ball_vel[ids], heights=INTERCEPT_HEIGHTS_2B, dt=0.02, steps=125
            )
            intercepts_feat[ids] = pack_multi_height_intercepts(
                preds_4h, pelvis_pos[ids], pelvis_yaw[ids], heights=INTERCEPT_HEIGHTS_2B
            )
            anc = land_xy[ids].clone()
            at = t_land[ids].clone()
            for h in (0.75, 1.40, 1.05):
                ph = preds_4h[h]
                vh = ph["reached_target"]
                anc = torch.where(vh.unsqueeze(-1), ph["p_imp"][:, :2], anc)
                at = torch.where(vh, ph["t_imp"], at)
            if smart_intercept_mask is not None:
                sm_ids = smart_intercept_mask.bool()[ids]
                if bool(sm_ids.any().item()):
                    anc_s, at_s = select_adaptive_intercept_anchor(
                        preds_4h,
                        pelvis_pos[ids, :2],
                        land_xy[ids],
                        t_land[ids],
                        v_reach=float(smart_intercept_v_reach),
                    )
                    anc = torch.where(sm_ids.unsqueeze(-1), anc_s, anc)
                    at = torch.where(sm_ids, at_s, at)
            anchor_xy[ids] = anc
            anchor_t[ids] = at

        newly_active = should_hit & (~self._shot_was_active)
        if newly_active.any():
            rel_p = world_to_heading(anchor_xy - pelvis_pos[:, :2], pelvis_yaw)
            face_auto = torch.where(rel_p[:, 1] <= 0.0, 1, -1).to(torch.int8)
            face_new = torch.where(is_serve, torch.ones_like(face_auto), face_auto)
            self._shot_req_face = torch.where(newly_active, face_new, self._shot_req_face)
        self._shot_req_face = torch.where(i_non_strike, torch.zeros_like(self._shot_req_face), self._shot_req_face)

        entering = should_hit & (~self._shot_latched) & (anchor_t <= self.latch_time_s)
        self._latched_target = torch.where(entering.unsqueeze(-1), hl_target, self._latched_target)
        self._latched_arc = torch.where(entering, hl_arc, self._latched_arc)
        self._shot_latched = (self._shot_latched | entering) & should_hit
        self._shot_was_active.copy_(should_hit)

        eff_target = torch.where(self._shot_latched.unsqueeze(-1), self._latched_target, hl_target)
        eff_arc = torch.where(self._shot_latched, self._latched_arc, hl_arc)

        pos_err = (home_xy - pelvis_pos[:, :2]).norm(dim=-1)
        yaw_err = wrap_to_pi(-pelvis_yaw).abs()
        speed_xy = pelvis_vel[:, :2].norm(dim=-1)
        g_ready = compute_ready_gate(i_non_strike.float(), pos_err, yaw_err, speed=speed_xy)

        # 3. Joint history buffers
        q_actual = q_rel_default + self.contract.default_q
        q_rel_ready = q_actual - self.contract.q_ready
        if reset.any():
            r_ids = reset.nonzero(as_tuple=False).squeeze(-1)
            self._a_2b[r_ids] = 0.0
            self._a_leg[r_ids] = 0.0
            self._upper_hist.reset(r_ids, q_rel_ready[r_ids][:, self.upper_idx])
            self._leg_hist.reset(r_ids, q_rel_ready[r_ids][:, self.leg_idx])

        obs_2b = build_stage2b_actor_obs(
            root_z_local=root_pos[:, 2],
            gravity_b=gravity_b,
            pelvis_lin_vel_w=pelvis_vel,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=ang_vel_b,
            q_rel_ready=q_rel_ready,
            qd=qd,
            last_a_2b=self._a_2b,
            hist1_q_upper=self._upper_hist.q[0],
            hist1_a_2b=self._upper_hist.a[0],
            hist2_q_upper=self._upper_hist.q[1],
            hist2_a_2b=self._upper_hist.a[1],
            hist3_q_upper=self._upper_hist.q[2],
            hist3_a_2b=self._upper_hist.a[2],
            pelvis_pos_local=pelvis_pos,
            racket_pos_local=racket_pos,
            racket_vel_w=racket_vel,
            racket_face_x_w=racket_face_x,
            ball_pos_local=ball_pos,
            ball_vel_w=ball_vel,
            ball_active=should_hit,
            intercepts_4h=intercepts_feat,
            ball_land_xy_local=land_xy,
            ball_t_land=t_land,
            target_landing_court=eff_target,
            shot_arc=eff_arc,
            home_xy_local=home_xy,
            is_serve=is_serve,
            i_non_strike=i_non_strike,
            g_ready=g_ready,
            latched=self._shot_latched,
            has_contact=self._shot_has_contact,
            required_face=self._shot_req_face,
        )

        # 4. Stage 2B + dual-frozen Stage 2C residual
        a_2b_raw = self.stage2b_actor(obs_2b)
        res_out = self.residual_actor(obs_2b)
        d_2b, d_leg = decode_dual_residual(
            res_out,
            upper_scale=self.upper_residual_scale,
            offset_scale=self.offset_residual_scale,
            leg_scale=self.leg_residual_scale,
            non_strike_mask=i_non_strike,
        )
        a_2b = a_2b_raw + d_2b
        self._upper_hist.push(q_rel_ready[:, self.upper_idx], self._a_2b)
        self._a_2b.copy_(a_2b[:, :STAGE2B_ACTION_DIM])

        # 5. Decode 4D offset -> Stage 2A obs & action
        delta_xy, delta_yaw, h_target = decode_stage2b_offset(
            a_2b[:, 9:13],
            max_xy=self.offset_max_xy,
            max_yaw=self.offset_max_yaw,
            h_min=self.offset_h_min,
            h_max=self.offset_h_max,
            non_strike_mask=i_non_strike,
        )
        base_xy = torch.where(i_non_strike.unsqueeze(-1), home_xy, anchor_xy)
        if target_lead_mask is not None:
            base_xy = compute_lead_target_xy(
                pelvis_pos[:, :2],
                base_xy,
                should_hit,
                lead_mask=target_lead_mask,
                anchor_t=anchor_t,
                min_dist=target_lead_min_dist,
                gain=target_lead_gain,
                max_lead=target_lead_max_m,
            )
        tgt_xy = base_xy + delta_xy
        tgt_xy[:, 0] = tgt_xy[:, 0].clamp(-6.50, -0.50)
        tgt_xy[:, 1] = tgt_xy[:, 1].clamp(-2.55, 2.55)
        tgt_yaw = wrap_to_pi(delta_yaw)

        obs_2a = build_stage2a_actor_obs(
            root_z_local=root_pos[:, 2],
            gravity_b=gravity_b,
            pelvis_lin_vel_w=pelvis_vel,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=ang_vel_b,
            q_rel_ready=q_rel_ready,
            qd=qd,
            last_a_leg=self._a_leg,
            hist1_q_leg=self._leg_hist.q[0],
            hist1_a_leg=self._leg_hist.a[0],
            hist2_q_leg=self._leg_hist.q[1],
            hist2_a_leg=self._leg_hist.a[1],
            hist3_q_leg=self._leg_hist.q[2],
            hist3_a_leg=self._leg_hist.a[2],
            pelvis_pos_w=pelvis_pos,
            left_foot_pos_w=lfoot_pos,
            right_foot_pos_w=rfoot_pos,
            left_foot_z_local=lfoot_pos[:, 2] - SOLE_OFFSET,
            right_foot_z_local=rfoot_pos[:, 2] - SOLE_OFFSET,
            left_foot_vel_w=lfoot_vel,
            right_foot_vel_w=rfoot_vel,
            target_xy_local=tgt_xy,
            pelvis_xy_local=pelvis_pos[:, :2],
            target_pelvis_yaw=tgt_yaw,
            target_h=h_target,
            i_non_strike=i_non_strike.float(),
            g_ready=g_ready,
        )
        a_leg = self.stage2a_actor(obs_2a) + d_leg
        self._leg_hist.push(q_rel_ready[:, self.leg_idx], self._a_leg)
        self._a_leg.copy_(a_leg)

        # 6. Official 23-D action via V2ActionContract
        q_leg = self.contract.leg_action_to_target(a_leg)
        q_up = self.contract.upper_action_to_target(a_2b[:, :9])
        q_full = self.contract.compose_full_targets(q_leg, q_up)
        action_23 = self.contract.to_official_action(q_full)

        # 7. Pack 11-D auxiliary supervision targets for pure-GRU training
        aux_targets = torch.cat(
            (
                (land_xy / 6.7).clamp(-2.0, 2.0),  # 0..1
                (t_land.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),  # 2
                should_hit.float().unsqueeze(-1),  # 3 (BCE target)
                (anchor_xy / 6.7).clamp(-2.0, 2.0),  # 4..5
                ((eff_target[:, 0] - 3.5) / 3.5).unsqueeze(-1),  # 6
                (eff_target[:, 1] / 2.6).unsqueeze(-1),  # 7
                eff_arc.unsqueeze(-1),  # 8
                ((home_xy[:, 0] + 3.35) / 2.0).unsqueeze(-1),  # 9
                (home_xy[:, 1] / 2.0).unsqueeze(-1),  # 10
            ),
            dim=-1,
        )
        assert aux_targets.shape == (m, AUX_TARGET_DIM), aux_targets.shape

        info = {
            "should_hit": should_hit,
            "incoming": incoming,
            "is_serve": is_serve,
            "land_xy": land_xy,
            "t_land": t_land,
            "anchor_xy": anchor_xy,
            "anchor_t": anchor_t,
            "base_xy": base_xy,
            "tgt_xy": tgt_xy,
            "eff_target": eff_target,
        }
        return action_23, aux_targets, info


def build_privileged_critic_feats(
    base_env: Any,
    court_ids: torch.Tensor,
    sides: torch.Tensor,
    ball_pos_c: torch.Tensor,
    ball_vel_c: torch.Tensor,
    pelvis_pos_c: torch.Tensor,
    pelvis_yaw_c: torch.Tensor,
    self_root_z: torch.Tensor,
    self_grav_b: torch.Tensor,
    opp_pos_c: torch.Tensor,
    opp_grav_b: torch.Tensor,
    *,
    decision: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Build 24-D training-only privileged critic features for instant 20 ms credit assignment (NEVER exported)."""
    if decision is None:
        decision = solve_shuttle_decision_fast(ball_pos_c, ball_vel_c, dt=0.02, max_steps=125)
    land_xy = decision["land_xy"]
    t_land = decision["t_land"]
    should_hit = decision["should_hit"]
    is_serve = decision["is_serve"]
    incoming = decision["incoming"]

    # Instant credit-assignment signals for BOTH incoming and outgoing shots (20 ms post-contact!)
    pv_out = BS.preview_ball_trajectory_fast(ball_pos_c, ball_vel_c, dt=0.02, steps=125)
    out_net_fault = (
        pv_out["crossed_out"]
        & (pv_out["net_y_out"].abs() <= BS.DOUBLES_HALF_W)
        & (pv_out["net_z_out"] < BS.net_height_at_y(pv_out["net_y_out"]))
    )
    any_will_net = (decision["will_net_fault"] | out_net_fault).float()
    any_will_out = ((land_xy[:, 0].abs() > BS.COURT_HALF_LEN) | (land_xy[:, 1].abs() > BS.SINGLES_HALF_W)).float()
    opp_dist_to_land = ((land_xy - opp_pos_c[:, :2]).norm(dim=-1) / 5.0).clamp(0.0, 2.5)

    rel_land_h = world_to_heading(land_xy - pelvis_pos_c[:, :2], pelvis_yaw_c)
    dist_land = rel_land_h.norm(dim=-1)

    hc_self = base_env.hit_count[court_ids, sides].float()
    hc_opp = base_env.hit_count[court_ids, 1 - sides].float()
    next_is_me = (base_env.next_hitter[court_ids] == sides).float()
    last_is_me = (base_env.last_hitter[court_ids] == sides).float()
    init_is_me = (base_env.initial_hitter[court_ids] == sides).float()
    ep_prog = (base_env.episode_length_buf[court_ids].float() / max(float(base_env.max_episode_length), 1.0)).clamp(
        0.0, 1.0
    )

    opp_root_z = opp_pos_c[:, 2]
    self_tilt = torch.acos((-self_grav_b[:, 2]).clamp(-1.0, 1.0))
    opp_tilt = torch.acos((-opp_grav_b[:, 2]).clamp(-1.0, 1.0))
    self_low = ((self_root_z < 0.45) | (self_tilt > 1.25)).float()
    opp_low = ((opp_root_z < 0.45) | (opp_tilt > 1.25)).float()

    feats = torch.cat(
        (
            (land_xy / 6.7).clamp(-2.0, 2.0),  # 2
            (t_land.clamp(0.0, 2.5) / 2.5).unsqueeze(-1),  # 1
            should_hit.float().unsqueeze(-1),  # 1
            is_serve.float().unsqueeze(-1),  # 1
            incoming.float().unsqueeze(-1),  # 1
            (rel_land_h / 4.0).clamp(-2.0, 2.0),  # 2
            (dist_land / 5.0).clamp(0.0, 2.0).unsqueeze(-1),  # 1
            (hc_self / 6.0).clamp(0.0, 3.0).unsqueeze(-1),  # 1
            (hc_opp / 6.0).clamp(0.0, 3.0).unsqueeze(-1),  # 1
            next_is_me.unsqueeze(-1),  # 1
            last_is_me.unsqueeze(-1),  # 1
            init_is_me.unsqueeze(-1),  # 1
            ep_prog.unsqueeze(-1),  # 1
            ((self_root_z - READY_ROOT_Z) / 0.25).clamp(-3.0, 3.0).unsqueeze(-1),  # 1
            (self_tilt / 1.5).clamp(0.0, 2.0).unsqueeze(-1),  # 1
            self_low.unsqueeze(-1),  # 1
            ((opp_root_z - READY_ROOT_Z) / 0.25).clamp(-3.0, 3.0).unsqueeze(-1),  # 1
            (opp_tilt / 1.5).clamp(0.0, 2.0).unsqueeze(-1),  # 1
            opp_low.unsqueeze(-1),  # 1
            any_will_out.unsqueeze(-1),  # 1 (instant out-fault credit!)
            any_will_net.unsqueeze(-1),  # 1 (instant net-fault credit!)
            opp_dist_to_land.unsqueeze(-1),  # 1 (instant shot lethality / winner credit!)
        ),
        dim=-1,
    )
    assert feats.shape == (len(court_ids), PRIV_CRITIC_EXTRA_DIM), feats.shape
    return feats
