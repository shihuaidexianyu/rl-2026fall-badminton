"""Stage 2B upper-body hitting + 4D lower-body offset environment (strictly 1 ms x 20 ``eval-play`` physics).

Runs a frozen Stage 2A 12-DoF lower-body chassis policy inside the 50 Hz loop while training Stage 2B's
13-D action space (9 upper joints + 4D ``(dx, dy, dyaw, h)`` synergy offsets) with 3-Head Multi-Critic PPO
and Asymmetric Actor-Critic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.utils.string as string_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import convert_quat, matrix_from_quat, quat_from_euler_xyz
from isaacsim.core.simulation_manager import SimulationManager

from badmintonlab_game.assets.court import net_height_at_y
from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE
from badmintonlab_game.be2e import ball_feeder as BF
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims
from badmintonlab_game.be2e_v2.ballistic_solver import predict_multi_height_intercepts
from badmintonlab_game.be2e_v2.obs_2b import (
    INTERCEPT_HEIGHTS_2B,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2C_ACTION_DIM,
    UpperHistoryBuffer,
    build_stage2b_actor_obs,
    build_stage2b_critic_obs,
    decode_dual_residual,
    decode_leg_residual,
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
    DEFAULT_ROOT_Z,
    LEG_JOINT_INDICES,
    NUM_LEG_JOINTS,
    OFFICIAL_T1_JOINT_NAMES,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    V2_SERVE_SPAWN_X,
    V2_SERVE_SPAWN_Y,
    V2_SERVE_SPAWN_YAW,
    V2ActionContract,
)
from badmintonlab_game.be2e_v2.rewards_2a import RewardStatsTracker
from badmintonlab_game.be2e_v2.rewards_2b import (
    STAGE2B_GROUP_NAMES,
    STAGE2B_TERM_NAMES,
    Stage2BRewardWeights,
    compute_stage2b_rewards,
)
from badmintonlab_game.skill.contract import (
    SOLE_OFFSET,
    serve_height_fault,
    world_to_heading,
    wrap_to_pi,
    yaw_from_quat,
)
from badmintonlab_game.tasks.direct.t1_be2e.be2e_hit_env import _fused_shuttle_force_b

from .stage2a_env import DELAY_GROUPS, FEET
from .stage2b_cfg import (
    SUBTASK_2B_RALLY,
    SUBTASK_2B_RECEIVE,
    SUBTASK_2B_SERVE,
    T1Be2eV2Stage2BEnvCfg,
)


def _load_frozen_stage2a_actor(ckpt_path: str, device: torch.device) -> torch.nn.Module | None:
    if not ckpt_path:
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def _load_frozen_stage2b_actor(ckpt_path: str, device: torch.device) -> torch.nn.Module | None:
    if not ckpt_path:
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


class T1Be2eV2Stage2BEnv(DirectRLEnv):
    """Stage 2B 1 ms x 20 upper-body hitting & 4D lower-offset environment with frozen Stage 2A chassis."""

    cfg: T1Be2eV2Stage2BEnvCfg

    def __init__(self, cfg: T1Be2eV2Stage2BEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    def _setup_scene(self):
        self.robot: Articulation = self.scene["robot"]
        self.shuttle: RigidObject = self.scene["shuttle"]
        self.feet_contact: ContactSensor = self.scene["feet_contact"]
        self.fall_contact: ContactSensor = self.scene["fall_contact"]
        self.support_contact: ContactSensor = self.scene["support_contact"]
        self.racket_contact: ContactSensor = self.scene["racket_contact"]

    def _init_buffers(self):
        n, dev, robot = self.num_envs, self.device, self.robot
        self.joint_names = list(robot.joint_names)
        if tuple(self.joint_names) != OFFICIAL_T1_JOINT_NAMES:
            raise ValueError(f"Articulation joint order mismatch: {self.joint_names}")

        official_scale = torch.ones(len(self.joint_names), device=dev)
        ids, _, vals = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, self.joint_names)
        official_scale[ids] = torch.tensor(vals, device=dev)

        limits = robot.data.joint_pos_limits[0]
        self.contract = V2ActionContract(
            default_q=robot.data.default_joint_pos[0].clone(),
            official_scale=official_scale,
            hard_lower=limits[:, 0],
            hard_upper=limits[:, 1],
            target_overshoot_scale=self.cfg.action_target_overshoot_scale,
        ).to(dev)

        self.leg_idx = self.contract.leg_idx
        self.upper_idx = self.contract.upper_idx
        self.waist_id = robot.find_bodies("Waist")[0][0]
        self.racket_id = robot.find_bodies("racket_link")[0][0]
        self.sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
        self.foot_ids = robot.find_bodies(list(FEET), preserve_order=True)[0]
        self.feet_sensor_order = [self.feet_contact.body_names.index(name) for name in FEET]
        self.robot_weight = float(robot.root_physx_view.get_masses()[0].sum()) * abs(self.cfg.gravity_z)

        self.stage2a_actor = _load_frozen_stage2a_actor(self.cfg.stage2a_checkpoint, dev)
        self.stage2b_base_actor = _load_frozen_stage2b_actor(self.cfg.stage2b_base_checkpoint, dev)
        self.rew_weights = Stage2BRewardWeights()
        self.reward_stats = RewardStatsTracker(STAGE2B_TERM_NAMES, STAGE2B_GROUP_NAMES, dev)
        self.leg_history = LegHistoryBuffer(n, dev)
        self.upper_history = UpperHistoryBuffer(n, dev)

        # Action & target buffers (13-D Stage 2B obs history + optional Stage 2C dual/leg residual)
        self.upper_residual_scale = float(self.cfg.upper_residual_scale)
        self.offset_residual_scale = float(self.cfg.offset_residual_scale)
        self.leg_residual_scale = float(self.cfg.leg_residual_scale)
        self.use_dual_residual = self.stage2b_base_actor is not None
        self.use_leg_residual = self.use_dual_residual or (self.leg_residual_scale > 0.0)
        self.a_2b = torch.zeros((n, STAGE2B_ACTION_DIM), device=dev)
        self.prev_a_2b = torch.zeros((n, STAGE2B_ACTION_DIM), device=dev)
        self.delta_a_2b = torch.zeros((n, STAGE2B_ACTION_DIM), device=dev)
        self.prev_delta_a_2b = torch.zeros((n, STAGE2B_ACTION_DIM), device=dev)
        self.delta_a_leg = torch.zeros((n, NUM_LEG_JOINTS), device=dev)
        self.prev_delta_a_leg = torch.zeros((n, NUM_LEG_JOINTS), device=dev)
        self.a_leg = torch.zeros((n, len(LEG_JOINT_INDICES)), device=dev)
        self.q_target = self.contract.q_anchor.unsqueeze(0).expand(n, -1).clone()
        self._zero_shuttle_t = torch.zeros((n, 1, 3), device=dev)
        self._park_local = torch.tensor(self.cfg.shuttle_park_local, device=dev, dtype=torch.float32)
        self._serve_release_local = torch.tensor(BF.SERVE_RELEASE_LOCAL, device=dev, dtype=torch.float32)

        # Substep recorders (20 substeps + 1 final state = 21 samples)
        s_len = self.cfg.decimation + 1
        self._rec = {
            "ball_pos": torch.zeros((s_len, n, 3), device=dev),
            "root_pos": torch.zeros((s_len, n, 3), device=dev),
            "root_quat": torch.zeros((s_len, n, 4), device=dev),
            "racket_vel": torch.zeros((s_len, n, 3), device=dev),
            "center": torch.zeros((s_len, n, 3), device=dev),
            "racket_quat": torch.zeros((s_len, n, 4), device=dev),
        }
        self.fall_substep = torch.full((n,), self.cfg.decimation, dtype=torch.long, device=dev)
        self._sub_rb_dist = torch.full((s_len, n), 10.0, device=dev)

        # Task, shuttle, latch, and curriculum buffers
        self.clock = torch.zeros(n, device=dev)
        self.subtask = torch.zeros(n, dtype=torch.long, device=dev)
        self.subtask_weights = torch.tensor(self.cfg.task.subtask_weights, device=dev, dtype=torch.float32)
        self.cur_receive_dist = float(self.cfg.task.receive_dist_init)
        self.bridge_scale = float(self.cfg.task.bridge_init)
        self.ema_receive_hit = 0.0

        self.ball_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.serve_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self.serve_release_t = torch.full((n,), math.inf, device=dev)
        self.is_serve_shot = torch.zeros(n, dtype=torch.bool, device=dev)
        self.i_non_strike = torch.zeros(n, dtype=torch.bool, device=dev)
        self.g_ready = torch.zeros(n, device=dev)
        self.latched = torch.zeros(n, dtype=torch.bool, device=dev)

        # Tactical & 2A-chassis target buffers
        self.home_xy = torch.full((n, 2), 0.0, device=dev)
        self.home_xy[:, 0] = -3.6
        self.target_landing_court = torch.zeros((n, 2), device=dev)
        self.target_landing_court[:, 0] = 3.5
        self.shot_arc = torch.zeros(n, device=dev)
        self.target_xy_2a = self.home_xy.clone()
        self.target_yaw_2a = torch.zeros(n, device=dev)
        self.target_h_2a = torch.full((n,), READY_ROOT_Z, device=dev)

        # Multi-rally scheduling
        self.rally_shots_rem = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_feed_clock = torch.full((n,), math.inf, device=dev)
        self.ep_rally_hits = torch.zeros(n, device=dev)

        # Shot lifecycle, contact, and outcome buffers
        self.has_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_new = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_open = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.contact_step = torch.zeros(n, dtype=torch.long, device=dev)
        self.pred40_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_crossed_net = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_net_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed_in = torch.zeros(n, dtype=torch.bool, device=dev)
        self.missed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.miss_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.high_serve_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.prev_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_done_clock = torch.full((n,), math.inf, device=dev)

        # Symmetric FH/BH face-target tracking
        self.required_face = torch.zeros(n, dtype=torch.int8, device=dev)  # +1 FH, -1 BH, 0 free/serve
        self.shot_target_normal = torch.tensor([1.0, 0.0, 0.2], device=dev).expand(n, 3).clone()
        self.shot_target_normal /= self.shot_target_normal.norm(dim=-1, keepdim=True)
        self.contact_local_yz = torch.zeros((n, 2), device=dev)
        self.sweet_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_z_w = torch.zeros(n, device=dev)
        self.hit_x = torch.zeros(n, device=dev)
        self.shot_struck_face = torch.zeros(n, dtype=torch.int8, device=dev)
        self.shot_face_match = torch.ones(n, dtype=torch.bool, device=dev)
        self.shot_face_score = torch.zeros(n, device=dev)
        self.shot_face_mult = torch.ones(n, device=dev)
        self.best_approach_kern = torch.zeros(n, device=dev)
        self.min_rb_dist = torch.full((n,), 10.0, device=dev)
        self.min_chase_dist = torch.full((n,), 10.0, device=dev)
        self.shot_paid = torch.zeros(n, device=dev)

        # Cached RK4 predictions for current RL tick
        self.intercept_anchor_xy = self.home_xy.clone()
        self.intercept_t_imp = torch.full((n,), 2.5, device=dev)
        self.ball_land_xy_local = self.home_xy.clone()
        self.ball_t_land = torch.full((n,), 2.5, device=dev)
        self._intercepts_4h_feat = torch.zeros((n, len(INTERCEPT_HEIGHTS_2B) * 5), device=dev)

        # Diagnostics & episode accumulators
        self.delay_steps = torch.zeros((n, len(DELAY_GROUPS)), device=dev)
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.non_foot_support = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ep_shots_total = torch.zeros(n, device=dev)
        self.ep_contacts = torch.zeros(n, device=dev)
        self.ep_legal_hits = torch.zeros(n, device=dev)
        self.ep_sweet_hits = torch.zeros(n, device=dev)
        self.ep_net_clears = torch.zeros(n, device=dev)
        self.ep_land_ins = torch.zeros(n, device=dev)
        self.ep_land_err_sum = torch.zeros(n, device=dev)
        self.ep_land_err_cnt = torch.zeros(n, device=dev)
        self.ep_fh_hits = torch.zeros(n, device=dev)
        self.ep_bh_hits = torch.zeros(n, device=dev)
        self.ep_face_matches = torch.zeros(n, device=dev)
        self.ep_ready_upper_rms_sum = torch.zeros(n, device=dev)
        self.ep_ready_upper_rms_cnt = torch.zeros(n, device=dev)
        self.ep_leg_res_rms_sum = torch.zeros(n, device=dev)
        self.ep_leg_res_rms_cnt = torch.zeros(n, device=dev)
        self.ep_up_res_rms_sum = torch.zeros(n, device=dev)
        self.ep_up_res_rms_cnt = torch.zeros(n, device=dev)
        self._last_obs_cache: dict | None = None
        self._step_log: dict = {}

    # ================================================================== helpers
    def _pelvis_pos_local(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.waist_id] - self.scene.env_origins

    def _pelvis_yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.body_link_quat_w[:, self.waist_id])

    def _feet_force(self) -> torch.Tensor:
        return self.feet_contact.data.force_matrix_w.norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]

    def _refresh_ball_predictions(self) -> None:
        """Compute multi-height RK4 intercepts (0.75..1.65 m) and landing anchor for all active shuttles."""
        bp = self.shuttle.data.root_pos_w - self.scene.env_origins
        bv = self.shuttle.data.root_lin_vel_w
        active = self.ball_active & (~self.has_contact) & (~self.has_landed)

        # Only integrate active incoming/serve balls; inactive envs get clean zeros.
        if active.any():
            ids = active.nonzero(as_tuple=False).squeeze(-1)
            bp_a, bv_a = bp[ids], bv[ids]
            preds_4h = predict_multi_height_intercepts(bp_a, bv_a, heights=INTERCEPT_HEIGHTS_2B, dt=0.02, steps=125)
            base_pred = preds_4h[INTERCEPT_HEIGHTS_2B[0]]

            pelvis_l = self._pelvis_pos_local()[ids]
            pyaw = self._pelvis_yaw()[ids]
            feat_a = pack_multi_height_intercepts(preds_4h, pelvis_l, pyaw, heights=INTERCEPT_HEIGHTS_2B)
            self._intercepts_4h_feat.zero_()
            self._intercepts_4h_feat[ids] = feat_a

            self.ball_land_xy_local[ids] = base_pred["land_p"][:, :2]
            self.ball_t_land[ids] = base_pred["t_land"]

            # Preferred anchor for Stage 2A base target: 1.05 m -> 1.40 m -> 0.75 m -> landing xy
            anchor = base_pred["land_p"][:, :2].clone()
            t_imp = base_pred["t_land"].clone()
            for h in (0.75, 1.40, 1.05):
                p_h = preds_4h[h]
                v_h = p_h["reached_target"]
                anchor = torch.where(v_h.unsqueeze(-1), p_h["p_imp"][:, :2], anchor)
                t_imp = torch.where(v_h, p_h["t_imp"], t_imp)
            self.intercept_anchor_xy[ids] = anchor
            self.intercept_t_imp[ids] = t_imp

            # Zero inactive envs cleanly (keep serve_pending anchored at serve drop point, NOT home_xy!)
            inactive = ~active
            if inactive.any():
                pend = inactive & self.serve_pending
                non_pend = inactive & (~self.serve_pending)
                if non_pend.any():
                    self.intercept_anchor_xy[non_pend] = self.home_xy[non_pend]
                    self.intercept_t_imp[non_pend] = 2.5
                    self.ball_land_xy_local[non_pend] = self.home_xy[non_pend]
                    self.ball_t_land[non_pend] = 2.5
                if pend.any():
                    self.intercept_anchor_xy[pend] = self._serve_release_local[:2]
                    self.intercept_t_imp[pend] = 0.55
                    self.ball_land_xy_local[pend] = self._serve_release_local[:2]
                    self.ball_t_land[pend] = 0.72
        else:
            self._intercepts_4h_feat.zero_()
            pend = self.serve_pending
            non_pend = ~pend
            if non_pend.any():
                self.intercept_anchor_xy[non_pend] = self.home_xy[non_pend]
                self.intercept_t_imp[non_pend] = 2.5
                self.ball_land_xy_local[non_pend] = self.home_xy[non_pend]
                self.ball_t_land[non_pend] = 2.5
            if pend.any():
                self.intercept_anchor_xy[pend] = self._serve_release_local[:2]
                self.intercept_t_imp[pend] = 0.55
                self.ball_land_xy_local[pend] = self._serve_release_local[:2]
                self.ball_t_land[pend] = 0.72

    # ================================================================== DirectRLEnv hooks
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_a_2b.copy_(self.a_2b)
        if self.use_dual_residual:
            obs_cache = self._last_obs_cache if self._last_obs_cache is not None else self._compute_obs_idx(None)
            with torch.no_grad():
                a_2b_base = self.stage2b_base_actor(obs_cache["policy"])
            d_2b, d_leg = decode_dual_residual(
                actions,
                upper_scale=self.upper_residual_scale,
                offset_scale=self.offset_residual_scale,
                leg_scale=self.leg_residual_scale,
                non_strike_mask=self.i_non_strike,
            )
            self.prev_delta_a_2b.copy_(self.delta_a_2b)
            self.delta_a_2b.copy_(d_2b)
            self.prev_delta_a_leg.copy_(self.delta_a_leg)
            self.delta_a_leg.copy_(d_leg)
            self.a_2b.copy_(a_2b_base + d_2b)
        else:
            self.a_2b.copy_(actions[:, :STAGE2B_ACTION_DIM])
        a_upper = self.a_2b[:, :9]
        a_offset = self.a_2b[:, 9:13]

        tcfg = self.cfg.task
        delta_xy, delta_yaw, h_target = decode_stage2b_offset(
            a_offset,
            max_xy=tcfg.offset_max_xy,
            max_yaw=tcfg.offset_max_yaw,
            h_min=tcfg.offset_h_min,
            h_max=tcfg.offset_h_max,
            non_strike_mask=self.i_non_strike,
        )

        base_xy = torch.where(self.i_non_strike.unsqueeze(-1), self.home_xy, self.intercept_anchor_xy)
        tgt_xy = base_xy + delta_xy
        tgt_xy[:, 0] = tgt_xy[:, 0].clamp(-6.50, -0.50)
        tgt_xy[:, 1] = tgt_xy[:, 1].clamp(-2.55, 2.55)
        self.target_xy_2a.copy_(tgt_xy)
        self.target_yaw_2a.copy_(wrap_to_pi(delta_yaw))
        self.target_h_2a.copy_(h_target)

        # Run frozen Stage 2A lower-body policy using exact 160D Stage 2A actor observation.
        # Push pre-action (q_t, a_leg_{t-1}) AFTER building obs_2a and BEFORE overwriting self.a_leg
        # so Stage 2A's 3-frame leg history matches stage2a_env.py tick-for-tick (hist1 = t-20 ms).
        q_leg_pre = self.robot.data.joint_pos[:, self.leg_idx] - self.contract.q_ready[self.leg_idx]
        if self.stage2a_actor is not None:
            obs_2a = self._build_stage2a_obs()
            self.leg_history.push(q_leg_pre, self.a_leg)
            with torch.no_grad():
                a_leg_base = self.stage2a_actor(obs_2a)
        else:
            self.leg_history.push(q_leg_pre, self.a_leg)
            a_leg_base = torch.zeros_like(self.a_leg)

        if self.use_dual_residual:
            a_leg_total = a_leg_base + self.delta_a_leg
        elif self.use_leg_residual and actions.shape[1] >= STAGE2C_ACTION_DIM:
            self.prev_delta_a_leg.copy_(self.delta_a_leg)
            self.delta_a_leg.copy_(
                decode_leg_residual(
                    actions[:, STAGE2B_ACTION_DIM:STAGE2C_ACTION_DIM],
                    max_residual=self.leg_residual_scale,
                    non_strike_mask=self.i_non_strike,
                )
            )
            a_leg_total = a_leg_base + self.delta_a_leg
        else:
            a_leg_total = a_leg_base

        self.a_leg.copy_(a_leg_total)
        q_leg = self.contract.leg_action_to_target(self.a_leg)
        q_upper = self.contract.upper_action_to_target(a_upper)
        self.q_target.copy_(self.contract.compose_full_targets(q_leg, q_upper))

    def _build_stage2a_obs(self) -> torch.Tensor:
        data = self.robot.data
        origins = self.scene.env_origins
        pelvis_pos_w = data.body_link_pos_w[:, self.waist_id]
        pelvis_xy_local = pelvis_pos_w[:, :2] - origins[:, :2]
        pelvis_vel_w = data.body_com_lin_vel_w[:, self.waist_id]
        pelvis_yaw = yaw_from_quat(data.body_link_quat_w[:, self.waist_id])
        root_z_local = data.root_pos_w[:, 2] - origins[:, 2]
        q_rel = data.joint_pos - self.contract.q_ready
        foot_pos_w = data.body_link_pos_w[:, self.foot_ids]
        foot_vel_w = data.body_com_lin_vel_w[:, self.foot_ids]
        foot_z_local = foot_pos_w[..., 2] - origins[:, 2:3] - SOLE_OFFSET
        return build_stage2a_actor_obs(
            root_z_local=root_z_local,
            gravity_b=data.projected_gravity_b,
            pelvis_lin_vel_w=pelvis_vel_w,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=data.root_ang_vel_b,
            q_rel_ready=q_rel,
            qd=data.joint_vel,
            last_a_leg=self.a_leg,
            hist1_q_leg=self.leg_history.q[0],
            hist1_a_leg=self.leg_history.a[0],
            hist2_q_leg=self.leg_history.q[1],
            hist2_a_leg=self.leg_history.a[1],
            hist3_q_leg=self.leg_history.q[2],
            hist3_a_leg=self.leg_history.a[2],
            pelvis_pos_w=pelvis_pos_w,
            left_foot_pos_w=foot_pos_w[:, 0],
            right_foot_pos_w=foot_pos_w[:, 1],
            left_foot_z_local=foot_z_local[:, 0],
            right_foot_z_local=foot_z_local[:, 1],
            left_foot_vel_w=foot_vel_w[:, 0],
            right_foot_vel_w=foot_vel_w[:, 1],
            target_xy_local=self.target_xy_2a,
            pelvis_xy_local=pelvis_xy_local,
            target_pelvis_yaw=self.target_yaw_2a,
            target_h=self.target_h_2a,
            i_non_strike=self.i_non_strike.float(),
            g_ready=self.g_ready,
        )

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self.q_target)

    def _apply_shuttle_forces(self) -> None:
        force_b = _fused_shuttle_force_b(
            self.shuttle.data.root_lin_vel_w,
            self.shuttle.data.root_quat_w,
            self.ball_active,
            float(self.cfg.shuttle_drag_k),
            float(self.cfg.shuttle_mass * self.cfg.gravity_z),
        )
        self.shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b,
            torques=self._zero_shuttle_t,
            is_global=False,
        )

    def _record_substep(self, k: int) -> None:
        rec = self._rec
        rec["ball_pos"][k] = self.shuttle.data.root_pos_w
        if 0 < k < self.cfg.decimation:
            SimulationManager.get_physics_sim_view().update_articulations_kinematic()
            poses = self.robot.root_physx_view.get_link_transforms()
            rec["root_pos"][k] = poses[:, 0, :3]
            rec["root_quat"][k] = convert_quat(poses[:, 0, 3:7], to="wxyz")
            rec["racket_vel"][k] = self.robot.root_physx_view.get_link_velocities()[:, self.sweet_id, :3]
            rec["center"][k] = poses[:, self.sweet_id, :3]
            rec["racket_quat"][k] = convert_quat(poses[:, self.racket_id, 3:7], to="wxyz")
        else:
            data = self.robot.data
            rec["root_pos"][k] = data.root_pos_w
            rec["root_quat"][k] = data.root_quat_w
            rec["racket_vel"][k] = data.body_com_lin_vel_w[:, self.sweet_id]
            rec["center"][k] = data.body_link_pos_w[:, self.sweet_id]
            rec["racket_quat"][k] = data.body_link_quat_w[:, self.racket_id]

    def _locate_fall_substep(self) -> None:
        d = self.cfg.decimation
        force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(2, 3))
        touching = force > self.cfg.termination.contact_force
        earliest_h = torch.where(touching, torch.arange(d, device=self.device).expand_as(touching), -1).amax(dim=1)
        self.fall_substep.copy_(torch.where(earliest_h >= 0, d - 1 - earliest_h, torch.full_like(earliest_h, d)))

    def _latch_ball_events(self) -> None:
        d = self.cfg.decimation
        dev = self.device
        arange_n = torch.arange(self.num_envs, device=dev)

        self.prev_fault.copy_(self.fault)
        force = self.racket_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(-1, -2))
        touching = force > self.cfg.hit_contact_threshold
        h_idx = torch.arange(d, device=dev).expand_as(touching)
        earliest_h = torch.where(touching, h_idx, -1).amax(dim=1)
        substep = (d - 1 - earliest_h).clamp(0, d - 1)

        steps = torch.arange(d, device=dev).unsqueeze(-1)
        pos = self._rec["ball_pos"] - self.scene.env_origins.unsqueeze(0)
        old, nxt = pos[:-1], pos[1:]
        valid = steps < self.fall_substep.unsqueeze(0)
        ground = valid & (nxt[..., 2] <= BS.LANDING_Z)
        first_ground = torch.where(ground, steps, d).amin(dim=0)
        active_touch = touching.flip(1).T & valid & (steps <= first_ground) & (self.ball_active & ~self.has_landed)
        new = active_touch.any(dim=0) & (~self.has_contact)
        self.contact_new.copy_(new)

        # Substep racket-to-shuttle distance for precise approach bridge
        sub_d = (self._rec["ball_pos"] - self._rec["center"]).norm(dim=-1)
        self._sub_rb_dist.copy_(sub_d)

        prior_touch = torch.cat((self.contact_open.unsqueeze(0), active_touch[:-1]), dim=0)
        self.contact_count += (active_touch & ~prior_touch).sum(dim=0)
        self.contact_open.copy_(active_touch[-1])
        self.double_hit_fault |= self.contact_count >= 2

        if new.any():
            ids = new.nonzero(as_tuple=False).squeeze(-1)
            k = substep[ids] + 1
            centre = self._rec["center"][k, ids]
            rot = matrix_from_quat(self._rec["racket_quat"][k, ids])
            normal = rot[:, :, 0]
            axis_y = rot[:, :, 1]
            axis_z = rot[:, :, 2]
            ball_p = self._rec["ball_pos"][k, ids]
            offset = ball_p - centre
            on_face = offset - (offset * normal).sum(-1, keepdim=True) * normal
            loc_y = (on_face * axis_y).sum(-1)
            loc_z = (on_face * axis_z).sum(-1)
            self.contact_local_yz[ids] = torch.stack((loc_y, loc_z), dim=-1)

            w = self.rew_weights
            self.sweet_hit[ids] = (loc_y / 0.05).square() + (loc_z / 0.07).square() <= 1.0
            self.contact_z_w[ids] = ball_p[:, 2] - self.scene.env_origins[ids, 2]
            self.hit_x[ids] = ball_p[:, 0] - self.scene.env_origins[ids, 0]

            pre = k - 1
            pre_normal = matrix_from_quat(self._rec["racket_quat"][pre, ids])[:, :, 0]
            struck = RW.struck_racket_face(self._rec["ball_pos"][pre, ids] - self._rec["center"][pre, ids], pre_normal)
            req = self.required_face[ids]
            req_effective = torch.where(req != 0, req, struck)
            match, _, score, mult = RW.contact_face_terms(
                struck,
                req_effective,
                self.is_serve_shot[ids],
                pre_normal,
                self.shot_target_normal[ids],
                normal_sigma=w.normal_sigma,
                normal_sigma_wide=w.normal_sigma_wide,
                wrong_face_scale=w.wrong_face_reward_scale,
            )
            self.shot_struck_face[ids] = struck
            self.shot_face_match[ids] = match
            self.shot_face_score[ids] = score
            self.shot_face_mult[ids] = mult
            self.contact_step[ids] = self.episode_length_buf[ids] + 1
            self.has_contact[ids] = True
            self.high_serve_fault[ids] = serve_height_fault(self.contact_z_w[ids], self.is_serve_shot[ids])
            self.ep_contacts[ids] += 1.0
            self.ep_fh_hits[ids] += ((struck == RW.FOREHAND) & (~self.is_serve_shot[ids])).float()
            self.ep_bh_hits[ids] += ((struck == RW.BACKHAND) & (~self.is_serve_shot[ids])).float()
            self.ep_face_matches[ids] += match.float()

        # 1 ms substep net crossing & landing adjudication
        court = self.cfg.court
        after_contact = self.has_contact & ~self.has_landed & ~self.has_crossed_net & ~self.has_net_fault
        outgoing = valid & (steps <= first_ground) & (~new | (steps >= substep)) & after_contact
        cross = outgoing & (old[..., 0] < court.net_x) & (nxt[..., 0] >= court.net_x)
        dx = (nxt[..., 0] - old[..., 0]).clamp_min(1e-9)
        frac = ((court.net_x - old[..., 0]) / dx).clamp(0.0, 1.0)
        y_c = old[..., 1] + frac * (nxt[..., 1] - old[..., 1])
        z_c = old[..., 2] + frac * (nxt[..., 2] - old[..., 2])
        in_net_w = y_c.abs() <= court.doubles_half_width
        h_net = net_height_at_y(y_c, court)
        over = cross & in_net_w & (z_c >= h_net)
        into_net = cross & in_net_w & (z_c < h_net)
        first_over = torch.where(over, steps, d).amin(dim=0)
        first_into = torch.where(into_net, steps, d).amin(dim=0)
        self.has_crossed_net |= first_over < first_into
        self.has_net_fault |= first_into < first_over

        first = (first_ground < d) & (~self.has_landed) & self.ball_active
        self.miss_event.zero_()
        if first.any():
            k_g = first_ground.clamp(max=d - 1)
            xy = nxt[k_g, arange_n, :2]
            inside = (
                (xy[:, 0] > court.net_x)
                & (xy[:, 0] <= court.half_length)
                & (xy[:, 1].abs() <= court.singles_half_width)
            )
            self.has_landed_in |= first & inside & self.has_crossed_net
            self.has_landed |= first
            miss_now = first & (~self.has_contact) & (xy[:, 0] <= court.net_x)
            self.miss_event.copy_(miss_now)
            self.missed |= miss_now

        self.fault |= (
            self.high_serve_fault
            | self.double_hit_fault
            | self.has_net_fault
            | (self.has_contact & self.has_landed & ~self.has_crossed_net)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg.termination
        data = self.robot.data
        root_z = data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fall_force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        support_force = self.support_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        self.fallen.copy_((root_z < cfg.min_root_height) | (tilt > cfg.max_tilt_rad) | (fall_force > cfg.contact_force))
        self.non_foot_support.copy_(support_force > cfg.contact_force)

        single_done = (
            (self.subtask != SUBTASK_2B_RALLY)
            & torch.isfinite(self.shot_done_clock)
            & (self.clock >= self.shot_done_clock)
        )
        rally_done = (
            (self.subtask == SUBTASK_2B_RALLY)
            & (self.rally_shots_rem <= 0)
            & torch.isfinite(self.shot_done_clock)
            & (self.clock >= self.shot_done_clock)
        )
        time_out = (self.episode_length_buf >= self.max_episode_length) | single_done | rally_done
        return self.fallen.clone(), time_out & (~self.fallen)

    def _get_rewards(self) -> torch.Tensor:
        return self.reward_buf

    # ================================================================== step override
    def step(self, action: torch.Tensor):
        self._pre_physics_step(action.to(self.device))

        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for k in range(self.cfg.decimation):
            self._record_substep(k)
            self._apply_shuttle_forces()
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self._record_substep(self.cfg.decimation)
        self._locate_fall_substep()
        self._latch_ball_events()

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.clock += self.step_dt

        # Anneal approach/out_progress exploration bridge smoothly
        if self.cfg.task.bridge_anneal_steps > 0:
            frac = min(1.0, float(self.common_step_counter) / float(self.cfg.task.bridge_anneal_steps))
            b_init = float(self.cfg.task.bridge_init)
            self.bridge_scale = b_init - frac * (b_init - float(self.cfg.task.bridge_min))

        terminated, time_outs = self._get_dones()
        self.reset_terminated.copy_(terminated)
        self.reset_time_outs.copy_(time_outs)
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        self._update_task_state()
        obs = self._compute_obs_idx(None)
        total_rew, reward_groups = self._compute_and_track_rewards()
        self.reward_buf = total_rew

        self.extras = {
            "reward_groups": reward_groups,
            "subtask_id": self.subtask.clone(),
            "fallen": self.fallen.clone(),
        }
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            if time_outs.any():
                self.extras["terminal_obs"] = {key: val.clone() for key, val in obs.items()}
            self._reset_idx(reset_ids)
            sub_obs = self._compute_obs_idx(reset_ids)
            obs["policy"][reset_ids] = sub_obs["policy"]
            obs["critic"][reset_ids] = sub_obs["critic"]

        if self.common_step_counter % 24 == 0:
            self._step_log.update(self.reward_stats.flush())
        if self._step_log:
            self.extras["log"] = self._step_log
            self._step_log = {}

        # Push post-step upper proprioception + actions to 3-frame ring buffer (leg_history pushed in _pre_physics_step)
        q_upper_rel = self.robot.data.joint_pos[:, self.upper_idx] - self.contract.q_ready[self.upper_idx]
        self.upper_history.push(q_upper_rel, self.a_2b)

        self._last_obs_cache = obs
        self.obs_buf = obs
        return obs, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    # ================================================================== task lifecycle & latch
    def _update_task_state(self) -> None:
        tcfg = self.cfg.task
        # 1. Release pending serve drops after serve_release_delay_s
        release = self.serve_pending & (self.clock >= self.serve_release_t - 1e-6)
        if release.any():
            r_ids = release.nonzero(as_tuple=False).squeeze(-1)
            self._launch_shuttle(r_ids, self._serve_release_local.unsqueeze(0).expand(len(r_ids), 3), torch.zeros((len(r_ids), 3), device=self.device))
            self.serve_pending[r_ids] = False
            self.serve_release_t[r_ids] = math.inf

        # 2. Refresh RK4 multi-height intercept predictions for active incoming shots
        self._refresh_ball_predictions()

        # 3. End-phase command latch (t_imp <= 0.28 s)
        entering_latch = (
            self.ball_active
            & (~self.has_contact)
            & (~self.has_landed)
            & (~self.i_non_strike)
            & (self.intercept_t_imp <= tcfg.latch_time_s)
        )
        self.latched |= entering_latch

        # 4. Transition to post-hit / post-miss recovery (i_non_strike = True -> triggers g_ready)
        shot_finished = (self.has_contact | self.has_landed | self.missed) & (~self.i_non_strike)
        if shot_finished.any():
            f_ids = shot_finished.nonzero(as_tuple=False).squeeze(-1)
            self.i_non_strike[f_ids] = True
            self.latched[f_ids] = False
            is_rally = self.subtask[f_ids] == SUBTASK_2B_RALLY
            more_rally = is_rally & (self.rally_shots_rem[f_ids] > 0) & (~self.fault[f_ids]) & (~self.missed[f_ids])
            if more_rally.any():
                m_ids = f_ids[more_rally]
                lo_r, hi_r = tcfg.rally_recover_s
                self.next_feed_clock[m_ids] = self.clock[m_ids] + lo_r + torch.rand(len(m_ids), device=self.device) * (hi_r - lo_r)
            done_now = ~more_rally
            if done_now.any():
                d_ids = f_ids[done_now]
                # Compact anti-suicide + double-hit + ready-retraction window for single shots
                self.shot_done_clock[d_ids] = self.clock[d_ids] + tcfg.single_post_hit_s

        # 4b. Park shuttle after 40 ms RK4 settlement + 160 ms double-hit window (saves outgoing flight physics)
        park_due = (
            self.ball_active
            & self.has_contact
            & self.pred40_done
            & ((self.episode_length_buf - self.contact_step).float() * self.step_dt >= tcfg.post_contact_park_s)
        )
        if park_due.any():
            self._park_shuttle(park_due.nonzero(as_tuple=False).squeeze(-1))

        # 5. Launch follow-up multi-rally feed after recovery interval
        due_rally = (self.subtask == SUBTASK_2B_RALLY) & (self.clock >= self.next_feed_clock - 1e-6) & (~self.fallen)
        if due_rally.any():
            q_ids = due_rally.nonzero(as_tuple=False).squeeze(-1)
            self.next_feed_clock[q_ids] = math.inf
            self.rally_shots_rem[q_ids] -= 1
            self._start_receive_shot(q_ids)

        # 6. Update speed-gated g_ready funnel (matches Stage 2A)
        pelvis_xy = self._pelvis_pos_local()[:, :2]
        pelvis_yaw = self._pelvis_yaw()
        speed = self.robot.data.body_com_lin_vel_w[:, self.waist_id, :2].norm(dim=-1)
        pos_err = (self.home_xy - pelvis_xy).norm(dim=-1)
        yaw_err = wrap_to_pi(0.0 - pelvis_yaw).abs()
        self.g_ready.copy_(compute_ready_gate(self.i_non_strike.float(), pos_err, yaw_err, speed=speed))

    # ================================================================== rewards
    def _compute_and_track_rewards(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.rew_weights
        tcfg = self.cfg.task
        data = self.robot.data
        n, dev = self.num_envs, self.device

        # Approach score over 1 ms substeps (mirror-symmetric FH/BH)
        in_win = (
            self.ball_active
            & (~self.has_contact)
            & (~self.has_landed)
            & (~self.i_non_strike)
            & (self.intercept_t_imp <= tcfg.approach_window_s)
        )
        step_min_d = self._sub_rb_dist.amin(dim=0)
        self.min_rb_dist.copy_(torch.where(in_win, torch.minimum(self.min_rb_dist, step_min_d), self.min_rb_dist))

        sub_axis_x = RW.quat_axis_x(self._rec["racket_quat"])
        req_active = (self.required_face != 0) & (~self.is_serve_shot)
        free_score = RW.racket_target_step(
            self._sub_rb_dist,
            sub_axis_x,
            self.required_face,
            self.shot_target_normal,
            sigma=w.approach_sigma,
            sigma_wide=w.approach_sigma_wide,
            normal_sigma=w.normal_sigma,
            normal_sigma_wide=w.normal_sigma_wide,
        )
        correct_score, wrong_score = RW.racket_face_approach_step(
            self._sub_rb_dist,
            sub_axis_x,
            self.required_face,
            self.shot_target_normal,
            sigma=w.approach_sigma,
            sigma_wide=w.approach_sigma_wide,
            normal_sigma=w.normal_sigma,
            normal_sigma_wide=w.normal_sigma_wide,
        )
        approach_step_score = torch.where(req_active, correct_score, free_score)

        # 40 ms post-contact RK4 settlement (2 RL ticks after contact)
        due_40 = (
            self.has_contact
            & (~self.pred40_done)
            & (~self.fault)
            & (~self.fallen)
            & (self.episode_length_buf >= self.contact_step + 2)
        )
        pred_land_p = torch.zeros((n, 3), device=dev)
        pred_net_y = torch.zeros(n, device=dev)
        pred_net_z = torch.zeros(n, device=dev)
        pred_crossed = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_net_clear = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_land_in = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_t_land = torch.zeros(n, device=dev)
        bv = self.shuttle.data.root_lin_vel_w
        if due_40.any():
            ids = due_40.nonzero(as_tuple=False).squeeze(-1)
            bp_local = self.shuttle.data.root_pos_w[ids] - self.scene.env_origins[ids]
            pv = BS.preview_ball_trajectory_fast(bp_local, bv[ids])
            pred_land_p[ids] = pv["land_p"]
            pred_net_y[ids] = pv["net_y_out"]
            pred_net_z[ids] = pv["net_z_out"]
            pred_crossed[ids] = pv["crossed_out"]
            pred_net_clear[ids] = pv["net_clear"]
            pred_land_in[ids] = pv["land_in_opp"]
            pred_t_land[ids] = pv["t_land"]
            self.pred40_done[ids] = True

            # Track diagnostics
            self.ep_legal_hits[ids] += 1.0
            self.ep_sweet_hits[ids] += self.sweet_hit[ids].float()
            self.ep_net_clears[ids] += pv["net_clear"].float()
            self.ep_land_ins[ids] += pv["land_in_opp"].float()
            err_m = (pv["land_p"][:, :2] - self.target_landing_court[ids]).norm(dim=-1)
            ok_land = pv["net_clear"]
            self.ep_land_err_sum[ids] += torch.where(ok_land, err_m, torch.zeros_like(err_m))
            self.ep_land_err_cnt[ids] += ok_land.float()
            self.ep_rally_hits[ids] += (self.subtask[ids] == SUBTASK_2B_RALLY).float()

        legal_contact_new = self.contact_new & (~self.fault) & (~self.fallen)
        fault_new = self.fault & (~self.prev_fault)

        pelvis_xy = self._pelvis_pos_local()[:, :2]
        chase_dist = (self.intercept_anchor_xy - pelvis_xy).norm(dim=-1)
        chase_active = self.ball_active & (~self.has_contact) & (~self.has_landed) & (~self.i_non_strike)

        q_upper = data.joint_pos[:, self.upper_idx]
        qd_upper = data.joint_vel[:, self.upper_idx]
        q_upper_ready = self.contract.q_ready[self.upper_idx]
        hard_exc_upper = self.contract.hard_limit_excess(
            q_upper, joint_indices=self.upper_idx, margin_frac=w.hard_limit_margin_frac
        )
        hard_exc_leg = (
            self.contract.hard_limit_excess(
                data.joint_pos[:, self.leg_idx], joint_indices=self.leg_idx, margin_frac=w.hard_limit_margin_frac
            )
            if self.use_leg_residual
            else None
        )

        if self.use_dual_residual:
            res_cur = torch.cat((self.delta_a_2b, self.delta_a_leg), dim=-1)
            res_prev = torch.cat((self.prev_delta_a_2b, self.prev_delta_a_leg), dim=-1)
        elif self.use_leg_residual:
            res_cur = self.delta_a_leg
            res_prev = self.prev_delta_a_leg
        else:
            res_cur = None
            res_prev = None

        total_rew, reward_groups, terms, new_best_app, new_min_chase, newly_paid = compute_stage2b_rewards(
            w=w,
            dt=self.step_dt,
            approach_step_score=approach_step_score,
            wrong_face_score=wrong_score,
            required_stroke_active=req_active,
            in_approach_window=in_win,
            best_approach_kern=self.best_approach_kern,
            legal_contact_new=legal_contact_new,
            sweet_hit=self.sweet_hit,
            contact_local_yz=self.contact_local_yz,
            contact_face_score=self.shot_face_score,
            contact_face_mult=self.shot_face_mult,
            contact_face_match=self.shot_face_match,
            is_serve=self.is_serve_shot,
            contact_z_w=self.contact_z_w,
            due_40=due_40,
            hit_x=self.hit_x,
            pred_land_p=pred_land_p,
            pred_net_y_out=pred_net_y,
            pred_net_z_out=pred_net_z,
            pred_crossed_out=pred_crossed,
            pred_net_clear=pred_net_clear,
            pred_land_in_opp=pred_land_in,
            pred_t_land=pred_t_land,
            ball_vel_out_x=bv[:, 0],
            ball_vel_out_z=bv[:, 2],
            target_landing_court=self.target_landing_court,
            shot_arc=self.shot_arc,
            chase_dist=chase_dist,
            min_chase_dist=self.min_chase_dist,
            chase_active=chase_active,
            miss_event=self.miss_event,
            fault_new=fault_new,
            high_serve_fault_new=self.contact_new & self.high_serve_fault,
            fallen=self.fallen,
            shot_paid=self.shot_paid,
            g_ready=self.g_ready,
            q_upper_actual=q_upper,
            q_upper_ready=q_upper_ready,
            qd_upper=qd_upper,
            a_2b=self.a_2b,
            prev_a_2b=self.prev_a_2b,
            hard_limit_excess_upper=hard_exc_upper,
            bridge_scale=self.bridge_scale,
            delta_a_leg=res_cur,
            prev_delta_a_leg=res_prev,
            hard_limit_excess_leg=hard_exc_leg,
        )
        self.best_approach_kern.copy_(new_best_app)
        self.min_chase_dist.copy_(new_min_chase)
        self.shot_paid += newly_paid
        self.reward_stats.record(terms, reward_groups)

        ready_mask = (self.g_ready > 0.70) & (~self.fallen)
        if ready_mask.any():
            u_rms = (q_upper - q_upper_ready).square().mean(dim=-1).sqrt()
            self.ep_ready_upper_rms_sum += torch.where(ready_mask, u_rms, torch.zeros_like(u_rms))
            self.ep_ready_upper_rms_cnt += ready_mask.float()
        if self.use_leg_residual:
            strike_mask = (~self.i_non_strike) & (~self.fallen)
            if strike_mask.any():
                lr_rms = self.delta_a_leg.square().mean(dim=-1).sqrt()
                self.ep_leg_res_rms_sum += torch.where(strike_mask, lr_rms, torch.zeros_like(lr_rms))
                self.ep_leg_res_rms_cnt += strike_mask.float()
                if self.use_dual_residual:
                    ur_rms = self.delta_a_2b.square().mean(dim=-1).sqrt()
                    self.ep_up_res_rms_sum += torch.where(strike_mask, ur_rms, torch.zeros_like(ur_rms))
                    self.ep_up_res_rms_cnt += strike_mask.float()

        return total_rew, reward_groups

    # ================================================================== observations
    def _get_observations(self) -> dict[str, torch.Tensor]:
        if self._last_obs_cache is not None:
            return self._last_obs_cache
        self._last_obs_cache = self._compute_obs_idx(None)
        return self._last_obs_cache

    def _compute_obs_idx(self, env_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
        data = self.robot.data
        idx = slice(None) if env_ids is None else env_ids
        origins = self.scene.env_origins[idx]
        pelvis_pos_local = data.body_link_pos_w[idx, self.waist_id] - origins
        pelvis_vel_w = data.body_com_lin_vel_w[idx, self.waist_id]
        pelvis_yaw = yaw_from_quat(data.body_link_quat_w[idx, self.waist_id])
        root_z_local = data.root_pos_w[idx, 2] - origins[:, 2]
        q_rel = data.joint_pos[idx] - self.contract.q_ready

        racket_pos_local = data.body_link_pos_w[idx, self.sweet_id] - origins
        racket_vel_w = data.body_com_lin_vel_w[idx, self.sweet_id]
        racket_face_x_w = RW.quat_axis_x(data.body_link_quat_w[idx, self.racket_id])

        ball_pos_local = self.shuttle.data.root_pos_w[idx] - origins
        ball_vel_w = self.shuttle.data.root_lin_vel_w[idx]

        actor_obs = build_stage2b_actor_obs(
            root_z_local=root_z_local,
            gravity_b=data.projected_gravity_b[idx],
            pelvis_lin_vel_w=pelvis_vel_w,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=data.root_ang_vel_b[idx],
            q_rel_ready=q_rel,
            qd=data.joint_vel[idx],
            last_a_2b=self.a_2b[idx],
            hist1_q_upper=self.upper_history.q[0, idx],
            hist1_a_2b=self.upper_history.a[0, idx],
            hist2_q_upper=self.upper_history.q[1, idx],
            hist2_a_2b=self.upper_history.a[1, idx],
            hist3_q_upper=self.upper_history.q[2, idx],
            hist3_a_2b=self.upper_history.a[2, idx],
            pelvis_pos_local=pelvis_pos_local,
            racket_pos_local=racket_pos_local,
            racket_vel_w=racket_vel_w,
            racket_face_x_w=racket_face_x_w,
            ball_pos_local=ball_pos_local,
            ball_vel_w=ball_vel_w,
            ball_active=self.ball_active[idx],
            intercepts_4h=self._intercepts_4h_feat[idx],
            ball_land_xy_local=self.ball_land_xy_local[idx],
            ball_t_land=self.ball_t_land[idx],
            target_landing_court=self.target_landing_court[idx],
            shot_arc=self.shot_arc[idx],
            home_xy_local=self.home_xy[idx],
            is_serve=self.is_serve_shot[idx],
            i_non_strike=self.i_non_strike[idx],
            g_ready=self.g_ready[idx],
            latched=self.latched[idx],
            has_contact=self.has_contact[idx],
            required_face=self.required_face[idx],
        )

        feet_force = self.feet_contact.data.force_matrix_w[idx].norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]
        foot_contact = (feet_force > 5.0).float()
        max_delay_steps = max(int(round(self.cfg.delay_s[1] / self.physics_dt)), 1)
        racket_to_ball_p = world_to_heading(ball_pos_local - racket_pos_local, pelvis_yaw)
        target_normal_p = world_to_heading(self.shot_target_normal[idx], pelvis_yaw)
        sub_oh = torch.nn.functional.one_hot(self.subtask[idx], num_classes=3).float()

        critic_obs = build_stage2b_critic_obs(
            actor_obs=actor_obs,
            foot_contact=foot_contact,
            foot_force_bw=feet_force / self.robot_weight,
            actuator_delays_norm=self.delay_steps[idx] / float(max_delay_steps),
            racket_to_ball_p=racket_to_ball_p,
            min_rb_dist=self.min_rb_dist[idx],
            target_normal_p=target_normal_p,
            ball_speed=ball_vel_w.norm(dim=-1),
            subtask_onehot=sub_oh,
        )
        return {"policy": actor_obs, "critic": critic_obs}

    # ================================================================== resets & ball launch
    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return

        if self.common_step_counter > 0:
            self._log_episodes(ids)

        super()._reset_idx(ids)
        self._reset_robot_and_task(ids)

    def _clear_shot(self, ids: torch.Tensor) -> None:
        for buf in (
            self.is_serve_shot,
            self.has_contact,
            self.contact_new,
            self.contact_open,
            self.pred40_done,
            self.has_crossed_net,
            self.has_net_fault,
            self.has_landed,
            self.has_landed_in,
            self.missed,
            self.miss_event,
            self.high_serve_fault,
            self.double_hit_fault,
            self.fault,
            self.prev_fault,
            self.sweet_hit,
            self.latched,
            self.i_non_strike,
            self.serve_pending,
        ):
            buf[ids] = False
        self.contact_count[ids] = 0
        self.contact_step[ids] = 0
        self.shot_face_match[ids] = True
        self.shot_face_score[ids] = 0.0
        self.shot_face_mult[ids] = 1.0
        self.shot_struck_face[ids] = 0
        self.best_approach_kern[ids] = 0.0
        self.min_rb_dist[ids] = 10.0
        self.min_chase_dist[ids] = 10.0
        self.shot_paid[ids] = 0.0
        self.shot_done_clock[ids] = math.inf
        self.serve_release_t[ids] = math.inf

    def _park_shuttle(self, ids: torch.Tensor) -> None:
        k = len(ids)
        pos_w = self.scene.env_origins[ids] + self._park_local.unsqueeze(0)
        pose = torch.zeros((k, 7), device=self.device)
        pose[:, :3] = pos_w
        pose[:, 3] = 1.0
        vel = torch.zeros((k, 6), device=self.device)
        self.shuttle.write_root_pose_to_sim(pose, ids)
        self.shuttle.write_root_velocity_to_sim(vel, ids)
        self.ball_active[ids] = False

    def _launch_shuttle(self, ids: torch.Tensor, pos_local: torch.Tensor, vel_w: torch.Tensor) -> None:
        k = len(ids)
        pose = torch.zeros((k, 7), device=self.device)
        pose[:, :3] = self.scene.env_origins[ids] + pos_local
        pose[:, 3] = 1.0
        vel = torch.zeros((k, 6), device=self.device)
        vel[:, :3] = vel_w
        self.shuttle.write_root_pose_to_sim(pose, ids)
        self.shuttle.write_root_velocity_to_sim(vel, ids)
        self.ball_active[ids] = True

    def _plan_target_normal(
        self, ids: torch.Tensor, hit_pos_local: torch.Tensor, v_in: torch.Tensor, net_z_target: torch.Tensor
    ) -> None:
        v_out = BF.ideal_return_velocity(hit_pos_local, self.target_landing_court[ids], net_z_target=net_z_target)
        self.shot_target_normal[ids] = RW.target_face_normal(v_in, v_out)

    def _start_serve_shot(self, ids: torch.Tensor) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        self._clear_shot(ids)
        self.is_serve_shot[ids] = True
        self.required_face[ids] = RW.FOREHAND
        self.ep_shots_total[ids] += 1.0

        tgt, arc = BF.sample_target_command(k, dev, tcfg.target_x_range, tcfg.target_y_abs_max, tcfg.arc_range)
        self.target_landing_court[ids] = tgt
        self.shot_arc[ids] = arc

        # Park shuttle at serve drop point until serve_release_delay_s
        pose = torch.zeros((k, 7), device=dev)
        pose[:, :3] = self.scene.env_origins[ids] + self._serve_release_local.unsqueeze(0)
        pose[:, 3] = 1.0
        self.shuttle.write_root_pose_to_sim(pose, ids)
        self.shuttle.write_root_velocity_to_sim(torch.zeros((k, 6), device=dev), ids)
        self.ball_active[ids] = False
        self.serve_pending[ids] = True
        self.serve_release_t[ids] = self.clock[ids] + tcfg.serve_release_delay_s

        # Expected serve contact around (-2.55, 0.0, 0.98), falling ~ -4.5 m/s
        hit_est = self._serve_release_local.unsqueeze(0).expand(k, 3).clone()
        hit_est[:, 2] = 0.98
        v_in = torch.zeros((k, 3), device=dev)
        v_in[:, 2] = -4.5
        net_z = RW.arc_net_height(arc, tempo=True)
        self._plan_target_normal(ids, hit_est, v_in, net_z)
        self.intercept_anchor_xy[ids] = hit_est[:, :2]
        self.min_chase_dist[ids] = (hit_est[:, :2] - self._pelvis_pos_local()[ids, :2]).norm(dim=-1)

    def _start_receive_shot(self, ids: torch.Tensor) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        self._clear_shot(ids)
        self.ep_shots_total[ids] += 1.0

        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        pelvis_yaw = self._pelvis_yaw()[ids]
        # 50/50 strict left/right balanced sampling prevents single-modality FH/BH collapse
        side = torch.where(torch.rand(k, device=dev) < 0.5, torch.ones(k, device=dev), -torch.ones(k, device=dev))
        d_lo = torch.full((k,), tcfg.receive_dist_min, device=dev)
        d_hi = torch.full((k,), self.cur_receive_dist, device=dev)
        feed = BF.sample_incoming_feed(
            pelvis_xy,
            dist_range=(tcfg.receive_dist_min, self.cur_receive_dist),
            flight_time_range=tcfg.receive_flight_s,
            hit_height_range=tcfg.receive_hit_height,
            target_bounds=tcfg.receive_target_bounds,
            max_req_move_speed=tcfg.receive_max_req_speed,
            min_time_margin=tcfg.receive_min_time_margin,
            dist_min_per_env=d_lo,
            dist_max_per_env=d_hi,
            high_intercept_prob=tcfg.high_intercept_prob,
            high_intercept_height=tcfg.high_intercept_height,
            lateral_heading=pelvis_yaw,
            lateral_side=side,
        )
        self._launch_shuttle(ids, feed["start"], feed["velocity"])

        tgt, arc = BF.sample_target_command(k, dev, tcfg.target_x_range, tcfg.target_y_abs_max, tcfg.arc_range)
        self.target_landing_court[ids] = tgt
        self.shot_arc[ids] = arc

        # Required face: side < 0 (robot's right, -Y) -> FOREHAND (+1); side > 0 (robot's left, +Y) -> BACKHAND (-1)
        req_face = torch.where(side < 0.0, RW.FOREHAND, RW.BACKHAND).to(torch.int8)
        self.required_face[ids] = req_face

        # Compute incoming velocity near hit target for symmetric target face normal
        v_in_est = (feed["target"] - feed["start"]) / feed["flight_time"].clamp_min(0.25).unsqueeze(-1)
        v_in_est[:, 2] = (v_in_est[:, 2] - 3.5).clamp(-12.0, -0.5)
        net_z = RW.arc_net_height(arc, tempo=True)
        self._plan_target_normal(ids, feed["target"], v_in_est, net_z)
        self.intercept_anchor_xy[ids] = feed["target"][:, :2]
        self.min_chase_dist[ids] = (feed["target"][:, :2] - pelvis_xy).norm(dim=-1)

    def _reset_robot_and_task(self, ids: torch.Tensor) -> None:
        k, dev = len(ids), self.device
        tcfg = self.cfg.task

        # Sample subtasks
        sub = torch.multinomial(self.subtask_weights, k, replacement=True)
        self.subtask[ids] = sub
        is_serve = sub == SUBTASK_2B_SERVE

        # Sample spawn poses: serve uses calibrated right-hand forehand golden zone; receive/rally uses half-court bounds
        sx = (
            V2_SERVE_SPAWN_X[0]
            + torch.rand(k, device=dev) * (V2_SERVE_SPAWN_X[1] - V2_SERVE_SPAWN_X[0])
            + (torch.rand(k, device=dev) * 2.0 - 1.0) * tcfg.serve_jitter_xy
        ).clamp(-6.4, -0.8)
        sy = (
            V2_SERVE_SPAWN_Y[0]
            + torch.rand(k, device=dev) * (V2_SERVE_SPAWN_Y[1] - V2_SERVE_SPAWN_Y[0])
            + (torch.rand(k, device=dev) * 2.0 - 1.0) * tcfg.serve_jitter_xy
        ).clamp(-2.35, 2.35)
        s_xy = torch.stack((sx, sy), dim=-1)
        s_yaw = (
            V2_SERVE_SPAWN_YAW[0]
            + torch.rand(k, device=dev) * (V2_SERVE_SPAWN_YAW[1] - V2_SERVE_SPAWN_YAW[0])
            + (torch.rand(k, device=dev) * 2.0 - 1.0) * tcfg.serve_jitter_yaw
        )
        x_lo, x_hi, y_lo, y_hi = tcfg.receive_spawn_bounds
        r_xy = torch.stack(
            (x_lo + torch.rand(k, device=dev) * (x_hi - x_lo), y_lo + torch.rand(k, device=dev) * (y_hi - y_lo)),
            dim=-1,
        )
        r_yaw = (torch.rand(k, device=dev) * 2.0 - 1.0) * tcfg.receive_yaw_jitter
        xy = torch.where(is_serve.unsqueeze(-1), s_xy, r_xy)
        yaw = torch.where(is_serve, s_yaw, r_yaw)

        # 90% athletic ready stance, 10% official default_q fallback
        use_def = torch.rand(k, device=dev) < tcfg.default_q_spawn_prob
        root_z = torch.where(use_def, torch.full((k,), DEFAULT_ROOT_Z, device=dev), torch.full((k,), READY_ROOT_Z, device=dev))
        pitch = torch.where(use_def, torch.zeros(k, device=dev), torch.full((k,), READY_PITCH_RAD, device=dev))

        root_state = self.robot.data.default_root_state[ids].clone()
        root_state[:, :2] = self.scene.env_origins[ids, :2] + xy
        root_state[:, 2] = self.scene.env_origins[ids, 2] + root_z
        root_state[:, 3:7] = quat_from_euler_xyz(torch.zeros(k, device=dev), pitch, yaw)
        root_state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(root_state, ids)

        q_ready = self.contract.q_ready.unsqueeze(0).expand(k, -1)
        q_def = self.contract.default_q.unsqueeze(0).expand(k, -1)
        q0 = torch.where(use_def.unsqueeze(-1), q_def, q_ready)
        self.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, ids)
        self.q_target[ids] = self.contract.q_anchor.unsqueeze(0).expand(k, -1)
        self.robot.set_joint_position_target(self.q_target[ids], env_ids=ids)

        for gi, gname in enumerate(DELAY_GROUPS):
            act = self.robot.actuators.get(gname)
            if act is not None and hasattr(act, "positions_delay_buffer"):
                self.delay_steps[ids, gi] = act.positions_delay_buffer.time_lags[ids].float()

        # Reset histories & episode counters
        self.clock[ids] = 0.0
        self.a_2b[ids] = 0.0
        self.prev_a_2b[ids] = 0.0
        self.delta_a_2b[ids] = 0.0
        self.prev_delta_a_2b[ids] = 0.0
        self.delta_a_leg[ids] = 0.0
        self.prev_delta_a_leg[ids] = 0.0
        self.a_leg[ids] = 0.0
        self.fallen[ids] = False
        self.non_foot_support[ids] = False
        self.next_feed_clock[ids] = math.inf
        self.ep_rally_hits[ids] = 0.0
        self.ep_shots_total[ids] = 0.0
        self.ep_contacts[ids] = 0.0
        self.ep_legal_hits[ids] = 0.0
        self.ep_sweet_hits[ids] = 0.0
        self.ep_net_clears[ids] = 0.0
        self.ep_land_ins[ids] = 0.0
        self.ep_land_err_sum[ids] = 0.0
        self.ep_land_err_cnt[ids] = 0.0
        self.ep_fh_hits[ids] = 0.0
        self.ep_bh_hits[ids] = 0.0
        self.ep_face_matches[ids] = 0.0
        self.ep_ready_upper_rms_sum[ids] = 0.0
        self.ep_ready_upper_rms_cnt[ids] = 0.0
        self.ep_leg_res_rms_sum[ids] = 0.0
        self.ep_leg_res_rms_cnt[ids] = 0.0
        self.ep_up_res_rms_sum[ids] = 0.0
        self.ep_up_res_rms_cnt[ids] = 0.0

        self.leg_history.reset(ids, q0[:, self.leg_idx] - self.contract.q_ready[self.leg_idx])
        self.upper_history.reset(ids, q0[:, self.upper_idx] - self.contract.q_ready[self.upper_idx])

        # Home recovery target
        hx_lo, hx_hi = tcfg.home_defense_x
        self.home_xy[ids, 0] = hx_lo + torch.rand(k, device=dev) * (hx_hi - hx_lo)
        self.home_xy[ids, 1] = (torch.rand(k, device=dev) * 2.0 - 1.0) * tcfg.home_defense_y

        # Launch opening shot per subtask
        if is_serve.any():
            self._start_serve_shot(ids[is_serve])
        non_serve = ~is_serve
        if non_serve.any():
            ns_ids = ids[non_serve]
            r_lo, r_hi = tcfg.rally_max_shots
            is_rally = self.subtask[ns_ids] == SUBTASK_2B_RALLY
            rem = torch.randint(r_lo - 1, r_hi, (len(ns_ids),), device=dev)
            self.rally_shots_rem[ns_ids] = torch.where(is_rally, rem, torch.zeros_like(rem))
            self._start_receive_shot(ns_ids)

        self._refresh_ball_predictions()
        self.g_ready[ids] = 0.0

    # ================================================================== logging & curriculum
    def _log_episodes(self, ids: torch.Tensor) -> None:
        shots = self.ep_shots_total[ids].clamp_min(1.0)
        log = self._step_log
        log["Task/fall_rate"] = self.fallen[ids].float().mean()
        log["Hit/contact_rate"] = (self.ep_contacts[ids] / shots).mean()
        log["Hit/legal_hit_rate"] = (self.ep_legal_hits[ids] / shots).mean()
        log["Hit/sweet_rate"] = (self.ep_sweet_hits[ids] / self.ep_legal_hits[ids].clamp_min(1.0)).mean()
        log["Hit/net_clear_rate"] = (self.ep_net_clears[ids] / shots).mean()
        log["Hit/land_in_rate"] = (self.ep_land_ins[ids] / shots).mean()
        if (self.ep_land_err_cnt[ids] > 0).any():
            m = self.ep_land_err_cnt[ids] > 0
            log["Hit/land_err_m"] = (self.ep_land_err_sum[ids][m] / self.ep_land_err_cnt[ids][m]).mean()
        if (self.ep_contacts[ids] > 0).any():
            mc = self.ep_contacts[ids] > 0
            log["Hit/face_match_rate"] = (self.ep_face_matches[ids][mc] / self.ep_contacts[ids][mc]).mean()
            tot_fb = (self.ep_fh_hits[ids][mc] + self.ep_bh_hits[ids][mc]).clamp_min(1.0)
            log["Hit/fh_share"] = (self.ep_fh_hits[ids][mc] / tot_fb).mean()

        sub = self.subtask[ids]
        is_srv = sub == SUBTASK_2B_SERVE
        if is_srv.any():
            s_ids = ids[is_srv]
            srv_legal = (self.ep_land_ins[s_ids] > 0) & (~self.high_serve_fault[s_ids]) & (~self.double_hit_fault[s_ids])
            log["Serve/contact_rate"] = (self.ep_contacts[s_ids] > 0).float().mean()
            log["Serve/net_clear_rate"] = (self.ep_net_clears[s_ids] > 0).float().mean()
            log["Serve/legal_rate"] = srv_legal.float().mean()
            log["Serve/high_fault_rate"] = self.high_serve_fault[s_ids].float().mean()
            log["Serve/double_hit_rate"] = self.double_hit_fault[s_ids].float().mean()

        is_rec = sub == SUBTASK_2B_RECEIVE
        if is_rec.any():
            r_ids = ids[is_rec]
            rec_clear = (self.ep_net_clears[r_ids] / self.ep_shots_total[r_ids].clamp_min(1.0)).mean().item()
            self.ema_receive_hit = 0.90 * self.ema_receive_hit + 0.10 * rec_clear if self.ema_receive_hit > 0 else rec_clear
            tcfg = self.cfg.task
            if self.ema_receive_hit >= tcfg.receive_curriculum_up_rate and self.cur_receive_dist < tcfg.receive_dist_max:
                self.cur_receive_dist = min(tcfg.receive_dist_max, self.cur_receive_dist + tcfg.receive_dist_step)
                self.ema_receive_hit = 0.55
            elif self.ema_receive_hit <= tcfg.receive_curriculum_down_rate and self.cur_receive_dist > tcfg.receive_dist_init:
                self.cur_receive_dist = max(tcfg.receive_dist_init, self.cur_receive_dist - 0.5 * tcfg.receive_dist_step)
                self.ema_receive_hit = 0.55

        is_ral = sub == SUBTASK_2B_RALLY
        if is_ral.any():
            log["Rally/avg_hits"] = self.ep_rally_hits[ids[is_ral]].mean()

        if (self.ep_ready_upper_rms_cnt[ids] > 0).any():
            mr = self.ep_ready_upper_rms_cnt[ids] > 0
            log["Task/ready_upper_rms"] = (self.ep_ready_upper_rms_sum[ids][mr] / self.ep_ready_upper_rms_cnt[ids][mr]).mean()
        if self.use_leg_residual and (self.ep_leg_res_rms_cnt[ids] > 0).any():
            ml = self.ep_leg_res_rms_cnt[ids] > 0
            log["Task/leg_res_rms"] = (self.ep_leg_res_rms_sum[ids][ml] / self.ep_leg_res_rms_cnt[ids][ml]).mean()
        if self.use_dual_residual and (self.ep_up_res_rms_cnt[ids] > 0).any():
            mu = self.ep_up_res_rms_cnt[ids] > 0
            log["Task/up_res_rms"] = (self.ep_up_res_rms_sum[ids][mu] / self.ep_up_res_rms_cnt[ids][mu]).mean()

        log["Curriculum/receive_dist_m"] = torch.tensor(self.cur_receive_dist, device=self.device)
        log["Curriculum/bridge_scale"] = torch.tensor(self.bridge_scale, device=self.device)
