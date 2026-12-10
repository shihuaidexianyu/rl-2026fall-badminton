"""Production Stage 2B-Pro & Stage 2C-Pro Whole-Body Striking Environment for ``V2-Pro`` L1.

Upgrades ``T1Be2eV2Stage2BEnv`` (strictly 1 ms x 20 ``eval-play`` physics) with:
  1. **Continuous ``0.35-2.00 m`` Optimal Intercept & 5-Frame Local Trajectory Strip**:
     Replaces legacy 4-height ``(0.75, 1.05, 1.40, 1.65)`` block (20-D) with a continuous 5-frame
     SE(2)-invariant trajectory strip ``(35-D)`` + optimal point summary ``(5-D)`` -> ``205-D`` Actor /
     ``225-D`` Critic observations, consumed by the 1D-Conv Dual-Stream ``V2ProStage2BFlatActor``.
  2. **Widened 4D Lower-Body Offset + Height-Linked Lunge**:
     Expands ``(dx, dy, dyaw)`` bounds from ``±0.65 m / ±72°`` to ``±0.90 m / ±95°`` (cures chest-jam
     & backhand reach ceiling) and automatically links base pelvis height ``target_h_base ∈ [0.54, 0.70] m``
     to continuous contact height ``z*`` (tight low net rescues automatically cue deep athletic lunges!).
  3. **0.35 s Final-Phase Latch + Expanded Tight-Net / Overhead-Smash / Multi-Rally Curriculum**:
     Widens training hit heights to ``[0.38, 1.88] m``, raises chained multi-rally share to ``35%``
     (2-4 full-court shots with active center recovery), and keeps Head-1 stability attractors active
     during Stage 2C-Pro whole-body joint unfreeze.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from isaaclab.utils.math import quat_from_euler_xyz

from badmintonlab_game.be2e import ball_feeder as BF
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e_v2.obs_2b import (
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_SLICES,
    STAGE2C_ACTION_DIM,
    decode_dual_residual,
    decode_leg_residual,
)
from badmintonlab_game.be2e_v2.obs_v2 import build_stage2a_actor_obs
from badmintonlab_game.be2e_v2.ready_anchor import DEFAULT_ROOT_Z, READY_PITCH_RAD, READY_ROOT_Z
from badmintonlab_game.be2e_v2.rewards_2a import RewardStatsTracker
from badmintonlab_game.be2e_v2.rewards_2b import STAGE2B_GROUP_NAMES
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_cfg import (
    SUBTASK_2B_RALLY,
    SUBTASK_2B_SERVE,
    T1Be2eV2Stage2BEnvCfg,
)
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_env import T1Be2eV2Stage2BEnv

from .continuous_intercept import (
    TRAJ_STRIP_DIM,
    compute_height_linked_pelvis_z,
    evaluate_continuous_intercept,
)
from .universal_feeder import (
    UniversalFeederCfg,
    make_stretch_feeder_cfg,
    sample_universal_badminton_feed,
    sample_universal_serve,
)
from .networks import (
    STAGE2B_PRO_ACTOR_DIM,
    STAGE2B_PRO_BODY_DIM,
    STAGE2B_PRO_CRITIC_DIM,
    STAGE2B_PRO_OPT_DIM,
    STAGE2C_JOINT_OBS_DIM,
    V2PRO_OFFSET_H_MAX,
    V2PRO_OFFSET_H_MIN,
    V2PRO_OFFSET_MAX_XY,
    V2PRO_OFFSET_MAX_YAW,
    V2ProStage2BFlatActor,
    V2ProWholeBodyJointActor,
    decode_v2pro_offset,
)
from .rewards_2b_minimal import (
    MINIMAL_2B_TERM_NAMES,
    Stage2BMinimalRewardWeights,
    compute_stage2b_minimal_rewards,
)
from .rewards_2b_pro import Stage2BProRewardWeights, compute_stage2b_pro_additions

_LEGACY_4H_SLICE: slice = STAGE2B_ACTOR_SLICES["intercepts_4h"]


def make_stage2b_pro_env_cfg(
    *,
    stage2a_checkpoint: str,
    num_envs: int = 16384,
    reward_mode: str = "minimal",
    stage2b_base_checkpoint: str = "",
    leg_residual_scale: float = 0.0,
    upper_residual_scale: float = 0.0,
    offset_residual_scale: float = 0.0,
    feeder_cruise_speed: float = 1.75,
    feeder_react_s: float = 0.32,
    joint_whole_body: bool = False,
    stretch_profile: bool = False,
    v_reach_l0: float | None = None,
) -> T1Be2eV2Stage2BEnvCfg:
    """Create production strictly-1ms Stage 2B-Pro / 2C-Pro env config."""
    cfg = T1Be2eV2Stage2BEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.stage2a_checkpoint = str(stage2a_checkpoint)
    cfg.stage2b_base_checkpoint = str(stage2b_base_checkpoint)
    cfg.leg_residual_scale = float(leg_residual_scale)
    cfg.upper_residual_scale = float(upper_residual_scale)
    cfg.offset_residual_scale = float(offset_residual_scale)
    cfg.joint_whole_body = bool(joint_whole_body)
    cfg.stretch_profile = bool(stretch_profile)

    use_2c = bool(joint_whole_body) or bool(stage2b_base_checkpoint) or (leg_residual_scale > 0.0)
    cfg.action_space = STAGE2C_ACTION_DIM if use_2c else STAGE2B_ACTION_DIM
    cfg.observation_space = STAGE2C_JOINT_OBS_DIM if joint_whole_body else STAGE2B_PRO_ACTOR_DIM
    cfg.state_space = STAGE2B_PRO_CRITIC_DIM
    if reward_mode == "minimal":
        # Unified 4-Pillar + Real-Data Erf + Local 1ms Verified M4-PureLaplace reward for BOTH Stage 2B & 2C!
        cfg.rewards = Stage2BMinimalRewardWeights()
    else:
        cfg.rewards = Stage2BProRewardWeights()

    # Richer badminton shot distribution: 20% serve, 45% single receive, 35% chained 2-4 shot multi-rally!
    # In Whole-Body Joint Stage 2C / Match-Stretch mode: 50% chained 2-4 shot opposite-quadrant rallies!
    feeder_cfg = (
        make_stretch_feeder_cfg(
            cruise_avg_speed_mps=float(feeder_cruise_speed),
            react_swing_s=float(feeder_react_s),
        )
        if stretch_profile
        else UniversalFeederCfg(
            cruise_avg_speed_mps=float(feeder_cruise_speed),
            react_swing_s=float(feeder_react_s),
        )
    )
    cfg.feeder_cruise_speed = float(feeder_cruise_speed)
    cfg.feeder_react_s = float(feeder_react_s)
    cfg.v_reach_l0 = float(v_reach_l0) if v_reach_l0 is not None else float(feeder_cruise_speed)
    if joint_whole_body or stretch_profile:
        cfg.task.subtask_weights = (0.15, 0.35, 0.50)
        cfg.task.rally_recover_s = (0.85, 1.35)
    else:
        cfg.task.subtask_weights = (0.22, 0.43, 0.35) if not use_2c else (0.18, 0.37, 0.45)
    cfg.task.receive_spawn_bounds = feeder_cfg.spawn_bounds
    cfg.task.receive_target_bounds = feeder_cfg.court_bounds
    cfg.task.receive_dist_init = 5.80 if use_2c else 1.20
    cfg.task.receive_dist_min = 0.0
    cfg.task.receive_dist_max = 5.80
    cfg.task.receive_dist_step = 0.40
    cfg.task.receive_hit_height = (0.38, 1.92)
    cfg.task.high_intercept_prob = 0.22
    cfg.task.high_intercept_height = (1.50, 1.92)
    cfg.task.latch_time_s = 0.35
    cfg.task.offset_max_xy = V2PRO_OFFSET_MAX_XY
    cfg.task.offset_max_yaw = V2PRO_OFFSET_MAX_YAW
    cfg.task.offset_h_min = V2PRO_OFFSET_H_MIN
    cfg.task.offset_h_max = V2PRO_OFFSET_H_MAX
    cfg.task.rally_max_shots = (2, 4)

    # Zero-accuracy-loss sensor trim: feet_contact & support_contact never read 20-substep history in Stage 2B-Pro
    # (racket_contact & fall_contact keep full 20-substep 1ms history!).
    if reward_mode == "minimal":
        cfg.scene.feet_contact.history_length = 1
        cfg.scene.support_contact.history_length = 1

    if num_envs >= 32768:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**24)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**25)
    elif num_envs >= 16384:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    return cfg


class T1V2ProStage2BEnv(T1Be2eV2Stage2BEnv):
    """Stage 2B-Pro / 2C-Pro 1 ms hitting environment with continuous 0.35-2.00m intercept & height-linked lunge."""

    def _init_buffers(self):
        # Prevent base T1Be2eV2Stage2BEnv from trying to load legacy frozen actors when using V2-Pro 205-D or Joint 2C!
        self.joint_whole_body = bool(getattr(self.cfg, "joint_whole_body", False))
        self.stretch_profile = bool(getattr(self.cfg, "stretch_profile", False))
        saved_2b_base = str(getattr(self.cfg, "stage2b_base_checkpoint", "") or "")
        saved_2a_ckpt = str(getattr(self.cfg, "stage2a_checkpoint", "") or "")
        if saved_2b_base:
            self.cfg.stage2b_base_checkpoint = ""
        if self.joint_whole_body:
            # Trainable V2ProWholeBodyJointActor owns Stage 2A + Stage 2B end-to-end; avoid duplicate frozen 2A!
            self.cfg.stage2a_checkpoint = ""
        super()._init_buffers()
        self.cfg.stage2b_base_checkpoint = saved_2b_base
        self.cfg.stage2a_checkpoint = saved_2a_ckpt
        n, dev = self.num_envs, self.device
        self._minimal_rewards = isinstance(self.cfg.rewards, Stage2BMinimalRewardWeights)
        cruise_mps = float(getattr(self.cfg, "feeder_cruise_speed", 1.75))
        react_s = float(getattr(self.cfg, "feeder_react_s", 0.32))
        self.feeder_cfg = (
            make_stretch_feeder_cfg(cruise_avg_speed_mps=cruise_mps, react_swing_s=react_s)
            if self.stretch_profile
            else UniversalFeederCfg(cruise_avg_speed_mps=cruise_mps, react_swing_s=react_s)
        )
        self.v_reach_l0 = float(getattr(self.cfg, "v_reach_l0", cruise_mps))
        self.t_react_l0 = 0.08
        self.prev_a_leg = torch.zeros_like(self.a_leg)
        if self._minimal_rewards:
            self.reward_stats = RewardStatsTracker(MINIMAL_2B_TERM_NAMES, STAGE2B_GROUP_NAMES, dev)
        self._traj_strip_35 = torch.zeros((n, TRAJ_STRIP_DIM), device=dev)
        self._opt_feat_5 = torch.zeros((n, STAGE2B_PRO_OPT_DIM), device=dev)
        self._target_h_base = torch.full((n,), READY_ROOT_Z, device=dev)
        self._z_star = torch.full((n,), 1.05, device=dev)
        self._slack_star = torch.zeros(n, device=dev)
        self._min_home_dist = torch.full((n,), 10.0, device=dev)
        self._is_letgo_shot = torch.zeros(n, dtype=torch.bool, device=dev)
        self._letgo_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._prev_pred40_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self._shot_legal_in = torch.zeros(n, dtype=torch.bool, device=dev)
        self._shot_fault_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._recover_paid = torch.zeros(n, device=dev)
        self._serve_release_pos = self._serve_release_local.unsqueeze(0).expand(n, 3).clone()
        self._serve_release_vel = torch.zeros((n, 3), device=dev)
        self.ep_letgo_total = torch.zeros(n, device=dev)
        self.ep_letgo_clean = torch.zeros(n, device=dev)
        self.ep_letgo_touch = torch.zeros(n, device=dev)
        # Load dual-stream Stage 2B base actor ONLY in legacy frozen dual-residual mode (NOT joint whole-body!)
        if saved_2b_base and not self.joint_whole_body:
            ckpt = torch.load(saved_2b_base, map_location=dev, weights_only=False)
            sd = ckpt["model_state_dict"]
            base_2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM).to(dev)
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            base_2b.load_state_dict(actor_sd, strict=True)
            base_2b.eval()
            for p in base_2b.parameters():
                p.requires_grad_(False)
            self.stage2b_base_actor = base_2b
            self.use_dual_residual = True
            self.use_leg_residual = True

    def _clear_shot(self, ids: torch.Tensor) -> None:
        super()._clear_shot(ids)
        self._min_home_dist[ids] = 10.0
        self._is_letgo_shot[ids] = False
        self._letgo_paid[ids] = False
        self._prev_pred40_done[ids] = False
        self._shot_legal_in[ids] = False
        self._shot_fault_paid[ids] = False
        self._recover_paid[ids] = 0.0

    def _update_task_state(self) -> None:
        # Release any delayed universal serves using per-env (drop_pos, drop_vel) BEFORE base super() sees serve_pending!
        release_u = self.serve_pending & (self.clock >= self.serve_release_t - 1e-6)
        if release_u.any():
            r_ids = release_u.nonzero(as_tuple=False).squeeze(-1)
            self._launch_shuttle(r_ids, self._serve_release_pos[r_ids], self._serve_release_vel[r_ids])
            self.serve_pending[r_ids] = False
            self.serve_release_t[r_ids] = math.inf
        super()._update_task_state()
        # Handle OOB let-go shot completion cleanly: since _start_receive_shot sets i_non_strike=True on
        # frame 0 of let-go drills, base stage2b_env's `shot_finished` (~i_non_strike) never fires for them.
        # Properly advance multi-rally or schedule shot_done_clock so let-go episodes never farm 500 empty steps!
        letgo_done = (
            self._is_letgo_shot
            & (self.has_landed | self.has_contact)
            & torch.isinf(self.shot_done_clock)
            & torch.isinf(self.next_feed_clock)
        )
        if letgo_done.any():
            tcfg = self.cfg.task
            lg_ids = letgo_done.nonzero(as_tuple=False).squeeze(-1)
            clean_lg = ~self.has_contact[lg_ids]
            more_rally = (self.subtask[lg_ids] == SUBTASK_2B_RALLY) & (self.rally_shots_rem[lg_ids] > 0) & clean_lg
            if more_rally.any():
                m_ids = lg_ids[more_rally]
                lo_r, hi_r = tcfg.rally_recover_s
                self.next_feed_clock[m_ids] = self.clock[m_ids] + lo_r + torch.rand(len(m_ids), device=self.device) * (hi_r - lo_r)
            end_lg = ~more_rally
            if end_lg.any():
                e_ids = lg_ids[end_lg]
                self.shot_done_clock[e_ids] = self.clock[e_ids] + tcfg.single_post_hit_s

    def _record_substep(self, k: int) -> None:
        """Zero-accuracy-loss fast 1 ms substep recorder (drops unused root_pos/root_quat/racket_vel & get_link_velocities)."""
        rec = self._rec
        rec["ball_pos"][k] = self.shuttle.data.root_pos_w
        if 0 < k < self.cfg.decimation:
            poses = self.robot.root_physx_view.get_link_transforms()
            rec["center"][k] = poses[:, self.sweet_id, :3]
            q_xyzw = poses[:, self.racket_id, 3:7]
            rec["racket_quat"][k, :, 0] = q_xyzw[:, 3]
            rec["racket_quat"][k, :, 1:] = q_xyzw[:, :3]
        else:
            data = self.robot.data
            rec["center"][k] = data.body_link_pos_w[:, self.sweet_id]
            rec["racket_quat"][k] = data.body_link_quat_w[:, self.racket_id]

    def _start_serve_shot(self, ids: torch.Tensor) -> None:
        """Envelope-calibrated universal serve: covers official eval-play + full service-box + toss-drift."""
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        self._clear_shot(ids)
        self.is_serve_shot[ids] = True
        self.required_face[ids] = 0  # Free FH/BH legal serve (strict <1.15m height enforced by rule)
        self.ep_shots_total[ids] += 1.0

        tgt, arc = BF.sample_target_command(k, dev, tcfg.target_x_range, tcfg.target_y_abs_max, tcfg.arc_range)
        self.target_landing_court[ids] = tgt
        self.shot_arc[ids] = arc

        srv = sample_universal_serve(k, dev, cur_receive_dist=self.cur_receive_dist, cfg=self.feeder_cfg)
        self._serve_release_pos[ids] = srv["drop_pos"]
        self._serve_release_vel[ids] = srv["drop_vel"]

        # Place robot at envelope-calibrated serve pose (covering eval-play default_q & robust offsets!)
        use_def = srv["use_default_q"]
        root_z = torch.where(use_def, torch.full((k,), DEFAULT_ROOT_Z, device=dev), torch.full((k,), READY_ROOT_Z, device=dev))
        base_pitch = torch.where(use_def, torch.zeros(k, device=dev), torch.full((k,), READY_PITCH_RAD, device=dev))
        rs = self.robot.data.root_state_w[ids].clone()
        rs[:, 0] = srv["robot_xy"][:, 0] + self.scene.env_origins[ids, 0]
        rs[:, 1] = srv["robot_xy"][:, 1] + self.scene.env_origins[ids, 1]
        rs[:, 2] = root_z + self.scene.env_origins[ids, 2]
        rs[:, 3:7] = quat_from_euler_xyz(
            srv["robot_rp"][:, 0],
            base_pitch + srv["robot_rp"][:, 1],
            srv["robot_yaw"],
        )
        rs[:, 7:9] = srv["robot_vel_xy"]
        rs[:, 9:] = 0.0
        self.robot.write_root_state_to_sim(rs, ids)

        # Joint pose: 70% default_q * U(0.95, 1.05) on eval-play regime (matching eval-play exact!), 50% on robust!
        q_ready_b = self.contract.q_ready.unsqueeze(0).expand(k, -1)
        q_def_b = self.contract.default_q.unsqueeze(0).expand(k, -1) * (
            0.95 + 0.10 * torch.rand((k, self.contract.default_q.numel()), device=dev)
        )
        q_init = torch.where(use_def.unsqueeze(-1), q_def_b, q_ready_b).clone()
        q_init[:, self.contract.head_idx] = 0.0
        self.robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), None, ids)
        self.scene.write_data_to_sim()
        if self.sim.physics_sim_view is not None and self.sim.is_playing():
            self.sim.physics_sim_view.update_articulations_kinematic()
        q_rel = q_init - self.contract.q_ready.unsqueeze(0)
        self.leg_history.reset(ids, q_rel[:, self.leg_idx])
        self.upper_history.reset(ids, q_rel[:, self.upper_idx])

        # Immediate drop when release_delay_s <= 1e-4 (exact eval-play t=0!), else brief pending park
        imm = srv["release_delay_s"] <= 1e-4
        if imm.any():
            i_ids = ids[imm]
            self._launch_shuttle(i_ids, srv["drop_pos"][imm], srv["drop_vel"][imm])
            self.serve_pending[i_ids] = False
            self.serve_release_t[i_ids] = math.inf
        pend = ~imm
        if pend.any():
            p_ids = ids[pend]
            pose = torch.zeros((int(pend.sum().item()), 7), device=dev)
            pose[:, :3] = self.scene.env_origins[p_ids] + srv["drop_pos"][pend]
            pose[:, 3] = 1.0
            self.shuttle.write_root_pose_to_sim(pose, p_ids)
            self.shuttle.write_root_velocity_to_sim(torch.zeros((int(pend.sum().item()), 6), device=dev), p_ids)
            self.ball_active[p_ids] = False
            self.serve_pending[p_ids] = True
            self.serve_release_t[p_ids] = self.clock[p_ids] + srv["release_delay_s"][pend]

        v_in = srv["drop_vel"].clone()
        v_in[:, 2] = (v_in[:, 2] - 4.5).clamp(-8.0, -2.5)
        net_z = RW.arc_net_height(arc, tempo=True)
        self._plan_target_normal(ids, srv["hit_est"], v_in, net_z)
        self.intercept_anchor_xy[ids] = srv["hit_est"][:, :2]
        self.min_chase_dist[ids] = (srv["hit_est"][:, :2] - srv["robot_xy"]).norm(dim=-1)

    def _start_receive_shot(self, ids: torch.Tensor) -> None:
        """Universal anti-OOD 3D ball feeder covering all 7 badminton shot archetypes + full-court 3D launches."""
        k, dev = len(ids), self.device
        tcfg = self.cfg.task
        opp_q = (self.ep_shots_total[ids] > 0.5) if self.stretch_profile else None
        self._clear_shot(ids)
        self.ep_shots_total[ids] += 1.0

        pelvis_xy = self._pelvis_pos_local()[ids, :2]
        pelvis_yaw = self._pelvis_yaw()[ids]
        pelvis_vel_xy = self.robot.data.body_com_lin_vel_w[ids, self.waist_id, :2]
        feed = sample_universal_badminton_feed(
            pelvis_xy,
            pelvis_yaw,
            self.cur_receive_dist,
            robot_vel_xy=pelvis_vel_xy,
            opposite_quadrant_mask=opp_q,
            cfg=self.feeder_cfg,
        )
        self._launch_shuttle(ids, feed["start"], feed["velocity"])

        tgt, arc = BF.sample_target_command(k, dev, tcfg.target_x_range, tcfg.target_y_abs_max, tcfg.arc_range)
        self.target_landing_court[ids] = tgt
        self.shot_arc[ids] = arc
        self.required_face[ids] = feed["required_face"]

        is_letgo = feed["is_letgo"]
        self._is_letgo_shot[ids] = is_letgo
        self.ep_letgo_total[ids] += is_letgo.float()
        self.i_non_strike[ids] = is_letgo  # Let-go shots (OOB long/wide + opp into-net) -> brake & recover home!

        # Estimate incoming velocity near contact target for symmetric target face normal
        v_in_est = (feed["target"] - feed["start"]) / feed["flight_time"].clamp_min(0.25).unsqueeze(-1)
        v_in_est[:, 2] = (v_in_est[:, 2] - 3.5).clamp(-14.0, -0.5)
        net_z = RW.arc_net_height(arc, tempo=True)
        self._plan_target_normal(ids, feed["target"], v_in_est, net_z)
        self.intercept_anchor_xy[ids] = torch.where(
            is_letgo.unsqueeze(-1), self.home_xy[ids], feed["target"][:, :2]
        )
        self.min_chase_dist[ids] = (self.intercept_anchor_xy[ids] - pelvis_xy).norm(dim=-1)

    def _reset_robot_and_task(self, ids: torch.Tensor) -> None:
        self.ep_letgo_total[ids] = 0.0
        self.ep_letgo_clean[ids] = 0.0
        self.ep_letgo_touch[ids] = 0.0
        self.prev_a_leg[ids] = 0.0
        super()._reset_robot_and_task(ids)
        non_serve = self.subtask[ids] != SUBTASK_2B_SERVE
        if not non_serve.any():
            return
        ns_ids = ids[non_serve]
        k_ns, dev = len(ns_ids), self.device
        # In stretch_profile mode, anchor 50% of non-serve episodes in match-center defense box
        # x in [-3.40, -2.50], y in [-0.45, +0.45] so tight-net drops & deep clears train true 1.8-3.2m lunges!
        center_mask = (
            (torch.rand(k_ns, device=dev) < 0.50)
            if self.stretch_profile
            else torch.zeros(k_ns, dtype=torch.bool, device=dev)
        )
        dyn_mask = (
            (torch.rand(k_ns, device=dev) < float(self.feeder_cfg.dynamic_spawn_prob))
            if self.feeder_cfg.dynamic_spawn_prob > 0.0
            else torch.zeros(k_ns, dtype=torch.bool, device=dev)
        )
        mod_mask = center_mask | dyn_mask
        if not mod_mask.any():
            return
        m_ids = ns_ids[mod_mask]
        c_sub = center_mask[mod_mask]
        d_sub = dyn_mask[mod_mask]
        m = len(m_ids)
        rs = self.robot.data.root_state_w[m_ids].clone()
        if c_sub.any():
            cx = -3.40 + 0.90 * torch.rand(m, device=dev)
            cy = -0.45 + 0.90 * torch.rand(m, device=dev)
            rs[:, 0] = torch.where(c_sub, self.scene.env_origins[m_ids, 0] + cx, rs[:, 0])
            rs[:, 1] = torch.where(c_sub, self.scene.env_origins[m_ids, 1] + cy, rs[:, 1])
        if d_sub.any():
            dyn_yaw = (torch.rand(m, device=dev) * 2.0 - 1.0) * float(self.feeder_cfg.dynamic_yaw_max_rad)
            v_lo, v_hi = self.feeder_cfg.dynamic_speed_range
            spd = v_lo + torch.rand(m, device=dev) * (v_hi - v_lo)
            v_ang = (torch.rand(m, device=dev) * 2.0 - 1.0) * math.pi
            q_dyn = quat_from_euler_xyz(
                torch.zeros(m, device=dev),
                torch.full((m,), READY_PITCH_RAD, device=dev),
                dyn_yaw,
            )
            rs[:, 3:7] = torch.where(d_sub.unsqueeze(-1), q_dyn, rs[:, 3:7])
            rs[:, 7] = torch.where(d_sub, spd * v_ang.cos(), rs[:, 7])
            rs[:, 8] = torch.where(d_sub, spd * v_ang.sin(), rs[:, 8])
            rs[:, 9:] = torch.where(d_sub.unsqueeze(-1), torch.zeros_like(rs[:, 9:]), rs[:, 9:])
        self.robot.write_root_state_to_sim(rs, m_ids)
        self.scene.write_data_to_sim()
        if self.sim.physics_sim_view is not None and self.sim.is_playing():
            self.sim.physics_sim_view.update_articulations_kinematic()
        # Re-sample opening shot aligned with modified spawn/heading (ep_shots_total back to 0 -> Shot 1!)
        self.ep_shots_total[m_ids] = (self.ep_shots_total[m_ids] - 1.0).clamp_min(0.0)
        self.ep_letgo_total[m_ids] = (self.ep_letgo_total[m_ids] - self._is_letgo_shot[m_ids].float()).clamp_min(0.0)
        self._start_receive_shot(m_ids)
        self._refresh_ball_predictions()

    def _refresh_ball_predictions(self) -> None:
        """Single-pass continuous RK4 intercept (0.35-2.00m) + 5-frame local strip + height-linked lunge."""
        bp = self.shuttle.data.root_pos_w - self.scene.env_origins
        bv = self.shuttle.data.root_lin_vel_w
        active = self.ball_active & (~self.has_contact) & (~self.has_landed)

        self._traj_strip_35.zero_()
        self._opt_feat_5.zero_()
        self._target_h_base.fill_(READY_ROOT_Z)

        if active.any():
            ids = active.nonzero(as_tuple=False).squeeze(-1)
            pelvis_xy = self._pelvis_pos_local()[ids, :2]
            pyaw = self._pelvis_yaw()[ids]
            res = evaluate_continuous_intercept(
                bp[ids],
                bv[ids],
                pelvis_xy,
                pyaw,
                self.shot_arc[ids],
                v_reach=self.v_reach_l0,
                t_react=self.t_react_l0,
                dt=0.04,
                max_steps=60,
            )
            self.ball_land_xy_local[ids] = res["land_xy"]
            self.ball_t_land[ids] = res["t_land"]
            self.intercept_anchor_xy[ids] = res["p_star"][:, :2]
            self.intercept_t_imp[ids] = res["t_star"]
            self._z_star[ids] = res["z_star"]
            self._slack_star[ids] = res["slack_star"]
            self._traj_strip_35[ids] = res["strip_flat"]
            self._target_h_base[ids] = res["target_h_base"]

            opt_dp = world_to_heading(res["p_star"][:, :2] - pelvis_xy, pyaw)
            self._opt_feat_5[ids] = torch.cat(
                (
                    (opt_dp / 3.0).clamp(-3.0, 3.0),
                    ((res["z_star"] - 1.0) / 1.0).clamp(-2.0, 2.0).unsqueeze(-1),
                    (res["t_star"] / 2.0).clamp(0.0, 2.0).unsqueeze(-1),
                    (res["slack_star"] / 2.5).clamp(-1.5, 1.5).unsqueeze(-1),
                ),
                dim=-1,
            )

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
                self.intercept_anchor_xy[pend] = self._serve_release_pos[pend, :2]
                self.intercept_t_imp[pend] = 0.55
                self.ball_land_xy_local[pend] = self._serve_release_pos[pend, :2]
                self.ball_t_land[pend] = 0.72
                self._target_h_base[pend] = compute_height_linked_pelvis_z(
                    torch.full((int(pend.sum().item()),), 0.95, device=self.device),
                    torch.ones(int(pend.sum().item()), dtype=torch.bool, device=self.device),
                )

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

        # Widened V2-Pro 4D offset around height-linked base lunge pelvis target!
        delta_xy, delta_yaw, h_target = decode_v2pro_offset(a_offset, self._target_h_base, self.i_non_strike)
        base_xy = torch.where(self.i_non_strike.unsqueeze(-1), self.home_xy, self.intercept_anchor_xy)
        tgt_xy = base_xy + delta_xy
        tgt_xy[:, 0] = tgt_xy[:, 0].clamp(-6.50, -0.50)
        tgt_xy[:, 1] = tgt_xy[:, 1].clamp(-2.55, 2.55)
        self.target_xy_2a.copy_(tgt_xy)
        self.target_yaw_2a.copy_(wrap_to_pi(delta_yaw))
        self.target_h_2a.copy_(h_target)

        q_leg_pre = self.robot.data.joint_pos[:, self.leg_idx] - self.contract.q_ready[self.leg_idx]
        if self.joint_whole_body:
            # Whole-body joint unfreeze: V2ProWholeBodyJointActor already computed [a_2b (13), a_leg (12)] end-to-end!
            self.prev_a_leg.copy_(self.a_leg)
            self.leg_history.push(q_leg_pre, self.a_leg)
            a_leg_total = actions[:, STAGE2B_ACTION_DIM:STAGE2C_ACTION_DIM]
        elif self.stage2a_actor is not None:
            obs_2a = self._build_stage2a_obs()
            self.leg_history.push(q_leg_pre, self.a_leg)
            with torch.no_grad():
                a_leg_base = self.stage2a_actor(obs_2a)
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
        else:
            self.leg_history.push(q_leg_pre, self.a_leg)
            a_leg_total = torch.zeros_like(self.a_leg)

        self.a_leg.copy_(a_leg_total)
        q_leg = self.contract.leg_action_to_target(self.a_leg)
        q_upper = self.contract.upper_action_to_target(a_upper)
        self.q_target.copy_(self.contract.compose_full_targets(q_leg, q_upper))

    def _compute_and_track_rewards(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._minimal_rewards:
            return self._compute_and_track_rewards_minimal()
        prev_clears = self.ep_net_clears.clone()
        prev_ins = self.ep_land_ins.clone()
        total_rew, reward_groups = super()._compute_and_track_rewards()
        data = self.robot.data
        pelvis_pos_w = data.body_link_pos_w[:, self.waist_id]
        pelvis_vel_w = data.body_com_lin_vel_w[:, self.waist_id]
        pelvis_xy_local = self._pelvis_pos_local()[:, :2]
        pyaw = self._pelvis_yaw()
        pv_p = world_to_heading(pelvis_vel_w, pyaw)
        fp = data.body_link_pos_w[:, self.foot_ids]
        lf_p = world_to_heading(fp[:, 0] - pelvis_pos_w, pyaw)
        rf_p = world_to_heading(fp[:, 1] - pelvis_pos_w, pyaw)
        gx, gy, gz = data.projected_gravity_b.unbind(-1)
        trunk_pitch = torch.atan2(gx, torch.hypot(gy, gz).clamp_min(1e-6))

        # Active post-hit center recovery + height-stratified quality + OOB let-go IQ + context-gated safety belt
        home_dist = (self.home_xy - pelvis_xy_local).norm(dim=-1)
        anchor_dist = (self.intercept_anchor_xy - pelvis_xy_local).norm(dim=-1)
        recover_active = self.i_non_strike & (self.has_contact | self._is_letgo_shot) & (~self.fallen)
        due_40_now = self.pred40_done & (~self._prev_pred40_done)
        self._prev_pred40_done.copy_(self.pred40_done)
        pred_net_clear_now = due_40_now & (self.ep_net_clears > prev_clears + 0.5)
        pred_land_in_now = due_40_now & (self.ep_land_ins > prev_ins + 0.5)
        bv = self.shuttle.data.root_lin_vel_w

        letgo_touch = self._is_letgo_shot & self.contact_new
        letgo_clean = self._is_letgo_shot & self.has_landed & (~self.has_contact) & (~self._letgo_paid)
        self._letgo_paid |= letgo_clean | letgo_touch

        # On OOB let-go drills, neutralize base miss penalty (landing OOB without touch is GOOD!)
        if self._is_letgo_shot.any():
            cancel_miss = (self._is_letgo_shot & self.miss_event).float() * (-self.rew_weights.miss_penalty)
            reward_groups = reward_groups.clone()
            reward_groups[:, 0] = reward_groups[:, 0] + cancel_miss
            total_rew = total_rew + cancel_miss

        dg0, dg1, _, new_min_home = compute_stage2b_pro_additions(
            w=self.rew_weights,
            dt=self.step_dt,
            home_dist=home_dist,
            min_home_dist=self._min_home_dist,
            recover_active=recover_active,
            due_40=due_40_now,
            contact_z_w=self.contact_z_w,
            shot_arc=self.shot_arc,
            pred_net_clear=pred_net_clear_now,
            pred_land_in_opp=pred_land_in_now,
            ball_vel_out_x=bv[:, 0],
            ball_vel_out_z=bv[:, 2],
            letgo_clean_event=letgo_clean,
            letgo_touch_event=letgo_touch,
            pelvis_vel_p=pv_p,
            lfoot_rel_p=lf_p,
            rfoot_rel_p=rf_p,
            trunk_pitch_rad=trunk_pitch,
            anchor_dist=anchor_dist,
            g_ready=self.g_ready,
            fallen=self.fallen,
        )
        self._min_home_dist.copy_(new_min_home)
        reward_groups = reward_groups.clone()
        reward_groups[:, 0] = reward_groups[:, 0] + dg0
        reward_groups[:, 1] = reward_groups[:, 1] + dg1
        total_rew = total_rew + dg0 + dg1
        return total_rew, reward_groups

    def _compute_and_track_rewards_minimal(self) -> tuple[torch.Tensor, torch.Tensor]:
        """4-Pillar verified minimal 6-term Stage 2B/2C reward path (zero OOB leak, zero double-fault)."""
        w = self.rew_weights
        tcfg = self.cfg.task
        data = self.robot.data
        n, dev = self.num_envs, self.device

        # Strictly mask out illegal serve height (ball_z > 1.15m) at 1ms substep granularity so hovering/poking
        # the falling serve above 1.15m earns ZERO approach credit (kills high-serve-fault reward farming!).
        sub_ball_z = self._rec["ball_pos"][:, :, 2] - self.scene.env_origins[None, :, 2]
        ball_z_now = self.shuttle.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        serve_above_limit = self.is_serve_shot & (ball_z_now > 1.15)
        sub_serve_illegal = self.is_serve_shot[None, :] & (sub_ball_z > 1.15)
        eff_sub_rb_dist = torch.where(sub_serve_illegal, torch.full_like(self._sub_rb_dist, 9.9), self._sub_rb_dist)

        in_win = (
            self.ball_active
            & (~self.has_contact)
            & (~self.has_landed)
            & (~self.i_non_strike)
            & (~self._is_letgo_shot)
            & (~serve_above_limit)
            & (self.intercept_t_imp <= tcfg.approach_window_s)
        )
        step_min_d = eff_sub_rb_dist.amin(dim=0)
        self.min_rb_dist.copy_(torch.where(in_win, torch.minimum(self.min_rb_dist, step_min_d), self.min_rb_dist))

        sub_axis_x = RW.quat_axis_x(self._rec["racket_quat"])
        req_active = (self.required_face != 0) & (~self.is_serve_shot)
        free_score = RW.racket_target_step(
            eff_sub_rb_dist,
            sub_axis_x,
            self.required_face,
            self.shot_target_normal,
            sigma=w.approach_sigma,
            sigma_wide=w.approach_sigma_wide,
            normal_sigma=w.normal_sigma,
            normal_sigma_wide=w.normal_sigma_wide,
        )
        correct_score, wrong_score = RW.racket_face_approach_step(
            eff_sub_rb_dist,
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
            & (~self._is_letgo_shot)
            & (self.episode_length_buf >= self.contact_step + 2)
        )
        pred_land_p = torch.zeros((n, 3), device=dev)
        pred_net_z = torch.zeros(n, device=dev)
        pred_net_clear = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_land_in = torch.zeros(n, dtype=torch.bool, device=dev)
        pred_t_land = torch.zeros(n, device=dev)
        bv = self.shuttle.data.root_lin_vel_w
        if due_40.any():
            ids = due_40.nonzero(as_tuple=False).squeeze(-1)
            bp_local = self.shuttle.data.root_pos_w[ids] - self.scene.env_origins[ids]
            pv = BS.preview_ball_trajectory_fast(bp_local, bv[ids])
            pred_land_p[ids] = pv["land_p"]
            pred_net_z[ids] = pv["net_z_out"]
            pred_net_clear[ids] = pv["net_clear"]
            pred_land_in[ids] = pv["land_in_opp"]
            pred_t_land[ids] = pv["t_land"]
            self.pred40_done[ids] = True
            self._shot_legal_in[ids] = pv["net_clear"] & pv["land_in_opp"] & self.shot_face_match[ids]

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
        high_serve_new = self.contact_new & self.high_serve_fault

        letgo_touch = self._is_letgo_shot & self.contact_new & (~self._letgo_paid)
        letgo_clean = self._is_letgo_shot & self.has_landed & (~self.has_contact) & (~self._letgo_paid)
        self.ep_letgo_clean += letgo_clean.float()
        self.ep_letgo_touch += letgo_touch.float()
        self._letgo_paid |= letgo_clean | letgo_touch

        pelvis_pos_w = data.body_link_pos_w[:, self.waist_id]
        pelvis_vel_w = data.body_com_lin_vel_w[:, self.waist_id]
        pelvis_xy = self._pelvis_pos_local()[:, :2]
        pyaw = self._pelvis_yaw()
        pv_p = world_to_heading(pelvis_vel_w, pyaw)
        fp = data.body_link_pos_w[:, self.foot_ids]
        lf_p = world_to_heading(fp[:, 0] - pelvis_pos_w, pyaw)
        rf_p = world_to_heading(fp[:, 1] - pelvis_pos_w, pyaw)
        gx, gy, gz = data.projected_gravity_b.unbind(-1)
        trunk_pitch = torch.atan2(gx, torch.hypot(gy, gz).clamp_min(1e-6))
        tilt_rad = torch.acos((-gz).clamp(-1.0, 1.0))

        chase_dist = (self.intercept_anchor_xy - pelvis_xy).norm(dim=-1)
        chase_active = self.ball_active & (~self.has_contact) & (~self.has_landed) & (~self.i_non_strike)
        home_dist = (self.home_xy - pelvis_xy).norm(dim=-1)
        # Strictly legal-return-gated center recovery (NEVER paid after net/OOB fault!)
        recover_active = self.i_non_strike & (self._shot_legal_in | (self._is_letgo_shot & (~self.has_contact))) & (~self.fallen)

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
            if (self.use_leg_residual or self.joint_whole_body)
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

        joint_leg_kwargs = (
            {
                "a_leg": self.a_leg,
                "prev_a_leg": self.prev_a_leg,
                "q_leg_actual": data.joint_pos[:, self.leg_idx],
                "q_leg_ready": self.contract.q_ready[self.leg_idx],
                "qd_leg": data.joint_vel[:, self.leg_idx],
            }
            if self.joint_whole_body
            else {}
        )

        total_rew, reward_groups, terms, new_best_app, new_min_home, newly_paid = (
            compute_stage2b_minimal_rewards(
                w=w,
                dt=self.step_dt,
                approach_step_score=approach_step_score,
                wrong_face_score=wrong_score,
                required_stroke_active=req_active,
                in_approach_window=in_win,
                best_approach_kern=self.best_approach_kern,
                legal_contact_new=legal_contact_new,
                sweet_hit=self.sweet_hit,
                contact_face_score=self.shot_face_score,
                contact_face_mult=self.shot_face_mult,
                contact_face_match=self.shot_face_match,
                is_serve=self.is_serve_shot,
                is_letgo=self._is_letgo_shot,
                contact_z_w=self.contact_z_w,
                tilt_rad=tilt_rad,
                due_40=due_40,
                pred_land_p=pred_land_p,
                pred_net_clear=pred_net_clear,
                pred_land_in_opp=pred_land_in,
                pred_t_land=pred_t_land,
                target_landing_court=self.target_landing_court,
                shot_arc=self.shot_arc,
                hit_x=self.hit_x,
                home_dist=home_dist,
                min_home_dist=self._min_home_dist,
                recover_active=recover_active,
                recover_paid=self._recover_paid,
                miss_event=self.miss_event,
                fault_new=fault_new,
                high_serve_fault_new=high_serve_new,
                letgo_clean_event=letgo_clean,
                letgo_touch_event=letgo_touch,
                fallen=self.fallen,
                shot_paid=self.shot_paid,
                shot_fault_paid=self._shot_fault_paid,
                g_ready=self.g_ready,
                q_upper_actual=q_upper,
                q_upper_ready=q_upper_ready,
                qd_upper=qd_upper,
                a_2b=self.a_2b,
                prev_a_2b=self.prev_a_2b,
                hard_limit_excess_upper=hard_exc_upper,
                pelvis_vel_p=pv_p,
                lfoot_rel_p=lf_p,
                rfoot_rel_p=rf_p,
                trunk_pitch_rad=trunk_pitch,
                anchor_dist=chase_dist,
                bridge_scale=self.bridge_scale,
                delta_a_leg=res_cur,
                prev_delta_a_leg=res_prev,
                hard_limit_excess_leg=hard_exc_leg,
                **joint_leg_kwargs,
            )
        )
        self.best_approach_kern.copy_(new_best_app)
        self._min_home_dist.copy_(new_min_home)
        self.shot_paid += newly_paid
        self._recover_paid += terms["task_recover"].clamp_min(0.0)
        wrong_hit_now = legal_contact_new & (~self.is_serve_shot) & (~self.shot_face_match) & (~self._is_letgo_shot)
        self._shot_fault_paid |= (
            (due_40 & (~pred_land_in))
            | (fault_new & (~self._is_letgo_shot))
            | wrong_hit_now
            | (self.miss_event & (~self._is_letgo_shot))
            | letgo_touch
        )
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

    def _log_episodes(self, ids: torch.Tensor) -> None:
        # Temporarily add clean OOB let-go passes to ep_net_clears ONLY for base curriculum advancement so
        # 12% OOB let-go drills never artificially cap cur_receive_dist, then restore exact hit metrics!
        saved_clears = self.ep_net_clears[ids].clone()
        self.ep_net_clears[ids] = saved_clears + self.ep_letgo_clean[ids]
        super()._log_episodes(ids)
        self.ep_net_clears[ids] = saved_clears

        log = self._step_log
        shots = self.ep_shots_total[ids].clamp_min(1.0)
        log["Hit/net_clear_rate"] = (saved_clears / shots).mean()
        hittable = (self.ep_shots_total[ids] - self.ep_letgo_total[ids]).clamp_min(0.0)
        if (hittable > 0.5).any():
            mh = hittable > 0.5
            h_den = hittable[mh]
            log["Hit/hittable_contact_rate"] = (self.ep_contacts[ids][mh] / h_den).mean()
            log["Hit/hittable_net_clear_rate"] = (saved_clears[mh] / h_den).mean()
            log["Hit/hittable_land_in_rate"] = (self.ep_land_ins[ids][mh] / h_den).mean()
        if (self.ep_letgo_total[ids] > 0.5).any():
            ml = self.ep_letgo_total[ids] > 0.5
            l_den = self.ep_letgo_total[ids][ml]
            log["Hit/letgo_clean_rate"] = (self.ep_letgo_clean[ids][ml] / l_den).mean()
            log["Hit/letgo_touch_rate"] = (self.ep_letgo_touch[ids][ml] / l_den).mean()

    def _build_stage2a_obs_idx(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        data = self.robot.data
        idx = slice(None) if env_ids is None else env_ids
        origins = self.scene.env_origins[idx]
        pelvis_pos_w = data.body_link_pos_w[idx, self.waist_id]
        pelvis_xy_local = pelvis_pos_w[:, :2] - origins[:, :2]
        pelvis_vel_w = data.body_com_lin_vel_w[idx, self.waist_id]
        pelvis_yaw = yaw_from_quat(data.body_link_quat_w[idx, self.waist_id])
        root_z_local = data.root_pos_w[idx, 2] - origins[:, 2]
        q_rel = data.joint_pos[idx] - self.contract.q_ready
        foot_pos_w = data.body_link_pos_w[idx][:, self.foot_ids]
        foot_vel_w = data.body_com_lin_vel_w[idx][:, self.foot_ids]
        foot_z_local = foot_pos_w[..., 2] - origins[:, 2:3] - SOLE_OFFSET
        return build_stage2a_actor_obs(
            root_z_local=root_z_local,
            gravity_b=data.projected_gravity_b[idx],
            pelvis_lin_vel_w=pelvis_vel_w,
            pelvis_yaw=pelvis_yaw,
            ang_vel_b=data.root_ang_vel_b[idx],
            q_rel_ready=q_rel,
            qd=data.joint_vel[idx],
            last_a_leg=self.a_leg[idx],
            hist1_q_leg=self.leg_history.q[0, idx],
            hist1_a_leg=self.leg_history.a[0, idx],
            hist2_q_leg=self.leg_history.q[1, idx],
            hist2_a_leg=self.leg_history.a[1, idx],
            hist3_q_leg=self.leg_history.q[2, idx],
            hist3_a_leg=self.leg_history.a[2, idx],
            pelvis_pos_w=pelvis_pos_w,
            left_foot_pos_w=foot_pos_w[:, 0],
            right_foot_pos_w=foot_pos_w[:, 1],
            left_foot_z_local=foot_z_local[:, 0],
            right_foot_z_local=foot_z_local[:, 1],
            left_foot_vel_w=foot_vel_w[:, 0],
            right_foot_vel_w=foot_vel_w[:, 1],
            target_xy_local=self.target_xy_2a[idx],
            pelvis_xy_local=pelvis_xy_local,
            target_pelvis_yaw=self.target_yaw_2a[idx],
            target_h=self.target_h_2a[idx],
            i_non_strike=self.i_non_strike[idx].float(),
            g_ready=self.g_ready[idx],
        )

    def _compute_obs_idx(self, env_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
        base = super()._compute_obs_idx(env_ids)
        idx = slice(None) if env_ids is None else env_ids
        old_pol = base["policy"]
        old_cri = base["critic"]
        # Strip out legacy 20-D intercepts_4h -> 165-D body obs, then append 35-D strip + 5-D opt_feat -> 205-D!
        body_165 = torch.cat((old_pol[:, : _LEGACY_4H_SLICE.start], old_pol[:, _LEGACY_4H_SLICE.stop :]), dim=-1)
        obs_2b = torch.cat((body_165, self._traj_strip_35[idx], self._opt_feat_5[idx]), dim=-1)
        critic_extra_20 = old_cri[:, 185:]
        new_cri = torch.cat((obs_2b, critic_extra_20), dim=-1)
        if not self.joint_whole_body:
            return {"policy": obs_2b, "critic": new_cri}
        obs_2a_base = self._build_stage2a_obs_idx(env_ids)
        base_xy = torch.where(self.i_non_strike[idx].unsqueeze(-1), self.home_xy[idx], self.intercept_anchor_xy[idx])
        pelvis_xy = self._pelvis_pos_local()[idx, :2]
        pelvis_yaw = self._pelvis_yaw()[idx].unsqueeze(-1)
        target_h_base = self._target_h_base[idx].unsqueeze(-1)
        aux_6 = torch.cat((base_xy, pelvis_xy, pelvis_yaw, target_h_base), dim=-1)
        obs_joint = torch.cat((obs_2b, obs_2a_base, aux_6), dim=-1)
        return {"policy": obs_joint, "critic": new_cri}
