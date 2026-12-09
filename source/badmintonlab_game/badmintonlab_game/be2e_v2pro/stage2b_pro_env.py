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

import torch
import torch.nn as nn

from badmintonlab_game.be2e_v2.obs_2b import (
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_SLICES,
    STAGE2C_ACTION_DIM,
    decode_dual_residual,
    decode_leg_residual,
)
from badmintonlab_game.be2e_v2.ready_anchor import READY_ROOT_Z
from badmintonlab_game.skill.contract import world_to_heading, wrap_to_pi
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_cfg import T1Be2eV2Stage2BEnvCfg
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_env import T1Be2eV2Stage2BEnv

from .continuous_intercept import (
    TRAJ_STRIP_DIM,
    compute_height_linked_pelvis_z,
    evaluate_continuous_intercept,
)
from .networks import (
    STAGE2B_PRO_ACTOR_DIM,
    STAGE2B_PRO_BODY_DIM,
    STAGE2B_PRO_CRITIC_DIM,
    STAGE2B_PRO_OPT_DIM,
    V2PRO_OFFSET_H_MAX,
    V2PRO_OFFSET_H_MIN,
    V2PRO_OFFSET_MAX_XY,
    V2PRO_OFFSET_MAX_YAW,
    V2ProStage2BFlatActor,
    decode_v2pro_offset,
)
from .rewards_2b_pro import Stage2BProRewardWeights, compute_stage2b_pro_additions

_LEGACY_4H_SLICE: slice = STAGE2B_ACTOR_SLICES["intercepts_4h"]


def make_stage2b_pro_env_cfg(
    *,
    stage2a_checkpoint: str,
    num_envs: int = 16384,
    stage2b_base_checkpoint: str = "",
    leg_residual_scale: float = 0.0,
    upper_residual_scale: float = 0.0,
    offset_residual_scale: float = 0.0,
) -> T1Be2eV2Stage2BEnvCfg:
    """Create production strictly-1ms Stage 2B-Pro / 2C-Pro env config."""
    cfg = T1Be2eV2Stage2BEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.stage2a_checkpoint = str(stage2a_checkpoint)
    cfg.stage2b_base_checkpoint = str(stage2b_base_checkpoint)
    cfg.leg_residual_scale = float(leg_residual_scale)
    cfg.upper_residual_scale = float(upper_residual_scale)
    cfg.offset_residual_scale = float(offset_residual_scale)

    use_2c = bool(stage2b_base_checkpoint) or (leg_residual_scale > 0.0)
    cfg.action_space = STAGE2C_ACTION_DIM if use_2c else STAGE2B_ACTION_DIM
    cfg.observation_space = STAGE2B_PRO_ACTOR_DIM
    cfg.state_space = STAGE2B_PRO_CRITIC_DIM
    cfg.rewards = Stage2BProRewardWeights()

    # Richer badminton shot distribution: 20% serve, 45% single receive, 35% chained 2-4 shot multi-rally!
    cfg.task.subtask_weights = (0.20, 0.45, 0.35) if not use_2c else (0.15, 0.40, 0.45)
    cfg.task.receive_hit_height = (0.38, 1.88)
    cfg.task.high_intercept_prob = 0.22
    cfg.task.high_intercept_height = (1.50, 1.92)
    cfg.task.latch_time_s = 0.35
    cfg.task.offset_max_xy = V2PRO_OFFSET_MAX_XY
    cfg.task.offset_max_yaw = V2PRO_OFFSET_MAX_YAW
    cfg.task.offset_h_min = V2PRO_OFFSET_H_MIN
    cfg.task.offset_h_max = V2PRO_OFFSET_H_MAX
    cfg.task.rally_max_shots = (2, 4)

    if num_envs >= 16384:
        cfg.sim.physx.gpu_max_rigid_patch_count = max(cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        cfg.sim.physx.gpu_max_rigid_contact_count = max(cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    return cfg


class T1V2ProStage2BEnv(T1Be2eV2Stage2BEnv):
    """Stage 2B-Pro / 2C-Pro 1 ms hitting environment with continuous 0.35-2.00m intercept & height-linked lunge."""

    def _init_buffers(self):
        super()._init_buffers()
        n, dev = self.num_envs, self.device
        self._traj_strip_35 = torch.zeros((n, TRAJ_STRIP_DIM), device=dev)
        self._opt_feat_5 = torch.zeros((n, STAGE2B_PRO_OPT_DIM), device=dev)
        self._target_h_base = torch.full((n,), READY_ROOT_Z, device=dev)
        self._z_star = torch.full((n,), 1.05, device=dev)
        self._slack_star = torch.zeros(n, device=dev)
        self._min_home_dist = torch.full((n,), 10.0, device=dev)
        self._is_letgo_shot = torch.zeros(n, dtype=torch.bool, device=dev)
        self._letgo_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._prev_pred40_done = torch.zeros(n, dtype=torch.bool, device=dev)
        # Re-load dual-stream Stage 2B base actor when running Stage 2C-Pro dual-residual mode
        if self.cfg.stage2b_base_checkpoint:
            ckpt = torch.load(self.cfg.stage2b_base_checkpoint, map_location=dev, weights_only=False)
            sd = ckpt["model_state_dict"]
            base_2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM).to(dev)
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            base_2b.load_state_dict(actor_sd, strict=True)
            base_2b.eval()
            for p in base_2b.parameters():
                p.requires_grad_(False)
            self.stage2b_base_actor = base_2b

    def _clear_shot(self, ids: torch.Tensor) -> None:
        super()._clear_shot(ids)
        self._min_home_dist[ids] = 10.0
        self._is_letgo_shot[ids] = False
        self._letgo_paid[ids] = False
        self._prev_pred40_done[ids] = False

    def _start_receive_shot(self, ids: torch.Tensor) -> None:
        super()._start_receive_shot(ids)
        # 10% deliberate OOB-long emergency let-go drills (trains clean stop-and-watch discipline!)
        k, dev = len(ids), self.device
        letgo_mask = torch.rand(k, device=dev) < 0.10
        if letgo_mask.any():
            lg_ids = ids[letgo_mask]
            m = len(lg_ids)
            from badmintonlab_game.be2e import ball_state as BS
            from badmintonlab_game.be2e.ball_feeder import solve_launch

            start = torch.stack(
                (
                    3.0 + torch.rand(m, device=dev) * 1.4,
                    (torch.rand(m, device=dev) * 2.0 - 1.0) * 1.3,
                    1.90 + torch.rand(m, device=dev) * 0.35,
                ),
                dim=-1,
            )
            tgt = torch.stack(
                (
                    -(7.00 + torch.rand(m, device=dev) * 0.75),  # strictly OOB long!
                    (torch.rand(m, device=dev) * 2.0 - 1.0) * 1.6,
                    torch.full((m,), BS.LANDING_Z, device=dev),
                ),
                dim=-1,
            )
            tf = 1.35 + torch.rand(m, device=dev) * 0.25
            vel, _ = solve_launch(start, tgt, tf, iters=6, dt=0.01)
            self._launch_shuttle(lg_ids, start, vel)
            self._is_letgo_shot[lg_ids] = True
            self.i_non_strike[lg_ids] = True  # L0 should_hit=False -> brake & recover home!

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
                self.intercept_anchor_xy[pend] = self._serve_release_local[:2]
                self.intercept_t_imp[pend] = 0.55
                self.ball_land_xy_local[pend] = self._serve_release_local[:2]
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

    def _compute_and_track_rewards(self) -> tuple[torch.Tensor, torch.Tensor]:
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

    def _compute_obs_idx(self, env_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
        base = super()._compute_obs_idx(env_ids)
        idx = slice(None) if env_ids is None else env_ids
        old_pol = base["policy"]
        old_cri = base["critic"]
        # Strip out legacy 20-D intercepts_4h -> 165-D body obs, then append 35-D strip + 5-D opt_feat -> 205-D!
        body_165 = torch.cat((old_pol[:, : _LEGACY_4H_SLICE.start], old_pol[:, _LEGACY_4H_SLICE.stop :]), dim=-1)
        new_pol = torch.cat((body_165, self._traj_strip_35[idx], self._opt_feat_5[idx]), dim=-1)
        critic_extra_20 = old_cri[:, 185:]
        new_cri = torch.cat((new_pol, critic_extra_20), dim=-1)
        return {"policy": new_pol, "critic": new_cri}
