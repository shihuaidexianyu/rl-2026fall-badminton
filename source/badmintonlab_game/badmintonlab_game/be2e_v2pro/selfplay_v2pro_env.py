"""Stage 4 (L2 5Hz Tactical Brain) synchronous Macro-Step PFSP self-play VecEnv for ``V2-Pro``.

Subclasses ``V2SelfPlayHierarchicalVecEnv`` (reusing exact ``DualAgentBadmintonEnv`` 1ms x 20 rally physics,
8-style ``RuleTacticalBaseline`` warmup, ``PFSPOpponentPool`` self-play, and 76-D -> 6-D tactical interface)
while upgrading the inner 50 Hz L0 + L1 execution to full ``V2-Pro``:
  - Continuous ``0.35-2.00 m`` optimal intercept + 5-frame local SE(2) trajectory strip (35-D) + 5-D opt_feat
  - ``0.35 s`` final-phase latch & height-linked base lunge pelvis target ``target_h_base in [0.54, 0.70] m``
  - Dual-Stream 1D-Conv ``V2ProStage2BFlatActor`` (205-D -> 13-D) + optional Stage 2C 25-D dual-residual adapter
  - Widened ``+-0.90 m / +-95 deg`` 4D lower-body offsets driving frozen Stage 2A-Pro chassis (160-D -> 12-D)
"""

from __future__ import annotations

import torch

from badmintonlab_game.be2e.tactical import canonicalize_pos, canonicalize_vel, canonicalize_yaw
from badmintonlab_game.be2e_v2.obs_2b import (
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_SLICES,
    STAGE2C_ACTION_DIM,
    build_stage2b_actor_obs,
    decode_dual_residual,
    decode_leg_residual,
)
from badmintonlab_game.be2e_v2.obs_v2 import build_stage2a_actor_obs, compute_ready_gate
from badmintonlab_game.be2e_v2.ready_anchor import READY_ROOT_Z
from badmintonlab_game.be2e_v2.selfplay_v2_env import V2SelfPlayHierarchicalVecEnv, _quat_rotate_x
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .continuous_intercept import TRAJ_STRIP_DIM, evaluate_continuous_intercept
from .networks import STAGE2B_PRO_OPT_DIM, decode_v2pro_offset

_LEGACY_4H_SLICE: slice = STAGE2B_ACTOR_SLICES["intercepts_4h"]


class V2ProSelfPlayHierarchicalVecEnv(V2SelfPlayHierarchicalVecEnv):
    """5 Hz PFSP self-play tactical RL VecEnv driving frozen ``V2-Pro`` L0 + L1 (2A + 2B [+ 2C dual-res])."""

    def __init__(self, *args, v_reach: float = 2.25, t_react: float = 0.08, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.v_reach = float(v_reach)
        self.t_react = float(t_react)
        self.latch_time_s = float(getattr(getattr(self.env.unwrapped.cfg, "selfplay", None), "latch_time_s", 0.35))

    @torch.no_grad()
    def _step_v2_low_level_both(
        self,
        tgt0: torch.Tensor,
        arc0: torch.Tensor,
        home0: torch.Tensor,
        tgt1: torch.Tensor,
        arc1: torch.Tensor,
        home1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hl_cmds = ((tgt0, arc0, home0), (tgt1, arc1, home1))
        base = self.env.unwrapped
        origins = base.scene.env_origins
        sh = self._shuttle.data

        obs_2b_sides: list[torch.Tensor] = []
        side_cache: list[dict[str, torch.Tensor]] = []
        oob_leave_counts = torch.zeros(1, device=self.device)
        incoming_counts = torch.zeros(1, device=self.device)

        for side in (0, 1):
            data = self._robots[side].data
            contract = self._contracts[side]
            hl_target, hl_arc, home_xy = hl_cmds[side]

            ball_pos = canonicalize_pos(sh.root_pos_w - origins, side)
            ball_vel = canonicalize_vel(sh.root_lin_vel_w, side)
            pelvis_pos = canonicalize_pos(data.body_link_pos_w[:, self._waist_ids[side]] - origins, side)
            pelvis_vel = canonicalize_vel(data.body_com_lin_vel_w[:, self._waist_ids[side]], side)
            pelvis_yaw = canonicalize_yaw(yaw_from_quat(data.body_link_quat_w[:, self._waist_ids[side]]), side)
            root_z_local = data.root_pos_w[:, 2] - origins[:, 2]

            racket_pos = canonicalize_pos(data.body_link_pos_w[:, self._sweet_ids[side]] - origins, side)
            racket_vel = canonicalize_vel(data.body_com_lin_vel_w[:, self._sweet_ids[side]], side)
            racket_face_x = canonicalize_vel(_quat_rotate_x(data.body_link_quat_w[:, self._racket_ids[side]]), side)

            # Single-pass continuous 0.35-2.00 m RK4 intercept + OOB/net-fault gate + 5-frame trajectory strip
            res = evaluate_continuous_intercept(
                ball_pos,
                ball_vel,
                pelvis_pos[:, :2],
                pelvis_yaw,
                hl_arc,
                v_reach=self.v_reach,
                t_react=self.t_react,
                dt=0.04,
                max_steps=60,
            )
            is_serve = res["is_serve"]
            should_hit_raw = res["should_hit"]
            land_xy = res["land_xy"]
            t_land = res["t_land"]

            incoming_counts += res["incoming"].float().sum()
            oob_leave_counts += (res["incoming"] & (~should_hit_raw)).float().sum()

            # Detect own contact purely from shuttle kinematics
            rb_dist = (ball_pos - racket_pos).norm(dim=-1)
            dv_mag = (ball_vel - self._prev_ball_vel[side]).norm(dim=-1)
            impulse_hit = self._shot_was_active[side] & (~self._shot_has_contact[side]) & (rb_dist < 0.55) & (dv_mag > 2.5)
            outgoing_hit = self._shot_was_active[side] & (~self._shot_has_contact[side]) & (ball_vel[:, 0] > 0.35) & (ball_pos[:, 0] < 0.5)
            self._shot_has_contact[side] |= impulse_hit | outgoing_hit

            fresh_opp = self._shot_has_contact[side] & (ball_vel[:, 0] < -0.5) & (ball_pos[:, 0] > -0.2)
            self._shot_has_contact[side] &= ~fresh_opp
            self._shot_latched[side] &= ~fresh_opp
            self._prev_ball_vel[side].copy_(ball_vel)

            should_hit = should_hit_raw & (~self._shot_has_contact[side])
            i_non_strike = ~should_hit

            anchor_xy = torch.where(should_hit.unsqueeze(-1), res["p_star"][:, :2], home_xy)
            anchor_t = torch.where(should_hit, res["t_star"], torch.full((self.court_count,), 2.5, device=self.device))
            target_h_base = torch.where(should_hit, res["target_h_base"], torch.full((self.court_count,), READY_ROOT_Z, device=self.device))

            # Assign required face once on shot start (body-jam |dy_p|<0.30m -> 0 free; serve -> 0)
            newly_active = should_hit & (~self._shot_was_active[side])
            if newly_active.any():
                rel_p = world_to_heading(anchor_xy - pelvis_pos[:, :2], pelvis_yaw)
                face_auto = torch.where(
                    rel_p[:, 1].abs() < 0.30,
                    torch.zeros((self.court_count,), dtype=torch.int8, device=self.device),
                    torch.where(rel_p[:, 1] <= 0.0, 1, -1).to(torch.int8),
                )
                face_new = torch.where(is_serve, torch.zeros_like(face_auto), face_auto)
                self._shot_req_face[side] = torch.where(newly_active, face_new, self._shot_req_face[side])
            self._shot_req_face[side] = torch.where(
                i_non_strike, torch.zeros_like(self._shot_req_face[side]), self._shot_req_face[side]
            )

            # 0.35 s end-phase command latch
            entering = should_hit & (~self._shot_latched[side]) & (anchor_t <= self.latch_time_s)
            self._latched_target[side] = torch.where(entering.unsqueeze(-1), hl_target, self._latched_target[side])
            self._latched_arc[side] = torch.where(entering, hl_arc, self._latched_arc[side])
            self._shot_latched[side] = (self._shot_latched[side] | entering) & should_hit
            self._shot_was_active[side].copy_(should_hit)

            eff_target = torch.where(self._shot_latched[side].unsqueeze(-1), self._latched_target[side], hl_target)
            eff_arc = torch.where(self._shot_latched[side], self._latched_arc[side], hl_arc)

            pos_err = (home_xy - pelvis_pos[:, :2]).norm(dim=-1)
            yaw_err = wrap_to_pi(-pelvis_yaw).abs()
            speed_xy = pelvis_vel[:, :2].norm(dim=-1)
            g_ready = compute_ready_gate(i_non_strike.float(), pos_err, yaw_err, speed=speed_xy)

            q_rel_ready = data.joint_pos - contract.q_ready
            dummy_4h = torch.zeros((self.court_count, 20), device=self.device)
            old_obs_2b = build_stage2b_actor_obs(
                root_z_local=root_z_local,
                gravity_b=data.projected_gravity_b,
                pelvis_lin_vel_w=pelvis_vel,
                pelvis_yaw=pelvis_yaw,
                ang_vel_b=data.root_ang_vel_b,
                q_rel_ready=q_rel_ready,
                qd=data.joint_vel,
                last_a_2b=self._a_2b[side],
                hist1_q_upper=self._upper_hist[side].q[0],
                hist1_a_2b=self._upper_hist[side].a[0],
                hist2_q_upper=self._upper_hist[side].q[1],
                hist2_a_2b=self._upper_hist[side].a[1],
                hist3_q_upper=self._upper_hist[side].q[2],
                hist3_a_2b=self._upper_hist[side].a[2],
                pelvis_pos_local=pelvis_pos,
                racket_pos_local=racket_pos,
                racket_vel_w=racket_vel,
                racket_face_x_w=racket_face_x,
                ball_pos_local=ball_pos,
                ball_vel_w=ball_vel,
                ball_active=should_hit,
                intercepts_4h=dummy_4h,
                ball_land_xy_local=land_xy,
                ball_t_land=t_land,
                target_landing_court=eff_target,
                shot_arc=eff_arc,
                home_xy_local=home_xy,
                is_serve=is_serve,
                i_non_strike=i_non_strike,
                g_ready=g_ready,
                latched=self._shot_latched[side],
                has_contact=self._shot_has_contact[side],
                required_face=self._shot_req_face[side],
            )
            body_165 = torch.cat((old_obs_2b[:, : _LEGACY_4H_SLICE.start], old_obs_2b[:, _LEGACY_4H_SLICE.stop :]), dim=-1)
            act_m = should_hit.float().unsqueeze(-1)
            opt_dp = world_to_heading(res["p_star"][:, :2] - pelvis_pos[:, :2], pelvis_yaw)
            opt_feat_5 = (
                torch.cat(
                    (
                        (opt_dp / 3.0).clamp(-3.0, 3.0),
                        ((res["z_star"] - 1.0) / 1.0).clamp(-2.0, 2.0).unsqueeze(-1),
                        (res["t_star"] / 2.0).clamp(0.0, 2.0).unsqueeze(-1),
                        (res["slack_star"] / 2.5).clamp(-1.5, 1.5).unsqueeze(-1),
                    ),
                    dim=-1,
                )
                * act_m
            )
            strip_35 = res["strip_flat"] * act_m
            obs_2b_pro = torch.cat((body_165, strip_35, opt_feat_5), dim=-1)
            obs_2b_sides.append(obs_2b_pro)
            side_cache.append(
                {
                    "root_z_local": root_z_local,
                    "pelvis_pos": pelvis_pos,
                    "pelvis_vel": pelvis_vel,
                    "pelvis_yaw": pelvis_yaw,
                    "q_rel_ready": q_rel_ready,
                    "home_xy": home_xy,
                    "anchor_xy": anchor_xy,
                    "target_h_base": target_h_base,
                    "i_non_strike": i_non_strike,
                    "g_ready": g_ready,
                }
            )

        obs_2b_cat = torch.cat(obs_2b_sides, dim=0)
        a_2b_raw_both = self.stage2b_actor(obs_2b_cat).split(self.court_count, dim=0)
        if self.residual_actor is not None:
            res_both = self.residual_actor(obs_2b_cat).split(self.court_count, dim=0)
            a_2b_both_list: list[torch.Tensor] = []
            d_leg_dual_both: list[torch.Tensor] = []
            for side in (0, 1):
                d_2b, d_leg = decode_dual_residual(
                    res_both[side],
                    upper_scale=self.upper_residual_scale,
                    offset_scale=self.offset_residual_scale,
                    leg_scale=self.leg_residual_scale,
                    non_strike_mask=side_cache[side]["i_non_strike"],
                )
                a_2b_both_list.append(a_2b_raw_both[side] + d_2b)
                d_leg_dual_both.append(d_leg)
            a_2b_both = (a_2b_both_list[0], a_2b_both_list[1])
        else:
            a_2b_both = a_2b_raw_both
            d_leg_dual_both = []

        obs_2a_sides: list[torch.Tensor] = []
        for side in (0, 1):
            data = self._robots[side].data
            sc = side_cache[side]
            q_rel_ready = sc["q_rel_ready"]
            self._upper_hist[side].push(q_rel_ready[:, self.upper_idx], self._a_2b[side])
            self._a_2b[side].copy_(a_2b_both[side][:, :STAGE2B_ACTION_DIM])

            delta_xy, delta_yaw, h_target = decode_v2pro_offset(
                a_2b_both[side][:, 9:13],
                sc["target_h_base"],
                sc["i_non_strike"],
            )
            base_xy = torch.where(sc["i_non_strike"].unsqueeze(-1), sc["home_xy"], sc["anchor_xy"])
            tgt_xy = base_xy + delta_xy
            tgt_xy[:, 0] = tgt_xy[:, 0].clamp(-6.50, -0.50)
            tgt_xy[:, 1] = tgt_xy[:, 1].clamp(-2.55, 2.55)
            tgt_yaw = wrap_to_pi(delta_yaw)

            f_ids = self._foot_ids[side]
            lfoot_pos = canonicalize_pos(data.body_link_pos_w[:, f_ids[0]] - origins, side)
            rfoot_pos = canonicalize_pos(data.body_link_pos_w[:, f_ids[1]] - origins, side)
            lfoot_vel = canonicalize_vel(data.body_com_lin_vel_w[:, f_ids[0]], side)
            rfoot_vel = canonicalize_vel(data.body_com_lin_vel_w[:, f_ids[1]], side)

            obs_2a = build_stage2a_actor_obs(
                root_z_local=sc["root_z_local"],
                gravity_b=data.projected_gravity_b,
                pelvis_lin_vel_w=sc["pelvis_vel"],
                pelvis_yaw=sc["pelvis_yaw"],
                ang_vel_b=data.root_ang_vel_b,
                q_rel_ready=q_rel_ready,
                qd=data.joint_vel,
                last_a_leg=self._a_leg[side],
                hist1_q_leg=self._leg_hist[side].q[0],
                hist1_a_leg=self._leg_hist[side].a[0],
                hist2_q_leg=self._leg_hist[side].q[1],
                hist2_a_leg=self._leg_hist[side].a[1],
                hist3_q_leg=self._leg_hist[side].q[2],
                hist3_a_leg=self._leg_hist[side].a[2],
                pelvis_pos_w=sc["pelvis_pos"],
                left_foot_pos_w=lfoot_pos,
                right_foot_pos_w=rfoot_pos,
                left_foot_z_local=lfoot_pos[:, 2] - SOLE_OFFSET,
                right_foot_z_local=rfoot_pos[:, 2] - SOLE_OFFSET,
                left_foot_vel_w=lfoot_vel,
                right_foot_vel_w=rfoot_vel,
                target_xy_local=tgt_xy,
                pelvis_xy_local=sc["pelvis_pos"][:, :2],
                target_pelvis_yaw=tgt_yaw,
                target_h=h_target,
                i_non_strike=sc["i_non_strike"].float(),
                g_ready=sc["g_ready"],
            )
            obs_2a_sides.append(obs_2a)

        a_leg_both = self.stage2a_actor(torch.cat(obs_2a_sides, dim=0)).split(self.court_count, dim=0)

        a_sent_sides: list[torch.Tensor] = []
        for side in (0, 1):
            self._leg_hist[side].push(side_cache[side]["q_rel_ready"][:, self.leg_idx], self._a_leg[side])
            a_leg_side = a_leg_both[side]
            if self.residual_actor is not None:
                a_leg_side = a_leg_side + d_leg_dual_both[side]
            elif self.leg_residual_scale > 0.0 and a_2b_both[side].shape[1] >= STAGE2C_ACTION_DIM:
                a_leg_side = a_leg_side + decode_leg_residual(
                    a_2b_both[side][:, STAGE2B_ACTION_DIM:STAGE2C_ACTION_DIM],
                    max_residual=self.leg_residual_scale,
                    non_strike_mask=side_cache[side]["i_non_strike"],
                )
            self._a_leg[side].copy_(a_leg_side)
            c = self._contracts[side]
            q_leg = c.leg_action_to_target(a_leg_side)
            q_up = c.upper_action_to_target(a_2b_both[side][:, :9])
            q_full = c.compose_full_targets(q_leg, q_up)
            a_sent_sides.append(c.to_official_action(q_full))

        return a_sent_sides[0], a_sent_sides[1], incoming_counts, oob_leave_counts
