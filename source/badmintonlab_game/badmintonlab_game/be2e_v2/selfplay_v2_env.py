"""Stage 3 synchronous Macro-Step PFSP self-play VecEnv for ``be2e_v2`` (frozen Stage 2A + Stage 2B + ballistic_solver).

Wraps ``DualAgentBadmintonEnv`` (1 ms x 20, ``defer_reset=True``) + frozen Stage 2A (12-DoF legs) + frozen Stage 2B
(9-DoF upper + 4D lower offsets) + exact RK4 ``ballistic_solver.solve_shuttle_decision`` + ``0.28 s`` command latch
+ ``PFSPOpponentPool`` + 8-style ``RuleTacticalBaseline``.

Reuses the 76-D tactical obs and 6-D action interface from ``be2e`` so Stage 3 policies can warm-start directly from
the 100x faster pure-GPU surrogate arena (``scripts/be2e/train_stage3_fast.py``), while overriding the intercept gate
with our exact physics ``ballistic_solver.should_hit`` for 100% OOB & net-fault let-go precision.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.pfsp_pool import MATCH_BASE, MATCH_HIST, MATCH_SELF, PFSPOpponentPool
from badmintonlab_game.be2e.stage3_returns import REFERENCE_SECONDS, tactical_reward_log
from badmintonlab_game.be2e.tactical import (
    TacticalHistory,
    build_stage3_hl_obs,
    canonicalize_pos,
    canonicalize_vel,
    canonicalize_yaw,
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from badmintonlab_game.be2e.tactical_baseline import RuleTacticalBaseline
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat

from .ballistic_solver import predict_multi_height_intercepts, solve_shuttle_decision_fast
from .obs_2b import (
    INTERCEPT_HEIGHTS_2B,
    STAGE2B_ACTION_DIM,
    STAGE2C_ACTION_DIM,
    UpperHistoryBuffer,
    build_stage2b_actor_obs,
    decode_dual_residual,
    decode_leg_residual,
    decode_stage2b_offset,
    pack_multi_height_intercepts,
)
from .obs_v2 import LegHistoryBuffer, build_stage2a_actor_obs, compute_ready_gate
from .ready_anchor import NUM_LEG_JOINTS, OFFICIAL_T1_JOINT_NAMES, V2ActionContract

FEET = ("left_foot_link", "right_foot_link")


def _quat_rotate_x(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        dim=-1,
    )


class V2SelfPlayHierarchicalVecEnv(VecEnv):
    """5 Hz (or jittered 5-50 Hz) tactical RSL-RL ``VecEnv`` driving frozen ``be2e_v2`` Stage 2B + Stage 2A."""

    def __init__(
        self,
        env: Any,
        stage2a_actor: nn.Module,
        stage2b_actor: nn.Module,
        *,
        residual_actor: nn.Module | None = None,
        selfplay_cfg: Any | None = None,
        baseline: RuleTacticalBaseline | None = None,
        pool: PFSPOpponentPool | None = None,
        live_policy: Any | None = None,
    ) -> None:
        self.env = env
        base = env.unwrapped
        self.device = torch.device(base.device)
        self.court_count = int(base.num_envs)
        self.num_actions = OL.HL_ACT_DIM  # 6 (5D placement/home + unused 6th dim; physics should_hit overrides)

        sp = selfplay_cfg if selfplay_cfg is not None else getattr(base.cfg, "selfplay", None)
        self.macro_steps = int(getattr(sp, "macro_steps", 10))
        self.macro_steps_min = int(getattr(sp, "macro_steps_min", self.macro_steps))
        self.macro_steps_max = int(getattr(sp, "macro_steps_max", self.macro_steps))
        self.win_reward = float(getattr(sp, "win_reward", 1.0))
        self.serve_fault_extra_penalty = float(getattr(sp, "serve_fault_extra_penalty", 0.0))
        self.self_fall_penalty = float(getattr(sp, "self_fall_penalty", -0.15))
        self.fall_height_thresh = float(getattr(sp, "fall_height_thresh", 0.45))
        self.fall_tilt_rad = float(getattr(sp, "fall_tilt_rad", 1.25))
        self.early_cross_bonus = float(getattr(sp, "early_cross_bonus", 0.03))
        self.early_cross_cap = int(getattr(sp, "early_cross_cap", 3))
        self.early_cross_anneal_iters = int(getattr(sp, "early_cross_anneal_iters", 100))
        self.action_smooth_coef = float(getattr(sp, "action_smooth_coef", -0.02))
        self.action_sat_coef = float(getattr(sp, "action_sat_coef", -0.002))
        self.action_sat_margin = float(getattr(sp, "action_sat_margin", 2.2))
        self.both_sides_selfplay = bool(getattr(sp, "both_sides_selfplay", False))
        self.latch_time_s = float(getattr(sp, "latch_time_s", 0.28))
        self.offset_max_xy = float(getattr(sp, "offset_max_xy", 0.65))
        self.offset_max_yaw = float(getattr(sp, "offset_max_yaw", 1.25))
        self.offset_h_min = float(getattr(sp, "offset_h_min", 0.54))
        self.offset_h_max = float(getattr(sp, "offset_h_max", 0.70))
        self.upper_residual_scale = float(getattr(sp, "upper_residual_scale", 0.0))
        self.offset_residual_scale = float(getattr(sp, "offset_residual_scale", 0.0))
        self.leg_residual_scale = float(getattr(sp, "leg_residual_scale", 0.0))
        self.action_target_overshoot_scale = float(getattr(sp, "v2_action_target_overshoot_scale", 2.2))

        base.defer_reset = True

        self.stage2a_actor = stage2a_actor.to(self.device).eval()
        self.stage2b_actor = stage2b_actor.to(self.device).eval()
        self.residual_actor = residual_actor.to(self.device).eval() if residual_actor is not None else None
        for p in self.stage2a_actor.parameters():
            p.requires_grad_(False)
        for p in self.stage2b_actor.parameters():
            p.requires_grad_(False)
        if self.residual_actor is not None:
            for p in self.residual_actor.parameters():
                p.requires_grad_(False)
        self.baseline = (baseline or RuleTacticalBaseline()).to(self.device).eval()
        self.live_policy = live_policy

        if pool is not None:
            self.pool = pool
        else:
            self.pool = PFSPOpponentPool(
                self.court_count,
                self.device,
                initial_phase=str(getattr(sp, "initial_phase", "auto")),
                promote_win_rate=float(getattr(sp, "promote_win_rate", 0.65)),
                min_warmup_rallies=int(getattr(sp, "min_warmup_rallies", 30000)),
                promote_max_serve_fault=float(getattr(sp, "promote_max_serve_fault", 0.02)),
                promote_max_fall_rate=float(getattr(sp, "promote_max_fall_rate", 0.05)),
                promote_min_rally_hits=float(getattr(sp, "promote_min_rally_hits", 1.5)),
                frac_self=float(getattr(sp, "frac_self", 0.50)),
                frac_hist=float(getattr(sp, "frac_hist", 0.30)),
                frac_base=float(getattr(sp, "frac_base", 0.20)),
                selfplay_ramp_rallies=0 if self.both_sides_selfplay else None,
                max_snapshots=int(getattr(sp, "max_snapshots", 20)),
                pfsp_power=float(getattr(sp, "pfsp_power", 2.0)),
                pfsp_floor=float(getattr(sp, "pfsp_floor", 0.05)),
                actor_out_dim=self.num_actions,
            )

        self.num_envs = (
            2 * self.pool.n_self + (self.court_count - self.pool.n_self)
            if self.both_sides_selfplay
            else self.court_count
        )
        self.max_episode_length = max(1, int(base.max_episode_length) // max(self.macro_steps, 1))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._robots = base._robots
        self._shuttle = base._shuttle
        self._waist_ids = tuple(int(r.find_bodies("Waist")[0][0]) for r in self._robots)
        self._sweet_ids = tuple(int(r.find_bodies("racket_sweet_spot")[0][0]) for r in self._robots)
        self._racket_ids = tuple(int(r.find_bodies("racket_link")[0][0]) for r in self._robots)
        self._foot_ids = tuple(r.find_bodies(list(FEET), preserve_order=True)[0] for r in self._robots)

        self._contracts: list[V2ActionContract] = []
        for robot in self._robots:
            if tuple(robot.joint_names) != OFFICIAL_T1_JOINT_NAMES:
                raise ValueError(f"Articulation joint order mismatch: {robot.joint_names}")
            limits = robot.data.joint_pos_limits[0]
            self._contracts.append(
                V2ActionContract(
                    default_q=robot.data.default_joint_pos[0].clone().to(self.device),
                    hard_lower=limits[:, 0].clone().to(self.device),
                    hard_upper=limits[:, 1].clone().to(self.device),
                    target_overshoot_scale=self.action_target_overshoot_scale,
                ).to(self.device)
            )

        self.leg_idx = self._contracts[0].leg_idx
        self.upper_idx = self._contracts[0].upper_idx

        # Per-side 50 Hz history & shot-latch buffers (exact match to Stage4V2HierarchicalPolicy)
        self._a_leg = [torch.zeros((self.court_count, NUM_LEG_JOINTS), device=self.device) for _ in range(2)]
        self._a_2b = [torch.zeros((self.court_count, STAGE2B_ACTION_DIM), device=self.device) for _ in range(2)]
        self._leg_hist = [LegHistoryBuffer(self.court_count, self.device) for _ in range(2)]
        self._upper_hist = [UpperHistoryBuffer(self.court_count, self.device) for _ in range(2)]
        self._tactical_hist = [TacticalHistory(self.court_count, self.device) for _ in range(2)]

        self._shot_was_active = [torch.zeros(self.court_count, dtype=torch.bool, device=self.device) for _ in range(2)]
        self._shot_has_contact = [torch.zeros(self.court_count, dtype=torch.bool, device=self.device) for _ in range(2)]
        self._shot_latched = [torch.zeros(self.court_count, dtype=torch.bool, device=self.device) for _ in range(2)]
        self._shot_req_face = [torch.zeros(self.court_count, dtype=torch.int8, device=self.device) for _ in range(2)]
        self._latched_target = [torch.zeros((self.court_count, 2), device=self.device) for _ in range(2)]
        self._latched_arc = [torch.zeros(self.court_count, device=self.device) for _ in range(2)]
        self._prev_ball_vel = [torch.zeros((self.court_count, 3), device=self.device) for _ in range(2)]

        # Per-rally bookkeeping
        self._prev_u_hl = torch.zeros((self.court_count, 2, self.num_actions), device=self.device)
        self._has_prev_hl = torch.zeros(self.court_count, dtype=torch.bool, device=self.device)
        self._fall_penalized = torch.zeros((self.court_count, 2), dtype=torch.bool, device=self.device)
        self._cross_count = torch.zeros((self.court_count, 2), dtype=torch.long, device=self.device)
        self._hl_obs_sides = [torch.zeros((self.court_count, OL.HL_DIM), device=self.device) for _ in range(2)]
        self._tout_latched_obs_sides = [torch.zeros((self.court_count, OL.HL_DIM), device=self.device) for _ in range(2)]

        self.current_iteration: int = 0
        self._last_macro_steps: int = self.macro_steps
        self._all_court_ids = torch.arange(self.court_count, dtype=torch.long, device=self.device)
        self._cached_learner_obs: TensorDict | None = None
        self.last_done_stats: dict[str, torch.Tensor] = {}

        self.reset()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def cfg(self):
        return self.unwrapped.cfg

    def seed(self, seed: int = -1) -> int:
        return self.unwrapped.seed(seed)

    def set_live_policy(self, policy: Any) -> None:
        self.live_policy = policy

    def set_macro_steps_range(self, min_steps: int, max_steps: int) -> None:
        self.macro_steps_min = max(1, int(min_steps))
        self.macro_steps_max = max(self.macro_steps_min, int(max_steps))

    def on_iteration_end(
        self,
        iteration: int,
        policy: Any,
        *,
        archive_interval: int = 25,
        archive_min_interval: int = 8,
        archive_win_rate: float = 0.65,
    ) -> None:
        self.current_iteration = int(iteration)
        self.live_policy = policy
        win_h_before = self.pool.ema_win_hist
        entry, reason = self.pool.maybe_archive_snapshot(
            policy.actor,
            iteration=iteration,
            min_interval=archive_min_interval,
            max_interval=archive_interval,
            win_rate_thresh=archive_win_rate,
        )
        if entry is not None:
            print(
                f"[PFSP-V2] Archived snapshot '{entry.tag}' [{reason}] (pool_size={self.pool.num_active_snapshots}, "
                f"win_base={self.pool.ema_win_base:.3f}, win_hist={win_h_before:.3f})",
                flush=True,
            )

    def _current_cross_bonus(self) -> float:
        if self.early_cross_bonus <= 0.0 or self.early_cross_anneal_iters <= 0:
            return 0.0
        frac = max(0.0, 1.0 - float(self.current_iteration) / float(self.early_cross_anneal_iters))
        return self.early_cross_bonus * frac

    def _env_origins(self) -> torch.Tensor:
        return self.unwrapped.scene.env_origins

    def _canonical_frames_both(self):
        origins = self._env_origins()
        r0 = self._robots[0].data
        r1 = self._robots[1].data
        sh = self._shuttle.data

        p0 = r0.root_pos_w - origins
        v0 = r0.root_lin_vel_w
        y0 = yaw_from_quat(r0.root_quat_w)
        p1 = r1.root_pos_w - origins
        v1 = r1.root_lin_vel_w
        y1 = yaw_from_quat(r1.root_quat_w)
        bp = sh.root_pos_w - origins
        bv = sh.root_lin_vel_w

        f_r0_s0 = pack_agent_frame_7d(p0, v0, wrap_to_pi(y0), r0.projected_gravity_b)
        f_r1_s0 = pack_agent_frame_7d(p1, v1, wrap_to_pi(y1), r1.projected_gravity_b)
        f_b_s0 = pack_ball_frame_6d(bp, bv)

        neg7 = torch.tensor((-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0), device=self.device, dtype=f_r0_s0.dtype)
        neg6 = torch.tensor((-1.0, -1.0, 1.0, -1.0, -1.0, 1.0), device=self.device, dtype=f_b_s0.dtype)
        return (f_r0_s0, f_r1_s0, f_b_s0), (f_r1_s0 * neg7, f_r0_s0 * neg7, f_b_s0 * neg6)

    def _compute_side_hl(self, side: int) -> torch.Tensor:
        origins = self._env_origins()
        sh = self._shuttle.data
        bp = canonicalize_pos(sh.root_pos_w - origins, side)
        bv = canonicalize_vel(sh.root_lin_vel_w, side)
        flags = BS.compute_ball_flags(bp, bv)
        preview = BS.preview_ball_trajectory_fast(bp, bv)
        return build_stage3_hl_obs(self._tactical_hist[side], preview, *flags)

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
        """Run frozen Stage 2B -> Stage 2A -> V2ActionContract for both sides in batched GPU passes."""
        origins = self._env_origins()
        sh = self._shuttle.data
        hl_cmds = ((tgt0, arc0, home0), (tgt1, arc1, home1))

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

            # Triton-accelerated GPU multi-height intercepts + exact should_hit OOB/net-fault gate
            decision = solve_shuttle_decision_fast(ball_pos, ball_vel, dt=0.02, max_steps=125)
            is_serve = decision["is_serve"]
            should_hit_raw = decision["should_hit"]
            land_xy = decision["land_xy"]
            t_land = decision["t_land"]

            incoming_counts += decision["incoming"].float().sum()
            oob_leave_counts += (decision["incoming"] & (~should_hit_raw)).float().sum()

            # Detect own contact from kinematics (identical to Stage4V2HierarchicalPolicy)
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

            # Compute 4-height intercepts strictly for active striking courts
            intercepts_feat = torch.zeros((self.court_count, len(INTERCEPT_HEIGHTS_2B) * 5), device=self.device)
            anchor_xy = home_xy.clone()
            anchor_t = torch.full((self.court_count,), 2.5, device=self.device)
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
                anchor_xy[ids] = anc
                anchor_t[ids] = at

            # Required face (+1 FH, -1 BH; serves use +1 FH to match stage2b_env.py)
            newly_active = should_hit & (~self._shot_was_active[side])
            if newly_active.any():
                rel_p = world_to_heading(anchor_xy - pelvis_pos[:, :2], pelvis_yaw)
                face_auto = torch.where(rel_p[:, 1] <= 0.0, 1, -1).to(torch.int8)
                face_new = torch.where(is_serve, torch.ones_like(face_auto), face_auto)
                self._shot_req_face[side] = torch.where(newly_active, face_new, self._shot_req_face[side])
            self._shot_req_face[side] = torch.where(
                i_non_strike, torch.zeros_like(self._shot_req_face[side]), self._shot_req_face[side]
            )

            # 0.28 s end-phase command latch
            entering = should_hit & (~self._shot_latched[side]) & (anchor_t <= self.latch_time_s)
            self._latched_target[side] = torch.where(entering.unsqueeze(-1), hl_target, self._latched_target[side])
            self._latched_arc[side] = torch.where(entering, hl_arc, self._latched_arc[side])
            self._shot_latched[side] = (self._shot_latched[side] | entering) & should_hit
            self._shot_was_active[side].copy_(should_hit)

            eff_target = torch.where(self._shot_latched[side].unsqueeze(-1), self._latched_target[side], hl_target)
            eff_arc = torch.where(self._shot_latched[side], self._latched_arc[side], hl_arc)

            # Speed-gated g_ready
            pos_err = (home_xy - pelvis_pos[:, :2]).norm(dim=-1)
            yaw_err = wrap_to_pi(-pelvis_yaw).abs()
            speed_xy = pelvis_vel[:, :2].norm(dim=-1)
            g_ready = compute_ready_gate(i_non_strike.float(), pos_err, yaw_err, speed=speed_xy)

            q_rel_ready = data.joint_pos - contract.q_ready
            obs_2b = build_stage2b_actor_obs(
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
                intercepts_4h=intercepts_feat,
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
            obs_2b_sides.append(obs_2b)
            side_cache.append(
                {
                    "root_z_local": root_z_local,
                    "pelvis_pos": pelvis_pos,
                    "pelvis_vel": pelvis_vel,
                    "pelvis_yaw": pelvis_yaw,
                    "q_rel_ready": q_rel_ready,
                    "home_xy": home_xy,
                    "anchor_xy": anchor_xy,
                    "is_serve": is_serve,
                    "i_non_strike": i_non_strike,
                    "g_ready": g_ready,
                }
            )

        # Batched Stage 2B (+ optional dual-frozen Stage 2C residual adapter) inference for both sides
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

            delta_xy, delta_yaw, h_target = decode_stage2b_offset(
                a_2b_both[side][:, 9:13],
                max_xy=self.offset_max_xy,
                max_yaw=self.offset_max_yaw,
                h_min=self.offset_h_min,
                h_max=self.offset_h_max,
                non_strike_mask=sc["i_non_strike"],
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

        # Batched Stage 2A inference for both sides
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

    def _reset_wrapper_buffers(self, court_ids: torch.Tensor) -> None:
        if len(court_ids) == 0:
            return
        self.pool.assign_on_reset(court_ids)
        frames_both = self._canonical_frames_both()
        sh_vel = self._shuttle.data.root_lin_vel_w[court_ids]
        for side in (0, 1):
            robot = self._robots[side]
            c = self._contracts[side]
            q_rel_ready = robot.data.joint_pos[court_ids] - c.q_ready
            self._a_leg[side][court_ids] = 0.0
            self._a_2b[side][court_ids] = 0.0
            self._leg_hist[side].reset(court_ids, q_rel_ready[:, self.leg_idx])
            self._upper_hist[side].reset(court_ids, q_rel_ready[:, self.upper_idx])
            self._shot_was_active[side][court_ids] = False
            self._shot_has_contact[side][court_ids] = False
            self._shot_latched[side][court_ids] = False
            self._shot_req_face[side][court_ids] = 0
            self._latched_target[side][court_ids] = torch.tensor((3.5, 0.0), device=self.device)
            self._latched_arc[side][court_ids] = 0.0
            self._prev_ball_vel[side][court_ids] = canonicalize_vel(sh_vel, side)
            self_f, opp_f, ball_f = frames_both[side]
            self._tactical_hist[side].reset(court_ids, self_f[court_ids], opp_f[court_ids], ball_f[court_ids])
        self._prev_u_hl[court_ids] = 0.0
        self._has_prev_hl[court_ids] = False
        self._fall_penalized[court_ids] = False
        self._cross_count[court_ids] = 0

    def _refresh_hl_obs(self) -> TensorDict:
        for side in (0, 1):
            self._hl_obs_sides[side] = self._compute_side_hl(side)
        obs_learner = self._extract_learner_tensor(torch.stack((self._hl_obs_sides[0], self._hl_obs_sides[1]), dim=1))
        td = TensorDict({"policy": obs_learner, "critic": obs_learner}, batch_size=[self.num_envs])
        self._cached_learner_obs = td
        return td

    def _latch_timeout_obs(self, newly_tout: torch.Tensor) -> None:
        if not newly_tout.any():
            return
        for side in (0, 1):
            hl_obs = self._compute_side_hl(side)
            self._tout_latched_obs_sides[side] = torch.where(
                newly_tout.unsqueeze(-1), hl_obs, self._tout_latched_obs_sides[side]
            )

    def _terminal_obs_from_latch(self) -> dict[str, torch.Tensor]:
        obs_learner = self._extract_learner_tensor(
            torch.stack((self._tout_latched_obs_sides[0], self._tout_latched_obs_sides[1]), dim=1)
        )
        return {"policy": obs_learner.clone(), "critic": obs_learner.clone()}

    def _extract_learner_tensor(self, per_side: torch.Tensor) -> torch.Tensor:
        if not self.both_sides_selfplay:
            return per_side[self._all_court_ids, self.pool.learner_side]
        n_s = self.pool.n_self
        p0_self = per_side[:n_s, 0]
        p1_self = per_side[:n_s, 1]
        rest_ids = self._all_court_ids[n_s:]
        rest_learner = per_side[rest_ids, self.pool.learner_side[rest_ids]]
        return torch.cat((p0_self, p1_self, rest_learner), dim=0)

    def _route_hl_actions(self, learner_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        learner_actions = learner_actions.to(self.device)
        both = torch.zeros((self.court_count, 2, self.num_actions), device=self.device, dtype=learner_actions.dtype)
        if self.both_sides_selfplay:
            n_s = self.pool.n_self
            both[:n_s, 0] = learner_actions[:n_s]
            both[:n_s, 1] = learner_actions[n_s : 2 * n_s]
            rest_ids = self._all_court_ids[n_s:]
            l_side = self.pool.learner_side[rest_ids]
            o_side = 1 - l_side
            both[rest_ids, l_side] = learner_actions[2 * n_s :]
            opp_court_ids, opp_sides = rest_ids, o_side
        else:
            l_side = self.pool.learner_side
            o_side = 1 - l_side
            both[self._all_court_ids, l_side] = learner_actions
            opp_court_ids, opp_sides = self._all_court_ids, o_side

        if len(opp_court_ids) > 0:
            hl_stack = torch.stack((self._hl_obs_sides[0], self._hl_obs_sides[1]), dim=1)
            opp_obs = hl_stack[opp_court_ids, opp_sides]
            mtype = self.pool.match_type[opp_court_ids]
            opp_act = torch.zeros((len(opp_court_ids), self.num_actions), device=self.device, dtype=both.dtype)
            with torch.no_grad():
                m_base = mtype == MATCH_BASE
                if m_base.any():
                    b_courts = opp_court_ids[m_base]
                    opp_act[m_base] = self.baseline.act_raw(
                        opp_obs[m_base], style_ids=self.pool.baseline_style[b_courts], tie_sign=self.pool.tie_sign[b_courts]
                    )
                m_hist = mtype == MATCH_HIST
                if m_hist.any():
                    h_courts = opp_court_ids[m_hist]
                    opp_act[m_hist] = self.pool.act_historical(opp_obs[m_hist], self.pool.hist_slot[h_courts])
                m_self = mtype == MATCH_SELF
                if m_self.any():
                    if self.live_policy is not None:
                        sub_td = TensorDict({"policy": opp_obs[m_self]}, batch_size=[int(m_self.sum().item())])
                        opp_act[m_self] = self.live_policy.act(sub_td)
                    else:
                        s_courts = opp_court_ids[m_self]
                        opp_act[m_self] = self.baseline.act_raw(
                            opp_obs[m_self], style_ids=self.pool.baseline_style[s_courts], tie_sign=self.pool.tie_sign[s_courts]
                        )
            both[opp_court_ids, opp_sides] = opp_act
        return both[:, 0], both[:, 1]

    def get_observations(self) -> TensorDict:
        if self._cached_learner_obs is None:
            return self._refresh_hl_obs()
        return self._cached_learner_obs

    def reset(self):
        self.env.reset()
        self._reset_wrapper_buffers(self._all_court_ids)
        self.episode_length_buf.zero_()
        return self._refresh_hl_obs(), {}

    def step(self, actions: torch.Tensor):
        base = self.unwrapped
        raw_p0, raw_p1 = self._route_hl_actions(actions)

        tgt0, arc0, home0, _, u0 = decode_tactical_action(raw_p0)
        tgt1, arc1, home1, _, u1 = decode_tactical_action(raw_p1)
        u_now = torch.stack((u0, u1), dim=1)
        raw_now = torch.stack((raw_p0, raw_p1), dim=1)

        action_smooth = torch.zeros_like(raw_now[..., 0])
        action_saturation = torch.zeros_like(action_smooth)
        if self.action_smooth_coef != 0.0:
            # Penalize smoothness strictly on the active 5D placement/home command
            diff_sq = (u_now[..., :5] - self._prev_u_hl[..., :5]).square().sum(dim=-1)
            action_smooth = self.action_smooth_coef * diff_sq * self._has_prev_hl.float().unsqueeze(-1)
        if self.action_sat_coef != 0.0:
            excess = (raw_now[..., :5].abs() - self.action_sat_margin).clamp_min(0.0).square().sum(dim=-1)
            action_saturation = self.action_sat_coef * excess
        self._prev_u_hl.copy_(u_now)
        self._has_prev_hl.fill_(True)

        if self.macro_steps_min == self.macro_steps_max:
            n_sub = self.macro_steps_min
        else:
            n_sub = int(torch.randint(self.macro_steps_min, self.macro_steps_max + 1, (1,)).item())
        self._last_macro_steps = n_sub

        step_seconds = float(getattr(base, "step_dt", getattr(base, "dt", 0.02)))
        action_scale = step_seconds / REFERENCE_SECONDS
        action_cost = (action_smooth + action_saturation) * action_scale
        substep_rewards = torch.zeros((n_sub, self.court_count, 2), device=self.device)
        transition_steps = torch.full((self.court_count,), n_sub, dtype=torch.long, device=self.device)
        macro_done = torch.zeros(self.court_count, dtype=torch.bool, device=self.device)
        macro_timeout = torch.zeros(self.court_count, dtype=torch.bool, device=self.device)
        macro_winner = torch.full((self.court_count,), -1, dtype=torch.long, device=self.device)
        cross_bonus = self._current_cross_bonus()
        previous_cross = self._cross_count.clone()
        previous_fall = self._fall_penalized.clone()
        inc_total = torch.zeros(1, device=self.device)
        oob_leave_total = torch.zeros(1, device=self.device)

        for tick in range(n_sub):
            still_active = ~macro_done
            rew_sides = substep_rewards[tick]
            rew_sides.copy_(action_cost * still_active.unsqueeze(-1))
            origins = self._env_origins()
            prev_ball_x = self._shuttle.data.root_pos_w[:, 0] - origins[:, 0]

            a_sent_0, a_sent_1, inc_c, leave_c = self._step_v2_low_level_both(tgt0, arc0, home0, tgt1, arc1, home1)
            inc_total += inc_c
            oob_leave_total += leave_c

            _, _, terminated, truncated, _ = self.env.step(torch.cat((a_sent_0, a_sent_1), dim=-1))
            self._on_substep_post_sim(still_active, prev_ball_x, tgt0, arc0, tgt1, arc1, terminated)

            frames_both = self._canonical_frames_both()
            for side in (0, 1):
                self_f, opp_f, ball_f = frames_both[side]
                self._tactical_hist[side].push(self_f, opp_f, ball_f, active_mask=still_active)

            if cross_bonus > 0.0:
                curr_ball_x = self._shuttle.data.root_pos_w[:, 0] - origins[:, 0]
                for side in (0, 1):
                    crossed = (
                        (prev_ball_x <= 0.0) & (curr_ball_x > 0.0)
                        if side == 0
                        else (prev_ball_x >= 0.0) & (curr_ball_x < 0.0)
                    )
                    legal_cross = (
                        still_active
                        & crossed
                        & (~base.net_fault)
                        & (base.last_hitter == side)
                        & (self._cross_count[:, side] < self.early_cross_cap)
                    )
                    rew_sides[:, side] += cross_bonus * legal_cross.float()
                    self._cross_count[:, side] += legal_cross.long()

            for side in (0, 1):
                rdata = self._robots[side].data
                h_rel = rdata.root_pos_w[:, 2] - origins[:, 2]
                tilt = torch.acos((-rdata.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                fell = (
                    still_active
                    & (~self._fall_penalized[:, side])
                    & ((h_rel < self.fall_height_thresh) | (tilt > self.fall_tilt_rad))
                )
                rew_sides[:, side] += self.self_fall_penalty * fell.float()
                self._fall_penalized[:, side] |= fell

            newly_term = still_active & (base.rally_resolved | terminated)
            newly_tout = still_active & (~newly_term) & truncated
            newly_done = newly_term | newly_tout
            self._latch_timeout_obs(newly_tout)

            if newly_term.any():
                loser = base.rally_loser
                valid_res = newly_term & (loser >= 0) & (loser <= 1)
                if valid_res.any():
                    win_side = 1 - loser
                    macro_winner = torch.where(valid_res, win_side, macro_winner)
                    for side in (0, 1):
                        won = valid_res & (win_side == side)
                        lost = valid_res & (loser == side)
                        rew_sides[:, side] += self.win_reward * (won.float() - lost.float())
                        if self.serve_fault_extra_penalty > 0.0:
                            srv_flt_side = lost & (base.initial_hitter == side) & (~base.serve_legal[:, side])
                            rew_sides[:, side] -= self.serve_fault_extra_penalty * srv_flt_side.float()

            macro_timeout |= newly_tout
            transition_steps.masked_fill_(newly_done, tick + 1)
            macro_done |= newly_done

        self.episode_length_buf += 1
        learner_substep_rewards = self._extract_learner_tensor(substep_rewards.permute(1, 2, 0))
        learner_rew = learner_substep_rewards.sum(dim=-1)
        done_2 = macro_done.unsqueeze(-1).expand(-1, 2)
        tout_2 = macro_timeout.unsqueeze(-1).expand(-1, 2)
        learner_done = self._extract_learner_tensor(done_2).long()
        learner_tout = self._extract_learner_tensor(tout_2)
        self.episode_length_buf[learner_done.bool()] = 0

        learner_steps = self._extract_learner_tensor(transition_steps[:, None].expand(-1, 2))
        extras: dict[str, Any] = {
            "time_outs": learner_tout,
            "stage3_substep_rewards": learner_substep_rewards,
            "stage3_transition_steps": learner_steps,
            "stage3_step_seconds": step_seconds,
        }
        log = tactical_reward_log(
            self._extract_learner_tensor,
            learner_rew,
            transition_steps,
            learner_steps,
            step_seconds,
            action_smooth * action_scale,
            action_saturation * action_scale,
            (self._cross_count - previous_cross).float() * cross_bonus,
            (self._fall_penalized & ~previous_fall).float() * self.self_fall_penalty,
            macro_winner,
            self.win_reward,
        )
        if inc_total.item() > 0:
            log["SP/solver_oob_leave_frac"] = (oob_leave_total / inc_total.clamp_min(1.0)).squeeze(0)

        done_ids = macro_done.nonzero(as_tuple=False).squeeze(-1)
        self.last_done_stats = {}
        if len(done_ids) > 0:
            if macro_timeout.any():
                extras["terminal_obs"] = self._terminal_obs_from_latch()
            total_hits = base.hit_count[done_ids].sum(dim=-1).float()
            srv_flt = base.serve_height_fault[done_ids]
            dbl_flt = base.double_hit_fault[done_ids]
            server = base.initial_hitter[done_ids]
            srv_contact = base.serve_contact[done_ids, server]
            srv_legal = base.serve_legal[done_ids, server]
            learner_sides = self.pool.learner_side[done_ids]
            fall_sides = self._fall_penalized[done_ids]
            rows = torch.arange(len(done_ids), device=self.device)
            learner_fall = fall_sides[rows, learner_sides]
            self.last_done_stats = {
                "done_ids": done_ids,
                "winner": macro_winner[done_ids],
                "learner_side": learner_sides,
                "timeout": macro_timeout[done_ids],
                "hits": total_hits,
                "server": server,
                "serve_contact": srv_contact,
                "serve_legal": srv_legal,
                "serve_fault": srv_flt,
                "double_hit": dbl_flt,
                "fall": fall_sides.any(dim=-1),
                "learner_fall": learner_fall,
            }
            log["SP/rally_samples"] = float(len(done_ids))
            log["SP/mean_rally_hits"] = total_hits.mean()
            log["SP/serve_fault_rate"] = (~srv_legal).float().mean()
            log["SP/serve_height_fault_rate"] = srv_flt.float().mean()
            log["SP/serve_contact_rate"] = srv_contact.float().mean()
            log["SP/double_hit_rate"] = dbl_flt.float().mean()
            log["SP/net_fault_rate"] = base.net_fault[done_ids].float().mean()
            log["SP/out_fault_rate"] = base.out_fault[done_ids].float().mean()
            log["SP/timeout_rate"] = macro_timeout[done_ids].float().mean()
            log["SP/self_fall_rate"] = fall_sides.float().mean()
            log["SP/learner_self_fall_rate"] = learner_fall.float().mean()

            learner_serves = server == learner_sides
            learner_serve_fault_rate = None
            if learner_serves.any():
                learner_serve_fault_rate = float((~srv_legal[learner_serves]).float().mean())
                log["SP/learner_serve_fault_rate"] = learner_serve_fault_rate
            actor_promo = (
                self.live_policy.actor if self.live_policy is not None and hasattr(self.live_policy, "actor") else None
            )
            self.pool.record_outcomes(
                done_ids,
                macro_winner[done_ids],
                actor_for_promotion=actor_promo,
                iteration=self.current_iteration,
                serve_fault_rate=learner_serve_fault_rate,
                self_fall_rate=float(log["SP/learner_self_fall_rate"].item()),
                timed_out=macro_timeout[done_ids],
                mean_rally_hits=float(log["SP/mean_rally_hits"].item()),
            )
            has_rec = hasattr(base, "recorder_manager") and getattr(base, "_has_recorders", True)
            if has_rec:
                base.recorder_manager.record_pre_reset(done_ids)
            base._reset_idx(done_ids)
            if has_rec:
                base.recorder_manager.record_post_reset(done_ids)
            base.scene.write_data_to_sim()
            base.sim.forward()
            self._reset_wrapper_buffers(done_ids)

        log["SP/phase_selfplay"] = torch.tensor(float(self.pool.in_selfplay), device=self.device)
        log["SP/selfplay_ramp_progress"] = self.pool.selfplay_ramp_progress
        log["SP/nonbaseline_court_fraction"] = (self.pool.match_type != MATCH_BASE).float().mean()
        log["SP/win_vs_base"] = torch.tensor(self.pool.ema_win_base, device=self.device)
        log["SP/win_vs_hist"] = torch.tensor(self.pool.ema_win_hist, device=self.device)
        log["SP/timeout_ema"] = torch.tensor(self.pool.ema_timeout, device=self.device)
        log["SP/win_vs_self"] = torch.tensor(self.pool.ema_win_self, device=self.device)
        log["SP/pool_size"] = torch.tensor(float(self.pool.num_active_snapshots), device=self.device)
        log["SP/macro_steps"] = torch.tensor(float(n_sub), device=self.device)
        self._on_step_end(done_ids, macro_winner, macro_timeout, log)
        extras["log"] = log
        obs = self._refresh_hl_obs()
        return obs, learner_rew, learner_done, extras

    def _on_substep_post_sim(
        self,
        still_active: torch.Tensor,
        prev_ball_x: torch.Tensor,
        tgt0: torch.Tensor,
        arc0: torch.Tensor,
        tgt1: torch.Tensor,
        arc1: torch.Tensor,
        terminated: torch.Tensor,
    ) -> None:
        """Optional subclass hook executed immediately after each 50 Hz physics substep."""

    def _on_step_end(
        self,
        done_ids: torch.Tensor,
        macro_winner: torch.Tensor,
        macro_timeout: torch.Tensor,
        log: dict[str, Any],
    ) -> None:
        """Optional subclass hook executed once per macro-step before returning logs/obs."""
