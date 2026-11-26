"""Stage 3 synchronous Macro-Step, strictly On-Policy hierarchical PFSP self-play VecEnv (plan_ac.md §6.2).

Wraps :class:`DualAgentBadmintonEnv` (with ``defer_reset=True``) + a frozen Stage 2 50 Hz Actor
controller + :class:`RuleTacticalBaseline` + :class:`PFSPOpponentPool`:

* **Synchronous Macro-Step latching**: runs ``macro_steps`` (default 10 -> 5 Hz; configurable range
  for 5->50 Hz refresh jitter) 50 Hz low-level steps per high-level step. Any court whose rally
  resolves mid-macro-step latches its terminal reward and ``done=True`` immediately without resetting,
  then resets cleanly on the macro-step boundary — zero stale-action bleed into the next serve.
* **20 ms history clock**: ``ProprioHistory`` (low-level) and ``TacticalHistory`` (high-level) are
  pushed on EVERY 20 ms low-level step, guaranteeing bit-for-bit parity with 50 Hz ``eval-play``.
* **Strict On-Policy routing**: opponent sides (hardcoded baseline, historical PFSP snapshots, or
  mirrored opponent in single-side auto mode) run under ``torch.inference_mode()`` and NEVER enter
  PPO ``RolloutStorage``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from badmintonlab_game.skill.contract import NUM_JOINTS, world_to_heading, wrap_to_pi, yaw_from_quat

from . import ball_state as BS
from . import obs_layout as OL
from .action_contract import TRAIN_ACTION_SCALE, Be2eActionContract, action_overshoot_mask
from .pfsp_pool import MATCH_BASE, MATCH_HIST, MATCH_SELF, PFSPOpponentPool
from .stage3_returns import REFERENCE_SECONDS, tactical_reward_log
from .tactical import (
    TacticalHistory,
    build_stage3_hl_obs,
    canonicalize_pos,
    canonicalize_vel,
    canonicalize_yaw,
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
)
from .tactical_baseline import RuleTacticalBaseline


def _resolve_official_scale(joint_names: list[str], device: torch.device) -> torch.Tensor:
    """Resolve Booster T1 regex-keyed official ``T1_ACTION_SCALE`` lazily (Isaac-free import)."""
    import re

    out = torch.ones(len(joint_names), device=device, dtype=torch.float32)
    try:
        from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE
    except ModuleNotFoundError:
        return out
    compiled = [(re.compile(f"^{pat}$"), float(val)) for pat, val in T1_ACTION_SCALE.items()]
    for i, name in enumerate(joint_names):
        for rx, val in compiled:
            if rx.match(name):
                out[i] = val
    return out


def _quat_rotate_x(quat: torch.Tensor) -> torch.Tensor:
    """Rotate local ``+x`` unit vector ``(1, 0, 0)`` by quaternion ``(w, x, y, z)`` (pure PyTorch)."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        dim=-1,
    )


class SelfPlayHierarchicalVecEnv(VecEnv):
    """5 Hz (or jittered 5–50 Hz) 5D tactical RSL-RL ``VecEnv`` over a frozen 50 Hz Stage 2 chassis."""

    def __init__(
        self,
        env: Any,
        low_level_actor: nn.Module,
        *,
        selfplay_cfg: Any | None = None,
        baseline: RuleTacticalBaseline | None = None,
        pool: PFSPOpponentPool | None = None,
        live_policy: Any | None = None,
        train_action_scale: float = TRAIN_ACTION_SCALE,
    ) -> None:
        self.env = env
        base = env.unwrapped
        self.device = torch.device(base.device)
        self.court_count = int(base.num_envs)
        self.num_actions = OL.HL_ACT_DIM  # 6

        sp = selfplay_cfg if selfplay_cfg is not None else getattr(base.cfg, "selfplay", None)
        self.macro_steps = int(getattr(sp, "macro_steps", 10))
        self.macro_steps_min = int(getattr(sp, "macro_steps_min", self.macro_steps))
        self.macro_steps_max = int(getattr(sp, "macro_steps_max", self.macro_steps))
        self.win_reward = float(getattr(sp, "win_reward", 1.0))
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
        self.ll_action_target_overshoot_scale = float(getattr(sp, "ll_action_target_overshoot_scale", 1.5))

        # Force deferred reset on the underlying DualAgentBadmintonEnv so macro-steps stay synchronized
        base.defer_reset = True

        self.low_level_actor = low_level_actor.to(self.device).eval()
        for p in self.low_level_actor.parameters():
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

        if self.both_sides_selfplay and self.pool.selfplay_ramp_progress < 1.0:
            raise ValueError("both_sides_selfplay=True requires initial_phase='selfplay' (fixed 1.5N layout)")

        # Fixed on-policy learner batch size exposed to RSL-RL RolloutStorage
        self.num_envs = (
            2 * self.pool.n_self + (self.court_count - self.pool.n_self)
            if self.both_sides_selfplay
            else self.court_count
        )
        self.max_episode_length = max(1, int(base.max_episode_length) // max(self.macro_steps, 1))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Build per-side action contracts & body indices
        self._robots = base._robots
        self._shuttle = base._shuttle
        self._sweet_ids = tuple(int(r.find_bodies("racket_sweet_spot")[0][0]) for r in self._robots)
        self._racket_ids = tuple(int(r.find_bodies("racket_link")[0][0]) for r in self._robots)
        self._contracts: list[Be2eActionContract] = []
        for robot in self._robots:
            joint_names = list(robot.joint_names)
            scale = _resolve_official_scale(joint_names, self.device)
            limits = robot.data.soft_joint_pos_limits[0]
            self._contracts.append(
                Be2eActionContract(
                    robot.data.default_joint_pos[0].clone().to(self.device),
                    scale,
                    limits[:, 0].clone().to(self.device),
                    limits[:, 1].clone().to(self.device),
                    train_scale=train_action_scale,
                    target_overshoot_scale=self.ll_action_target_overshoot_scale,
                    overshoot_mask=action_overshoot_mask(joint_names),
                )
            )

        # 20 ms low-level proprioception & high-level tactical history buffers (one per side)
        self._a_sent = [
            torch.zeros((self.court_count, NUM_JOINTS), device=self.device),
            torch.zeros((self.court_count, NUM_JOINTS), device=self.device),
        ]
        self._stroke_side = [
            torch.zeros(self.court_count, dtype=torch.int8, device=self.device),
            torch.zeros(self.court_count, dtype=torch.int8, device=self.device),
        ]
        self._stroke_was_incoming = [
            torch.zeros(self.court_count, dtype=torch.bool, device=self.device),
            torch.zeros(self.court_count, dtype=torch.bool, device=self.device),
        ]
        self._proprio_hist = [
            OL.ProprioHistory(self.court_count, self.device),
            OL.ProprioHistory(self.court_count, self.device),
        ]
        self._tactical_hist = [
            TacticalHistory(self.court_count, self.device),
            TacticalHistory(self.court_count, self.device),
        ]

        # Per-rally bookkeeping (court-indexed, shape (N_courts, 2))
        self._prev_u_hl = torch.zeros((self.court_count, 2, self.num_actions), device=self.device)
        self._has_prev_hl = torch.zeros(self.court_count, dtype=torch.bool, device=self.device)
        self._fall_penalized = torch.zeros((self.court_count, 2), dtype=torch.bool, device=self.device)
        self._cross_count = torch.zeros((self.court_count, 2), dtype=torch.long, device=self.device)
        self._rally_step_count = torch.zeros(self.court_count, dtype=torch.long, device=self.device)
        self._hl_obs_sides = [
            torch.zeros((self.court_count, OL.HL_DIM), device=self.device),
            torch.zeros((self.court_count, OL.HL_DIM), device=self.device),
        ]
        # Per-court latch of the HL obs taken on the exact substep a court's rally timed out mid-macro-step
        # (see _refresh_hl_obs_for / the newly_tout handling in step()). Without this, terminal_obs for a
        # TerminalBootstrapPPO-bootstrapped timeout would be read once, globally, AFTER the whole n_sub-step
        # loop finishes -- by which point still-active courts (and the just-latched court's own opponent)
        # have kept moving, so the observation staleness depends on how many substeps were left in the
        # macro-step when the timeout actually happened (itself randomized via macro_steps_min/max).
        self._tout_latched_obs_sides = [
            torch.zeros((self.court_count, OL.HL_DIM), device=self.device),
            torch.zeros((self.court_count, OL.HL_DIM), device=self.device),
        ]

        # Schedule & diagnostics state
        self.current_iteration: int = 0
        self._last_macro_steps: int = self.macro_steps
        self._all_court_ids = torch.arange(self.court_count, dtype=torch.long, device=self.device)
        self._cached_learner_obs: TensorDict | None = None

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
        """Attach the live learner policy for self-vs-self opponent inference in single-side mode."""
        self.live_policy = policy

    def set_macro_steps_range(self, min_steps: int, max_steps: int) -> None:
        """Adjust per-step macro-step range (e.g. ``(1, 10)`` for 5–50 Hz jitter or ``(1, 1)`` for 50 Hz)."""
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
        """Update iteration counter and archive a frozen Actor snapshot when beating pool or at fallback cap."""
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
                f"[PFSP] Archived snapshot '{entry.tag}' [{reason}] (pool_size={self.pool.num_active_snapshots}, "
                f"win_base={self.pool.ema_win_base:.3f}, win_hist={win_h_before:.3f})",
                flush=True,
            )

    def _current_cross_bonus(self) -> float:
        if self.early_cross_bonus <= 0.0 or self.early_cross_anneal_iters <= 0:
            return 0.0
        frac = max(0.0, 1.0 - float(self.current_iteration) / float(self.early_cross_anneal_iters))
        return self.early_cross_bonus * frac

    # ------------------------------------------------------------------ Canonical state & obs builders
    def _env_origins(self) -> torch.Tensor:
        return self.unwrapped.scene.env_origins

    def _canonical_frames_both(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute canonical 20 ms frames for both sides in one pass (no duplicate yaw/trig work)."""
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

        # Side 0 canonical frames
        f_r0_s0 = pack_agent_frame_7d(p0, v0, wrap_to_pi(y0), r0.projected_gravity_b)
        f_r1_s0 = pack_agent_frame_7d(p1, v1, wrap_to_pi(y1), r1.projected_gravity_b)
        f_b_s0 = pack_ball_frame_6d(bp, bv)

        # Side 1 = exact 180-deg Z-rotation of (x, y, cos, sin, vx, vy), keeping z & tilt unchanged
        neg7 = torch.tensor((-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0), device=self.device, dtype=f_r0_s0.dtype)
        neg6 = torch.tensor((-1.0, -1.0, 1.0, -1.0, -1.0, 1.0), device=self.device, dtype=f_b_s0.dtype)
        f_r1_s1 = f_r1_s0 * neg7
        f_r0_s1 = f_r0_s0 * neg7
        f_b_s1 = f_b_s0 * neg6
        return (f_r0_s0, f_r1_s0, f_b_s0), (f_r1_s1, f_r0_s1, f_b_s1)

    def _compute_side_ball_only(
        self, side: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], tuple[torch.Tensor, ...]]:
        origins = self._env_origins()
        sh = self._shuttle.data
        ball_p = canonicalize_pos(sh.root_pos_w - origins, side)
        ball_v = canonicalize_vel(sh.root_lin_vel_w, side)
        flags = BS.compute_ball_flags(ball_p, ball_v)
        preview = BS.preview_ball_trajectory_fast(ball_p, ball_v)
        return ball_p, ball_v, preview, flags

    def _compute_side_ball_and_hl(
        self, side: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], tuple[torch.Tensor, ...], torch.Tensor]:
        ball_p, ball_v, preview, flags = self._compute_side_ball_only(side)
        hl_obs = build_stage3_hl_obs(self._tactical_hist[side], preview, *flags)
        return ball_p, ball_v, preview, flags, hl_obs

    def _build_low_level_obs(
        self,
        side: int,
        target_xy: torch.Tensor,
        shot_arc: torch.Tensor,
        home_xy: torch.Tensor,
        ball_p: torch.Tensor,
        ball_v: torch.Tensor,
        preview: dict[str, torch.Tensor],
        ball_inc: torch.Tensor,
        is_serve: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble exact 217-dim Stage 2 Actor observation for ``side`` (180-deg invariant)."""
        origins = self._env_origins()
        data = self._robots[side].data
        contract = self._contracts[side]

        root_canon = canonicalize_pos(data.root_pos_w - origins, side)
        yaw_w = yaw_from_quat(data.root_quat_w)
        yaw_canon = canonicalize_yaw(yaw_w, side)

        # Heading-frame vectors are mathematically invariant under 180-deg court Z-rotation!
        lin_vel_h = world_to_heading(data.root_lin_vel_w, yaw_w)
        sweet_id = self._sweet_ids[side]
        racket_id = self._racket_ids[side]
        racket_pos_h = world_to_heading(data.body_link_pos_w[:, sweet_id] - data.root_pos_w, yaw_w)
        racket_vel_h = world_to_heading(data.body_com_lin_vel_w[:, sweet_id], yaw_w)
        racket_normal_h = world_to_heading(_quat_rotate_x(data.body_link_quat_w[:, racket_id]), yaw_w)

        q_rel = data.joint_pos - contract.default_q
        hist = self._proprio_hist[side].fields()
        heading_err = wrap_to_pi(-yaw_canon)

        receiving = ball_inc & (~is_serve)
        newly_incoming = receiving & (~self._stroke_was_incoming[side])
        _, anchor_xy = BS.causal_intercept_anchor(preview)
        anchor_h = world_to_heading(anchor_xy - root_canon[:, :2], yaw_canon)
        internal_side = torch.where(anchor_h[:, 1] <= 0.0, -1, 1).to(torch.int8)
        self._stroke_side[side] = torch.where(newly_incoming, internal_side, self._stroke_side[side])
        self._stroke_was_incoming[side].copy_(receiving)
        req_stroke = -self._stroke_side[side].float()

        return OL.build_actor_obs(
            root_pos_court=root_canon,
            yaw=yaw_canon,
            gravity_b=data.projected_gravity_b,
            lin_vel_h=lin_vel_h,
            ang_vel_b=data.root_ang_vel_b,
            q_rel=q_rel,
            qd=data.joint_vel,
            last_a_sent=self._a_sent[side],
            hist1_q_rel=hist["hist1_q_rel"],
            hist1_a_sent=hist["hist1_a_sent"],
            hist2_q_rel=hist["hist2_q_rel"],
            hist2_a_sent=hist["hist2_a_sent"],
            racket_pos_h=racket_pos_h,
            racket_vel_h=racket_vel_h,
            racket_normal_h=racket_normal_h,
            ball_pos_court=ball_p,
            ball_vel_court=ball_v,
            preview=preview,
            home_pos_court=home_xy,
            home_heading_err=heading_err,
            target_landing_court=target_xy,
            shot_arc=shot_arc,
            ball_incoming=ball_inc,
            is_serve=is_serve,
            req_stroke=req_stroke,
        )

    def _reset_wrapper_buffers(self, court_ids: torch.Tensor) -> None:
        if len(court_ids) == 0:
            return
        self.pool.assign_on_reset(court_ids)
        frames_both = self._canonical_frames_both()
        for side in (0, 1):
            robot = self._robots[side]
            q_rel = robot.data.joint_pos[court_ids] - self._contracts[side].default_q
            zeros_a = torch.zeros_like(q_rel)
            self._a_sent[side][court_ids] = 0.0
            self._stroke_side[side][court_ids] = 0
            self._stroke_was_incoming[side][court_ids] = False
            self._proprio_hist[side].reset(court_ids, q_rel, zeros_a)
            self_f, opp_f, ball_f = frames_both[side]
            self._tactical_hist[side].reset(court_ids, self_f[court_ids], opp_f[court_ids], ball_f[court_ids])
        self._prev_u_hl[court_ids] = 0.0
        self._has_prev_hl[court_ids] = False
        self._fall_penalized[court_ids] = False
        self._cross_count[court_ids] = 0
        self._rally_step_count[court_ids] = 0

    def _refresh_hl_obs(self) -> TensorDict:
        for side in (0, 1):
            _, _, _, _, hl_obs = self._compute_side_ball_and_hl(side)
            self._hl_obs_sides[side] = hl_obs
        obs_learner = self._extract_learner_tensor(torch.stack((self._hl_obs_sides[0], self._hl_obs_sides[1]), dim=1))
        td = TensorDict({"policy": obs_learner, "critic": obs_learner}, batch_size=[self.num_envs])
        self._cached_learner_obs = td
        return td

    def _latch_timeout_obs(self, newly_tout: torch.Tensor) -> None:
        """Snapshot the HL obs for exactly the courts newly timed out on the CURRENT substep.

        Called from inside the macro-step substep loop, immediately after ``newly_tout`` is computed,
        so each timed-out court's bootstrap observation reflects the sim state at the instant it timed
        out rather than the state after the rest of the (randomized-length) macro-step has elapsed.
        """
        if not newly_tout.any():
            return
        for side in (0, 1):
            _, _, _, _, hl_obs = self._compute_side_ball_and_hl(side)
            self._tout_latched_obs_sides[side] = torch.where(
                newly_tout.unsqueeze(-1), hl_obs, self._tout_latched_obs_sides[side]
            )

    def _terminal_obs_from_latch(self) -> dict[str, torch.Tensor]:
        """Build the ``extras["terminal_obs"]`` dict from the per-substep timeout latch."""
        obs_learner = self._extract_learner_tensor(
            torch.stack((self._tout_latched_obs_sides[0], self._tout_latched_obs_sides[1]), dim=1)
        )
        return {"policy": obs_learner.clone(), "critic": obs_learner.clone()}

    # ------------------------------------------------------------------ Strict On-Policy learner routing
    def _extract_learner_tensor(self, per_side: torch.Tensor) -> torch.Tensor:
        """Select strictly on-policy learner entries from shape ``(N_courts, 2, ...)``."""
        if not self.both_sides_selfplay:
            return per_side[self._all_court_ids, self.pool.learner_side]
        n_s = self.pool.n_self
        p0_self = per_side[:n_s, 0]
        p1_self = per_side[:n_s, 1]
        rest_ids = self._all_court_ids[n_s:]
        rest_learner = per_side[rest_ids, self.pool.learner_side[rest_ids]]
        return torch.cat((p0_self, p1_self, rest_learner), dim=0)

    def _route_hl_actions(self, learner_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Combine on-policy learner actions with inference-only opponent actions into ``(a_p0, a_p1)``."""
        if learner_actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(
                f"Expected tactical actions {(self.num_envs, self.num_actions)}, got {tuple(learner_actions.shape)}"
            )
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
            opp_court_ids = rest_ids
            opp_sides = o_side
        else:
            l_side = self.pool.learner_side
            o_side = 1 - l_side
            both[self._all_court_ids, l_side] = learner_actions
            opp_court_ids = self._all_court_ids
            opp_sides = o_side

        # Evaluate inference-only opponents for ``opp_court_ids`` (never enters PPO storage!)
        if len(opp_court_ids) > 0:
            hl_stack = torch.stack((self._hl_obs_sides[0], self._hl_obs_sides[1]), dim=1)
            opp_obs = hl_stack[opp_court_ids, opp_sides]
            mtype = self.pool.match_type[opp_court_ids]
            opp_act = torch.zeros((len(opp_court_ids), self.num_actions), device=self.device, dtype=both.dtype)

            with torch.no_grad():
                # 1. Hardcoded multi-style rule baseline
                m_base = mtype == MATCH_BASE
                if m_base.any():
                    b_courts = opp_court_ids[m_base]
                    opp_act[m_base] = self.baseline.act_raw(
                        opp_obs[m_base],
                        style_ids=self.pool.baseline_style[b_courts],
                        tie_sign=self.pool.tie_sign[b_courts],
                    )
                # 2. Historical PFSP snapshots
                m_hist = mtype == MATCH_HIST
                if m_hist.any():
                    h_courts = opp_court_ids[m_hist]
                    opp_act[m_hist] = self.pool.act_historical(opp_obs[m_hist], self.pool.hist_slot[h_courts])
                # 3. Live latest policy opponent (single-side auto self-play mode)
                m_self = mtype == MATCH_SELF
                if m_self.any():
                    if self.live_policy is not None:
                        sub_td = TensorDict({"policy": opp_obs[m_self]}, batch_size=[int(m_self.sum().item())])
                        opp_act[m_self] = self.live_policy.act(sub_td)
                    else:
                        s_courts = opp_court_ids[m_self]
                        opp_act[m_self] = self.baseline.act_raw(
                            opp_obs[m_self],
                            style_ids=self.pool.baseline_style[s_courts],
                            tie_sign=self.pool.tie_sign[s_courts],
                        )
            both[opp_court_ids, opp_sides] = opp_act

        return both[:, 0], both[:, 1]

    # ------------------------------------------------------------------ VecEnv API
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

        # Decode bounded 6D tactical commands for both sides (held constant across the macro-step)
        tgt0, arc0, home0, inc_gate0, u0 = decode_tactical_action(raw_p0)
        tgt1, arc1, home1, inc_gate1, u1 = decode_tactical_action(raw_p1)
        u_now = torch.stack((u0, u1), dim=1)  # (N, 2, 6)
        raw_now = torch.stack((raw_p0, raw_p1), dim=1)

        action_smooth = torch.zeros_like(raw_now[..., 0])
        action_saturation = torch.zeros_like(action_smooth)
        if self.action_smooth_coef != 0.0:
            diff_sq = (u_now - self._prev_u_hl).square().sum(dim=-1)
            action_smooth = self.action_smooth_coef * diff_sq * self._has_prev_hl.float().unsqueeze(-1)
        if self.action_sat_coef != 0.0:
            excess = (raw_now.abs() - self.action_sat_margin).clamp_min(0.0).square().sum(dim=-1)
            action_saturation = self.action_sat_coef * excess
        self._prev_u_hl.copy_(u_now)
        self._has_prev_hl.fill_(True)

        # Determine number of 50 Hz steps in this synchronous macro-step (fixed 10 for 5 Hz, or jittered)
        if self.macro_steps_min == self.macro_steps_max:
            n_sub = self.macro_steps_min
        else:
            n_sub = int(torch.randint(self.macro_steps_min, self.macro_steps_max + 1, (1,)).item())
        self._last_macro_steps = n_sub

        # Action regularization coefficients are specified per 200 ms of holding the command.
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

        targets = ((tgt0, arc0, home0, inc_gate0), (tgt1, arc1, home1, inc_gate1))
        opp_inc_steps = torch.zeros(1, device=self.device)
        leave_steps = torch.zeros(1, device=self.device)

        for tick in range(n_sub):
            still_active = ~macro_done
            rew_sides = substep_rewards[tick]
            rew_sides.copy_(action_cost * still_active.unsqueeze(-1))
            origins = self._env_origins()
            prev_ball_x = self._shuttle.data.root_pos_w[:, 0] - origins[:, 0]

            # 1. Build 217-dim low-level obs & run frozen Stage 2 Actor for both players in ONE batched forward pass
            with torch.no_grad():
                ll_obs_pair: list[torch.Tensor] = []
                for side in (0, 1):
                    bp, bv, prev, flags = self._compute_side_ball_only(side)
                    # High-level strategy network gates whether to chase incoming opponent balls
                    # (own opening serve always executes; leaving an out-of-bounds ball sets inc=0 -> recover to home_pos)
                    inc_gate = targets[side][3]
                    eff_inc = (flags[0] & inc_gate) | flags[1]
                    opp_inc = still_active & flags[0] & (~flags[1])
                    opp_inc_steps += opp_inc.float().sum()
                    leave_steps += (opp_inc & (~inc_gate)).float().sum()
                    ll_obs = self._build_low_level_obs(
                        side, targets[side][0], targets[side][1], targets[side][2], bp, bv, prev, eff_inc, flags[1]
                    )
                    # Push pre-step (q_t, a_sent_{t-1}) before updating a_sent_t -> exact Stage 2 parity!
                    q_rel_pre = self._robots[side].data.joint_pos - self._contracts[side].default_q
                    self._proprio_hist[side].push(q_rel_pre, self._a_sent[side])
                    ll_obs_pair.append(ll_obs)
                a_raw_both = self.low_level_actor(torch.cat(ll_obs_pair, dim=0))
                a_raw_0, a_raw_1 = a_raw_both.split(self.court_count, dim=0)
                _, a_sent_0, _ = self._contracts[0](a_raw_0)
                _, a_sent_1, _ = self._contracts[1](a_raw_1)
                self._a_sent[0].copy_(a_sent_0)
                self._a_sent[1].copy_(a_sent_1)

            # 2. Step DualAgentBadmintonEnv (defer_reset=True keeps resolved courts frozen until macro boundary)
            env_action = torch.cat((a_sent_0, a_sent_1), dim=-1)
            _, _, terminated, truncated, _ = self.env.step(env_action)

            # 3. Push 20 ms high-level tactical history on EVERY 50 Hz step (only for still-active courts)
            frames_both = self._canonical_frames_both()
            for side in (0, 1):
                self_f, opp_f, ball_f = frames_both[side]
                self._tactical_hist[side].push(self_f, opp_f, ball_f, active_mask=still_active)

            # 4. Accumulate rewards strictly for courts not yet latched as done
            # (a) Optional early-training net-cross shaping (capped at 3/rally & annealed to 0)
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

            # (b) One-shot self-fall event. Detection is ALWAYS enabled for acceptance/training metrics;
            # self_fall_penalty controls only the reward, never whether the fall is observed. Falling
            # does NOT terminate the rally, matching official eval-play rules.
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

            # (c) Latch terminal rally outcome on first substep it resolves (never double-counted!)
            newly_term = still_active & (base.rally_resolved | terminated)
            newly_tout = still_active & (~newly_term) & truncated
            newly_done = newly_term | newly_tout

            # Snapshot the HL obs for courts timing out on THIS substep, before any later substep in
            # this macro-step moves the sim state further (see _latch_timeout_obs docstring).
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

            macro_timeout |= newly_tout
            transition_steps.masked_fill_(newly_done, tick + 1)
            macro_done |= newly_done

        self._rally_step_count += 1
        self.episode_length_buf += 1

        # Extract strictly on-policy learner rewards, dones, and timeouts BEFORE reset re-randomizes learner_side!
        learner_substep_rewards = self._extract_learner_tensor(substep_rewards.permute(1, 2, 0))
        learner_rew = learner_substep_rewards.sum(dim=-1)
        done_2 = macro_done.unsqueeze(-1).expand(-1, 2)
        tout_2 = macro_timeout.unsqueeze(-1).expand(-1, 2)
        learner_done = self._extract_learner_tensor(done_2).long()
        learner_tout = self._extract_learner_tensor(tout_2)
        self.episode_length_buf[learner_done.bool()] = 0

        # Synchronous macro-step boundary reset & telemetry logging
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
        done_ids = macro_done.nonzero(as_tuple=False).squeeze(-1)
        self.last_done_stats: dict[str, torch.Tensor] = {}

        if len(done_ids) > 0:
            if macro_timeout.any():
                # Build pre-reset observations from the per-substep timeout latch, NOT a fresh
                # _refresh_hl_obs() here -- by this point every still-active court (and the opponent
                # of a court that timed out early in the loop) has kept advancing for the remaining
                # substeps of this macro-step, so a fresh read would be stale by an amount that
                # depends on macro_steps_min/max jitter. See _latch_timeout_obs().
                extras["terminal_obs"] = self._terminal_obs_from_latch()

            # Collect rally diagnostics BEFORE resetting DualAgentBadmintonEnv. Serve legality is a
            # completed opening-shot event (valid return or in-bounds receiver-half landing), not
            # merely the absence of a high-serve fault.
            total_hits = base.hit_count[done_ids].sum(dim=-1).float()
            srv_flt = base.serve_height_fault[done_ids]
            dbl_flt = base.double_hit_fault[done_ids]
            server = base.initial_hitter[done_ids]
            srv_contact = base.serve_contact[done_ids, server]
            srv_legal = base.serve_legal[done_ids, server]
            learner_sides = self.pool.learner_side[done_ids]
            fall_sides = self._fall_penalized[done_ids]
            fall_any = fall_sides.any(dim=-1)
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
                "fall": fall_any,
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

            # Update PFSP win-rate EMAs & check automatic warmup -> self-play promotion!
            learner_serves = server == learner_sides
            log["SP/learner_serve_attempts"] = learner_serves.sum()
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

            # Reset underlying physics courts + wrapper buffers cleanly at macro boundary
            has_rec = hasattr(base, "recorder_manager") and getattr(base, "_has_recorders", True)
            if has_rec:
                base.recorder_manager.record_pre_reset(done_ids)
            base._reset_idx(done_ids)
            if has_rec:
                base.recorder_manager.record_post_reset(done_ids)
            self._reset_wrapper_buffers(done_ids)

            obs_td = self._refresh_hl_obs()
        else:
            obs_td = self._refresh_hl_obs()

        # Always report PFSP & cadence metrics
        log["SP/phase_selfplay"] = torch.tensor(float(self.pool.in_selfplay), device=self.device)
        log["SP/selfplay_ramp_progress"] = self.pool.selfplay_ramp_progress
        log["SP/nonbaseline_court_fraction"] = (self.pool.match_type != MATCH_BASE).float().mean()
        log["SP/win_vs_base"] = torch.tensor(self.pool.ema_win_base, device=self.device)
        log["SP/win_vs_hist"] = torch.tensor(self.pool.ema_win_hist, device=self.device)
        log["SP/timeout_ema"] = torch.tensor(self.pool.ema_timeout, device=self.device)
        log["SP/win_vs_self"] = torch.tensor(self.pool.ema_win_self, device=self.device)
        log["SP/pool_size"] = torch.tensor(float(self.pool.num_active_snapshots), device=self.device)
        log["SP/macro_steps"] = torch.tensor(float(self._last_macro_steps), device=self.device)
        if float(opp_inc_steps.item()) > 0.0:
            log["SP/leave_rate"] = (leave_steps / opp_inc_steps).squeeze(0)
        extras["log"] = log

        return obs_td, learner_rew, learner_done, extras

    def close(self):
        return self.env.close()
