"""Pure-GPU calibrated surrogate tactical self-play arena for 100x-speed Stage 3 pretraining.

Eliminates PhysX overhead during initial tactical AlphaGo pretraining while preserving a
**100% bit-identical interface** with the real 1 ms PhysX ``T1-Be2e-SelfPlay-v0`` environment:

* Exact same 76-dim stateless tactical observation (20 ms ``TacticalHistory`` + Triton RK4
  ballistic preview + ``compute_ball_flags``).
* Exact same 6D smooth-``tanh`` tactical action contract (``target_x, target_y, shot_arc,
  home_x, home_y, intercept_logit``), ``RuleTacticalBaseline`` (all 8 styles), and ``PFSPOpponentPool``.
* Exact official shuttle aerodynamics (RK4 drag + gravity) and exact official ``assets/court.py``
  net-clearance & out-of-bounds geometry (zero fake fault rules).
* Second-order constrained 2D humanoid chassis kinematics & stress-dependent landing/arc error
  calibrated directly to the frozen Stage 2 ``model_200.pt`` 1 ms evaluation telemetry.
* Checkpoints (``model_N.pt`` + versioned ``pfsp_pool_N.pt``) load seamlessly into real 1 ms PhysX
  ``train_stage3.py --resume`` for final 100–150 iter real-physics adaptation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from . import ball_feeder as BF
from . import ball_state as BS
from . import obs_layout as OL
from .pfsp_pool import MATCH_BASE, MATCH_HIST, MATCH_SELF, PFSPOpponentPool
from .stage3_returns import REFERENCE_SECONDS, tactical_reward_log
from .tactical import (
    TacticalHistory,
    build_stage3_hl_obs,
    decode_tactical_action,
    pack_agent_frame_7d,
    pack_ball_frame_6d,
    wrap_to_pi,
)
from .tactical_baseline import RuleTacticalBaseline


@dataclass
class SurrogateChassisCfg:
    """Calibrated Booster T1 ``model_200.pt`` chassis kinematics & shot-error parameters."""

    # Per-episode randomized locomotion limits (keeps tactical brain robust across speeds)
    v_max_range: tuple[float, float] = (2.10, 2.55)
    a_max_range: tuple[float, float] = (4.80, 6.40)
    kp_pos: float = 4.2
    kd_vel: float = 2.6
    # Post-swing recoil recovery window (enables realistic wrong-footing / "打回头球")
    recover_duration_s: float = 0.22
    recover_accel_scale: float = 0.30
    recover_vmax_scale: float = 0.55
    # Contact reachability & hitting window (matching Stage 2 sweet-spot reach)
    comfort_reach_m: float = 0.52
    max_reach_m: float = 0.74
    hit_z_high: float = 1.32
    hit_z_low: float = 0.65
    serve_hit_z: float = 1.00
    base_miss_prob: float = 0.015
    stretch_miss_prob: float = 0.28
    serve_high_fault_prob: float = 0.0039  # exact model_200.pt measured rate
    # Stress-dependent execution accuracy (calibrated to model_200.pt 0.29 m median err, 1.13 m arc sep,
    # and real 1 ms PhysX corner duel fault rates: net ~4-8%, out ~10-16%)
    base_land_err_std_m: float = 0.28
    stress_land_err_std_m: float = 0.70
    mishit_prob: float = 0.14
    mishit_err_mult: float = 2.65
    serve_land_err_std_m: float = 0.24
    net_z_low_arc: float = 1.72  # shot_arc = -1 (aggressive flat drive / tight net drop: ~18 cm clearance)
    net_z_high_arc: float = 3.10  # shot_arc = +1 (high clear / defensive lob)
    base_net_z_std_m: float = 0.16
    stress_net_z_std_m: float = 0.28
    stress_net_z_droop_m: float = 0.24
    # Fall probability (0.59% normal, rising on extreme lunges)
    base_fall_prob: float = 0.005
    stretch_fall_prob: float = 0.045


@dataclass
class FastSelfPlayCfg:
    """Knobs matching :class:`Be2eSelfPlayCfg` for drop-in Stage 3 parity."""

    num_courts: int = 32768
    episode_length_s: float = 25.0
    dt: float = 0.02
    macro_steps: int = 10
    macro_steps_min: int = 10
    macro_steps_max: int = 10
    win_reward: float = 1.0
    self_fall_penalty: float = -0.15
    early_cross_bonus: float = 0.03
    early_cross_cap: int = 3
    early_cross_anneal_iters: int = 100
    action_smooth_coef: float = -0.02
    action_sat_coef: float = -0.002
    action_sat_margin: float = 2.2
    initial_phase: str = "auto"
    promote_win_rate: float = 0.65
    min_warmup_rallies: int = 30000
    promote_max_serve_fault: float = 0.02
    promote_max_fall_rate: float = 0.05
    promote_min_rally_hits: float = 1.5
    frac_self: float = 0.50
    frac_hist: float = 0.30
    frac_base: float = 0.20
    max_snapshots: int = 20
    pfsp_power: float = 2.0
    pfsp_floor: float = 0.05
    both_sides_selfplay: bool = False


@torch.jit.script
def _rk4_ball_20ms(pos: torch.Tensor, vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance shuttlecock 20 ms via two exact 10 ms RK4 substeps (error < 1e-6 m vs 1 ms official)."""
    drag = 0.00110 / 0.00519
    g = -9.81
    dt = 0.01
    p = pos
    v = vel
    for _ in range(2):
        s1 = torch.linalg.norm(v, dim=-1, keepdim=True)
        k1 = -drag * s1 * v
        k1[:, 2] = k1[:, 2] + g

        v2 = v + 0.5 * dt * k1
        s2 = torch.linalg.norm(v2, dim=-1, keepdim=True)
        k2 = -drag * s2 * v2
        k2[:, 2] = k2[:, 2] + g

        v3 = v + 0.5 * dt * k2
        s3 = torch.linalg.norm(v3, dim=-1, keepdim=True)
        k3 = -drag * s3 * v3
        k3[:, 2] = k3[:, 2] + g

        v4 = v + dt * k3
        s4 = torch.linalg.norm(v4, dim=-1, keepdim=True)
        k4 = -drag * s4 * v4
        k4[:, 2] = k4[:, 2] + g

        p = p + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v = v + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return p, v


@torch.jit.script
def _step_chassis_2d(
    pos_xy: torch.Tensor,
    vel_xy: torch.Tensor,
    goal_xy: torch.Tensor,
    recover_t: torch.Tensor,
    v_max: torch.Tensor,
    a_max: torch.Tensor,
    side_sign: float,
    dt: float,
    kp: float,
    kd: float,
    rec_a_scale: float,
    rec_v_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Constrained 2D humanoid locomotion step with recoil damping & court net-wall clamp."""
    in_rec = recover_t > 0.0
    vm = torch.where(in_rec, v_max * rec_v_scale, v_max)
    am = torch.where(in_rec, a_max * rec_a_scale, a_max)

    err = goal_xy - pos_xy
    dist = torch.linalg.norm(err, dim=-1, keepdim=True).clamp_min(1e-6)
    # Smooth braking profile into target point
    des_speed = torch.minimum(vm.unsqueeze(-1), kp * dist)
    des_vel = err * (des_speed / dist)
    acc = (des_vel - vel_xy) * kd
    acc_norm = torch.linalg.norm(acc, dim=-1, keepdim=True).clamp_min(1e-6)
    acc = acc * torch.minimum(torch.ones_like(acc_norm), am.unsqueeze(-1) / acc_norm)

    new_vel = vel_xy + acc * dt
    spd = torch.linalg.norm(new_vel, dim=-1, keepdim=True).clamp_min(1e-6)
    new_vel = new_vel * torch.minimum(torch.ones_like(spd), vm.unsqueeze(-1) / spd)
    new_pos = pos_xy + new_vel * dt

    # Keep inside own court half & away from the physical net barrier
    if side_sign < 0.0:
        new_pos_x = new_pos[:, 0].clamp(-6.60, -0.38)
    else:
        new_pos_x = new_pos[:, 0].clamp(0.38, 6.60)
    new_pos_y = new_pos[:, 1].clamp(-2.85, 2.85)
    new_pos = torch.stack((new_pos_x, new_pos_y), dim=-1)
    new_rec = (recover_t - dt).clamp_min(0.0)
    tilt = (0.045 * torch.linalg.norm(acc, dim=-1)).clamp(0.0, 0.35)
    return new_pos, new_vel, new_rec, tilt


@torch.jit.script
def _eval_court_rules_20ms(
    prev_p: torch.Tensor,
    curr_p: torch.Tensor,
    rally_resolved: torch.Tensor,
    last_hitter: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact official assets/court.py net-fault, out-of-bounds, and landing checks over 20 ms."""
    landed = curr_p[:, 2] <= 0.03
    dx_prev = prev_p[:, 0]
    dx_curr = curr_p[:, 0]
    crossed_x = ((dx_prev < 0.0) & (dx_curr >= 0.0)) | ((dx_prev > 0.0) & (dx_curr <= 0.0))
    dx = curr_p[:, 0] - prev_p[:, 0]
    safe_dx = torch.where(dx.abs() > 1e-8, dx, 1.0)
    t = (-prev_p[:, 0] / safe_dx).clamp(0.0, 1.0)
    y_cross = prev_p[:, 1] + t * (curr_p[:, 1] - prev_p[:, 1])
    z_cross = prev_p[:, 2] + t * (curr_p[:, 2] - prev_p[:, 2])
    ay = y_cross.abs()
    h_net = 1.524 + (1.55 - 1.524) * (ay / 3.05).clamp(max=1.0)
    nf = crossed_x & (ay <= 3.05) & (z_cross < h_net) & (~rally_resolved)
    of = ((curr_p[:, 0].abs() > 6.70) | (curr_p[:, 1].abs() > 2.59)) & (~rally_resolved) & (last_hitter >= 0)
    newly = (~rally_resolved) & (nf | of | landed)
    fault_w_hitter = (nf | of) & (last_hitter >= 0)
    landing_loser = (curr_p[:, 0] >= 0.0).long()
    loser = torch.where(fault_w_hitter, last_hitter, landing_loser)
    return nf, of, newly, loser


def _analytic_flight_time_for_net_z(
    hit_xy: torch.Tensor,
    hit_z: torch.Tensor,
    land_xy: torch.Tensor,
    target_net_z: torch.Tensor,
) -> torch.Tensor:
    """Compute flight time (s) so an RK4 drag trajectory crosses ``x = 0`` near ``target_net_z``."""
    x0 = hit_xy[:, 0].clamp(max=-0.15)
    x1 = land_xy[:, 0].clamp(min=0.30)
    fx = ((-x0) / (x1 - x0).clamp_min(0.45)).clamp(0.08, 0.92)
    # Quadratic drag decelerates horizontal motion so x=0 crossing occurs earlier in time than fx
    dist = torch.linalg.norm(land_xy - hit_xy, dim=-1).clamp(1.0, 14.0)
    drag_shift = (0.76 - 0.015 * dist).clamp(0.55, 0.80)
    ft = (fx * (drag_shift + (1.0 - drag_shift) * fx)).clamp(0.08, 0.90)
    z_lin = (1.0 - ft) * hit_z + ft * 0.03
    arch = (target_net_z - z_lin).clamp_min(0.18)
    # Gravity arch term + calibrated drag correction matching exact RK4 net crossing within ~5 cm
    t_grav = torch.sqrt(2.0 * arch / (9.81 * ft * (1.0 - ft)).clamp_min(0.25))
    drag_corr = 0.97 + 0.013 * dist
    return (t_grav * drag_corr).clamp(0.42, 2.35)


class FastTacticalSelfPlayVecEnv(VecEnv):
    """Pure-GPU calibrated surrogate Stage 3 tactical VecEnv (100x faster, zero Isaac Sim)."""

    def __init__(
        self,
        *,
        cfg: FastSelfPlayCfg | None = None,
        chassis: SurrogateChassisCfg | None = None,
        device: str | torch.device = "cuda:0",
        baseline: RuleTacticalBaseline | None = None,
        pool: PFSPOpponentPool | None = None,
        live_policy: Any | None = None,
    ) -> None:
        self.sp_cfg = cfg or FastSelfPlayCfg()
        self.ch_cfg = chassis or SurrogateChassisCfg()
        self.device = torch.device(device)
        self.court_count = int(self.sp_cfg.num_courts)
        self.num_actions = OL.HL_ACT_DIM  # 6
        self.dt = float(self.sp_cfg.dt)
        self.max_sim_steps = max(1, int(round(self.sp_cfg.episode_length_s / self.dt)))

        self.macro_steps = int(self.sp_cfg.macro_steps)
        self.macro_steps_min = int(self.sp_cfg.macro_steps_min)
        self.macro_steps_max = int(self.sp_cfg.macro_steps_max)
        self.win_reward = float(self.sp_cfg.win_reward)
        self.self_fall_penalty = float(self.sp_cfg.self_fall_penalty)
        self.early_cross_bonus = float(self.sp_cfg.early_cross_bonus)
        self.early_cross_cap = int(self.sp_cfg.early_cross_cap)
        self.early_cross_anneal_iters = int(self.sp_cfg.early_cross_anneal_iters)
        self.action_smooth_coef = float(self.sp_cfg.action_smooth_coef)
        self.action_sat_coef = float(self.sp_cfg.action_sat_coef)
        self.action_sat_margin = float(self.sp_cfg.action_sat_margin)
        self.both_sides_selfplay = bool(self.sp_cfg.both_sides_selfplay)

        self.baseline = (baseline or RuleTacticalBaseline()).to(self.device).eval()
        self.live_policy = live_policy
        self.pool = pool or PFSPOpponentPool(
            self.court_count,
            self.device,
            initial_phase=self.sp_cfg.initial_phase,
            promote_win_rate=self.sp_cfg.promote_win_rate,
            min_warmup_rallies=self.sp_cfg.min_warmup_rallies,
            promote_max_serve_fault=self.sp_cfg.promote_max_serve_fault,
            promote_max_fall_rate=self.sp_cfg.promote_max_fall_rate,
            promote_min_rally_hits=self.sp_cfg.promote_min_rally_hits,
            frac_self=self.sp_cfg.frac_self,
            frac_hist=self.sp_cfg.frac_hist,
            frac_base=self.sp_cfg.frac_base,
            selfplay_ramp_rallies=0 if self.both_sides_selfplay else None,
            max_snapshots=self.sp_cfg.max_snapshots,
            pfsp_power=self.sp_cfg.pfsp_power,
            pfsp_floor=self.sp_cfg.pfsp_floor,
            actor_out_dim=self.num_actions,
        )
        if self.both_sides_selfplay and self.pool.selfplay_ramp_progress < 1.0:
            raise ValueError("both_sides_selfplay=True requires initial_phase='selfplay'")

        self.num_envs = (
            2 * self.pool.n_self + (self.court_count - self.pool.n_self)
            if self.both_sides_selfplay
            else self.court_count
        )
        self.max_episode_length = max(1, self.max_sim_steps // max(self.macro_steps, 1))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        n, dev = self.court_count, self.device
        # World-frame court state
        self.player_xy = torch.zeros((n, 2, 2), device=dev)
        self.player_vel = torch.zeros((n, 2, 2), device=dev)
        self.player_yaw = torch.zeros((n, 2), device=dev)
        self.player_tilt = torch.zeros((n, 2), device=dev)
        self.player_rec = torch.zeros((n, 2), device=dev)
        self.player_vmax = torch.zeros((n, 2), device=dev)
        self.player_amax = torch.zeros((n, 2), device=dev)

        self.ball_pos = torch.zeros((n, 3), device=dev)
        self.ball_vel = torch.zeros((n, 3), device=dev)
        self.anchor_xy = torch.zeros((n, 2, 2), device=dev)  # cached intercept anchor in world frame

        # Rally referee state (exact parity with DualAgentBadmintonEnv)
        self.sim_step = torch.zeros(n, dtype=torch.long, device=dev)
        self.initial_hitter = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_hitter = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.hit_count = torch.zeros((n, 2), dtype=torch.long, device=dev)
        self.rally_resolved = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rally_loser = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.serve_height_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.serve_contact = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.serve_legal = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.net_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.out_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_attempted = torch.zeros((n, 2), dtype=torch.bool, device=dev)

        # 20 ms high-level tactical history (exact Stage 3 / Stage 4 contract)
        self._tactical_hist = [TacticalHistory(n, dev), TacticalHistory(n, dev)]
        self._hl_obs_sides = [
            torch.zeros((n, OL.HL_DIM), device=dev),
            torch.zeros((n, OL.HL_DIM), device=dev),
        ]
        # Per-court latch of the HL obs taken on the exact substep a court's rally timed out mid-macro-step.
        # See the identical field / _latch_timeout_obs() in selfplay_env.py for the full rationale: without
        # this, terminal_obs would be read once, globally, after the whole n_sub-step loop -- by which point
        # still-active courts have kept advancing, so observation staleness would depend on macro-step length.
        self._tout_latched_obs_sides = [
            torch.zeros((n, OL.HL_DIM), device=dev),
            torch.zeros((n, OL.HL_DIM), device=dev),
        ]
        self._prev_u_hl = torch.zeros((n, 2, self.num_actions), device=dev)
        self._has_prev_hl = torch.zeros(n, dtype=torch.bool, device=dev)
        self._fall_penalized = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self._cross_count = torch.zeros((n, 2), dtype=torch.long, device=dev)
        self._all_court_ids = torch.arange(n, dtype=torch.long, device=dev)
        self._neg7 = torch.tensor((-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0), device=dev)
        self._neg6 = torch.tensor((-1.0, -1.0, 1.0, -1.0, -1.0, 1.0), device=dev)
        self._z_height = torch.full((n, 1), 0.68, device=dev)
        self._z_zero = torch.zeros((n, 1), device=dev)

        self.current_iteration: int = 0
        self._last_macro_steps: int = self.macro_steps
        self._cached_learner_obs: TensorDict | None = None
        self.last_done_stats: dict[str, torch.Tensor] = {}

        self.reset()

    @property
    def unwrapped(self):
        return self

    def seed(self, seed: int = -1) -> int:
        if seed >= 0:
            torch.manual_seed(seed)
        return seed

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
                f"[PFSP-Fast] Archived snapshot '{entry.tag}' [{reason}] (pool_size={self.pool.num_active_snapshots}, "
                f"win_base={self.pool.ema_win_base:.3f}, win_hist={win_h_before:.3f})",
                flush=True,
            )

    def _current_cross_bonus(self) -> float:
        if self.early_cross_bonus <= 0.0 or self.early_cross_anneal_iters <= 0:
            return 0.0
        frac = max(0.0, 1.0 - float(self.current_iteration) / float(self.early_cross_anneal_iters))
        return self.early_cross_bonus * frac

    def _update_intercept_anchor(self, court_ids: torch.Tensor) -> None:
        """Cache world-frame intercept anchor for newly launched / hit shuttles."""
        if len(court_ids) == 0:
            return
        bp = self.ball_pos[court_ids]
        bv = self.ball_vel[court_ids]
        # Side 0 canonical = world
        prev0 = BS.preview_ball_trajectory_fast(bp, bv)
        _, anc0 = BS.causal_intercept_anchor(prev0)
        self.anchor_xy[court_ids, 0] = anc0
        # Side 1 canonical = (-x, -y, z) -> invert back to world frame
        bp1 = torch.stack((-bp[:, 0], -bp[:, 1], bp[:, 2]), dim=-1)
        bv1 = torch.stack((-bv[:, 0], -bv[:, 1], bv[:, 2]), dim=-1)
        prev1 = BS.preview_ball_trajectory_fast(bp1, bv1)
        _, anc1_c = BS.causal_intercept_anchor(prev1)
        self.anchor_xy[court_ids, 1] = -anc1_c

    def _canonical_frames_both(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        p0 = torch.cat((self.player_xy[:, 0], self._z_height), dim=-1)
        v0 = torch.cat((self.player_vel[:, 0], self._z_zero), dim=-1)
        p1 = torch.cat((self.player_xy[:, 1], self._z_height), dim=-1)
        v1 = torch.cat((self.player_vel[:, 1], self._z_zero), dim=-1)
        g0 = torch.stack(
            (
                torch.sin(self.player_tilt[:, 0]),
                torch.zeros_like(self.player_tilt[:, 0]),
                -torch.cos(self.player_tilt[:, 0]),
            ),
            dim=-1,
        )
        g1 = torch.stack(
            (
                torch.sin(self.player_tilt[:, 1]),
                torch.zeros_like(self.player_tilt[:, 1]),
                -torch.cos(self.player_tilt[:, 1]),
            ),
            dim=-1,
        )
        f_r0_s0 = pack_agent_frame_7d(p0, v0, wrap_to_pi(self.player_yaw[:, 0]), g0)
        f_r1_s0 = pack_agent_frame_7d(p1, v1, wrap_to_pi(self.player_yaw[:, 1]), g1)
        f_b_s0 = pack_ball_frame_6d(self.ball_pos, self.ball_vel)
        return (f_r0_s0, f_r1_s0, f_b_s0), (f_r1_s0 * self._neg7, f_r0_s0 * self._neg7, f_b_s0 * self._neg6)

    def _reset_courts(self, court_ids: torch.Tensor) -> None:
        m = len(court_ids)
        if m == 0:
            return
        dev = self.device
        ch = self.ch_cfg
        self.pool.assign_on_reset(court_ids)

        def uni(lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(shape, device=dev)

        # Exact EventsCfg golden serve/defense spawn for P0 and 180-deg mirror for P1
        x0 = uni(*BF.EVENTS_CFG_SPAWN_X, (m,))
        y0 = uni(*BF.EVENTS_CFG_SPAWN_Y, (m,))
        yaw0 = uni(*BF.EVENTS_CFG_SPAWN_YAW, (m,))
        x1 = -uni(*BF.EVENTS_CFG_SPAWN_X, (m,))
        y1 = -uni(*BF.EVENTS_CFG_SPAWN_Y, (m,))
        yaw1 = math.pi + uni(*BF.EVENTS_CFG_SPAWN_YAW, (m,))

        self.player_xy[court_ids, 0] = torch.stack((x0, y0), dim=-1)
        self.player_xy[court_ids, 1] = torch.stack((x1, y1), dim=-1)
        self.player_vel[court_ids] = 0.0
        self.player_yaw[court_ids, 0] = yaw0
        self.player_yaw[court_ids, 1] = wrap_to_pi(yaw1)
        self.player_tilt[court_ids] = 0.0
        self.player_rec[court_ids] = 0.0
        self.player_vmax[court_ids] = uni(*ch.v_max_range, (m, 2))
        self.player_amax[court_ids] = uni(*ch.a_max_range, (m, 2))

        # Exact official static-drop opening serve on random side
        init_h = torch.randint(0, 2, (m,), dtype=torch.long, device=dev)
        sign = torch.where(init_h == 0, 1.0, -1.0)
        self.ball_pos[court_ids, 0] = sign * BF.SERVE_RELEASE_LOCAL[0]
        self.ball_pos[court_ids, 1] = sign * BF.SERVE_RELEASE_LOCAL[1]
        self.ball_pos[court_ids, 2] = BF.SERVE_RELEASE_LOCAL[2]
        self.ball_vel[court_ids] = 0.0

        self.sim_step[court_ids] = 0
        self.initial_hitter[court_ids] = init_h
        self.next_hitter[court_ids] = init_h
        self.last_hitter[court_ids] = -1
        self.hit_count[court_ids] = 0
        self.rally_resolved[court_ids] = False
        self.rally_loser[court_ids] = -1
        self.serve_height_fault[court_ids] = False
        self.serve_contact[court_ids] = False
        self.serve_legal[court_ids] = False
        self.double_hit_fault[court_ids] = False
        self.net_fault[court_ids] = False
        self.out_fault[court_ids] = False
        self.shot_attempted[court_ids] = False
        self._prev_u_hl[court_ids] = 0.0
        self._has_prev_hl[court_ids] = False
        self._fall_penalized[court_ids] = False
        self._cross_count[court_ids] = 0

        # Serve intercept anchor is directly at the serve drop point
        self.anchor_xy[court_ids, 0, 0] = BF.SERVE_RELEASE_LOCAL[0]
        self.anchor_xy[court_ids, 0, 1] = BF.SERVE_RELEASE_LOCAL[1]
        self.anchor_xy[court_ids, 1, 0] = -BF.SERVE_RELEASE_LOCAL[0]
        self.anchor_xy[court_ids, 1, 1] = -BF.SERVE_RELEASE_LOCAL[1]

        frames = self._canonical_frames_both()
        for side in (0, 1):
            sf, of, bf = frames[side]
            self._tactical_hist[side].reset(court_ids, sf[court_ids], of[court_ids], bf[court_ids])

    def _extract_learner_tensor(self, per_side: torch.Tensor) -> torch.Tensor:
        if not self.both_sides_selfplay:
            return per_side[self._all_court_ids, self.pool.learner_side]
        n_s = self.pool.n_self
        p0_self = per_side[:n_s, 0]
        p1_self = per_side[:n_s, 1]
        rest_ids = self._all_court_ids[n_s:]
        rest_learner = per_side[rest_ids, self.pool.learner_side[rest_ids]]
        return torch.cat((p0_self, p1_self, rest_learner), dim=0)

    def _compute_hl_obs_both(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the current (side 0, side 1) HL obs from the proxy env's live ball/history state."""
        bp0 = self.ball_pos
        bv0 = self.ball_vel
        bp1 = torch.stack((-bp0[:, 0], -bp0[:, 1], bp0[:, 2]), dim=-1)
        bv1 = torch.stack((-bv0[:, 0], -bv0[:, 1], bv0[:, 2]), dim=-1)
        # Single batched Triton preview across both sides (2N)
        prev_both = BS.preview_ball_trajectory_fast(torch.cat((bp0, bp1), dim=0), torch.cat((bv0, bv1), dim=0))
        n = self.court_count
        prev0 = {k: v[:n] for k, v in prev_both.items()}
        prev1 = {k: v[n:] for k, v in prev_both.items()}
        f0 = BS.compute_ball_flags(bp0, bv0)
        f1 = BS.compute_ball_flags(bp1, bv1)
        hl0 = build_stage3_hl_obs(self._tactical_hist[0], prev0, *f0)
        hl1 = build_stage3_hl_obs(self._tactical_hist[1], prev1, *f1)
        return hl0, hl1

    def _refresh_hl_obs(self) -> TensorDict:
        self._hl_obs_sides[0], self._hl_obs_sides[1] = self._compute_hl_obs_both()
        obs_learner = self._extract_learner_tensor(torch.stack((self._hl_obs_sides[0], self._hl_obs_sides[1]), dim=1))
        td = TensorDict({"policy": obs_learner, "critic": obs_learner}, batch_size=[self.num_envs])
        self._cached_learner_obs = td
        return td

    def _latch_timeout_obs(self, newly_tout: torch.Tensor) -> None:
        """Snapshot the HL obs for exactly the courts newly timed out on the CURRENT substep.

        See selfplay_env.py's identical method for the rationale: this must run inside the macro-step
        substep loop, right after ``newly_tout`` is computed, so a timed-out court's bootstrap
        observation reflects the proxy sim state at the instant it timed out, not after the remaining
        (randomized-length) substeps of the macro-step have moved the ball/opponent further.
        """
        if not newly_tout.any():
            return
        hl0, hl1 = self._compute_hl_obs_both()
        mask = newly_tout.unsqueeze(-1)
        self._tout_latched_obs_sides[0] = torch.where(mask, hl0, self._tout_latched_obs_sides[0])
        self._tout_latched_obs_sides[1] = torch.where(mask, hl1, self._tout_latched_obs_sides[1])

    def _terminal_obs_from_latch(self) -> dict[str, torch.Tensor]:
        """Build the ``extras["terminal_obs"]`` dict from the per-substep timeout latch."""
        obs_learner = self._extract_learner_tensor(
            torch.stack((self._tout_latched_obs_sides[0], self._tout_latched_obs_sides[1]), dim=1)
        )
        return {"policy": obs_learner.clone(), "critic": obs_learner.clone()}

    def _route_hl_actions(self, learner_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
                        opp_obs[m_base],
                        style_ids=self.pool.baseline_style[b_courts],
                        tie_sign=self.pool.tie_sign[b_courts],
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
                            opp_obs[m_self],
                            style_ids=self.pool.baseline_style[s_courts],
                            tie_sign=self.pool.tie_sign[s_courts],
                        )
            both[opp_court_ids, opp_sides] = opp_act
        return both[:, 0], both[:, 1]

    def _execute_hits_for_side(
        self,
        side: int,
        still_active: torch.Tensor,
        tgt_xy: torch.Tensor,
        arc: torch.Tensor,
        rew_sides: torch.Tensor,
        intercept_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Check contact eligibility for ``side``, resolve hits via calibrated error + exact RK4 launch."""
        ch = self.ch_cfg
        sign = 1.0 if side == 0 else -1.0
        bx_c = sign * self.ball_pos[:, 0]
        by_c = sign * self.ball_pos[:, 1]
        bz = self.ball_pos[:, 2]
        bvz = self.ball_vel[:, 2]

        is_srv = self.last_hitter < 0
        # Eligible when it's side's turn, ball is on own half & descending inside hitting height window
        px_c = sign * self.player_xy[:, side, 0]
        py_c = sign * self.player_xy[:, side, 1]
        d_xy = torch.sqrt((bx_c - px_c).square() + (by_c - py_c).square())

        # Trigger contact when ball crosses comfortable strike height (1.05 m) or lower lunge height if catching up
        srv_trig = is_srv & (bz <= ch.serve_hit_z) & (bz > 0.30)
        rec_trig = (
            (~is_srv)
            & (bx_c < -0.10)
            & (bvz <= 0.0)
            & (
                ((bz <= 1.12) & (bz >= ch.hit_z_low) & (d_xy <= ch.comfort_reach_m))
                | ((bz <= 0.88) & (bz >= ch.hit_z_low) & (d_xy <= ch.max_reach_m))
            )
        )
        if intercept_gate is not None:
            rec_trig = rec_trig & intercept_gate
        cand = (
            still_active
            & (~self.rally_resolved)
            & (self.next_hitter == side)
            & (~self.shot_attempted[:, side])
            & (srv_trig | rec_trig)
        )
        if not cand.any():
            return torch.empty(0, dtype=torch.long, device=self.device)

        c_ids = cand.nonzero(as_tuple=False).squeeze(-1)
        m = len(c_ids)
        dev = self.device
        self.shot_attempted[c_ids, side] = True

        srv_c = is_srv[c_ids]
        # Proxy serve candidates always make physical contact (including a high-serve fault); keep
        # this event separate from the later valid-hit update so zero-contact rallies remain visible.
        self.serve_contact[c_ids[srv_c], side] = True
        d_c = d_xy[c_ids]
        spd_c = torch.linalg.norm(self.player_vel[c_ids, side], dim=-1)
        z_c = bz[c_ids]

        # 1. Serve height fault (exact model_200.pt 0.39% rate)
        srv_hi_flt = srv_c & (torch.rand(m, device=dev) < ch.serve_high_fault_prob)
        if srv_hi_flt.any():
            f_ids = c_ids[srv_hi_flt]
            self.serve_height_fault[f_ids] = True
            self.rally_resolved[f_ids] = True
            self.rally_loser[f_ids] = side

        # 2. Lunge miss & fall chance (zero miss on comfortable serve; rises on stretched lunges)
        stretch = ((d_c - ch.comfort_reach_m) / max(ch.max_reach_m - ch.comfort_reach_m, 1e-3)).clamp(0.0, 1.0)
        p_miss = torch.where(
            srv_c, torch.zeros_like(stretch), ch.base_miss_prob + ch.stretch_miss_prob * stretch.square()
        )
        missed = (~srv_hi_flt) & (torch.rand(m, device=dev) < p_miss)

        p_fall = torch.where(
            srv_c, torch.zeros_like(stretch), ch.base_fall_prob + ch.stretch_fall_prob * stretch.square()
        )
        fell = (~srv_hi_flt) & (~self._fall_penalized[c_ids, side]) & (torch.rand(m, device=dev) < p_fall)
        if fell.any():
            fl_ids = c_ids[fell]
            rew_sides[fl_ids, side] += self.self_fall_penalty
            self._fall_penalized[fl_ids, side] = True

        ok = (~srv_hi_flt) & (~missed)
        if not ok.any():
            return torch.empty(0, dtype=torch.long, device=dev)

        h_ids = c_ids[ok]
        mh = len(h_ids)
        srv_h = srv_c[ok]
        d_h = d_c[ok]
        spd_h = spd_c[ok]
        z_h = z_c[ok]

        # 3. Calibrated stress-dependent landing & net-clearance error
        # Extreme tight-net / extreme-sideline / flat opening serves also carry realistic execution stress
        tgt_h = tgt_xy[h_ids]
        arc_h = arc[h_ids]
        srv_stress = (
            ((2.20 - tgt_h[:, 0]).clamp_min(0.0) / 1.40) * 0.70
            + ((tgt_h[:, 1].abs() - 1.35).clamp_min(0.0) / 1.00) * 0.45
            + (-arc_h).clamp_min(0.0) * 0.45
        ).clamp(0.0, 1.5)
        low_pen = ((0.95 - z_h) / 0.30).clamp(0.0, 1.0)
        rec_stress = (d_h / ch.comfort_reach_m).square() * 0.45 + (spd_h / 2.3).square() * 0.35 + low_pen * 0.65
        stress = torch.where(srv_h, srv_stress, rec_stress).clamp(0.0, 2.2)

        sig_xy = torch.where(
            srv_h,
            ch.serve_land_err_std_m + 0.35 * srv_stress,
            ch.base_land_err_std_m + ch.stress_land_err_std_m * (stress * 0.5),
        )
        # Heavy-tail off-center racket mishits (reproduces real 1 ms out-of-bounds risk near sidelines)
        mishit = torch.rand(mh, device=dev) < (
            torch.where(srv_h, 0.04 + 0.10 * srv_stress, ch.mishit_prob + 0.10 * stress)
        ).clamp(max=0.45)
        sig_xy = torch.where(mishit, sig_xy * ch.mishit_err_mult, sig_xy)
        land_xy = tgt_h + torch.randn((mh, 2), device=dev) * sig_xy.unsqueeze(-1)
        land_xy[:, 0] = land_xy[:, 0].clamp(0.25, 7.60)
        land_xy[:, 1] = land_xy[:, 1].clamp(-3.30, 3.30)

        z_net_des = ch.net_z_low_arc + 0.5 * (arc_h + 1.0) * (ch.net_z_high_arc - ch.net_z_low_arc)
        sig_z = ch.base_net_z_std_m + ch.stress_net_z_std_m * (stress * 0.5)
        sig_z = torch.where(mishit, sig_z * 1.6, sig_z)
        droop = ch.stress_net_z_droop_m * stress
        z_net_act = (z_net_des - droop + torch.randn(mh, device=dev) * sig_z).clamp(1.00, 4.20)

        hit_pos_c = torch.stack((sign * self.ball_pos[h_ids, 0], sign * self.ball_pos[h_ids, 1], z_h), dim=-1)
        land_pos_c = torch.cat((land_xy, torch.full((mh, 1), 0.03, device=dev)), dim=-1)
        t_flight = _analytic_flight_time_for_net_z(hit_pos_c[:, :2], z_h, land_xy, z_net_act)

        v_out_c, _ = BF.solve_launch(hit_pos_c, land_pos_c, t_flight, iters=3, dt=0.04)
        # Clamp extreme non-physical velocities
        v_norm = torch.linalg.norm(v_out_c, dim=-1, keepdim=True).clamp_min(1e-6)
        v_out_c = v_out_c * torch.minimum(torch.ones_like(v_norm), 45.0 / v_norm)
        v_out_w = torch.stack((sign * v_out_c[:, 0], sign * v_out_c[:, 1], v_out_c[:, 2]), dim=-1)

        self.ball_vel[h_ids] = v_out_w
        self.player_rec[h_ids, side] = ch.recover_duration_s
        serve_return = (
            (~srv_h)
            & (self.initial_hitter[h_ids] != side)
            & (self.hit_count[h_ids, 1 - side] == 1)
            & (self.hit_count[h_ids, side] == 0)
        )
        self.serve_legal[h_ids[serve_return], 1 - side] = True
        self.hit_count[h_ids, side] += 1
        self.last_hitter[h_ids] = side
        self.next_hitter[h_ids] = 1 - side
        self.shot_attempted[h_ids, 1 - side] = False
        return h_ids

    # ------------------------------------------------------------------ VecEnv API
    def get_observations(self) -> TensorDict:
        if self._cached_learner_obs is None:
            return self._refresh_hl_obs()
        return self._cached_learner_obs

    def reset(self):
        self._reset_courts(self._all_court_ids)
        self.episode_length_buf.zero_()
        return self._refresh_hl_obs(), {}

    def step(self, actions: torch.Tensor):
        raw_p0, raw_p1 = self._route_hl_actions(actions)
        tgt0, arc0, home0, inc_gate0, u0 = decode_tactical_action(raw_p0)
        tgt1, arc1, home1, inc_gate1, u1 = decode_tactical_action(raw_p1)
        u_now = torch.stack((u0, u1), dim=1)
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

        if self.macro_steps_min == self.macro_steps_max:
            n_sub = self.macro_steps_min
        else:
            n_sub = int(torch.randint(self.macro_steps_min, self.macro_steps_max + 1, (1,)).item())
        self._last_macro_steps = n_sub

        # Action regularization coefficients are specified per 200 ms of holding the command.
        step_seconds = self.dt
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

        # World-frame home positions (side 1 is 180-deg rotated)
        home_w0 = home0
        home_w1 = -home1
        ch = self.ch_cfg
        opp_inc_steps = torch.zeros(1, device=self.device)
        leave_steps = torch.zeros(1, device=self.device)

        for tick in range(n_sub):
            still_active = ~macro_done
            rew_sides = substep_rewards[tick]
            rew_sides.copy_(action_cost * still_active.unsqueeze(-1))
            prev_p = self.ball_pos.clone()

            # 1. Advance shuttlecock 20 ms via exact RK4 (only on active courts)
            new_bp, new_bv = _rk4_ball_20ms(self.ball_pos, self.ball_vel)
            m3 = still_active.unsqueeze(-1)
            self.ball_pos = torch.where(m3, new_bp, self.ball_pos)
            self.ball_vel = torch.where(m3, new_bv, self.ball_vel)

            # 2. Advance both calibrated 2D humanoid chassis toward intercept anchor or home base
            is_srv = self.last_hitter < 0
            inc0 = (~is_srv) & (self.next_hitter == 0)
            inc1 = (~is_srv) & (self.next_hitter == 1)
            chase0 = inc0 & inc_gate0
            chase1 = inc1 & inc_gate1
            opp_inc_steps += (still_active & inc0).float().sum() + (still_active & inc1).float().sum()
            leave_steps += (still_active & inc0 & (~inc_gate0)).float().sum() + (
                still_active & inc1 & (~inc_gate1)
            ).float().sum()
            # During own opening serve, hold smooth hitting stance offset near (-2.80, -0.50)
            srv_g0 = torch.tensor((-2.80, -0.50), device=self.device).expand_as(home_w0)
            srv_g1 = -srv_g0
            g0 = torch.where(
                chase0.unsqueeze(-1),
                self.anchor_xy[:, 0],
                torch.where((is_srv & (self.next_hitter == 0)).unsqueeze(-1), srv_g0, home_w0),
            )
            g1 = torch.where(
                chase1.unsqueeze(-1),
                self.anchor_xy[:, 1],
                torch.where((is_srv & (self.next_hitter == 1)).unsqueeze(-1), srv_g1, home_w1),
            )

            np0, nv0, nr0, nt0 = _step_chassis_2d(
                self.player_xy[:, 0],
                self.player_vel[:, 0],
                g0,
                self.player_rec[:, 0],
                self.player_vmax[:, 0],
                self.player_amax[:, 0],
                -1.0,
                self.dt,
                ch.kp_pos,
                ch.kd_vel,
                ch.recover_accel_scale,
                ch.recover_vmax_scale,
            )
            np1, nv1, nr1, nt1 = _step_chassis_2d(
                self.player_xy[:, 1],
                self.player_vel[:, 1],
                g1,
                self.player_rec[:, 1],
                self.player_vmax[:, 1],
                self.player_amax[:, 1],
                1.0,
                self.dt,
                ch.kp_pos,
                ch.kd_vel,
                ch.recover_accel_scale,
                ch.recover_vmax_scale,
            )
            m2 = still_active.unsqueeze(-1)
            self.player_xy[:, 0] = torch.where(m2, np0, self.player_xy[:, 0])
            self.player_vel[:, 0] = torch.where(m2, nv0, self.player_vel[:, 0])
            self.player_rec[:, 0] = torch.where(still_active, nr0, self.player_rec[:, 0])
            self.player_tilt[:, 0] = torch.where(still_active, nt0, self.player_tilt[:, 0])
            self.player_xy[:, 1] = torch.where(m2, np1, self.player_xy[:, 1])
            self.player_vel[:, 1] = torch.where(m2, nv1, self.player_vel[:, 1])
            self.player_rec[:, 1] = torch.where(still_active, nr1, self.player_rec[:, 1])
            self.player_tilt[:, 1] = torch.where(still_active, nt1, self.player_tilt[:, 1])

            # 3. Check & execute racket hits for both sides, updating intercept anchors ONLY on hit courts
            h0 = self._execute_hits_for_side(0, still_active, tgt0, arc0, rew_sides, intercept_gate=inc_gate0)
            h1 = self._execute_hits_for_side(1, still_active, tgt1, arc1, rew_sides, intercept_gate=inc_gate1)
            if len(h0) > 0 and len(h1) > 0:
                self._update_intercept_anchor(torch.cat((h0, h1), dim=0))
            elif len(h0) > 0:
                self._update_intercept_anchor(h0)
            elif len(h1) > 0:
                self._update_intercept_anchor(h1)

            # 4. Exact official court rules (net fault, out of bounds, landing)
            nf, of, newly_phys, loser_phys = _eval_court_rules_20ms(
                prev_p, self.ball_pos, self.rally_resolved, self.last_hitter
            )
            self.net_fault |= still_active & nf
            self.out_fault |= still_active & of
            phys_res = still_active & newly_phys
            self.rally_loser = torch.where(phys_res, loser_phys, self.rally_loser)
            self.rally_resolved |= phys_res
            opening_landing = phys_res & (self.ball_pos[:, 2] <= 0.03) & (~nf) & (~of)
            for side in (0, 1):
                serve_landed_in = (
                    opening_landing
                    & (self.initial_hitter == side)
                    & (self.hit_count[:, side] == 1)
                    & (self.hit_count[:, 1 - side] == 0)
                    & (self.rally_loser == 1 - side)
                )
                self.serve_legal[serve_landed_in, side] = True

            # 5. Optional early-training net-cross shaping (annealed to 0)
            if cross_bonus > 0.0:
                prev_bx = prev_p[:, 0]
                curr_bx = self.ball_pos[:, 0]
                for side in (0, 1):
                    crossed = (prev_bx <= 0.0) & (curr_bx > 0.0) if side == 0 else (prev_bx >= 0.0) & (curr_bx < 0.0)
                    legal_cross = (
                        still_active
                        & crossed
                        & (~self.net_fault)
                        & (self.last_hitter == side)
                        & (self._cross_count[:, side] < self.early_cross_cap)
                    )
                    rew_sides[:, side] += cross_bonus * legal_cross.float()
                    self._cross_count[:, side] += legal_cross.long()

            # 6. Push 20 ms high-level tactical history on EVERY 50 Hz substep
            frames = self._canonical_frames_both()
            for side in (0, 1):
                sf, of_f, bf = frames[side]
                self._tactical_hist[side].push(sf, of_f, bf, active_mask=still_active)

            self.sim_step += still_active.long()
            newly_term = still_active & self.rally_resolved
            newly_tout = still_active & (~newly_term) & (self.sim_step >= self.max_sim_steps)
            # Snapshot the HL obs for courts timing out on THIS substep, before any later substep in
            # this macro-step moves the proxy sim state further (see _latch_timeout_obs docstring).
            self._latch_timeout_obs(newly_tout)
            if newly_term.any():
                valid = newly_term & (self.rally_loser >= 0) & (self.rally_loser <= 1)
                if valid.any():
                    win_side = 1 - self.rally_loser
                    macro_winner = torch.where(valid, win_side, macro_winner)
                    for side in (0, 1):
                        won = valid & (win_side == side)
                        lost = valid & (self.rally_loser == side)
                        rew_sides[:, side] += self.win_reward * (won.float() - lost.float())
            macro_timeout |= newly_tout
            newly_done = newly_term | newly_tout
            transition_steps.masked_fill_(newly_done, tick + 1)
            macro_done |= newly_done

        self.episode_length_buf += 1

        # Extract strictly on-policy learner rewards/dones BEFORE reset re-randomizes learner_side!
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
        done_ids = macro_done.nonzero(as_tuple=False).squeeze(-1)
        self.last_done_stats = {}

        if len(done_ids) > 0:
            if macro_timeout.any():
                # Built from the per-substep timeout latch, not a fresh _compute_hl_obs_both() here --
                # see _latch_timeout_obs() for why a post-loop read would be macro-step-length-dependent.
                extras["terminal_obs"] = self._terminal_obs_from_latch()

            total_hits = self.hit_count[done_ids].sum(dim=-1).float()
            srv_flt = self.serve_height_fault[done_ids]
            dbl_flt = self.double_hit_fault[done_ids]
            server = self.initial_hitter[done_ids]
            srv_contact = self.serve_contact[done_ids, server]
            srv_legal = self.serve_legal[done_ids, server]
            learner_sides = self.pool.learner_side[done_ids]
            fall_sides = self._fall_penalized[done_ids]
            fall_any = fall_sides.any(dim=-1)
            rows = torch.arange(len(done_ids), device=self.device)
            learner_fall = fall_sides[rows, learner_sides]
            self.last_done_stats = {
                "done_ids": done_ids,
                "learner_side": learner_sides,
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
            log["SP/net_fault_rate"] = self.net_fault[done_ids].float().mean()
            log["SP/out_fault_rate"] = self.out_fault[done_ids].float().mean()
            log["SP/timeout_rate"] = macro_timeout[done_ids].float().mean()
            log["SP/self_fall_rate"] = fall_sides.float().mean()
            log["SP/learner_self_fall_rate"] = learner_fall.float().mean()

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
            self._reset_courts(done_ids)

        obs_td = self._refresh_hl_obs()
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
        pass
