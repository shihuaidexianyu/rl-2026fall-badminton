"""Stage 2A–2C direct-physics hitting, official serve, and multi-rally environment (plan_ac.md §5).

Subclasses :class:`T1Be2eEnv` so the robot kinematics, Option 1 uniform-radian action contract,
fixed 217/241 observation layout, and Stage 1 locomotion rewards are shared verbatim with zero
code duplication.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.utils.math import convert_quat, matrix_from_quat, quat_apply, quat_from_euler_xyz
from isaacsim.core.simulation_manager import SimulationManager

from badmintonlab_game.assets.court import net_height_at_y
from badmintonlab_game.be2e import ball_feeder as BF
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import curriculum_state
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e.hit_curriculum import STATE_KEY as HIT_2AB_CURRICULUM_KEY
from badmintonlab_game.be2e.hit_curriculum import HitCurriculum
from badmintonlab_game.be2e.skill_ladder import (
    DEMOTE_FAIL_STREAK,
    NUM_SKILL_LEVELS,
    PerEnvSkillLadder,
    SkillLadderCfg,
    l4_sample_metrics,
    skill_level_sample_metrics,
)
from badmintonlab_game.be2e.stage2_feed_plan import Stage2FeedPlan
from badmintonlab_game.be2e.task_events import update_chase_peak_speed
from badmintonlab_game.be2e.termination import episode_end_flags
from badmintonlab_game.skill import s1b
from badmintonlab_game.skill.contract import (
    SOLE_OFFSET,
    serve_height_fault,
    world_to_heading,
    wrap_to_pi,
    yaw_from_quat,
)
from badmintonlab_game.skill.kinematics import grounded_root_height

from .be2e_env import T1Be2eEnv
from .be2e_env_cfg import (
    HIT_LOCO,
    HIT_RALLY,
    HIT_RECEIVE,
    HIT_SERVE,
    HIT_TASK_NAMES,
    T1Be2eHitEnvCfg,
)


@torch.jit.script
def _fused_shuttle_force_b(
    vel: torch.Tensor,
    quat: torch.Tensor,
    active: torch.Tensor,
    drag_k: float,
    mg_z: float,
) -> torch.Tensor:
    """Fused quadratic drag + gravity + world->body quaternion rotation (saves ~10 CUDA launches per 1 ms substep)."""
    speed = torch.linalg.norm(vel, dim=-1, keepdim=True)
    act = active.to(vel.dtype).unsqueeze(-1)
    fx = -drag_k * speed[:, 0] * vel[:, 0]
    fy = -drag_k * speed[:, 0] * vel[:, 1]
    fz = -drag_k * speed[:, 0] * vel[:, 2] + mg_z
    force_w = torch.stack((fx, fy, fz), dim=-1) * act
    q_w = quat[:, 0:1]
    q_xyz = quat[:, 1:4]
    t = 2.0 * torch.cross(q_xyz, force_w, dim=-1)
    return (force_w - q_w * t + torch.cross(q_xyz, t, dim=-1)).unsqueeze(1)


class T1Be2eHitEnv(T1Be2eEnv):
    """Single-lineage Stage 2A–2C environment with real PhysX shuttle contact & 40 ms RK4 settlement."""

    cfg: T1Be2eHitEnvCfg

    def _init_buffers(self):
        super()._init_buffers()
        n, dev = self.num_envs, self.device
        hcfg = self.cfg.hit

        # Stage / automatic curriculum state (including per-env adaptive receive-distance levels)
        ccfg = self.cfg.hit_curriculum
        self.hit_stage = hcfg.stage.lower()  # "2a", "2b", "2c"
        self.in_2b_plus = self.hit_stage in ("2b", "2c")
        self.bridge_scale = 0.0 if self.in_2b_plus else 1.0
        self.bridge_anneal_step = 0
        self.cur_receive_dist = float(hcfg.receive_dist_start)
        self._dist_table = torch.tensor(ccfg.dist_levels, device=dev, dtype=torch.float)
        init_lvl = int(torch.argmin((self._dist_table - self.cur_receive_dist).abs()).item())
        self._init_dist_level = init_lvl
        self.env_dist_level = torch.full((n,), init_lvl, dtype=torch.long, device=dev)
        self.skill_ladder: PerEnvSkillLadder | None = (
            PerEnvSkillLadder(
                n,
                dev,
                cfg=SkillLadderCfg(
                    replay_prob=ccfg.ladder_replay_prob,
                    l4_rally_prob=ccfg.ladder_l4_rally_prob,
                    mode=ccfg.ladder_mode,
                ),
                init_level=ccfg.ladder_init_level,
            )
            if ccfg.use_skill_ladder
            else None
        )
        self.hit_2ab_curriculum = (
            HitCurriculum(
                n, dev, init_lvl + 1 if self.in_2b_plus else 0, len(self._dist_table), ccfg.bridge_anneal_steps
            )
            if ccfg.enabled and ccfg.per_env_dist and self.hit_stage in ("2a", "2b") and self.skill_ladder is None
            else None
        )
        self._hit_cur_buf = torch.zeros(7, device=dev)  # [rec_ok, rec_n, srv_ok, srv_n, srv_hi, fall_n, hit_n]
        self.ema_return = 0.0
        self.ema_serve = 0.0
        self.ema_serve_high = 0.0
        self.ema_hit_fall = 1.0
        self.cur_stage_shots = 0
        self.cur_expand_shots = 0

        # Task assignment: 0=loco, 1=serve, 2=receive_single, 3=multi_rally
        self.hit_task = torch.zeros(n, dtype=torch.long, device=dev)
        self.hit_task_weights = torch.tensor(hcfg.task_weights, device=dev, dtype=torch.float)
        self._promoted_task_weights = torch.tensor((0.20, 0.10, 0.38, 0.32), device=dev)
        self._near_body_task_weights = torch.tensor((0.20, 0.20, 0.60, 0.00), device=dev)
        self._stage_eye = torch.eye(4, device=dev)

        # Shuttle dynamics & substep recording (zero CPU-GPU sync inside 1 ms loop; lazy quat->rot on contact only)
        self.ball_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self._g_vec = torch.tensor((0.0, 0.0, self.cfg.gravity_z), device=dev)
        self._zero_shuttle_t = torch.zeros((n, 1, 3), device=dev)
        d1 = self.cfg.decimation + 1
        self._rec = {
            "center": torch.zeros((d1, n, 3), device=dev),
            "racket_quat": torch.zeros((d1, n, 4), device=dev),
            "ball_pos": torch.zeros((d1, n, 3), device=dev),
            "root_pos": torch.zeros((d1, n, 3), device=dev),
            "root_quat": torch.zeros((d1, n, 4), device=dev),
            "racket_vel": torch.zeros((d1, n, 3), device=dev),
        }
        self._rec["racket_quat"][..., 0] = 1.0
        self.fall_substep = torch.full((n,), self.cfg.decimation, dtype=torch.long, device=dev)

        # Free-flight RK4 preview cache (recompute only on launch, contact, height crossing, or every 0.20 s)
        self._prev_cache = BS.preview_ball_trajectory(self._zero_ball_p, self._zero_ball_v)
        self._prev_dirty = torch.zeros(n, dtype=torch.bool, device=dev)
        self._prev_age = torch.zeros(n, dtype=torch.long, device=dev)
        self._prev_last_step: int = -1

        # Per-shot latched physics & reward settlement buffers
        self.shot_id = torch.zeros(n, dtype=torch.long, device=dev)
        self.is_serve_shot = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_new = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.contact_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.contact_open = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_z_w = torch.zeros(n, device=dev)
        self.contact_local_yz = torch.zeros((n, 2), device=dev)
        self.sweet_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.collider_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hit_time = torch.full((n,), -1.0, device=dev)
        self.hit_x = torch.zeros(n, device=dev)
        self.high_serve_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_crossed_net = torch.zeros(n, dtype=torch.bool, device=dev)
        self.actual_net_z = torch.full((n,), float("nan"), device=dev)
        self.has_net_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed_in = torch.zeros(n, dtype=torch.bool, device=dev)
        self.land_time = torch.full((n,), -1.0, device=dev)
        self.landing_xy = torch.zeros((n, 2), device=dev)
        self.miss_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.missed = torch.zeros(n, dtype=torch.bool, device=dev)

        # Settlement latches (prevent double payment and enable exact clawbacks)
        self.min_racket_ball_dist = torch.full((n,), 10.0, device=dev)
        self.step_min_rb_dist = torch.full((n,), 10.0, device=dev)
        self.step_in_approach_win = torch.zeros(n, dtype=torch.bool, device=dev)
        self.best_approach_kern = torch.zeros(n, device=dev)
        self.approach_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pred40_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pred40_land_err = torch.full((n,), float("nan"), device=dev)
        self.pred40_net_z = torch.full((n,), float("nan"), device=dev)
        self.net_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.land_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.landed_in_final = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fault_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_paid = torch.zeros(n, device=dev)
        self.shot_logged = torch.zeros(n, dtype=torch.bool, device=dev)

        # Chase monotonic progress (active only while ball_incoming & dist > 0.70 m)
        self.chase_min_dist = torch.full((n,), 10.0, device=dev)

        # Pending feed & multi-rally schedule
        self.feed_time = torch.full((n,), math.inf, device=dev)
        self.feed_start = torch.zeros((n, 3), device=dev)
        self.feed_vel = torch.zeros((n, 3), device=dev)
        self.fed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_end_time = torch.full((n,), math.inf, device=dev)
        self.rally_target_shots = torch.ones(n, dtype=torch.long, device=dev)
        self.rally_shots_done = torch.zeros(n, dtype=torch.long, device=dev)
        self.rally_legal_shots = torch.zeros(n, dtype=torch.long, device=dev)
        self.rally_next_feed_t = torch.full((n,), math.inf, device=dev)
        self.inflight_push_t = torch.full((n,), math.inf, device=dev)

        # Optional 2C stratified real-match shot pool
        self.ball_pool: BF.StratifiedBallPool | None = None
        if hcfg.pool_path:
            self.ball_pool = BF.StratifiedBallPool.load(hcfg.pool_path, device=dev)
            print(
                f"[be2e_hit] Loaded 2C StratifiedBallPool: {self.ball_pool.size} shots "
                f"across {self.ball_pool.num_active_strata}/27 strata",
                flush=True,
            )

        # Per-step cached stateless ball flags & RK4 preview (shared by obs & rewards)
        self._ball_cache: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None

        # Eval hook: optional shot record capture (used by eval_stage2.py). episode_id identifies the
        # whole episode (including every chained rally shot), while shot_id identifies one shot within it.
        self.record_shots: bool = False
        self.shot_records: list[dict[str, float]] = []
        self.episode_id = torch.zeros(n, dtype=torch.long, device=dev)

        # Phase-aware motor power & head gimbal masks + telemetry
        self.right_arm_mask = torch.tensor(
            [jn.startswith("Right_Shoulder_") or jn.startswith("Right_Elbow_") for jn in self.joint_names],
            dtype=torch.bool,
            device=dev,
        )
        self.head_ids = torch.tensor(
            [i for i, jn in enumerate(self.joint_names) if jn in ("AAHead_yaw", "Head_pitch")],
            dtype=torch.long,
            device=dev,
        )
        self.leg_mask = torch.zeros(len(self.joint_names), dtype=torch.bool, device=dev)
        self.leg_mask[self.leg_ids] = True
        self.power_sum = torch.zeros(n, device=dev)
        self.power_count = torch.zeros(n, device=dev)
        self.idle_power_sum = torch.zeros(n, device=dev)
        self.idle_power_cnt = torch.zeros(n, device=dev)
        self.peak_speed_ep = torch.zeros(n, device=dev)
        self.chase_peak_speed_ep = torch.zeros(n, device=dev)
        self.chase_peak_speed_shot = torch.zeros(n, device=dev)
        self.chase_evidence_target = torch.zeros((n, 2), device=dev)
        self.chase_evidence_start_dist = torch.zeros(n, device=dev)
        self.chase_evidence_progress = torch.zeros(n, device=dev)
        self.shot_chase_distance = torch.full((n,), float("nan"), device=dev)
        self.shot_chase_available_time = torch.full((n,), float("nan"), device=dev)
        self.shot_max_dist_ep = torch.zeros(n, device=dev)
        self.chase_speed_sum = torch.zeros(n, device=dev)
        self.chase_speed_cnt = torch.zeros(n, device=dev)
        # Arm-guard telemetry: right-arm RMS distance to the side-conditioned ready pose while chasing.
        guard_names = sorted(RW.RACKET_READY_RIGHT_ARM)
        self.guard_ids = torch.tensor([self.joint_names.index(k) for k in guard_names], device=dev, dtype=torch.long)
        self.guard_q = torch.tensor([RW.RACKET_READY_RIGHT_ARM[k] for k in guard_names], device=dev)
        self.guard_q_bh = torch.tensor([RW.BH_GUARD[k] for k in guard_names], device=dev)
        self.chase_guard_rms_sum = torch.zeros(n, device=dev)
        self.chase_guard_cnt = torch.zeros(n, device=dev)
        self.head_vel_sq_sum = torch.zeros(n, device=dev)
        self.foot_impact_peak_ep = torch.zeros(n, device=dev)
        self.last_mech_power_w = torch.zeros(n, device=dev)
        # True vertical jump telemetry (strictly pelvis-lift root_z >= 0.74 m while airborne)
        self.shot_ball_high = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_need_jump = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_jumped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_jump_lead_s = torch.full((n,), float("nan"), device=dev)
        self.shot_jump_height_m = torch.zeros(n, device=dev)
        self.shot_jump_root_z = torch.zeros(n, device=dev)
        self.contact_air_score = torch.zeros(n, device=dev)
        self.shot_airborne_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        # Nearest-side forehand/backhand stance latch & signed racket-face telemetry
        self.shot_side_latched = torch.zeros(n, dtype=torch.bool, device=dev)
        # Required stroke as a bool (True = forehand), latched once per shot; the approach shaping reads it.
        self.shot_prefer_forehand = torch.ones(n, dtype=torch.bool, device=dev)
        # Fixed grip (no wrist joint): the ball side at contact alone fixes the correct racket face.
        self.shot_contact_on_right = torch.ones(n, dtype=torch.bool, device=dev)
        # Stroke the shot requires, latched with the side: -1 forehand (ball right), +1 backhand, 0 either
        # (dead zone). With `face_from_latched_side` the face gates read this instead of the contact side.
        self.shot_required_side = torch.zeros(n, dtype=torch.int8, device=dev)
        # Side the face gates use: the latched requirement, or the contact side inside the dead zone.
        self.shot_face_on_right = torch.ones(n, dtype=torch.bool, device=dev)
        # Any clearly wrong-face receive contact this episode; such an episode never counts as a curriculum pass.
        self.ep_wrong_face = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_contact_y_h = torch.full((n,), float("nan"), device=dev)
        self.shot_contact_yaw = torch.full((n,), float("nan"), device=dev)
        self.shot_contact_racket_vel_h = torch.full((n, 3), float("nan"), device=dev)
        self.shot_eval_face_nx = torch.full((n,), float("nan"), device=dev)
        self.shot_contact_face_nx = torch.full((n,), float("nan"), device=dev)
        self.shot_contact_face_nz = torch.full((n,), float("nan"), device=dev)
        self.shot_face_mult = torch.ones(n, device=dev)
        # Struck-face binding: +1 forehand / -1 backhand face that touched the shuttle, the stroke the shot
        # required, the struck face's court-aim angle (telemetry) and the contact score (match x target-normal
        # kernel). Outcome rewards use shot_face_mult (match only).
        self.shot_struck_face = torch.zeros(n, dtype=torch.int8, device=dev)
        self.shot_required_stroke = torch.zeros(n, dtype=torch.int8, device=dev)
        self.shot_face_aim_off_deg = torch.full((n,), float("nan"), device=dev)
        self.shot_face_elev_deg = torch.full((n,), float("nan"), device=dev)
        self.shot_face_score = torch.ones(n, device=dev)
        self.shot_face_match = torch.ones(n, dtype=torch.bool, device=dev)
        # Target racket state, set at launch: the face normal that turns the shuttle at the predicted hit point
        # into the ideal return to the commanded landing point; at contact, the judged face's angle to it (deg).
        self.shot_target_normal = torch.zeros((n, 3), device=dev)
        self.shot_normal_err_deg = torch.full((n,), float("nan"), device=dev)
        # Sweet spot to shuttle per recorded substep inside the hitting window (10 m outside it).
        self._sub_rb_dist = torch.full((d1, n), 10.0, device=dev)
        self.chase_yaw_abs_sum = torch.zeros(n, device=dev)
        self.chase_yaw_abs_cnt = torch.zeros(n, device=dev)

    # ================================================================== Stage 2 curriculum helpers
    def _episode_is_2b(self, ids: torch.Tensor | None = None) -> bool | torch.Tensor:
        ladder = self.hit_2ab_curriculum
        if ladder is None:
            return self.in_2b_plus
        levels = ladder.ep_level if ids is None else ladder.ep_level[ids]
        return levels > 0

    def _stage_value(self, near: float, full: float, ids: torch.Tensor | None = None) -> float | torch.Tensor:
        full_court = self._episode_is_2b(ids)
        if isinstance(full_court, bool):
            return full if full_court else near
        return torch.where(full_court, full, near)

    def _cur_fall_penalty(self) -> float | torch.Tensor:
        r = self.cfg.hit_rewards
        return self._stage_value(r.fall_2a, r.fall_2b)

    def _cur_clawback_c(self) -> float | torch.Tensor:
        r = self.cfg.hit_rewards
        return self._stage_value(r.clawback_c_2a, r.clawback_c_2b)

    def _cur_task_weights(self) -> torch.Tensor:
        if self.in_2b_plus and self.hit_stage == "2a":
            # Auto-promoted from 2A -> 2B: shift to 2B multi-rally distribution
            return self._promoted_task_weights
        return self.hit_task_weights

    # ================================================================== 1 ms substep physics & latching
    def _on_substep(self, k: int) -> None:
        self._record_substep(k)
        self._apply_shuttle_forces()

    def _after_substeps(self) -> None:
        self._record_substep(self.cfg.decimation)
        self._locate_fall_substep()
        self._latch_ball_events()
        self._ball_cache = None

    def _apply_shuttle_forces(self) -> None:
        """Apply official quadratic aerodynamic drag + gravity in body frame (matches eval-play dual_agent_env).

        Must rotate force_w into body frame with ``is_global=False`` because Isaac Lab 2.3.2's
        ``permanent_wrench_composer`` caches link quaternions on step 0 and never refreshes them
        when ``is_global=True`` (which would corrupt forces on spinning shuttles).
        """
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
            # Read only the root and racket slices between control ticks.
            # ArticulationData otherwise clones and reorders the poses of every link.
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
        self.fall_substep = torch.where(earliest_h >= 0, d - 1 - earliest_h, torch.full_like(earliest_h, d))

    def _latch_ball_events(self) -> None:
        d = self.cfg.decimation
        dev = self.device
        arange_n = torch.arange(self.num_envs, device=dev)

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
        self.contact_new = new

        # Separate contacts can start within one control tick. History is newest-first.
        prior_touch = torch.cat((self.contact_open.unsqueeze(0), active_touch[:-1]), dim=0)
        self.contact_count += (active_touch & ~prior_touch).sum(dim=0)
        self.contact_open = active_touch[-1].clone()
        self.double_hit_fault |= self.contact_count >= 2

        if new.any():
            ids = new.nonzero(as_tuple=False).squeeze(-1)
            # Contact sensor history samples the state after each physics step.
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

            hr = self.cfg.hit_rewards
            self.sweet_hit[ids] = (loc_y / hr.sweet_half_y).square() + (loc_z / hr.sweet_half_z).square() <= 1.0
            self.collider_hit[ids] = (loc_y.abs() <= hr.collider_half_y) & (loc_z.abs() <= hr.collider_half_z)
            self.contact_z_w[ids] = ball_p[:, 2] - self.scene.env_origins[ids, 2]
            self.hit_x[ids] = ball_p[:, 0] - self.scene.env_origins[ids, 0]
            contact_yaw = yaw_from_quat(self._rec["root_quat"][k, ids])
            self.shot_contact_yaw[ids] = contact_yaw
            self.shot_contact_racket_vel_h[ids] = world_to_heading(self._rec["racket_vel"][k, ids], contact_yaw)
            contact_y = world_to_heading(ball_p - self._rec["root_pos"][k, ids], contact_yaw)[:, 1]
            self.shot_contact_y_h[ids] = contact_y
            on_right = contact_y <= 0.0
            self.shot_contact_on_right[ids] = on_right
            face_on_right = on_right
            if hr.face_from_latched_side:
                required = self.shot_required_side[ids]
                face_on_right = torch.where(required != 0, required < 0, on_right)
            self.shot_face_on_right[ids] = face_on_right
            self.shot_eval_face_nx[ids] = normal[:, 0]
            self.shot_contact_face_nx[ids] = normal[:, 0]
            self.shot_contact_face_nz[ids] = normal[:, 2]
            # Struck face from the substep BEFORE contact: the side of the racket plane the shuttle approached
            # from, so a shuttle that sinks into the thin collider during the contact substep cannot flip it.
            pre = k - 1
            pre_normal = matrix_from_quat(self._rec["racket_quat"][pre, ids])[:, :, 0]
            struck = RW.struck_racket_face(self._rec["ball_pos"][pre, ids] - self._rec["center"][pre, ids], pre_normal)
            required = torch.where(face_on_right, RW.FOREHAND, RW.BACKHAND).to(torch.int8)
            aim_off, elev = RW.face_court_aim(
                ball_p - self.scene.env_origins[ids], normal, struck, max_up_deg=hr.face_aim_max_up_deg
            )
            self.shot_struck_face[ids] = struck
            self.shot_required_stroke[ids] = required
            self.shot_face_aim_off_deg[ids] = aim_off
            self.shot_face_elev_deg[ids] = elev
            match, err, score, mult = RW.contact_face_terms(
                struck,
                required,
                self.is_serve_shot[ids],
                pre_normal,
                self.shot_target_normal[ids],
                normal_sigma=hr.target_normal_sigma,
                normal_sigma_wide=hr.target_normal_sigma_wide,
                wrong_face_scale=hr.wrong_face_reward_scale,
            )
            self.shot_face_match[ids] = match
            self.shot_normal_err_deg[ids] = torch.rad2deg(err)
            self.shot_face_score[ids] = score
            self.shot_face_mult[ids] = mult
            # Note: episode_length_buf will be incremented by +1 right after _after_substeps()
            self.contact_step[ids] = self.episode_length_buf[ids] + 1
            self.hit_time[ids] = self.clock[ids] + k * self.physics_dt
            self.has_contact[ids] = True
            self._prev_dirty[ids] = True
            self.high_serve_fault[ids] = serve_height_fault(self.contact_z_w[ids], self.is_serve_shot[ids])

        # 1 ms substep net crossing, net fault, and landing adjudication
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
        clear_now = first_over < first_into
        self.actual_net_z = torch.where(clear_now, z_c[first_over.clamp(max=d - 1), arange_n], self.actual_net_z)
        self.has_crossed_net |= clear_now
        self.has_net_fault |= first_into < first_over

        first = (first_ground < d) & (~self.has_landed) & self.ball_active
        self.miss_event.zero_()
        if first.any():
            k_g = first_ground.clamp(max=d - 1)
            xy = nxt[k_g, arange_n, :2]
            self.landing_xy = torch.where(first.unsqueeze(-1), xy, self.landing_xy)
            self.land_time = torch.where(first, self.clock + (k_g + 1) * self.physics_dt, self.land_time)
            inside = (
                (xy[:, 0] > court.net_x)
                & (xy[:, 0] <= court.half_length)
                & (xy[:, 1].abs() <= court.singles_half_width)
            )
            self.has_landed_in |= first & inside & self.has_crossed_net
            self.has_landed |= first
            # Untouched ball hitting own side = miss
            miss_now = first & (~self.has_contact) & (xy[:, 0] <= court.net_x)
            self.miss_event = miss_now
            self.missed |= miss_now

        self.fault |= (
            self.high_serve_fault
            | self.double_hit_fault
            | self.has_net_fault
            | (self.has_contact & self.has_landed & ~self.has_crossed_net)
        )

    # ================================================================== Ball launch & shot lifecycle
    def _clear_shot(self, env_ids: torch.Tensor) -> None:
        self.shot_id[env_ids] += 1
        for buf in (
            self.is_serve_shot,
            self.has_contact,
            self.contact_new,
            self.contact_open,
            self.sweet_hit,
            self.collider_hit,
            self.high_serve_fault,
            self.double_hit_fault,
            self.has_crossed_net,
            self.has_net_fault,
            self.has_landed,
            self.has_landed_in,
            self.miss_event,
            self.missed,
            self.approach_paid,
            self.pred40_done,
            self.net_paid,
            self.land_paid,
            self.landed_in_final,
            self.fault,
            self.fault_paid,
            self.shot_logged,
        ):
            buf[env_ids] = False
        self.contact_step[env_ids] = -1
        self.contact_count[env_ids] = 0
        self.contact_z_w[env_ids] = 0.0
        self.hit_time[env_ids] = -1.0
        self.hit_x[env_ids] = 0.0
        self.land_time[env_ids] = -1.0
        self.min_racket_ball_dist[env_ids] = 10.0
        self.step_min_rb_dist[env_ids] = 10.0
        self.step_in_approach_win[env_ids] = False
        self.best_approach_kern[env_ids] = 0.0
        self.chase_min_dist[env_ids] = 10.0
        self.chase_peak_speed_shot[env_ids] = 0.0
        self.chase_evidence_start_dist[env_ids] = 0.0
        self.chase_evidence_progress[env_ids] = 0.0
        self.actual_net_z[env_ids] = float("nan")
        self.shot_chase_distance[env_ids] = float("nan")
        self.shot_chase_available_time[env_ids] = float("nan")
        self.pred40_land_err[env_ids] = float("nan")
        self.pred40_net_z[env_ids] = float("nan")
        self.shot_paid[env_ids] = 0.0
        self.shot_end_time[env_ids] = math.inf
        self.shot_ball_high[env_ids] = False
        self.shot_need_jump[env_ids] = False
        self.shot_jumped[env_ids] = False
        self.shot_jump_lead_s[env_ids] = float("nan")
        self.shot_jump_height_m[env_ids] = 0.0
        self.shot_jump_root_z[env_ids] = 0.0
        self.contact_air_score[env_ids] = 0.0
        self.shot_airborne_hit[env_ids] = False
        self.shot_side_latched[env_ids] = False
        self.shot_prefer_forehand[env_ids] = True
        self.shot_contact_on_right[env_ids] = True
        self.shot_required_side[env_ids] = 0
        self.shot_face_on_right[env_ids] = True
        self.shot_contact_y_h[env_ids] = float("nan")
        self.shot_contact_yaw[env_ids] = float("nan")
        self.shot_contact_racket_vel_h[env_ids] = float("nan")
        self.shot_eval_face_nx[env_ids] = float("nan")
        self.shot_contact_face_nx[env_ids] = float("nan")
        self.shot_contact_face_nz[env_ids] = float("nan")
        self.shot_face_mult[env_ids] = 1.0
        self.shot_struck_face[env_ids] = 0
        self.shot_required_stroke[env_ids] = 0
        self.shot_face_aim_off_deg[env_ids] = float("nan")
        self.shot_face_elev_deg[env_ids] = float("nan")
        self.shot_face_score[env_ids] = 1.0
        self.shot_face_match[env_ids] = True
        self.shot_normal_err_deg[env_ids] = float("nan")

    def _park_ball(self, env_ids: torch.Tensor) -> None:
        super()._park_ball(env_ids)
        self.ball_active[env_ids] = False
        self._prev_dirty[env_ids] = False
        self._prev_age[env_ids] = 0
        self.feed_time[env_ids] = math.inf
        self.fed[env_ids] = False
        self.rally_next_feed_t[env_ids] = math.inf
        self._clear_shot(env_ids)

    def launch_ball(
        self, env_ids: torch.Tensor, pos_local: torch.Tensor, vel_w: torch.Tensor, is_serve: bool = False
    ) -> None:
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = pos_local + self.scene.env_origins[env_ids]
        state[:, 3] = 1.0
        state[:, 7:10] = vel_w
        self.shuttle.write_root_state_to_sim(state, env_ids=env_ids)
        self._clear_shot(env_ids)
        self.is_serve_shot[env_ids] = is_serve
        self._plan_target_normal(env_ids, pos_local, vel_w)
        self.ball_active[env_ids] = True
        self._prev_dirty[env_ids] = True
        self._prev_age[env_ids] = 0
        # Assign fresh recovery defense home position behind center line
        hcfg = self.cfg.hit
        m = len(env_ids)
        hx = hcfg.home_defense_x[0] + torch.rand(m, device=self.device) * (
            hcfg.home_defense_x[1] - hcfg.home_defense_x[0]
        )
        hy = (torch.rand(m, device=self.device) * 2.0 - 1.0) * hcfg.home_defense_y
        self.stand_target[env_ids] = torch.stack((hx, hy), dim=-1)
        self.target_yaw[env_ids] = 0.0
        self.command_scored[env_ids] = True
        self.retarget_time[env_ids] = math.inf
        self.min_dist_so_far[env_ids] = (self._root_local()[env_ids, :2] - self.stand_target[env_ids]).norm(dim=-1)
        # Optional Stage 2C in-flight trunk disturbance (gated to L4 when per-env skill ladder is active)
        if hcfg.inflight_push_prob > 0.0:
            will_push = torch.rand(m, device=self.device) < hcfg.inflight_push_prob
            if self.skill_ladder is not None:
                will_push = will_push & (self.skill_ladder.ep_level[env_ids] >= NUM_SKILL_LEVELS - 1)
            delay = 0.25 + torch.rand(m, device=self.device) * 0.55
            self.inflight_push_t[env_ids] = torch.where(
                will_push, self.clock[env_ids] + delay, torch.full((m,), math.inf, device=self.device)
            )
        else:
            self.inflight_push_t[env_ids] = math.inf

    def _plan_target_normal(self, env_ids: torch.Tensor, pos_local: torch.Tensor, vel_w: torch.Tensor) -> None:
        """Target racket-face normal for the shot just launched (reward side only, never observed).

        Predicted hit point: the shuttle's descending 1.05 m crossing, the chase anchor's height. Ideal return:
        the slowest launch from there to the commanded landing point, or the one matching the commanded arc
        where an arc reward applies. Target normal: the face that turns the incoming velocity at the hit point
        into that return. The same normal serves a forehand and a backhand; only the face compared differs.
        """
        hr = self.cfg.hit_rewards
        pv = BS.preview_ball_trajectory_fast(pos_local, vel_w)
        net_z = None
        if hr.arc_match > 0.0:
            arc_on = self._episode_is_2b(env_ids)
            if isinstance(arc_on, bool):
                arc_on = torch.full((len(env_ids),), arc_on, dtype=torch.bool, device=self.device)
            if arc_on.any():
                z = RW.arc_net_height(self.shot_arc[env_ids], tempo=hr.use_tempo_arc)
                net_z = torch.where(arc_on, z, torch.full_like(z, float("nan")))
        v_out = BF.ideal_return_velocity(
            pv["p105"], self.target_landing_court[env_ids], net_z, flight_times=hr.ideal_flight_times
        )
        self.shot_target_normal[env_ids] = RW.target_face_normal(pv["v105"], v_out)

    # ================================================================== Stateless ball state & preview
    def _get_ball_state(self) -> dict:
        if self._ball_cache is not None:
            return self._ball_cache
        ball_pos = self.shuttle.data.root_pos_w - self.scene.env_origins
        ball_vel = self.shuttle.data.root_lin_vel_w

        # Optional tiny 2C observation noise (obs only; gated to graduated L4 envs when skill ladder is active)
        noise_m = self.cfg.hit.ball_obs_noise_m
        noisy: torch.Tensor | bool = noise_m > 0.0
        if noise_m > 0.0:
            if self.skill_ladder is not None:
                noisy = self.skill_ladder.ep_level >= NUM_SKILL_LEVELS - 1
                nm = noisy.unsqueeze(-1)
            else:
                nm = 1.0
            obs_pos = ball_pos + nm * (torch.rand_like(ball_pos) * 2.0 - 1.0) * noise_m
            obs_vel = ball_vel + nm * (torch.rand_like(ball_vel) * 2.0 - 1.0) * (noise_m * 4.0)
        else:
            obs_pos, obs_vel = ball_pos, ball_vel

        ball_inc, is_serve, _, _ = BS.compute_ball_flags(obs_pos, obs_vel)

        # Free-flight RK4 cache: only recompute on launch, post-contact (<=40 ms), height crossing,
        # noisy obs (2C), or periodic 0.20 s drift sync; otherwise advance countdown timers by step_dt.
        pc = self._prev_cache
        active_fly = self.ball_active & (~self.has_landed)
        step_changed = self._prev_last_step != int(self.common_step_counter)
        if step_changed:
            dt = self.step_dt
            post_hit_fresh = self.has_contact & (self.episode_length_buf <= self.contact_step + 2)
            cross_soon = (
                ((pc["t14"] > 0.0) & (pc["t14"] <= dt))
                | ((pc["t105"] > 0.0) & (pc["t105"] <= dt))
                | ((pc["t075"] > 0.0) & (pc["t075"] <= dt))
            )
            need = active_fly & (self._prev_dirty | post_hit_fresh | cross_soon | (self._prev_age >= 10) | noisy)
            cached = active_fly & (~need)
            if cached.any():
                for tk in ("t14", "t105", "t075", "t_land"):
                    pc[tk] = torch.where(cached, (pc[tk] - dt).clamp_min(0.0), pc[tk])
                # Keep already-below descending height targets synced to current shuttle state
                desc = obs_vel[:, 2] <= 0.0
                for pk, tk, h_val in (
                    ("p14", "t14", BS.HEIGHT_HIGH),
                    ("p105", "t105", BS.HEIGHT_MID),
                    ("p075", "t075", BS.HEIGHT_LOW),
                ):
                    at_now = (cached & desc & (obs_pos[:, 2] <= h_val) & (pc[tk] <= 1e-5)).unsqueeze(-1)
                    pc[pk] = torch.where(at_now, obs_pos, pc[pk])
                at105 = (cached & desc & (obs_pos[:, 2] <= BS.HEIGHT_MID) & (pc["t105"] <= 1e-5)).unsqueeze(-1)
                pc["v105"] = torch.where(at105, obs_vel, pc["v105"])
                self._prev_age = torch.where(cached, self._prev_age + 1, self._prev_age)
            self._prev_last_step = int(self.common_step_counter)
        else:
            need = active_fly & self._prev_dirty

        r_ids = need.nonzero(as_tuple=False).squeeze(-1)
        if r_ids.numel() > 0:
            sub_prev = BS.preview_ball_trajectory_fast(obs_pos[r_ids], obs_vel[r_ids])
            for k, val in sub_prev.items():
                pc[k][r_ids] = val
            self._prev_dirty[r_ids] = False
            self._prev_age[r_ids] = 0

        preview = pc
        t_pred_hit, p_anchor_xy = BS.causal_intercept_anchor(preview)
        # Stage 2D Scheme A: when smash is commanded (shot_arc < -0.25) or a deep overhead clear heads
        # past -6.30 m, anchor on the early 1.40 m high point p14 so the robot arrives early to jump-intercept!
        if self.cfg.hit_rewards.use_tempo_arc:
            use_hi = (
                (preview["t14"] > 1e-4) & ((self.shot_arc < -0.25) | (preview["land_p"][:, 0] < -6.30)) & (~is_serve)
            )
            hi_xy = torch.stack(
                (preview["p14"][:, 0].clamp(-7.40, -0.40), preview["p14"][:, 1].clamp(-3.20, 3.20)), dim=-1
            )
            t_pred_hit = torch.where(use_hi, preview["t14"], t_pred_hit)
            p_anchor_xy = torch.where(use_hi.unsqueeze(-1), hi_xy, p_anchor_xy)

        self._ball_cache = {
            "ball_pos": ball_pos,
            "ball_vel": ball_vel,
            "obs_pos": obs_pos,
            "obs_vel": obs_vel,
            "ball_inc": ball_inc,
            "is_serve": is_serve,
            "preview": preview,
            "t_pred_hit": t_pred_hit,
            "p_anchor_xy": p_anchor_xy,
        }
        return self._ball_cache

    # ================================================================== Task updates & multi-rally
    eval_feed_plan: Stage2FeedPlan | None = None

    def _sample_eval_command(self, ids: torch.Tensor, shot: int | torch.Tensor) -> None:
        plan = self.eval_feed_plan
        assert plan is not None
        self.target_landing_court[ids] = plan.target[ids, shot]
        self.shot_arc[ids] = plan.arc[ids, shot]

    def _sample_hit_target(self, ids: torch.Tensor, full_court: bool) -> None:
        cfg = self.cfg.hit
        bounds = (
            (cfg.target_x_2b, cfg.target_y_2b, cfg.arc_range_2b)
            if full_court
            else (cfg.target_x_2a, cfg.target_y_2a, cfg.arc_range_2a)
        )
        self.target_landing_court[ids], self.shot_arc[ids] = BF.sample_target_command(len(ids), self.device, *bounds)

    def _sample_receive_and_target(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        plan = self.eval_feed_plan
        if plan is not None:
            shot = self.rally_shots_done[ids]
            self._sample_eval_command(ids, shot)
            return plan.start[ids, shot], plan.velocity[ids, shot]
        full_court = self._episode_is_2b(ids)
        if isinstance(full_court, bool):
            return self._sample_training_feed(ids, full_court)
        start = torch.empty((len(ids), 3), device=self.device)
        vel = torch.empty_like(start)
        for stage, mask in ((False, ~full_court), (True, full_court)):
            group = ids[mask]
            if len(group):
                start[mask], vel[mask] = self._sample_training_feed(group, stage)
        return start, vel

    def _sample_training_feed(self, ids: torch.Tensor, full_court: bool) -> tuple[torch.Tensor, torch.Tensor]:
        hcfg, dev = self.cfg.hit, self.device
        n = len(ids)
        self._sample_hit_target(ids, full_court)
        ladder = self.skill_ladder
        if ladder is not None and ladder.windowed:
            level_one = ladder.ep_level[ids] == 1
            sign = 2 * ladder.episode_drill[ids] - 1
            arc_lo, arc_hi = hcfg.arc_range_2b
            min_abs = ladder.cfg.l1_min_arc_magnitude
            max_abs = torch.where(sign > 0, arc_hi, -arc_lo)
            arc = self.shot_arc[ids]
            directed_arc = sign * (min_abs + (max_abs - min_abs) * torch.rand_like(arc))
            self.shot_arc[ids] = torch.where(level_one, directed_arc, arc)

        # Incoming ball from 2C stratified pool (L4 only under skill ladder) or synthetic ballistic feeder
        use_pool = (
            torch.rand(n, device=dev) < hcfg.pool_fraction
            if (self.ball_pool is not None and hcfg.pool_fraction > 0.0)
            else torch.zeros(n, dtype=torch.bool, device=dev)
        )
        if self.skill_ladder is not None:
            use_pool = use_pool & (self.skill_ladder.ep_level[ids] >= NUM_SKILL_LEVELS - 1)
        start = torch.empty((n, 3), device=dev)
        vel = torch.empty((n, 3), device=dev)
        if use_pool.any():
            p_pos, p_vel = self.ball_pool.sample(int(use_pool.sum().item()))
            start[use_pool] = p_pos
            vel[use_pool] = p_vel
        if (~use_pool).any():
            syn_mask = ~use_pool
            syn_ids = ids[syn_mask]
            robot_xy = self._root_local()[syn_ids, :2]
            flight_r = hcfg.receive_flight_s_2b if full_court else hcfg.receive_flight_s_2a
            height_r = hcfg.receive_height_2b if full_court else hcfg.receive_height_2a
            ccfg = self.cfg.hit_curriculum
            dist_min_env: torch.Tensor | None = None
            dist_max_env: torch.Tensor | None = None
            lateral = {}
            if self.skill_ladder is not None:
                dist_min_env, dist_max_env = self.skill_ladder.dist_bounds(syn_ids)
                if ladder.windowed:
                    lateral = {
                        "lateral_heading": self._yaw()[syn_ids],
                        "lateral_side": torch.where(
                            ladder.ep_level[syn_ids] == 0, 2 * ladder.episode_drill[syn_ids] - 1, 0
                        ),
                    }
            elif not full_court and hcfg.lateral_drill_2a:
                # Balanced forehand / backhand drill: every near-body feed goes to a random side of the body.
                side = torch.randint(0, 2, (len(syn_ids),), device=dev) * 2 - 1
                lateral = {"lateral_heading": self._yaw()[syn_ids], "lateral_side": side}
            elif full_court and self.hit_2ab_curriculum is not None:
                dist_max_env = self._dist_table[self.hit_2ab_curriculum.ep_level[syn_ids] - 1]
            elif full_court and ccfg.enabled and ccfg.per_env_dist:
                dist_max_env = self._dist_table[self.env_dist_level[syn_ids]]
            # Dedicated near-range overhead jump-smash drills: force downward smash command shot_arc in [-1.0, -0.5]
            js_mask = None
            if full_court and hcfg.jump_smash_drill_prob > 0.0:
                js_mask = torch.rand(len(syn_ids), device=dev) < float(hcfg.jump_smash_drill_prob)
                if js_mask.any():
                    js_ids = syn_ids[js_mask]
                    self.shot_arc[js_ids] = -1.0 + 0.5 * torch.rand(len(js_ids), device=dev)
            near_max = (
                self.cur_receive_dist
                if self.hit_2ab_curriculum is None
                else min(hcfg.receive_dist_start, ccfg.dist_levels[0])
            )
            near_min = (
                min(hcfg.lateral_drill_min_dist, near_max)
                if lateral and self.skill_ladder is None and not full_court
                else 0.0
            )
            feed = BF.sample_incoming_feed(
                robot_xy=robot_xy,
                dist_range=(near_min, near_max),
                flight_time_range=flight_r,
                hit_height_range=height_r,
                target_bounds=hcfg.receive_target_bounds,
                max_req_move_speed=hcfg.receive_max_req_speed,
                min_time_margin=hcfg.receive_min_time_margin,
                dist_min_per_env=dist_min_env,
                dist_max_per_env=dist_max_env,
                dist_buckets=(
                    hcfg.receive_dist_buckets
                    if full_court and self.skill_ladder is None and self.hit_2ab_curriculum is None
                    else None
                ),
                high_intercept_prob=hcfg.high_intercept_prob if full_court else 0.0,
                high_intercept_height=hcfg.high_intercept_height,
                jump_smash_drill_mask=js_mask,
                jump_smash_dist_range=hcfg.jump_smash_dist_range,
                jump_smash_flight_range=hcfg.jump_smash_flight_range,
                **lateral,
            )
            start[syn_mask] = feed["start"]
            vel[syn_mask] = feed["velocity"]
        return start, vel

    def _update_task(self) -> None:
        eps = self.physics_dt * 0.1
        hcfg = self.cfg.hit

        # Anneal 2A exploration bridges once promoted to 2B
        if self.hit_2ab_curriculum is None and self.in_2b_plus and self.bridge_scale > 0.0:
            self.bridge_anneal_step += 1
            anneal_n = max(1, self.cfg.hit_curriculum.bridge_anneal_steps)
            self.bridge_scale = max(0.0, 1.0 - float(self.bridge_anneal_step) / float(anneal_n))

        # 1. Stage 1 locomotion schedule for HIT_LOCO envs (and recovery hold tracking)
        super()._update_task()
        # Keep non-loco envs from being prematurely closed by Stage 1's window_end
        is_loco = self.hit_task == HIT_LOCO
        self.task_done = torch.where(is_loco, self.task_done, torch.zeros_like(self.task_done))

        # 2. Launch scheduled initial feeds (serve release / receive feed)
        due_feed = (~is_loco) & (~self.fed) & (self.clock >= self.feed_time - eps)
        if due_feed.any():
            ids = due_feed.nonzero(as_tuple=False).squeeze(-1)
            srv_mask = self.hit_task[ids] == HIT_SERVE
            if srv_mask.any():
                s_ids = ids[srv_mask]
                rel = torch.tensor(BF.SERVE_RELEASE_LOCAL, device=self.device).expand(len(s_ids), 3)
                self.launch_ball(s_ids, rel, torch.zeros_like(rel), is_serve=True)
            if (~srv_mask).any():
                r_ids = ids[~srv_mask]
                # Re-solve feed against robot's live xy (important for moving starts in 2B/2C!)
                start, vel = self._sample_receive_and_target(r_ids)
                self.launch_ball(r_ids, start, vel, is_serve=False)
            self.fed[ids] = True
            self._ball_cache = None

        # 3. Optional Stage 2C in-flight trunk push (skip sync entirely when disabled)
        if hcfg.inflight_push_prob > 0.0:
            due_push = self.ball_active & (~self.has_contact) & (self.clock >= self.inflight_push_t - eps)
            if due_push.any():
                ids = due_push.nonzero(as_tuple=False).squeeze(-1)
                m = len(ids)
                mag = hcfg.inflight_push_vel[0] + torch.rand(m, device=self.device) * (
                    hcfg.inflight_push_vel[1] - hcfg.inflight_push_vel[0]
                )
                ang = torch.rand(m, device=self.device) * (2.0 * math.pi)
                vel = self.robot.data.root_vel_w[ids].clone()
                vel[:, 0] += mag * ang.cos()
                vel[:, 1] += mag * ang.sin()
                self.robot.write_root_velocity_to_sim(vel, env_ids=ids)
                self.inflight_push_t[ids] = math.inf

        # 4. Compute substep-exact min sweet-spot-to-ball distance inside hitting window (1 ms / 2 ms precision)
        rec_b = self._rec["ball_pos"] - self.scene.env_origins.unsqueeze(0)  # (d+1, N, 3)
        sub_dist = (self._rec["center"] - self._rec["ball_pos"]).norm(dim=-1)  # (d+1, N), env_origins cancels
        # Track whether incoming shot reaches overhead height (> 1.65 m) on own half before contact
        own_high = (
            self.ball_active.unsqueeze(0)
            & (~self.has_contact).unsqueeze(0)
            & (~self.is_serve_shot).unsqueeze(0)
            & (rec_b[..., 0] < 0.0)
            & (rec_b[..., 2] > 1.65)
        ).any(dim=0)
        self.shot_ball_high |= own_high

        # Serve upper window capped at 1.45 m so approach bridge never rewards high-serve faults (> 1.15 m)
        z_hi = torch.where(
            self.is_serve_shot, torch.full_like(self.clock, 1.45), torch.full_like(self.clock, hcfg.approach_z_hi)
        )
        sub_win = (
            self.ball_active.unsqueeze(0)
            & (rec_b[..., 0] < 0.0)
            & (rec_b[..., 2] >= 0.40)
            & (rec_b[..., 2] <= z_hi.unsqueeze(0))
        )
        self._sub_rb_dist = torch.where(sub_win, sub_dist, torch.full_like(sub_dist, 10.0))
        step_min_d = self._sub_rb_dist.amin(dim=0)
        in_win = sub_win.any(dim=0) & (~self.has_contact) & (~is_loco) & (~self.fallen)
        self.step_min_rb_dist = step_min_d
        self.step_in_approach_win = in_win
        self.min_racket_ball_dist = torch.where(
            in_win, torch.minimum(self.min_racket_ball_dist, step_min_d), self.min_racket_ball_dist
        )

        # 5. Update per-shot completion / anti-suicide minimum window / multi-rally chaining
        # Mark shot end time on miss or fault
        bad_shot = (~is_loco) & (self.miss_event | (self.fault & torch.isinf(self.shot_end_time)))
        fault_end = torch.maximum(self.clock + hcfg.post_land_tail_s, self.hit_time + hcfg.post_hit_recover_s)
        bad_end = torch.where(self.fault, fault_end, self.clock + hcfg.post_land_tail_s)
        self.shot_end_time = torch.where(bad_shot, bad_end, self.shot_end_time)

        # After landing following contact: enforce max(t_land + 0.3 s, t_hit + 1.8 s)
        landed_hit = (~is_loco) & self.has_contact & self.has_landed & torch.isinf(self.shot_end_time)
        if landed_hit.any():
            # In pure target-tracking mode (land_in == 0), continue multi-rally on any clean net-clearing return
            rally_ok = (
                (self.has_crossed_net & (~self.has_net_fault))
                if self.cfg.hit_rewards.land_in <= 0.0
                else self.has_landed_in
            )
            is_more_rally = (
                (self.hit_task == HIT_RALLY)
                & (self.rally_shots_done + 1 < self.rally_target_shots)
                & rally_ok
                & (~self.fault)
            )
            # Final shot (or failed rally shot): hold until anti-suicide window completes
            end_t = torch.maximum(self.land_time + hcfg.post_land_tail_s, self.hit_time + hcfg.post_hit_recover_s)
            final_mask = landed_hit & (~is_more_rally)
            self.shot_end_time = torch.where(final_mask, end_t, self.shot_end_time)

            # Non-final legal rally shot: schedule next incoming feed without resetting robot!
            chain_mask = landed_hit & is_more_rally & torch.isinf(self.rally_next_feed_t)
            if chain_mask.any():
                c_ids = chain_mask.nonzero(as_tuple=False).squeeze(-1)
                plan = self.eval_feed_plan
                if plan is not None:
                    rec_d = plan.recovery[c_ids, self.rally_shots_done[c_ids]]
                else:
                    lo, hi = hcfg.rally_recover_s
                    rec_d = lo + torch.rand(len(c_ids), device=self.device) * (hi - lo)
                self.rally_next_feed_t[c_ids] = torch.maximum(self.clock[c_ids] + 0.10, self.hit_time[c_ids] + rec_d)

        # Launch chained next shot in multi-rally (preserving robot momentum & delay buffers!)
        chain_due = (
            (self.hit_task == HIT_RALLY) & (~self.fallen) & (~self.fault) & (self.clock >= self.rally_next_feed_t - eps)
        )
        if chain_due.any():
            ids = chain_due.nonzero(as_tuple=False).squeeze(-1)
            self._record_completed_shots(ids, finished=False)
            legal_c = self.has_landed_in[ids] & (~self.fault[ids])
            self._update_per_env_dist(ids, legal_c & (~self.fallen[ids]))
            self.rally_shots_done[ids] += 1
            self.rally_legal_shots[ids] += legal_c.long()
            self.rally_next_feed_t[ids] = math.inf
            start, vel = self._sample_receive_and_target(ids)
            self.launch_ball(ids, start, vel, is_serve=False)
            self._ball_cache = None

        self.task_done |= (~is_loco) & (self.clock >= self.shot_end_time - eps)

    def _episode_end_flags(self, external_timeout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 2 shot/rally task_done is terminal; HIT_LOCO window_end remains a truncation."""
        shot_done = self.task_done & (self.hit_task != HIT_LOCO)
        loco_done = self.task_done & (self.hit_task == HIT_LOCO)
        return episode_end_flags(self.fallen, shot_done, external_timeout | loco_done)

    # ================================================================== Observations (frozen 217 / 241)
    def _compute_obs(self) -> dict:
        data = self.robot.data
        root = self._root_local()
        yaw = self._yaw()
        q_rel = data.joint_pos - self.contract.default_q
        lin_vel_h = world_to_heading(data.root_lin_vel_w, yaw)
        normal = quat_apply(data.body_link_quat_w[:, self.racket_id], self._unit[0].expand(self.num_envs, 3))
        hist = self.history.fields()
        heading_err = wrap_to_pi(self.target_yaw - yaw)

        bstate = self._get_ball_state()
        actor = OL.build_actor_obs(
            root_pos_court=root,
            yaw=yaw,
            gravity_b=data.projected_gravity_b,
            lin_vel_h=lin_vel_h,
            ang_vel_b=data.root_ang_vel_b,
            q_rel=q_rel,
            qd=data.joint_vel,
            last_a_sent=self.a_sent,
            hist1_q_rel=hist["hist1_q_rel"],
            hist1_a_sent=hist["hist1_a_sent"],
            hist2_q_rel=hist["hist2_q_rel"],
            hist2_a_sent=hist["hist2_a_sent"],
            racket_pos_h=world_to_heading(data.body_link_pos_w[:, self.sweet_id] - data.root_pos_w, yaw),
            racket_vel_h=world_to_heading(data.body_com_lin_vel_w[:, self.sweet_id], yaw),
            racket_normal_h=world_to_heading(normal, yaw),
            ball_pos_court=bstate["obs_pos"],
            ball_vel_court=bstate["obs_vel"],
            preview=bstate["preview"],
            home_pos_court=self.stand_target,
            home_heading_err=heading_err,
            target_landing_court=self.target_landing_court,
            shot_arc=self.shot_arc,
            ball_incoming=bstate["ball_inc"],
            is_serve=bstate["is_serve"],
            req_stroke=torch.where(
                self.shot_side_latched & (~self.is_serve_shot),
                -self.shot_required_side,
                torch.zeros_like(self.shot_required_side),
            ).float(),
        )

        # Critic 24-dim privileged extras (with live stage_task_onehot & shot_progress_priv)
        feet_force = self._feet_force()
        sweet_pos = data.body_link_pos_w[:, self.sweet_id] - self.scene.env_origins
        rb_dist = (sweet_pos - bstate["ball_pos"]).norm(dim=-1)
        recover_rem = torch.where(
            self.has_contact,
            (self.cfg.hit_rewards.clawback_window_s - (self.clock - self.hit_time)).clamp(0.0, 2.0) / 2.0,
            torch.zeros_like(self.clock),
        )
        shot_priv = torch.stack(
            (
                (rb_dist / 4.0).clamp(0.0, 5.0),
                self.has_contact.float(),
                self.has_crossed_net.float(),
                self.has_landed_in.float(),
                recover_rem,
            ),
            dim=-1,
        )
        stage_onehot = self._stage_eye[self.hit_task]
        critic = OL.build_critic_obs(
            actor_obs=actor,
            true_lin_vel_h=lin_vel_h,
            foot_contact=(feet_force > s1b.FOOT_FORCE_THRESHOLD).float(),
            foot_force_norm=feet_force / self.robot_weight,
            racket_ang_vel_h=world_to_heading(data.body_com_ang_vel_w[:, self.racket_id], yaw),
            actuator_delays_norm=self.delay_steps * self.physics_dt / 0.04,
            stage_task_onehot=stage_onehot,
            shot_progress_priv=shot_priv,
        )
        return {"policy": actor, "critic": critic}

    def _compute_obs_idx(self, env_ids: torch.Tensor) -> dict:
        """Compute 217/241 observations ONLY for freshly reset ``env_ids`` (shuttle is parked -> zero RK4 cost)."""
        m = len(env_ids)
        data = self.robot.data
        root = data.root_pos_w[env_ids] - self.scene.env_origins[env_ids]
        yaw = yaw_from_quat(data.root_quat_w[env_ids])
        q_rel = data.joint_pos[env_ids] - self.contract.default_q
        lin_vel_h = world_to_heading(data.root_lin_vel_w[env_ids], yaw)
        normal = quat_apply(data.body_link_quat_w[env_ids, self.racket_id], self._unit[0].expand(m, 3))
        heading_err = wrap_to_pi(self.target_yaw[env_ids] - yaw)
        z_prev = {k: v[:m] for k, v in self._zero_preview.items()}

        actor = OL.build_actor_obs(
            root_pos_court=root,
            yaw=yaw,
            gravity_b=data.projected_gravity_b[env_ids],
            lin_vel_h=lin_vel_h,
            ang_vel_b=data.root_ang_vel_b[env_ids],
            q_rel=q_rel,
            qd=data.joint_vel[env_ids],
            last_a_sent=self.a_sent[env_ids],
            hist1_q_rel=self.history.q[0, env_ids],
            hist1_a_sent=self.history.a[0, env_ids],
            hist2_q_rel=self.history.q[1, env_ids],
            hist2_a_sent=self.history.a[1, env_ids],
            racket_pos_h=world_to_heading(data.body_link_pos_w[env_ids, self.sweet_id] - data.root_pos_w[env_ids], yaw),
            racket_vel_h=world_to_heading(data.body_com_lin_vel_w[env_ids, self.sweet_id], yaw),
            racket_normal_h=world_to_heading(normal, yaw),
            ball_pos_court=self._zero_ball_p[:m],
            ball_vel_court=self._zero_ball_v[:m],
            preview=z_prev,
            home_pos_court=self.stand_target[env_ids],
            home_heading_err=heading_err,
            target_landing_court=self.target_landing_court[env_ids],
            shot_arc=self.shot_arc[env_ids],
            ball_incoming=self._false_n[:m],
            is_serve=self._false_n[:m],
            req_stroke=self._false_n[:m],
        )
        feet_force = self.feet_contact.data.force_matrix_w[env_ids].norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]
        sweet_pos = data.body_link_pos_w[env_ids, self.sweet_id] - self.scene.env_origins[env_ids]
        ball_pos = self.shuttle.data.root_pos_w[env_ids] - self.scene.env_origins[env_ids]
        rb_dist = (sweet_pos - ball_pos).norm(dim=-1)
        shot_priv = torch.zeros((m, 5), device=self.device)
        shot_priv[:, 0] = (rb_dist / 4.0).clamp(0.0, 5.0)
        critic = OL.build_critic_obs(
            actor_obs=actor,
            true_lin_vel_h=lin_vel_h,
            foot_contact=(feet_force > s1b.FOOT_FORCE_THRESHOLD).float(),
            foot_force_norm=feet_force / self.robot_weight,
            racket_ang_vel_h=world_to_heading(data.body_com_ang_vel_w[env_ids, self.racket_id], yaw),
            actuator_delays_norm=self.delay_steps[env_ids] * self.physics_dt / 0.04,
            stage_task_onehot=self._stage_eye[self.hit_task[env_ids]],
            shot_progress_priv=shot_priv,
        )
        return {"policy": actor, "critic": critic}

    # ================================================================== Rewards (modular 3-stage split)
    def _compute_loco_and_recovery_terms(
        self,
        root: torch.Tensor,
        yaw: torch.Tensor,
        v_h: torch.Tensor,
        w_z: torch.Tensor,
        ball_inc: torch.Tensor,
        support: torch.Tensor,
        foot_vel: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Locomotion & post-hit home_pos recovery rewards (strictly masked OFF while ``ball_incoming == 1``)."""
        cfg, data = self.cfg.rewards, self.robot.data
        not_inc = (~ball_inc).float()
        is_loco = self.hit_task == HIT_LOCO

        e_p = world_to_heading(self.stand_target - root[:, :2], yaw)
        dist = e_p.norm(dim=-1)
        cap_along = RW.directional_cap(e_p, self._level_caps())
        v_ref, v_ref_mag = RW.braking_vel_ref(e_p, cap_along, a_brake=cfg.a_brake, r_dead=cfg.r_dead)
        heading_err = wrap_to_pi(self.target_yaw - yaw)
        w_ref = (heading_err / 0.5).clamp(-1.5, 1.5)

        racket_fail_ev = self.racket_fail_event & (~ball_inc)
        valid_cmd = (~(self.command_racket_failed & is_loco)).float()

        terms: dict[str, torch.Tensor] = {}
        vel_rew, track_narrow = RW.adaptive_vel_track(
            v_h,
            v_ref,
            cfg.vel_track_narrow,
            cfg.vel_track_wide,
            cfg.vel_track_lin,
            subtract_zero_baseline=cfg.subtract_zero_baseline,
        )
        terms["vel_track"] = not_inc * vel_rew
        yaw_err_sq = (w_z - w_ref).square()
        terms["yaw_track"] = not_inc * (
            cfg.yaw_track_narrow * RW.gauss(yaw_err_sq, 0.5) + cfg.yaw_track_wide * RW.gauss(yaw_err_sq, 1.0)
        )

        # Gait shaping when moving toward home_pos (outside stop_radius & not incoming)
        at_goal = dist < cfg.stop_radius
        moving_cmd = (v_ref_mag > cfg.gait_cmd_speed) | (w_ref.abs() > cfg.gait_cmd_yaw)
        gait = (moving_cmd & (~at_goal) & (~ball_inc)).float()
        touchdown = self.feet_contact.compute_first_contact(self.step_dt)[:, self.feet_sensor_order]
        air = self.feet_contact.data.last_air_time[:, self.feet_sensor_order]
        low_t, high_t = cfg.air_time_target
        score = (air / low_t).clamp(0.0, 1.0) - ((air - high_t) / high_t).clamp(0.0, 1.0)
        score = torch.where(air > cfg.air_time_min, score, torch.zeros_like(score))
        air_event = gait * (touchdown.float() * score).sum(-1)

        foot_pos = data.body_link_pos_w[:, self.foot_ids]
        sole_h = foot_pos[..., 2] - self.scene.env_origins[:, 2:3] - SOLE_OFFSET
        swing = (~support) & (foot_vel[..., :2].norm(dim=-1) > 0.15)
        low_c, high_c = cfg.clearance_band
        band = (
            RW.gauss((low_c - sole_h).clamp_min(0.0).square(), 0.03)
            + RW.gauss((sole_h - high_c).clamp_min(0.0).square(), 0.05)
            - 1.0
        )
        drag = ((1.0 - band) * swing).sum(-1) / swing.sum(-1).clamp_min(1)
        terms["foot_clearance"] = cfg.foot_clearance * gait * drag
        terms["both_feet_air"] = cfg.both_feet_air * gait * (~support.any(-1)).float()

        # Anti-turtle: home_pos / stop_* strictly masked OFF during ball_incoming == 1
        terms["goto_pos"] = not_inc * cfg.goto_pos * valid_cmd * RW.gauss(dist.square(), cfg.goto_pos_sigma)
        foot_only = (support.any(-1) & (~self.non_foot_support)).float()
        still_gate = not_inc * at_goal.float() * foot_only * valid_cmd
        terms["stop_speed"] = cfg.stop_speed * still_gate * RW.gauss(v_h.square().sum(-1), cfg.stop_speed_sigma)
        ang_sq = data.root_ang_vel_w.square().sum(-1)
        terms["stop_ang_vel"] = cfg.stop_ang_vel * still_gate * RW.gauss(ang_sq, cfg.stop_ang_sigma)
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        terms["hold_tilt"] = cfg.hold_tilt * still_gate * RW.gauss(tilt.square(), cfg.hold_tilt_sigma)
        terms["stop_heading"] = (
            cfg.stop_heading * still_gate * RW.gauss((1.0 - torch.cos(heading_err)).square(), cfg.stop_heading_sigma)
        )

        # Monotonic distance progress & early arrival for HIT_LOCO / post-hit recovery
        active_home = (~ball_inc) & (
            ((~self.command_scored) & (~self.command_racket_failed) & is_loco) | ((~is_loco) & self.has_contact)
        )
        prog_home, self.min_dist_so_far = RW.best_distance_progress(
            dist, self.min_dist_so_far, active_home, weight_per_meter=cfg.progress_best
        )
        t_ref = s1b.motion_reference(self.initial_distance)
        t_elapsed = (self.clock - self.command_issue).clamp_min(0.0)
        arrive_ev = RW.early_arrival_bonus(
            self.arrived_event & is_loco, t_ref, t_elapsed, cfg.arrive_base, cfg.arrive_speed_bonus
        )
        events = {
            "progress_best": prog_home,
            "early_arrive": arrive_ev,
            "feet_air_time": cfg.feet_air_time * air_event,
            "racket_fail": cfg.racket_fail * racket_fail_ev.float(),
        }
        ctx = {
            "dist": dist,
            "is_loco": is_loco,
            "moving_cmd": moving_cmd,
            "track_narrow": track_narrow,
        }
        return terms, events, ctx

    def _compute_chase_and_balance_terms(
        self,
        root: torch.Tensor,
        yaw: torch.Tensor,
        v_h: torch.Tensor,
        bstate: dict,
        support: torch.Tensor,
        foot_vel: torch.Tensor,
        dist: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        """Incoming-ball chase, nearest-side badminton stance, causal balance, jump telemetry & regularization."""
        cfg, hrcfg, data, dt = self.cfg.rewards, self.cfg.hit_rewards, self.robot.data, self.step_dt
        ball_inc = bstate["ball_inc"]
        t_pred_hit = bstate["t_pred_hit"]
        p_anchor_xy = bstate["p_anchor_xy"]

        dt_hit = self.clock - self.hit_time
        pre_swing = ball_inc & (t_pred_hit < hrcfg.swing_pre_window_s)
        post_low = self.has_contact & (dt_hit >= 0.0) & (dt_hit < hrcfg.swing_post_low_s)
        post_ramp = self.has_contact & (dt_hit >= hrcfg.swing_post_low_s) & (dt_hit <= hrcfg.swing_post_high_s)
        ramp_frac = (
            (dt_hit - hrcfg.swing_post_low_s) / max(hrcfg.swing_post_high_s - hrcfg.swing_post_low_s, 1e-6)
        ).clamp(0.0, 1.0)
        swing_mask = pre_swing | post_low
        sprint_mask = ball_inc | ((~ball_inc) & (dist > hrcfg.sprint_dist_thresh))
        anchor_dist = (root[:, :2] - p_anchor_xy).norm(dim=-1)
        chase_active = ball_inc & (~self.has_contact) & (~self.fallen)

        # Ball anchor in the robot's heading frame (x forward toward the net, y left). This is the ONE side
        # definition: the stroke latch below and the contact-side rule in `_latch_ball_events` both read y_h.
        rel_anchor_h = world_to_heading(p_anchor_xy - root[:, :2], yaw)

        # Latch the required stroke once per shot on the first active chase step, before the robot can move:
        # ball on the right -> forehand (+X face), on the left -> backhand (-X face).
        latch_now = chase_active & (~self.shot_side_latched)
        if latch_now.any():
            dy_ball = rel_anchor_h[:, 1]
            self.shot_prefer_forehand = torch.where(
                latch_now, dy_ball <= hrcfg.forehand_y_bias, self.shot_prefer_forehand
            )
            required = torch.where(dy_ball <= hrcfg.forehand_y_bias, -1, 1)
            required = torch.where(dy_ball.abs() < hrcfg.side_dead_zone_m, 0, required).to(torch.int8)
            self.shot_required_side = torch.where(latch_now, required, self.shot_required_side)
            self.shot_side_latched |= latch_now
        # Run to the predicted intercept itself; within chase_radius_floor the robot picks its own stance.
        chase_target_xy = p_anchor_xy
        chase_dist = (root[:, :2] - chase_target_xy).norm(dim=-1)

        # Causal balance & jump-height relaxation window + true vertical jump telemetry
        grav_mult = torch.ones_like(dt_hit)
        if hrcfg.sprint_grav_scale < 1.0:
            grav_mult = torch.where(sprint_mask, torch.full_like(grav_mult, hrcfg.sprint_grav_scale), grav_mult)
        grav_mult = torch.where(swing_mask, torch.full_like(grav_mult, hrcfg.swing_grav_low), grav_mult)
        grav_mult = torch.where(
            post_ramp, hrcfg.swing_grav_low + ramp_frac * (hrcfg.swing_grav_high - hrcfg.swing_grav_low), grav_mult
        )

        jump_win = (
            ball_inc
            & (~self.is_serve_shot)
            & (~self.has_contact)
            & (~self.fallen)
            & (t_pred_hit < hrcfg.jump_window_s)
            & (anchor_dist < 1.30)
        )
        both_air = ~support.any(dim=-1)
        is_true_jump = both_air & (root[:, 2] >= 0.74)
        self.shot_need_jump |= jump_win & ((bstate["obs_pos"][:, 2] > 1.45) | (self.shot_arc < -0.30))
        jump_active = (
            ball_inc
            & (~self.is_serve_shot)
            & (~self.has_contact)
            & (~self.fallen)
            & (t_pred_hit < 0.65)
            & (anchor_dist < 1.50)
            & is_true_jump
        )
        self.shot_jump_lead_s = torch.where(jump_active & (~self.shot_jumped), t_pred_hit, self.shot_jump_lead_s)
        self.shot_jumped |= jump_active
        pelvis_lift = (root[:, 2] - 0.67).clamp_min(0.0)
        self.shot_jump_height_m = torch.where(
            jump_active, torch.maximum(self.shot_jump_height_m, pelvis_lift), self.shot_jump_height_m
        )
        self.shot_jump_root_z = torch.where(
            jump_win, torch.maximum(self.shot_jump_root_z, root[:, 2]), self.shot_jump_root_z
        )

        jump_band_win = jump_win | (self.has_contact & (dt_hit >= 0.0) & (dt_hit < 0.45))
        base_h_cost = RW.elastic_height_cost(root[:, 2], cfg.root_height_nominal, band=hrcfg.root_height_band)
        if hrcfg.airborne_contact_bonus > 0.0 and hrcfg.root_height_band is not None:
            jump_h_cost = RW.elastic_height_cost(
                root[:, 2], cfg.root_height_nominal, band=(hrcfg.root_height_band[0], hrcfg.jump_height_hi)
            )
            base_h_cost = torch.where(jump_band_win, jump_h_cost, base_h_cost)

        terms: dict[str, torch.Tensor] = {
            "gravity_xy": cfg.gravity_xy * grav_mult * data.projected_gravity_b[:, :2].square().sum(-1),
            "root_height": cfg.root_height * base_h_cost,
            "action_oob": cfg.action_oob * self.contract.oob_penalty(self.q_raw, self.q_target),
            "torque": cfg.torque * (data.applied_torque / self.rated_torque).square().mean(-1),
        }

        norm_power, raw_watts = RW.phase_joint_power_cost(
            data.applied_torque,
            data.joint_vel,
            self.rated_torque,
            swing_mask=swing_mask,
            right_arm_mask=self.right_arm_mask,
            chase_mask=sprint_mask,
            leg_mask=self.leg_mask,
            omega_ref=hrcfg.joint_power_omega_ref,
            neg_work_scale=hrcfg.joint_power_neg_scale,
            swing_arm_scale=hrcfg.joint_power_swing_arm_scale,
            swing_other_scale=hrcfg.joint_power_swing_other_scale,
            chase_leg_scale=hrcfg.joint_power_chase_leg_scale,
            idle_non_racket_mult=hrcfg.joint_power_idle_mult,
        )
        self.last_mech_power_w = raw_watts
        self.power_sum += raw_watts
        self.power_count += 1.0
        is_idle_now = (~sprint_mask) & (~swing_mask)
        self.idle_power_sum += raw_watts * is_idle_now.float()
        self.idle_power_cnt += is_idle_now.float()
        if hrcfg.joint_power != 0.0:
            terms["joint_power"] = hrcfg.joint_power * norm_power

        if hrcfg.chase_vel_weight > 0.0:
            terms["chase_vel"] = RW.chase_velocity_reward(
                root[:, :2],
                data.root_lin_vel_w[:, :2],
                chase_target_xy,
                chase_active,
                v_target=hrcfg.chase_vel_target,
                radius_floor=hrcfg.chase_vel_radius,
                weight=hrcfg.chase_vel_weight,
                turbo_boost=0.60 if self.hit_stage == "2c" else 0.0,
                v_fwd_h=v_h[:, 0],
                turn_radius=hrcfg.chase_turn_radius,
                turn_boost=hrcfg.chase_turn_boost,
            )
        dq = (self.q_target - self.prev_q_target) / dt
        terms["action_rate_legs"] = cfg.action_rate_legs * (
            dq[:, self.leg_ids] / cfg.action_rate_legs_scale
        ).square().mean(-1)
        terms["action_rate_arms"] = cfg.action_rate_arms * (
            dq[:, self.upper_ids] / cfg.action_rate_arms_scale
        ).square().mean(-1)
        normal_force = self.feet_contact.data.force_matrix_w[..., 2].abs().amax(-1)[:, self.feet_sensor_order]
        loaded = normal_force > cfg.foot_slip_force_frac * self.robot_weight
        slip = (foot_vel[..., :2].norm(dim=-1) / cfg.foot_slip_scale).square()
        terms["foot_slip"] = cfg.foot_slip * (slip * loaded).sum(-1) / loaded.sum(-1).clamp_min(1)
        if hrcfg.foot_impact_soft != 0.0:
            fi_cost = RW.foot_impact_soft_cost(normal_force, self.robot_weight, bw_thresh=hrcfg.foot_impact_bw_thresh)
            terms["foot_impact_soft"] = (
                RW.positive_elastic_reward(fi_cost, hrcfg.foot_impact_soft, scale=15.0)
                if hrcfg.foot_impact_soft > 0.0
                else hrcfg.foot_impact_soft * fi_cost
            )
        if hrcfg.head_quiet != 0.0 and len(self.head_ids) > 0:
            q_head_rel = data.joint_pos[:, self.head_ids] - self.contract.default_q[self.head_ids]
            h_cost = RW.head_gimbal_cost(q_head_rel, data.joint_vel[:, self.head_ids], dq[:, self.head_ids])
            terms["head_quiet"] = (
                RW.positive_elastic_reward(h_cost, hrcfg.head_quiet, scale=8.0)
                if hrcfg.head_quiet > 0.0
                else hrcfg.head_quiet * h_cost
            )
        terms["soft_limit"] = cfg.soft_limit * self.contract.soft_limit_excess(data.joint_pos).square().sum(-1)
        terms["non_foot_support"] = cfg.non_foot_support * self.non_foot_support.float()

        # Live biomechanics telemetry accumulators & monotonic chase distance progress
        spd_xy = data.root_lin_vel_w[:, :2].norm(dim=-1)
        self.peak_speed_ep = torch.maximum(self.peak_speed_ep, spd_xy)
        first_chase = chase_active & (self.chase_min_dist > 9.0)
        self.chase_evidence_target = torch.where(first_chase.unsqueeze(-1), chase_target_xy, self.chase_evidence_target)
        delta = self.chase_evidence_target - root[:, :2]
        evidence_dist = delta.norm(dim=-1)
        self.chase_evidence_start_dist = torch.where(first_chase, evidence_dist, self.chase_evidence_start_dist)
        progress = self.chase_evidence_start_dist - evidence_dist
        self.chase_evidence_progress = update_chase_peak_speed(self.chase_evidence_progress, progress, chase_active)
        toward_speed = (data.root_lin_vel_w[:, :2] * delta).sum(-1) / evidence_dist.clamp_min(1e-6)
        self.chase_peak_speed_shot = update_chase_peak_speed(
            self.chase_peak_speed_shot, toward_speed, chase_active & (evidence_dist > hrcfg.chase_vel_radius)
        )
        self.chase_peak_speed_ep = torch.maximum(self.chase_peak_speed_ep, self.chase_peak_speed_shot)
        self.shot_chase_distance = torch.where(first_chase, anchor_dist, self.shot_chase_distance)
        self.shot_chase_available_time = torch.where(first_chase, t_pred_hit, self.shot_chase_available_time)
        far_chase = chase_active & (chase_dist > hrcfg.chase_vel_radius)
        self.chase_speed_sum += spd_xy * far_chase.float()
        self.chase_speed_cnt += far_chase.float()
        required_backhand = self.shot_required_side > 0
        guard_target = torch.where(required_backhand.unsqueeze(-1), self.guard_q_bh, self.guard_q)
        guard_err_sq = (data.joint_pos[:, self.guard_ids] - guard_target).square().mean(-1)
        guard_ready = self.shot_side_latched & (self.shot_required_side != 0) & (~self.is_serve_shot)
        guard = (chase_active & (~pre_swing) & guard_ready).float()
        guard_rms = guard_err_sq.sqrt()
        self.chase_guard_rms_sum += guard_rms * guard
        self.chase_guard_cnt += guard
        if hrcfg.arm_guard > 0.0:
            tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            terms["arm_guard"] = (
                RW.stage2_arm_guard_reward(
                    guard_err_sq,
                    tilt,
                    self.fallen,
                    ball_inc,
                    self.is_serve_shot,
                    t_pred_hit,
                    self.has_contact,
                    dt_hit,
                    weight=hrcfg.arm_guard,
                    sigma=hrcfg.arm_guard_sigma,
                    sigma_wide=hrcfg.arm_guard_sigma_wide,
                    release_s=hrcfg.arm_guard_release_s,
                    post_swing_s=hrcfg.swing_post_high_s,
                )
                * guard_ready.float()
            )
        chase_ns = chase_active & (~self.is_serve_shot)
        self.chase_yaw_abs_sum += yaw.abs() * chase_ns.float()
        self.chase_yaw_abs_cnt += chase_ns.float()
        if len(self.head_ids) > 0:
            self.head_vel_sq_sum += data.joint_vel[:, self.head_ids].square().mean(dim=-1)
        self.foot_impact_peak_ep = torch.maximum(
            self.foot_impact_peak_ep, (normal_force / max(self.robot_weight, 1.0)).amax(dim=-1)
        )

        init_chase = chase_active & (self.chase_min_dist > 9.0)
        self.shot_max_dist_ep = torch.where(
            init_chase, torch.maximum(self.shot_max_dist_ep, anchor_dist), self.shot_max_dist_ep
        )
        self.chase_min_dist = torch.where(
            init_chase, chase_dist.clamp_min(hrcfg.chase_radius_floor), self.chase_min_dist
        )
        prog_chase, self.chase_min_dist = RW.best_distance_progress(
            chase_dist,
            self.chase_min_dist,
            chase_active,
            weight_per_meter=hrcfg.chase_progress_per_m,
            radius_floor=hrcfg.chase_radius_floor,
        )
        return terms, {"chase_progress": prog_chase}, both_air

    def _compute_shot_outcome_events(
        self,
        root: torch.Tensor,
        bstate: dict,
        both_air: torch.Tensor,
        is_loco: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Pure physical shot outcomes: approach bridge, contact, 40 ms RK4 placement/arc, net, faults & clawback."""
        hrcfg = self.cfg.hit_rewards
        legal_contact = self.contact_new & (~self.fault) & (~self.fallen)

        # (a) Target racket state: sweet spot on the shuttle with the required face along the target normal,
        # best substep of the step, paid as telescoping progress (backswings cost nothing). Serves judge the
        # closer face. On a legal contact the best jumps to the contact score (0 for the wrong face).
        bridge = self.bridge_scale if self.hit_2ab_curriculum is None else self.hit_2ab_curriculum.ep_bridge
        scaled_approach = bridge * hrcfg.interval_approach
        base_app_w = (
            scaled_approach.clamp_min(hrcfg.interval_approach_active)
            if isinstance(scaled_approach, torch.Tensor)
            else max(scaled_approach, hrcfg.interval_approach_active)
        )
        if self.skill_ladder is not None and hrcfg.ladder_l0_approach > base_app_w:
            need_icebreak = ((self.skill_ladder.ep_level == 0) & (~self.is_serve_shot)) | (
                self.is_serve_shot & (self.ema_serve < 0.90)
            )
            app_w: float | torch.Tensor = torch.where(
                need_icebreak,
                torch.full_like(self.clock, hrcfg.ladder_l0_approach),
                torch.full_like(self.clock, base_app_w),
            )
        else:
            need_icebreak = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            app_w = base_app_w
        sub_axis_x = RW.quat_axis_x(self._rec["racket_quat"])
        step_score = RW.racket_target_step(
            self._sub_rb_dist,
            sub_axis_x,
            RW.judged_face(self.shot_prefer_forehand, self.is_serve_shot),
            self.shot_target_normal,
            sigma=hrcfg.interval_approach_sigma,
            sigma_wide=hrcfg.interval_approach_sigma_wide,
            normal_sigma=hrcfg.target_normal_sigma,
            normal_sigma_wide=hrcfg.target_normal_sigma_wide,
        )
        required_stroke = self.shot_side_latched & (self.shot_required_side != 0) & (~self.is_serve_shot)
        correct_face_score, wrong_face_score = RW.racket_face_approach_step(
            self._sub_rb_dist,
            sub_axis_x,
            -self.shot_required_side,
            self.shot_target_normal,
            sigma=hrcfg.interval_approach_sigma,
            sigma_wide=hrcfg.interval_approach_sigma_wide,
            normal_sigma=hrcfg.target_normal_sigma,
            normal_sigma_wide=hrcfg.target_normal_sigma_wide,
        )
        step_score = torch.where(required_stroke, correct_face_score, step_score)
        wrong_face_approach_ev = RW.wrong_face_approach_penalty(
            wrong_face_score,
            required_stroke,
            self.step_in_approach_win & (~self.fault) & (~self.fallen),
            weight=hrcfg.wrong_face_approach,
            dt=self.step_dt,
        )
        app_ev, self.best_approach_kern = RW.best_score_progress(
            active=self.step_in_approach_win & ~self.fault,
            score=step_score,
            best=self.best_approach_kern,
            contact_now=legal_contact & (~is_loco),
            contact_score=self.shot_face_score,
            weight=app_w,
        )

        # (b) Contact with the required face pays in full; the wrong face pays nothing and is penalised.
        frame_value = self._stage_value(hrcfg.contact_sweet, hrcfg.contact_frame_2b)
        c_val = torch.where(self.sweet_hit, hrcfg.contact_sweet, frame_value)
        contact_ev = legal_contact.float() * self.shot_face_mult * (c_val + bridge * hrcfg.contact_bridge_2a)
        new_rec_hit = legal_contact & (~self.is_serve_shot)
        wrong_face_hit = new_rec_hit & (~self.shot_face_match)
        wrong_face_ev = (
            hrcfg.wrong_face_penalty * wrong_face_hit.float()
            if hrcfg.wrong_face_penalty != 0.0
            else torch.zeros_like(self.clock)
        )
        # Hit quality, receives struck with the required face only.
        hit_quality_ev = RW.hit_quality_bonus(
            self.contact_local_yz,
            self.shot_face_score,
            new_rec_hit & self.shot_face_match,
            center_weight=hrcfg.hit_center_bonus,
            normal_weight=hrcfg.hit_normal_bonus,
            half_y=hrcfg.collider_half_y,
            half_z=hrcfg.collider_half_z,
        )
        self.ep_wrong_face |= wrong_face_hit
        self.shot_paid += contact_ev + app_ev + wrong_face_ev + hit_quality_ev

        # (b2) Strictly contact-coupled airborne high-point bonus (25% at contact + 75% at 40 ms net_clear)
        airborne_contact_ev = torch.zeros_like(self.clock)
        air_score, in_air_hit = RW.airborne_contact_score(self.contact_z_w, root[:, 2], both_air)
        self.shot_airborne_hit |= new_rec_hit & in_air_hit
        if hrcfg.airborne_contact_bonus > 0.0:
            elig_air = new_rec_hit & (self.shot_need_jump | (self.shot_arc < -0.30) | (self.contact_z_w > 1.50))
            eff_air = air_score * elig_air.float()
            self.contact_air_score = torch.where(elig_air, eff_air, self.contact_air_score)
            airborne_contact_ev = 0.25 * hrcfg.airborne_contact_bonus * eff_air
            self.shot_paid += airborne_contact_ev

        # (c) Serve height soft warning penalty in (1.08, 1.15]
        serve_warn_ev = RW.serve_height_warning_penalty(
            self.contact_z_w,
            self.contact_new & self.is_serve_shot,
            hrcfg.serve_warn_z,
            hrcfg.serve_limit_z,
            hrcfg.serve_warn_max,
        )

        # (d) 40 ms post-contact RK4 immediate settlement: out_progress + land_acc + arc_match + airborne net_clear
        out_prog_ev = torch.zeros_like(self.clock)
        land_acc_ev = torch.zeros_like(self.clock)
        arc_ev = torch.zeros_like(self.clock)
        due_40 = (
            self.has_contact
            & (~self.pred40_done)
            & (~self.fault)
            & (~self.fallen)
            & (self.episode_length_buf >= self.contact_step + 2)
        )
        if due_40.any():
            ids = due_40.nonzero(as_tuple=False).squeeze(-1)
            bp, bv = bstate["ball_pos"][ids], bstate["ball_vel"][ids]
            pred = BS.preview_ball_trajectory_fast(bp, bv)
            f_mult = self.shot_face_mult[ids]
            out_w = bridge[ids] if isinstance(bridge, torch.Tensor) else torch.full_like(f_mult, bridge)
            out_w = out_w * hrcfg.out_progress
            if self.skill_ladder is not None and hrcfg.ladder_l0_out_progress > 0.0:
                out_w = torch.where(need_icebreak[ids], hrcfg.ladder_l0_out_progress, out_w)
            if (out_w > 0.0).any():
                out_prog_ev[ids] = (
                    out_w
                    * f_mult
                    * RW.out_progress_reward(
                        self.hit_x[ids],
                        pred["land_p"][:, 0],
                        pred["net_y_out"],
                        pred["net_z_out"],
                        bv[:, 0],
                        pred["crossed_out"],
                        weight=1.0,
                    )
                )
            la = RW.landing_accuracy_reward(
                pred["land_p"][:, :2],
                self.target_landing_court[ids],
                pred["net_clear"],
                w_exp=hrcfg.land_acc_exp,
                w_lin=hrcfg.land_acc_lin,
                sigma=hrcfg.land_acc_sigma,
            )
            la = torch.where(la > 0.0, la * f_mult, la)
            arc_gate = pred["net_clear"] if hrcfg.land_in <= 0.0 else pred["land_in_opp"]
            arc_enabled = self._episode_is_2b(ids)
            if hrcfg.arc_match > 0.0 and (isinstance(arc_enabled, torch.Tensor) or arc_enabled):
                if hrcfg.use_tempo_arc:
                    ar = RW.tempo_arc_match_reward(
                        pred["net_z_out"],
                        pred["t_land"],
                        bv[:, 2],
                        self.contact_z_w[ids],
                        self.shot_arc[ids],
                        pred["net_clear"],
                        arc_gate,
                        weight=hrcfg.arc_match,
                        smash_weight=hrcfg.smash_bonus_weight,
                        sigma_z=hrcfg.arc_match_sigma,
                    )
                else:
                    ar = RW.arc_match_reward(
                        pred["net_z_out"],
                        self.shot_arc[ids],
                        arc_gate,
                        weight=hrcfg.arc_match,
                        sigma=hrcfg.arc_match_sigma,
                    )
                ar = ar * f_mult * arc_enabled
            else:
                ar = torch.zeros_like(la)
            air_clear = (
                0.75 * hrcfg.airborne_contact_bonus * self.contact_air_score[ids] * pred["net_clear"].float()
                if hrcfg.airborne_contact_bonus > 0.0
                else torch.zeros_like(la)
            )
            airborne_contact_ev[ids] += air_clear
            land_acc_ev[ids] = la
            arc_ev[ids] = ar
            self.pred40_land_err[ids] = (pred["land_p"][:, :2] - self.target_landing_court[ids]).norm(dim=-1)
            self.pred40_net_z[ids] = pred["net_z_out"]
            self.pred40_done[ids] = True
            self.shot_paid[ids] += la + ar + air_clear + out_prog_ev[ids]

        # (e) Actual net cross & in-bounds landing (with non-fall timeout fallback)
        net_now = self.has_crossed_net & (~self.net_paid) & (~self.fault) & (~self.fallen)
        net_ev = hrcfg.net_cross * net_now.float() * self.shot_face_mult
        self.net_paid |= net_now
        self.shot_paid += net_ev

        timeout_pred_in = RW.timeout_land_fallback(
            self.episode_length_buf,
            self.max_episode_length,
            self.has_contact,
            self.land_paid,
            self.fault,
            self.fallen,
            bstate["preview"]["land_in_opp"] & ~self.has_landed,
        )
        land_now = (self.has_landed_in | timeout_pred_in) & (~self.land_paid) & (~self.fault) & (~self.fallen)
        # Gated by the same signed-face multiplier as contact / net cross / placement, so "wrong racket face
        # earns ZERO shot upside" holds for every outcome term, not just the ones paid at contact.
        land_ev = hrcfg.land_in * land_now.float() * self.shot_face_mult
        self.land_paid |= land_now
        self.landed_in_final |= land_now
        self.shot_paid += land_ev

        # (f) Miss penalty, full shot settlement, and recovery after a fall
        miss_ev = hrcfg.miss * self.miss_event.float()
        self.shot_paid += serve_warn_ev
        fault_ev, self.shot_paid = RW.settle_shot_fault(
            self.fault & ~self.fault_paid, self.shot_paid, hrcfg.fault_penalty
        )
        self.fault_paid |= self.fault

        fall_pen = self._cur_fall_penalty() * self.fallen.float()
        fall_claw = RW.smooth_fall_clawback(
            self.fallen,
            self.has_contact,
            self.clock - self.hit_time,
            self.shot_paid,
            c_max=self._cur_clawback_c(),
            window_s=hrcfg.clawback_window_s,
            cap_paid=hrcfg.clawback_cap,
        )
        return {
            "racket_target": app_ev,
            "wrong_face_approach": wrong_face_approach_ev,
            "out_progress": out_prog_ev,
            "contact": contact_ev,
            "hit_quality": hit_quality_ev,
            "wrong_face": wrong_face_ev,
            "airborne_contact": airborne_contact_ev,
            "net_cross": net_ev,
            "land_in": land_ev,
            "land_acc": land_acc_ev,
            "arc_match": arc_ev,
            "miss": miss_ev,
            "serve_warn": serve_warn_ev,
            "fault": fault_ev,
            "fall": fall_pen,
            "fall_clawback": fall_claw,
        }

    def _compute_rewards(self) -> torch.Tensor:
        data, dt = self.robot.data, self.step_dt
        root = self._root_local()
        yaw = self._yaw()
        v_h = world_to_heading(data.root_lin_vel_w, yaw)[:, :2]
        w_z = data.root_ang_vel_b[:, 2]
        bstate = self._get_ball_state()
        support = self._foot_support()
        foot_vel = data.body_com_lin_vel_w[:, self.foot_ids]

        loco_terms, loco_events, ctx = self._compute_loco_and_recovery_terms(
            root, yaw, v_h, w_z, bstate["ball_inc"], support, foot_vel
        )
        chase_terms, chase_events, both_air = self._compute_chase_and_balance_terms(
            root, yaw, v_h, bstate, support, foot_vel, ctx["dist"]
        )
        shot_events = self._compute_shot_outcome_events(root, bstate, both_air, ctx["is_loco"])

        terms = {**loco_terms, **chase_terms}
        events = {**loco_events, **chase_events, **shot_events}
        scaled = {k: v * dt for k, v in terms.items()}
        reward = sum(scaled.values()) + sum(events.values())
        for name, val in {**scaled, **events}.items():
            self.episode_sums.setdefault(name, torch.zeros(self.num_envs, device=self.device))
            self.episode_sums[name] += val
        self.track_sum += ctx["track_narrow"] * (ctx["moving_cmd"] & (~bstate["ball_inc"])).float()
        self.track_count += (ctx["moving_cmd"] & (~bstate["ball_inc"])).float()
        return reward

    # ================================================================== Reset & Spawn
    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # Log finished episodes & shots BEFORE resetting, under the episode_id they actually ran with.
        self._log_hit_episodes(env_ids)
        self.episode_id[env_ids] += 1
        self.ep_wrong_face[env_ids] = False
        super(T1Be2eEnv, self)._reset_idx(env_ids)

        n = len(env_ids)
        if self.hit_2ab_curriculum is None:
            self.hit_task[env_ids] = torch.multinomial(self._cur_task_weights(), n, replacement=True)
        else:
            self.hit_2ab_curriculum.sample(env_ids)
            near = self.hit_task_weights if self.hit_stage == "2a" else self._near_body_task_weights
            full = self.hit_task_weights if self.hit_stage == "2b" else self._promoted_task_weights
            weights = torch.where(self._episode_is_2b(env_ids).unsqueeze(1), full, near)
            self.hit_task[env_ids] = torch.multinomial(weights, 1).squeeze(1)
        # Keep Stage 1 subtask assigned cleanly for HIT_LOCO envs
        self.subtask[env_ids] = torch.multinomial(self.subtask_weights, n, replacement=True)
        plan = self.eval_feed_plan
        planning_reset = plan is not None and plan.initial_xy is None
        if planning_reset:
            self._sample_delays(env_ids, generator=plan.generator, rows=plan.rows)
        else:
            self._sample_delays(env_ids)
        init_a_sent = self._reset_hit_robot(env_ids)
        if planning_reset:
            plan.build(
                self.cfg.hit,
                shots=self.cfg.hit.rally_max_shots[1],
                receive=bool((self.hit_task[env_ids] != HIT_SERVE).all()),
                receive_dist=self.cur_receive_dist,
            )
        self._park_ball(env_ids)
        self._reset_task_state(env_ids)
        self._setup_hit_episodes(env_ids)

        q_rel = self.robot.data.joint_pos[env_ids] - self.contract.default_q
        self.a_sent[env_ids] = init_a_sent
        self.history.reset(env_ids, q_rel, init_a_sent)
        self._obs_cache = None
        self._ball_cache = None

    def _reset_hit_robot(self, env_ids: torch.Tensor) -> torch.Tensor:
        n, dev = len(env_ids), self.device
        hcfg = self.cfg.hit
        ht = self.hit_task[env_ids]

        plan = self.eval_feed_plan
        planning_reset = plan is not None and plan.initial_xy is None
        generator = plan.generator if planning_reset else None
        joints = self.robot.data.default_joint_pos[env_ids].clone()
        joints += (torch.rand(joints.shape, device=dev, generator=generator) * 2.0 - 1.0) * self.spread * s1b.POSE_SCALE
        ready_idx = torch.zeros(0, dtype=torch.long, device=dev)
        if plan is None and hcfg.ready_reset_prob > 0.0:
            ready_mask = (ht != HIT_SERVE) & (torch.rand(n, device=dev) < float(hcfg.ready_reset_prob))
            if ready_mask.any():
                ready_idx = ready_mask.nonzero(as_tuple=False).squeeze(-1)
                noise = (torch.rand((len(ready_idx), len(self.guard_ids)), device=dev) * 2.0 - 1.0) * float(
                    hcfg.ready_reset_noise_rad
                )
                backhand_ready = torch.rand(len(ready_idx), device=dev) < 0.5
                ready_target = torch.where(backhand_ready.unsqueeze(-1), self.guard_q_bh, self.guard_q)
                joints[ready_idx.unsqueeze(1), self.guard_ids.unsqueeze(0)] = ready_target + noise
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        init_a_sent = torch.zeros_like(joints)
        if len(ready_idx) > 0:
            ready_a = self.contract.official_sent_action(joints[ready_idx])[:, self.guard_ids]
            init_a_sent[ready_idx.unsqueeze(1), self.guard_ids.unsqueeze(0)] = ready_a

        roll, pitch = ((torch.rand(n, device=dev, generator=generator) * 2.0 - 1.0) * 0.01 for _ in range(2))
        # Evaluation suites assign all courts to serve or receive; these coordinates are overwritten below.
        pos_xy = torch.zeros((n, 2), device=dev) if planning_reset else s1b.points(n, dev)[0]
        yaw = (torch.rand(n, device=dev, generator=generator) * 2.0 - 1.0) * s1b.YAW_RANGE

        # Serve envs spawn around optimized EventsCfg zone + training jitter
        is_srv = ht == HIT_SERVE
        if is_srv.any():
            s_xy, s_yaw = BF.sample_serve_spawn(
                int(is_srv.sum().item()), dev, hcfg.serve_jitter_xy, hcfg.serve_jitter_yaw, generator=generator
            )
            pos_xy[is_srv] = s_xy
            yaw[is_srv] = s_yaw

        # Receive / Rally envs spawn in mid/back court roughly facing the net
        is_rec = (ht == HIT_RECEIVE) | (ht == HIT_RALLY)
        if is_rec.any():
            m = int(is_rec.sum().item())
            bx0, bx1, by0, by1 = hcfg.receive_spawn_bounds
            rx = bx0 + torch.rand(m, device=dev, generator=generator) * (bx1 - bx0)
            ry = by0 + torch.rand(m, device=dev, generator=generator) * (by1 - by0)
            yj = self._stage_value(hcfg.receive_yaw_jitter_2a, hcfg.receive_yaw_jitter_2b, env_ids[is_rec])
            pos_xy[is_rec] = torch.stack((rx, ry), dim=-1)
            yaw[is_rec] = (torch.rand(m, device=dev, generator=generator) * 2.0 - 1.0) * yj

        if planning_reset:
            rows = plan.rows
            joints, pos_xy, yaw, roll, pitch = (value[rows] for value in (joints, pos_xy, yaw, roll, pitch))
            plan.initial_xy = pos_xy

        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, :2] = pos_xy + self.scene.env_origins[env_ids, :2]
        state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        grounded = grounded_root_height(self.fk, joints, self.joint_names, matrix_from_quat(state[:, 3:7]))
        state[:, 2] = grounded + self.scene.env_origins[env_ids, 2]
        state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
        self.robot.set_joint_position_target(joints, env_ids=env_ids)
        self.q_target[env_ids] = joints
        self.q_raw[env_ids] = joints
        self.prev_q_target[env_ids] = joints
        return init_a_sent

    def _setup_hit_episodes(self, env_ids: torch.Tensor) -> None:
        dev = self.device
        hcfg = self.cfg.hit
        ht = self.hit_task[env_ids]
        ladder = self.skill_ladder
        if ladder is not None and ladder.windowed:
            # Serve and locomotion episodes must not inherit L4 noise/pushes from a previous receive.
            ladder.ep_level[env_ids] = -1
            ladder.episode_drill[env_ids] = -1
            ladder.is_replay[env_ids] = False

        self.rally_shots_done[env_ids] = 0
        self.rally_legal_shots[env_ids] = 0
        self.rally_target_shots[env_ids] = 1
        self.rally_next_feed_t[env_ids] = math.inf
        self.inflight_push_t[env_ids] = math.inf

        # Non-loco envs disable Stage 1 random command timer
        non_loco = ht != HIT_LOCO
        if non_loco.any():
            nl_ids = env_ids[non_loco]
            self.planned_commands[nl_ids] = 0
            self.next_command_time[nl_ids] = math.inf
            self.window_end[nl_ids] = math.inf
            self.retarget_time[nl_ids] = math.inf
            self.push_next_t[nl_ids] = math.inf
            self.recoil_env[nl_ids] = False
            self.recoil_next_t[nl_ids] = math.inf

        # Serve schedule: drop at (-2.55, 0, 2.2) shortly after reset
        is_srv = ht == HIT_SERVE
        if is_srv.any():
            s_ids = env_ids[is_srv]
            if self.eval_feed_plan is not None:
                self._sample_eval_command(s_ids, 0)
            else:
                full_court = self._episode_is_2b(s_ids)
                if isinstance(full_court, bool):
                    self._sample_hit_target(s_ids, full_court)
                else:
                    for stage, mask in ((False, ~full_court), (True, full_court)):
                        self._sample_hit_target(s_ids[mask], stage)
            self.feed_time[s_ids] = hcfg.serve_release_delay_s
            self.fed[s_ids] = False

        # Receive & Rally schedule
        is_rec = (ht == HIT_RECEIVE) | (ht == HIT_RALLY)
        if is_rec.any():
            r_ids = env_ids[is_rec]
            m = len(r_ids)
            # Under per-env skill ladder: assign each env its active frontier or anti-forgetting replay level!
            # Only graduated L4 episodes activate multi-rally (L0-L3 stay clean single-shot skill drills).
            if ladder is not None:
                ep_lvl, _ = ladder.sample_episode_levels(r_ids)
                do_ral = (ep_lvl >= NUM_SKILL_LEVELS - 1) & (
                    torch.rand(m, device=dev) < float(ladder.cfg.l4_rally_prob)
                )
                self.hit_task[r_ids] = torch.where(
                    do_ral, torch.full_like(r_ids, HIT_RALLY), torch.full_like(r_ids, HIT_RECEIVE)
                )
            # In 2B/2C, 30% of receive/rally episodes start moving before ball launches (L2+ under skill ladder)
            moving_p = self._stage_value(0.0, hcfg.moving_start_prob_2b, r_ids)
            moving = torch.rand(m, device=dev) < moving_p
            if self.skill_ladder is not None:
                moving = moving & (self.skill_ladder.ep_level[r_ids] >= 2)
            prep = hcfg.moving_prep_s[0] + torch.rand(m, device=dev) * (hcfg.moving_prep_s[1] - hcfg.moving_prep_s[0])
            self.feed_time[r_ids] = torch.where(moving, prep, torch.full((m,), 0.04, device=dev))
            if self.eval_feed_plan is not None:
                self._sample_eval_command(r_ids, 0)
            self.fed[r_ids] = False
            if moving.any():
                m_ids = r_ids[moving]
                self._issue_agile_command(m_ids, allow_retarget=False)

            is_ral = self.hit_task[r_ids] == HIT_RALLY
            if is_ral.any():
                ral_ids = r_ids[is_ral]
                lo_s, hi_s = hcfg.rally_max_shots
                self.rally_target_shots[ral_ids] = torch.randint(lo_s, hi_s + 1, (len(ral_ids),), device=dev)

    # ================================================================== Logging & Auto Curriculum
    def _settle_finished_episodes(self, ids: torch.Tensor) -> None:
        super()._settle_finished_episodes(ids)
        ladder = self.hit_2ab_curriculum
        if ladder is None:
            return
        ids = ids[self.hit_task[ids] != HIT_LOCO]
        if not len(ids):
            return
        task = self.hit_task[ids]
        landed = self.has_contact[ids] & self.has_landed_in[ids] & ~self.fault[ids] & ~self.high_serve_fault[ids]
        full_rally = self.rally_legal_shots[ids] + 1 == self.rally_target_shots[ids]
        passed = self.fed[ids] & self.task_done[ids] & landed & ((task != HIT_RALLY) | full_rally)
        if self.cfg.hit_rewards.face_from_latched_side:
            # A return struck with the wrong face for the side it was fed on is not a pass.
            passed &= ~self.ep_wrong_face[ids]
        self._step_log.update(ladder.settle(ids, task, passed, self.fallen[ids], self.episode_length_buf[ids]))

    def _record_completed_shots(self, ids: torch.Tensor, *, finished: bool = True) -> None:
        """Append evaluation records; ``finished`` describes the whole episode, not one chained shot."""
        if not self.record_shots or len(ids) == 0:
            return
        legal = (self.has_landed_in[ids] | self.landed_in_final[ids]) & (~self.fault[ids])
        err = torch.where(
            self.has_landed[ids],
            (self.landing_xy[ids] - self.target_landing_court[ids]).norm(dim=-1),
            self.pred40_land_err[ids],
        )
        external_timeout = (
            (self.episode_length_buf[ids] >= self.max_episode_length - 1) & (~self.fallen[ids])
            if finished
            else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        )
        for j, i in enumerate(ids.tolist()):
            self.shot_records.append(
                {
                    "env_id": float(i),
                    "episode_id": float(self.episode_id[i].item()),
                    "finished": float(finished),
                    "fed": float(self.fed[i].item()),
                    "task_done": float(self.task_done[i].item()),
                    "external_timeout": float(external_timeout[j].item()),
                    "task": float(self.hit_task[i].item()),
                    "contact": float(self.has_contact[i].item()),
                    "sweet": float(self.sweet_hit[i].item()),
                    "net_cross": float(self.has_crossed_net[i].item()),
                    "legal_in": float(legal[j].item()),
                    "high_serve_fault": float(self.high_serve_fault[i].item()),
                    "double_hit_fault": float(self.double_hit_fault[i].item()),
                    "fell": float(self.fallen[i].item()),
                    "land_err": float(err[j].item()),
                    "shot_arc": float(self.shot_arc[i].item()),
                    "chase_peak_speed": float(self.chase_peak_speed_shot[i].item()),
                    "chase_distance": float(self.shot_chase_distance[i].item()),
                    "chase_available_time": float(self.shot_chase_available_time[i].item()),
                    "pred_net_z": float(self.pred40_net_z[i].item()),
                    "actual_net_z": float(self.actual_net_z[i].item()),
                    "contact_y_h": float(self.shot_contact_y_h[i].item()),
                    "contact_yaw_abs": float(self.shot_contact_yaw[i].abs().item()),
                    "contact_on_right": float(self.shot_contact_on_right[i].item()),
                    "intended_forehand": float(self.shot_prefer_forehand[i].item()),
                    "contact_face_nx": float(self.shot_eval_face_nx[i].item()),
                    "struck_face": float(self.shot_struck_face[i].item()),
                    "required_stroke": float(self.shot_required_stroke[i].item()),
                    "face_aim_off_deg": float(self.shot_face_aim_off_deg[i].item()),
                    "face_elev_deg": float(self.shot_face_elev_deg[i].item()),
                    "face_score": float(self.shot_face_score[i].item()),
                    "normal_err_deg": float(self.shot_normal_err_deg[i].item()),
                    "contact_racket_vx_h": float(self.shot_contact_racket_vel_h[i, 0].item()),
                    "contact_racket_vy_h": float(self.shot_contact_racket_vel_h[i, 1].item()),
                    "contact_racket_vz_h": float(self.shot_contact_racket_vel_h[i, 2].item()),
                    "contact_z": float(self.contact_z_w[i].item()),
                    "ball_high": float(self.shot_ball_high[i].item()),
                    "airborne_hit": float(self.shot_airborne_hit[i].item()),
                    "jump_root_z": float(self.shot_jump_root_z[i].item()),
                    "jump_height": float(self.shot_jump_height_m[i].item()),
                }
            )

    def _settle_skill_trials(self, rec_ids: torch.Tensor, log: dict) -> None:
        ladder = self.skill_ladder
        if ladder is None or len(rec_ids) == 0:
            return
        rec_err = torch.where(
            self.has_landed[rec_ids] & self.has_crossed_net[rec_ids],
            (self.landing_xy[rec_ids] - self.target_landing_court[rec_ids]).norm(dim=-1),
            torch.full_like(self.pred40_land_err[rec_ids], float("nan")),
        )
        rec_clear = self.has_crossed_net[rec_ids] & (~self.has_net_fault[rec_ids])
        ep_lvls_rec = ladder.ep_level[rec_ids].clone()
        rally = self.hit_task[rec_ids] == HIT_RALLY
        final_legal = self.has_landed_in[rec_ids] & ~self.fault[rec_ids]
        rally_legal = self.rally_legal_shots[rec_ids] + final_legal.long()
        rally_complete = ~rally | (
            self.task_done[rec_ids]
            & ~self.fallen[rec_ids]
            & final_legal
            & (rally_legal == self.rally_target_shots[rec_ids])
        )
        ready = self.fed[rec_ids]
        legal_recovered = self.has_contact[rec_ids] & final_legal & self.task_done[rec_ids]
        old_level = ladder.level[rec_ids]
        old_highest = ladder.highest_passed[rec_ids] if ladder.windowed else None
        old_streak = ladder.fail_streak[rec_ids] if ladder.windowed else None
        passed = ladder.update(
            rec_ids,
            net_clear=rec_clear,
            missed=self.missed[rec_ids] | (~ready if ladder.windowed else False),
            fault=self.fault[rec_ids],
            fallen=self.fallen[rec_ids],
            land_err=rec_err,
            peak_speed=self.chase_peak_speed_shot[rec_ids],
            chase_initial_dist=self.chase_evidence_start_dist[rec_ids],
            chase_progress=self.chase_evidence_progress[rec_ids],
            actual_net_z=self.actual_net_z[rec_ids],
            arc_command=self.shot_arc[rec_ids],
            flight_s=self.land_time[rec_ids] - self.hit_time[rec_ids],
            uses_tempo_arc=self.cfg.hit_rewards.use_tempo_arc,
            rally_complete=rally_complete & legal_recovered if ladder.windowed else rally_complete,
            rally=rally,
            contact_y_h=self.shot_contact_y_h[rec_ids],
            contact_yaw_abs=self.shot_contact_yaw[rec_ids].abs(),
            contact_face_nx=self.shot_contact_face_nx[rec_ids],
        )
        log.update(
            l4_sample_metrics(
                ep_lvls_rec,
                single_mask=self.hit_task[rec_ids] == HIT_RECEIVE,
                rally_mask=self.hit_task[rec_ids] == HIT_RALLY,
                passed=passed,
                rally_legal_shots=rally_legal,
                max_rally_shots=self.cfg.hit.rally_max_shots[1],
            )
        )
        events = None
        if ladder.windowed:
            new_level = ladder.level[rec_ids]
            fallback = new_level < old_level
            streak_fallback = fallback & ~passed & (old_streak + 1 >= DEMOTE_FAIL_STREAK)
            events = {
                "promoted": new_level > old_level,
                "fallback": fallback,
                "fallback_streak": streak_fallback,
                "fallback_low_pass_rate": fallback & ~streak_fallback,
                "new_mastery": ladder.highest_passed[rec_ids] > old_highest,
                "unfed": ~ready,
                "fall": self.fallen[rec_ids],
                "miss": self.missed[rec_ids],
                "fault": self.fault[rec_ids],
                "timeout": self.reset_time_outs[rec_ids],
            }
        log.update(
            skill_level_sample_metrics(
                ep_lvls_rec,
                passed=passed,
                is_replay=ladder.is_replay[rec_ids],
                events=events,
            )
        )
        log["Skill/mean_level"] = ladder.level.float().mean()
        log["Skill/frac_L4"] = (ladder.level >= NUM_SKILL_LEVELS - 1).float().mean()
        log["Skill/frontier_fail_streak"] = ladder.fail_streak.float().mean()
        log["Skill/catastrophic_failures_total"] = ladder.catastrophic_failures.sum()

    def _log_hit_episodes(self, env_ids: torch.Tensor) -> None:
        ran = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(ran) == 0:
            for val in self.episode_sums.values():
                val[env_ids] = 0.0
            for buf in (
                self.power_sum,
                self.power_count,
                self.idle_power_sum,
                self.idle_power_cnt,
                self.peak_speed_ep,
                self.chase_peak_speed_ep,
                self.shot_max_dist_ep,
                self.chase_speed_sum,
                self.chase_speed_cnt,
                self.chase_guard_rms_sum,
                self.chase_guard_cnt,
                self.head_vel_sq_sum,
                self.foot_impact_peak_ep,
            ):
                buf[env_ids] = 0.0
            return
        log = self._step_log
        for name, val in self.episode_sums.items():
            log[f"Episode_Reward/{name}"] = val[ran].mean() / self.max_episode_length_s
            val[env_ids] = 0.0

        fell = self.fallen[ran].float()
        log["Episode_Termination/fall"] = fell.mean()
        log["Episode_Termination/task_done"] = self.task_done[ran].float().mean()
        counts = self.clip_count[ran].clamp_min(1.0)
        log["Diag/action_clip_rate"] = (self.clip_sum[ran] / counts).mean()
        p_counts = self.power_count[ran].clamp_min(1.0)
        log["Diag/mech_power_w"] = (self.power_sum[ran] / p_counts).mean()
        # Measure peak sprint speed on episodes that actually require sprinting (HIT_LOCO or far balls >= 1.80 m)
        # so standstill serves and 0.4 m body-reflex shots do not dilute the sprint telemetry.
        sprint_ep = (self.hit_task[ran] == HIT_LOCO) | (self.shot_max_dist_ep[ran] >= 1.80)
        log["Diag/peak_speed_mps"] = (
            self.peak_speed_ep[ran][sprint_ep].mean() if sprint_ep.any() else self.peak_speed_ep[ran].mean()
        )
        log["Diag/chase_peak_speed_mps"] = (
            self.chase_peak_speed_ep[ran][sprint_ep].mean() if sprint_ep.any() else self.chase_peak_speed_ep[ran].mean()
        )
        log["Diag/head_vel_rms"] = (self.head_vel_sq_sum[ran] / p_counts).sqrt().mean()
        log["Diag/foot_impact_peak_bw"] = self.foot_impact_peak_ep[ran].mean()
        has_idle = self.idle_power_cnt[ran] > 0.5
        if has_idle.any():
            log["Diag/idle_power_w"] = (self.idle_power_sum[ran][has_idle] / self.idle_power_cnt[ran][has_idle]).mean()
        has_chase = self.chase_speed_cnt[ran] > 0.5
        if has_chase.any():
            log["Diag/chase_speed_mps"] = (
                self.chase_speed_sum[ran][has_chase] / self.chase_speed_cnt[ran][has_chase]
            ).mean()
        has_guard = self.chase_guard_cnt[ran] > 0.5
        if has_guard.any():
            log["Hit/chase_arm_guard_rms"] = (
                self.chase_guard_rms_sum[ran][has_guard] / self.chase_guard_cnt[ran][has_guard]
            ).mean()
        has_chase_yaw = self.chase_yaw_abs_cnt[ran] > 0.5
        if has_chase_yaw.any():
            log["Hit/face_net_yaw_deg"] = (
                self.chase_yaw_abs_sum[ran][has_chase_yaw] / self.chase_yaw_abs_cnt[ran][has_chase_yaw]
            ).mean() * (180.0 / math.pi)
        # Snapshot the pre-contact chase peak BEFORE clearing telemetry; whole-episode peak is diagnostic only.
        chase_peak_speed_snap = self.chase_peak_speed_ep.clone()
        for buf in (
            self.power_sum,
            self.power_count,
            self.idle_power_sum,
            self.idle_power_cnt,
            self.peak_speed_ep,
            self.chase_peak_speed_ep,
            self.chase_speed_sum,
            self.chase_speed_cnt,
            self.chase_guard_rms_sum,
            self.chase_guard_cnt,
            self.chase_yaw_abs_sum,
            self.chase_yaw_abs_cnt,
            self.head_vel_sq_sum,
            self.foot_impact_peak_ep,
        ):
            buf[env_ids] = 0.0

        # Per-task & Stage 2 hitting diagnostics
        ht = self.hit_task[ran]
        for tid, name in enumerate(HIT_TASK_NAMES):
            m = ht == tid
            if m.any():
                log[f"Hit/{name}_fall"] = fell[m].mean()

        # Evaluation records are terminal facts for EVERY non-loco episode, including a fall before
        # the ball was fed. Aggregate training diagnostics below still use only fed shots.
        shot_ids = ran[ht != HIT_LOCO]
        self._record_completed_shots(shot_ids)
        if self.skill_ladder is not None and self.skill_ladder.windowed:
            # All assigned receive trials count once, even if the robot never got to the first feed.
            done = (
                self.fallen[ran] | self.task_done[ran] | (self.episode_length_buf[ran] >= self.max_episode_length - 1)
            )
            self._settle_skill_trials(ran[done & ((ht == HIT_RECEIVE) | (ht == HIT_RALLY))], log)
            serve_ids = ran[done & (ht == HIT_SERVE)]
            if len(serve_ids):
                legal_serve = (
                    self.fed[serve_ids]
                    & self.has_contact[serve_ids]
                    & self.has_landed_in[serve_ids]
                    & self.task_done[serve_ids]
                    & ~self.fault[serve_ids]
                    & ~self.fallen[serve_ids]
                )
                log["Skill/serve_samples"] = float(len(serve_ids))
                log["Skill/serve_pass"] = legal_serve.float().mean()

        hit_mask = (ht != HIT_LOCO) & self.fed[ran]
        if hit_mask.any():
            h_ids = ran[hit_mask]
            legal_in = (self.has_landed_in[h_ids] | self.landed_in_final[h_ids]) & (~self.fault[h_ids])
            log["Hit/contact_rate"] = self.has_contact[h_ids].float().mean()
            log["Hit/sweet_rate"] = self.sweet_hit[h_ids].float().mean()
            log["Hit/net_cross_rate"] = self.has_crossed_net[h_ids].float().mean()
            log["Hit/legal_return_rate"] = legal_in.float().mean()
            log["Hit/miss_rate"] = self.missed[h_ids].float().mean()
            log["Hit/fault_rate"] = self.fault[h_ids].float().mean()
            log["Hit/fall_rate"] = self.fallen[h_ids].float().mean()

            has_err = self.has_landed[h_ids] & self.has_crossed_net[h_ids]
            if has_err.any():
                e_ids = h_ids[has_err]
                err = (self.landing_xy[e_ids] - self.target_landing_court[e_ids]).norm(dim=-1)
                log["Hit/land_err_m"] = err.mean()
            # Target-precision metric across all fed shots: cleared net cleanly & landed <= 1.0 m from target
            land_err_all = (self.landing_xy[h_ids] - self.target_landing_court[h_ids]).norm(dim=-1)
            target_1m = has_err & (~self.fault[h_ids]) & (land_err_all <= 1.0)
            log["Hit/target_hit_1m_rate"] = target_1m.float().mean()

            srv_m = self.hit_task[h_ids] == HIT_SERVE
            rec_m = (self.hit_task[h_ids] == HIT_RECEIVE) | (self.hit_task[h_ids] == HIT_RALLY)
            legal_f = legal_in.float()
            hit_fell_f = self.fallen[h_ids].float()
            # Accumulate curriculum counters purely on GPU (flushed once every 24 steps -> zero per-step .item() sync)
            if srv_m.any():
                srv_legal_t = legal_f[srv_m]
                srv_hi_t = self.high_serve_fault[h_ids][srv_m].float()
                log["Hit/serve_legal_rate"] = srv_legal_t.mean()
                log["Hit/serve_high_fault"] = srv_hi_t.mean()
                self._hit_cur_buf[2] += srv_legal_t.sum()
                self._hit_cur_buf[3] += float(srv_legal_t.numel())
                self._hit_cur_buf[4] += srv_hi_t.sum()
            if rec_m.any():
                rec_ids = h_ids[rec_m]
                rec_legal_t = legal_f[rec_m]
                log["Hit/receive_legal_rate"] = rec_legal_t.mean()
                # True vertical jump diagnostics: probability, clearance height, takeoff lead time, high contact z
                jumped_rec = self.shot_jumped[rec_ids]
                need_j = self.shot_need_jump[rec_ids]
                log["Jump/rate_all"] = jumped_rec.float().mean()
                log["Jump/rate_smash"] = (
                    jumped_rec[need_j].float().mean() if need_j.any() else torch.tensor(0.0, device=self.device)
                )
                log["Jump/height_cm"] = (
                    (self.shot_jump_height_m[rec_ids][jumped_rec].mean() * 100.0)
                    if jumped_rec.any()
                    else torch.tensor(0.0, device=self.device)
                )
                log["Jump/peak_root_z"] = (
                    self.shot_jump_root_z[rec_ids][need_j].mean()
                    if need_j.any()
                    else torch.tensor(0.65, device=self.device)
                )
                has_lead = jumped_rec & torch.isfinite(self.shot_jump_lead_s[rec_ids])
                log["Jump/timing_lead_s"] = (
                    self.shot_jump_lead_s[rec_ids][has_lead].mean()
                    if has_lead.any()
                    else torch.tensor(0.0, device=self.device)
                )
                hi_hit = self.has_contact[rec_ids] & (need_j | (self.shot_arc[rec_ids] < -0.25))
                if hi_hit.any():
                    log["Jump/contact_z_high"] = self.contact_z_w[rec_ids][hi_hit].mean()
                    log["Jump/airborne_hit_rate"] = self.shot_airborne_hit[rec_ids][hi_hit].float().mean()
                has_cy = (
                    self.has_contact[rec_ids]
                    & torch.isfinite(self.shot_contact_y_h[rec_ids])
                    & torch.isfinite(self.shot_contact_face_nx[rec_ids])
                )
                if has_cy.any():
                    cy = self.shot_contact_y_h[rec_ids][has_cy]
                    fnx = self.shot_contact_face_nx[rec_ids][has_cy]
                    fnz = torch.nan_to_num(self.shot_contact_face_nz[rec_ids][has_cy], nan=0.0)
                    right_ball = cy <= 0.0
                    fh_face = fnx >= self.cfg.hit_rewards.face_min_align
                    bh_face = fnx <= -self.cfg.hit_rewards.face_min_align
                    log["Hit/forehand_face_rate"] = fh_face.float().mean()
                    log["Hit/backhand_face_rate"] = bh_face.float().mean()
                    log["Hit/forehand_rate"] = ((cy < -0.10) & fh_face).float().mean()
                    log["Hit/backhand_rate"] = ((cy > 0.02) & bh_face).float().mean()
                    if right_ball.any():
                        log["Hit/right_ball_fh_rate"] = fh_face[right_ball].float().mean()
                        log["Hit/fh_face_nz"] = fnz[right_ball].mean()
                    if (~right_ball).any():
                        log["Hit/left_ball_bh_rate"] = bh_face[~right_ball].float().mean()
                # Honest per-side OVER-THE-NET return rates (true +X forehand / true -X backhand that actually crossed!)
                rec_right = self.shot_contact_on_right[rec_ids]
                rec_clear_all = self.has_crossed_net[rec_ids] & (~self.has_net_fault[rec_ids]) & (~self.fault[rec_ids])
                rec_fnx = torch.nan_to_num(self.shot_contact_face_nx[rec_ids], nan=0.0)
                if rec_right.any():
                    fh_ok_net = rec_clear_all[rec_right] & (rec_fnx[rec_right] >= self.cfg.hit_rewards.face_min_align)
                    log["Hit/fh_net_cross_rate"] = fh_ok_net.float().mean()
                if (~rec_right).any():
                    bh_ok_net = rec_clear_all[~rec_right] & (
                        rec_fnx[~rec_right] <= -self.cfg.hit_rewards.face_min_align
                    )
                    log["Hit/bh_net_cross_rate"] = bh_ok_net.float().mean()
                # Per required stroke (latched at the feed): legal AND no wrong-face contact. Unlike the
                # contact-side rates above, a ball stepped onto the other side counts against its stroke.
                req_side = self.shot_required_side[rec_ids]
                face_ok_legal = rec_legal_t.bool() & ~self.ep_wrong_face[rec_ids]
                log["Hit/wrong_face_rate"] = self.ep_wrong_face[rec_ids].float().mean()
                log["Hit/required_fh_frac"] = (req_side < 0).float().mean()
                for name, mask in (("fh", req_side < 0), ("bh", req_side > 0)):
                    if mask.any():
                        log[f"Hit/required_{name}_legal_rate"] = face_ok_legal[mask].float().mean()
                # Struck-face binding telemetry: which physical face touched the shuttle, how far its normal
                # points outside the opponent's court (aim_off_deg, 0 = into the court), its elevation
                # (negative = downward) and the outcome per struck face.
                struck = self.shot_struck_face[rec_ids]
                touched = self.has_contact[rec_ids] & (struck != 0)
                if touched.any():
                    s_face = struck[touched]
                    s_req = self.shot_required_stroke[rec_ids][touched]
                    s_aim = self.shot_face_aim_off_deg[rec_ids][touched]
                    s_elev = self.shot_face_elev_deg[rec_ids][touched]
                    s_clear = rec_clear_all[touched]
                    s_score = self.shot_face_score[rec_ids][touched]
                    s_nerr = self.shot_normal_err_deg[rec_ids][touched]
                    log["Stroke/struck_fh_frac"] = (s_face == RW.FOREHAND).float().mean()
                    log["Stroke/face_match_rate"] = (s_face == s_req).float().mean()
                    for name, sign in (("fh", RW.FOREHAND), ("bh", RW.BACKHAND)):
                        m = s_face == sign
                        if m.any():
                            log[f"Stroke/{name}_aim_off_deg"] = s_aim[m].mean()
                            log[f"Stroke/{name}_aim_ok_rate"] = (s_aim[m] <= 0.0).float().mean()
                            log[f"Stroke/{name}_elev_deg"] = s_elev[m].mean()
                            log[f"Stroke/{name}_net_cross_rate"] = s_clear[m].float().mean()
                            log[f"Stroke/{name}_normal_err_deg"] = s_nerr[m].mean()
                        r = s_req == sign
                        if r.any():
                            log[f"Stroke/req_{name}_match_rate"] = (s_face[r] == s_req[r]).float().mean()
                            log[f"Stroke/required_{name}_face_score"] = s_score[r].mean()
                self._hit_cur_buf[0] += rec_legal_t.sum()
                self._hit_cur_buf[1] += float(rec_legal_t.numel())
                if self.skill_ladder is not None:
                    if not self.skill_ladder.windowed:
                        self._settle_skill_trials(rec_ids, log)
                else:
                    self._update_per_env_dist(
                        rec_ids, legal_in[rec_m] & (~self.fallen[rec_ids]), peak_speed=chase_peak_speed_snap[rec_ids]
                    )
            self._hit_cur_buf[5] += hit_fell_f.sum()
            self._hit_cur_buf[6] += float(len(h_ids))
            ral_m = self.hit_task[h_ids] == HIT_RALLY
            if ral_m.any():
                total_ral = self.rally_legal_shots[h_ids][ral_m] + legal_in[ral_m].long()
                log["Hit/rally_legal_shots"] = total_ral.float().mean()

        ccfg = self.cfg.hit_curriculum
        rec_ral_ep = (self.hit_task[ran] == HIT_RECEIVE) | (self.hit_task[ran] == HIT_RALLY)
        has_d = rec_ral_ep & (self.shot_max_dist_ep[ran] > 0.05)
        if (self.cfg.hit.receive_dist_buckets is not None or self.skill_ladder is not None) and has_d.any():
            real_d = self.shot_max_dist_ep[ran][has_d]
            log["HitCur/receive_dist"] = real_d.mean()
            log["HitCur/receive_dist_p90"] = torch.quantile(real_d, 0.90)
        elif self.hit_2ab_curriculum is None and self.in_2b_plus and ccfg.enabled and ccfg.per_env_dist:
            env_d = self._dist_table[self.env_dist_level]
            log["HitCur/receive_dist"] = env_d.mean()
            log["HitCur/receive_dist_p90"] = torch.quantile(env_d, 0.90)
        elif self.hit_2ab_curriculum is None:
            log["HitCur/receive_dist"] = torch.tensor(self.cur_receive_dist)
        self.shot_max_dist_ep[env_ids] = 0.0
        if self.hit_2ab_curriculum is None:
            log["HitCur/in_2b_plus"] = torch.tensor(float(self.in_2b_plus))
            log["HitCur/bridge_scale"] = torch.tensor(self.bridge_scale)
        log["HitCur/ema_return"] = torch.tensor(self.ema_return)
        log["HitCur/ema_serve"] = torch.tensor(self.ema_serve)
        log["HitCur/ema_hit_fall"] = torch.tensor(self.ema_hit_fall)

    def _update_per_env_dist(
        self, env_ids: torch.Tensor, success: torch.Tensor, peak_speed: torch.Tensor | None = None
    ) -> None:
        """Per-environment adaptive receive-distance level up (+1 on clean legal return) / down (-1 on error)."""
        ccfg = self.cfg.hit_curriculum
        if (
            self.hit_2ab_curriculum is not None
            or not (self.in_2b_plus and ccfg.enabled and ccfg.per_env_dist)
            or len(env_ids) == 0
        ):
            return
        max_lvl = len(self._dist_table) - 1
        cur_lvl = self.env_dist_level[env_ids]
        # In Stage 2C, gate expansion past level 2 (>2.6 m) on actual sprint speed >= 1.75 m/s
        # so envs never get buried in 4.0 m misses before their legs accelerate out of the 1.5 m/s basin.
        if self.hit_stage == "2c":
            spd = peak_speed if peak_speed is not None else self.chase_peak_speed_ep[env_ids]
            fast_enough = (cur_lvl < 2) | (spd >= 1.75)
            up = success & fast_enough
            delta = torch.where(
                up, torch.ones_like(env_ids), torch.where(success, torch.zeros_like(env_ids), -torch.ones_like(env_ids))
            )
        else:
            delta = torch.where(success, torch.ones_like(env_ids), -torch.ones_like(env_ids))
        self.env_dist_level[env_ids] = (cur_lvl + delta).clamp(0, max_lvl)

    def _flush_curriculum_gpu(self) -> None:
        super()._flush_curriculum_gpu()
        vals = self._hit_cur_buf.tolist()
        self._hit_cur_buf.zero_()
        rec_ok, rec_n, srv_ok, srv_n, srv_hi, fall_n, hit_n = vals
        if hit_n > 0.5:
            rec_rate = rec_ok / rec_n if rec_n > 0.5 else None
            srv_rate = srv_ok / srv_n if srv_n > 0.5 else None
            srv_high = srv_hi / srv_n if srv_n > 0.5 else None
            hit_fall = fall_n / hit_n
            self._advance_hit_curriculum(rec_rate, srv_rate, srv_high, hit_fall, int(round(hit_n)))

    def _advance_hit_curriculum(
        self,
        rec_rate: float | None,
        srv_rate: float | None,
        srv_high: float | None,
        hit_fall: float,
        count: int,
    ) -> None:
        ccfg = self.cfg.hit_curriculum
        if not ccfg.enabled:
            return
        alpha = 1.0 - (1.0 - ccfg.ema) ** max(count / 64.0, 1.0)
        if rec_rate is not None:
            self.ema_return += alpha * (rec_rate - self.ema_return)
        if srv_rate is not None:
            self.ema_serve += alpha * (srv_rate - self.ema_serve)
        if srv_high is not None:
            self.ema_serve_high += alpha * (srv_high - self.ema_serve_high)
        self.ema_hit_fall += alpha * (hit_fall - self.ema_hit_fall)
        self.cur_stage_shots += count
        self.cur_expand_shots += count
        if self.hit_2ab_curriculum is not None:
            return

        # Auto-promote 2A -> 2B
        if not self.in_2b_plus:
            if (
                self.cur_stage_shots >= ccfg.promote_2b_min_shots
                and self.ema_return >= ccfg.promote_2b_return
                and self.ema_serve >= ccfg.promote_2b_serve
                and self.ema_serve_high <= ccfg.promote_2b_high_fault
                and self.ema_hit_fall <= ccfg.promote_2b_fall
            ):
                self.in_2b_plus = True
                self.cur_expand_shots = 0
                print(
                    f"[be2e_hit] Auto-promoted 2A -> 2B! "
                    f"(return={self.ema_return:.3f}, serve={self.ema_serve:.3f}, "
                    f"high_fault={self.ema_serve_high:.4f}, fall={self.ema_hit_fall:.3f})",
                    flush=True,
                )
            return

        # In 2B: global fallback expansion (when per_env_dist=False); when per_env_dist=True,
        # each env independently climbs/descends _dist_table on every completed receive/rally shot.
        if ccfg.per_env_dist:
            self.cur_receive_dist = float(self._dist_table[self.env_dist_level].mean().item())
            return
        hcfg = self.cfg.hit
        if (
            self.cur_receive_dist < hcfg.receive_dist_max - 1e-6
            and self.cur_expand_shots >= ccfg.expand_min_shots
            and self.ema_return >= ccfg.expand_return
            and self.ema_hit_fall <= ccfg.expand_fall
        ):
            self.cur_receive_dist = min(hcfg.receive_dist_max, self.cur_receive_dist + hcfg.receive_dist_step)
            self.cur_expand_shots = 0
            print(
                f"[be2e_hit] Expanded receive max dist -> {self.cur_receive_dist:.2f} m "
                f"(return={self.ema_return:.3f}, fall={self.ema_hit_fall:.3f})",
                flush=True,
            )

    # ------------------------------------------------------------ curriculum persistence
    def curriculum_state_dict(self) -> dict[str, object]:
        """Extend the Loco snapshot with the stage/expansion/distance curriculum state."""
        state = super().curriculum_state_dict()
        state.update(curriculum_state.snapshot(self, curriculum_state.HIT_CURRICULUM_SCALARS, stage_attrs=True))
        if self.hit_2ab_curriculum is not None:
            state[HIT_2AB_CURRICULUM_KEY] = self.hit_2ab_curriculum.state_dict()
        return state

    def load_curriculum_state(self, state: dict[str, object], *, allow_resize: bool = False) -> None:
        """Restore Loco plus Stage 2 curriculum state; a Loco-only payload raises instead of restarting 2A."""
        super().load_curriculum_state(state, allow_resize=allow_resize)
        values = curriculum_state.restore(
            state,
            scalar_keys=curriculum_state.HIT_CURRICULUM_SCALARS,
            num_envs=self.num_envs,
            allow_resize=allow_resize,
            init_dist_level=self._init_dist_level,
            max_dist_level=self._dist_table.numel() - 1,
            stage_attrs=True,
        )
        for key, value in values.items():
            setattr(self, key, value)
        ladder = self.hit_2ab_curriculum
        if ladder is not None:
            if HIT_2AB_CURRICULUM_KEY in state:
                ladder.load_state_dict(state[HIT_2AB_CURRICULUM_KEY], allow_resize=allow_resize)
            else:
                levels = self.env_dist_level + 1 if self.in_2b_plus else 0
                bridge_steps = round((1.0 - self.bridge_scale) * ladder.bridge_steps) if self.in_2b_plus else 0
                ladder.seed(levels, levels - 1, bridge_steps)
