"""Ball-free timed-command tasks on the original robot and play-branch physics.

The shuttle is parked far from the learner, receives no force and is excluded
from contact/rule settlement. Only the command sampler changes: actor columns
remain exactly the 103-D submission interface. Episode completion is a natural
termination, never a safety-timeout truncation.
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from . import command_player_cfg
from .command_player_cfg import PLAN_NONE, PLAN_OK, CommandObservation
from .dual_agent_env import DualAgentBadmintonEnv
from .dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from .reward_math import (
    command_tracking_scores,
    complete_episode_outcomes,
    movement_root_velocity,
    movement_swing_success,
    movement_tracking,
    r32_action_step_cost,
    r32_distance_score,
    r32_racket_scores,
    r32_recovery_score,
    r32_root_velocity_score,
    r32_stability_step_cost,
    r32_swing_success,
    r32_window_payment,
    r33_common_progress,
    r33_continuous_rewards,
    r34_continuous_stability,
    racket_center_reference,
    recovery_braking_cost,
    stability_cost,
    standing_state,
    standing_streak,
)

REWARD_TERMS = (
    "position",
    "orientation",
    "velocity",
    "completion",
    "balance",
    "action_rate",
    "stability",
    "loss",
    "braking",
    "hold",
    # Appended for the explicit movement task variants; legacy term indices stay unchanged.
    "signed_progress",
    "target_tracking",
    "root_velocity",
    "arrival_hold",
    # doc/32 is a separate reward task; legacy columns stay in place for old runs.
    "r32_move_distance",
    "r32_move_velocity",
    "r32_swing_preparation",
    "r32_swing_position",
    "r32_swing_face",
    "r32_swing_velocity",
    "r32_swing_acceleration",
    "r32_recovery_continuous",
    "r32_final_hold",
    "r32_coordination",
    "r32_action_cost",
    "r32_stability_cost",
    "r32_fall",
    # doc/33 is a temporary discovery task, not an additional legacy/r32 payment.
    "r33_new_progress",
    "r33_distance",
    "r33_velocity",
    # doc/34 keeps discovery unchanged and appends only bounded stability payments.
    "r34_stable_move",
    "r34_stable_goal",
    "r34_final_hold",
)
R32_REWARD_TERMS = REWARD_TERMS[REWARD_TERMS.index("r32_move_distance") : REWARD_TERMS.index("r33_new_progress")]
R32_COMPONENT_TERMS = R32_REWARD_TERMS[:-3]
R33_REWARD_TERMS = REWARD_TERMS[REWARD_TERMS.index("r33_new_progress") : REWARD_TERMS.index("r34_stable_move")]
R34_REWARD_TERMS = REWARD_TERMS[REWARD_TERMS.index("r34_stable_move") :]
MOVEMENT_STAGES = ("a_move", "a_move_swing")
DIRECTION_NAMES = ("forward", "backward", "left", "right")
DIRECTION_VECTORS = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
MOVEMENT_SAMPLE_KEYS = ("start_root_xy", "movement_direction", "movement_distance", "swing_height_tier")
HOLD_METRIC_NAMES = (
    "position_error_m",
    "linear_speed_mps",
    "angular_speed_radps",
    "lean_angle_deg",
    "root_height_m",
)
SWING_HISTORY_STEPS = 31
ERROR_NAMES = (
    "normal_position_m",
    "tangent_y_position_m",
    "tangent_z_position_m",
    "signed_normal_position_m",
    "signed_tangent_y_position_m",
    "signed_tangent_z_position_m",
    "plane_angle_deg",
    "normal_velocity_mps",
    "signed_normal_velocity_error_mps",
    "tangent_velocity_mps",
    "directed_plane_angle_deg",
    "stand_position_m",
)


class SampledCommandObservation(CommandObservation):
    """The submission observation layout, with commands supplied by the curriculum."""

    def _update_command(self, env):
        env._update_sampled_commands(self)


@configclass
class CommandTrainEnvCfg(DualAgentBadmintonEnvCfg):
    stage: str = "a0"
    reward_design: str = "legacy"
    # Explicit opt-in for the ball-free a_move physics fast path (doc/36).
    # Default False preserves every historical caller and fixed-set evaluation.
    a_move_fast_path: bool = False
    command_mode: str = "racket"
    aux_episode_steps: tuple = (60, 75)
    aux_target_time_s: tuple = (0.60, 0.90)
    aux_close_delay_s: float = 0.05
    aux_simple_position_jitter_m: float = 0.05
    aux_angle_jitter_deg: float = 5.0
    aux_simple_speed: tuple = (0.5, 1.5)
    reference_swing_s: float = 0.20
    position_weight: float = 2.0
    orientation_weight: float = 0.5
    velocity_weight: float = 1.0
    completion_weight: float = 1.0
    balance_weight: float = 0.5
    action_rate_weight: float = 0.001
    stability_weight: float = 0.5
    stability_angle_deg: float = 20.0
    stability_min_height: float = 0.45
    failure_reward: float = -10.0
    fall_height_m: float = 0.35
    fall_angle_deg: float = 60.0
    fall_steps: int = 5
    # Explicit opt-in keeps historical 1.2--3 s reward semantics unchanged.
    # Training/evaluation entry points set aux_episode_steps=(200, 200) with it.
    complete_task: bool = False
    hold_steps: int = 50
    hold_position_tolerance_m: float = 0.15
    hold_linear_tolerance_mps: float = 0.20
    hold_angular_tolerance_radps: float = 0.50
    hold_angle_tolerance_deg: float = 20.0
    hold_min_height_m: float = 0.45
    hold_weight: float = 1.0
    braking_weight: float = 0.5
    braking_activation_distance_m: float = 0.30
    braking_full_weight_distance_m: float = 0.15
    # doc/31: explicit six-second movement and movement-plus-swing variants.
    movement_distance_m: tuple = (0.4, 0.8)
    movement_target_time_s: tuple = (2.5, 3.5)
    movement_max_speed_mps: float = 0.50
    movement_slowing_distance_m: float = 0.50
    movement_velocity_scale_mps: float = 0.25
    movement_progress_weight: float = 4.0
    movement_target_weight: float = 2.0
    movement_velocity_weight: float = 1.0
    movement_arrival_weight: float = 1.0
    movement_racket_offset_xy: tuple = (0.35, -0.35)
    movement_height_tiers_m: tuple = (0.6, 0.9, 1.2)
    movement_swing_speed: tuple = (1.0, 1.5)
    arrival_deadline_s: float = 5.0

    def __post_init__(self):
        super().__post_init__()
        command_player_cfg.install(self, 0)
        self.observations.player_0.observation.func = SampledCommandObservation
        self.sim.physx.gpu_max_rigid_patch_count = 2**19


class CommandTrainEnv(DualAgentBadmintonEnv):
    """Finite command episodes; complete mode adds 4 s recovery and final hold settlement."""

    def __init__(self, cfg, **kwargs):
        self._a_move_fast_path = bool(getattr(cfg, "a_move_fast_path", False))
        if self._a_move_fast_path and cfg.stage != "a_move":
            raise ValueError("a_move_fast_path is only valid with explicit stage=a_move")
        discovery_designs = ("r33_discovery_v1", "r34_discovery_stability_v1")
        if cfg.reward_design not in ("legacy", "r32_v1", *discovery_designs):
            raise ValueError(f"Unknown reward_design={cfg.reward_design!r}")
        if cfg.reward_design in ("r32_v1", *discovery_designs) and cfg.stage not in MOVEMENT_STAGES:
            raise ValueError(f"{cfg.reward_design} is defined only for movement stages")
        if cfg.reward_design in discovery_designs and cfg.stage != "a_move":
            raise ValueError(f"{cfg.reward_design} is defined only for 100% move-only episodes")
        # The base constructor samples the first commands, so this must exist
        # before super().__init__(). Full resume overwrites it through the wrapper.
        self.curriculum_iteration = 0
        super().__init__(cfg, **kwargs)
        n, device = self.num_envs, self.device
        self.single_agent_action_dim = self.action_manager.total_action_dim // 2
        self.max_episode_length = int(cfg.aux_episode_steps[1])
        self.feed_bank_digest = "ball-free"
        self.sweet_id = self.scene["robot_0"].find_bodies("racket_sweet_spot")[0][0]
        self.foot_body_ids = [
            self.scene["robot_0"].find_bodies("left_foot_link")[0][0],
            self.scene["robot_0"].find_bodies("right_foot_link")[0][0],
        ]
        self.reward_buf = torch.zeros(n, device=device)
        self.reward_terms = torch.zeros((n, len(REWARD_TERMS)), device=device)
        self.episode_reward_terms = torch.zeros_like(self.reward_terms)
        self.end_episode_reward_terms = torch.zeros_like(self.reward_terms)
        self.end_episode_reward_total = torch.zeros(n, device=device)
        self.rally_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.episode_end = torch.zeros(n, dtype=torch.long, device=device)
        self.episode_active = torch.zeros(n, dtype=torch.bool, device=device)
        self.episode_target_time = torch.zeros(n, device=device)
        self.episode_center = torch.zeros((n, 3), device=device)
        self.episode_normal = torch.zeros((n, 3), device=device)
        self.episode_speed = torch.zeros(n, device=device)
        self.episode_stand = torch.zeros((n, 2), device=device)
        self.episode_start_xy = torch.zeros((n, 2), device=device)
        self.episode_foot_start_xy = torch.zeros((n, 2), device=device)
        self.episode_feet_start = torch.zeros((n, 2, 3), device=device)
        self.discovery_b_max = torch.zeros(n, device=device)
        self.discovery_max_valid_root_reduction = torch.zeros(n, device=device)
        self.discovery_first_b01_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.discovery_first_b02_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.discovery_foot_midpoint_progress = torch.zeros(n, device=device)
        self.discovery_foot_max_z = torch.zeros((n, 2), device=device)
        self.r34_metric_names = (
            "body",
            "upright",
            "height",
            "angular",
            "lean_angle_rad",
            "distance_m",
            "root_linear_speed_mps",
            "root_angular_speed_radps",
            "roll_pitch_angular_speed_radps",
            "move_gate",
            "goal_gate",
            "stop",
            "velocity_toward_mps",
            "continuous_valid",
            "stable_move_payment",
            "stable_goal_payment",
        )
        self.r34_metrics = {name: torch.zeros(n, device=device) for name in self.r34_metric_names}
        self.discovery_trajectory = None
        self.movement_direction = torch.full((n,), -1, dtype=torch.long, device=device)
        self.movement_distance = torch.zeros(n, device=device)
        self.swing_height_tier = torch.full((n,), -1, dtype=torch.long, device=device)
        self.previous_stand_distance = torch.zeros(n, device=device)
        self.min_stand_distance = torch.zeros(n, device=device)
        self.first_arrival_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.episode_index = torch.full((n,), -1, dtype=torch.long, device=device)
        self.completion_paid = torch.zeros(n, dtype=torch.bool, device=device)
        self.completion_count = torch.zeros(n, dtype=torch.long, device=device)
        self.coordination_count = torch.zeros(n, dtype=torch.long, device=device)
        self.end_coordination_count = torch.zeros(n, dtype=torch.long, device=device)
        self.hold_paid = torch.zeros(n, dtype=torch.bool, device=device)
        self.hold_count = torch.zeros(n, dtype=torch.long, device=device)
        self.hold_streak = torch.zeros(n, dtype=torch.long, device=device)
        self.raw_joint = torch.zeros(n, dtype=torch.bool, device=device)
        self.strict_raw_joint = torch.zeros(n, dtype=torch.bool, device=device)
        self.fall_count = torch.zeros(n, dtype=torch.long, device=device)
        self.end_mask = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_natural = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_fall = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_active = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.end_joint = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_target_swing = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_strict_target_swing = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_hold = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_full_success = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_completion_count = torch.zeros(n, dtype=torch.long, device=device)
        self.end_hold_count = torch.zeros(n, dtype=torch.long, device=device)
        self.end_hold_streak = torch.zeros(n, dtype=torch.long, device=device)
        self.end_arrival = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_arrival_time_s = torch.full((n,), float("nan"), device=device)
        self.end_at_target = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_root_delta = torch.zeros((n, 2), device=device)
        self.end_root_displacement = torch.zeros(n, device=device)
        self.end_signed_target_progress = torch.zeros(n, device=device)
        self.end_discovery_b_max = torch.zeros(n, device=device)
        self.end_discovery_max_valid_root_reduction = torch.zeros(n, device=device)
        self.end_discovery_first_b01_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.end_discovery_first_b02_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.end_discovery_foot_midpoint_delta = torch.zeros((n, 2), device=device)
        self.end_discovery_foot_delta = torch.zeros((n, 2, 3), device=device)
        self.end_discovery_foot_max_z = torch.zeros((n, 2), device=device)
        self.end_min_stand_distance = torch.zeros(n, device=device)
        self.end_target_distance = torch.zeros(n, device=device)
        self.end_movement_direction = torch.full((n,), -1, dtype=torch.long, device=device)
        self.end_swing_height_tier = torch.full((n,), -1, dtype=torch.long, device=device)
        self.end_target_actual_normal_speed = torch.full((n,), float("nan"), device=device)
        self.end_target_command_normal_speed = torch.full((n,), float("nan"), device=device)
        self.target_errors = {name: torch.full((n,), float("nan"), device=device) for name in ERROR_NAMES}
        self.end_errors = {name: torch.full((n,), float("nan"), device=device) for name in ERROR_NAMES}
        self.hold_metrics = {name: torch.zeros(n, device=device) for name in HOLD_METRIC_NAMES}
        self.end_hold_metrics = {name: torch.zeros(n, device=device) for name in HOLD_METRIC_NAMES}
        self.target_actual_normal_speed = torch.full((n,), float("nan"), device=device)
        self.target_command_normal_speed = torch.full((n,), float("nan"), device=device)
        self.swing_time_history = torch.full((n, SWING_HISTORY_STEPS), float("nan"), device=device)
        self.swing_actual_speed_history = torch.full_like(self.swing_time_history, float("nan"))
        self.swing_command_speed_history = torch.full_like(self.swing_time_history, float("nan"))
        self._serve_plan = None
        self.command_design = None
        self.fixed_samples = None
        self.record_evaluation = False
        self.eval_episodes = []

    @property
    def movement_task(self):
        return self.cfg.stage in MOVEMENT_STAGES

    @property
    def r32_task(self):
        return self.cfg.reward_design == "r32_v1"

    @property
    def r33_task(self):
        # Shared discovery semantics: r34 only appends its explicit stability module.
        return self.cfg.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1")

    @property
    def r34_task(self):
        return self.cfg.reward_design == "r34_discovery_stability_v1"

    @property
    def command(self):
        return self.command_terms[0]

    def learner_ball_obs(self):
        """Privileged critic suffix: no ball in this auxiliary task."""
        return torch.zeros((self.num_envs, 6), device=self.device)

    def _pay(self, term, value, ids=None):
        column = REWARD_TERMS.index(term)
        if ids is None:
            self.reward_buf += value
            self.reward_terms[:, column] += value
        else:
            self.reward_buf[ids] += value
            self.reward_terms[ids, column] += value

    def _apply_shuttle_forces(self):
        if self._a_move_fast_path:
            # A new permanent composer is zero and inactive, and this fast path
            # never calls its setter. RigidObject.reset(env_ids) still clears
            # selected values; no a_move code has another shuttle force source.
            # Thus write_data_to_sim needs no zero-wrench submission at all.
            return
        zero = torch.zeros((self.num_envs, 3), device=self.device)
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=zero.unsqueeze(1), torques=zero.unsqueeze(1), is_global=False
        )

    def _detect_landing(self):
        if self._a_move_fast_path:
            # shuttle_landed retains its initial/reset False value and is unused
            # by this ball-free task; all real-ball stages keep the base logic.
            return
        return super()._detect_landing()

    def _update_hits(self):
        if self._a_move_fast_path:
            # Every a_move command has active=false. Avoid 20 empty due/nonzero
            # checks per control step; do not replace them with a syncing any().
            return
        # No shuttle contact is settled. This physics-step hook samples the first
        # state at/after t*, rather than selecting an episode's best frame.
        command = self.command
        elapsed = (self._sim_step_counter - command._step) * self.physics_dt
        time_left = command.deadline - command.clock - elapsed
        due = self.episode_active & ~self.completion_paid & (time_left <= 0)
        ids = due.nonzero(as_tuple=False).flatten()
        if not len(ids):
            return
        robot = self.scene["robot_0"].data
        local_axis = torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(len(ids), -1)
        position = robot.body_pos_w[ids, self.sweet_id] - self.scene.env_origins[ids]
        velocity = robot.body_lin_vel_w[ids, self.sweet_id]
        face = quat_apply(robot.body_quat_w[ids, self.sweet_id], local_axis)
        root_xy = robot.root_pos_w[ids, :2] - self.scene.env_origins[ids, :2]
        stand_error = (root_xy - self.episode_stand[ids]).norm(dim=-1)
        if self.r32_task:
            scores, errors = r32_racket_scores(
                position,
                velocity,
                face,
                self.episode_center[ids],
                self.episode_normal[ids],
                self.episode_speed[ids],
                self.episode_speed[ids],
            )
            position_score, face_score, velocity_score = scores
            self._pay("r32_swing_position", 1.5 * position_score, ids)
            self._pay("r32_swing_face", 0.5 * face_score, ids)
            self._pay("r32_swing_velocity", 2.0 * velocity_score, ids)
            self.raw_joint[ids] = r32_swing_success(errors, self.episode_speed[ids])
            self.strict_raw_joint[ids] = r32_swing_success(errors, self.episode_speed[ids], stand_error)
        else:
            scores, errors = command_tracking_scores(
                position,
                velocity,
                face,
                self.episode_center[ids],
                self.episode_speed[ids, None] * self.episode_normal[ids],
                self.episode_normal[ids],
                self.episode_speed[ids],
                position_scale=self._position_scale(),
            )
            position_score, orientation_score, velocity_score = scores
            completion = (
                2 * position_score
                + orientation_score
                + velocity_score
                + position_score * orientation_score * velocity_score
            )
            self._pay("completion", self.cfg.completion_weight * completion, ids)
            self.raw_joint[ids] = errors["joint"]
            self.strict_raw_joint[ids] = movement_swing_success(errors, self.episode_speed[ids], stand_error)
        self.completion_paid[ids] = True
        self.completion_count[ids] += 1
        errors["stand_position_m"] = stand_error
        normal = self.episode_normal[ids]
        self.target_actual_normal_speed[ids] = (velocity * normal).sum(-1)
        self.target_command_normal_speed[ids] = self.episode_speed[ids]
        for name in ERROR_NAMES:
            if name in errors:
                self.target_errors[name][ids] = errors[name]

    def _update_rally_result(self):
        # The parked shuttle has no bearing on auxiliary episode termination.
        return

    def _position_scale(self):
        return {"a0": 2.0, "a1": 1.5, "a2": 1.0}.get(self.cfg.stage, 1.0)

    def _regularization_parts(self):
        cfg = self.cfg
        delta = (self.action_manager.action - self.action_manager.prev_action)[:, : self.single_agent_action_dim]
        robot = self.scene["robot_0"].data
        height = robot.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        cost = stability_cost(robot.projected_gravity_b, height, cfg.stability_angle_deg, cfg.stability_min_height)
        return torch.stack(
            (
                -cfg.action_rate_weight * delta.square().sum(-1),
                -cfg.stability_weight * self.step_dt * cost,
            ),
            -1,
        )

    def _tracking_reward(self):
        command = self.command
        active = command.active
        if not bool(active.any()):
            return
        robot = self.scene["robot_0"].data
        ids = active.nonzero(as_tuple=False).flatten()
        normal = command.direction[ids]
        speed = command.magnitude[ids, 0]
        time_left = command.deadline[ids] - command.clock[ids]
        reference, reference_velocity = racket_center_reference(
            command.racket_target[ids], normal, speed, time_left, self.cfg.reference_swing_s
        )
        axis = torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(len(ids), -1)
        scores, _ = command_tracking_scores(
            robot.body_pos_w[ids, self.sweet_id] - self.scene.env_origins[ids],
            robot.body_lin_vel_w[ids, self.sweet_id],
            quat_apply(robot.body_quat_w[ids, self.sweet_id], axis),
            reference,
            reference_velocity,
            normal,
            speed,
            position_scale=self._position_scale(),
        )
        position_score, orientation_score, velocity_score = scores
        phase = (1 - time_left / self.cfg.reference_swing_s).clamp(0, 1)
        if self.record_evaluation:
            samples = (
                (self.swing_time_history, time_left),
                (
                    self.swing_actual_speed_history,
                    (robot.body_lin_vel_w[ids, self.sweet_id] * normal).sum(-1),
                ),
                (self.swing_command_speed_history, (reference_velocity * normal).sum(-1)),
            )
            for history, values in samples:
                shifted = torch.roll(history[ids], shifts=-1, dims=1)
                shifted[:, -1] = values
                history[ids] = shifted
        self._pay("position", self.cfg.position_weight * self.step_dt * position_score, ids)
        self._pay("orientation", self.cfg.orientation_weight * self.step_dt * orientation_score, ids)
        self._pay("velocity", self.cfg.velocity_weight * self.step_dt * phase * velocity_score, ids)

    def _movement_reward(self):
        """Dense walk-and-stop shaping for doc/31; no racket reward on move-only episodes."""
        robot = self.scene["robot_0"].data
        root_xy = robot.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        distance = (root_xy - self.command.stand).norm(dim=-1)
        signed_progress, target_score = movement_tracking(
            self.previous_stand_distance, distance, wide_tail=self.cfg.stage == "a_move_swing"
        )
        _, velocity_score = movement_root_velocity(
            root_xy,
            self.command.stand,
            robot.root_lin_vel_w[:, :2],
            self.cfg.movement_max_speed_mps,
            self.cfg.movement_slowing_distance_m,
            self.cfg.movement_velocity_scale_mps,
        )
        self._pay("signed_progress", self.cfg.movement_progress_weight * signed_progress)
        self._pay("target_tracking", self.cfg.movement_target_weight * self.step_dt * target_score)
        self._pay("root_velocity", self.cfg.movement_velocity_weight * self.step_dt * velocity_score)
        # hold_streak > 0 is the current strict standing_state result, not a latched success.
        self._pay(
            "arrival_hold",
            self.cfg.movement_arrival_weight * self.step_dt * (self.hold_streak > 0).float(),
        )
        self.min_stand_distance = torch.minimum(self.min_stand_distance, distance)
        new_arrival = (
            (self.first_arrival_step < 0)
            & (self.movement_distance > 0)
            & (distance <= self.cfg.hold_position_tolerance_m)
            & (self.rally_steps * self.step_dt <= self.cfg.arrival_deadline_s + 1e-6)
        )
        self.first_arrival_step[new_arrival] = self.rally_steps[new_arrival]
        self.previous_stand_distance = distance

    def _r32_continuous_reward(self):
        """doc/32 window payments with fixed planned denominators and no legacy add-ons."""
        robot = self.scene["robot_0"].data
        root = robot.root_pos_w - self.scene.env_origins
        root_xy = root[:, :2]
        distance = (root_xy - self.command.stand).norm(dim=-1)
        moving = self.movement_distance > 0
        active = self.episode_active
        step = self.rally_steps
        target_step = torch.round(self.episode_target_time / self.step_dt).long()
        distance_score = r32_distance_score(distance)

        # W: active 1..K*, move-only 1..150; stand-still has no movement payment.
        move_end = torch.where(active, target_step, torch.full_like(target_step, 150))
        in_move = moving & (step >= 1) & (step <= move_end)
        _, root_velocity_score = r32_root_velocity_score(root_xy, self.command.stand, robot.root_lin_vel_w[:, :2])
        self._pay(
            "r32_move_distance",
            r32_window_payment(distance_score, 2.0, move_end, in_move),
        )
        self._pay(
            "r32_move_velocity",
            r32_window_payment(root_velocity_score, 1.0, move_end, in_move),
        )

        # P and S share the same physical reference curve. Event terms are paid
        # separately by _update_hits at the first physics sample at/after t*.
        pre_target = (active & (step <= target_step)).nonzero(as_tuple=False).flatten()
        if len(pre_target):
            time_left = self.episode_target_time[pre_target] - step[pre_target].float() * self.step_dt
            normal = self.episode_normal[pre_target]
            speed = self.episode_speed[pre_target]
            reference, reference_velocity = racket_center_reference(
                self.episode_center[pre_target], normal, speed, time_left, self.cfg.reference_swing_s
            )
            axis = torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(len(pre_target), -1)
            scores, _ = r32_racket_scores(
                robot.body_pos_w[pre_target, self.sweet_id] - self.scene.env_origins[pre_target],
                robot.body_lin_vel_w[pre_target, self.sweet_id],
                quat_apply(robot.body_quat_w[pre_target, self.sweet_id], axis),
                reference,
                normal,
                speed,
                (reference_velocity * normal).sum(-1),
            )
            position_score, _, velocity_score = scores
            preparation = step[pre_target] <= target_step[pre_target] - 10
            acceleration = step[pre_target] >= target_step[pre_target] - 9
            self._pay(
                "r32_swing_preparation",
                r32_window_payment(position_score, 0.5, target_step[pre_target] - 10, preparation),
                pre_target,
            )
            self._pay(
                "r32_swing_acceleration",
                r32_window_payment(velocity_score, 0.5, 10, acceleration),
                pre_target,
            )

        # H: active K*+13..300, move-only 151..300, stand-still 1..300.
        recovery_start = torch.where(
            active,
            target_step + 13,
            torch.where(moving, torch.full_like(target_step, 151), torch.ones_like(target_step)),
        )
        in_recovery = (step >= recovery_start) & (step <= 300)
        recovery_score = r32_recovery_score(
            distance, robot.root_lin_vel_w, robot.root_ang_vel_w, robot.projected_gravity_b
        )
        self._pay(
            "r32_recovery_continuous",
            r32_window_payment(recovery_score, 0.5, 301 - recovery_start, in_recovery),
        )

        delta = (self.action_manager.action - self.action_manager.prev_action)[:, : self.single_agent_action_dim]
        self._pay("r32_action_cost", -r32_action_step_cost(delta, 300))
        self._pay(
            "r32_stability_cost",
            -r32_stability_step_cost(robot.projected_gravity_b, root[:, 2], 300),
        )

        # Preserve the +/-0.30 s target-time curve even after the observable hit
        # command closes at t*+0.05 s. Empty entries remain NaN, never zero-filled.
        history_ids = active.nonzero(as_tuple=False).flatten()
        if len(history_ids):
            offset = step[history_ids] - target_step[history_ids] + 15
            valid = (offset >= 0) & (offset < SWING_HISTORY_STEPS)
            ids = history_ids[valid]
            columns = offset[valid]
            if len(ids):
                time_left = self.episode_target_time[ids] - step[ids].float() * self.step_dt
                normal = self.episode_normal[ids]
                actual = (robot.body_lin_vel_w[ids, self.sweet_id] * normal).sum(-1)
                phase = (1.0 - time_left / self.cfg.reference_swing_s).clamp(0.0, 1.0)
                self.swing_time_history[ids, columns] = time_left
                self.swing_actual_speed_history[ids, columns] = actual
                self.swing_command_speed_history[ids, columns] = phase * self.episode_speed[ids]

        self.min_stand_distance = torch.minimum(self.min_stand_distance, distance)
        new_arrival = (
            (self.first_arrival_step < 0)
            & moving
            & (distance <= self.cfg.hold_position_tolerance_m)
            & (step.float() * self.step_dt <= self.cfg.arrival_deadline_s + 1e-6)
        )
        self.first_arrival_step[new_arrival] = step[new_arrival]
        self.previous_stand_distance = distance

    def _r33_continuous_reward(self):
        """doc/33 discovery-only payment: retain valid root/foot progress even if a later fall ends the episode."""
        robot = self.scene["robot_0"].data
        root = robot.root_pos_w - self.scene.env_origins
        root_xy = root[:, :2]
        feet = robot.body_pos_w[:, self.foot_body_ids] - self.scene.env_origins[:, None]
        foot_midpoint = feet[:, :, :2].mean(dim=1)
        lean = torch.acos((-robot.projected_gravity_b[:, 2]).clamp(-1, 1))
        valid = (root[:, 2] >= 0.45) & (lean <= math.radians(45.0)) & (self.fall_count < self.cfg.fall_steps)
        previous_b = self.discovery_b_max.clone()
        new_b, increment, metrics = r33_common_progress(
            root_xy,
            self.command.stand,
            self.episode_start_xy,
            foot_midpoint,
            self.episode_foot_start_xy,
            previous_b,
            valid,
        )
        initial_distance = metrics["initial_distance_m"]
        self._pay("r33_new_progress", 3.0 * increment / initial_distance)
        distance_payment, velocity_payment = r33_continuous_rewards(
            root_xy,
            self.command.stand,
            self.episode_start_xy,
            robot.root_lin_vel_w[:, :2],
            valid,
        )
        self._pay("r33_distance", distance_payment)
        self._pay("r33_velocity", velocity_payment)
        if self.r34_task:
            stable_move, stable_goal, stability = r34_continuous_stability(
                metrics["common_progress_m"],
                root_xy,
                self.command.stand,
                robot.root_lin_vel_w[:, :2],
                robot.root_ang_vel_w,
                robot.projected_gravity_b,
                root[:, 2],
                self.fall_count < self.cfg.fall_steps,
                self.movement_distance > 0,
            )
            self._pay("r34_stable_move", stable_move)
            self._pay("r34_stable_goal", stable_goal)
            for name in self.r34_metric_names:
                if name == "stable_move_payment":
                    self.r34_metrics[name] = stable_move
                elif name == "stable_goal_payment":
                    self.r34_metrics[name] = stable_goal
                else:
                    self.r34_metrics[name] = stability[name]
        else:
            for value in self.r34_metrics.values():
                value.zero_()
        self.discovery_b_max = new_b
        root_reduction = metrics["root_reduction_m"].clamp_min(0.0)
        root_reduction = torch.minimum(root_reduction, initial_distance)
        self.discovery_max_valid_root_reduction = torch.where(
            valid,
            torch.maximum(self.discovery_max_valid_root_reduction, root_reduction),
            self.discovery_max_valid_root_reduction,
        )
        first01 = (self.discovery_first_b01_step < 0) & (new_b >= 0.10)
        first02 = (self.discovery_first_b02_step < 0) & (new_b >= 0.20)
        self.discovery_first_b01_step[first01] = self.rally_steps[first01]
        self.discovery_first_b02_step[first02] = self.rally_steps[first02]
        self.discovery_foot_midpoint_progress = metrics["foot_progress_m"]
        self.discovery_foot_max_z = torch.where(
            valid[:, None], torch.maximum(self.discovery_foot_max_z, feet[:, :, 2]), self.discovery_foot_max_z
        )

        distance = metrics["distance_m"]
        self.min_stand_distance = torch.minimum(self.min_stand_distance, distance)
        new_arrival = (
            (self.first_arrival_step < 0)
            & (distance <= self.cfg.hold_position_tolerance_m)
            & (self.rally_steps.float() * self.step_dt <= self.cfg.arrival_deadline_s + 1e-6)
        )
        self.first_arrival_step[new_arrival] = self.rally_steps[new_arrival]
        self.previous_stand_distance = distance

        if self.record_evaluation:
            if self.discovery_trajectory is None:
                shape = (self.num_envs, 300)
                self.discovery_trajectory = {
                    "root_xy": torch.full(shape + (2,), float("nan"), device=self.device),
                    "left_foot_xyz": torch.full(shape + (3,), float("nan"), device=self.device),
                    "right_foot_xyz": torch.full(shape + (3,), float("nan"), device=self.device),
                    "foot_midpoint_xy": torch.full(shape + (2,), float("nan"), device=self.device),
                    "b_max_m": torch.full(shape, float("nan"), device=self.device),
                    "valid": torch.full(shape, float("nan"), device=self.device),
                    "root_reduction_m": torch.full(shape, float("nan"), device=self.device),
                    "foot_progress_m": torch.full(shape, float("nan"), device=self.device),
                }
                if self.r34_task:
                    for name in self.r34_metric_names:
                        self.discovery_trajectory[name] = torch.full(shape, float("nan"), device=self.device)
            column = (self.rally_steps - 1).clamp(0, 299)
            rows = torch.arange(self.num_envs, device=self.device)
            values = {
                "root_xy": root_xy,
                "left_foot_xyz": feet[:, 0],
                "right_foot_xyz": feet[:, 1],
                "foot_midpoint_xy": foot_midpoint,
                "b_max_m": new_b,
                "valid": valid.float(),
                "root_reduction_m": metrics["root_reduction_m"],
                "foot_progress_m": metrics["foot_progress_m"],
            }
            if self.r34_task:
                values.update(self.r34_metrics)
            for name, value in values.items():
                self.discovery_trajectory[name][rows, column] = value

    def _balance_reward(self):
        robot = self.scene["robot_0"].data
        root = robot.root_pos_w - self.scene.env_origins
        stand_error = (root[:, :2] - self.command.stand).norm(dim=-1)
        cost = ((stand_error - 0.15) / 0.40).clamp_min(0).square()
        # Precise standing must not suppress a contact-time whole-body swing.
        contact = self.command.active & ((self.command.deadline - self.command.clock).abs() < 0.10)
        weight = self.cfg.balance_weight * torch.where(contact, torch.full_like(cost, 0.2), torch.ones_like(cost))
        self._pay("balance", -weight * self.step_dt * cost)

    def _update_hold(self):
        """Update every step; only complete mode adds the new braking reward."""
        robot = self.scene["robot_0"].data
        root = robot.root_pos_w - self.scene.env_origins
        height = root[:, 2]
        stand_error = (root[:, :2] - self.command.stand).norm(dim=-1)
        within, metrics = standing_state(
            root[:, :2],
            self.command.stand,
            robot.root_lin_vel_w,
            robot.root_ang_vel_w,
            robot.projected_gravity_b,
            height,
            self.cfg.hold_position_tolerance_m,
            self.cfg.hold_linear_tolerance_mps,
            self.cfg.hold_angular_tolerance_radps,
            self.cfg.hold_angle_tolerance_deg,
            self.cfg.hold_min_height_m,
        )
        self.hold_streak = standing_streak(self.hold_streak, within)
        for name, value in metrics.items():
            self.hold_metrics[name] = value
        if self.cfg.complete_task and not self.r32_task and not self.r33_task:
            # Movement tasks brake after arrival even while a future swing is
            # active. Legacy complete200 keeps its original no-active-braking semantics.
            braking_active = self.command.active
            if self.movement_task:
                braking_active = self.command.active & (stand_error > self.cfg.braking_full_weight_distance_m)
            cost = recovery_braking_cost(
                robot.root_lin_vel_w,
                robot.root_ang_vel_w,
                stand_error,
                braking_active,
                self.cfg.hold_linear_tolerance_mps,
                self.cfg.hold_angular_tolerance_radps,
                self.cfg.braking_activation_distance_m,
                self.cfg.braking_full_weight_distance_m,
            )
            self._pay("braking", -self.cfg.braking_weight * self.step_dt * cost)

    def _severe_now(self):
        robot = self.scene["robot_0"].data
        height = robot.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        angle = torch.acos((-robot.projected_gravity_b[:, 2]).clamp(-1, 1))
        return (height < self.cfg.fall_height_m) | (angle > math.radians(self.cfg.fall_angle_deg))

    def step(self, action):
        action = torch.cat((action, torch.zeros_like(action)), dim=-1)
        self.reward_buf.zero_()
        self.reward_terms.zero_()
        self.end_mask.zero_()
        self.rally_steps += 1
        self.extras["log"] = {}
        self.extras.pop("final_obs", None)
        self.extras.pop("final_privileged", None)
        obs, extras = super().step(action)
        if self.r33_task:
            self._update_hold()
            self._r33_continuous_reward()
        elif self.r32_task:
            self._update_hold()
            self._r32_continuous_reward()
        else:
            self._tracking_reward()
            self._balance_reward()
            penalty = self._regularization_parts()
            self._pay("action_rate", penalty[:, 0])
            self._pay("stability", penalty[:, 1])
            self._update_hold()
            if self.movement_task:
                self._movement_reward()

        severe = self._severe_now()
        self.fall_count = torch.where(severe, self.fall_count + 1, torch.zeros_like(self.fall_count))
        fall = self.fall_count >= self.cfg.fall_steps
        natural = self.rally_steps >= self.episode_end
        ended = fall | natural
        swing_for_success = self.strict_raw_joint if self.cfg.stage == "a_move_swing" else self.raw_joint
        hold, full_success = complete_episode_outcomes(swing_for_success, self.hold_streak, fall, self.cfg.hold_steps)
        moving = self.movement_distance > 0
        coordination_success = torch.zeros_like(hold)
        if self.r32_task:
            coordination_success = (
                (
                    (self.episode_active & self.strict_raw_joint)
                    | (~self.episode_active & moving & (self.first_arrival_step > 0))
                )
                & hold
                & ~fall
            )
            full_success = torch.where(moving, coordination_success, hold)
        elif self.cfg.stage == "a_move":
            # Legacy movement-only completion is retained for old fixed-set comparisons.
            full_success = hold
        ids = ended.nonzero(as_tuple=False).flatten()
        if len(ids):
            fall_ids = fall.nonzero(as_tuple=False).flatten()
            if len(fall_ids) and not self.r33_task:
                term = "r32_fall" if self.r32_task else "loss"
                weight = -10.0 if self.r32_task else self.cfg.failure_reward
                self._pay(term, torch.full((len(fall_ids),), weight, device=self.device), fall_ids)
            if self.r32_task:
                hold_ids = (ended & hold & ~self.hold_paid).nonzero(as_tuple=False).flatten()
                if len(hold_ids):
                    self._pay("r32_final_hold", torch.full((len(hold_ids),), 1.5, device=self.device), hold_ids)
                    self.hold_paid[hold_ids] = True
                    self.hold_count[hold_ids] += 1
                coordination_ids = (ended & coordination_success).nonzero(as_tuple=False).flatten()
                if len(coordination_ids):
                    self._pay(
                        "r32_coordination",
                        torch.full((len(coordination_ids),), 2.0, device=self.device),
                        coordination_ids,
                    )
                    self.coordination_count[coordination_ids] += 1
            elif self.r34_task:
                hold_ids = (natural & hold & ~self.hold_paid).nonzero(as_tuple=False).flatten()
                if len(hold_ids):
                    self._pay("r34_final_hold", torch.ones(len(hold_ids), device=self.device), hold_ids)
                    self.hold_paid[hold_ids] = True
                    self.hold_count[hold_ids] += 1
            elif self.cfg.complete_task and not self.r33_task:
                hold_ids = (ended & hold & ~self.hold_paid).nonzero(as_tuple=False).flatten()
                if len(hold_ids):
                    self._pay("hold", torch.full((len(hold_ids),), self.cfg.hold_weight, device=self.device), hold_ids)
                    self.hold_paid[hold_ids] = True
                    self.hold_count[hold_ids] += 1

        # Accumulate before reset so the terminal step, including -10 and every
        # other payment on that step, remains in both PPO reward and episode logs.
        self.episode_reward_terms += self.reward_terms
        if len(ids):
            self._snapshot_end(ids, natural[ids], fall[ids], hold[ids], full_success[ids])
            extras["rally_resolved"] = ended.clone()
            extras["time_out"] = torch.zeros_like(ended)
            self._reset_idx(ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            obs = self.obs_buf = self.observation_manager.compute(update_history=True)
        else:
            extras["rally_resolved"] = ended
            extras["time_out"] = torch.zeros_like(ended)
        self.extras["log"].update(self._reward_log())
        self.extras["log"].update(self._command_log())
        return obs, extras

    def _snapshot_end(self, ids, natural, fall, hold, full_success):
        self.end_mask[ids] = True
        self.end_natural[ids] = natural
        self.end_fall[ids] = fall
        self.end_active[ids] = self.episode_active[ids]
        self.end_steps[ids] = self.rally_steps[ids]
        self.end_joint[ids] = self.raw_joint[ids] & ~fall
        self.end_target_swing[ids] = self.raw_joint[ids]
        self.end_strict_target_swing[ids] = self.strict_raw_joint[ids]
        self.end_hold[ids] = hold
        self.end_full_success[ids] = full_success
        self.end_completion_count[ids] = self.completion_count[ids]
        self.end_coordination_count[ids] = self.coordination_count[ids]
        self.end_hold_count[ids] = self.hold_count[ids]
        self.end_episode_reward_terms[ids] = self.episode_reward_terms[ids]
        self.end_episode_reward_total[ids] = self.episode_reward_terms[ids].sum(-1)
        self.end_hold_streak[ids] = self.hold_streak[ids]
        self.end_target_actual_normal_speed[ids] = self.target_actual_normal_speed[ids]
        self.end_target_command_normal_speed[ids] = self.target_command_normal_speed[ids]
        for name in ERROR_NAMES:
            self.end_errors[name][ids] = self.target_errors[name][ids]
        for name in HOLD_METRIC_NAMES:
            self.end_hold_metrics[name][ids] = self.hold_metrics[name][ids]
        robot = self.scene["robot_0"].data
        root_xy = robot.root_pos_w[ids, :2] - self.scene.env_origins[ids, :2]
        feet = robot.body_pos_w[ids][:, self.foot_body_ids] - self.scene.env_origins[ids, None]
        self.end_discovery_b_max[ids] = self.discovery_b_max[ids]
        self.end_discovery_max_valid_root_reduction[ids] = self.discovery_max_valid_root_reduction[ids]
        self.end_discovery_first_b01_step[ids] = self.discovery_first_b01_step[ids]
        self.end_discovery_first_b02_step[ids] = self.discovery_first_b02_step[ids]
        self.end_discovery_foot_midpoint_delta[ids] = feet[:, :, :2].mean(dim=1) - self.episode_foot_start_xy[ids]
        self.end_discovery_foot_delta[ids] = feet - self.episode_feet_start[ids]
        self.end_discovery_foot_max_z[ids] = self.discovery_foot_max_z[ids]
        root_delta = root_xy - self.episode_start_xy[ids]
        target_delta = self.episode_stand[ids] - self.episode_start_xy[ids]
        self.end_arrival[ids] = self.first_arrival_step[ids] > 0
        self.end_arrival_time_s[ids] = torch.where(
            self.first_arrival_step[ids] > 0,
            self.first_arrival_step[ids].float() * self.step_dt,
            torch.full_like(self.end_arrival_time_s[ids], float("nan")),
        )
        self.end_at_target[ids] = self.hold_metrics["position_error_m"][ids] <= self.cfg.hold_position_tolerance_m
        self.end_root_delta[ids] = root_delta
        self.end_root_displacement[ids] = root_delta.norm(dim=-1)
        self.end_signed_target_progress[ids] = (root_delta * target_delta).sum(-1) / target_delta.norm(
            dim=-1
        ).clamp_min(1e-6)
        self.end_min_stand_distance[ids] = self.min_stand_distance[ids]
        self.end_target_distance[ids] = self.movement_distance[ids]
        self.end_movement_direction[ids] = self.movement_direction[ids]
        self.end_swing_height_tier[ids] = self.swing_height_tier[ids]
        if not self.record_evaluation:
            return
        record = {
            "env_ids": ids.clone(),
            "active": self.episode_active[ids].clone(),
            "severe_fall": fall.clone(),
            "joint": self.end_joint[ids].clone(),
            "target_swing": self.end_target_swing[ids].clone(),
            "strict_target_swing": self.end_strict_target_swing[ids].clone(),
            "hold": hold.clone(),
            "full_success": full_success.clone(),
            "completion_count": self.completion_count[ids].clone(),
            "coordination_count": self.coordination_count[ids].clone(),
            "hold_count": self.hold_count[ids].clone(),
            "reward_total": self.end_episode_reward_total[ids].clone(),
            "hold_streak": self.hold_streak[ids].clone(),
            "arrival": self.end_arrival[ids].clone(),
            "arrival_time_s": self.end_arrival_time_s[ids].clone(),
            "at_target": self.end_at_target[ids].clone(),
            "root_delta_x_m": self.end_root_delta[ids, 0].clone(),
            "root_delta_y_m": self.end_root_delta[ids, 1].clone(),
            "root_displacement_m": self.end_root_displacement[ids].clone(),
            "signed_target_progress_m": self.end_signed_target_progress[ids].clone(),
            "b_max_m": self.end_discovery_b_max[ids].clone(),
            "max_valid_root_reduction_m": self.end_discovery_max_valid_root_reduction[ids].clone(),
            "first_b01_time_s": torch.where(
                self.end_discovery_first_b01_step[ids] > 0,
                self.end_discovery_first_b01_step[ids].float() * self.step_dt,
                torch.full((len(ids),), float("nan"), device=self.device),
            ),
            "first_b02_time_s": torch.where(
                self.end_discovery_first_b02_step[ids] > 0,
                self.end_discovery_first_b02_step[ids].float() * self.step_dt,
                torch.full((len(ids),), float("nan"), device=self.device),
            ),
            "foot_midpoint_delta_xy_m": self.end_discovery_foot_midpoint_delta[ids].clone(),
            "left_foot_delta_xyz_m": self.end_discovery_foot_delta[ids, 0].clone(),
            "right_foot_delta_xyz_m": self.end_discovery_foot_delta[ids, 1].clone(),
            "left_foot_max_z_m": self.end_discovery_foot_max_z[ids, 0].clone(),
            "right_foot_max_z_m": self.end_discovery_foot_max_z[ids, 1].clone(),
            "min_stand_distance_m": self.end_min_stand_distance[ids].clone(),
            "target_distance_m": self.end_target_distance[ids].clone(),
            "movement_direction": self.end_movement_direction[ids].clone(),
            "swing_height_tier": self.end_swing_height_tier[ids].clone(),
            "start_root_xy": self.episode_start_xy[ids].clone(),
            "steps": self.rally_steps[ids].clone(),
            "target_time_s": self.episode_target_time[ids].clone(),
            "normal_speed": self.episode_speed[ids].clone(),
            "target_actual_normal_speed_mps": self.target_actual_normal_speed[ids].clone(),
            "target_command_normal_speed_mps": self.target_command_normal_speed[ids].clone(),
            "swing_time_left_s": self.swing_time_history[ids].clone(),
            "swing_actual_normal_speed_mps": self.swing_actual_speed_history[ids].clone(),
            "swing_command_normal_speed_mps": self.swing_command_speed_history[ids].clone(),
            "target_center": self.episode_center[ids].clone(),
            "target_normal": self.episode_normal[ids].clone(),
            "stand_target": self.episode_stand[ids].clone(),
        }
        record.update({name: self.end_errors[name][ids].clone() for name in ERROR_NAMES})
        record.update({f"hold_final_{name}": self.end_hold_metrics[name][ids].clone() for name in HOLD_METRIC_NAMES})
        if self.r32_task:
            record.update(
                {
                    f"reward_{name}": self.end_episode_reward_terms[ids, REWARD_TERMS.index(name)].clone()
                    for name in R32_REWARD_TERMS
                }
            )
        if self.r33_task:
            record.update(
                {
                    f"reward_{name}": self.end_episode_reward_terms[ids, REWARD_TERMS.index(name)].clone()
                    for name in R33_REWARD_TERMS
                }
            )
        if self.r34_task:
            record.update(
                {
                    f"reward_{name}": self.end_episode_reward_terms[ids, REWARD_TERMS.index(name)].clone()
                    for name in R34_REWARD_TERMS
                }
            )
        if self.r33_task:
            if self.discovery_trajectory is not None:
                record.update(
                    {f"discovery_{name}": value[ids].clone() for name, value in self.discovery_trajectory.items()}
                )
        self.eval_episodes.append(record)

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(ids)
        self.rally_steps[ids] = 0
        self.completion_paid[ids] = False
        self.completion_count[ids] = 0
        self.coordination_count[ids] = 0
        self.episode_reward_terms[ids] = 0
        self.hold_paid[ids] = False
        self.hold_count[ids] = 0
        self.hold_streak[ids] = 0
        self.raw_joint[ids] = False
        self.strict_raw_joint[ids] = False
        self.fall_count[ids] = 0
        self.discovery_b_max[ids] = 0
        self.discovery_max_valid_root_reduction[ids] = 0
        self.discovery_first_b01_step[ids] = -1
        self.discovery_first_b02_step[ids] = -1
        self.discovery_foot_midpoint_progress[ids] = 0
        self.discovery_foot_max_z[ids] = 0
        for value in self.r34_metrics.values():
            value[ids] = 0
        if self.discovery_trajectory is not None:
            for value in self.discovery_trajectory.values():
                value[ids] = float("nan")
        self.episode_index[ids] += 1
        for name in ERROR_NAMES:
            self.target_errors[name][ids] = float("nan")
        self.target_actual_normal_speed[ids] = float("nan")
        self.target_command_normal_speed[ids] = float("nan")
        self.swing_time_history[ids] = float("nan")
        self.swing_actual_speed_history[ids] = float("nan")
        self.swing_command_speed_history[ids] = float("nan")
        # Park the ball on the far side, stationary and without gravity. Robot
        # contacts cannot reach it; all rally rules are disabled above.
        state = torch.zeros((len(ids), 13), device=self.device)
        state[:, :3] = torch.tensor((5.0, 0.0, 3.0), device=self.device) + self.scene.env_origins[ids]
        state[:, 3] = 1.0
        self._shuttle.write_root_state_to_sim(state, env_ids=ids)
        self.prev_shuttle_pos_w[ids] = state[:, :3]
        self.curr_shuttle_pos_w[ids] = state[:, :3]
        self.next_hitter[ids] = 1
        self.last_hitter[ids] = 1
        self.shuttle_landed[ids] = False
        if self.fixed_samples is not None:
            self._apply_fixed_robot_state(ids)
        robot = self.scene["robot_0"].data
        root_xy = robot.root_pos_w[ids, :2] - self.scene.env_origins[ids, :2]
        self.previous_stand_distance[ids] = (root_xy - self.episode_stand[ids]).norm(dim=-1)
        self.min_stand_distance[ids] = self.previous_stand_distance[ids]
        self.first_arrival_step[ids] = -1

    def _serve_template(self):
        if self._serve_plan is not None:
            return self._serve_plan
        position = torch.tensor(
            self.cfg.events.reset_shuttle_pose.params["canonical_position"], device=self.device
        ).unsqueeze(0)
        velocity = torch.zeros_like(position)
        robot_xy = torch.tensor(command_player_cfg._SPAWN, device=self.device).unsqueeze(0)
        ok, strike, _, incoming, dv, slack, reason = command_player_cfg.plan_return(
            position,
            velocity,
            robot_xy,
            float(self.cfg.shuttle_drag_k) / float(self.cfg.shuttle_mass),
            float(self.cfg.gravity_z),
            True,
        )
        normal, speed = command_player_cfg.command_vector(dv, incoming, "racket")
        if not bool(ok[0]) or not (1.0 <= float(speed[0, 0]) <= 4.0):
            raise RuntimeError(
                f"Default serve has no executable plan: reason={int(reason[0])}, w={float(speed[0, 0]):.4f}"
            )
        self._serve_plan = {
            "strike": strike[0].clone(),
            "center": (strike - 0.03 * normal)[0].clone(),
            "normal": normal[0].clone(),
            "speed": speed[0, 0].clone(),
            "stand": command_player_cfg._stand_for(strike)[0].clone(),
            "slack": slack[0].clone(),
        }
        return self._serve_plan

    @staticmethod
    def _perturb_normal(normal, max_angle):
        n = normal.shape[0]
        random = torch.randn_like(normal)
        axis = torch.nn.functional.normalize(torch.cross(normal, random, dim=-1), dim=-1)
        angle = (2 * torch.rand(n, device=normal.device) - 1) * max_angle
        return torch.nn.functional.normalize(
            normal * angle.cos()[:, None] + torch.cross(axis, normal, dim=-1) * angle.sin()[:, None], dim=-1
        )

    def _movement_commands(self, ids, root):
        """Four court-frame directions; move-only/swing/stand = 50/40/10 in the mixed stage."""
        n, device = len(ids), self.device
        draw = torch.rand(n, device=device)
        if self.r33_task:
            moving = torch.ones(n, dtype=torch.bool, device=device)
            active = torch.zeros(n, dtype=torch.bool, device=device)
        elif self.cfg.stage == "a_move":
            moving = draw < 0.9
            active = torch.zeros(n, dtype=torch.bool, device=device)
        else:
            moving = draw < 0.9
            active = (draw >= 0.5) & moving
        direction = torch.randint(0, 4, (n,), device=device)
        low, high = self.cfg.movement_distance_m
        distance = low + (high - low) * torch.rand(n, device=device)
        tier = torch.randint(0, len(self.cfg.movement_height_tiers_m), (n,), device=device)
        if self.command_design is not None:
            if "moving" in self.command_design:
                moving = self.command_design["moving"][ids]
                active = active & moving
            active = self.command_design["active"][ids] & moving
            if "direction" in self.command_design:
                direction = self.command_design["direction"][ids]
            if "distance" in self.command_design:
                distance = self.command_design["distance"][ids]
            if "height_tier" in self.command_design:
                tier = self.command_design["height_tier"][ids]
        direction = torch.where(moving, direction, torch.full_like(direction, -1))
        distance = distance * moving
        tier = torch.where(active, tier, torch.full_like(tier, -1))
        vectors = torch.tensor(DIRECTION_VECTORS, device=device)
        stand = root[:, :2] + vectors[direction.clamp_min(0)] * distance[:, None]
        if self.r32_task or self.r33_task:
            # Rejection sampling preserves the requested direction and 0.4--0.8 m
            # distributions. Invalid targets are never clipped to the boundary.
            lower = torch.tensor(
                (-self.cfg.court.half_length + 0.3, -self.cfg.court.singles_half_width + 0.3),
                device=device,
            )
            upper = torch.tensor((self.cfg.court.net_x - 0.3, self.cfg.court.singles_half_width - 0.3), device=device)
            for _ in range(10000):
                valid = ((stand >= lower) & (stand <= upper)).all(dim=-1) | ~moving
                invalid = (~valid).nonzero(as_tuple=False).flatten()
                if not len(invalid):
                    break
                direction[invalid] = torch.randint(0, 4, (len(invalid),), device=device)
                low, high = self.cfg.movement_distance_m
                distance[invalid] = low + (high - low) * torch.rand(len(invalid), device=device)
                stand[invalid] = root[invalid, :2] + vectors[direction[invalid]] * distance[invalid, None]
            else:
                raise RuntimeError("Could not rejection-sample in-court movement targets")
        template = self._serve_template()
        normal = template["normal"][None].expand(n, -1).clone()
        center = torch.zeros((n, 3), device=device)
        offset = torch.tensor(self.cfg.movement_racket_offset_xy, device=device)
        heights = torch.tensor(self.cfg.movement_height_tiers_m, device=device)
        center[:, :2] = stand + offset
        center[:, 2] = heights[tier.clamp_min(0)]
        center = torch.where(active[:, None], center, torch.zeros_like(center))
        low, high = self.cfg.movement_swing_speed
        speed = low + (high - low) * torch.rand(n, device=device)
        if self.r32_task:
            target_step = torch.randint(125, 151, (n,), device=device)
            target_time = target_step.float() * self.step_dt
        else:
            low, high = self.cfg.movement_target_time_s
            target_time = low + (high - low) * torch.rand(n, device=device)
        if self.command_design is not None:
            if "speed" in self.command_design:
                speed = self.command_design["speed"][ids]
            if "target_step" in self.command_design:
                target_time = self.command_design["target_step"][ids].float() * self.step_dt
        speed = speed * active
        target_time = target_time * active
        episode_end = torch.randint(
            self.cfg.aux_episode_steps[0], self.cfg.aux_episode_steps[1] + 1, (n,), device=device
        )
        return {
            "active": active,
            "target_center": center,
            "target_normal": normal,
            "normal_speed": speed,
            "stand_target": stand,
            "target_time_s": target_time,
            "episode_end": episode_end,
            "start_root_xy": root[:, :2].clone(),
            "movement_direction": direction,
            "movement_distance": distance,
            "swing_height_tier": tier,
        }

    def _random_commands(self, ids):
        n = len(ids)
        device = self.device
        stage = self.cfg.stage
        robot = self.scene["robot_0"].data
        root = robot.root_pos_w[ids] - self.scene.env_origins[ids]
        if self.movement_task:
            return self._movement_commands(ids, root)
        sweet = robot.body_pos_w[ids, self.sweet_id] - self.scene.env_origins[ids]
        axis = torch.tensor((1.0, 0.0, 0.0), device=device).expand(n, -1)
        default_normal = quat_apply(robot.body_quat_w[ids, self.sweet_id], axis)
        if stage == "a2":
            draw = torch.rand(n, device=device)
            stand_only = draw >= 0.9
            serve = draw < 0.8
        else:
            stand_only = torch.rand(n, device=device) < 0.2
            if stage == "a1":
                # Synchronize with actual PPO updates, not per-process episode
                # counts: full resume must not restart the 50-update mixture.
                probability = 0.5 if self.curriculum_iteration < 50 else 1.0
                serve = ~stand_only & (torch.rand(n, device=device) < probability)
            else:
                serve = torch.zeros(n, dtype=torch.bool, device=device)
        if self.command_design is not None:
            active = self.command_design["active"][ids]
            stand_only = ~active
            serve = active & self.command_design["serve"][ids]
        active = ~stand_only
        jitter = self.cfg.aux_simple_position_jitter_m
        simple_center = sweet + (2 * torch.rand((n, 3), device=device) - 1) * jitter
        simple_normal = self._perturb_normal(default_normal, math.radians(self.cfg.aux_angle_jitter_deg))
        low, high = self.cfg.aux_simple_speed
        simple_speed = low + (high - low) * torch.rand(n, device=device)
        center, normal, speed = simple_center, simple_normal, simple_speed
        stand = root[:, :2].clone()
        if bool(serve.any()):
            template = self._serve_template()
            rows = serve.nonzero(as_tuple=False).flatten()
            center[rows] = template["center"] + (2 * torch.rand((len(rows), 3), device=device) - 1) * jitter
            normal[rows] = self._perturb_normal(
                template["normal"][None].expand(len(rows), -1), math.radians(self.cfg.aux_angle_jitter_deg)
            )
            speed[rows] = template["speed"]
            stand[rows] = command_player_cfg._stand_for(center[rows] + 0.03 * normal[rows])
        low, high = self.cfg.aux_target_time_s
        target_time = low + (high - low) * torch.rand(n, device=device)
        episode_end = torch.randint(
            self.cfg.aux_episode_steps[0], self.cfg.aux_episode_steps[1] + 1, (n,), device=device
        )
        return {
            "active": active,
            "target_center": center,
            "target_normal": torch.nn.functional.normalize(normal, dim=-1),
            "normal_speed": speed,
            "stand_target": stand,
            "target_time_s": target_time,
            "episode_end": episode_end,
            "start_root_xy": root[:, :2].clone(),
            "movement_direction": torch.full((n,), -1, dtype=torch.long, device=device),
            "movement_distance": torch.zeros(n, device=device),
            "swing_height_tier": torch.full((n,), -1, dtype=torch.long, device=device),
        }

    def _update_sampled_commands(self, command):
        ids = (~command.attempted).nonzero(as_tuple=False).flatten()
        if len(ids):
            if self.fixed_samples is None:
                sample = self._random_commands(ids)
            else:
                command_keys = (
                    "active",
                    "target_center",
                    "target_normal",
                    "normal_speed",
                    "stand_target",
                    "target_time_s",
                    "episode_end",
                )
                diagnostic_keys = ("start_root_xy",) + MOVEMENT_SAMPLE_KEYS[1:]
                sample = {
                    name: self.fixed_samples[name][ids]
                    for name in command_keys + diagnostic_keys
                    if name in self.fixed_samples
                }
            active = sample["active"]
            center, normal = sample["target_center"], sample["target_normal"]
            robot = self.scene["robot_0"].data
            root_xy = robot.root_pos_w[ids, :2] - self.scene.env_origins[ids, :2]
            if self.r33_task:
                feet = robot.body_pos_w[ids][:, self.foot_body_ids] - self.scene.env_origins[ids, None]
                self.episode_feet_start[ids] = feet
                self.episode_foot_start_xy[ids] = feet[:, :, :2].mean(dim=1)
            self.episode_start_xy[ids] = sample.get("start_root_xy", root_xy)
            self.movement_direction[ids] = sample.get(
                "movement_direction", torch.full((len(ids),), -1, dtype=torch.long, device=self.device)
            )
            self.movement_distance[ids] = sample.get("movement_distance", torch.zeros(len(ids), device=self.device))
            self.swing_height_tier[ids] = sample.get(
                "swing_height_tier", torch.full((len(ids),), -1, dtype=torch.long, device=self.device)
            )
            self.episode_active[ids] = active
            self.episode_center[ids] = center
            self.episode_normal[ids] = normal
            self.episode_speed[ids] = sample["normal_speed"]
            self.episode_stand[ids] = sample["stand_target"]
            self.episode_target_time[ids] = sample["target_time_s"]
            self.episode_end[ids] = sample["episode_end"]
            command.stand[ids] = sample["stand_target"]
            command.strike[ids] = torch.where(active[:, None], center + 0.03 * normal, torch.zeros_like(center))
            command.direction[ids] = torch.where(active[:, None], normal, torch.zeros_like(normal))
            command.delta_v[ids] = command.direction[ids]
            command.incoming[ids] = 0
            command.magnitude[ids] = sample["normal_speed"][:, None] * active[:, None]
            command.deadline[ids] = sample["target_time_s"] * active
            command.active[ids] = active
            command.plan_made[ids] = active
            command.plan_reason[ids] = torch.where(
                active,
                torch.full_like(command.plan_reason[ids], PLAN_OK),
                torch.full_like(command.plan_reason[ids], PLAN_NONE),
            )
            command.attempted[ids] = True
            command.hit_done[ids] = False
        close = command.active & (command.clock > command.deadline + self.cfg.aux_close_delay_s)
        if bool(close.any()):
            command.active[close] = False
            command.strike[close] = 0
            command.direction[close] = 0
            command.delta_v[close] = 0
            command.magnitude[close] = 0
            command.deadline[close] = 0

    def _reward_log(self):
        terms = self.reward_terms.clone()
        log = {f"Reward/{name}": terms[:, i] for i, name in enumerate(REWARD_TERMS)}
        log["Reward/total"] = self.reward_buf.clone()
        log["Reward/residual_abs"] = (self.reward_buf - terms.sum(-1)).abs()
        return log

    def _command_log(self):
        mask = self.end_mask
        active = mask & self.end_active
        stand = mask & ~self.end_active
        if self.movement_task:
            stand = stand & (self.end_target_distance == 0)
        log = {
            "CommandTask/completion": (self.end_completion_count[active] > 0).float(),
            "CommandTask/joint": self.end_joint[active].float(),
            "CommandTask/no_fall": (~self.end_fall[mask]).float(),
            "CommandTask/active": self.end_active[mask].float(),
            "CommandTask/stand_no_fall": (~self.end_fall[stand]).float(),
            "CommandTask/length_s": self.end_steps[mask].float() * self.step_dt,
        }
        for name in ERROR_NAMES:
            log[f"CommandTask/{name}"] = self.end_errors[name][active]
        if self.cfg.complete_task:
            log.update(
                {
                    "CommandTask/target_swing": self.end_target_swing[active].float(),
                    "CommandTask/hold": self.end_hold[mask].float(),
                    "CommandTask/active_hold": self.end_hold[active].float(),
                    "CommandTask/stand_hold": self.end_hold[stand].float(),
                    "CommandTask/active_no_fall": (~self.end_fall[active]).float(),
                    "CommandTask/full_success": self.end_full_success[active].float(),
                    "CommandTask/hold_streak": self.end_hold_streak[mask].float(),
                    "CommandTask/hold_count": self.end_hold_count[mask].float(),
                    "CommandTask/target_actual_normal_speed_mps": self.end_target_actual_normal_speed[active],
                    "CommandTask/target_command_normal_speed_mps": self.end_target_command_normal_speed[active],
                }
            )
            for name in HOLD_METRIC_NAMES:
                log[f"CommandTask/hold_final_{name}"] = self.end_hold_metrics[name][mask]
        if self.movement_task:
            moving = mask & (self.end_target_distance > 0)
            arrived = moving & self.end_arrival
            log.update(
                {
                    "Movement/arrival_5s": self.end_arrival[moving].float(),
                    "Movement/arrival_time_s": self.end_arrival_time_s[arrived],
                    "Movement/at_target_final": self.end_at_target[moving].float(),
                    "Movement/hold": self.end_hold[moving].float(),
                    "Movement/no_fall": (~self.end_fall[moving]).float(),
                    "Movement/full_success": self.end_full_success[mask].float(),
                    "Movement/root_displacement_m": self.end_root_displacement[moving],
                    "Movement/signed_target_progress_m": self.end_signed_target_progress[moving],
                    "Movement/min_stand_distance_m": self.end_min_stand_distance[moving],
                    "Movement/final_stand_distance_m": self.end_hold_metrics["position_error_m"][moving],
                    "Movement/distance_reduction_m": (
                        self.end_target_distance[moving] - self.end_hold_metrics["position_error_m"][moving]
                    ),
                }
            )
            for index, name in enumerate(DIRECTION_NAMES):
                selected = moving & (self.end_movement_direction == index)
                log[f"Movement/{name}_signed_target_progress_m"] = self.end_signed_target_progress[selected]
                log[f"Movement/{name}_distance_reduction_m"] = (
                    self.end_target_distance[selected] - self.end_hold_metrics["position_error_m"][selected]
                )
                log[f"Movement/{name}_arrival_5s"] = self.end_arrival[selected].float()
                log[f"Movement/{name}_hold"] = self.end_hold[selected].float()
                log[f"Movement/{name}_no_fall"] = (~self.end_fall[selected]).float()
            if self.cfg.stage == "a_move_swing":
                active = mask & self.end_active
                log["Movement/target_swing_without_stand"] = self.end_target_swing[active].float()
                log["Movement/strict_target_swing"] = self.end_strict_target_swing[active].float()
        if self.r33_task:
            moving = mask & (self.end_target_distance > 0)
            log.update(
                {
                    "Discovery/b_max_m": self.end_discovery_b_max[moving],
                    "Discovery/max_valid_root_reduction_m": self.end_discovery_max_valid_root_reduction[moving],
                    "Discovery/b01": (self.end_discovery_b_max[moving] >= 0.10).float(),
                    "Discovery/b02": (self.end_discovery_b_max[moving] >= 0.20).float(),
                    "Discovery/first_b01_time_s": self.end_discovery_first_b01_step[
                        moving & (self.end_discovery_first_b01_step > 0)
                    ].float()
                    * self.step_dt,
                    "Discovery/first_b02_time_s": self.end_discovery_first_b02_step[
                        moving & (self.end_discovery_first_b02_step > 0)
                    ].float()
                    * self.step_dt,
                    "Discovery/episode_length_s": self.end_steps[moving].float() * self.step_dt,
                }
            )
            for index, name in enumerate(DIRECTION_NAMES):
                selected = moving & (self.end_movement_direction == index)
                log[f"Discovery/{name}_b_max_m"] = self.end_discovery_b_max[selected]
                log[f"Discovery/{name}_max_valid_root_reduction_m"] = self.end_discovery_max_valid_root_reduction[
                    selected
                ]
                log[f"Discovery/{name}_b01"] = (self.end_discovery_b_max[selected] >= 0.10).float()
                log[f"Discovery/{name}_b02"] = (self.end_discovery_b_max[selected] >= 0.20).float()
                log[f"Discovery/{name}_episode_length_s"] = self.end_steps[selected].float() * self.step_dt
            log["EpisodeReward/discovery/total"] = self.end_episode_reward_total[moving]
            for term in R33_REWARD_TERMS:
                log[f"EpisodeReward/discovery/{term}"] = self.end_episode_reward_terms[moving, REWARD_TERMS.index(term)]
            if self.r34_task:
                for term in R34_REWARD_TERMS:
                    log[f"EpisodeReward/discovery/{term}"] = self.end_episode_reward_terms[
                        moving, REWARD_TERMS.index(term)
                    ]
                final_hold_paid = self.end_episode_reward_terms[:, REWARD_TERMS.index("r34_final_hold")] > 0
                groups = {"movement": moving}
                for index, name in enumerate(DIRECTION_NAMES):
                    groups[name] = moving & (self.end_movement_direction == index)
                # Exact event totals per update, not rates over the terminated subset.
                # LearnerRunner sums EpisodeCount/* over all 24 rollout steps.
                for group, selected in groups.items():
                    events = {
                        "ended": selected,
                        "natural": selected & self.end_natural,
                        "fall": selected & self.end_fall,
                        "final_hold_paid": selected & final_hold_paid,
                    }
                    for event, event_mask in events.items():
                        log[f"EpisodeCount/{group}_{event}"] = event_mask.sum().to(torch.float32).reshape(1)
        if self.r32_task:
            groups = {
                "move_swing": mask & self.end_active,
                "move_only": mask & ~self.end_active & (self.end_target_distance > 0),
                "stand": mask & ~self.end_active & (self.end_target_distance == 0),
            }
            for group, selected in groups.items():
                log[f"EpisodeReward/{group}/total"] = self.end_episode_reward_total[selected]
                for term in R32_REWARD_TERMS:
                    log[f"EpisodeReward/{group}/{term}"] = self.end_episode_reward_terms[
                        selected, REWARD_TERMS.index(term)
                    ]
        return log

    def _apply_fixed_robot_state(self, ids):
        for side in (0, 1):
            robot = self.scene[f"robot_{side}"]
            root = self.fixed_samples[f"robot_{side}_root"][ids].clone()
            root[:, :3] += self.scene.env_origins[ids]
            robot.write_root_state_to_sim(root, env_ids=ids)
            position = self.fixed_samples[f"robot_{side}_joint_pos"][ids]
            velocity = self.fixed_samples[f"robot_{side}_joint_vel"][ids]
            robot.write_joint_state_to_sim(position, velocity, env_ids=ids)
            robot.set_joint_position_target(position, env_ids=ids)
            robot.set_joint_velocity_target(torch.zeros_like(velocity), env_ids=ids)

    def set_eval_samples(self, samples):
        self.fixed_samples = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in samples.items()
        }
        self.record_evaluation = True
        self.eval_episodes.clear()

    def capture_eval_samples(self):
        sample = {
            "active": self.episode_active.clone(),
            "target_center": self.episode_center.clone(),
            "target_normal": self.episode_normal.clone(),
            "normal_speed": self.episode_speed.clone(),
            "stand_target": self.episode_stand.clone(),
            "target_time_s": self.episode_target_time.clone(),
            "episode_end": self.episode_end.clone(),
            "start_root_xy": self.episode_start_xy.clone(),
            "movement_direction": self.movement_direction.clone(),
            "movement_distance": self.movement_distance.clone(),
            "swing_height_tier": self.swing_height_tier.clone(),
        }
        for side in (0, 1):
            robot = self.scene[f"robot_{side}"]
            root = robot.data.root_state_w.clone()
            root[:, :3] -= self.scene.env_origins
            sample[f"robot_{side}_root"] = root
            sample[f"robot_{side}_joint_pos"] = robot.data.joint_pos.clone()
            sample[f"robot_{side}_joint_vel"] = robot.data.joint_vel.clone()
        return sample

    def pop_eval_episodes(self):
        result, self.eval_episodes = self.eval_episodes, []
        return result
