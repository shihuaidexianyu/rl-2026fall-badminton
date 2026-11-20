"""Single-robot T1 skill environment: footwork (Stage 1A) on the shared ball/racket core.

Implements TODO §1 (clock, frames, action contract), §2 (substep event latching and
reset lifecycle), §3 (203/222-dim observations) and the Stage 1A tasks.  The
policy-side half of the a_raw/a_sent separation lives in
:mod:`badmintonlab_game.skill.ppo`.

Everything is expressed in the canonical player-0 court half (robot on x < 0,
net at x = 0).  The actor never sees absolute court (x, y).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.utils.string as string_utils
import torch
import warp as wp
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz

from badmintonlab_game.assets.court import net_height_at_y
from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE
from badmintonlab_game.skill import feeder, racket_trajectory, receive_pool, s1b
from badmintonlab_game.skill import footwork as footwork_rules
from badmintonlab_game.skill import racket_state as racket_state_rules
from badmintonlab_game.skill import speed_curriculum as speed_rules
from badmintonlab_game.skill.ballistics import predict_flight
from badmintonlab_game.skill.contract import (
    SOLE_OFFSET,
    ActionContract,
    serve_height_fault,
    world_to_heading,
    wrap_to_pi,
    yaw_from_quat,
)
from badmintonlab_game.skill.kinematics import T1Kinematics, grounded_root_height
from badmintonlab_game.skill.obs_layout import (
    MODE_MOVE,
    MODE_STRIKE,
    ProprioHistory,
    command_fields,
    pack_actor,
    pack_critic,
    subcommand_masks,
)
from badmintonlab_game.skill.swing_reference import load_reference

from .skill_env_cfg import (
    TASK_CRUISE_STOP,
    TASK_NAMES,
    TASK_RECEIVE,
    TASK_S1B,
    TASK_SERVE,
    TASK_STATIC_RETURN,
    TASK_VEL,
    T1SkillEnvCfg,
)

LEG_WAIST_REGEX = (".*_Hip_.*", ".*_Knee_.*", ".*_Ankle_.*", "Waist")
ARM_REGEX = (".*_Shoulder_.*", ".*_Elbow_.*")
HEAD_REGEX = ("AAHead_yaw", "Head_pitch")
DELAY_GROUP_INDEX = {"legs": 0, "waist": 1, "arms": 2, "feet": 3}
FEET = ("left_foot_link", "right_foot_link")


def gauss(err_sq: torch.Tensor, sigma: float) -> torch.Tensor:
    """Bounded kernel exp(-e^2 / sigma^2).  Rewards add these; they never multiply them."""
    return torch.exp(-err_sq / (sigma * sigma))


class T1SkillEnv(DirectRLEnv):
    cfg: T1SkillEnvCfg

    def __init__(self, cfg: T1SkillEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    # ================================================================== scene
    def _setup_scene(self):
        self.robot: Articulation = self.scene["robot"]
        self.shuttle: RigidObject = self.scene["shuttle"]
        self.racket_contact: ContactSensor = self.scene["racket_contact"]
        self.feet_contact: ContactSensor = self.scene["feet_contact"]
        self.fall_contact: ContactSensor = self.scene["fall_contact"]
        self.support_contact: ContactSensor = self.scene["support_contact"]

    def _init_buffers(self):
        n, dev, robot = self.num_envs, self.device, self.robot
        self.joint_names = list(robot.joint_names)
        # identical resolution to isaaclab JointPositionAction(scale=T1_ACTION_SCALE)
        scale = torch.ones(len(self.joint_names), device=dev)
        ids, _, values = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, self.joint_names)
        scale[ids] = torch.tensor(values, device=dev)
        limits = robot.data.soft_joint_pos_limits[0]
        self.contract = ActionContract(robot.data.default_joint_pos[0].clone(), scale, limits[:, 0], limits[:, 1])
        self.leg_ids = self._joint_ids(LEG_WAIST_REGEX)
        self.arm_ids = self._joint_ids(ARM_REGEX)
        self.upper_ids = self._joint_ids(ARM_REGEX + HEAD_REGEX)
        self.rated_torque = self._rated_torque()
        self.spread = torch.tensor(s1b.reset_joint_spread(self.joint_names), device=dev)
        self.fk = T1Kinematics()

        self.foot_ids = robot.find_bodies(list(FEET), preserve_order=True)[0]
        self.feet_sensor_order = [self.feet_contact.body_names.index(name) for name in FEET]
        self.racket_support_index = self.support_contact.body_names.index("racket_link")
        self.racket_id = robot.find_bodies("racket_link")[0][0]
        self.sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
        self.robot_weight = float(robot.root_physx_view.get_masses()[0].sum()) * abs(self.cfg.gravity_z)
        self._unit = torch.eye(3, device=dev)

        # action contract state
        self.q_target = robot.data.default_joint_pos.clone()
        self.prev_q_target = self.q_target.clone()
        self.a_sent = torch.zeros((n, 23), device=dev)
        self.history = ProprioHistory(n, dev)

        # clock and task
        self.clock = torch.zeros(n, device=dev)
        self.task = torch.zeros(n, dtype=torch.long, device=dev)
        self.mode = torch.full((n,), MODE_MOVE, dtype=torch.long, device=dev)
        weights = list(self.cfg.task_weights) + [0.0] * (len(TASK_NAMES) - len(self.cfg.task_weights))
        self.task_weights = torch.tensor(weights, device=dev, dtype=torch.float)
        if (
            self.task_weights.numel() != len(TASK_NAMES)
            or self.task_weights.sum() <= 0
            or (self.task_weights < 0).any()
        ):
            raise ValueError(f"task_weights must have at most {len(TASK_NAMES)} non-negative entries")

        # velocity task / cruise
        self.vel_cmd_h = torch.zeros((n, 2), device=dev)
        self.yaw_rate_cmd = torch.zeros(n, device=dev)
        self.next_resample = torch.zeros(n, device=dev)
        self.cruise_vel_w = torch.zeros((n, 2), device=dev)
        self.cruise_end = torch.full((n,), math.inf, device=dev)
        self.cruising = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cruise_max_speed = torch.zeros(n, device=dev)

        # goto / S1b command machinery (names follow the original S1b evaluator)
        self.command_uid = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._uid_counter = torch.zeros(n, dtype=torch.long, device=dev)
        self.planned_commands = torch.zeros(n, dtype=torch.long, device=dev)
        self.issued_commands = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_command_time = torch.full((n,), math.inf, device=dev)
        self.window_end = torch.full((n,), math.inf, device=dev)
        self.stand_target = torch.zeros((n, 2), device=dev)
        self.target_yaw = torch.zeros(n, device=dev)
        self.terminal_vel_w = torch.zeros((n, 2), device=dev)
        self.deadline = torch.zeros(n, device=dev)
        self.command_issue = torch.zeros(n, device=dev)
        self.command_budget = torch.zeros(n, device=dev)
        self.initial_distance = torch.zeros(n, device=dev)
        self.recovery_command = torch.zeros(n, dtype=torch.bool, device=dev)
        self.command_scored = torch.ones(n, dtype=torch.bool, device=dev)
        self.deadline_scored = torch.ones(n, dtype=torch.bool, device=dev)
        self.deadline_ready = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stable_time = torch.zeros(n, device=dev)
        self.max_speed = torch.zeros(n, device=dev)
        self.qualify_speed = torch.zeros(n, device=dev)
        self.arrive_hold = torch.zeros(n, device=dev)
        self.arrive_paid = torch.ones(n, dtype=torch.bool, device=dev)
        self.arrived_event = torch.zeros(n, dtype=torch.bool, device=dev)
        # footwork racket-ground failure (skill.footwork): per command, its one-shot event, per episode
        self.command_racket_failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.racket_fail_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.episode_racket_fail = torch.zeros(n, dtype=torch.bool, device=dev)

        # ball / racket latch state (TODO §2)
        self.ball_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shot_id = torch.zeros(n, dtype=torch.long, device=dev)
        self.has_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_new = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_substep = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.pre_racket_center_w = torch.zeros((n, 3), device=dev)
        self.pre_racket_normal_w = torch.zeros((n, 3), device=dev)
        self.pre_u_contact_w = torch.zeros((n, 3), device=dev)
        self.pre_ball_vel_w = torch.zeros((n, 3), device=dev)
        self.contact_local_yz = torch.zeros((n, 2), device=dev)
        self.contact_z_w = torch.zeros(n, device=dev)
        self.high_serve_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_crossed_net = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_landed_in = torch.zeros(n, dtype=torch.bool, device=dev)
        self.landing_xy = torch.zeros((n, 2), device=dev)
        self.fall_substep = torch.full((n,), self.cfg.decimation, dtype=torch.long, device=dev)
        d1 = self.cfg.decimation + 1
        self._rec = {
            name: torch.zeros((d1, n, 3), device=dev)
            for name in ("center", "normal", "axis_y", "axis_z", "vel", "ang_vel", "ball_pos", "ball_vel")
        }
        self._g_vec = torch.tensor((0.0, 0.0, self.cfg.gravity_z), device=dev)

        # termination and diagnostics
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.non_foot_support = torch.zeros(n, dtype=torch.bool, device=dev)
        self.task_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.delay_steps = torch.zeros((n, len(DELAY_GROUP_INDEX)), device=dev)
        self.episode_sums: dict[str, torch.Tensor] = {}
        self.track_sum = torch.zeros(n, device=dev)
        self.track_count = torch.zeros(n, device=dev)
        # speed probe (skill.speed_curriculum): per-command frontier scoring, per-sector caps and windows
        self.probe_frontier = torch.zeros(n, dtype=torch.bool, device=dev)
        self.probe_sector = torch.zeros(n, dtype=torch.long, device=dev)
        self.probe_cmd_time = torch.zeros(n, device=dev)
        self.probe_err_sum = torch.zeros(n, device=dev)
        self.probe_err_count = torch.zeros(n, device=dev)
        self.probe_speed_sum = torch.zeros(n, device=dev)
        pcfg = self.cfg.speed_probe
        self.probe_caps = list(pcfg.start_caps)
        self.probe_win_err = [0.0, 0.0, 0.0]
        self.probe_win_fall = [0.0, 0.0, 0.0]
        self.probe_win_count = [0.0, 0.0, 0.0]
        self.probe_last = {}  # last closed window per sector: (mean_err, fall_rate, mean_speed)
        self.probe_win_speed = [0.0, 0.0, 0.0]

        # curriculum (global): velocity level 0..max_level, stop-distance progress 0..1
        cur = self.cfg.curriculum
        self.curriculum_level = cur.start_level if cur.enabled else cur.max_level
        self.stop_progress = self.cfg.cruise_stop.start_progress
        self.ema_track = 0.0
        self.ema_fall = 1.0
        self.ema_ready = 0.0
        self.level_episodes = 0
        # serve (Stage 1B)
        scfg = self.cfg.serve
        self.serve_ref = load_reference(scfg.reference_path)
        self.prior_upper_ids = self._joint_ids(ARM_REGEX + ("Waist",))
        self.prior_leg_ids = self._joint_ids((".*_Hip_.*", ".*_Knee_.*", ".*_Ankle_.*"))
        self.release_local = torch.tensor(scfg.release_local, device=dev)
        self.v_target = torch.tensor(scfg.v_target, device=dev)
        offset = torch.tensor(self.serve_ref.stance_offset_xy, device=dev, dtype=torch.float)
        self.serve_stance = self.release_local[:2] + offset
        self.planned_shots = {}
        if cfg_count := self.cfg.planned_shots_per_kind:
            from badmintonlab_game.skill.serve_receive import PoolSpec, planned_shots

            spec = PoolSpec(
                candidates=cfg_count, seed=self.cfg.seed, max_move_speed=self.cfg.planned_receive_max_move_speed
            )
            pools, counts = planned_shots(spec, self.release_local, self.serve_stance)
            print(f"[serve_receive] raw planning coverage {counts}", flush=True)
            if any(report["planned"] == 0 for report in counts.values()):
                raise ValueError(f"No feasible training shots for at least one task: {counts}")
            self.planned_shots = {TASK_SERVE: pools["serve"], TASK_RECEIVE: pools["receive"]}
            self.planned_row = torch.zeros(n, dtype=torch.long, device=dev)
            self.planned_approach_speed = torch.zeros(n, device=dev)
        scfg_static = self.cfg.static_return
        self.static_stance = (
            self.serve_stance.clone()
            if scfg_static.fixed_stance_xy is None
            else torch.tensor(scfg_static.fixed_stance_xy, device=dev)
        )
        self.serve_intercept = torch.cat((self.release_local[:2], torch.tensor([self.serve_ref.z_hit], device=dev)))
        # per-env strike command (serve: fixed values; receive: from the feeder)
        self.strike_point = self.serve_intercept.expand(n, 3).clone()
        self.strike_time = torch.full((n,), self.serve_ref.t_hit, device=dev)
        self.strike_vel = self.v_target.expand(n, 3).clone()
        # stationary return: known terminal racket state, independent of learned ball-contact timing
        self.target_racket_vel_w = torch.zeros((n, 3), device=dev)
        self.target_racket_pos_w = torch.zeros((n, 3), device=dev)
        self.target_racket_normal_w = torch.zeros((n, 3), device=dev)
        self.racket_state_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.racket_state_success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.racket_pos_error = torch.zeros(n, device=dev)
        self.racket_vel_error = torch.zeros(n, device=dev)
        self.racket_angle_error = torch.zeros(n, device=dev)
        self.racket_state_actual_vel = torch.zeros((n, 3), device=dev)
        # full trajectory: ready -> backswing -> constrained contact -> follow-through -> ready
        self.traj_start_pos_w = torch.zeros((n, 3), device=dev)
        self.traj_start_normal_w = torch.zeros((n, 3), device=dev)
        self.traj_swing_duration = torch.full((n,), 0.20, device=dev)
        self.traj_backswing_distance = torch.full((n,), 0.45, device=dev)
        self.traj_follow_duration = torch.full((n,), 0.20, device=dev)
        self.traj_follow_distance = torch.full((n,), 0.30, device=dev)
        self.racket_trajectory_cost = torch.zeros(n, device=dev)
        self.traj_pos_error_sum = torch.zeros(n, device=dev)
        self.traj_vel_error_sum = torch.zeros(n, device=dev)
        self.traj_angle_error_sum = torch.zeros(n, device=dev)
        self.traj_error_count = torch.zeros(n, device=dev)
        # receive (Stage 2): pending feed per env
        self.feed_time = torch.full((n,), math.inf, device=dev)
        self.feed_start = torch.zeros((n, 3), device=dev)
        self.feed_vel = torch.zeros((n, 3), device=dev)
        self.fed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.face_sign = float(self.serve_ref.impact.face_sign)
        self.spawn_xy = torch.zeros((n, 2), device=dev)
        self.contact_open = torch.zeros(n, dtype=torch.bool, device=dev)
        self.contact_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.contact_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.shot_paid = torch.zeros(n, device=dev)
        self.fault = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fault_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.net_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.land_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.landed_in_final = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sweet_hit = torch.zeros(n, dtype=torch.bool, device=dev)
        self.v_out = torch.zeros((n, 3), device=dev)

        # planner-commanded receive (joint footwork + swing); buffers exist for every task, the pool only if enabled
        self.rp = self.cfg.receive_planner
        self.rp_enabled = self.rp.enabled
        self.rp_row = torch.zeros(n, dtype=torch.long, device=dev)
        self.rp_speed = torch.zeros(n, device=dev)
        self.rp_stance_w = torch.zeros((n, 2), device=dev)
        self.rp_checked = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rp_arrived = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rp_limit = self.rp.start_limit
        self.rp_ema_arrived, self.rp_ema_fall, self.rp_episodes = 0.0, 1.0, 0
        self.rp_pool: dict[str, torch.Tensor] = {}
        if self.rp_enabled:
            self._load_receive_pool()

        self._obs_cache: dict | None = None
        self._step_log: dict = {}
        self.episode_records: list[dict] = []

    # ================================================================== helpers
    def _joint_ids(self, patterns: Sequence[str]) -> torch.Tensor:
        ids, _ = self.robot.find_joints(list(patterns))
        return torch.tensor(sorted(ids), device=self.device, dtype=torch.long)

    def _load_receive_pool(self):
        """Load (or plan once and cache) the pre-planned receive scenarios, sorted by required approach speed."""
        rp = self.rp
        q = {
            name: self.contract.default_q[i].detach().double().cpu().view(1) for i, name in enumerate(self.joint_names)
        }
        ready = self.fk.racket(q)
        self.rp_ready_sweet = ready["sweet"][0].float().to(self.device)
        self.rp_ready_normal = ready["normal"][0].float().to(self.device)
        spec = receive_pool.PoolSpec(
            enabled=True,
            candidates=rp.candidates,
            seed=rp.seed,
            eval_fraction=rp.eval_fraction,
            max_move_speed=rp.max_move_speed,
            move_lead_s=rp.move_lead_s,
            walking_prep_s=rp.walking_prep_s,
            ready=(*ready["sweet"][0].tolist(), *ready["normal"][0].tolist(), self.cfg.rewards.root_height_nominal),
            recovery_s=self.cfg.racket_trajectory.recovery_s,
        )
        data = receive_pool.load_or_build(spec, self.device, sort_key="required_move_speed")
        self.rp_pool = data[rp.split]
        top = float(self.rp_pool["required_move_speed"].max())
        print(
            f"[receive_planner] {rp.split} split: {len(self.rp_pool['hit_time'])} rows, speed up to {top:.2f} m/s",
            flush=True,
        )

    def _rated_torque(self) -> torch.Tensor:
        rated = torch.ones(len(self.joint_names), device=self.device)
        for actuator in self.robot.actuators.values():
            ids = actuator.joint_indices
            ids = list(range(len(self.joint_names))) if ids == slice(None) else ids
            rated[torch.as_tensor(ids, device=self.device)] = actuator.effort_limit[0]
        return rated

    def _root_local(self) -> torch.Tensor:
        return self.robot.data.root_pos_w - self.scene.env_origins

    def _feet_force(self) -> torch.Tensor:
        """Filtered foot-ground force magnitude per foot, (N, 2) in [left, right] order."""
        return self.feet_contact.data.force_matrix_w.norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]

    def _foot_support(self) -> torch.Tensor:
        return self._feet_force() > s1b.FOOT_FORCE_THRESHOLD

    def _racket_on_ground(self) -> torch.Tensor:
        force = self.support_contact.data.force_matrix_w[:, self.racket_support_index].norm(dim=-1).amax(dim=-1)
        return force > s1b.FOOT_FORCE_THRESHOLD

    def _yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)

    # ================================================================== step (TODO §2)
    def step(self, action: torch.Tensor):
        # 1. step-start decision: a_raw -> q_target, a_sent (PPO keeps a_raw; the robot gets q_target)
        q_target, a_sent = self.contract(action.to(self.device))
        self.prev_q_target.copy_(self.q_target)
        self.q_target.copy_(q_target)
        self.a_sent = a_sent
        self.robot.set_joint_position_target(q_target)

        # 2. twenty 1 ms substeps; actuator delay queues advance once per substep
        ball_on = bool(self.ball_active.any())
        self.contact_new.zero_()  # one-shot flag: valid only for the step that latched it
        # racket snapshots per substep are only needed when a shuttle can reach a racket this step
        racket_on = ball_on and self._ball_near_racket()
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for k in range(self.cfg.decimation):
            self._sim_step_counter += 1
            if ball_on:
                self._record_substep(k, racket_on)
                self._apply_shuttle_forces()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
        if ball_on:
            self._record_substep(self.cfg.decimation, racket_on)
            self._locate_fall_substep()
            self._latch_ball_events()

        # 3. step-end: events, task state, rewards
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.clock += self.step_dt
        self._detect_falls()
        self._update_task()
        self.reward_buf = self._compute_rewards()
        self.reset_terminated[:] = self.fallen
        self.reset_time_outs[:] = (
            (self.episode_length_buf >= self.max_episode_length - 1) | self.task_done
        ) & ~self.fallen
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        # 4. obs_{t+1}; keep it as terminal_obs before any reset touches the env
        obs = self._compute_obs()
        self.extras = {"task_id": self.task.clone()}  # of the transition just taken, before any reset re-draws it
        if self.reset_time_outs.any():
            self.extras["terminal_obs"] = {key: value.clone() for key, value in obs.items()}
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            self._reset_idx(reset_ids)
            obs = self._compute_obs()
        if self._step_log:
            # RSL-RL takes metric keys from the first logged dict, so only publish complete ones
            self.extras["log"] = self._step_log
            self._step_log = {}
        self._push_history()
        self._obs_cache = obs
        self.obs_buf = obs
        return obs, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    # ================================================================== shuttle and substep latching
    def _apply_shuttle_forces(self):
        vel = self.shuttle.data.root_lin_vel_w
        force = -self.cfg.shuttle_drag_k * vel.norm(dim=-1, keepdim=True) * vel + self.cfg.shuttle_mass * self._g_vec
        force = force * self.ball_active.unsqueeze(-1)
        force_b = quat_apply_inverse(self.shuttle.data.root_quat_w, force)
        # Same as RigidObject.set_external_force_and_torque, minus its per-call deprecation warning:
        # at 1 kHz that warning wrote ~20 lines per policy step and filled the 20 GB root disk.
        self.shuttle._permanent_wrench_composer.set_forces_and_torques(
            forces=wp.from_torch(force_b.unsqueeze(1).contiguous(), dtype=wp.vec3f),
            torques=wp.from_torch(torch.zeros_like(force_b).unsqueeze(1).contiguous(), dtype=wp.vec3f),
            body_ids=self.shuttle._ALL_BODY_INDICES_WP,
            env_ids=self.shuttle._ALL_INDICES_WP,
            is_global=False,
        )

    def _ball_near_racket(self) -> bool:
        """True if any active shuttle can reach its racket within one policy step (with margin)."""
        ball = self.shuttle.data.root_pos_w
        sweet = self.robot.data.body_link_pos_w[:, self.sweet_id]
        reach = 0.6 + (self.shuttle.data.root_lin_vel_w.norm(dim=-1) + 15.0) * self.step_dt
        return bool((self.ball_active & ((ball - sweet).norm(dim=-1) < reach)).any())

    def _record_substep(self, k: int, racket: bool):
        """Racket and ball state *before* physics substep ``k`` (index ``decimation`` = after the last)."""
        rec = self._rec
        rec["ball_pos"][k] = self.shuttle.data.root_pos_w
        rec["ball_vel"][k] = self.shuttle.data.root_lin_vel_w
        if not racket:
            return
        data = self.robot.data
        rot = matrix_from_quat(data.body_link_quat_w[:, self.racket_id])
        rec["center"][k] = data.body_link_pos_w[:, self.sweet_id]
        rec["normal"][k] = rot[:, :, 0]
        rec["axis_y"][k] = rot[:, :, 1]
        rec["axis_z"][k] = rot[:, :, 2]
        rec["vel"][k] = data.body_com_lin_vel_w[:, self.sweet_id]
        rec["ang_vel"][k] = data.body_com_ang_vel_w[:, self.racket_id]

    def _locate_fall_substep(self):
        """First substep with fall-body ground contact; later ball events of that env are ignored."""
        d = self.cfg.decimation
        force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(2, 3))  # (N, H)
        touching = force > self.cfg.termination.contact_force
        earliest_h = torch.where(touching, torch.arange(d, device=self.device).expand_as(touching), -1).amax(dim=1)
        self.fall_substep = torch.where(earliest_h >= 0, d - 1 - earliest_h, torch.full_like(earliest_h, d))

    def _latch_ball_events(self):
        """First racket-shuttle contact of a shot freezes the pre-contact snapshot (TODO §2.2)."""
        d = self.cfg.decimation
        arange_n = torch.arange(self.num_envs, device=self.device)
        force = self.racket_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(-1, -2))  # (N, H)
        touching = force > self.cfg.hit_contact_threshold  # history 0 = last substep
        h_idx = torch.arange(d, device=self.device).expand_as(touching)
        earliest_h = torch.where(touching, h_idx, -1).amax(dim=1)
        substep = (d - 1 - earliest_h).clamp(0, d - 1)
        new = touching.any(dim=1) & ~self.has_contact & self.ball_active & (substep < self.fall_substep)
        self.contact_new = new
        # separate racket contacts of one shot (official rule: no double hit)
        started = touching.any(dim=1) & ~self.contact_open & self.ball_active
        self.contact_count += started.long()
        self.contact_open = touching[:, 0]
        if new.any():
            ids = new.nonzero(as_tuple=False).squeeze(-1)
            k = substep[ids]
            pick = {name: buf[k, ids] for name, buf in self._rec.items()}
            centre, normal = pick["center"], pick["normal"]
            offset = pick["ball_pos"] - centre
            on_face = offset - (offset * normal).sum(-1, keepdim=True) * normal
            self.pre_racket_center_w[ids] = centre
            self.pre_racket_normal_w[ids] = normal
            self.pre_u_contact_w[ids] = pick["vel"] + torch.cross(pick["ang_vel"], on_face, dim=-1)
            self.pre_ball_vel_w[ids] = pick["ball_vel"]
            self.contact_local_yz[ids] = torch.stack(
                ((on_face * pick["axis_y"]).sum(-1), (on_face * pick["axis_z"]).sum(-1)), dim=-1
            )
            self.contact_z_w[ids] = pick["ball_pos"][:, 2] - self.scene.env_origins[ids, 2]
            self.contact_substep[ids] = k
            self.contact_step[ids] = self.episode_length_buf[ids] + 1
            self.has_contact[ids] = True
            # high-serve rule: serve only (official play: first stroke of the rally); never on a receive
            self.high_serve_fault[ids] = serve_height_fault(self.contact_z_w[ids], self.task[ids] == TASK_SERVE)

        # net crossing and first landing from the substep ball trajectory (latched per shot)
        court = self.cfg.court
        pos = self._rec["ball_pos"] - self.scene.env_origins.unsqueeze(0)
        old, nxt = pos[:-1], pos[1:]
        steps = torch.arange(d, device=self.device).unsqueeze(-1)
        valid = steps < self.fall_substep.unsqueeze(0)
        cross = valid & (old[..., 0] < court.net_x) & (nxt[..., 0] >= court.net_x)
        frac = ((court.net_x - old[..., 0]) / (nxt[..., 0] - old[..., 0]).clamp_min(1e-9)).clamp(0, 1)
        y_cross = old[..., 1] + frac * (nxt[..., 1] - old[..., 1])
        z_cross = old[..., 2] + frac * (nxt[..., 2] - old[..., 2])
        over = cross & (z_cross >= net_height_at_y(y_cross, court)) & (y_cross.abs() <= court.doubles_half_width)
        self.has_crossed_net |= over.any(dim=0) & self.has_contact & ~self.has_landed
        ground = valid & (nxt[..., 2] <= 0.03)
        first = ground.any(dim=0) & ~self.has_landed & self.ball_active
        if first.any():
            k = torch.where(ground, steps, d).amin(dim=0).clamp(max=d - 1)
            xy = nxt[k, arange_n, :2]
            self.landing_xy = torch.where(first.unsqueeze(-1), xy, self.landing_xy)
            inside = (
                (xy[:, 0] > court.net_x)
                & (xy[:, 0] <= court.half_length)
                & (xy[:, 1].abs() <= court.singles_half_width)
            )
            self.has_landed_in |= first & inside & self.has_crossed_net
            self.has_landed |= first

    def _park_ball(self, env_ids: torch.Tensor):
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = torch.tensor(self.cfg.shuttle_park_local, device=self.device) + self.scene.env_origins[env_ids]
        state[:, 3] = 1.0
        self.shuttle.write_root_state_to_sim(state, env_ids=env_ids)
        self.ball_active[env_ids] = False
        self.feed_time[env_ids] = math.inf
        self.fed[env_ids] = False
        self._clear_shot(env_ids)

    def _clear_shot(self, env_ids: torch.Tensor):
        """Start a new shot: increment ``shot_id`` and clear every latched event."""
        self.shot_id[env_ids] += 1
        for buf in (
            self.has_contact,
            self.contact_new,
            self.high_serve_fault,
            self.has_crossed_net,
            self.has_landed,
            self.has_landed_in,
        ):
            buf[env_ids] = False
        self.contact_substep[env_ids] = -1
        self.contact_step[env_ids] = -1
        self.contact_count[env_ids] = 0
        self.contact_open[env_ids] = False
        self.shot_paid[env_ids] = 0.0
        for buf in (self.fault, self.fault_paid, self.net_paid, self.land_paid, self.landed_in_final, self.sweet_hit):
            buf[env_ids] = False
        self.v_out[env_ids] = 0.0

    def launch_ball(self, env_ids: torch.Tensor, pos_local: torch.Tensor, vel_w: torch.Tensor):
        """Place the shuttle at ``pos_local`` with world velocity ``vel_w`` and enable its aerodynamics."""
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = pos_local + self.scene.env_origins[env_ids]
        state[:, 3] = 1.0
        state[:, 7:10] = vel_w
        self.shuttle.write_root_state_to_sim(state, env_ids=env_ids)
        self._clear_shot(env_ids)
        self.ball_active[env_ids] = True

    # ================================================================== falls
    def _detect_falls(self):
        cfg = self.cfg.termination
        root_z = self._root_local()[:, 2]
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fall_force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        support_force = self.support_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        self.fallen = (root_z < cfg.min_root_height) | (tilt > cfg.max_tilt_rad) | (fall_force > cfg.contact_force)
        self.non_foot_support = support_force > cfg.contact_force

    # ================================================================== tasks
    def _update_task(self):
        root = self._root_local()
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        eps = self.physics_dt * 0.1
        due = (self.task == TASK_VEL) & (self.clock >= self.next_resample - eps)
        if due.any():
            self._resample_velocity(due.nonzero(as_tuple=False).squeeze(-1))
        if self.cfg.speed_probe.enabled:
            self._probe_update()
        self.cruise_max_speed = torch.where(
            self.cruising, torch.maximum(self.cruise_max_speed, speed), self.cruise_max_speed
        )
        due = self.cruising & (self.clock >= self.cruise_end - eps)
        if due.any():
            self._issue_stop(due.nonzero(as_tuple=False).squeeze(-1))
        due = (self.task == TASK_RECEIVE) & ~self.fed & (self.clock >= self.feed_time - eps)
        if due.any():
            ids = due.nonzero(as_tuple=False).squeeze(-1)
            self.launch_ball(ids, self.feed_start[ids], self.feed_vel[ids])
            self.fed[ids] = True
        if self.rp_enabled:
            due = (self.task == TASK_RECEIVE) & ~self.rp_checked & (self.clock >= self.deadline - eps)
            arrived = (root[:, :2] - self.stand_target).norm(dim=-1) < self.rp.arrive_radius
            arrived &= speed < self.rp.arrive_speed
            self.rp_arrived |= due & arrived
            self.rp_checked |= due

        # original S1b ``update_task`` stability bookkeeping
        distance = (root[:, :2] - self.stand_target).norm(dim=-1)
        racket_down = self._racket_on_ground()
        stable = s1b.stable_now(
            distance,
            speed,
            self.robot.data.root_ang_vel_w.norm(dim=-1),
            self.robot.data.projected_gravity_b[:, 2],
            self._foot_support().any(dim=-1),
            racket_down,
        )
        # footwork racket-ground failure: tracked always (logs), applied to rewards when racket_fail_rule
        footwork = (self.task == TASK_VEL) | (self.task == TASK_CRUISE_STOP) | (self.task == TASK_S1B)
        self.racket_fail_event, self.command_racket_failed = footwork_rules.racket_failure(
            racket_down, footwork, self.fallen, self.command_racket_failed
        )
        self.episode_racket_fail |= self.racket_fail_event
        failed = self.command_racket_failed if self.cfg.rewards.racket_fail_rule else None
        zero = torch.zeros_like(self.stable_time)
        self.stable_time = torch.where(stable, self.stable_time + self.step_dt, zero)
        moving = ~self.command_scored
        before = self.clock <= self.deadline + eps
        self.ready_seen |= moving & before & (self.stable_time >= s1b.STABLE_HOLD - 1e-6)
        self.max_speed = torch.where(moving & before, torch.maximum(self.max_speed, speed), self.max_speed)

        # TODO 1A-2: one-shot +2 for holding at the goal 0.5 s, once qualified
        self.arrive_hold = torch.where(stable & moving, self.arrive_hold + self.step_dt, zero)
        self.arrived_event = footwork_rules.arrive_event(
            moving,
            self.arrive_paid,
            self.arrive_hold,
            self.cfg.rewards.arrive_hold_s,
            self.max_speed,
            self.qualify_speed,
            self.fallen,
            failed,
        )
        self.arrive_paid |= self.arrived_event

        due = moving & (self.clock >= self.deadline - eps) & ~self.deadline_scored
        self.deadline_ready[due] = self.stable_time[due] >= s1b.STABLE_HOLD - 1e-6
        self.deadline_scored |= due
        scored = moving & (self.clock >= self.deadline + s1b.SCORE_TAIL - eps)
        if scored.any():
            ids = scored.nonzero(as_tuple=False).squeeze(-1)
            self._score_commands(ids)
            self.command_scored[ids] = True
            ids = ids[self.task[ids] != TASK_RECEIVE]  # receive episodes end at their own window_end
            if len(ids):
                last = self.issued_commands[ids] >= self.planned_commands[ids]
                nxt = self.clock[ids] + s1b.hold_duration(len(ids), self.device)
                self.next_command_time[ids] = torch.where(last, torch.full_like(nxt, math.inf), nxt)
                self.window_end[ids] = torch.where(last, nxt, torch.full_like(nxt, math.inf))
        self._reveal_commands()
        self.task_done = self.clock >= self.window_end - eps

    def _resample_velocity(self, ids: torch.Tensor):
        cfg, n, dev = self.cfg.velocity, len(ids), self.device

        def uniform(bounds):
            return bounds[0] + torch.rand(n, device=dev) * (bounds[1] - bounds[0])

        if self.curriculum_level < self.cfg.curriculum.omni_level:
            vx, vy, wz = uniform(cfg.forward_l0), torch.zeros(n, device=dev), uniform(cfg.yaw_rate_l0)
        else:
            vx, vy, wz = uniform(cfg.forward), uniform(cfg.lateral), uniform(cfg.yaw_rate)
        moving = (torch.rand(n, device=dev) >= cfg.standing_fraction).float()
        resample = cfg.resample_s
        pcfg = self.cfg.speed_probe
        if pcfg.enabled:
            # close the previous command's frontier score before overwriting it
            self._probe_close(ids)
            caps = torch.tensor(self.probe_caps, device=dev)
            v, frontier, sector = speed_rules.sample_commands(n, caps, pcfg.frontier_fraction, pcfg.frontier_band, dev)
            vx, vy = v[:, 0], v[:, 1]
            wz = torch.where(frontier, torch.zeros_like(wz), wz)  # frontier commands are straight runs
            moving = torch.where(frontier, torch.ones_like(moving), moving)
            self.probe_frontier[ids] = frontier & (moving > 0)
            self.probe_sector[ids] = sector
            self.probe_cmd_time[ids] = self.clock[ids]
            resample = pcfg.resample_s
        self.vel_cmd_h[ids] = torch.stack((vx, vy), -1) * moving.unsqueeze(-1)
        self.yaw_rate_cmd[ids] = wz * moving
        self.next_resample[ids] = self.clock[ids] + uniform(resample)
        self.command_racket_failed[ids] = False  # each velocity command can fail (and be penalised) once

    # ------------------------------------------------------------------ speed probe
    def _probe_close(self, ids: torch.Tensor):
        """Add finished frontier commands of ``ids`` to their sector windows (scored commands only)."""
        scored = ids[self.probe_frontier[ids] & (self.probe_err_count[ids] > 0)]
        if len(scored):
            err = self.probe_err_sum[scored] / self.probe_err_count[scored]
            speed = self.probe_speed_sum[scored] / self.probe_err_count[scored]
            fell = self.fallen[scored].float()
            sector = self.probe_sector[scored]
            for s in range(3):
                m = sector == s
                if m.any():
                    self.probe_win_err[s] += float(err[m].sum())
                    self.probe_win_fall[s] += float(fell[m].sum())
                    self.probe_win_speed[s] += float(speed[m].sum())
                    self.probe_win_count[s] += float(m.sum())
        # a fall inside the settle window still counts as a frontier fall (never scored otherwise)
        early = ids[self.probe_frontier[ids] & (self.probe_err_count[ids] == 0) & self.fallen[ids]]
        if len(early):
            for s in range(3):
                k = float((self.probe_sector[early] == s).sum())
                self.probe_win_err[s] += k  # relative error 1.0: not tracked at all
                self.probe_win_fall[s] += k
                self.probe_win_count[s] += k
        self.probe_frontier[ids] = False
        self.probe_err_sum[ids] = 0.0
        self.probe_err_count[ids] = 0.0
        self.probe_speed_sum[ids] = 0.0
        pcfg = self.cfg.speed_probe
        counts = list(self.probe_win_count)
        speeds = [self.probe_win_speed[s] / max(counts[s], 1.0) for s in range(3)]
        closed = speed_rules.window_step(
            self.probe_caps,
            self.probe_win_err,
            self.probe_win_fall,
            self.probe_win_count,
            pcfg.max_caps,
            pcfg.step,
            pcfg.max_rel_err,
            pcfg.max_fall,
            pcfg.min_commands,
        )
        for s, err, fall, promoted in closed:
            self.probe_last[s] = (err, fall, speeds[s])
            self.probe_win_speed[s] = 0.0
            name = speed_rules.SECTORS[s]
            note = f" -> cap {self.probe_caps[s]:.2f}" if promoted else ""
            print(f"[speed_probe] {name}: window err={err:.3f} fall={fall:.3f} speed={speeds[s]:.2f}{note}", flush=True)

    def _probe_update(self):
        """Per step: redirect commands that would leave the safe box; accumulate frontier tracking error."""
        pcfg = self.cfg.speed_probe
        vel_task = self.task == TASK_VEL
        yaw = self._yaw()
        root = self._root_local()[:, :2]
        cos, sin = yaw.cos(), yaw.sin()
        c = self.vel_cmd_h
        vel_w = torch.stack((cos * c[:, 0] - sin * c[:, 1], sin * c[:, 0] + cos * c[:, 1]), -1)
        out = vel_task & speed_rules.outward(root, vel_w, pcfg.safe_box)
        if out.any():
            ids = out.nonzero(as_tuple=False).squeeze(-1)
            x_min, x_max, _ = pcfg.safe_box
            centre = torch.tensor((0.5 * (x_min + x_max), 0.0), device=self.device)
            to_centre_h = world_to_heading(centre - root[ids], yaw[ids])
            caps = torch.tensor(self.probe_caps, device=self.device)
            new_v, sector = speed_rules.redirect(self.vel_cmd_h[ids], to_centre_h, caps)
            # a redirected command is a new run: score the old leg, then restart the settle window
            was_frontier = self.probe_frontier[ids].clone()
            self._probe_close(ids)
            self.vel_cmd_h[ids] = new_v
            self.yaw_rate_cmd[ids] = 0.0
            self.probe_frontier[ids] = was_frontier
            self.probe_sector[ids] = sector
            self.probe_cmd_time[ids] = self.clock[ids]
        live = vel_task & self.probe_frontier & (self.clock - self.probe_cmd_time >= pcfg.settle_s - 1e-6)
        if live.any():
            v_h = world_to_heading(self.robot.data.root_lin_vel_w, yaw)[:, :2]
            cmd = self.vel_cmd_h
            rel = (v_h - cmd).norm(dim=-1) / cmd.norm(dim=-1).clamp_min(1e-6)
            along = (v_h * cmd).sum(-1) / cmd.norm(dim=-1).clamp_min(1e-6)
            m = live.float()
            self.probe_err_sum += rel.clamp(max=1.0) * m
            self.probe_speed_sum += along * m
            self.probe_err_count += m

    def _issue_stop(self, ids: torch.Tensor):
        """Phase 1A-2: stop target issued from the current moving state, no reset of anything."""
        cfg, n, dev = self.cfg.cruise_stop, len(ids), self.device
        root = self._root_local()[ids, :2]
        vel = self.robot.data.root_lin_vel_w[ids, :2]
        heading = torch.atan2(vel[:, 1], vel[:, 0])
        p = self.stop_progress
        spread = cfg.direction_spread_start + p * (math.pi - cfg.direction_spread_start)
        lo = cfg.stop_distance_start[0] + p * (cfg.stop_distance_full[0] - cfg.stop_distance_start[0])
        hi = cfg.stop_distance_start[1] + p * (cfg.stop_distance_full[1] - cfg.stop_distance_start[1])
        dist = lo + torch.rand(n, device=dev) * (hi - lo)
        angle = heading + (torch.rand(n, device=dev) * 2 - 1) * spread
        target = root + dist.unsqueeze(-1) * torch.stack((angle.cos(), angle.sin()), -1)
        lo_b = torch.tensor((s1b.BOUNDS[0], s1b.BOUNDS[2]), device=dev)
        hi_b = torch.tensor((s1b.BOUNDS[1], s1b.BOUNDS[3]), device=dev)
        target = torch.maximum(torch.minimum(target, hi_b), lo_b)
        self.cruising[ids] = False
        self._issue_command(ids, target, qualify=cfg.qualify_speed, slack=cfg.budget_slack_s)
        self.max_speed[ids] = self.cruise_max_speed[ids]

    def _reveal_commands(self):
        eps = self.physics_dt * 0.1
        due = (self.clock >= self.next_command_time - eps) & (self.issued_commands < self.planned_commands)
        if not due.any():
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        target, recovery = s1b.targets(self._root_local()[ids, :2], s1b.DISTANCE[1], lower=s1b.DISTANCE[0])
        self._issue_command(ids, target, qualify=0.0, slack=0.0)
        self.recovery_command[ids] = recovery

    def _issue_command(self, ids: torch.Tensor, target: torch.Tensor, qualify: float, slack: float):
        n, dev = len(ids), self.device
        distance = (target - self._root_local()[ids, :2]).norm(dim=-1)
        category = torch.multinomial(torch.tensor(s1b.BUDGET_CATEGORY_WEIGHTS, device=dev), n, True)
        budget = s1b.time_budget(distance, category, torch.rand(n, device=dev)) + slack
        self._uid_counter[ids] += 1
        self.command_uid[ids] = self._uid_counter[ids]
        self.issued_commands[ids] += 1
        self.stand_target[ids] = target
        self.target_yaw[ids] = self._yaw()[ids]  # keep the heading at issue; S1b judges no heading
        self.terminal_vel_w[ids] = 0.0
        self.initial_distance[ids] = distance
        self.command_budget[ids] = budget
        self.command_issue[ids] = self.clock[ids]
        self.deadline[ids] = self.clock[ids] + budget
        for buf in (
            self.command_scored,
            self.deadline_scored,
            self.deadline_ready,
            self.ready_seen,
            self.arrive_paid,
            self.command_racket_failed,
        ):
            buf[ids] = False
        for buf in (self.stable_time, self.arrive_hold, self.max_speed):
            buf[ids] = 0.0
        self.qualify_speed[ids] = qualify
        self.recovery_command[ids] = False
        self.next_command_time[ids] = math.inf
        self.window_end[ids] = math.inf

    def _score_commands(self, ids: torch.Tensor):
        """Training-time S1b-style statistics for scored goto commands."""
        log = self._step_log
        keep = ~self.recovery_command[ids]
        if self.rp_enabled:
            keep &= self.task[ids] != TASK_RECEIVE  # planned receives are reported under Receive/, not as S1b goto
        real = ids[keep]
        if len(real) == 0:
            return
        ready = self.ready_seen[real].float().mean()
        log["Task/goto/ready_rate"] = ready
        log["Task/goto/deadline_stable_rate"] = self.deadline_ready[real].float().mean()
        log["Task/goto/max_speed"] = self.max_speed[real].mean()
        log["Task/goto/racket_fail_rate"] = self.command_racket_failed[real].float().mean()
        cruise = self.task[real] == TASK_CRUISE_STOP
        if cruise.any():
            alpha = 1 - (1 - self.cfg.curriculum.ema) ** max(int(cruise.sum()) / 64, 1)
            self.ema_ready += alpha * (float(self.ready_seen[real][cruise].float().mean()) - self.ema_ready)
            cfg = self.cfg.cruise_stop
            if self.ema_ready >= cfg.progress_ready_rate and self.stop_progress < 1.0:
                self.stop_progress = min(1.0, self.stop_progress + cfg.progress_step)
                self.ema_ready = 0.0

    # ================================================================== observations (TODO §3)
    def _get_observations(self) -> dict:
        if self._obs_cache is None:
            self._obs_cache = self._compute_obs()
        return self._obs_cache

    def _command_parts(self, yaw: torch.Tensor, root: torch.Tensor) -> dict[str, torch.Tensor]:
        """17-dim command.  Velocity-style commands use a carrot at v*T and heading error w*T."""
        look = self.cfg.velocity.lookahead_s
        vel_task = self.task == TASK_VEL
        velocity_like = vel_task | self.cruising
        vel_h = torch.where(vel_task.unsqueeze(-1), self.vel_cmd_h, world_to_heading(self.cruise_vel_w, yaw))
        carrot_yaw = torch.where(vel_task, self.yaw_rate_cmd * look, torch.zeros_like(yaw))
        goto_pos = world_to_heading(self.stand_target - root[:, :2], yaw)
        goto_yaw = wrap_to_pi(self.target_yaw - yaw)
        time_left = torch.where(self.command_scored, torch.zeros_like(yaw), (self.deadline - self.clock).clamp_min(0))
        like = velocity_like.unsqueeze(-1)
        # receive exposes its stand target; serve and stationary return have no move sub-command
        has_stand = (self.task != TASK_SERVE) & (self.task != TASK_STATIC_RETURN)
        move_active, strike_active = subcommand_masks(self.mode, has_stand)
        out_dir = self.strike_vel / self.strike_vel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        static = self.task == TASK_STATIC_RETURN
        if self.rp_enabled:
            static = static | (self.task == TASK_RECEIVE)  # planner receive carries the racket velocity like a return
        static = static.unsqueeze(-1)
        target_dir = self.target_racket_vel_w / self.cfg.static_return.racket_speed_obs_scale
        out_dir = torch.where(static, target_dir, out_dir)
        return command_fields(
            target_pos_h=torch.where(like, vel_h * look, goto_pos),
            heading_err=torch.where(velocity_like, carrot_yaw, goto_yaw),
            vel_h=torch.where(like, vel_h, world_to_heading(self.terminal_vel_w, yaw)),
            time_left=torch.where(velocity_like, torch.full_like(time_left, look), time_left),
            intercept_h=world_to_heading(self.strike_point - root, yaw),
            out_dir_h=world_to_heading(out_dir, yaw),
            tau_hit=self.strike_time - self.clock,
            mode=self.mode,
            move_active=move_active,
            strike_active=strike_active,
        )

    def _compute_obs(self) -> dict:
        data = self.robot.data
        root = self._root_local()
        yaw = self._yaw()
        q_rel = data.joint_pos - self.contract.default_q
        lin_vel_h = world_to_heading(data.root_lin_vel_w, yaw)
        normal = quat_apply(data.body_link_quat_w[:, self.racket_id], self._unit[0].expand(self.num_envs, 3))
        ball_mask = self.ball_active.float().unsqueeze(-1)
        parts = {
            "root_height": root[:, 2:3],
            "gravity_b": data.projected_gravity_b,
            "lin_vel_h": lin_vel_h,
            "ang_vel_b": data.root_ang_vel_b,
            "q_rel": q_rel,
            "qd": data.joint_vel,
            "last_a_sent": self.a_sent,
            **self.history.fields(),
            "racket_pos_h": world_to_heading(data.body_link_pos_w[:, self.sweet_id] - data.root_pos_w, yaw),
            "racket_vel_h": world_to_heading(data.body_com_lin_vel_w[:, self.sweet_id] - data.root_lin_vel_w, yaw),
            "racket_normal_h": world_to_heading(normal, yaw),
            "ball_pos_h": world_to_heading(self.shuttle.data.root_pos_w - data.root_pos_w, yaw) * ball_mask,
            "ball_vel_h": world_to_heading(self.shuttle.data.root_lin_vel_w - data.root_lin_vel_w, yaw) * ball_mask,
            **self._command_parts(yaw, root),
        }
        actor = pack_actor(parts)
        feet_force = self._feet_force()
        extra = {
            "true_lin_vel_h": lin_vel_h,
            "foot_contact": (feet_force > s1b.FOOT_FORCE_THRESHOLD).float(),
            "foot_force": feet_force / self.robot_weight,
            "racket_ang_vel_h": world_to_heading(data.body_com_ang_vel_w[:, self.racket_id], yaw),
            "landing_pred_h": world_to_heading(self._landing_estimate() - root, yaw) * ball_mask,
            "env_params": torch.cat(
                (self.delay_steps * self.physics_dt / 0.04, torch.ones((self.num_envs, 2), device=self.device)), dim=-1
            ),
        }
        return {"policy": actor, "critic": pack_critic(actor, extra)}

    def _landing_estimate(self) -> torch.Tensor:
        """Privileged drag-model landing point of the shuttle (critic only), court-local."""
        if not bool(self.ball_active.any()):
            return torch.zeros((self.num_envs, 3), device=self.device)
        pos = self.shuttle.data.root_pos_w - self.scene.env_origins
        return predict_flight(pos, self.shuttle.data.root_lin_vel_w, dt=0.1, horizon=2.5, sync=False)["land"]

    def _push_history(self):
        """Store the current (q - q_default, a_sent) frame of the observation just returned."""
        self.history.push(self.robot.data.joint_pos - self.contract.default_q, self.a_sent)

    # ================================================================== rewards (TODO §4 Stage 1A, §5)
    def _compute_rewards(self) -> torch.Tensor:
        cfg, data, dt = self.cfg.rewards, self.robot.data, self.step_dt
        root = self._root_local()
        yaw = self._yaw()
        v_h = world_to_heading(data.root_lin_vel_w, yaw)[:, :2]
        w_z = data.root_ang_vel_b[:, 2]
        vel_task = self.task == TASK_VEL
        velocity_like = vel_task | self.cruising

        # reference motion: commanded velocity, or a capped P-guide toward the stand target
        e_p = world_to_heading(self.stand_target - root[:, :2], yaw)
        dist = e_p.norm(dim=-1)
        guide_cap = cfg.guide_max_speed
        if self.planned_shots:
            guide_cap = self.planned_approach_speed.clamp_min(guide_cap)
        guide_speed = guide_cap * (dist / cfg.guide_distance).clamp(max=1.0)
        if self.rp_enabled:
            # planner receive: the speed the reward asks for is backed out of the time constraint (the command
            # carries a target and the time left, no body velocity), not read from a plan or capped by a constant
            if self.cfg.speed_probe.enabled:
                # the policy's demonstrated ceiling along this direction (forward / lateral / backward ellipse)
                cap = speed_rules.cap_along(e_p, torch.tensor(self.probe_caps, device=self.device))
            else:
                cap = self.rp.speed_cap
            ref_speed = footwork_rules.time_constrained_speed(
                dist, self.deadline - self.clock - self.rp.arrive_margin_s, self.rp.brake_s, cap
            )
            guide_speed = torch.where(self.task == TASK_RECEIVE, ref_speed, guide_speed)
        guide = e_p / dist.clamp_min(1e-6).unsqueeze(-1) * guide_speed.unsqueeze(-1)
        cruise_h = world_to_heading(self.cruise_vel_w, yaw)
        v_ref = torch.where(
            vel_task.unsqueeze(-1), self.vel_cmd_h, torch.where(self.cruising.unsqueeze(-1), cruise_h, guide)
        )
        heading_err = wrap_to_pi(self.target_yaw - yaw)
        w_ref = torch.where(vel_task, self.yaw_rate_cmd, torch.where(self.cruising, 0.0, heading_err / 0.5)).clamp(
            -1.2, 1.2
        )

        serve = self.task == TASK_SERVE
        receive = self.task == TASK_RECEIVE
        static_return = self.task == TASK_STATIC_RETURN
        foot = (~serve & ~static_return).float()
        balance, upright_scale = self._serve_balance_scales(serve, static_return)
        terms: dict[str, torch.Tensor] = {}
        track = gauss((v_h - v_ref).square().sum(-1), cfg.lin_vel_sigma)
        terms["lin_vel_track"] = cfg.lin_vel_track * foot * track
        terms["yaw_rate_track"] = cfg.yaw_rate_track * foot * gauss((w_z - w_ref).square(), cfg.yaw_rate_sigma)
        vel_err = (v_h - v_ref).square().sum(-1)
        terms["lin_vel_track_wide"] = cfg.lin_vel_track_wide * foot * gauss(vel_err, cfg.lin_vel_wide_sigma)
        terms["yaw_rate_track_wide"] = (
            cfg.yaw_rate_track_wide * foot * gauss((w_z - w_ref).square(), cfg.yaw_rate_wide_sigma)
        )
        terms["gravity_xy"] = (
            cfg.gravity_xy * balance * upright_scale * data.projected_gravity_b[:, :2].square().sum(-1)
        )
        terms["root_height"] = cfg.root_height * upright_scale * (root[:, 2] - cfg.root_height_nominal).square()

        # gait shaping, active only while motion is commanded (zero when standing still)
        # goto: no stepping reward once inside the stop radius (TODO: zero-speed command -> gait terms off;
        # the P-guide only falls below gait_cmd_speed within 5 cm, which rewarded stepping in place)
        at_goal = ~velocity_like & (dist < cfg.stop_radius)
        moving_cmd = (v_ref.norm(dim=-1) > cfg.gait_cmd_speed) | (w_ref.abs() > cfg.gait_cmd_yaw)
        gait = (moving_cmd & ~at_goal).float() * foot
        # one event per touchdown, scored by that foot's air time (TODO target 0.25-0.35 s):
        # < 0.05 s is jitter (0), ramps to 1 at 0.25 s, flat to 0.35 s, then decays
        touchdown = self.feet_contact.compute_first_contact(self.step_dt)[:, self.feet_sensor_order]
        air = self.feet_contact.data.last_air_time[:, self.feet_sensor_order]
        low_t, high_t = cfg.air_time_target
        score = (air / low_t).clamp(0, 1) - ((air - high_t) / high_t).clamp(0, 1)
        score = torch.where(air > cfg.air_time_min, score, torch.zeros_like(score))
        air_event = gait * (touchdown.float() * score).sum(-1)
        support = self._foot_support()
        foot_pos = data.body_link_pos_w[:, self.foot_ids]
        foot_vel = data.body_com_lin_vel_w[:, self.foot_ids]
        sole_h = foot_pos[..., 2] - self.scene.env_origins[:, 2:3] - SOLE_OFFSET
        swing = (~support) & (foot_vel[..., :2].norm(dim=-1) > 0.15)
        low, high = cfg.clearance_band
        band = (
            gauss((low - sole_h).clamp_min(0).square(), 0.03) + gauss((sole_h - high).clamp_min(0).square(), 0.05) - 1
        )
        drag = ((1.0 - band) * swing).sum(-1) / swing.sum(-1).clamp_min(1)
        terms["foot_clearance"] = cfg.foot_clearance * gait * drag
        terms["both_feet_air"] = cfg.both_feet_air * gait * (~support.any(-1)).float()
        arm_err = (data.joint_pos[:, self.arm_ids] - self.contract.default_q[self.arm_ids]).square().mean(-1)
        arm_scale = foot
        if self.rp_enabled:
            arm_scale = foot * (~self._receive_swing_window()).float()  # the arm follows the racket trajectory then
        terms["arm_ready"] = cfg.arm_ready * arm_scale * gauss(arm_err, cfg.arm_ready_sigma)

        # goto (Phase 1A-2): unlocked once the command's speed qualification is met, held between commands,
        # closed for the rest of a command that failed by racket-ground contact
        gate = footwork_rules.goto_gate(
            velocity_like,
            self.command_scored,
            self.max_speed,
            self.qualify_speed,
            foot,
            self.command_racket_failed if cfg.racket_fail_rule else None,
        )
        near = (dist < cfg.stop_radius).float()
        if cfg.stop_require_feet:
            # S1b counts a stop only on the feet; without this the policy bought low |w| by leaning on the racket
            near = near * (support.any(-1) & ~self.non_foot_support).float()
        terms["goto_pos"] = cfg.goto_pos * gate * gauss(dist.square(), cfg.goto_pos_sigma)
        terms["stop_speed"] = cfg.stop_speed * gate * near * gauss(v_h.square().sum(-1), cfg.stop_speed_sigma)
        ang_sq = data.root_ang_vel_w.square().sum(-1)
        terms["stop_ang_vel"] = cfg.stop_ang_vel * gate * near * gauss(ang_sq, cfg.stop_ang_sigma)
        zero_vel_cmd = vel_task & (self.vel_cmd_h.norm(dim=-1) == 0) & (self.yaw_rate_cmd == 0)
        footwork_task = vel_task | (self.task == TASK_CRUISE_STOP) | (self.task == TASK_S1B)
        standing = footwork_rules.stand_still_mask(
            footwork_task,
            zero_vel_cmd,
            velocity_like,
            self.command_scored,
            support.any(-1),
            self.non_foot_support,
            self.command_racket_failed if cfg.racket_fail_rule else None,
        )
        terms["stand_ang_vel"] = cfg.stand_ang_vel * standing.float() * gauss(ang_sq, cfg.stop_ang_sigma)
        terms["stop_heading"] = (
            cfg.stop_heading * gate * near * gauss((1 - torch.cos(heading_err)).square(), cfg.stop_heading_sigma)
        )
        # Tilt hold after arrival (default off): the S1b ``upright`` clause has no dense reward of its own, and
        # the deadline diagnostic shows it is the clause that actually decays (see ``hold_tilt`` in the cfg).
        tilt_hold = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        terms["hold_tilt"] = cfg.hold_tilt * gate * near * gauss(tilt_hold.square(), cfg.hold_tilt_sigma)

        # §5 common physical penalties
        terms["torque"] = cfg.torque * (data.applied_torque / self.rated_torque).square().mean(-1)
        dq = (self.q_target - self.prev_q_target) / dt
        terms["action_rate_legs"] = cfg.action_rate_legs * (
            dq[:, self.leg_ids] / cfg.action_rate_legs_scale
        ).square().mean(-1)
        terms["action_rate_arms"] = cfg.action_rate_arms * (
            dq[:, self.upper_ids] / cfg.action_rate_arms_scale
        ).square().mean(-1)
        normal_force = self.feet_contact.data.force_matrix_w[..., 2].abs().amax(-1)[:, self.feet_sensor_order]
        loaded = normal_force > cfg.foot_slip_force_frac * self.robot_weight
        slip = (foot_vel[..., :2].norm(dim=-1) / cfg.foot_slip_scale).square() * loaded
        terms["foot_slip"] = cfg.foot_slip * balance * slip.mean(-1)
        terms["soft_limit"] = cfg.soft_limit * self.contract.soft_limit_excess(data.joint_pos).square().mean(-1)
        terms["non_foot_support"] = cfg.non_foot_support * self.non_foot_support.float()

        racket_fail = cfg.racket_fail if cfg.racket_fail_rule else 0.0
        events = {
            "arrive_event": cfg.arrive_event * self.arrived_event.float(),
            "feet_air_time": cfg.feet_air_time * air_event,
            "racket_fail": racket_fail * self.racket_fail_event.float(),
        }
        strike = serve | receive
        if self.rp_enabled and self.rp.ball_free:
            strike = serve  # planner receives have no shuttle: their contact/outgoing terms could never fire
        if bool(strike.any()):
            serve_terms, serve_events = self._serve_rewards(strike, balance, serve)
            terms.update(serve_terms)
            events.update(serve_events)
        trajectory_task = static_return | (serve & self.cfg.racket_trajectory.enabled_for_serve)
        if self.planned_shots:
            trajectory_task |= receive | serve
        if self.rp_enabled:
            trajectory_task |= receive
        if bool(trajectory_task.any()):
            state_terms, state_events = self._racket_trajectory_rewards(trajectory_task, static_return)
            terms.update(state_terms)
            events.update(state_events)
        sr = self.cfg.serve_rewards
        fall_serve = sr.fall_phase1 if self.cfg.serve.phase == 1 else sr.fall_phase2
        events["fall"] = torch.where(serve | static_return, fall_serve, cfg.fall) * self.fallen.float()
        scaled = {name: value * dt for name, value in terms.items()}  # continuous terms integrate over policy_dt
        reward = sum(scaled.values()) + sum(events.values())
        for name, value in {**scaled, **events}.items():
            self.episode_sums.setdefault(name, torch.zeros(self.num_envs, device=self.device))
            self.episode_sums[name] += value
        self.track_sum += track * vel_task
        self.track_count += vel_task.float()
        return reward

    # ================================================================== serve (TODO Stage 1B)
    def _serve_balance_scales(
        self, serve: torch.Tensor, static_return: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Balance-penalty scale in each task's swing window and phase-2 upright scale after it."""
        scfg = self.cfg.serve
        timed_swing = serve | static_return
        window = timed_swing & (self.clock <= self.strike_time + scfg.swing_extra_s)
        balance = torch.where(window, scfg.balance_mask, 1.0)
        recover = timed_swing & ~window & (scfg.phase == 2)
        upright = torch.where(recover, self.cfg.serve_rewards.recover_upright_scale, 1.0)
        if self.rp_enabled:
            # planner receive: the swing window runs from the deadline (the robot should be there) to just after contact
            receive = self.task == TASK_RECEIVE
            start = self.strike_time - self.rp.move_lead_s
            window = receive & (self.clock >= start - 1e-6) & (self.clock <= self.strike_time + scfg.swing_extra_s)
            balance = torch.where(window, scfg.balance_mask, balance)
            recover = receive & (self.clock > self.strike_time + scfg.swing_extra_s) & (scfg.phase == 2)
            upright = torch.where(recover, self.cfg.serve_rewards.recover_upright_scale, upright)
        return balance, upright

    def _receive_swing_window(self) -> torch.Tensor:
        """Planner receives from the start of the racket trajectory (during the approach) until the end of its recovery.
        ``arm_ready`` is off inside it: the arm is rewarded for following the trajectory, not for holding the default
        pose."""
        start = self._receive_prep_start()
        end = self.strike_time + self.cfg.racket_trajectory.recovery_s
        return (self.task == TASK_RECEIVE) & (self.clock >= start - 1e-6) & (self.clock <= end)

    def _receive_prep_start(self) -> torch.Tensor:
        """Episode time at which the racket trajectory starts: ``walking_prep_s + move_lead_s`` before contact (never
        before the episode)."""
        return (self.strike_time - (self.rp.move_lead_s + self.rp.walking_prep_s)).clamp_min(0.0)

    def _prior_scale(self) -> float:
        if self.cfg.serve.phase == 1:
            return 1.0
        start, end = self.cfg.serve.prior_anneal_steps
        return float(min(max(1.0 - (self.common_step_counter - start) / max(end - start, 1), 0.0), 1.0))

    def _serve_rewards(self, strike: torch.Tensor, balance: torch.Tensor, prior_mask: torch.Tensor):
        """Strike events for serve/receive; keyframe prior and stance terms only for serves.

        The high-serve fault is set for serves only; the double-hit fault applies to every stroke.
        The ball-free stationary trajectory task does not enter this function.
        """
        sr, scfg, data = self.cfg.serve_rewards, self.cfg.serve, self.robot.data
        m = strike.float()
        mp = prior_mask.float()
        root = self._root_local()
        terms, events = {}, {}

        # 1. keyframe prior (reward-side only), annealed to 0 in phase 2
        q_ref = self.serve_ref.sample(self.clock, self.joint_names)
        err_up = (data.joint_pos[:, self.prior_upper_ids] - q_ref[:, self.prior_upper_ids]).square().mean(-1)
        err_leg = (data.joint_pos[:, self.prior_leg_ids] - q_ref[:, self.prior_leg_ids]).square().mean(-1)
        prior = self._prior_scale()
        terms["prior_arm"] = sr.prior_arm * prior * mp * gauss(err_up, sr.prior_arm_sigma)
        terms["prior_leg"] = sr.prior_leg * prior * mp * gauss(err_leg, sr.prior_leg_sigma)
        # 2. stay on the stance (masked during the swing window)
        terms["root_offset"] = sr.root_offset * mp * balance * (root[:, :2] - self.spawn_xy).square().sum(-1)
        recover = prior_mask & (self.clock > self.serve_ref.t_hit + scfg.swing_extra_s) & (scfg.phase == 2)
        terms["recover_planar_vel"] = (
            sr.recover_planar_vel * recover.float() * data.root_lin_vel_w[:, :2].square().sum(-1)
        )

        # 3-6. one-shot contact/outgoing/rule events (never scaled by dt)
        new = self.contact_new & strike
        legal_new = new & ~self.high_serve_fault
        yz = self.contact_local_yz
        sweet = ((yz[:, 0] / scfg.sweet_half_y).square() + (yz[:, 1] / scfg.sweet_half_z).square()) <= 1.0
        self.sweet_hit |= legal_new & sweet
        u_x = self.pre_u_contact_w[:, 0]
        contact = sweet.float() * (
            sr.contact_base + sr.contact_speed * (u_x / sr.contact_speed_scale).clamp(0, sr.contact_speed_clip)
        )
        events["serve_contact"] = contact * legal_new.float()
        target_dv = self.strike_vel - self.pre_ball_vel_w
        # either face may strike: the struck face's outward normal is the one along the impulse
        cos = (self.pre_racket_normal_w * target_dv).sum(-1).abs() / target_dv.norm(dim=-1).clamp_min(1e-6)
        events["serve_face"] = sr.face_align * cos.clamp(0, 1) * legal_new.float()
        out_due = strike & (self.contact_step >= 0) & (self.episode_length_buf == self.contact_step + 1)
        self.v_out = torch.where(out_due.unsqueeze(-1), self.shuttle.data.root_lin_vel_w, self.v_out)
        legal_shot = self.has_contact & ~self.high_serve_fault
        out_err = (self.shuttle.data.root_lin_vel_w - self.strike_vel).square().sum(-1)
        events["serve_out_vel"] = sr.out_vel * gauss(out_err, sr.out_vel_sigma) * (out_due & legal_shot).float()
        double = strike & (self.contact_count >= 2)
        self.fault |= strike & (self.high_serve_fault | double)
        net_new = strike & self.has_crossed_net & ~self.net_paid & legal_shot & ~self.fault
        self.net_paid |= net_new
        events["serve_net"] = sr.net_cross * net_new.float()
        # landing: real landing, or the drag-model landing of a still-flying legal shot at the time-out
        ending = strike & (self.episode_length_buf >= self.max_episode_length - 1)
        land_now = strike & self.has_landed_in & ~self.land_paid & legal_shot & ~self.fault
        pending = ending & legal_shot & ~self.fault & ~self.has_landed & ~self.land_paid
        if bool(pending.any()):
            pos = self.shuttle.data.root_pos_w - self.scene.env_origins
            flight = predict_flight(pos, self.shuttle.data.root_lin_vel_w)
            court = self.cfg.court
            land = flight["land"]
            inside = (land[:, 0] > court.net_x) & (land[:, 0] <= court.half_length)
            inside &= land[:, 1].abs() <= court.singles_half_width
            over = self.has_crossed_net | (flight["net_z"] >= net_height_at_y(flight["net_y"].nan_to_num(0.0), court))
            land_now |= pending & flight["landed"] & inside & over
        self.land_paid |= land_now
        self.landed_in_final |= land_now
        events["serve_land_in"] = sr.land_in * land_now.float()
        # faults: -3 once, and take back contact/crossing rewards already paid for this shot
        fault_new = self.fault & ~self.fault_paid
        self.fault_paid |= fault_new
        paid = events["serve_contact"] + events["serve_face"] + events["serve_out_vel"] + events["serve_net"]
        self.shot_paid += paid * m
        events["serve_fault"] = sr.fault * fault_new.float() - self.shot_paid * fault_new.float()
        return terms, events

    def _racket_trajectory_rewards(self, trajectory_task: torch.Tensor, static_return: torch.Tensor):
        """Dense full-trajectory pose feedback plus a one-shot terminal-state check at ``t*``.

        The specified terminal state is a trajectory boundary condition, not a timing-discovery problem.
        This task has no shuttle, contact, net or landing outcome.
        """
        cfg = self.cfg.static_return_rewards
        tcfg = self.cfg.racket_trajectory
        data = self.robot.data
        actual_pos = data.body_link_pos_w[:, self.sweet_id]
        actual_vel = data.body_com_lin_vel_w[:, self.sweet_id]
        normal = quat_apply(data.body_link_quat_w[:, self.racket_id], self._unit[0].expand(self.num_envs, 3))
        hit_pos = self.target_racket_pos_w
        # planner receive: the trajectory starts ``walking_prep_s`` before the footwork deadline, while the robot walks
        t0 = torch.zeros_like(self.clock)
        if self.rp_enabled:
            t0 = torch.where(self.task == TASK_RECEIVE, self._receive_prep_start(), t0)
        target_pos, target_vel, target_normal = racket_trajectory.evaluate(
            self.clock - t0,
            self.strike_time - t0,
            self.traj_start_pos_w,
            self.traj_start_normal_w,
            hit_pos,
            self.target_racket_vel_w,
            self.target_racket_normal_w,
            self.traj_swing_duration,
            self.traj_backswing_distance,
            self.traj_follow_duration,
            self.traj_follow_distance,
            tcfg.recovery_s,
        )
        if self.rp_enabled:
            # until the robot is at its stance the trajectory is carried with the body, then it settles into the court
            # frame over the last ``blend_s`` before the deadline
            receive = self.task == TASK_RECEIVE
            blend = footwork_rules.walking_racket_blend(self.clock, self.deadline, self.rp.blend_s)
            blend = torch.where(receive, blend, torch.ones_like(blend))
            target_pos, target_vel, target_normal = footwork_rules.carry_with_body(
                target_pos,
                target_vel,
                target_normal,
                self.rp_stance_w,
                data.root_pos_w[:, :2],
                data.root_lin_vel_w[:, :2],
                self._yaw(),
                blend,
            )
        pos_err, vel_err, angle_err = racket_state_rules.racket_state_errors(
            actual_pos, actual_vel, normal, target_pos, target_vel, target_normal
        )
        active = trajectory_task & (self.clock <= self.strike_time + tcfg.recovery_s) & (self.clock >= t0 - 1e-6)
        m = active.float()
        self.traj_pos_error_sum += pos_err * m
        self.traj_vel_error_sum += vel_err * m
        self.traj_angle_error_sum += angle_err * m
        self.traj_error_count += m
        root = self._root_local()
        terms = {
            "traj_position": tcfg.position * m * gauss(pos_err.square(), tcfg.position_sigma),
            "traj_velocity": tcfg.velocity * m * gauss(vel_err.square(), tcfg.velocity_sigma),
            "traj_face": tcfg.face * m * gauss(angle_err.square(), tcfg.face_sigma),
            "return_root_offset": cfg.root_offset
            * static_return.float()
            * (root[:, :2] - self.spawn_xy).square().sum(-1),
        }

        eps = self.physics_dt * 0.1
        due = trajectory_task & ~self.racket_state_paid & (self.clock >= self.strike_time - eps)
        pos_err, vel_err, angle_err = racket_state_rules.racket_state_errors(
            actual_pos,
            actual_vel,
            normal,
            hit_pos,
            self.target_racket_vel_w,
            self.target_racket_normal_w,
        )
        self.racket_pos_error = torch.where(due, pos_err, self.racket_pos_error)
        self.racket_vel_error = torch.where(due, vel_err, self.racket_vel_error)
        self.racket_angle_error = torch.where(due, angle_err, self.racket_angle_error)
        self.racket_state_actual_vel = torch.where(due.unsqueeze(-1), actual_vel, self.racket_state_actual_vel)
        success = racket_state_rules.racket_state_success(
            pos_err, vel_err, angle_err, cfg.position_tol, cfg.velocity_tol, cfg.face_tol_deg
        )
        self.racket_state_success |= due & success
        self.racket_state_paid |= due
        pay = due.float()
        events = {
            "return_position": cfg.position * gauss(pos_err.square(), cfg.position_sigma) * pay,
            "return_velocity": cfg.velocity * gauss(vel_err.square(), cfg.velocity_sigma) * pay,
            "return_face": cfg.face * gauss(angle_err.square(), cfg.face_sigma) * pay,
        }
        return terms, events

    # ================================================================== reset (TODO §2.4)
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._log_episodes(env_ids)
        if self.cfg.speed_probe.enabled:
            self._probe_close(env_ids)  # before the task is re-drawn; ``fallen`` is still this step's
        super()._reset_idx(env_ids)  # scene.reset: actuator delay queues and sensors of env_ids only
        self.task[env_ids] = torch.multinomial(self.task_weights, len(env_ids), replacement=True)
        self._sample_delays(env_ids)
        self._reset_robot(env_ids)
        self._park_ball(env_ids)
        self._reset_task_state(env_ids)
        q_rel = self.robot.data.joint_pos[env_ids] - self.contract.default_q
        self.a_sent[env_ids] = 0.0
        self.history.reset(env_ids, q_rel, torch.zeros_like(q_rel))
        self._obs_cache = None

    def _sample_delays(self, env_ids: torch.Tensor):
        cur = self.cfg.curriculum
        if cur.enabled and self.curriculum_level < cur.random_delay_level:
            lo = hi = int(round(cur.fixed_delay_s / self.physics_dt))
        else:
            lo, hi = (int(round(value / self.physics_dt)) for value in self.cfg.delay_s)
        fixed_serve = (self.task[env_ids] == TASK_SERVE) & (self.cfg.serve.phase == 1)
        serve_lag = int(round(self.cfg.serve.fixed_delay_s / self.physics_dt))
        for name, actuator in self.robot.actuators.items():
            lags = torch.randint(lo, hi + 1, (len(env_ids),), device=self.device, dtype=torch.int)
            lags = torch.where(fixed_serve, torch.full_like(lags, serve_lag), lags)
            for buf in (
                actuator.positions_delay_buffer,
                actuator.velocities_delay_buffer,
                actuator.efforts_delay_buffer,
            ):
                buf.set_time_lag(lags, env_ids)
            if name in DELAY_GROUP_INDEX:
                self.delay_steps[env_ids, DELAY_GROUP_INDEX[name]] = lags.float()

    def _reset_robot(self, env_ids: torch.Tensor):
        n, dev = len(env_ids), self.device
        joints = self.robot.data.default_joint_pos[env_ids].clone()
        joints += (torch.rand_like(joints) * 2 - 1) * self.spread * s1b.POSE_SCALE
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        roll, pitch = ((torch.rand(n, device=dev) * 2 - 1) * 0.01 for _ in range(2))
        yaw = (torch.rand(n, device=dev) * 2 - 1) * s1b.YAW_RANGE
        position, _ = s1b.points(n, dev)
        # serve and stationary return: fixed stance, facing the net, ready pose (+-0.02 rad in phase 2)
        serve = self.task[env_ids] == TASK_SERVE
        static_return = self.task[env_ids] == TASK_STATIC_RETURN
        fixed_stance = serve | static_return
        if bool(fixed_stance.any()):
            noise = self.cfg.serve.joint_noise_phase2 if self.cfg.serve.phase == 2 else 0.0
            ready = self.robot.data.default_joint_pos[env_ids] + (torch.rand_like(joints) * 2 - 1) * noise
            joints = torch.where(fixed_stance.unsqueeze(-1), ready.clamp(limits[..., 0], limits[..., 1]), joints)
            zero = torch.zeros_like(yaw)
            roll, pitch, yaw = (torch.where(fixed_stance, zero, v) for v in (roll, pitch, yaw))
            position = torch.where(serve.unsqueeze(-1), self.serve_stance.expand(n, 2), position)
            position = torch.where(static_return.unsqueeze(-1), self.static_stance.expand(n, 2), position)
        if self.rp_enabled:
            recv = self.task[env_ids] == TASK_RECEIVE
            if bool(recv.any()):
                ids = env_ids[recv]
                rows = receive_pool.draw(
                    self.rp_pool, len(ids), self.rp_limit, self.rp.full_fraction, key="required_move_speed"
                )
                self.rp_row[ids] = rows
                position[recv] = self.rp_pool["robot_xy"][rows]
                yaw = torch.where(recv, (torch.rand(n, device=dev) * 2 - 1) * self.rp.yaw_range, yaw)
        for task_id, pool in self.planned_shots.items():
            mask = self.task[env_ids] == task_id
            ids = env_ids[mask]
            rows = torch.randint(len(pool["robot_xy"]), (len(ids),), device=dev)
            self.planned_row[ids] = rows
            position[mask] = pool["robot_xy"][rows]
        self.spawn_xy[env_ids] = position
        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, :2] = position + self.scene.env_origins[env_ids, :2]
        state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        # feet on the ground for S1b; fixed-stance strike tasks keep the official default height
        grounded = grounded_root_height(self.fk, joints, self.joint_names, matrix_from_quat(state[:, 3:7]))
        state[:, 2] = torch.where(fixed_stance, state[:, 2], grounded) + self.scene.env_origins[env_ids, 2]
        state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
        # seed the delay queue with the reset pose rather than a stale target
        self.robot.set_joint_position_target(joints, env_ids=env_ids)
        self.q_target[env_ids] = joints
        self.prev_q_target[env_ids] = joints

    def _reset_task_state(self, env_ids: torch.Tensor):
        dev = self.device
        task = self.task[env_ids]
        self.mode[env_ids] = torch.where((task == TASK_SERVE) | (task == TASK_STATIC_RETURN), MODE_STRIKE, MODE_MOVE)
        self.clock[env_ids] = 0.0
        self.stand_target[env_ids] = self._root_local()[env_ids, :2]  # hold in place until commanded
        self.target_yaw[env_ids] = self._yaw()[env_ids]
        self.terminal_vel_w[env_ids] = 0.0
        for buf in (self.command_scored, self.deadline_scored, self.arrive_paid):
            buf[env_ids] = True
        for buf in (self.ready_seen, self.recovery_command, self.task_done, self.cruising, self.arrived_event):
            buf[env_ids] = False
        for buf in (self.command_racket_failed, self.racket_fail_event, self.episode_racket_fail):
            buf[env_ids] = False
        for buf in (self.racket_state_paid, self.racket_state_success, self.rp_checked, self.rp_arrived):
            buf[env_ids] = False
        self.rp_speed[env_ids] = 0.0
        for buf in (
            self.racket_pos_error,
            self.racket_vel_error,
            self.racket_angle_error,
            self.racket_trajectory_cost,
            self.traj_pos_error_sum,
            self.traj_vel_error_sum,
            self.traj_angle_error_sum,
            self.traj_error_count,
        ):
            buf[env_ids] = 0.0
        for buf in (
            self.target_racket_vel_w,
            self.target_racket_pos_w,
            self.target_racket_normal_w,
            self.racket_state_actual_vel,
            self.traj_start_pos_w,
            self.traj_start_normal_w,
        ):
            buf[env_ids] = 0.0
        for buf in (self.deadline, self.stable_time, self.arrive_hold, self.max_speed, self.qualify_speed):
            buf[env_ids] = 0.0
        for buf in (self.track_sum, self.track_count, self.cruise_max_speed):
            buf[env_ids] = 0.0
        self.cruise_vel_w[env_ids] = 0.0
        self.cruise_end[env_ids] = math.inf
        self.issued_commands[env_ids] = 0
        self.planned_commands[env_ids] = 0
        self.next_command_time[env_ids] = math.inf
        self.window_end[env_ids] = math.inf

        is_vel = task == TASK_VEL
        if is_vel.any():
            self._resample_velocity(env_ids[is_vel])

        # S1b schedule: 80 % two commands (first after 0.5-1.5 s), 20 % one pure hold window
        is_s1b = task == TASK_S1B
        if is_s1b.any():
            ids = env_ids[is_s1b]
            active = torch.rand(len(ids), device=dev) >= s1b.INACTIVE_FRACTION
            self.planned_commands[ids] = active.long() * s1b.COMMANDS_PER_EPISODE
            lo, hi = s1b.FIRST_COMMAND_DELAY
            first = lo + torch.rand(len(ids), device=dev) * (hi - lo)
            inf = torch.full_like(first, math.inf)
            self.next_command_time[ids] = torch.where(active, first, inf)
            self.window_end[ids] = torch.where(active, inf, s1b.hold_duration(len(ids), dev))

        # cruise-stop: cruise 0.55-0.9 m/s for 1-2 s, stop command, then one S1b command
        is_cruise = task == TASK_CRUISE_STOP
        if is_cruise.any():
            ids = env_ids[is_cruise]
            cfg, m = self.cfg.cruise_stop, len(ids)
            speed = cfg.cruise_speed[0] + torch.rand(m, device=dev) * (cfg.cruise_speed[1] - cfg.cruise_speed[0])
            spread = cfg.cruise_spread_start + self.stop_progress * (math.pi - cfg.cruise_spread_start)
            angle = self._yaw()[ids] + (torch.rand(m, device=dev) * 2 - 1) * spread
            self.cruise_vel_w[ids] = speed.unsqueeze(-1) * torch.stack((angle.cos(), angle.sin()), -1)
            self.cruising[ids] = True
            self.cruise_end[ids] = cfg.cruise_time[0] + torch.rand(m, device=dev) * (
                cfg.cruise_time[1] - cfg.cruise_time[0]
            )
            self.planned_commands[ids] = 2

        # receive: feed planned now, launched after a short settle; goto the intercept, then strike
        if self.planned_shots:
            for task_id, pool in self.planned_shots.items():
                ids = env_ids[task == task_id]
                if len(ids):
                    self._launch_planned(ids, task_id, pool)
            return
        is_receive = task == TASK_RECEIVE
        if is_receive.any():
            if self.rp_enabled:
                self._plan_pool_receive(env_ids[is_receive])
            else:
                self._plan_feed(env_ids[is_receive])

        # stationary return: known contact time and terminal racket state; no goto command is issued
        is_static = task == TASK_STATIC_RETURN
        if is_static.any():
            self._plan_static_return(env_ids[is_static])

        # serve: official static release at t = 0
        is_serve = task == TASK_SERVE
        if is_serve.any():
            ids = env_ids[is_serve]
            m = len(ids)
            self.launch_ball(ids, self.release_local.expand(m, 3), torch.zeros((m, 3), device=dev))
            self.window_end[ids] = math.inf
            self.strike_point[ids] = self.serve_intercept
            self.strike_time[ids] = self.serve_ref.t_hit
            self.strike_vel[ids] = self.v_target
            if self.cfg.racket_trajectory.enabled_for_serve:
                normal = torch.tensor(self.serve_ref.impact.normal, device=dev).expand(m, 3)
                self.target_racket_pos_w[ids] = self.serve_intercept + self.scene.env_origins[ids]
                self.target_racket_normal_w[ids] = normal
                speed = self.cfg.static_return.terminal_speed_range[0] + torch.rand(m, device=dev) * (
                    self.cfg.static_return.terminal_speed_range[1] - self.cfg.static_return.terminal_speed_range[0]
                )
                self.target_racket_vel_w[ids] = speed.unsqueeze(-1) * normal
                self._plan_racket_trajectory(ids)

    def _launch_planned(self, ids, task_id, pool):
        row = self.planned_row[ids]
        self.planned_approach_speed[ids] = pool["required_move_speed"][row]
        self.launch_ball(ids, pool["start"][row], pool["vel"][row])
        if task_id == TASK_RECEIVE:
            self._issue_command(ids, pool["move_target"][row], qualify=0.0, slack=0.0)
            self.deadline[ids] = pool["move_deadline"][row]
            self.target_yaw[ids] = 0.0
            self.fed[ids] = True
        self.mode[ids] = MODE_STRIKE
        self.strike_time[ids] = pool["hit_time"][row]
        self.strike_point[ids] = pool["hit_point"][row]
        self.strike_vel[ids] = pool["outgoing_velocity"][row]
        self.target_racket_pos_w[ids] = pool["racket_position"][row] + self.scene.env_origins[ids]
        self.target_racket_vel_w[ids] = pool["racket_velocity"][row]
        self.target_racket_normal_w[ids] = pool["racket_normal"][row]
        self._plan_racket_trajectory(ids)
        self.window_end[ids] = self.strike_time[ids] + self.cfg.receive.episode_length_s

    def _plan_racket_trajectory(self, ids: torch.Tensor):
        """Solve the contact-anchored posed-sweet-spot trajectory shared by serve and stationary return."""
        data = self.robot.data
        start_normal = quat_apply(data.body_link_quat_w[ids, self.racket_id], self._unit[0].expand(len(ids), 3))
        params = racket_trajectory.optimize(
            data.root_pos_w[ids],
            self.strike_time[ids],
            data.body_link_pos_w[ids, self.sweet_id],
            start_normal,
            self.target_racket_pos_w[ids],
            self.target_racket_vel_w[ids],
            self.target_racket_normal_w[ids],
            self.cfg.racket_trajectory.recovery_s,
        )
        self.traj_start_pos_w[ids] = data.body_link_pos_w[ids, self.sweet_id]
        self.traj_start_normal_w[ids] = start_normal
        self.traj_swing_duration[ids] = params["swing_duration"]
        self.traj_backswing_distance[ids] = params["backswing_distance"]
        self.traj_follow_duration[ids] = params["follow_duration"]
        self.traj_follow_distance[ids] = params["follow_distance"]
        self.racket_trajectory_cost[ids] = params["cost"]

    def _plan_static_return(self, ids: torch.Tensor):
        """Specify a complete racket trajectory and terminal speed; no ball or collision is enabled."""
        cfg, dev, m = self.cfg.static_return, self.device, len(ids)
        root = self._root_local()[ids, :2]
        offset = torch.tensor(self.serve_ref.stance_offset_xy, device=dev, dtype=torch.float)

        def uniform(bounds):
            return bounds[0] + torch.rand(m, device=dev) * (bounds[1] - bounds[0])

        target = torch.empty((m, 3), device=dev)
        target[:, :2] = root - offset + (torch.rand((m, 2), device=dev) * 2 - 1) * cfg.xy_jitter
        target[:, 2] = uniform(cfg.hit_height)
        hit_time = uniform(cfg.hit_time_s)
        hit_time = torch.ceil(hit_time / self.step_dt - 1e-6) * self.step_dt
        normal = torch.tensor(self.serve_ref.impact.normal, device=dev).expand(m, 3)
        if cfg.varied_targets:
            normal, target[:, 2] = racket_trajectory.varied_targets(normal, target[:, 2])
        speed = cfg.terminal_speed_range[0] + torch.rand(m, device=dev) * (
            cfg.terminal_speed_range[1] - cfg.terminal_speed_range[0]
        )
        velocity = speed.unsqueeze(-1) * normal
        self.mode[ids] = MODE_STRIKE
        self.strike_point[ids] = target
        self.strike_time[ids] = hit_time
        self.strike_vel[ids] = velocity
        self.target_racket_pos_w[ids] = target + self.scene.env_origins[ids]
        self.target_racket_vel_w[ids] = velocity
        self.target_racket_normal_w[ids] = normal
        self._plan_racket_trajectory(ids)
        # No movement planner and no ball: command_scored stays true and ball_active stays false.
        self.window_end[ids] = hit_time + cfg.episode_post_hit_s

    def _plan_feed(self, ids: torch.Tensor):
        rcfg, dev, m = self.cfg.receive, self.device, len(ids)
        root = self._root_local()[ids, :2]
        feed = feeder.sample_feed(root, rcfg.level, rcfg.hit_height)
        lo, hi = rcfg.feed_delay_s
        launch_at = lo + torch.rand(m, device=dev) * (hi - lo)
        # launches happen on the policy-step grid; snap so strike_time matches the real flight
        launch_at = torch.ceil(launch_at / self.step_dt - 1e-6) * self.step_dt
        self.feed_time[ids] = launch_at
        self.feed_start[ids] = feed["start"]
        self.feed_vel[ids] = feed["velocity"]
        self.fed[ids] = False
        self.mode[ids] = MODE_STRIKE
        self.strike_point[ids] = feed["target"]
        self.strike_time[ids] = launch_at + feed["flight_time"]
        # outgoing: back over the net toward the opponent's mid court (serve-target elevation)
        aim = torch.stack(
            (torch.full((m,), rcfg.return_target_x, device=dev) - feed["target"][:, 0], -feed["target"][:, 1]), -1
        )
        aim = aim / aim.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        horiz = self.v_target[:2].norm()
        self.strike_vel[ids] = torch.cat((aim * horiz, self.v_target[2].expand(m, 1)), -1)
        # stand offset from the intercept like the serve reference (robot behind/right of the ball)
        offset = torch.tensor(self.serve_ref.stance_offset_xy, device=dev, dtype=torch.float)
        target = feed["target"][:, :2] + offset
        lo_b = torch.tensor((s1b.BOUNDS[0], s1b.BOUNDS[2]), device=dev)
        hi_b = torch.tensor((s1b.BOUNDS[1], s1b.BOUNDS[3]), device=dev)
        target = torch.maximum(torch.minimum(target, hi_b), lo_b)
        self._issue_command(ids, target, qualify=0.0, slack=0.0)
        self.deadline[ids] = self.strike_time[ids] - 0.1
        self.target_yaw[ids] = 0.0
        if rcfg.level == "2c":
            lo_v, hi_v = rcfg.terminal_speed_2c
            speed = lo_v + torch.rand(m, device=dev) * (hi_v - lo_v)
            direction = target - self._root_local()[ids, :2]
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.terminal_vel_w[ids] = direction * speed.unsqueeze(-1)
        self.window_end[ids] = self.strike_time[ids] + rcfg.episode_length_s

    def _plan_pool_receive(self, ids: torch.Tensor):
        """Start a planned receive from its pool row: launch the feed at once, command stance + time + racket state."""
        row, pool = self.rp_row[ids], self.rp_pool
        origin = self.scene.env_origins[ids]
        if not self.rp.ball_free:
            self.launch_ball(ids, pool["start"][row], pool["vel"][row])
        self.fed[ids] = True  # counted as a played receive; with ``ball_free`` the shuttle simply never exists
        self.feed_time[ids] = 0.0
        self.mode[ids] = MODE_STRIKE
        hit_time = pool["hit_time"][row]
        self.strike_point[ids] = pool["racket_position"][row]
        self.strike_time[ids] = hit_time
        self.strike_vel[ids] = pool["outgoing_velocity"][row]
        self.target_racket_pos_w[ids] = pool["racket_position"][row] + origin
        self.target_racket_vel_w[ids] = pool["racket_velocity"][row]
        self.target_racket_normal_w[ids] = pool["racket_normal"][row]
        # trajectory over the last walking_prep_s + move_lead_s: from the ready pose at the stance to the contact state
        stance = pool["move_target"][row]
        start = torch.cat((stance, torch.full_like(stance[:, :1], self.cfg.rewards.root_height_nominal)), dim=-1)
        self.rp_stance_w[ids] = stance + origin[:, :2]
        self.traj_start_pos_w[ids] = start + self.rp_ready_sweet + origin
        self.traj_start_normal_w[ids] = self.rp_ready_normal
        self.traj_swing_duration[ids] = pool["traj_swing"][row]
        self.traj_backswing_distance[ids] = pool["traj_back"][row]
        self.traj_follow_duration[ids] = pool["traj_follow"][row]
        self.traj_follow_distance[ids] = pool["traj_follow_dist"][row]
        self.racket_trajectory_cost[ids] = pool["traj_cost"][row]
        self.rp_speed[ids] = pool["required_move_speed"][row]
        # footwork: go to the stance by the deadline (time left is the only timing the policy gets)
        self._issue_command(ids, stance, qualify=0.0, slack=0.0)
        self.deadline[ids] = hit_time - self.rp.move_lead_s
        self.target_yaw[ids] = 0.0
        self.window_end[ids] = hit_time + (self.rp.ball_free_post_hit_s if self.rp.ball_free else self.rp.post_hit_s)

    def _advance_receive_curriculum(self, arrived: torch.Tensor, fell: torch.Tensor):
        """Open the required-approach-speed limit once rows inside it are reached at the deadline without falls."""
        rp = self.rp
        count = len(arrived)
        alpha = 1 - (1 - rp.ema) ** max(count / 64, 1)
        self.rp_ema_arrived += alpha * (float(arrived.mean()) - self.rp_ema_arrived)
        self.rp_ema_fall += alpha * (float(fell.mean()) - self.rp_ema_fall)
        self.rp_episodes += count
        top = float(self.rp_pool["required_move_speed"].max())
        if (
            self.rp_limit < top
            and self.rp_episodes >= rp.min_episodes
            and self.rp_ema_arrived >= rp.promote_ready
            and self.rp_ema_fall <= rp.promote_fall
        ):
            self.rp_limit = min(self.rp_limit + rp.limit_step, top)
            self.rp_episodes = 0
            print(
                f"[receive_planner] speed limit -> {self.rp_limit:.2f} m/s "
                f"(arrived={self.rp_ema_arrived:.3f}, fall={self.rp_ema_fall:.3f})",
                flush=True,
            )

    # ================================================================== logging and curriculum
    def _log_episodes(self, env_ids: torch.Tensor):
        log = self._step_log
        if self.cfg.record_episodes:
            self._record_episodes(env_ids)
        for name, value in self.episode_sums.items():
            log[f"Episode_Reward/{name}"] = value[env_ids].mean() / self.max_episode_length_s
            value[env_ids] = 0.0
        fell = self.fallen[env_ids].float()
        log["Episode_Termination/fall"] = fell.mean()
        log["Episode_Termination/task_done"] = self.task_done[env_ids].float().mean()
        for task_id, name in enumerate(TASK_NAMES):
            mask = self.task[env_ids] == task_id
            if mask.any():
                log[f"Task/{name}/fall_rate"] = fell[mask].mean()
                if task_id in (TASK_VEL, TASK_CRUISE_STOP, TASK_S1B):
                    # separate from fall_rate: share of episodes with >= 1 racket-ground command failure
                    log[f"Task/{name}/racket_fail_rate"] = self.episode_racket_fail[env_ids][mask].float().mean()
        received = env_ids[(self.task[env_ids] == TASK_RECEIVE) & self.fed[env_ids]]
        if len(received) and not (self.rp_enabled and self.rp.ball_free):
            legal = self.has_contact[received] & ~self.fault[received]
            log["Receive/legal_contact_rate"] = legal.float().mean()
            log["Receive/legal_return_rate"] = self.landed_in_final[received].float().mean()
            log["Receive/net_cross_rate"] = self.net_paid[received].float().mean()
            log["Receive/fall_rate"] = self.fallen[received].float().mean()
            log["Receive/goto_ready_rate"] = self.ready_seen[received].float().mean()
        if self.rp_enabled:
            got = env_ids[
                (self.task[env_ids] == TASK_RECEIVE) & self.fed[env_ids] & (self.episode_length_buf[env_ids] > 0)
            ]
            if len(got):
                arrived, fell_r = self.rp_arrived[got].float(), self.fallen[got].float()
                inside = self.rp_speed[got] <= self.rp_limit
                log["Receive/arrived_rate"] = arrived.mean()
                log["Receive/required_speed"] = self.rp_speed[got].mean()
                if self.rp.ball_free:
                    log["Receive/fall_rate"] = fell_r.mean()
                else:
                    log["Receive/contact_rate"] = self.has_contact[got].float().mean()
                log["Receive/swing_state_rate"] = self.racket_state_success[got].float().mean()
                if inside.any():
                    log["Receive/arrived_rate_inside"] = arrived[inside].mean()
                    self._advance_receive_curriculum(arrived[inside], fell_r[inside])
                if (~inside).any():
                    log["Receive/arrived_rate_beyond"] = arrived[~inside].mean()
            log["Receive/speed_limit"] = torch.tensor(float(self.rp_limit))
        returned = env_ids[self.task[env_ids] == TASK_STATIC_RETURN]
        if len(returned):
            count = self.traj_error_count[returned].clamp_min(1)
            log["StaticReturn/state_success_rate"] = self.racket_state_success[returned].float().mean()
            log["StaticReturn/fall_rate"] = self.fallen[returned].float().mean()
            log["StaticReturn/trajectory_cost"] = self.racket_trajectory_cost[returned].mean()
            log["StaticReturn/traj_position_error"] = (self.traj_pos_error_sum[returned] / count).mean()
            log["StaticReturn/traj_velocity_error"] = (self.traj_vel_error_sum[returned] / count).mean()
            log["StaticReturn/traj_face_error_deg"] = (
                (self.traj_angle_error_sum[returned] / count).mean() * 180 / math.pi
            )
            paid = returned[self.racket_state_paid[returned]]
            if len(paid):
                log["StaticReturn/position_error"] = self.racket_pos_error[paid].mean()
                log["StaticReturn/velocity_error"] = self.racket_vel_error[paid].mean()
                log["StaticReturn/face_error_deg"] = self.racket_angle_error[paid].mean() * 180 / math.pi
        served = env_ids[self.task[env_ids] == TASK_SERVE]
        if len(served):
            legal = self.has_contact[served] & ~self.fault[served]
            log["Serve/legal_contact_rate"] = legal.float().mean()
            log["Serve/contact_rate"] = self.has_contact[served].float().mean()
            log["Serve/sweet_rate"] = self.sweet_hit[served].float().mean()
            log["Serve/net_cross_rate"] = (self.net_paid[served]).float().mean()
            log["Serve/land_in_rate"] = self.landed_in_final[served].float().mean()
            log["Serve/high_fault_rate"] = self.high_serve_fault[served].float().mean()
            log["Serve/double_hit_rate"] = (self.contact_count[served] >= 2).float().mean()
            log["Serve/fall_rate"] = self.fallen[served].float().mean()
            hit = served[self.has_contact[served]]
            if len(hit):
                log["Serve/pre_u_contact_x"] = self.pre_u_contact_w[hit, 0].mean()
                log["Serve/contact_z"] = self.contact_z_w[hit].mean()
                for axis, name in enumerate("xyz"):
                    log[f"Serve/v_out_{name}"] = self.v_out[hit, axis].mean()
            log["Serve/prior_scale"] = torch.tensor(self._prior_scale())
        counts = self.track_count[env_ids]
        has = counts > 0
        if has.any():
            track = float((self.track_sum[env_ids][has] / counts[has]).mean())
            log["Task/vel/track_kernel"] = torch.tensor(track)
            self._advance_curriculum(track, float(fell[has].mean()), int(has.sum()))
        log["Curriculum/level"] = torch.tensor(float(self.curriculum_level))
        log["Curriculum/stop_progress"] = torch.tensor(float(self.stop_progress))
        log["Curriculum/ema_track"] = torch.tensor(self.ema_track)
        log["Curriculum/ema_fall"] = torch.tensor(self.ema_fall)
        if self.cfg.speed_probe.enabled:
            for s, name in enumerate(speed_rules.SECTORS):
                log[f"SpeedProbe/cap_{name}"] = torch.tensor(self.probe_caps[s])
                if s in self.probe_last:
                    err, fall, speed = self.probe_last[s]
                    log[f"SpeedProbe/rel_err_{name}"] = torch.tensor(err)
                    log[f"SpeedProbe/fall_{name}"] = torch.tensor(fall)
                    log[f"SpeedProbe/speed_{name}"] = torch.tensor(speed)

    def _record_episodes(self, env_ids: torch.Tensor):
        """Per-episode strike outcome rows for evaluators (episodes that actually ran only)."""
        ran = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(ran) == 0:
            return
        self.episode_records.append(
            {
                "task": self.task[ran].cpu(),
                "length": self.episode_length_buf[ran].cpu(),
                "fed": self.fed[ran].cpu(),
                "goto_ready": self.ready_seen[ran].cpu(),
                "contact": self.has_contact[ran].cpu(),
                "fault": self.fault[ran].cpu(),
                "high_fault": self.high_serve_fault[ran].cpu(),
                "double_hit": (self.contact_count[ran] >= 2).cpu(),
                "sweet": self.sweet_hit[ran].cpu(),
                "net": self.net_paid[ran].cpu(),
                "land_in": self.landed_in_final[ran].cpu(),
                "fell": self.fallen[ran].cpu(),
                "racket_fail": self.episode_racket_fail[ran].cpu(),
                "state_paid": self.racket_state_paid[ran].cpu(),
                "state_success": self.racket_state_success[ran].cpu(),
                "racket_pos_error": self.racket_pos_error[ran].cpu(),
                "racket_vel_error": self.racket_vel_error[ran].cpu(),
                "racket_angle_error": self.racket_angle_error[ran].cpu(),
                "racket_actual_vel": self.racket_state_actual_vel[ran].cpu(),
                "racket_target_vel": self.target_racket_vel_w[ran].cpu(),
                "required_speed": self.rp_speed[ran].cpu(),
                "arrived": self.rp_arrived[ran].cpu(),
                "trajectory_cost": self.racket_trajectory_cost[ran].cpu(),
                "traj_position_error": (self.traj_pos_error_sum[ran] / self.traj_error_count[ran].clamp_min(1)).cpu(),
                "traj_velocity_error": (self.traj_vel_error_sum[ran] / self.traj_error_count[ran].clamp_min(1)).cpu(),
                "traj_angle_error": (self.traj_angle_error_sum[ran] / self.traj_error_count[ran].clamp_min(1)).cpu(),
                "pre_u_x": self.pre_u_contact_w[ran, 0].cpu(),
                "contact_z": self.contact_z_w[ran].cpu(),
                "v_out": self.v_out[ran].cpu(),
            }
        )

    def _advance_curriculum(self, track: float, fall: float, count: int):
        cur = self.cfg.curriculum
        if not cur.enabled:
            return
        alpha = 1 - (1 - cur.ema) ** max(count / 64, 1)
        self.ema_track += alpha * (track - self.ema_track)
        self.ema_fall += alpha * (fall - self.ema_fall)
        self.level_episodes += count
        if (
            self.curriculum_level < cur.max_level
            and self.level_episodes >= cur.min_episodes_per_level
            and self.ema_track >= cur.promote_tracking
            and self.ema_fall <= cur.promote_fall_rate
        ):
            self.curriculum_level += 1
            self.level_episodes = 0
            print(
                f"[curriculum] level -> {self.curriculum_level} (track={self.ema_track:.3f}, fall={self.ema_fall:.3f})",
                flush=True,
            )
