"""Clean-sheet T1 be2e DirectRLEnv (Stage 1 locomotion + recoil robustness; frozen 217/241 contract)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.utils.string as string_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz

from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE
from badmintonlab_game.be2e import curriculum_state
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e import rewards as RW
from badmintonlab_game.be2e.action_contract import Be2eActionContract, action_overshoot_mask
from badmintonlab_game.be2e.arm_sweep import (
    RIGHT_ARM_JOINTS,
    UPPER_SWEEP_GROUPS,
    ArmSweep,
    build_pose_library,
    upper_body_sweep,
)
from badmintonlab_game.be2e.loco_curriculum import STATE_KEY as LOCO_CURRICULUM_KEY
from badmintonlab_game.be2e.loco_curriculum import LocoCurriculum
from badmintonlab_game.be2e.obs_layout import ProprioHistory
from badmintonlab_game.be2e.task_events import early_arrival_event
from badmintonlab_game.be2e.termination import episode_end_flags
from badmintonlab_game.skill import s1b
from badmintonlab_game.skill.contract import SOLE_OFFSET, world_to_heading, wrap_to_pi, yaw_from_quat
from badmintonlab_game.skill.kinematics import T1Kinematics, grounded_root_height

from .be2e_env_cfg import SUBTASK_AGILE, SUBTASK_NAMES, SUBTASK_S1B, SUBTASK_STAND, T1Be2eLocoEnvCfg

LEG_WAIST_REGEX = (".*_Hip_.*", ".*_Knee_.*", ".*_Ankle_.*", "Waist")
ARM_REGEX = (".*_Shoulder_.*", ".*_Elbow_.*")
HEAD_REGEX = ("AAHead_yaw", "Head_pitch")
DELAY_GROUPS = ("arms", "waist", "legs", "feet", "head")
FEET = ("left_foot_link", "right_foot_link")


class T1Be2eEnv(DirectRLEnv):
    """Single-robot T1 environment for the clean-sheet be2e pipeline (plan_ac.md)."""

    cfg: T1Be2eLocoEnvCfg

    def __init__(self, cfg: T1Be2eLocoEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    def _setup_scene(self):
        self.robot: Articulation = self.scene["robot"]
        self.shuttle: RigidObject = self.scene["shuttle"]
        self.racket_contact: ContactSensor = self.scene["racket_contact"]
        self.feet_contact: ContactSensor = self.scene["feet_contact"]
        self.fall_contact: ContactSensor = self.scene["fall_contact"]
        self.support_contact: ContactSensor = self.scene["support_contact"]

    def _joint_ids(self, patterns: Sequence[str]) -> torch.Tensor:
        ids, _ = self.robot.find_joints(list(patterns))
        return torch.tensor(sorted(ids), device=self.device, dtype=torch.long)

    def _rated_torque(self) -> torch.Tensor:
        rated = torch.ones(len(self.joint_names), device=self.device)
        for actuator in self.robot.actuators.values():
            ids = actuator.joint_indices
            ids = list(range(len(self.joint_names))) if ids == slice(None) else ids
            rated[torch.as_tensor(ids, device=self.device)] = actuator.effort_limit[0]
        return rated

    def _init_buffers(self):
        n, dev, robot = self.num_envs, self.device, self.robot
        self.joint_names = list(robot.joint_names)
        official_scale = torch.ones(len(self.joint_names), device=dev)
        ids, _, vals = string_utils.resolve_matching_names_values(T1_ACTION_SCALE, self.joint_names)
        official_scale[ids] = torch.tensor(vals, device=dev)
        limits = robot.data.soft_joint_pos_limits[0]
        self.contract = Be2eActionContract(
            robot.data.default_joint_pos[0].clone(),
            official_scale,
            limits[:, 0],
            limits[:, 1],
            train_scale=self.cfg.train_action_scale,
            target_overshoot_scale=self.cfg.action_target_overshoot_scale,
            overshoot_mask=action_overshoot_mask(self.joint_names),
        )
        self.leg_ids = self._joint_ids(LEG_WAIST_REGEX)
        self.arm_ids = self._joint_ids(ARM_REGEX)
        self.upper_ids = self._joint_ids(ARM_REGEX + HEAD_REGEX)
        arm_target = self.cfg.rewards.arm_ready_target
        if arm_target is not None:
            names = sorted(arm_target)
            self.arm_ready_ids = torch.tensor([self.joint_names.index(k) for k in names], device=dev, dtype=torch.long)
            self.arm_ready_q = torch.tensor([float(arm_target[k]) for k in names], device=dev)
        else:
            self.arm_ready_ids = self.arm_ids
            self.arm_ready_q = self.contract.default_q[self.arm_ids].clone()
        self.rated_torque = self._rated_torque()
        self.spread = torch.tensor(s1b.reset_joint_spread(self.joint_names), device=dev)
        self.fk = T1Kinematics()

        self.foot_ids = robot.find_bodies(list(FEET), preserve_order=True)[0]
        self.feet_sensor_order = [self.feet_contact.body_names.index(name) for name in FEET]
        self.racket_support_index = self.support_contact.body_names.index("racket_link")
        self.racket_id = robot.find_bodies("racket_link")[0][0]
        self.sweet_id = robot.find_bodies("racket_sweet_spot")[0][0]
        self.trunk_id = robot.find_bodies("Trunk")[0][0]
        self.right_hand_id = robot.find_bodies("right_hand_link")[0][0]
        self.recoil_body_ids = [self.trunk_id, self.right_hand_id]
        self.robot_weight = float(robot.root_physx_view.get_masses()[0].sum()) * abs(self.cfg.gravity_z)
        self._unit = torch.eye(3, device=dev)

        # Action contract state
        self.q_target = robot.data.default_joint_pos.clone()
        self.q_raw = self.q_target.clone()
        self.prev_q_target = self.q_target.clone()
        self.a_sent = torch.zeros((n, 23), device=dev)
        self.history = ProprioHistory(n, dev)

        # Clock, subtask, curriculum
        self.clock = torch.zeros(n, device=dev)
        self.subtask = torch.zeros(n, dtype=torch.long, device=dev)
        self.subtask_weights = torch.tensor(self.cfg.loco.subtask_weights, device=dev, dtype=torch.float)
        cur = self.cfg.curriculum
        self.curriculum_level = cur.start_level if cur.enabled else cur.max_level
        self.loco_curriculum = (
            LocoCurriculum(n, dev, cur.start_level, cur.max_level, cur.replay_prob) if cur.enabled else None
        )
        self._speed_caps = torch.tensor(cur.speed_caps, device=dev)
        self._fall_penalties = torch.tensor(cur.fall_penalties, device=dev)
        self._recoil_scales = torch.tensor(cur.recoil_scales, device=dev)
        self._push_scales = torch.tensor(cur.push_scales, device=dev)
        self._episode_recoil_scale = torch.zeros(n, device=dev)
        self._episode_push_scale = torch.zeros(n, device=dev)
        self.ema_track = 0.0
        self.ema_ready = 0.0
        self.ema_fall = 1.0
        self.level_episodes = 0
        # GPU accumulators for batched curriculum EMA updates (1 sync / 24 steps instead of ~72 / iter)
        self._cur_buf = torch.zeros(6, device=dev)  # [ep_cnt, fall_sum, track_sum, track_cnt, ready_sum, ready_cnt]

        # Command & S1b-compatible bookkeeping
        self.command_uid = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._uid_counter = torch.zeros(n, dtype=torch.long, device=dev)
        self.planned_commands = torch.zeros(n, dtype=torch.long, device=dev)
        self.issued_commands = torch.zeros(n, dtype=torch.long, device=dev)
        self.next_command_time = torch.full((n,), math.inf, device=dev)
        self.window_end = torch.full((n,), math.inf, device=dev)
        self.stand_target = torch.zeros((n, 2), device=dev)
        self.target_yaw = torch.zeros(n, device=dev)
        self.deadline = torch.zeros(n, device=dev)
        self.command_issue = torch.zeros(n, device=dev)
        self.command_budget = torch.zeros(n, device=dev)
        self.initial_distance = torch.zeros(n, device=dev)
        self.min_dist_so_far = torch.zeros(n, device=dev)
        self.recovery_command = torch.zeros(n, dtype=torch.bool, device=dev)
        self.command_scored = torch.ones(n, dtype=torch.bool, device=dev)
        self.deadline_scored = torch.ones(n, dtype=torch.bool, device=dev)
        self.deadline_ready = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stable_time = torch.zeros(n, device=dev)
        self.arrive_paid = torch.ones(n, dtype=torch.bool, device=dev)
        self.arrived_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.retarget_time = torch.full((n,), math.inf, device=dev)
        self.command_racket_failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.racket_fail_event = torch.zeros(n, dtype=torch.bool, device=dev)
        self.episode_racket_fail = torch.zeros(n, dtype=torch.bool, device=dev)
        self.command_coverage = torch.zeros(n, dtype=torch.long, device=dev)
        self.episode_evidence = torch.zeros_like(self.command_coverage)

        # Virtual upper-body swing recoil impulses (PhysX wrench, never overrides actions)
        self.recoil_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.recoil_next_t = torch.full((n,), math.inf, device=dev)
        self.recoil_end_t = torch.zeros(n, device=dev)
        self.recoil_forces = torch.zeros((n, 2, 3), device=dev)  # [Trunk, right_hand_link]
        self.recoil_torques = torch.zeros((n, 2, 3), device=dev)
        self.push_next_t = torch.full((n,), math.inf, device=dev)

        # Permanent ball/tactical placeholders (Stage 1 keeps ball_incoming, is_serve and req_stroke at 0).
        self.target_landing_court = torch.tensor((3.5, 0.0), device=dev).expand(n, 2).clone()
        self.shot_arc = torch.zeros(n, device=dev)
        self._zero_ball_p = torch.zeros((n, 3), device=dev)
        self._zero_ball_v = torch.zeros((n, 3), device=dev)
        self._zero_preview = {
            "p14": torch.zeros((n, 3), device=dev),
            "t14": torch.zeros(n, device=dev),
            "p105": torch.zeros((n, 3), device=dev),
            "v105": torch.zeros((n, 3), device=dev),
            "t105": torch.zeros(n, device=dev),
            "p075": torch.zeros((n, 3), device=dev),
            "t075": torch.zeros(n, device=dev),
            "land_p": torch.zeros((n, 3), device=dev),
            "t_land": torch.zeros(n, device=dev),
        }
        self._false_n = torch.zeros(n, dtype=torch.bool, device=dev)
        self._loco_stage_onehot = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev).expand(n, 4).clone()
        self._zero_shot_priv = torch.zeros((n, 5), device=dev)

        # Diagnostics & logging
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.non_foot_support = torch.zeros(n, dtype=torch.bool, device=dev)
        self.task_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.delay_steps = torch.zeros((n, len(DELAY_GROUPS)), device=dev)
        self.episode_sums: dict[str, torch.Tensor] = {}
        self.track_sum = torch.zeros(n, device=dev)
        self.track_count = torch.zeros(n, device=dev)
        self.clip_sum = torch.zeros(n, device=dev)
        self.clip_count = torch.zeros(n, device=dev)
        self.loco_peak_speed_ep = torch.zeros(n, device=dev)
        self.loco_move_speed_sum = torch.zeros(n, device=dev)
        self.loco_move_speed_cnt = torch.zeros(n, device=dev)
        self.arm_ready_rms_sum = torch.zeros(n, device=dev)
        self.arm_ready_rms_cnt = torch.zeros(n, device=dev)
        self.racket_sweet_z_sum = torch.zeros(n, device=dev)
        self._obs_cache: dict | None = None
        self._step_log: dict = {}
        self._init_arm_sweep(limits)

    def _init_arm_sweep(self, soft_limits: torch.Tensor) -> None:
        """Scripted right-arm takeover (be2e/arm_sweep.py); a no-op unless ``cfg.arm_sweep.enabled``."""
        n, dev, sweep = self.num_envs, self.device, self.cfg.arm_sweep
        self.arm_sweep: ArmSweep | None = None
        self.sweep_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self._sweep_live = False
        # Evaluator-only left-arm/head takeover (set_upper_sweep); never built by a training config.
        self.upper_sweep: ArmSweep | None = None
        self.upper_sweep_group: str | None = None
        self.upper_sweep_ids = torch.zeros(0, dtype=torch.long, device=dev)
        if not sweep.enabled:
            return
        self.sweep_ids = torch.tensor(
            [self.joint_names.index(k) for k in RIGHT_ARM_JOINTS], device=dev, dtype=torch.long
        )
        hub = torch.tensor([float(RW.RACKET_READY_RIGHT_ARM[k]) for k in RIGHT_ARM_JOINTS])
        soft = soft_limits[self.sweep_ids].cpu()
        lower = torch.maximum(torch.tensor(sweep.pose_lower), soft[:, 0])
        upper = torch.minimum(torch.tensor(sweep.pose_upper), soft[:, 1])
        library = build_pose_library(
            hub,
            lower,
            upper,
            num_poses=sweep.library_size,
            num_candidates=sweep.library_candidates,
            seed=sweep.library_seed,
            fk=self.fk,
        )
        self.arm_sweep = ArmSweep(
            library,
            hub,
            lower,
            upper,
            n,
            dev,
            hold_s=sweep.hold_s,
            hub_hold_s=sweep.hub_hold_s,
            move_s=sweep.move_s,
            swing_s=sweep.swing_s,
            swing_prob=sweep.swing_prob,
            hub_noise=sweep.hub_noise,
            peak_speed=sweep.peak_speed,
        )
        self._sweep_live = sweep.force or sweep.env_fraction > 0.0

    def set_arm_sweep(self, *, force: bool | None = None, env_fraction: float | None = None) -> None:
        """Change the takeover share at run time (evaluators); applies to episodes reset afterwards."""
        if self.arm_sweep is None:
            raise RuntimeError("arm_sweep.enabled must be set in the env cfg to build the sweep machinery")
        sweep = self.cfg.arm_sweep
        if force is not None:
            sweep.force = bool(force)
        if env_fraction is not None:
            sweep.env_fraction = float(env_fraction)
        self._sweep_live = sweep.force or sweep.env_fraction > 0.0
        if not self._sweep_live:
            self.sweep_env.zero_()

    def set_upper_sweep(self, group: str | None) -> None:
        """Evaluator hook: drive the ``UPPER_SWEEP_GROUPS[group]`` joints (left arm and/or head) in every episode
        reset afterwards, around the official default pose; ``None`` hands them back to the policy.

        Building the sweep draws nothing from the global RNG stream (the pose library has its own generator).
        """
        if group is None:
            self.upper_sweep, self.upper_sweep_group = None, None
            self.upper_sweep_ids = torch.zeros(0, dtype=torch.long, device=self.device)
            return
        if group not in UPPER_SWEEP_GROUPS:
            raise ValueError(f"Unknown upper sweep group {group!r}; choose from {sorted(UPPER_SWEEP_GROUPS)}")
        joints = UPPER_SWEEP_GROUPS[group]
        ids = torch.tensor([self.joint_names.index(k) for k in joints], device=self.device, dtype=torch.long)
        limits = self.robot.data.soft_joint_pos_limits[0][ids]
        self.upper_sweep = upper_body_sweep(
            joints,
            self.contract.default_q[ids],
            limits[:, 0],
            limits[:, 1],
            self.num_envs,
            self.device,
            seed=self.cfg.arm_sweep.library_seed,
            fk=self.fk,
        )
        self.upper_sweep_group = group
        self.upper_sweep_ids = ids

    def _policy_joint_mask(self) -> torch.Tensor:
        """(n, 23) float: 1 where the policy's action drives the joint, 0 for joints a sweep overrides."""
        mask = torch.ones((self.num_envs, self.cfg.action_space), device=self.device)
        if self.arm_sweep is not None:
            mask[:, self.sweep_ids] = (~self.sweep_env).float().unsqueeze(-1)
        if self.upper_sweep is not None:
            mask[:, self.upper_sweep_ids] = 0.0
        return mask

    def _apply_arm_sweep(self, action: torch.Tensor) -> torch.Tensor:
        """Replace the scripted joints' actions (right arm of takeover episodes, upper sweep) with their targets."""
        live = self.arm_sweep is not None and self._sweep_live
        if not live and self.upper_sweep is None:
            return action
        action = action.clone()
        if live:
            q_arm = self.arm_sweep.targets(self.clock)
            a_arm = (q_arm - self.contract.default_q[self.sweep_ids]) / self.contract.train_scale
            action[:, self.sweep_ids] = torch.where(self.sweep_env.unsqueeze(-1), a_arm, action[:, self.sweep_ids])
        if self.upper_sweep is not None:
            ids = self.upper_sweep_ids
            action[:, ids] = (self.upper_sweep.targets(self.clock) - self.contract.default_q[ids]) / (
                self.contract.train_scale
            )
        return action

    def _attach_action_mask(self, obs: dict) -> dict:
        # Only tasks that build the sweep carry the extra group, so every other task keeps its obs layout.
        if self.arm_sweep is not None:
            obs["action_mask"] = self._policy_joint_mask()
        return obs

    def _root_local(self) -> torch.Tensor:
        return self.robot.data.root_pos_w - self.scene.env_origins

    def _feet_force(self) -> torch.Tensor:
        return self.feet_contact.data.force_matrix_w.norm(dim=-1).amax(dim=-1)[:, self.feet_sensor_order]

    def _foot_support(self) -> torch.Tensor:
        return self._feet_force() > s1b.FOOT_FORCE_THRESHOLD

    def _racket_on_ground(self) -> torch.Tensor:
        force = self.support_contact.data.force_matrix_w[:, self.racket_support_index].norm(dim=-1).amax(dim=-1)
        return force > s1b.FOOT_FORCE_THRESHOLD

    def _yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)

    def _level_caps(self) -> torch.Tensor:
        return self._level_values(self._speed_caps)

    def _level_fall_penalty(self) -> torch.Tensor:
        return self._level_values(self._fall_penalties)

    def _level_values(self, values: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.loco_curriculum is None:
            return values[min(self.curriculum_level, len(values) - 1)]
        level = self.loco_curriculum.ep_level
        if ids is not None:
            level = level[ids]
        return values[level.clamp_max(len(values) - 1)]

    def _loco_cold_start(self, ids: torch.Tensor) -> torch.Tensor:
        if self.loco_curriculum is None:
            return torch.zeros_like(ids, dtype=torch.bool)
        return self.loco_curriculum.ep_level[ids] == 0

    # ================================================================== step
    def step(self, action: torch.Tensor):
        q_target, a_sent, q_raw = self.contract(self._apply_arm_sweep(action.to(self.device)))
        self.prev_q_target.copy_(self.q_target)
        self.q_target.copy_(q_target)
        self.q_raw.copy_(q_raw)
        self.a_sent = a_sent
        self.robot.set_joint_position_target(q_target)

        # Track clipping diagnostic against active action target envelope
        clipped = ((q_raw > self.contract.target_upper) | (q_raw < self.contract.target_lower)).float().mean(dim=-1)
        self.clip_sum += clipped
        self.clip_count += 1.0

        # Apply virtual upper-body recoil wrench pulses / standstill trunk push
        self._apply_disturbances()
        self._before_substeps()

        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for k in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._on_substep(k)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
        self._after_substeps()

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.clock += self.step_dt
        self._detect_falls()
        fallen_command_uid = self.command_uid.clone()
        self._update_task()
        self.reward_buf = self._compute_rewards()
        external_timeout = self.episode_length_buf >= self.max_episode_length - 1
        terminated, time_outs = self._episode_end_flags(external_timeout)
        self.reset_terminated.copy_(terminated)
        self.reset_time_outs.copy_(time_outs)
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        obs = self._compute_obs()
        self.extras = {
            "subtask_id": self.subtask.clone(),
            "fallen": self.fallen.clone(),
            "fallen_command_uid": fallen_command_uid,
        }
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            if self.reset_time_outs.any():
                self.extras["terminal_obs"] = {key: value.clone() for key, value in obs.items()}
            self._settle_finished_episodes(reset_ids)
            self._reset_idx(reset_ids)
            sub_obs = self._compute_obs_idx(reset_ids)
            obs["policy"][reset_ids] = sub_obs["policy"]
            obs["critic"][reset_ids] = sub_obs["critic"]
        if self.common_step_counter % 24 == 0:
            self._flush_curriculum_gpu()
        if self._step_log:
            self.extras["log"] = self._step_log
            self._step_log = {}
        self._push_history()
        obs = self._attach_action_mask(obs)
        self._obs_cache = obs
        self.obs_buf = obs
        return obs, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _before_substeps(self) -> None:
        pass

    def _on_substep(self, k: int) -> None:
        pass

    def _after_substeps(self) -> None:
        pass

    def _episode_end_flags(self, external_timeout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 window_end task_done is an unobservable random-horizon truncation; bootstrap it."""
        return episode_end_flags(self.fallen, self.task_done, external_timeout, task_done_is_terminal=False)

    # ================================================================== disturbances
    def _apply_disturbances(self):
        lcfg, dev = self.cfg.loco, self.device
        if lcfg.force_recoil_eval or lcfg.recoil_env_fraction > 0.0:
            # Fully vectorized GPU branchless recoil update (zero .any() / .nonzero() sync)
            n = self.num_envs
            start = self.recoil_env & (self.clock >= self.recoil_next_t)
            dur = lcfg.recoil_duration_s[0] + torch.rand(n, device=dev) * (
                lcfg.recoil_duration_s[1] - lcfg.recoil_duration_s[0]
            )
            gap = lcfg.recoil_interval_s[0] + torch.rand(n, device=dev) * (
                lcfg.recoil_interval_s[1] - lcfg.recoil_interval_s[0]
            )
            new_end = self.clock + dur
            self.recoil_end_t = torch.where(start, new_end, self.recoil_end_t)
            self.recoil_next_t = torch.where(start, new_end + gap, self.recoil_next_t)

            f_mag = self._episode_recoil_scale * (
                lcfg.recoil_hand_force_n[0]
                + torch.rand(n, device=dev) * (lcfg.recoil_hand_force_n[1] - lcfg.recoil_hand_force_n[0])
            )
            ang = torch.rand(n, device=dev) * (2.0 * math.pi)
            fz = torch.rand(n, device=dev) * 0.45
            f_dir = torch.stack((ang.cos(), ang.sin(), fz), dim=-1)
            f_dir = f_dir / f_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hand_f = f_mag.unsqueeze(-1) * f_dir

            t_mag = self._episode_recoil_scale * (
                lcfg.recoil_trunk_torque_nm[0]
                + torch.rand(n, device=dev) * (lcfg.recoil_trunk_torque_nm[1] - lcfg.recoil_trunk_torque_nm[0])
            )
            t_dir = torch.randn((n, 3), device=dev)
            t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            trunk_t = t_mag.unsqueeze(-1) * t_dir

            start3 = start.unsqueeze(-1)
            self.recoil_forces[:, 0] = 0.0
            self.recoil_forces[:, 1] = torch.where(start3, hand_f, self.recoil_forces[:, 1])
            self.recoil_torques[:, 0] = torch.where(start3, trunk_t, self.recoil_torques[:, 0])
            self.recoil_torques[:, 1] = 0.0

            active = (self.recoil_env & (self.clock < self.recoil_end_t)).float().view(-1, 1, 1)
            recoil_q = self.robot.data.body_link_quat_w[:, self.recoil_body_ids]
            f_body = quat_apply_inverse(recoil_q, self.recoil_forces * active)
            t_body = quat_apply_inverse(recoil_q, self.recoil_torques * active)
            self.robot.permanent_wrench_composer.set_forces_and_torques(
                forces=f_body,
                torques=t_body,
                body_ids=self.recoil_body_ids,
                is_global=False,
            )

        if lcfg.subtask_weights[SUBTASK_STAND] > 0.0:
            due = (self.subtask == SUBTASK_STAND) & (self.clock >= self.push_next_t)
            if due.any():
                ids = due.nonzero(as_tuple=False).squeeze(-1)
                m = len(ids)
                mag = self._episode_push_scale[ids] * (
                    lcfg.push_vel_mps[0] + torch.rand(m, device=dev) * (lcfg.push_vel_mps[1] - lcfg.push_vel_mps[0])
                )
                ang = torch.rand(m, device=dev) * (2.0 * math.pi)
                vel = self.robot.data.root_vel_w[ids].clone()
                vel[:, 0] += mag * ang.cos()
                vel[:, 1] += mag * ang.sin()
                self.robot.write_root_velocity_to_sim(vel, env_ids=ids)
                gap = lcfg.push_interval_s[0] + torch.rand(m, device=dev) * (
                    lcfg.push_interval_s[1] - lcfg.push_interval_s[0]
                )
                self.push_next_t[ids] = self.clock[ids] + gap

    # ================================================================== falls & tasks
    def _detect_falls(self):
        cfg = self.cfg.termination
        root_z = self._root_local()[:, 2]
        tilt = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        fall_force = self.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        support_force = self.support_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        self.fallen = (root_z < cfg.min_root_height) | (tilt > cfg.max_tilt_rad) | (fall_force > cfg.contact_force)
        self.non_foot_support = support_force > cfg.contact_force

    def _update_task(self):
        root = self._root_local()
        speed = self.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        eps = self.physics_dt * 0.1

        # Only episodes assigned retargeting at command issue can enter this path.
        retarget = (self.subtask == SUBTASK_AGILE) & (~self.command_scored) & (self.clock >= self.retarget_time - eps)
        if retarget.any():
            ids = retarget.nonzero(as_tuple=False).squeeze(-1)
            self._issue_agile_command(ids, allow_retarget=False)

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
        footwork = torch.ones_like(self.fallen)
        self.racket_fail_event, self.command_racket_failed = RW.racket_failure(
            racket_down, footwork, self.fallen, self.command_racket_failed
        )
        self.episode_racket_fail |= self.racket_fail_event

        zero = torch.zeros_like(self.stable_time)
        self.stable_time = torch.where(stable, self.stable_time + self.step_dt, zero)
        moving = ~self.command_scored
        before = self.clock <= self.deadline + eps
        self.ready_seen |= moving & before & (self.stable_time >= s1b.STABLE_HOLD - 1e-6)

        self.arrived_event = early_arrival_event(
            moving=moving,
            arrive_paid=self.arrive_paid,
            before_deadline=before,
            stable_time=self.stable_time,
            required_hold_s=self.cfg.rewards.arrive_hold_s,
            fallen=self.fallen,
            command_racket_failed=self.command_racket_failed,
        )
        self.arrive_paid |= self.arrived_event

        due = moving & (self.clock >= self.deadline - eps) & (~self.deadline_scored)
        self.deadline_ready[due] = self.stable_time[due] >= s1b.STABLE_HOLD - 1e-6
        self.deadline_scored |= due

        scored = moving & (self.clock >= self.deadline + s1b.SCORE_TAIL - eps)
        if scored.any():
            ids = scored.nonzero(as_tuple=False).squeeze(-1)
            self._score_commands(ids)
            self.command_scored[ids] = True
            last = self.issued_commands[ids] >= self.planned_commands[ids]
            is_s1b = self.subtask[ids] == SUBTASK_S1B
            hold_s1b = s1b.hold_duration(len(ids), self.device)
            hold_agile = 0.8 + torch.rand(len(ids), device=self.device) * 0.8
            hold = torch.where(is_s1b, hold_s1b, hold_agile)
            nxt = self.clock[ids] + hold
            self.next_command_time[ids] = torch.where(last, torch.full_like(nxt, math.inf), nxt)
            self.window_end[ids] = torch.where(last, nxt, torch.full_like(nxt, math.inf))

        self._reveal_commands()
        self.task_done = self.clock >= self.window_end - eps

    def _reveal_commands(self):
        eps = self.physics_dt * 0.1
        due = (self.clock >= self.next_command_time - eps) & (self.issued_commands < self.planned_commands)
        if not due.any():
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        is_s1b = self.subtask[ids] == SUBTASK_S1B
        if is_s1b.any():
            s_ids = ids[is_s1b]
            target, recovery = s1b.targets(self._root_local()[s_ids, :2], s1b.DISTANCE[1], lower=s1b.DISTANCE[0])
            self._issue_command(s_ids, target, self._yaw()[s_ids])
            self.recovery_command[s_ids] = recovery
        if (~is_s1b).any():
            a_ids = ids[~is_s1b]
            self._issue_agile_command(a_ids, allow_retarget=True)

    def _issue_agile_command(self, ids: torch.Tensor, allow_retarget: bool):
        if self.loco_curriculum is not None:
            cold = self._loco_cold_start(ids)
            if cold.any():
                self._issue_walking_command(ids[cold])
            ids = ids[~cold]
            if len(ids) == 0:
                return
        lcfg, n, dev = self.cfg.loco, len(ids), self.device
        root = self._root_local()[ids, :2]
        x_lo, x_hi, y_lo, y_hi = lcfg.agile_bounds
        d_lo, d_hi = lcfg.agile_distance
        if self.loco_curriculum is not None:
            # L1 builds the stop before L2 opens the full range and mid-motion retargets.
            short = self.loco_curriculum.ep_level[ids] == 1
            short_lo = min(max(d_lo, 0.5), d_hi)
            short_hi = max(min(d_hi, 2.5), d_lo)
            d_lo = torch.where(short, short_lo, d_lo)
            d_hi = torch.where(short, short_hi, d_hi)
        dist = d_lo + torch.rand(n, device=dev) * (d_hi - d_lo)
        ang = torch.rand(n, device=dev) * (2.0 * math.pi)
        target = root + dist.unsqueeze(-1) * torch.stack((ang.cos(), ang.sin()), dim=-1)
        target[:, 0] = target[:, 0].clamp(x_lo, x_hi)
        target[:, 1] = target[:, 1].clamp(y_lo, y_hi)

        if lcfg.agile_face_travel:
            delta = target - root
            target_yaw = torch.atan2(delta[:, 1], delta[:, 0])
        else:
            face_net = torch.rand(n, device=dev) < lcfg.agile_face_net_prob
            rand_yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
            target_yaw = torch.where(face_net, torch.zeros_like(rand_yaw), rand_yaw)
        self._issue_command(ids, target, target_yaw)

        if allow_retarget:
            will_rt = torch.rand(n, device=dev) < lcfg.agile_retarget_prob
            if self.loco_curriculum is not None:
                will_rt &= self.loco_curriculum.ep_level[ids] >= 2
            delay = lcfg.agile_retarget_delay_s[0] + torch.rand(n, device=dev) * (
                lcfg.agile_retarget_delay_s[1] - lcfg.agile_retarget_delay_s[0]
            )
            self.retarget_time[ids] = torch.where(
                will_rt, self.clock[ids] + delay, torch.full((n,), math.inf, device=dev)
            )
        else:
            self.retarget_time[ids] = math.inf

    def _issue_walking_command(self, ids: torch.Tensor) -> None:
        root = self._root_local()[ids, :2]
        x_lo, x_hi, y_lo, y_hi = self.cfg.loco.agile_bounds
        lo = root.new_tensor((x_lo, y_lo))
        hi = root.new_tensor((x_hi, y_hi))
        yaw = self._yaw()[ids]
        angle = yaw + (torch.rand_like(yaw) * 2.0 - 1.0) * (math.pi / 4.0)
        dist = 1.2 + torch.rand_like(yaw) * 2.3
        target = (root + dist.unsqueeze(-1) * torch.stack((angle.cos(), angle.sin()), dim=-1)).clamp(lo, hi)
        to_center = root.new_tensor((-3.5, 0.0)) - root
        fallback = (root + 2.2 * torch.nn.functional.normalize(to_center, dim=-1)).clamp(lo, hi)
        target = torch.where(((target - root).norm(dim=-1) < 1.0).unsqueeze(-1), fallback, target)
        delta = target - root
        self._issue_command(ids, target, torch.atan2(delta[:, 1], delta[:, 0]))
        self.command_coverage[ids] = 1 + (world_to_heading(delta, yaw)[:, 1] > 0).long()

    def _issue_command(self, ids: torch.Tensor, target: torch.Tensor, target_yaw: torch.Tensor):
        n, dev = len(ids), self.device
        distance = (target - self._root_local()[ids, :2]).norm(dim=-1)
        category = torch.multinomial(torch.tensor(s1b.BUDGET_CATEGORY_WEIGHTS, device=dev), n, True)
        budget = s1b.time_budget(distance, category, torch.rand(n, device=dev))
        if self.loco_curriculum is not None:
            # Fit the scored command into the training horizon, including the stability tail.
            l0 = self._loco_cold_start(ids)
            walk_budget = distance / self._speed_caps[0, 0] + 0.5
            budget = torch.where(l0, torch.maximum(budget, walk_budget), budget).clamp_max(5.0)
            self.command_coverage[ids] = 1 + (self.subtask[ids] == SUBTASK_S1B).long()
        self._uid_counter[ids] += 1
        self.command_uid[ids] = self._uid_counter[ids]
        self.issued_commands[ids] += 1
        self.stand_target[ids] = target
        self.target_yaw[ids] = target_yaw
        self.initial_distance[ids] = distance
        self.min_dist_so_far[ids] = distance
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
            self.recovery_command,
        ):
            buf[ids] = False
        self.stable_time[ids] = 0.0
        self.next_command_time[ids] = math.inf
        self.window_end[ids] = math.inf
        self.retarget_time[ids] = math.inf

    def _score_commands(self, ids: torch.Tensor):
        real = ids[~self.recovery_command[ids]]
        if len(real) == 0:
            return
        log = self._step_log
        ready_f = self.ready_seen[real].float()
        log["Loco/ready_rate"] = ready_f.mean()
        log["Loco/deadline_stable_rate"] = self.deadline_ready[real].float().mean()
        log["Loco/racket_fail_rate"] = self.command_racket_failed[real].float().mean()
        # Accumulate on GPU (flushed once per 24 steps, zero per-step .item() sync)
        self._cur_buf[4] += ready_f.sum()
        self._cur_buf[5] += float(len(real))
        if self.loco_curriculum is not None:
            cold = self._loco_cold_start(real)
            track = self.track_sum[real] / self.track_count[real].clamp_min(1.0)
            distance = self.initial_distance[real]
            progress = distance - self.min_dist_so_far[real]
            walking_ok = (
                (self.track_count[real] > 0)
                & (track >= self.cfg.curriculum.l0_promote_track)
                & (distance >= 0.25)
                & (progress >= self.cfg.curriculum.l0_min_progress_fraction * distance)
            )
            arrived = self.ready_seen[real]
            passed = torch.where(cold, walking_ok, arrived) & (~self.command_racket_failed[real])
            self.episode_evidence[real] = torch.where(passed, self.command_coverage[real], 0)

    # ================================================================== observations (217 / 241)
    def _get_observations(self) -> dict:
        if self._obs_cache is None:
            self._obs_cache = self._attach_action_mask(self._compute_obs())
        return self._obs_cache

    def _compute_obs_idx(self, env_ids: torch.Tensor) -> dict:
        """Compute 217/241 observations ONLY for ``env_ids`` (avoids 2x full-batch work on resets)."""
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
        critic = OL.build_critic_obs(
            actor_obs=actor,
            true_lin_vel_h=lin_vel_h,
            foot_contact=(feet_force > s1b.FOOT_FORCE_THRESHOLD).float(),
            foot_force_norm=feet_force / self.robot_weight,
            racket_ang_vel_h=world_to_heading(data.body_com_ang_vel_w[env_ids, self.racket_id], yaw),
            actuator_delays_norm=self.delay_steps[env_ids] * self.physics_dt / 0.04,
            stage_task_onehot=self._loco_stage_onehot[:m],
            shot_progress_priv=self._zero_shot_priv[:m],
        )
        return {"policy": actor, "critic": critic}

    def _compute_obs(self) -> dict:
        data = self.robot.data
        root = self._root_local()
        yaw = self._yaw()
        q_rel = data.joint_pos - self.contract.default_q
        lin_vel_h = world_to_heading(data.root_lin_vel_w, yaw)
        normal = quat_apply(data.body_link_quat_w[:, self.racket_id], self._unit[0].expand(self.num_envs, 3))
        hist = self.history.fields()
        heading_err = wrap_to_pi(self.target_yaw - yaw)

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
            # Absolute sweet-spot velocity in H-frame (plan_ac.md §3.2)
            racket_vel_h=world_to_heading(data.body_com_lin_vel_w[:, self.sweet_id], yaw),
            racket_normal_h=world_to_heading(normal, yaw),
            ball_pos_court=self._zero_ball_p,
            ball_vel_court=self._zero_ball_v,
            preview=self._zero_preview,
            home_pos_court=self.stand_target,
            home_heading_err=heading_err,
            target_landing_court=self.target_landing_court,
            shot_arc=self.shot_arc,
            ball_incoming=self._false_n,
            is_serve=self._false_n,
            req_stroke=self._false_n,
        )
        feet_force = self._feet_force()
        critic = OL.build_critic_obs(
            actor_obs=actor,
            true_lin_vel_h=lin_vel_h,
            foot_contact=(feet_force > s1b.FOOT_FORCE_THRESHOLD).float(),
            foot_force_norm=feet_force / self.robot_weight,
            racket_ang_vel_h=world_to_heading(data.body_com_ang_vel_w[:, self.racket_id], yaw),
            actuator_delays_norm=self.delay_steps * self.physics_dt / 0.04,
            stage_task_onehot=self._loco_stage_onehot,
            shot_progress_priv=self._zero_shot_priv,
        )
        return {"policy": actor, "critic": critic}

    def _push_history(self):
        self.history.push(self.robot.data.joint_pos - self.contract.default_q, self.a_sent)

    # ================================================================== rewards (plan_ac.md §4.2)
    def _compute_rewards(self) -> torch.Tensor:
        cfg, data, dt = self.cfg.rewards, self.robot.data, self.step_dt
        root = self._root_local()
        yaw = self._yaw()
        v_h = world_to_heading(data.root_lin_vel_w, yaw)[:, :2]
        w_z = data.root_ang_vel_b[:, 2]

        e_p = world_to_heading(self.stand_target - root[:, :2], yaw)
        dist = e_p.norm(dim=-1)
        caps = self._level_caps()
        cap_along = RW.directional_cap(e_p, caps)
        v_ref, v_ref_mag = RW.braking_vel_ref(e_p, cap_along, a_brake=cfg.a_brake, r_dead=cfg.r_dead)
        heading_err = wrap_to_pi(self.target_yaw - yaw)
        w_ref = (heading_err / 0.5).clamp(-1.5, 1.5)

        valid_cmd = (~self.command_racket_failed).float()
        active_move = (~self.command_scored) & (~self.command_racket_failed)

        # Upright gate: 1.0 for normal upright walking (tilt <= 10 deg), smoothly 0.0 when toppling (> 24 deg).
        # Optional travel-phase thresholds allow the forward lean that acceleration needs; inside
        # stop_radius (and after scoring) the strict global thresholds and hold_tilt still apply.
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
        at_goal = dist < cfg.stop_radius
        travel = active_move & (~at_goal) & (v_ref_mag > cfg.gait_cmd_speed)
        tilt_full = RW.phase_select(travel, cfg.upright_tilt_full, cfg.upright_tilt_full_travel)
        tilt_zero = RW.phase_select(travel, cfg.upright_tilt_zero, cfg.upright_tilt_zero_travel)
        upright_gate = (1.0 - (tilt - tilt_full) / (tilt_zero - tilt_full).clamp_min(1e-4)).clamp(0.0, 1.0)

        # Stepping gate: floor=0.40 breaks the first-step Catch-22 (immediate liftoff credit),
        # ramping smoothly to 1.0 once moving forward at fwd_gate_speed so walking strictly beats marching.
        moving_cmd = (v_ref_mag > cfg.gait_cmd_speed) | (w_ref.abs() > cfg.gait_cmd_yaw)
        u_ref = v_ref / v_ref_mag.clamp_min(1e-6).unsqueeze(-1)
        v_along = (v_h * u_ref).sum(dim=-1).clamp_min(0.0)
        move_far = (v_ref_mag > 0.20) & (~at_goal)
        fwd_frac = (v_along / cfg.fwd_gate_speed).clamp(0.0, 1.0)
        air_gate = torch.where(
            move_far, cfg.air_time_floor + (1.0 - cfg.air_time_floor) * fwd_frac, torch.ones_like(fwd_frac)
        )

        terms: dict[str, torch.Tensor] = {}
        vel_rew, track_narrow = RW.adaptive_vel_track(
            v_h,
            v_ref,
            cfg.vel_track_narrow,
            cfg.vel_track_wide,
            cfg.vel_track_lin,
            subtract_zero_baseline=cfg.subtract_zero_baseline,
            sigma_narrow_frac=cfg.vel_sigma_narrow_frac,
            sigma_narrow_min=cfg.vel_sigma_narrow_min,
        )
        terms["vel_track"] = upright_gate * vel_rew

        stall_frac = (1.0 - v_along / cfg.stall_speed_thresh).clamp(0.0, 1.0)
        terms["stall_penalty"] = cfg.stall_penalty * move_far.float() * stall_frac

        yaw_err_sq = (w_z - w_ref).square()
        terms["yaw_track"] = upright_gate * (
            cfg.yaw_track_narrow * RW.gauss(yaw_err_sq, 0.5) + cfg.yaw_track_wide * RW.gauss(yaw_err_sq, 1.0)
        )

        # Gait shaping (off inside stop_radius; 40% floor on liftoff -> 100% when walking forward)
        gait = (moving_cmd & (~at_goal)).float()
        touchdown = self.feet_contact.compute_first_contact(self.step_dt)[:, self.feet_sensor_order]
        air = self.feet_contact.data.last_air_time[:, self.feet_sensor_order]
        low_t, high_t = cfg.air_time_target
        score = (air / low_t).clamp(0.0, 1.0) - ((air - high_t) / high_t).clamp(0.0, 1.0)
        score = torch.where(air > cfg.air_time_min, score, torch.zeros_like(score))
        air_event = upright_gate * air_gate * gait * (touchdown.float() * score).sum(-1)

        support = self._foot_support()
        foot_pos = data.body_link_pos_w[:, self.foot_ids]
        foot_vel = data.body_com_lin_vel_w[:, self.foot_ids]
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

        # Smooth global goto_pos (NO 0.25 m step cliff)
        terms["goto_pos"] = cfg.goto_pos * valid_cmd * RW.gauss(dist.square(), cfg.goto_pos_sigma)

        # Foot-only gated stillness inside stop_radius (and standstill holds)
        foot_only = (support.any(-1) & (~self.non_foot_support)).float()
        still_gate = at_goal.float() * foot_only * valid_cmd
        terms["stop_speed"] = cfg.stop_speed * still_gate * RW.gauss(v_h.square().sum(-1), cfg.stop_speed_sigma)
        ang_sq = data.root_ang_vel_w.square().sum(-1)
        terms["stop_ang_vel"] = cfg.stop_ang_vel * still_gate * RW.gauss(ang_sq, cfg.stop_ang_sigma)
        terms["hold_tilt"] = cfg.hold_tilt * still_gate * RW.gauss(tilt.square(), cfg.hold_tilt_sigma)
        terms["stop_heading"] = (
            cfg.stop_heading * still_gate * RW.gauss((1.0 - torch.cos(heading_err)).square(), cfg.stop_heading_sigma)
        )

        # Arm ready posture: default Stage 1 uses a gentle narrow bell around default_q on non-recoil envs;
        # Stage 1.5 (arm_ready_target set) uses a wide+narrow bell on the right arm so the official hanging
        # start keeps a strong lift gradient, pausing only during active recoil impulses.
        arm_err = (data.joint_pos[:, self.arm_ready_ids] - self.arm_ready_q).square().mean(-1)
        if cfg.arm_ready_sigma_wide is not None:
            arm_kern = RW.racket_ready_kernel(arm_err, sigma=cfg.arm_ready_sigma, sigma_wide=cfg.arm_ready_sigma_wide)
        else:
            arm_kern = RW.gauss(arm_err, cfg.arm_ready_sigma)
        if cfg.arm_ready_target is not None:
            arm_gate = (~(self.recoil_env & (self.clock < self.recoil_end_t))).float()
        else:
            arm_gate = (~self.recoil_env).float()
        # Arm-sweep episodes: the environment drives the right arm, so its posture is not the policy's doing. Either
        # drop the term there (original) or pay its full value, so a sweep episode is not worth less than a plain one.
        if self.cfg.arm_sweep.full_arm_ready:
            arm_kern = torch.where(self.sweep_env, torch.ones_like(arm_kern), arm_kern)
            own_arm = torch.ones_like(arm_kern)
        else:
            own_arm = (~self.sweep_env).float()
        terms["arm_ready"] = cfg.arm_ready * upright_gate * arm_gate * own_arm * arm_kern

        # Physical regularization + Option 1 OOB pullback
        own_joint = self._policy_joint_mask() if self.arm_sweep is not None else None
        gravity_w = RW.phase_select(travel, cfg.gravity_xy, cfg.gravity_xy_travel)
        terms["gravity_xy"] = gravity_w * data.projected_gravity_b[:, :2].square().sum(-1)
        terms["root_height"] = cfg.root_height * (root[:, 2] - cfg.root_height_nominal).square()
        terms["action_oob"] = cfg.action_oob * self.contract.oob_penalty(self.q_raw, self.q_target)
        torque_sq = (data.applied_torque / self.rated_torque).square()
        dq = (self.q_target - self.prev_q_target) / dt
        if own_joint is not None:
            torque_sq = torque_sq * own_joint
            dq = dq * own_joint
        terms["torque"] = cfg.torque * torque_sq.mean(-1)
        terms["action_rate_legs"] = cfg.action_rate_legs * (
            dq[:, self.leg_ids] / cfg.action_rate_legs_scale
        ).square().mean(-1)
        terms["action_rate_arms"] = cfg.action_rate_arms * (
            dq[:, self.upper_ids] / cfg.action_rate_arms_scale
        ).square().mean(-1)
        normal_force = self.feet_contact.data.force_matrix_w[..., 2].abs().amax(-1)[:, self.feet_sensor_order]
        loaded = normal_force > cfg.foot_slip_force_frac * self.robot_weight
        slip = (foot_vel[..., :2].norm(dim=-1) / cfg.foot_slip_scale).square() * loaded
        terms["foot_slip"] = cfg.foot_slip * slip.mean(-1)
        limit_sq = self.contract.soft_limit_excess(data.joint_pos).square()
        if own_joint is not None:
            limit_sq = limit_sq * own_joint
        terms["soft_limit"] = cfg.soft_limit * limit_sq.mean(-1)
        terms["non_foot_support"] = cfg.non_foot_support * self.non_foot_support.float()

        # One-shot / event rewards (not scaled by dt; progress gated by upright_gate to block face-plant dives)
        prog_ev, self.min_dist_so_far = RW.best_distance_progress(
            dist, self.min_dist_so_far, active_move, weight_per_meter=cfg.progress_best
        )
        prog_ev = upright_gate * prog_ev
        t_ref = s1b.motion_reference(self.initial_distance)
        t_elapsed = (self.clock - self.command_issue).clamp_min(0.2)
        arrive_ev = RW.early_arrival_bonus(
            self.arrived_event, t_ref, t_elapsed, base_bonus=cfg.arrive_base, speed_bonus=cfg.arrive_speed_bonus
        )
        events = {
            "progress_best": prog_ev,
            "early_arrive": arrive_ev,
            "feet_air_time": cfg.feet_air_time * air_event,
            "racket_fail": cfg.racket_fail * self.racket_fail_event.float(),
            "fall": self._level_fall_penalty() * self.fallen.float(),
        }

        scaled = {k: v * dt for k, v in terms.items()}
        reward = sum(scaled.values()) + sum(events.values())
        for name, val in {**scaled, **events}.items():
            self.episode_sums.setdefault(name, torch.zeros(self.num_envs, device=self.device))
            self.episode_sums[name] += val
        tracking = moving_cmd if self.loco_curriculum is None else active_move & (v_ref_mag > cfg.gait_cmd_speed)
        self.track_sum += upright_gate * track_narrow * tracking.float()
        self.track_count += tracking.float()
        spd_xy = data.root_lin_vel_w[:, :2].norm(dim=-1)
        self.loco_peak_speed_ep = torch.maximum(self.loco_peak_speed_ep, spd_xy)
        far_move = (dist > 0.60) & (~self.fallen)
        self.loco_move_speed_sum += spd_xy * far_move.float()
        self.loco_move_speed_cnt += far_move.float()
        if cfg.arm_ready_target is not None:
            alive = (~self.fallen).float() * own_arm
            self.arm_ready_rms_sum += arm_err.sqrt() * alive
            self.arm_ready_rms_cnt += alive
            sweet_z = data.body_link_pos_w[:, self.sweet_id, 2] - self.scene.env_origins[:, 2]
            self.racket_sweet_z_sum += sweet_z * alive
        return reward

    # ================================================================== reset
    def _settle_finished_episodes(self, ids: torch.Tensor) -> None:
        if self.loco_curriculum is not None:
            self._step_log.update(
                self.loco_curriculum.settle(
                    ids,
                    self.episode_evidence[ids],
                    moving=self.planned_commands[ids] > 0,
                    clean=~self.fallen[ids] & ~self.episode_racket_fail[ids],
                )
            )

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._log_episodes(env_ids)
        super()._reset_idx(env_ids)
        self.fallen[env_ids] = False
        self.non_foot_support[env_ids] = False
        if self.loco_curriculum is not None:
            self.loco_curriculum.sample(env_ids)
        subtask = torch.multinomial(self.subtask_weights, len(env_ids), replacement=True)
        self.subtask[env_ids] = torch.where(self._loco_cold_start(env_ids), SUBTASK_AGILE, subtask)
        self._sample_delays(env_ids)
        self._reset_robot(env_ids)
        self._park_ball(env_ids)
        self._reset_task_state(env_ids)
        self._reset_arm_sweep(env_ids)
        q_rel = self.robot.data.joint_pos[env_ids] - self.contract.default_q
        self.a_sent[env_ids] = 0.0
        self.history.reset(env_ids, q_rel, torch.zeros_like(q_rel))
        self._obs_cache = None

    def _reset_arm_sweep(self, env_ids: torch.Tensor) -> None:
        # Draw nothing unless some episode can be taken over, so plain evaluation keeps its frozen RNG stream.
        if self.upper_sweep is not None:
            self.upper_sweep.reset(env_ids, self.robot.data.joint_pos[env_ids][:, self.upper_sweep_ids])
        if self.arm_sweep is None or not self._sweep_live:
            return
        sweep = self.cfg.arm_sweep
        if sweep.force:
            self.sweep_env[env_ids] = True
        else:
            self.sweep_env[env_ids] = torch.rand(len(env_ids), device=self.device) < sweep.env_fraction
        self.arm_sweep.reset(env_ids, self.robot.data.joint_pos[env_ids][:, self.sweep_ids])

    def _sample_delays(
        self, env_ids: torch.Tensor, *, generator: torch.Generator | None = None, rows: torch.Tensor | None = None
    ):
        cur = self.cfg.curriculum
        lo, hi = (int(round(v / self.physics_dt)) for v in self.cfg.delay_s)
        ladder = self.loco_curriculum
        for idx, name in enumerate(DELAY_GROUPS):
            actuator = self.robot.actuators.get(name)
            if actuator is None:
                continue
            if ladder is None:
                lags = torch.randint(
                    lo, hi + 1, (len(env_ids),), device=self.device, dtype=torch.int, generator=generator
                )
            else:
                level = ladder.ep_level[env_ids]
                fixed = round(cur.fixed_delay_s / self.physics_dt)
                low = torch.where(level == 0, fixed, lo)
                high = torch.where(level == 0, fixed, torch.where(level == 1, (lo + hi) // 2, hi))
                draw = torch.rand(len(env_ids), device=self.device, generator=generator)
                lags = (low + (draw * (high - low + 1)).floor()).int()
            if rows is not None:
                lags = lags[rows]
            actuator.positions_delay_buffer.set_time_lag(lags, env_ids)
            if getattr(actuator.cfg, "delay_vel_effort", True):
                actuator.velocities_delay_buffer.set_time_lag(lags, env_ids)
                actuator.efforts_delay_buffer.set_time_lag(lags, env_ids)
            self.delay_steps[env_ids, idx] = lags.float()

    def _reset_robot(self, env_ids: torch.Tensor):
        n, dev = len(env_ids), self.device
        joints = self.robot.data.default_joint_pos[env_ids].clone()
        joints += (torch.rand_like(joints) * 2.0 - 1.0) * self.spread * s1b.POSE_SCALE
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        roll, pitch = ((torch.rand(n, device=dev) * 2.0 - 1.0) * 0.01 for _ in range(2))
        yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * s1b.YAW_RANGE
        position, _ = s1b.points(n, dev)
        state = self.robot.data.default_root_state[env_ids].clone()
        state[:, :2] = position + self.scene.env_origins[env_ids, :2]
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
        # Clear any active external recoil wrenches for reset envs
        self.recoil_forces[env_ids] = 0.0
        self.recoil_torques[env_ids] = 0.0
        self.recoil_end_t[env_ids] = 0.0
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            forces=self.recoil_forces[env_ids],
            torques=self.recoil_torques[env_ids],
            body_ids=self.recoil_body_ids,
            env_ids=env_ids,
            is_global=False,
        )

    def _park_ball(self, env_ids: torch.Tensor):
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, :3] = torch.tensor(self.cfg.shuttle_park_local, device=self.device) + self.scene.env_origins[env_ids]
        state[:, 3] = 1.0
        self.shuttle.write_root_state_to_sim(state, env_ids=env_ids)

    def _reset_task_state(self, env_ids: torch.Tensor):
        n, dev = len(env_ids), self.device
        sub = self.subtask[env_ids]
        self.clock[env_ids] = 0.0
        self.stand_target[env_ids] = self._root_local()[env_ids, :2]
        self.target_yaw[env_ids] = self._yaw()[env_ids]
        self.initial_distance[env_ids] = 0.0
        self.min_dist_so_far[env_ids] = 0.0
        for buf in (self.command_scored, self.deadline_scored, self.arrive_paid):
            buf[env_ids] = True
        for buf in (
            self.ready_seen,
            self.deadline_ready,
            self.recovery_command,
            self.task_done,
            self.arrived_event,
            self.command_racket_failed,
            self.racket_fail_event,
            self.episode_racket_fail,
        ):
            buf[env_ids] = False
        self.deadline[env_ids] = 0.0
        self.stable_time[env_ids] = 0.0
        self.issued_commands[env_ids] = 0
        self.planned_commands[env_ids] = 0
        self.next_command_time[env_ids] = math.inf
        self.window_end[env_ids] = math.inf
        self.retarget_time[env_ids] = math.inf
        self.track_sum[env_ids] = 0.0
        self.track_count[env_ids] = 0.0
        self.episode_evidence[env_ids] = 0
        self.clip_sum[env_ids] = 0.0
        self.clip_count[env_ids] = 0.0
        self.loco_peak_speed_ep[env_ids] = 0.0
        self.loco_move_speed_sum[env_ids] = 0.0
        self.loco_move_speed_cnt[env_ids] = 0.0
        self.arm_ready_rms_sum[env_ids] = 0.0
        self.arm_ready_rms_cnt[env_ids] = 0.0
        self.racket_sweet_z_sum[env_ids] = 0.0

        # Recoil env assignment
        lcfg = self.cfg.loco
        self._episode_recoil_scale[env_ids] = (
            1.0 if lcfg.force_recoil_eval else self._level_values(self._recoil_scales, env_ids)
        )
        self._episode_push_scale[env_ids] = self._level_values(self._push_scales, env_ids)
        if lcfg.force_recoil_eval:
            self.recoil_env[env_ids] = True
        else:
            self.recoil_env[env_ids] = torch.rand(n, device=dev) < lcfg.recoil_env_fraction
        self.recoil_env[env_ids] &= self._episode_recoil_scale[env_ids] > 0
        r_delay = 0.5 + torch.rand(n, device=dev) * (lcfg.recoil_interval_s[1] - 0.5)
        self.recoil_next_t[env_ids] = torch.where(
            self.recoil_env[env_ids], r_delay, torch.full((n,), math.inf, device=dev)
        )
        p_delay = lcfg.push_interval_s[0] + torch.rand(n, device=dev) * (
            lcfg.push_interval_s[1] - lcfg.push_interval_s[0]
        )
        pushes = (sub == SUBTASK_STAND) & (self._episode_push_scale[env_ids] > 0)
        self.push_next_t[env_ids] = torch.where(pushes, p_delay, torch.full((n,), math.inf, device=dev))

        # S1b schedule
        is_s1b = sub == SUBTASK_S1B
        if is_s1b.any():
            ids = env_ids[is_s1b]
            active = torch.rand(len(ids), device=dev) >= s1b.INACTIVE_FRACTION
            commands = s1b.COMMANDS_PER_EPISODE if self.loco_curriculum is None else 1
            self.planned_commands[ids] = active.long() * commands
            lo, hi = s1b.FIRST_COMMAND_DELAY
            first = lo + torch.rand(len(ids), device=dev) * (hi - lo)
            inf = torch.full_like(first, math.inf)
            self.next_command_time[ids] = torch.where(active, first, inf)
            self.window_end[ids] = torch.where(active, inf, s1b.hold_duration(len(ids), dev))

        # Agile schedule: immediate command at L0; short delay at L1+
        is_agile = sub == SUBTASK_AGILE
        if is_agile.any():
            ids = env_ids[is_agile]
            self.planned_commands[ids] = 2 if self.loco_curriculum is None else 1
            self.next_command_time[ids] = 0.1 + torch.rand(len(ids), device=dev) * 0.4
            cold_ids = ids[self._loco_cold_start(ids)]
            if len(cold_ids):
                self._issue_walking_command(cold_ids)

        # Standstill schedule: hold in place for full episode
        is_stand = sub == SUBTASK_STAND
        if is_stand.any():
            ids = env_ids[is_stand]
            self.planned_commands[ids] = 0

    def _log_episodes(self, env_ids: torch.Tensor):
        ran = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(ran) == 0:
            for val in self.episode_sums.values():
                val[env_ids] = 0.0
            return
        log = self._step_log
        for name, val in self.episode_sums.items():
            log[f"Episode_Reward/{name}"] = val[ran].mean() / self.max_episode_length_s
            val[env_ids] = 0.0
        fell = self.fallen[ran].float()
        log["Episode_Termination/fall"] = fell.mean()
        log["Episode_Termination/task_done"] = self.task_done[ran].float().mean()
        for sid, name in enumerate(SUBTASK_NAMES):
            m = self.subtask[ran] == sid
            if m.any():
                log[f"Subtask/{name}/fall_rate"] = fell[m].mean()
                log[f"Subtask/{name}/racket_fail_rate"] = self.episode_racket_fail[ran][m].float().mean()
        counts = self.clip_count[ran].clamp_min(1.0)
        log["Diag/action_clip_rate"] = (self.clip_sum[ran] / counts).mean()
        log["Diag/peak_speed_mps"] = self.loco_peak_speed_ep[ran].mean()
        log["Diag/peak_speed_p90"] = torch.quantile(self.loco_peak_speed_ep[ran], 0.90)
        has_mv = self.loco_move_speed_cnt[ran] > 0.5
        if has_mv.any():
            log["Diag/move_speed_mps"] = (
                self.loco_move_speed_sum[ran][has_mv] / self.loco_move_speed_cnt[ran][has_mv]
            ).mean()
        if self.cfg.rewards.arm_ready_target is not None:
            has_arm = self.arm_ready_rms_cnt[ran] > 0.5
            if has_arm.any():
                cnt_arm = self.arm_ready_rms_cnt[ran][has_arm]
                log["Loco/right_arm_ready_rms"] = (self.arm_ready_rms_sum[ran][has_arm] / cnt_arm).mean()
                log["Loco/racket_sweet_z"] = (self.racket_sweet_z_sum[ran][has_arm] / cnt_arm).mean()

        t_cnt = self.track_count[ran]
        has = t_cnt > 0
        t_ratios = torch.where(has, self.track_sum[ran] / t_cnt.clamp_min(1.0), torch.zeros_like(t_cnt))
        n_has = has.float().sum()
        if self.arm_sweep is not None and self._sweep_live:
            swept = self.sweep_env[ran]
            log["ArmSweep/episode_fraction"] = swept.float().mean()
            for tag, group in (("swept", swept), ("own_arm", ~swept)):
                if group.any():
                    log[f"ArmSweep/{tag}_fall_rate"] = fell[group].mean()
                    tracked = group & has
                    if tracked.any():
                        log[f"ArmSweep/{tag}_track_kernel"] = t_ratios[tracked].mean()
        log["Loco/track_kernel"] = torch.where(
            n_has > 0, t_ratios.sum() / n_has.clamp_min(1.0), torch.tensor(self.ema_track, device=self.device)
        )
        # Accumulate on GPU; curriculum EMA flushes once per 24 steps (zero per-step .item() sync)
        self._cur_buf[0] += float(len(ran))
        self._cur_buf[1] += fell.sum()
        self._cur_buf[2] += t_ratios.sum()
        self._cur_buf[3] += n_has
        if self.loco_curriculum is None:
            log["Curriculum/level"] = torch.tensor(float(self.curriculum_level))
        log["Curriculum/ema_track"] = torch.tensor(self.ema_track)
        log["Curriculum/ema_ready"] = torch.tensor(self.ema_ready)
        log["Curriculum/ema_fall"] = torch.tensor(self.ema_fall)

    def _flush_curriculum_gpu(self):
        cur = self.cfg.curriculum
        if not cur.enabled:
            self._cur_buf.zero_()
            return
        vals = self._cur_buf.tolist()
        self._cur_buf.zero_()
        ep_cnt, fall_sum, track_sum, track_cnt, ready_sum, ready_cnt = vals
        if ready_cnt > 0.5:
            r_alpha = 1.0 - (1.0 - cur.ema) ** max(ready_cnt / 64.0, 1.0)
            self.ema_ready += r_alpha * (ready_sum / ready_cnt - self.ema_ready)
        if ep_cnt > 0.5:
            track = track_sum / track_cnt if track_cnt > 0.5 else self.ema_track
            fall = fall_sum / ep_cnt
            alpha = 1.0 - (1.0 - cur.ema) ** max(ep_cnt / 64.0, 1.0)
            self.ema_track += alpha * (track - self.ema_track)
            self.ema_fall += alpha * (fall - self.ema_fall)
            self.level_episodes += int(ep_cnt)

    # ------------------------------------------------------------ curriculum persistence
    def curriculum_state_dict(self) -> dict[str, object]:
        """Save per-environment training state and compatibility fields."""
        state = curriculum_state.snapshot(self, curriculum_state.LOCO_CURRICULUM_SCALARS)
        if self.loco_curriculum is not None:
            state[LOCO_CURRICULUM_KEY] = self.loco_curriculum.state_dict()
        return state

    def load_curriculum_state(self, state: dict[str, object], *, allow_resize: bool = False) -> None:
        """Restore active training state and migrate old global levels when present."""
        cur = self.cfg.curriculum
        values = curriculum_state.restore(
            state,
            scalar_keys=curriculum_state.LOCO_CURRICULUM_SCALARS,
            num_envs=self.num_envs,
            allow_resize=allow_resize,
            max_level=cur.max_level if cur.enabled else None,
        )
        for key, value in values.items():
            setattr(self, key, value)
        self.restore_loco_levels(state, allow_resize=allow_resize)

    def restore_loco_levels(self, state: dict[str, object], *, allow_resize: bool = False, transfer: bool = False):
        ladder = self.loco_curriculum
        if ladder is None:
            if LOCO_CURRICULUM_KEY in state:
                raise ValueError("Per-environment Stage 1 checkpoint requires a Stage 1 training task")
            return
        if LOCO_CURRICULUM_KEY in state:
            ladder.load_state_dict(state[LOCO_CURRICULUM_KEY], allow_resize=allow_resize, transfer=transfer)
        elif "curriculum_level" in state:
            level = max(0, min(ladder.max_level, int(state["curriculum_level"])))
            ladder.seed_levels(level, level - 1)
