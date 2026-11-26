"""Stage 1 locomotion & shared scene/termination configurations for the clean-sheet T1 be2e pipeline."""

from __future__ import annotations

import dataclasses

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.assets.robots.booster import BOOSTER_T1_CFG
from badmintonlab_game.be2e.actuator_delay import apply_delay_bounds
from badmintonlab_game.be2e.obs_layout import ACTOR_DIM, CRITIC_DIM
from badmintonlab_game.be2e.rewards import RACKET_READY_RIGHT_ARM
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, DECIMATION, NUM_JOINTS, PHYSICS_DT
from badmintonlab_game.tasks.manager_based.badmintonlab_game.badminton_scene_cfg import (
    DualAgentSceneCfg,
    _racket_sensor,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import spawn_urdf_with_racket_material

from .contact_sensor import Be2eContactSensor

_OFFICIAL_SCENE = DualAgentSceneCfg(num_envs=1, env_spacing=15.0)
_GROUND_PRIM = _racket_sensor(0, ground=True).filter_prim_paths_expr[0]
_SHUTTLE_PRIM = "{ENV_REGEX_NS}/Shuttle"
_ROBOT_PRIM = "{ENV_REGEX_NS}/Robot0"

FALL_BODIES = ("Trunk", "H1", "H2", "Waist", "Hip_.*")
SUPPORT_BODIES = ("AL.*", "AR.*", "left_hand_link", "right_hand_link", "racket_link", "Shank_.*")

# Stage 1 locomotion subtasks
SUBTASK_AGILE = 0
SUBTASK_S1B = 1
SUBTASK_STAND = 2
SUBTASK_NAMES = ("agile", "s1b", "stand")

# Stage 2 hitting subtasks (exact order of Critic stage_task_onehot)
HIT_LOCO = 0
HIT_SERVE = 1
HIT_RECEIVE = 2
HIT_RALLY = 3
HIT_TASK_NAMES = ("loco", "serve", "receive", "rally")


def _bodies_sensor(bodies: tuple[str, ...], history: int, target: str, air_time: bool = False) -> ContactSensorCfg:
    return ContactSensorCfg(
        class_type=Be2eContactSensor,
        prim_path=f"{_ROBOT_PRIM}/({'|'.join(bodies)})",
        history_length=history,
        track_air_time=air_time,
        force_threshold=1.0,
        filter_prim_paths_expr=[target],
    )


@configclass
class T1Be2eSceneCfg(InteractiveSceneCfg):
    """Single-robot T1 scene matching the official dual-agent robot, shuttle and court geometry."""

    terrain = _OFFICIAL_SCENE.terrain
    robot = BOOSTER_T1_CFG.replace(prim_path=_ROBOT_PRIM)
    shuttle = _OFFICIAL_SCENE.shuttle
    racket_contact = ContactSensorCfg(
        class_type=Be2eContactSensor,
        prim_path=f"{_ROBOT_PRIM}/racket_link",
        history_length=DECIMATION,
        track_air_time=False,
        force_threshold=1.0,
        filter_prim_paths_expr=[_SHUTTLE_PRIM],
    )
    feet_contact = _bodies_sensor(("left_foot_link", "right_foot_link"), DECIMATION, _GROUND_PRIM, air_time=True)
    fall_contact = _bodies_sensor(FALL_BODIES, DECIMATION, _GROUND_PRIM)
    support_contact = _bodies_sensor(SUPPORT_BODIES, DECIMATION, _GROUND_PRIM)
    dome_light = _OFFICIAL_SCENE.dome_light

    def __post_init__(self):
        super().__post_init__()
        self.robot.spawn = dataclasses.replace(
            self.robot.spawn, merge_fixed_joints=False, func=spawn_urdf_with_racket_material
        )
        # Share shuttle physics/visual materials globally across all cloned envs (unlocks >65,535 PhysX material cap)
        self.shuttle = dataclasses.replace(
            self.shuttle,
            spawn=dataclasses.replace(
                self.shuttle.spawn,
                physics_material_path="/World/PhysicsMaterials/shuttle",
                visual_material_path="/World/Looks/shuttle",
            ),
        )


@configclass
class TerminationCfg:
    min_root_height: float = 0.40
    max_tilt_rad: float = 1.0
    contact_force: float = 3.0


@configclass
class Be2eLocoCurriculumCfg:
    """Stage 1 progresses from walking through controlled stops to full-speed robustness."""

    enabled: bool = True
    start_level: int = 0
    max_level: int = 2
    speed_caps: tuple[tuple[float, float, float], ...] = (
        (0.85, 0.55, 0.45),
        (2.0, 1.5, 1.3),
        (2.8, 2.2, 2.0),
    )
    fall_penalties: tuple[float, ...] = (-2.5, -5.0, -8.0)
    recoil_scales: tuple[float, ...] = (0.0, 0.5, 1.0)
    push_scales: tuple[float, ...] = (0.0, 0.6, 1.0)
    fixed_delay_s: float = 0.010
    replay_prob: float = 0.15
    ema: float = 0.02
    l0_promote_track: float = 0.50
    l0_min_progress_fraction: float = 0.50


@configclass
class Be2eLocoTaskCfg:
    """Stage 1 task sampling and disturbance settings (plan_ac.md §4.1)."""

    subtask_weights: tuple[float, float, float] = (0.55, 0.25, 0.20)
    agile_bounds: tuple[float, float, float, float] = (-6.4, -0.5, -2.44, 2.44)
    agile_distance: tuple[float, float] = (0.1, 4.0)
    agile_retarget_prob: float = 0.30
    agile_retarget_delay_s: tuple[float, float] = (0.5, 1.2)
    agile_face_net_prob: float = 0.50
    agile_face_travel: bool = False
    recoil_env_fraction: float = 0.50
    recoil_interval_s: tuple[float, float] = (1.5, 2.5)
    recoil_duration_s: tuple[float, float] = (0.15, 0.25)
    recoil_hand_force_n: tuple[float, float] = (8.0, 20.0)
    recoil_trunk_torque_nm: tuple[float, float] = (4.0, 10.0)
    push_interval_s: tuple[float, float] = (2.0, 3.5)
    push_vel_mps: tuple[float, float] = (0.2, 0.5)
    force_recoil_eval: bool = False


@configclass
class Be2eArmSweepCfg:
    """Scripted right-arm takeover (be2e/arm_sweep.py) so the footwork trains under moving-arm states.

    In ``env_fraction`` of episodes (all of them with ``force``) the environment drives the four right-arm
    joints hub <-> library pose instead of the policy, and the ``action_mask`` observation group drops those
    policy outputs from the PPO ratio. ``enabled`` alone builds the machinery without taking over any arm, so
    evaluators can switch it on later without disturbing the global RNG stream of a plain pass.
    """

    enabled: bool = False
    env_fraction: float = 0.0
    force: bool = False
    library_size: int = 512
    library_candidates: int = 30000
    library_seed: int = 7
    # Sampling box (rad) in RIGHT_ARM_JOINTS order: shoulder pitch, shoulder roll, elbow pitch, elbow yaw.
    pose_lower: tuple[float, float, float, float] = (-2.6, 0.10, -2.0, -1.4)
    pose_upper: tuple[float, float, float, float] = (0.9, 1.49, 1.0, 1.9)
    hold_s: tuple[float, float] = (0.0, 0.4)
    hub_hold_s: tuple[float, float] = (0.1, 0.8)
    move_s: tuple[float, float] = (0.3, 0.8)
    swing_s: tuple[float, float] = (0.10, 0.20)
    swing_prob: float = 0.4
    hub_noise: float = 0.15
    peak_speed: float = 20.0
    full_arm_ready: bool = False
    """Pay sweep episodes the full ``arm_ready`` reward (kernel = 1) instead of zero, so taking over the arm does not
    lower the return of the footwork it is training. Off keeps the original (ready_v2) reward."""


@configclass
class Be2eLocoRewardCfg:
    """Stage 1 pure-additive reward weights (plan_ac.md §4.2)."""

    a_brake: float = 2.8
    r_dead: float = 0.07
    vel_track_narrow: float = 3.5
    vel_track_wide: float = 1.5
    vel_track_lin: float = 1.2
    vel_sigma_narrow_frac: float = 0.20
    vel_sigma_narrow_min: float = 0.22
    subtract_zero_baseline: bool = False
    fwd_gate_speed: float = 0.35
    air_time_floor: float = 0.40
    upright_tilt_full: float = 0.18
    upright_tilt_zero: float = 0.42
    # Travel-phase (moving command, outside stop_radius) overrides; None keeps the global value.
    # Accelerating at ~2 m/s^2 needs ~11 deg of forward lean, past the 10.3 deg upright_tilt_full.
    upright_tilt_full_travel: float | None = None
    upright_tilt_zero_travel: float | None = None
    gravity_xy_travel: float | None = None
    stall_penalty: float = 0.0
    stall_speed_thresh: float = 0.25
    progress_best: float = 2.5
    yaw_track_narrow: float = 1.0
    yaw_track_wide: float = 0.3
    feet_air_time: float = 1.2
    air_time_target: tuple[float, float] = (0.24, 0.35)
    air_time_min: float = 0.05
    foot_clearance: float = -0.4
    clearance_band: tuple[float, float] = (0.06, 0.14)
    both_feet_air: float = -0.25
    gait_cmd_speed: float = 0.1
    gait_cmd_yaw: float = 0.2
    goto_pos: float = 1.5
    goto_pos_sigma: float = 0.35
    stop_radius: float = 0.24
    stop_speed: float = 2.0
    stop_speed_sigma: float = 0.18
    stop_ang_vel: float = 1.5
    stop_ang_sigma: float = 0.45
    hold_tilt: float = 1.0
    hold_tilt_sigma: float = 0.12
    stop_heading: float = 0.5
    stop_heading_sigma: float = 0.25
    arrive_hold_s: float = 0.30
    arrive_base: float = 2.0
    arrive_speed_bonus: float = 4.0
    arm_ready: float = 0.2
    arm_ready_sigma: float = 0.30
    arm_ready_sigma_wide: float | None = None
    arm_ready_target: dict[str, float] | None = None
    action_oob: float = -2.0
    racket_fail: float = -2.0
    gravity_xy: float = -2.0
    root_height: float = -0.8
    root_height_nominal: float = 0.63
    torque: float = -0.02
    action_rate_legs: float = -0.01
    action_rate_legs_scale: float = 6.5
    action_rate_arms: float = -0.002
    action_rate_arms_scale: float = 15.0
    foot_slip: float = -0.05
    foot_slip_scale: float = 0.2
    foot_slip_force_frac: float = 0.05
    soft_limit: float = -0.5
    non_foot_support: float = -0.3


@configclass
class T1Be2eLocoEnvCfg(DirectRLEnvCfg):
    """Stage 1: Agile omnidirectional locomotion + virtual upper-body recoil robustness."""

    decimation = DECIMATION
    episode_length_s = 8.0
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )
    scene: T1Be2eSceneCfg = T1Be2eSceneCfg(num_envs=32768, env_spacing=15.0, replicate_physics=True)
    court: BadmintonCourtCfg = BadmintonCourtCfg()

    action_space = NUM_JOINTS
    observation_space = ACTOR_DIM
    state_space = CRITIC_DIM

    train_action_scale: float = 0.5
    action_target_overshoot_scale: float = 0.0  # >0 unlocks PD torque overshoot (matching official eval-play clip=None)
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S
    gravity_z: float = -9.81
    shuttle_mass: float = 0.00519
    shuttle_drag_k: float = 0.00110
    hit_contact_threshold: float = 1.0
    shuttle_park_local: tuple[float, float, float] = (5.5, 4.0, 3.0)

    curriculum: Be2eLocoCurriculumCfg = Be2eLocoCurriculumCfg()
    loco: Be2eLocoTaskCfg = Be2eLocoTaskCfg()
    rewards: Be2eLocoRewardCfg = Be2eLocoRewardCfg()
    termination: TerminationCfg = TerminationCfg()
    arm_sweep: Be2eArmSweepCfg = Be2eArmSweepCfg()

    def __post_init__(self):
        for sensor in ("racket_contact", "feet_contact", "fall_contact", "support_contact"):
            getattr(self.scene, sensor).history_length = self.decimation
        apply_delay_bounds(self.scene.robot.actuators, self.sim.dt, self.delay_s)
        self.viewer.origin_type = "world"
        self.viewer.eye = (-1.0, -6.0, 3.0)
        self.viewer.lookat = (-3.5, 0.0, 0.7)
        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)


@configclass
class T1Be2eLocoFastEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 1 fast 200 Hz (5 ms x 4) locomotion pretraining (polish final iters at 1 ms)."""

    decimation = 4
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**21, gpu_max_rigid_contact_count=2**22),
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 49_152
        self.scene.robot.spawn = dataclasses.replace(
            self.scene.robot.spawn,
            articulation_props=dataclasses.replace(
                self.scene.robot.spawn.articulation_props,
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
        )


@configclass
class T1Be2eLocoSprintFastEnvCfg(T1Be2eLocoFastEnvCfg):
    """Pure 5 ms sprint speed-ceiling diagnostic probe (full PD torque overshoot, 17 m open runway)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32_768
        self.action_target_overshoot_scale = 1.5
        self.curriculum.enabled = False
        self.curriculum.start_level = self.curriculum.max_level
        self.curriculum.speed_caps = (
            (0.85, 0.55, 0.45),
            (2.0, 1.5, 1.3),
            (4.5, 3.5, 3.0),
        )
        self.curriculum.fall_penalties = (-2.5, -4.0, -5.0)
        self.loco.subtask_weights = (1.0, 0.0, 0.0)
        self.loco.agile_bounds = (-18.0, -1.0, -6.0, 6.0)
        self.loco.agile_distance = (6.0, 12.0)
        self.loco.agile_retarget_prob = 0.0
        self.loco.agile_face_travel = True
        self.loco.recoil_env_fraction = 0.0

        self.rewards.a_brake = 8.0
        self.rewards.subtract_zero_baseline = True
        self.rewards.vel_track_narrow = 4.0
        self.rewards.vel_track_wide = 2.0
        self.rewards.vel_track_lin = 12.0
        self.rewards.yaw_track_narrow = 0.3
        self.rewards.yaw_track_wide = 0.1
        self.rewards.progress_best = 5.0
        self.rewards.feet_air_time = 0.2
        self.rewards.air_time_floor = 0.0
        self.rewards.fwd_gate_speed = 0.8
        self.rewards.both_feet_air = 0.0
        self.rewards.upright_tilt_full = 0.42
        self.rewards.upright_tilt_zero = 0.80
        self.rewards.gravity_xy = -0.15
        self.rewards.root_height = -0.05
        self.rewards.torque = 0.0
        self.rewards.action_oob = -0.1
        self.rewards.action_rate_legs_scale = 20.0
        self.rewards.clearance_band = (0.04, 0.30)
        self.rewards.foot_slip = -0.02
        self.rewards.arm_ready = 0.0
        self.termination.max_tilt_rad = 1.15


def apply_speed_shaping(cfg: T1Be2eLocoEnvCfg) -> None:
    """Stage 1 speed-shaping package (default Stage 1 configs are untouched).

    * PD target overshoot 1.5 (official eval-play sends unclipped targets).
    * Travel-phase lean allowance: upright gate full credit to 0.30 rad, zero at 0.55 rad, and
      gravity_xy -0.5 while travelling; the stop circle keeps 0.18/0.42, -2.0 and hold_tilt.
    * Velocity kernel with a gradient toward running speed: narrow sigma 0.35 * |v_ref| and a
      linear forward term of 3.0, keeping the 2.8 m/s L2 ceiling.
    """
    cfg.action_target_overshoot_scale = 1.5
    cfg.rewards.upright_tilt_full_travel = 0.30
    cfg.rewards.upright_tilt_zero_travel = 0.55
    cfg.rewards.gravity_xy_travel = -0.5
    cfg.rewards.vel_sigma_narrow_frac = 0.35
    cfg.rewards.vel_track_lin = 3.0


@configclass
class T1Be2eLocoSpeedEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 1 speed-shaping package on the official 1 ms x 20 clock (polish)."""

    def __post_init__(self):
        super().__post_init__()
        apply_speed_shaping(self)


@configclass
class T1Be2eLocoSpeedFastEnvCfg(T1Be2eLocoFastEnvCfg):
    """Stage 1 speed-shaping package at 5 ms x 4 (fast pretraining)."""

    def __post_init__(self):
        super().__post_init__()
        apply_speed_shaping(self)


# Stage 1 reward values the Nov 20 s1_polish (model_3200) was trained with
# (doc/recipes/stage1_nov20/archive/s1_polish/env.yaml). The defaults have been retuned since.
NOV20_LOCO_REWARDS: dict[str, float | tuple[float, float]] = {
    "a_brake": 2.5,
    "r_dead": 0.08,
    "vel_track_narrow": 3.0,
    "vel_track_lin": 1.0,
    "vel_sigma_narrow_frac": 0.25,
    "vel_sigma_narrow_min": 0.25,
    "feet_air_time": 1.5,
    "air_time_target": (0.25, 0.35),
    "clearance_band": (0.06, 0.10),
    "both_feet_air": -0.4,
    "stop_radius": 0.25,
    "arrive_speed_bonus": 2.0,
    "root_height": -1.0,
    "action_rate_legs_scale": 5.0,
}


@configclass
class T1Be2eLocoReadyEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 1.5 (1 ms x 20): fine-tune right-arm lifted racket-ready posture on top of polished footwork.

    Pins the Stage 1 reward values the Nov 20 model_3200 was polished with, so a footwork regression can be
    attributed to the arm term alone, and runs the 1.5x PD target overshoot Stage 2 runs with. In 40% of the
    episodes the environment sweeps the right arm itself (``arm_sweep``) so the legs learn to hold the S1b
    footwork while the arm moves; the remaining episodes train the policy's own lifted guard.
    """

    def __post_init__(self):
        super().__post_init__()
        self.action_target_overshoot_scale = 1.5
        for name, value in NOV20_LOCO_REWARDS.items():
            setattr(self.rewards, name, value)
        # Legacy seeds (Nov 20 model_3200) carry no curriculum state; start them at L2 like their polish did
        # (env.curriculum.start_level=2, no lower-level replay). Seeds with a saved curriculum restore their own.
        self.curriculum.start_level = self.curriculum.max_level
        self.curriculum.replay_prob = 0.0
        self.rewards.arm_ready = 1.5
        self.rewards.arm_ready_target = dict(RACKET_READY_RIGHT_ARM)
        self.rewards.arm_ready_sigma = 0.25
        self.rewards.arm_ready_sigma_wide = 1.10
        self.arm_sweep.enabled = True
        self.arm_sweep.env_fraction = 0.4


@configclass
class T1Be2eS1bEvalEnvCfg(T1Be2eLocoEnvCfg):
    """Frozen S1b evaluation scene exposing the 216-dim be2e observation."""

    episode_length_s = 300.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        self.curriculum.enabled = False
        self.curriculum.start_level = self.curriculum.max_level
        self.loco.subtask_weights = (0.0, 1.0, 0.0)
        self.loco.recoil_env_fraction = 0.0
        self.seed = 42
