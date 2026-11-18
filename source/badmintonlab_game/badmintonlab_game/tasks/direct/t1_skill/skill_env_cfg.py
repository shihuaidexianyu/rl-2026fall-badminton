"""Configuration of the single-robot T1 skill environment (TODO §1–§5, Stage 0–1)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.assets.robots.booster import BOOSTER_T1_CFG
from badmintonlab_game.skill.contract import (
    ACTUATOR_DELAY_S,
    DEBUG_PHYSICS_DT,
    DECIMATION,
    NUM_JOINTS,
    PHYSICS_DT,
    POLICY_DT,
    delay_steps,
)
from badmintonlab_game.skill.obs_layout import ACTOR_DIM, CRITIC_DIM
from badmintonlab_game.tasks.manager_based.badmintonlab_game.badminton_scene_cfg import (
    DualAgentSceneCfg,
    _racket_sensor,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import spawn_urdf_with_racket_material

# Reuse the official scene's prim paths and assets instead of re-typing them.
_OFFICIAL_SCENE = DualAgentSceneCfg(num_envs=1, env_spacing=15.0)
_GROUND_PRIM = _racket_sensor(0, ground=True).filter_prim_paths_expr[0]
_SHUTTLE_PRIM = "{ENV_REGEX_NS}/Shuttle"
_ROBOT_PRIM = "{ENV_REGEX_NS}/Robot0"

FALL_BODIES = ("Trunk", "H1", "H2", "Waist", "Hip_.*")
"""Ground contact with any of these bodies is a fall (terminates)."""
SUPPORT_BODIES = ("AL.*", "AR.*", "left_hand_link", "right_hand_link", "racket_link", "Shank_.*")
"""Ground contact with hands, arms, knees or racket is non-foot support (penalised, not terminal)."""


def _bodies_sensor(bodies: tuple[str, ...], history: int, target: str, air_time: bool = False) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path=f"{_ROBOT_PRIM}/({'|'.join(bodies)})",
        history_length=history,
        track_air_time=air_time,
        force_threshold=1.0,
        filter_prim_paths_expr=[target],
    )


@configclass
class T1SkillSceneCfg(InteractiveSceneCfg):
    terrain = _OFFICIAL_SCENE.terrain
    robot = BOOSTER_T1_CFG.replace(prim_path=_ROBOT_PRIM)
    shuttle = _OFFICIAL_SCENE.shuttle
    racket_contact = ContactSensorCfg(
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


# Task identifiers (internal; the policy only sees the 3-way mode one-hot).
TASK_VEL = 0
"""Phase 1A-1: omnidirectional velocity tracking."""
TASK_CRUISE_STOP = 1
"""Phase 1A-2: cruise at 0.55-0.9 m/s, then stop at a world target without reset."""
TASK_S1B = 2
"""Phase 1A-2 / evaluation: the frozen S1b standstill-to-target schedule."""
TASK_SERVE = 3
"""Stage 1B: official static 2.2 m release, legal serve from the fixed stance."""
TASK_RECEIVE = 4
"""Stage 2: fed shuttle, move to the predicted intercept and return it legally."""
TASK_NAMES = ("vel", "cruise_stop", "s1b", "serve", "receive")
SERVE_REFERENCE = str(Path(__file__).resolve().parents[3] / "skill" / "data" / "serve_reference_z095.json")


@configclass
class VelocityCommandCfg:
    """Velocity-tracking command ranges per curriculum level (TODO Phase 1A-1)."""

    # level 0: forward + light yaw; level >= 1: omnidirectional
    forward_l0: tuple[float, float] = (0.0, 0.8)
    yaw_rate_l0: tuple[float, float] = (-0.5, 0.5)
    forward: tuple[float, float] = (-0.5, 1.0)
    lateral: tuple[float, float] = (-0.6, 0.6)
    yaw_rate: tuple[float, float] = (-1.2, 1.2)
    standing_fraction: float = 0.15
    resample_s: tuple[float, float] = (2.0, 5.0)
    lookahead_s: float = 0.5
    """Carrot horizon used to express a velocity command in the goto-style command fields."""


@configclass
class CurriculumCfg:
    """Automatic Phase 1A-1 curriculum (TODO): level 0 forward 0-0.8 m/s + yaw +-0.5 with a fixed
    10 ms delay; level 1 opens the full 10-40 ms delay as soon as it walks; level 2 goes
    omnidirectional once stable."""

    enabled: bool = True
    start_level: int = 0
    max_level: int = 2
    random_delay_level: int = 1
    omni_level: int = 2
    ema: float = 0.02
    promote_tracking: float = 0.60
    """EMA of the linear-velocity tracking kernel (0..1) required to promote."""
    promote_fall_rate: float = 0.10
    """EMA of falls per finished episode allowed when promoting."""
    min_episodes_per_level: int = 20000
    fixed_delay_s: float = 0.010
    """Delay used below ``random_delay_level`` (TODO: start with one legal delay)."""


@configclass
class CruiseStopCfg:
    """TODO Phase 1A-2 moving-stop task."""

    cruise_speed: tuple[float, float] = (0.55, 0.90)
    cruise_time: tuple[float, float] = (1.0, 2.0)
    stop_distance_start: tuple[float, float] = (0.4, 1.0)
    stop_distance_full: tuple[float, float] = (0.1, 6.0)
    direction_spread_start: float = 1.0
    """Half-angle (rad) around the current velocity for the first stop targets."""
    cruise_spread_start: float = 0.5
    """Half-angle (rad) of the cruise direction around the initial heading at progress 0."""
    qualify_speed: float = 0.55
    budget_slack_s: float = 0.5
    start_progress: float = 0.0
    """0 = 0.4-1.0 m stops along the motion, 1 = full-court stops in any direction."""
    progress_ready_rate: float = 0.6
    progress_step: float = 0.1


@configclass
class RewardCfg:
    """Additive reward weights (TODO §4 Stage 1A, §5).  Continuous terms are integrated by policy_dt."""

    # Phase 1A-1 task terms
    lin_vel_track: float = 3.0
    lin_vel_sigma: float = 0.25
    yaw_rate_track: float = 1.5
    yaw_rate_sigma: float = 0.50
    # Wide additive companions (TODO §Stage0-3 "wide kernel + floor").  With only the 0.25 m/s
    # kernel the first run settled at the stand-still optimum (track kernel 0.38 == standing
    # baseline 0.387): no gradient toward stepping.  These restore it without products.
    lin_vel_track_wide: float = 1.5
    lin_vel_wide_sigma: float = 0.6
    yaw_rate_track_wide: float = 0.5
    yaw_rate_wide_sigma: float = 1.0
    gravity_xy: float = -2.0
    root_height: float = -1.0
    root_height_nominal: float = 0.63
    """Measured standing root height with the default pose (Stage 0 probe: 0.629 m)."""
    feet_air_time: float = 1.0
    """Per-touchdown event weight (not dt-integrated)."""
    air_time_target: tuple[float, float] = (0.25, 0.35)
    air_time_min: float = 0.05
    """Air time below this is contact jitter, not a step."""
    foot_clearance: float = -0.5
    """Penalty on swing-foot height outside the band (drags the foot)."""
    clearance_band: tuple[float, float] = (0.06, 0.10)
    both_feet_air: float = -0.5
    arm_ready: float = 0.3
    arm_ready_sigma: float = 0.30
    gait_cmd_speed: float = 0.1
    gait_cmd_yaw: float = 0.2
    # Phase 1A-2 goto terms
    guide_max_speed: float = 1.0
    """Cap of the P-guide reference velocity toward a stand target (m/s)."""
    guide_distance: float = 0.5
    """Distance at which the guide reaches its cap (m); it ramps to zero at the target."""
    goto_pos: float = 2.5
    goto_pos_sigma: float = 0.25
    stop_speed: float = 2.0
    stop_speed_sigma: float = 0.15
    stop_heading: float = 1.0
    stop_heading_sigma: float = 0.2
    stop_ang_vel: float = 0.0
    """Opt-in additive 'quiet at the goal' term: weight * near * exp(-|w|^2 / sigma^2).  The S1b stability
    test needs |w| <= 0.5 rad/s, but nothing else rewards it densely (A/B, enable with
    env.rewards.stop_ang_vel=1.0)."""
    stop_ang_sigma: float = 0.5
    stop_radius: float = 0.25
    arrive_hold_s: float = 0.5
    arrive_event: float = 2.0
    # §5 common physical penalties
    torque: float = -0.02
    action_rate_legs: float = -0.01
    action_rate_legs_scale: float = 5.0
    action_rate_arms: float = -0.002
    action_rate_arms_scale: float = 15.0
    foot_slip: float = -0.05
    foot_slip_scale: float = 0.2
    foot_slip_force_frac: float = 0.05
    soft_limit: float = -1.0
    non_foot_support: float = -0.2
    fall: float = -2.0


@configclass
class ServeCfg:
    """TODO Stage 1B: official release and the two PPO phases."""

    phase: int = 1
    reference_path: str = SERVE_REFERENCE
    release_local: tuple[float, float, float] = (-0.5 * BadmintonCourtCfg().half_length + 0.8, 0.0, 2.2)
    """Official player-0 static release point (court-local), same expression as the play env (-2.55, 0, 2.2)."""
    v_target: tuple[float, float, float] = (6.3687, 0.0, 4.8415)
    episode_length_s: tuple[float, float] = (1.5, 2.5)
    """Phase 1 / phase 2 episode length."""
    fixed_delay_s: float = 0.010
    """Phase 1 uses one legal delay; phase 2 opens 10-40 ms."""
    joint_noise_phase2: float = 0.02
    # prior annealing (phase 2): weight goes 1 -> 0 between these env steps (24 steps / iteration)
    prior_anneal_steps: tuple[int, int] = (0, 750 * 24)
    swing_extra_s: float = 0.15
    """Balance penalties are scaled by ``balance_mask`` while t < t_hit + swing_extra_s."""
    balance_mask: float = 0.15
    sweet_half_y: float = 0.05
    sweet_half_z: float = 0.07


@configclass
class ServeRewardCfg:
    prior_arm: float = 2.0
    prior_arm_sigma: float = 0.15
    prior_leg: float = 0.5
    prior_leg_sigma: float = 0.30
    root_offset: float = -1.0
    contact_base: float = 0.3
    contact_speed: float = 2.5
    contact_speed_scale: float = 5.0
    contact_speed_clip: float = 1.2
    face_align: float = 1.0
    out_vel: float = 4.0
    out_vel_sigma: float = 4.0
    net_cross: float = 3.0
    land_in: float = 6.0
    fault: float = -3.0
    fall_phase1: float = -2.0
    fall_phase2: float = -5.0
    recover_upright_scale: float = 3.0
    """Phase 2: gravity_xy and root-height penalties are multiplied by this after the swing window."""
    recover_planar_vel: float = -1.0


@configclass
class ReceiveCfg:
    """TODO Stage 2 receive curriculum (2a / 2b / 2c), fed by ``skill.feeder``."""

    level: str = "2a"
    hit_height: tuple[float, float] = (0.9, 1.3)
    episode_length_s: float = 3.5
    terminal_speed_2c: tuple[float, float] = (0.1, 0.2)
    """2c: non-zero terminal velocity command (m/s) toward the intercept."""
    feed_delay_s: tuple[float, float] = (0.3, 0.8)
    """Feed time after reset, so the robot starts from a settled stance."""
    return_target_x: float = 3.5
    """Outgoing shots are scored against a landing near the opponent's mid court."""


@configclass
class TerminationCfg:
    min_root_height: float = 0.40
    max_tilt_rad: float = 1.0
    contact_force: float = 3.0


@configclass
class T1SkillEnvCfg(DirectRLEnvCfg):
    # clock (TODO §1.1)
    debug_clock: bool = False
    """Use 5 ms x 4 physics; only for ball-free footwork debugging, never for acceptance."""
    decimation = DECIMATION
    episode_length_s = 20.0
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**21),
    )
    scene: T1SkillSceneCfg = T1SkillSceneCfg(num_envs=4096, env_spacing=15.0, replicate_physics=True)
    court: BadmintonCourtCfg = BadmintonCourtCfg()

    # spaces (TODO §3)
    action_space = NUM_JOINTS
    observation_space = ACTOR_DIM
    state_space = CRITIC_DIM

    # task mixture: weights indexed by TASK_* (shorter tuples are zero-padded)
    task_weights: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 0.0)
    velocity: VelocityCommandCfg = VelocityCommandCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    cruise_stop: CruiseStopCfg = CruiseStopCfg()
    rewards: RewardCfg = RewardCfg()
    serve: ServeCfg = ServeCfg()
    serve_rewards: ServeRewardCfg = ServeRewardCfg()
    receive: ReceiveCfg = ReceiveCfg()
    termination: TerminationCfg = TerminationCfg()
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S

    # shuttle model (official values)
    shuttle_mass: float = 0.00519
    shuttle_drag_k: float = 0.00110
    gravity_z: float = -9.81
    hit_contact_threshold: float = 1.0
    shuttle_park_local: tuple[float, float, float] = (5.5, 4.0, 3.0)
    record_episodes: bool = False
    """Keep per-episode outcome rows in ``env.episode_records`` (evaluation only)."""

    def __post_init__(self):
        if self.debug_clock:
            self.sim.dt = DEBUG_PHYSICS_DT
            self.decimation = int(round(POLICY_DT / DEBUG_PHYSICS_DT))
            self.sim.render_interval = self.decimation
        for sensor in ("racket_contact", "feet_contact", "fall_contact", "support_contact"):
            getattr(self.scene, sensor).history_length = self.decimation
        # Delay buffers must hold the longest delay at this clock; the env samples lags itself.
        _, max_steps = delay_steps(self.sim.dt, ACTUATOR_DELAY_S)
        for actuator in self.scene.robot.actuators.values():
            actuator.max_delay = max_steps
            actuator.min_delay = 0
        self.viewer.origin_type = "world"
        self.viewer.eye = (-1.0, -6.0, 3.0)
        self.viewer.lookat = (-3.5, 0.0, 0.7)
        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)


@configclass
class T1MoveStopEnvCfg(T1SkillEnvCfg):
    """Phase 1A-2: same network continues; cruise-stop and S1b-schedule goto plus velocity replay."""

    task_weights: tuple[float, ...] = (0.15, 0.35, 0.50, 0.0, 0.0)

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.start_level = self.curriculum.max_level  # omnidirectional, random 10-40 ms delay


@configclass
class T1S1bEvalEnvCfg(T1SkillEnvCfg):
    """Frozen S1b evaluation scene (seed/denominators live in ``skill.s1b``)."""

    task_weights: tuple[float, ...] = (0.0, 0.0, 1.0, 0.0, 0.0)
    episode_length_s = 300.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        self.curriculum.enabled = False  # full random 10-40 ms delay
        self.seed = 42


@configclass
class T1ServeEnvCfg(T1SkillEnvCfg):
    """Stage 1B phase 1: break-through (fixed 10 ms delay, 1.5 s, prior on, fall -2)."""

    task_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0)

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.enabled = False
        self.episode_length_s = self.serve.episode_length_s[self.serve.phase - 1]


@configclass
class T1ServePhase2EnvCfg(T1ServeEnvCfg):
    """Stage 1B phase 2: 2.5 s, prior annealed to 0, recovery penalties, fall -5, 10-40 ms delay."""

    def __post_init__(self):
        self.serve.phase = 2
        super().__post_init__()


@configclass
class T1MixedEnvCfg(T1SkillEnvCfg):
    """Stage 2 Step 2: 30 % footwork/stop, 30 % serve, 40 % receive (TODO), lr 1e-4 in the runner."""

    task_weights: tuple[float, ...] = (0.10, 0.10, 0.10, 0.30, 0.40)

    def __post_init__(self):
        self.serve.phase = 2
        self.serve.prior_anneal_steps = (0, 1)  # no keyframe prior after Stage 1B
        super().__post_init__()
        self.curriculum.enabled = False  # full omni commands, random 10-40 ms delay
        self.episode_length_s = 20.0


@configclass
class T1ReceiveEvalEnvCfg(T1SkillEnvCfg):
    """Receive-only evaluation scene (``eval_receive.py``): the Stage 2 physics, receive tasks only."""

    task_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 1.0)

    def __post_init__(self):
        self.serve.phase = 2
        self.serve.prior_anneal_steps = (0, 1)
        super().__post_init__()
        self.curriculum.enabled = False  # random 10-40 ms delay
        self.episode_length_s = 20.0


@configclass
class T1SkillEnvCfg_PLAY(T1SkillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
