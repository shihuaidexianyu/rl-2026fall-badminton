"""Configuration for the clean-sheet T1 be2e environment (plan_ac.md §3–5)."""

from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.be2e.obs_layout import ACTOR_DIM, CRITIC_DIM
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, DECIMATION, NUM_JOINTS, PHYSICS_DT, delay_steps
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1SkillSceneCfg, TerminationCfg

SUBTASK_AGILE = 0
SUBTASK_S1B = 1
SUBTASK_STAND = 2
SUBTASK_NAMES = ("agile", "s1b", "stand")


@configclass
class Be2eLocoCurriculumCfg:
    """3-level Stage 1 curriculum: L0 cold-start -> L1 full delay + recoil -> L2 full speed + strict fall."""

    enabled: bool = True
    start_level: int = 0
    max_level: int = 2
    # Directional caps (forward, lateral, backward) in m/s per level
    speed_caps: tuple[tuple[float, float, float], ...] = (
        (0.8, 0.5, 0.4),
        (1.8, 1.4, 1.2),
        (2.8, 2.2, 2.0),
    )
    fall_penalties: tuple[float, ...] = (-2.0, -4.0, -6.0)
    recoil_scales: tuple[float, ...] = (0.0, 0.5, 1.0)
    push_scales: tuple[float, ...] = (0.0, 0.6, 1.0)
    fixed_delay_s: float = 0.010
    ema: float = 0.02
    # Level 0 -> 1 gate (tracking + fall)
    l0_promote_track: float = 0.55
    l0_promote_fall: float = 0.12
    l0_min_episodes: int = 10000
    # Level 1 -> 2 gate (arrival + fall)
    l1_promote_ready: float = 0.55
    l1_promote_fall: float = 0.06
    l1_min_episodes: int = 15000


@configclass
class Be2eLocoTaskCfg:
    """Stage 1 task sampling and disturbance settings (plan_ac.md §4.1)."""

    subtask_weights: tuple[float, float, float] = (0.55, 0.25, 0.20)
    # Agile goto sampling region (includes near-net x = -0.5 to activate net_dist_norm)
    agile_bounds: tuple[float, float, float, float] = (-6.4, -0.5, -2.44, 2.44)
    agile_distance: tuple[float, float] = (0.1, 4.0)
    agile_retarget_prob: float = 0.30
    agile_retarget_delay_s: tuple[float, float] = (0.5, 1.2)
    agile_face_net_prob: float = 0.50
    # Virtual swing recoil wrench pulses (applied via PhysX wrench, never overrides actions!)
    recoil_env_fraction: float = 0.50
    recoil_interval_s: tuple[float, float] = (1.5, 2.5)
    recoil_duration_s: tuple[float, float] = (0.15, 0.25)
    recoil_hand_force_n: tuple[float, float] = (8.0, 20.0)
    recoil_trunk_torque_nm: tuple[float, float] = (4.0, 10.0)
    # Standstill trunk velocity push
    push_interval_s: tuple[float, float] = (2.0, 3.5)
    push_vel_mps: tuple[float, float] = (0.2, 0.5)
    # Force-enable full recoil in eval stress test
    force_recoil_eval: bool = False


@configclass
class Be2eLocoRewardCfg:
    """Stage 1 pure-additive reward weights (plan_ac.md §4.2)."""

    # Braking envelope velocity tracking (narrow + wide)
    a_brake: float = 2.5
    r_dead: float = 0.08
    vel_track_narrow: float = 2.5
    vel_track_wide: float = 1.0
    # Monotonic best-distance progress (event-like, per meter, unhackable)
    progress_best: float = 2.0
    # Yaw tracking (narrow + wide)
    yaw_track_narrow: float = 1.0
    yaw_track_wide: float = 0.3
    # Gait shaping (off inside stop_radius)
    feet_air_time: float = 0.6
    air_time_target: tuple[float, float] = (0.25, 0.35)
    air_time_min: float = 0.05
    foot_clearance: float = -0.4
    clearance_band: tuple[float, float] = (0.06, 0.10)
    both_feet_air: float = -0.4
    gait_cmd_speed: float = 0.1
    gait_cmd_yaw: float = 0.2
    # Smooth global distance attraction (no 0.25 m step cliff)
    goto_pos: float = 1.5
    goto_pos_sigma: float = 0.35
    # Foot-only gated stillness inside stop_radius
    stop_radius: float = 0.25
    stop_speed: float = 2.0
    stop_speed_sigma: float = 0.18
    stop_ang_vel: float = 1.5
    stop_ang_sigma: float = 0.45
    hold_tilt: float = 1.0
    hold_tilt_sigma: float = 0.12
    stop_heading: float = 0.5
    stop_heading_sigma: float = 0.25
    # Early-arrival one-shot event (0.30 s continuous stability, matching S1b)
    arrive_hold_s: float = 0.30
    arrive_base: float = 2.0
    arrive_speed_bonus: float = 2.0
    # Gentle arm ready only on non-recoil envs
    arm_ready: float = 0.2
    arm_ready_sigma: float = 0.30
    # Option 1 out-of-bounds pullback (rad^2 sum, zero inside soft limits)
    action_oob: float = -2.0
    # Racket-ground failure (one-shot, masks positive goto/stop/progress/arrive)
    racket_fail: float = -2.0
    # Common physical regularization
    gravity_xy: float = -2.0
    root_height: float = -1.0
    root_height_nominal: float = 0.63
    torque: float = -0.02
    action_rate_legs: float = -0.01
    action_rate_legs_scale: float = 5.0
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
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**21, gpu_max_rigid_contact_count=2**22),
    )
    scene: T1SkillSceneCfg = T1SkillSceneCfg(num_envs=8192, env_spacing=15.0, replicate_physics=True)
    court: BadmintonCourtCfg = BadmintonCourtCfg()

    action_space = NUM_JOINTS
    observation_space = ACTOR_DIM
    state_space = CRITIC_DIM

    train_action_scale: float = 0.5
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S
    gravity_z: float = -9.81
    shuttle_park_local: tuple[float, float, float] = (5.5, 4.0, 3.0)

    curriculum: Be2eLocoCurriculumCfg = Be2eLocoCurriculumCfg()
    loco: Be2eLocoTaskCfg = Be2eLocoTaskCfg()
    rewards: Be2eLocoRewardCfg = Be2eLocoRewardCfg()
    termination: TerminationCfg = TerminationCfg()

    def __post_init__(self):
        for sensor in ("racket_contact", "feet_contact", "fall_contact", "support_contact"):
            getattr(self.scene, sensor).history_length = self.decimation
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
