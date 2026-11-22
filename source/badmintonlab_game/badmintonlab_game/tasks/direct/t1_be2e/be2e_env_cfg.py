"""Configuration for the clean-sheet T1 be2e environments (Stage 1 loco & Stage 2A–2C hitting)."""

from __future__ import annotations

import dataclasses

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.assets.robots.booster import BOOSTER_T1_CFG
from badmintonlab_game.be2e.obs_layout import ACTOR_DIM, CRITIC_DIM
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, DECIMATION, NUM_JOINTS, PHYSICS_DT, delay_steps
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


@configclass
class Be2eLocoCurriculumCfg:
    """3-level Stage 1 curriculum: L0 cold-start -> L1 full delay + recoil -> L2 full speed + strict fall."""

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
    ema: float = 0.02
    l0_promote_track: float = 0.50
    l0_promote_fall: float = 0.12
    l0_min_episodes: int = 8000
    l1_promote_ready: float = 0.50
    l1_promote_fall: float = 0.06
    l1_min_episodes: int = 15000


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
class Be2eLocoRewardCfg:
    """Stage 1 pure-additive reward weights (plan_ac.md §4.2)."""

    a_brake: float = 3.8
    r_dead: float = 0.05
    vel_track_narrow: float = 4.5
    vel_track_wide: float = 1.5
    vel_track_lin: float = 2.0
    subtract_zero_baseline: bool = False
    fwd_gate_speed: float = 0.35
    air_time_floor: float = 0.40
    upright_tilt_full: float = 0.18
    upright_tilt_zero: float = 0.42
    stall_penalty: float = 0.0
    stall_speed_thresh: float = 0.25
    progress_best: float = 2.5
    yaw_track_narrow: float = 1.0
    yaw_track_wide: float = 0.3
    feet_air_time: float = 1.5
    air_time_target: tuple[float, float] = (0.20, 0.35)
    air_time_min: float = 0.05
    foot_clearance: float = -0.4
    clearance_band: tuple[float, float] = (0.06, 0.18)
    both_feet_air: float = -0.05
    gait_cmd_speed: float = 0.1
    gait_cmd_yaw: float = 0.2
    goto_pos: float = 1.5
    goto_pos_sigma: float = 0.35
    stop_radius: float = 0.19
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
    arrive_speed_bonus: float = 6.0
    arm_ready: float = 0.2
    arm_ready_sigma: float = 0.30
    action_oob: float = -2.0
    racket_fail: float = -2.0
    gravity_xy: float = -2.0
    root_height: float = -0.5
    root_height_nominal: float = 0.63
    torque: float = -0.02
    action_rate_legs: float = -0.01
    action_rate_legs_scale: float = 8.5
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
    # Tuned for 98 GB RTX PRO 6000 Blackwell SM saturation knee (21 GB VRAM, +35-40% throughput)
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
class T1Be2eLocoFastEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 1 fast 200 Hz (5 ms x 4) locomotion pretraining (standard humanoid solver; polish final iters at 1 ms)."""

    decimation = 4
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**21, gpu_max_rigid_contact_count=2**22),
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 49_152
        # Standard Isaac Lab humanoid locomotion solver (4 pos / 1 vel / no self-collision);
        # 1 ms polish, frozen S1b eval, and Stage 2 hitting retain exact official 8 / 4 / True.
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
    """Pure 5 ms sprint speed-ceiling probe: full PD torque overshoot, zero power penalty, 17 m open runway."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32_768
        self.action_target_overshoot_scale = 1.5  # match official eval-play clip=None (100% rated knee/ankle torque!)
        self.curriculum.enabled = False
        self.curriculum.start_level = self.curriculum.max_level  # official 10-40 ms delay from iter 0
        self.curriculum.speed_caps = (
            (0.85, 0.55, 0.45),
            (2.0, 1.5, 1.3),
            (4.5, 3.5, 3.0),
        )
        self.curriculum.fall_penalties = (-2.5, -4.0, -5.0)
        self.loco.subtask_weights = (1.0, 0.0, 0.0)
        self.loco.agile_bounds = (-18.0, -1.0, -6.0, 6.0)  # 17 m unobstructed runway clear of the net at x=0
        self.loco.agile_distance = (6.0, 12.0)
        self.loco.agile_retarget_prob = 0.0
        self.loco.agile_face_travel = True
        self.loco.recoil_env_fraction = 0.0

        self.rewards.a_brake = 8.0
        self.rewards.subtract_zero_baseline = True  # zero velocity reward at v=0 -> mathematically kills standing/marching!
        self.rewards.vel_track_narrow = 4.0
        self.rewards.vel_track_wide = 2.0
        self.rewards.vel_track_lin = 12.0  # steep linear forward-speed slope from 0 all the way to 4.5 m/s
        self.rewards.yaw_track_narrow = 0.3
        self.rewards.yaw_track_wide = 0.1
        self.rewards.progress_best = 5.0  # +5.0/m traveled (up to +60 per 12 m sprint!)
        self.rewards.feet_air_time = 0.2
        self.rewards.air_time_floor = 0.0  # ZERO reward for lifting feet in place!
        self.rewards.fwd_gate_speed = 0.8
        self.rewards.both_feet_air = 0.0
        self.rewards.upright_tilt_full = 0.42  # allow aggressive ~24 deg forward sprint lean with 100% reward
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


# ============================================================================== Stage 2 configs
@configclass
class Be2eHitTaskCfg:
    """Stage 2A / 2B / 2C task distribution, serve spawn, multi-rally and 2C pool settings (plan_ac.md §5.1)."""

    stage: str = "2a"  # "2a", "2b", "2c"
    # Subtask weights: (loco, serve, receive_single, multi_rally)
    task_weights: tuple[float, float, float, float] = (0.20, 0.20, 0.60, 0.00)
    # 2A / 2B receive feed parameters
    receive_dist_start: float = 0.45
    receive_dist_max: float = 2.80
    receive_dist_step: float = 0.35
    receive_flight_s_2a: tuple[float, float] = (1.10, 1.60)
    receive_flight_s_2b: tuple[float, float] = (0.95, 1.75)
    receive_max_req_speed: float = 2.6
    receive_min_time_margin: float = 0.35
    receive_dist_buckets: tuple[tuple[float, float, float], ...] | None = None
    receive_target_bounds: tuple[float, float, float, float] = (-6.2, -0.6, -2.35, 2.35)
    receive_height_2a: tuple[float, float] = (0.85, 1.25)
    receive_height_2b: tuple[float, float] = (0.55, 1.65)
    high_intercept_prob: float = 0.0
    high_intercept_height: tuple[float, float] = (1.65, 1.95)
    jump_smash_drill_prob: float = 0.0
    jump_smash_dist_range: tuple[float, float] = (0.15, 1.05)
    jump_smash_flight_range: tuple[float, float] = (1.05, 1.55)
    approach_z_hi: float = 1.80
    receive_spawn_bounds: tuple[float, float, float, float] = (-5.2, -1.6, -1.8, 1.8)
    receive_yaw_jitter_2a: float = 0.20
    receive_yaw_jitter_2b: float = 0.60
    moving_start_prob_2b: float = 0.30
    moving_prep_s: tuple[float, float] = (0.40, 0.90)
    # Serve spawn around optimized EventsCfg zone + training robustness jitter
    serve_jitter_xy: float = 0.20
    serve_jitter_yaw: float = 0.15
    serve_release_delay_s: float = 0.04
    # Target landing & arc ranges
    target_x_2a: tuple[float, float] = (2.0, 5.0)
    target_y_2a: float = 1.8
    arc_range_2a: tuple[float, float] = (-0.3, 0.5)
    target_x_2b: tuple[float, float] = (0.8, 6.2)
    target_y_2b: float = 2.3
    arc_range_2b: tuple[float, float] = (-1.0, 1.0)
    # Multi-rally settings (2B/2C)
    rally_max_shots: tuple[int, int] = (2, 4)
    rally_recover_s: tuple[float, float] = (0.80, 1.60)
    home_defense_x: tuple[float, float] = (-4.2, -3.0)
    home_defense_y: float = 0.60
    # Minimum post-hit simulation window for anti-suicide check
    post_land_tail_s: float = 0.30
    post_hit_recover_s: float = 1.80
    # 2C stratified real-match pool & robustness pressure
    pool_path: str = ""
    pool_fraction: float = 0.0
    ball_obs_noise_m: float = 0.0
    inflight_push_prob: float = 0.0
    inflight_push_vel: tuple[float, float] = (0.15, 0.35)


@configclass
class Be2eHitRewardCfg:
    """Stage 2 pure-physical outcome + 40 ms RK4 placement + anti-suicide reward weights (plan_ac.md §5.2)."""

    # Exploration bridges (2A initial -> linearly annealed to 0 in 2B; interval_approach_active keeps 0-step spatial guidance on in 2C/2D)
    interval_approach: float = 8.0
    interval_approach_active: float = 0.0
    interval_approach_sigma: float = 0.30
    interval_approach_sigma_wide: float = 0.95
    contact_bridge_2a: float = 2.5
    out_progress: float = 2.5
    # Anti-turtle miss penalty
    miss: float = -3.0
    # Physical shot outcomes
    contact_sweet: float = 1.0
    contact_frame_2b: float = 0.4
    sweet_half_y: float = 0.05
    sweet_half_z: float = 0.07
    collider_half_y: float = 0.07
    collider_half_z: float = 0.10
    net_cross: float = 2.5
    land_in: float = 4.0
    # 40 ms RK4 placement & arc match (or Scheme A tempo / jump-smash arc match when use_tempo_arc=True)
    land_acc_exp: float = 6.0
    land_acc_lin: float = 0.5
    land_acc_sigma: float = 1.5
    arc_match: float = 2.0
    arc_match_sigma: float = 0.65
    use_tempo_arc: bool = False
    smash_bonus_weight: float = 3.5
    jump_takeoff_weight: float = 0.0
    jump_apex_weight: float = 0.0
    airborne_contact_bonus: float = 0.0
    smash_wait_low_scale: float = 1.0  # < 1.0 discounts lazy waist-level contact on high smash balls
    jump_window_s: float = 0.42
    jump_height_hi: float = 1.15
    # Rule faults & warning
    fault_penalty: float = -5.0
    serve_warn_z: float = 1.08
    serve_limit_z: float = 1.15
    serve_warn_max: float = 2.0
    # Anti-suicide fall & linear-decay clawback
    fall_2a: float = -3.0
    fall_2b: float = -6.0
    clawback_c_2a: float = 0.3
    clawback_c_2b: float = 1.0
    clawback_window_s: float = 1.5
    clawback_cap: float = 10.0
    # Incoming ball anchor chase (outside floor radius only)
    chase_progress_per_m: float = 1.5
    chase_radius_floor: float = 0.35
    chase_vel_weight: float = 0.0
    chase_vel_target: float = 3.4
    chase_vel_radius: float = 0.65
    chase_turn_boost: float = 0.0
    chase_turn_radius: float = 1.05
    # Nearest-side badminton forehand/backhand stance anchor & face-net footwork (Stage 2C Forehand)
    use_stance_anchor: bool = False
    forehand_y_bias: float = 0.25
    forehand_y_offset: float = 0.50
    backhand_y_offset: float = 0.35
    stance_x_back_offset: float = 0.30
    face_net_chase_weight: float = 0.0
    face_net_free_yaw_rad: float = 1.05
    clean_stroke_bonus: float = 0.0
    # Causal gravity_xy scaling around swing & sprint acceleration lean
    swing_pre_window_s: float = 0.30
    swing_post_low_s: float = 0.15
    swing_post_high_s: float = 0.55
    swing_grav_low: float = 0.50
    swing_grav_high: float = 1.50
    sprint_grav_scale: float = 1.0
    sprint_dist_thresh: float = 0.45
    # Post-Phase-2 biomechanics energy-efficiency polish (0.0 in 2A/2B skill acquisition; enabled in 2BPolish & 2C)
    joint_power: float = 0.0
    joint_power_omega_ref: float = 8.0
    joint_power_neg_scale: float = 0.25
    joint_power_swing_arm_scale: float = 0.15
    joint_power_swing_other_scale: float = 0.50
    joint_power_chase_leg_scale: float = 0.35
    joint_power_idle_mult: float = 1.35
    # Elastic suspension & shock-absorption mode (0.0/None in 2A/2B; enabled in Stage 2C Turbo-Elastic)
    root_height_band: tuple[float, float] | None = None
    chassis_smooth: float = 0.0
    chassis_smooth_vz: float = 1.0
    chassis_smooth_ang_xy: float = 0.5
    chassis_smooth_swing_scale: float = 0.25
    foot_impact_soft: float = 0.0
    foot_impact_bw_thresh: float = 1.85
    knee_ankle_smooth: float = 0.0
    knee_ankle_acc_scale: float = 80.0
    arm_elastic_damp: float = 0.0
    arm_damp_acc_scale: float = 60.0
    arm_damp_vel_weight: float = 0.15
    arm_damp_swing_scale: float = 0.08
    # Dedicated head gimbal stabilization (eliminates DM4310 head servo jitter with zero leg/arm coupling)
    head_quiet: float = 0.0


@configclass
class Be2eHitCurriculumCfg:
    """Automatic 2A -> 2B promotion, bridge annealing, and receive-distance expansion (plan_ac.md §5.1)."""

    enabled: bool = True
    ema: float = 0.02
    # 2A -> 2B promotion gate
    promote_2b_return: float = 0.70
    promote_2b_serve: float = 0.92
    promote_2b_high_fault: float = 0.01
    promote_2b_fall: float = 0.05
    promote_2b_min_shots: int = 20000
    # Bridge annealing duration once in 2B (in control steps; 300 iters x 24 = 7200 steps)
    bridge_anneal_steps: int = 7200
    # 2B automatic distance expansion (per-env adaptive levels eliminate global cliff drops)
    per_env_dist: bool = True
    dist_levels: tuple[float, ...] = (0.45, 0.80, 1.15, 1.50, 1.85, 2.20, 2.55, 2.80)
    expand_return: float = 0.72
    expand_fall: float = 0.05
    expand_min_shots: int = 12000


@configclass
class T1Be2eHitEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 2 base hitting & serve environment (frozen 216/240 contract, direct PhysX ball collision)."""

    episode_length_s = 10.0
    hit: Be2eHitTaskCfg = Be2eHitTaskCfg()
    hit_rewards: Be2eHitRewardCfg = Be2eHitRewardCfg()
    hit_curriculum: Be2eHitCurriculumCfg = Be2eHitCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Stage 2 inherits a trained Stage 1 chassis -> full speed caps & 10–40 ms random delays from step 0
        self.curriculum.enabled = False
        self.curriculum.start_level = self.curriculum.max_level
        self.loco.subtask_weights = (0.65, 0.35, 0.0)
        self.loco.recoil_env_fraction = 0.0
        # Balance 20% anti-forgetting locomotion episode return (~18-22) to 1:1 parity with a legal shot
        # so HIT_LOCO variance never drowns out hitting gradients under global advantage normalization.
        self.rewards.vel_track_narrow = 1.0
        self.rewards.vel_track_wide = 0.4
        self.rewards.vel_track_lin = 0.4
        self.rewards.yaw_track_narrow = 0.3
        self.rewards.yaw_track_wide = 0.1
        self.rewards.feet_air_time = 0.4
        self.rewards.progress_best = 0.8
        self.rewards.goto_pos = 0.5
        self.rewards.stop_speed = 0.6
        self.rewards.stop_ang_vel = 0.4
        self.rewards.hold_tilt = 0.3
        self.rewards.stop_heading = 0.15
        self.rewards.arrive_base = 0.8
        self.rewards.arrive_speed_bonus = 1.2


@configclass
class T1Be2eHit2AEnvCfg(T1Be2eHitEnvCfg):
    """Stage 2A: Near-body icebreaker + official EventsCfg serve (auto-promotes into 2B)."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2a"
        self.hit.task_weights = (0.20, 0.20, 0.60, 0.00)
        self.hit.receive_dist_start = 0.45


@configclass
class T1Be2eHit2BEnvCfg(T1Be2eHitEnvCfg):
    """Stage 2B: Full-court expanding curriculum, placement/arc control, and 2–4 shot continuous rallies."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2b"
        self.hit.task_weights = (0.20, 0.10, 0.38, 0.32)
        self.hit.receive_dist_start = 0.45


@configclass
class T1Be2eHit2AFastEnvCfg(T1Be2eHit2AEnvCfg):
    """Stage 2A fast 500 Hz (2 ms x 10) pretraining (tunnel-free up to 18 m/s; polish final iters at 1 ms)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )


@configclass
class T1Be2eHit2BFastEnvCfg(T1Be2eHit2BEnvCfg):
    """Stage 2B fast 500 Hz (2 ms x 10) pretraining (polish final iters at 1 ms before 2C / Stage 3)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )


@configclass
class T1Be2eHit2BPolishEnvCfg(T1Be2eHit2BEnvCfg):
    """Official 1 ms x 20 Sim2Sim polish + phase-aware joint mechanical power grace fine-tuning (pre-2C / pre-Stage 3)."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2b"
        self.hit.receive_dist_start = 2.80
        # Gentle 3-phase grace polish: legs relaxed to 0.35x during chase, right arm 0.15x during swing,
        # idle/recovery 1.35x -> prunes flailing & tremor without ever slowing down sprints or hits.
        self.hit_rewards.joint_power = -1.2
        self.hit_rewards.miss = -4.0
        self.hit_rewards.net_cross = 3.0
        self.hit_rewards.land_in = 4.5
        self.hit_curriculum.enabled = False


@configclass
class T1Be2eHit2CEnvCfg(T1Be2eHit2BEnvCfg):
    """Stage 2C Turbo-Sprint + Elastic Knee/Ankle/Arm Suspension + Low Idle Power + Gimbal Head Chassis 2.0.

    All continuous grace/elastic/head terms are formulated as STRICTLY POSITIVE bounded Gaussian
    rewards (``w * exp(-cost)``) so surviving long multi-shot rallies is always strictly better
    than falling — mathematically eliminating suicide-diving while unlocking extreme sprint speed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2c"
        # Unlock full 100% rated motor torque on T1's 4 Hz soft-PD legs/arms (proven 2.79 m/s / p90 2.96 m/s in sprint_probe_v2!)
        self.action_target_overshoot_scale = 1.5
        self.rewards.action_oob = -0.1

        # 15% sprint/recovery HIT_LOCO + 85% serve/receive/multi-rally hitting (concentrate gradient on actual badminton!)
        self.hit.task_weights = (0.15, 0.10, 0.40, 0.35)
        self.loco.subtask_weights = (0.85, 0.15, 0.0)
        self.loco.agile_distance = (2.5, 5.2)
        # Authentic face-net badminton footwork (NEVER spin back to the net during recovery or chasing!)
        self.loco.agile_face_travel = False
        self.loco.agile_face_net_prob = 0.75
        self.loco.agile_retarget_prob = 0.15
        self.hit.receive_dist_start = 2.30
        self.hit.receive_dist_max = 4.50
        # Physically realistic flight-time spectrum: 0.90 s fast mid-court drives up to 1.95-2.35 s
        # deep cross-court clears so 3.3-4.5 m extreme corner saves demand 2.6-3.3 m/s full sprint
        # yet remain physically reachable from standstill (fixing the 40% impossible-laser ceiling).
        self.hit.receive_flight_s_2b = (0.90, 1.95)
        self.hit.receive_max_req_speed = 2.35
        self.hit.receive_min_time_margin = 0.40
        self.hit.receive_spawn_bounds = (-5.2, -1.6, -1.9, 1.9)
        # Widen incoming landing envelope slightly past singles lines (-6.70 / ±2.59) so the
        # low-level executor practices unconditional all-out chasing regardless of court lines
        # (Stage 3 high-level policy network decides in/out & intercept-vs-leave!).
        self.hit.receive_target_bounds = (-6.85, -0.60, -2.85, 2.85)
        self.hit.target_x_2b = (0.8, 6.4)
        self.hit.target_y_2b = 2.45
        # Explicit 4-bucket stratified distance proportions across all court ranges:
        #   15% near-body reflex (0.25-1.20 m) | 25% mid-court footwork (1.20-2.20 m)
        #   35% cross-court sprint (2.20-3.30 m) | 25% extreme corner save (3.30-4.50 m)
        self.hit.receive_dist_buckets = (
            (0.25, 1.20, 0.15),
            (1.20, 2.20, 0.25),
            (2.20, 3.30, 0.35),
            (3.30, 4.50, 0.25),
        )
        # Stage 2D Airborne Intercept & Jump-Smash feeds calibrated to exact T1 URDF physics:
        #   * Standing sweet_spot max = 1.79 m | Jumping (+15-20 cm, root_z=0.82-0.87 m) = 1.94-1.99 m
        #   * 22% dedicated near-range overhead smash drills (0.15-1.05 m, 1.65-1.95 m, shot_arc in [-1.0, -0.5])
        #     + 15% overhead feeds inside the 78% full-court 0.25-4.50 m sprint distribution!
        self.hit.jump_smash_drill_prob = 0.18
        self.hit.jump_smash_dist_range = (0.15, 1.05)
        self.hit.jump_smash_flight_range = (1.05, 1.55)
        self.hit.high_intercept_prob = 0.15
        self.hit.high_intercept_height = (1.65, 1.95)
        self.hit.approach_z_hi = 2.30
        self.hit.rally_recover_s = (0.70, 1.30)
        self.hit.pool_fraction = 0.15
        self.hit.ball_obs_noise_m = 0.015
        self.hit.inflight_push_prob = 0.20

        # Stratified buckets provide full-spectrum distance coverage directly from step 0
        self.hit_curriculum.enabled = False
        self.hit_curriculum.per_env_dist = False
        self.hit_curriculum.dist_levels = (2.0, 2.3, 2.6, 3.0, 3.4, 3.9, 4.5)

        # 1. Clean sprint unlock (lean shaping so pure hitting + target accuracy dominate >75% of total return!)
        self.curriculum.speed_caps = (
            (0.85, 0.55, 0.45),
            (2.0, 1.5, 1.3),
            (4.0, 3.2, 2.6),
        )
        self.rewards.a_brake = 7.0
        self.rewards.subtract_zero_baseline = True  # zero velocity reward at v=0 -> no standing/marching annuity!
        self.rewards.both_feet_air = 0.0  # allow true airborne sprint flight phase
        self.rewards.feet_air_time = 0.15
        self.rewards.air_time_floor = 0.0
        self.rewards.action_rate_legs_scale = 20.0  # allow high-cadence hip/knee stride turnover
        self.rewards.clearance_band = (0.04, 0.30)  # allow athletic knee lift
        self.rewards.foot_slip = -0.02
        self.rewards.vel_track_narrow = 1.5
        self.rewards.vel_track_wide = 0.7
        self.rewards.vel_track_lin = 3.5
        self.rewards.progress_best = 1.8
        self.rewards.arrive_speed_bonus = 2.0
        self.hit_rewards.chase_progress_per_m = 2.0
        self.hit_rewards.chase_vel_weight = 4.8
        self.hit_rewards.chase_vel_target = 3.4
        # Nearest-side forehand/backhand striking stance anchor: stay 30 cm behind & 50 cm left (forehand)
        # or 35 cm right (backhand) of the shuttle — saves running distance AND opens T1's 10x larger forehand!
        self.hit_rewards.use_stance_anchor = True
        self.hit_rewards.forehand_y_bias = 0.25
        self.hit_rewards.forehand_y_offset = 0.50
        self.hit_rewards.backhand_y_offset = 0.35
        self.hit_rewards.stance_x_back_offset = 0.30
        self.hit_rewards.chase_vel_radius = 0.55
        self.hit_rewards.chase_turn_boost = 0.0  # OFF: never spin back to net like a track sprinter!
        self.hit_rewards.chase_turn_radius = 1.05
        # Allow full +/-90 deg lateral cross-over badminton sprint footwork; strictly penalize >90 deg back-to-net!
        self.hit_rewards.face_net_chase_weight = -1.0
        self.hit_rewards.face_net_free_yaw_rad = 1.57
        self.hit_rewards.clean_stroke_bonus = 2.0  # mild posture tiebreaker for un-jammed forehand/backhand strikes
        self.hit_rewards.sprint_grav_scale = 0.08  # athletic sprint acceleration lean
        self.hit_rewards.sprint_dist_thresh = 0.45

        # Strictly contact-coupled airborne jump-smash (ZERO unconditional pre-hit bunny-hop bribes!)
        # Turning off jump_takeoff/jump_apex stops 79% early bunny-hop spam; high airborne_contact_bonus (+16,
        # 25% at contact + 75% on 40 ms net_clear) rewards jumping ONLY when synchronized with a high-point strike.
        self.hit_rewards.interval_approach_active = 1.0
        self.hit_rewards.use_tempo_arc = True
        self.hit_rewards.arc_match = 4.0
        self.hit_rewards.smash_bonus_weight = 5.0
        self.hit_rewards.jump_takeoff_weight = 0.0
        self.hit_rewards.jump_apex_weight = 0.0
        self.hit_rewards.airborne_contact_bonus = 16.0
        self.hit_rewards.smash_wait_low_scale = 1.0
        self.hit_rewards.jump_window_s = 0.55
        self.hit_rewards.jump_height_hi = 1.15

        # 2. Lean survival/stability footprint (cut +13.8 pts/ep positive smooth annuities down to ~2.0 pts/ep!)
        self.rewards.root_height = -0.15
        self.hit_rewards.root_height_band = (0.50, 0.68)  # relaxed to 1.15 m during jump & landing window!
        self.hit_rewards.chassis_smooth = 0.0
        self.hit_rewards.foot_impact_soft = 0.05
        self.hit_rewards.foot_impact_bw_thresh = 2.8
        self.hit_rewards.knee_ankle_smooth = 0.0
        self.hit_rewards.arm_elastic_damp = 0.0
        self.hit_rewards.arm_damp_swing_scale = 0.0

        # 3. Full-power unleashed (real hardware motor limits only) + lightweight head gimbal lock
        self.rewards.torque = 0.0
        self.hit_rewards.joint_power = 0.0
        self.hit_rewards.head_quiet = 0.15

        # Pure outcome-dominant target-tracking & unconditional all-out chase contract (>75% of total return):
        #   * land_in = 0.0: NO generic "anywhere in bounds" bonus — all placement reward concentrates
        #     strictly on hitting the commanded (target_x, target_y) with commanded shot_arc!
        #   * miss = 0.0: unconditional all-out chase to the true physical reach envelope.
        #   * clawback_cap = 22.0 + fall_2b = -8.0: ensures suicide-dives after a high-value hit never profit.
        self.hit_rewards.miss = 0.0
        self.hit_rewards.contact_sweet = 5.0
        self.hit_rewards.contact_frame_2b = 2.0
        self.hit_rewards.net_cross = 5.0
        self.hit_rewards.land_in = 0.0
        self.hit_rewards.land_acc_exp = 16.0
        self.hit_rewards.land_acc_lin = 0.8
        self.hit_rewards.land_acc_sigma = 1.0
        self.hit_rewards.fall_2b = -8.0
        self.hit_rewards.clawback_cap = 22.0
        self.termination.max_tilt_rad = 1.15


@configclass
class T1Be2eHit2CFastEnvCfg(T1Be2eHit2CEnvCfg):
    """Stage 2C fast 500 Hz (2 ms x 10) turbo-sprint & elastic hitting (100% tunnel-free up to 18 m/s; 2.5x faster)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )
