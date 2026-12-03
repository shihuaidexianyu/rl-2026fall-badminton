"""Stage 2B configurations for ``be2e_v2`` (strictly 1 ms x 20 upper-body hitting + 4D lower-body offsets)."""

from __future__ import annotations

import dataclasses

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import BadmintonCourtCfg, create_badminton_court
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e.actuator_delay import apply_delay_bounds
from badmintonlab_game.be2e_v2.obs_2b import (
    DEFAULT_LEG_RESIDUAL_SCALE,
    DEFAULT_OFFSET_RESIDUAL_SCALE,
    DEFAULT_UPPER_RESIDUAL_SCALE,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2B_CRITIC_DIM,
    STAGE2C_ACTION_DIM,
)
from badmintonlab_game.be2e_v2.rewards_2b import Stage2BRewardWeights
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, DECIMATION, PHYSICS_DT
from badmintonlab_game.tasks.direct.t1_be2e.contact_sensor import Be2eContactSensor

from .stage2a_cfg import (
    _ROBOT_PRIM,
    Stage2ATerminationCfg,
    T1Be2eV2SceneCfg,
)

_SHUTTLE_PRIM = "{ENV_REGEX_NS}/Shuttle"

SUBTASK_2B_SERVE: int = 0
SUBTASK_2B_RECEIVE: int = 1
SUBTASK_2B_RALLY: int = 2
SUBTASK_2B_NAMES: tuple[str, ...] = ("serve", "receive", "rally")


@configclass
class T1Be2eV2Stage2BSceneCfg(T1Be2eV2SceneCfg):
    """Exact ``eval-play`` scene with racket-shuttle 1 ms contact sensor history."""

    racket_contact = ContactSensorCfg(
        class_type=Be2eContactSensor,
        prim_path=f"{_ROBOT_PRIM}/racket_link",
        history_length=DECIMATION,
        track_air_time=False,
        force_threshold=1.0,
        filter_prim_paths_expr=[_SHUTTLE_PRIM],
    )

    def __post_init__(self):
        super().__post_init__()
        self.robot.spawn = dataclasses.replace(
            self.robot.spawn,
            articulation_props=dataclasses.replace(
                self.robot.spawn.articulation_props,
                enabled_self_collisions=True,
                solver_position_iteration_count=6,
                solver_velocity_iteration_count=2,
            ),
        )


@configclass
class Stage2BTaskCfg:
    """Task mix (15% serve, 60% receive, 25% multi-rally), symmetric FH/BH drills, and latch rules."""

    subtask_weights: tuple[float, float, float] = (0.25, 0.50, 0.25)

    # Receive feed distance curriculum (m): starts close for symmetric FH/BH contact, expands full-court
    receive_dist_init: float = 0.75
    receive_dist_min: float = 0.25
    receive_dist_max: float = 3.20
    receive_dist_step: float = 0.30
    receive_curriculum_up_rate: float = 0.72
    receive_curriculum_down_rate: float = 0.40
    receive_flight_s: tuple[float, float] = (0.75, 1.35)
    receive_hit_height: tuple[float, float] = (0.55, 1.65)
    high_intercept_prob: float = 0.20
    high_intercept_height: tuple[float, float] = (1.45, 1.68)
    receive_max_req_speed: float = 2.6
    receive_min_time_margin: float = 0.35
    receive_target_bounds: tuple[float, float, float, float] = (-6.2, -0.6, -2.35, 2.35)
    receive_spawn_bounds: tuple[float, float, float, float] = (-5.0, -1.6, -1.7, 1.7)
    receive_yaw_jitter: float = 0.35

    # Serve settings matching eval-play drop (-2.55, 0.0, 2.20) + 1.15 m fault rule
    serve_jitter_xy: float = 0.20
    serve_jitter_yaw: float = 0.12
    serve_release_delay_s: float = 0.04

    # Opponent-court placement & arc commands
    target_x_range: tuple[float, float] = (0.9, 6.1)
    target_y_abs_max: float = 2.25
    arc_range: tuple[float, float] = (-1.0, 1.0)

    # Multi-rally & compact post-hit throughput settings
    rally_max_shots: tuple[int, int] = (2, 4)
    rally_recover_s: tuple[float, float] = (0.85, 1.40)
    single_post_hit_s: float = 0.65
    post_contact_park_s: float = 0.16
    home_defense_x: tuple[float, float] = (-4.2, -3.0)
    home_defense_y: float = 0.60

    # End-phase command latch threshold (s): freezes (target_xy, arc, i_non_strike, required_face)
    latch_time_s: float = 0.28
    approach_window_s: float = 0.65

    # 90% athletic ready-stance spawn, 10% default_q fallback (eval-play robustness)
    default_q_spawn_prob: float = 0.10

    # Stage 2B 4D lower-body offset bounds
    offset_max_xy: float = 0.65
    offset_max_yaw: float = 1.25
    offset_h_min: float = 0.54
    offset_h_max: float = 0.70

    # Exploration bridge anneal (bridge_init -> bridge_min over bridge_anneal_steps)
    bridge_init: float = 1.0
    bridge_min: float = 0.20
    bridge_anneal_steps: int = 40_000


@configclass
class T1Be2eV2Stage2BEnvCfg(DirectRLEnvCfg):
    """Strictly ``1 ms x 20`` Stage 2B hitting environment with frozen Stage 2A lower-body chassis."""

    decimation = DECIMATION
    episode_length_s = 12.0
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )
    scene: T1Be2eV2Stage2BSceneCfg = T1Be2eV2Stage2BSceneCfg(num_envs=8192, env_spacing=15.0, replicate_physics=True)
    court: BadmintonCourtCfg = BadmintonCourtCfg()

    action_space = STAGE2B_ACTION_DIM
    observation_space = STAGE2B_ACTOR_DIM
    state_space = STAGE2B_CRITIC_DIM

    # Path to verified frozen Stage 2A checkpoint (.pt). Empty string uses zero leg actions (unit-test fallback).
    stage2a_checkpoint: str = ""
    # Optional frozen Stage 2B checkpoint (.pt) for Stage 2C dual-frozen residual adapter mode.
    stage2b_base_checkpoint: str = ""
    # Stage 2C bounded residual scales (>0 enables 25-D residual actions over frozen 2A and/or frozen 2B).
    upper_residual_scale: float = 0.0
    offset_residual_scale: float = 0.0
    leg_residual_scale: float = 0.0

    action_target_overshoot_scale: float = 2.2
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S
    gravity_z: float = BS.GRAVITY_Z
    shuttle_drag_k: float = BS.DRAG_K
    shuttle_mass: float = BS.MASS
    hit_contact_threshold: float = 0.5
    shuttle_park_local: tuple[float, float, float] = (5.5, 4.0, 3.0)

    task: Stage2BTaskCfg = Stage2BTaskCfg()
    termination: Stage2ATerminationCfg = Stage2ATerminationCfg()
    rewards: Stage2BRewardWeights = Stage2BRewardWeights()

    def __post_init__(self):
        # Enforce strict 1 ms physics whenever shuttle-racket collisions are active (Phase 0 tunneling proof).
        if abs(self.sim.dt - PHYSICS_DT) > 1e-6 or self.decimation != DECIMATION:
            raise ValueError(
                f"Stage 2B requires exact 1 ms x 20 physics (got dt={self.sim.dt}, decimation={self.decimation})"
            )
        for sensor in ("feet_contact", "fall_contact", "support_contact", "racket_contact"):
            getattr(self.scene, sensor).history_length = self.decimation
        apply_delay_bounds(self.scene.robot.actuators, self.sim.dt, self.delay_s)
        self.viewer.origin_type = "world"
        self.viewer.eye = (-1.0, -6.5, 3.2)
        self.viewer.lookat = (-2.0, 0.0, 1.0)
        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)


@configclass
class T1Be2eV2Stage2CEnvCfg(T1Be2eV2Stage2BEnvCfg):
    """Stage 2C dual-frozen whole-body residual co-adaptation (frozen Stage 2A + frozen Stage 2B + 25-D adapter)."""

    action_space = STAGE2C_ACTION_DIM
    upper_residual_scale: float = DEFAULT_UPPER_RESIDUAL_SCALE
    offset_residual_scale: float = DEFAULT_OFFSET_RESIDUAL_SCALE
    leg_residual_scale: float = DEFAULT_LEG_RESIDUAL_SCALE

    def __post_init__(self):
        super().__post_init__()
        # Start directly at full-court 3.2 m range with smooth bridge anneal (preserves 97%+ contact/clear!).
        self.task.receive_dist_init = self.task.receive_dist_max
        self.task.bridge_init = 0.75
        self.task.bridge_min = 0.35
        self.task.bridge_anneal_steps = 15_000
