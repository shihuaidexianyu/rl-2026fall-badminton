"""Stage 2A configurations for the clean-sheet ``be2e_v2`` lower-body chassis & attractor."""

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
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, STAGE2A_CRITIC_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_ROOT_Z
from badmintonlab_game.be2e_v2.rewards_2a import Stage2ARewardWeights
from badmintonlab_game.skill.contract import ACTUATOR_DELAY_S, DECIMATION, PHYSICS_DT
from badmintonlab_game.tasks.direct.t1_be2e.contact_sensor import Be2eContactSensor
from badmintonlab_game.tasks.direct.t1_be2e.loco_cfg import FALL_BODIES, SUPPORT_BODIES
from badmintonlab_game.tasks.manager_based.badmintonlab_game.badminton_scene_cfg import (
    DualAgentSceneCfg,
    _racket_sensor,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.mdp.events import spawn_urdf_with_racket_material

_OFFICIAL_SCENE = DualAgentSceneCfg(num_envs=1, env_spacing=15.0)
_GROUND_PRIM = _racket_sensor(0, ground=True).filter_prim_paths_expr[0]
_ROBOT_PRIM = "{ENV_REGEX_NS}/Robot0"

SUBTASK_SPRINT_STOP: int = 0
SUBTASK_HEIGHT_LUNGE: int = 1
SUBTASK_READY_STAND: int = 2
SUBTASK_NAMES_V2: tuple[str, ...] = ("sprint_stop", "height_lunge", "ready_stand")


def _contact_sensor(bodies: tuple[str, ...], history: int, target: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        class_type=Be2eContactSensor,
        prim_path=f"{_ROBOT_PRIM}/({'|'.join(bodies)})",
        history_length=history,
        track_air_time=False,
        force_threshold=1.0,
        filter_prim_paths_expr=[target],
    )


@configclass
class T1Be2eV2SceneCfg(InteractiveSceneCfg):
    """Single-robot T1 scene matching ``eval-play`` physics (no active shuttle collision in Stage 2A)."""

    terrain = _OFFICIAL_SCENE.terrain
    robot = BOOSTER_T1_CFG.replace(prim_path=_ROBOT_PRIM)
    # Keep a parked shuttle only because court.spawn_net_collider references sibling Shuttle in FilteredPairsAPI.
    shuttle = _OFFICIAL_SCENE.shuttle
    feet_contact = _contact_sensor(("left_foot_link", "right_foot_link"), DECIMATION, _GROUND_PRIM)
    fall_contact = _contact_sensor(FALL_BODIES, DECIMATION, _GROUND_PRIM)
    support_contact = _contact_sensor(SUPPORT_BODIES, DECIMATION, _GROUND_PRIM)
    dome_light = _OFFICIAL_SCENE.dome_light

    def __post_init__(self):
        super().__post_init__()
        self.robot.spawn = dataclasses.replace(
            self.robot.spawn, merge_fixed_joints=False, func=spawn_urdf_with_racket_material
        )
        self.shuttle = dataclasses.replace(
            self.shuttle,
            spawn=dataclasses.replace(
                self.shuttle.spawn,
                physics_material_path="/World/PhysicsMaterials/shuttle_v2",
                visual_material_path="/World/Looks/shuttle_v2",
            ),
        )


@configclass
class Stage2ATerminationCfg:
    min_root_height: float = 0.40
    max_tilt_rad: float = 1.05
    contact_force: float = 3.0


@configclass
class Stage2ATaskCfg:
    """Task mix, unconstrained pure-sim speeds, lunge height band, and upper-body disturbance."""

    subtask_weights: tuple[float, float, float] = (0.55, 0.22, 0.23)
    # Isotropic pure-sim speed cap (fwd, lat, back) m/s to prevent backward-turn vel_track reward hacking
    speed_caps: tuple[float, float, float] = (3.5, 3.5, 3.5)
    sprint_bounds: tuple[float, float, float, float] = (-7.5, -0.6, -3.5, 3.5)
    sprint_dist_range: tuple[float, float] = (1.0, 6.5)
    face_net_prob: float = 0.50
    face_travel_prob: float = 0.35
    retarget_prob: float = 0.25
    retarget_delay_s: tuple[float, float] = (0.5, 1.3)
    sprint_non_strike_prob: float = 0.70
    height_range: tuple[float, float] = (0.54, 0.70)
    nominal_height: float = READY_ROOT_Z
    # 90% athletic ready-stance spawn, 10% official default_q fallback
    default_q_spawn_prob: float = 0.10
    # Upper-body disturbance mode probabilities: (ready, explosive_swing, random_pose)
    upper_mode_weights: tuple[float, float, float] = (0.20, 0.60, 0.20)
    stand_quiet_frac: float = 0.50
    push_interval_s: tuple[float, float] = (1.2, 2.2)
    push_vel_range: tuple[float, float] = (0.25, 0.75)


@configclass
class T1Be2eV2Stage2AEnvCfg(DirectRLEnvCfg):
    """Exact ``eval-play`` 1 ms x 20 Stage 2A environment (12-DoF leg actions, 160/184 obs)."""

    decimation = DECIMATION
    episode_length_s = 8.0
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )
    scene: T1Be2eV2SceneCfg = T1Be2eV2SceneCfg(num_envs=16384, env_spacing=15.0, replicate_physics=True)
    court: BadmintonCourtCfg = BadmintonCourtCfg()

    action_space = NUM_LEG_JOINTS
    observation_space = STAGE2A_ACTOR_DIM
    state_space = STAGE2A_CRITIC_DIM

    action_target_overshoot_scale: float = 2.2
    delay_s: tuple[float, float] = ACTUATOR_DELAY_S
    gravity_z: float = -9.81
    shuttle_park_local: tuple[float, float, float] = (5.5, 4.0, 3.0)

    task: Stage2ATaskCfg = Stage2ATaskCfg()
    termination: Stage2ATerminationCfg = Stage2ATerminationCfg()
    rewards: Stage2ARewardWeights = Stage2ARewardWeights()

    def __post_init__(self):
        for sensor in ("feet_contact", "fall_contact", "support_contact"):
            getattr(self.scene, sensor).history_length = self.decimation
        apply_delay_bounds(self.scene.robot.actuators, self.sim.dt, self.delay_s)
        self.viewer.origin_type = "world"
        self.viewer.eye = (-1.0, -6.0, 3.0)
        self.viewer.lookat = (-3.5, 0.0, 0.7)
        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)


@configclass
class T1Be2eV2Stage2AFastEnvCfg(T1Be2eV2Stage2AEnvCfg):
    """Ball-free 5 ms x 4 Stage 2A pretraining (approx. 5-8x faster; always polish at 1 ms)."""

    decimation = 4
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**22, gpu_max_rigid_contact_count=2**23),
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32768
        self.scene.robot.spawn = dataclasses.replace(
            self.scene.robot.spawn,
            articulation_props=dataclasses.replace(
                self.scene.robot.spawn.articulation_props,
                enabled_self_collisions=True,
                solver_position_iteration_count=6,
                solver_velocity_iteration_count=2,
            ),
        )
