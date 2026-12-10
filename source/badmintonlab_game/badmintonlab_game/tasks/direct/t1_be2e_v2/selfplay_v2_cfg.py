"""Stage 3 dual-agent 1 ms PhysX self-play configuration for ``be2e_v2`` (ready-stance spawn)."""

from __future__ import annotations

import math

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

from badmintonlab_game.be2e_v2.ready_anchor import (
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    V2_SERVE_SPAWN_X,
    V2_SERVE_SPAWN_Y,
    V2_SERVE_SPAWN_YAW,
    ordered_joint_tensor,
)
from badmintonlab_game.be2e_v2.spawn_robustness import (
    ROBUST_RECEIVE_SPAWN_X,
    ROBUST_RECEIVE_SPAWN_Y,
    ROBUST_RECEIVE_SPAWN_YAW,
    ROBUST_SERVE_SPAWN_X,
    ROBUST_SERVE_SPAWN_Y,
    ROBUST_SERVE_SPAWN_YAW,
    sample_role_aware_spawn,
)
from badmintonlab_game.tasks.direct.t1_be2e.selfplay_cfg import (
    Be2eSelfPlayCfg,
    Be2eTacticalPPORunnerCfg,
    T1Be2eSelfPlayEnvCfg,
)


def reset_v2_ready_robot(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    side: int,
    *,
    role_aware: bool = False,
) -> None:
    """Spawn in ``q_ready``; only the post-shuttle event may request role-aware sampling."""
    if len(env_ids) == 0:
        return
    robot: Articulation = env.scene[asset_cfg.name]
    k = len(env_ids)
    dev = robot.device

    if role_aware:
        x, y, yaw = sample_role_aware_spawn(
            env.initial_hitter[env_ids],
            side,
            serve_x=env.cfg.selfplay.serve_spawn_x,
            serve_y=env.cfg.selfplay.serve_spawn_y,
            serve_yaw=env.cfg.selfplay.serve_spawn_yaw,
            receive_x=env.cfg.selfplay.receive_spawn_x,
            receive_y=env.cfg.selfplay.receive_spawn_y,
            receive_yaw=env.cfg.selfplay.receive_spawn_yaw,
        )
    else:
        # Legacy calibrated-spawn behavior is bit-for-bit preserved for old runs.
        x_lo, x_hi = V2_SERVE_SPAWN_X if side == 0 else (-V2_SERVE_SPAWN_X[1], -V2_SERVE_SPAWN_X[0])
        y_lo, y_hi = V2_SERVE_SPAWN_Y if side == 0 else (-V2_SERVE_SPAWN_Y[1], -V2_SERVE_SPAWN_Y[0])
        yaw_lo, yaw_hi = (
            V2_SERVE_SPAWN_YAW if side == 0 else (math.pi + V2_SERVE_SPAWN_YAW[0], math.pi + V2_SERVE_SPAWN_YAW[1])
        )
        x = x_lo + torch.rand(k, device=dev) * (x_hi - x_lo)
        y = y_lo + torch.rand(k, device=dev) * (y_hi - y_lo)
        yaw = yaw_lo + torch.rand(k, device=dev) * (yaw_hi - yaw_lo)

    root_state = robot.data.default_root_state[env_ids].clone()
    root_state[:, 0] = env.scene.env_origins[env_ids, 0] + x
    root_state[:, 1] = env.scene.env_origins[env_ids, 1] + y
    root_state[:, 2] = env.scene.env_origins[env_ids, 2] + READY_ROOT_Z
    root_state[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(k, device=dev),
        torch.full((k,), READY_PITCH_RAD, device=dev),
        yaw,
    )
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    q_ready = ordered_joint_tensor(Q_READY_DICT, list(robot.joint_names)).to(dev)
    q0 = q_ready.unsqueeze(0).expand(k, -1).clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, env_ids=env_ids)


def reset_v2_role_aware_robot(env, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, side: int) -> None:
    """Post-shuttle optional robust reset; legacy runs consume no extra random samples."""
    if not bool(getattr(env.cfg.selfplay, "role_aware_spawn", False)):
        return
    if side == 0:
        probability = float(env.cfg.selfplay.role_aware_spawn_probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("role_aware_spawn_probability must be in [0, 1]")
        env._v9_role_aware_reset_mask = torch.rand(len(env_ids), device=env.device) < probability
    reset_mask = env._v9_role_aware_reset_mask
    selected = env_ids[reset_mask]
    if len(selected):
        reset_v2_ready_robot(env, selected, asset_cfg, side, role_aware=True)


@configclass
class Be2eV2SelfPlayCfg(Be2eSelfPlayCfg):
    """Stage 3 ``be2e_v2`` self-play knobs."""

    v2_action_target_overshoot_scale: float = 2.2
    latch_time_s: float = 0.28
    offset_max_xy: float = 0.65
    offset_max_yaw: float = 1.25
    offset_h_min: float = 0.54
    offset_h_max: float = 0.70

    # Opt-in V9 distribution: distinct, reasonable server and receiver starts.
    # False preserves the historical narrow-spawn behavior of every old run.
    role_aware_spawn: bool = False
    role_aware_spawn_probability: float = 1.0
    serve_spawn_x: tuple[float, float] = ROBUST_SERVE_SPAWN_X
    serve_spawn_y: tuple[float, float] = ROBUST_SERVE_SPAWN_Y
    serve_spawn_yaw: tuple[float, float] = ROBUST_SERVE_SPAWN_YAW
    receive_spawn_x: tuple[float, float] = ROBUST_RECEIVE_SPAWN_X
    receive_spawn_y: tuple[float, float] = ROBUST_RECEIVE_SPAWN_Y
    receive_spawn_yaw: tuple[float, float] = ROBUST_RECEIVE_SPAWN_YAW


@configclass
class T1Be2eV2SelfPlayEnvCfg(T1Be2eSelfPlayEnvCfg):
    """Exact 1 ms x 20 dual-agent court with ``q_ready`` spawns matching ``player_v2_cfg.py``."""

    selfplay: Be2eV2SelfPlayCfg = Be2eV2SelfPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_robot_0_root = EventTerm(
            func=reset_v2_ready_robot,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
        )
        self.events.reset_robot_1_root = EventTerm(
            func=reset_v2_ready_robot,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
        )
        self.events.reset_robot_0_joints = None
        self.events.reset_robot_1_joints = None
        # Always register these post-shuttle terms so Hydra can enable the role-aware
        # distribution after config construction.  They are no-ops for legacy runs.
        self.events.reset_z_role_aware_robot_0 = EventTerm(
            func=reset_v2_role_aware_robot,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0},
        )
        self.events.reset_z_role_aware_robot_1 = EventTerm(
            func=reset_v2_role_aware_robot,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1},
        )
        self.scene.num_envs = 8192


@configclass
class V2Stage3PPORunnerCfg(Be2eTacticalPPORunnerCfg):
    experiment_name = "t1_be2e_v2_s3"
    max_iterations = 400
    save_interval = 25
