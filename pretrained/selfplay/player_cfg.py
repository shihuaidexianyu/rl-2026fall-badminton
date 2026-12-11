"""Player configuration for the 115-D hierarchical badminton policy in ``BadmintonLab-Game-Play``.

Self-contained (zero external repository imports): defines only own-robot initial pose/joints
(calibrated athletic ready stance ``_Q_READY_DICT``, ``_READY_ROOT_Z = 0.654816``, +5 deg forward
pitch) and 115-D court-local observations. All side canonicalization, trajectory processing, neural
policy inference, and joint target mapping execute inside the accompanying TorchScript ``policy.pt``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp import (
    base_ang_vel,
    joint_pos_rel,
    joint_vel_rel,
    projected_gravity,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# Automatically detects player0_cfg vs player1_cfg by module filename when copied verbatim
# into eval-play; can also be overridden explicitly by setting SIDE = 0 or SIDE = 1.
SIDE = 1 if globals().get("__name__", "").endswith("player1_cfg") else 0
OPPONENT = 1 - SIDE

_READY_ROOT_Z = 0.654816
_READY_PITCH_RAD = math.radians(5.0)
# Centered ready spawn box inside the player's own half-court (180-deg symmetric across sides).
_SPAWN_X = (-3.02, -2.90) if SIDE == 0 else (2.90, 3.02)
_SPAWN_Y = (-0.08, 0.02) if SIDE == 0 else (-0.02, 0.08)
_SPAWN_YAW = (-0.04, 0.04) if SIDE == 0 else (math.pi - 0.04, math.pi + 0.04)

_Q_READY_DICT: dict[str, float] = {
    "AAHead_yaw": 0.0,
    "Head_pitch": 0.0,
    "Waist": 0.0,
    "Left_Shoulder_Pitch": -0.5857,
    "Right_Shoulder_Pitch": -0.5857,
    "Left_Shoulder_Roll": -1.1362,
    "Right_Shoulder_Roll": 1.1362,
    "Left_Elbow_Pitch": -0.6583,
    "Right_Elbow_Pitch": -0.6583,
    "Left_Elbow_Yaw": -1.4425,
    "Right_Elbow_Yaw": 1.4425,
    "Left_Hip_Pitch": -0.5825,
    "Right_Hip_Pitch": -0.5825,
    "Left_Hip_Roll": 0.1200,
    "Right_Hip_Roll": 0.1200,
    "Left_Hip_Yaw": -0.0646,
    "Right_Hip_Yaw": 0.0646,
    "Left_Knee_Pitch": 0.7854,
    "Right_Knee_Pitch": 0.7854,
    "Left_Ankle_Pitch": -0.2940,
    "Right_Ankle_Pitch": -0.2940,
    "Left_Ankle_Roll": -0.1362,
    "Right_Ankle_Roll": 0.1362,
}


def side_flag(env: ManagerBasedEnv, side: int) -> torch.Tensor:
    return torch.full((env.num_envs, 1), float(side), device=env.device)


def root_position_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.root_pos_w - env.scene.env_origins


def root_velocity_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.root_lin_vel_w


def root_orientation(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.root_quat_w


def body_position_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, body_name: str) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    body_id = robot.find_bodies(body_name)[0][0]
    return robot.data.body_link_pos_w[:, body_id] - env.scene.env_origins


def body_velocity_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, body_name: str) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    body_id = robot.find_bodies(body_name)[0][0]
    return robot.data.body_com_lin_vel_w[:, body_id]


def body_orientation(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, body_name: str) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    body_id = robot.find_bodies(body_name)[0][0]
    return robot.data.body_link_quat_w[:, body_id]


def ball_position_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    ball: RigidObject = env.scene[asset_cfg.name]
    return ball.data.root_pos_w - env.scene.env_origins


def ball_velocity_court(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    ball: RigidObject = env.scene[asset_cfg.name]
    return ball.data.root_lin_vel_w


def mark_policy_reset(env: ManagerBasedEnv, env_ids: torch.Tensor | None, side: int) -> None:
    """Mark courts on reset; ``reset_flag`` emits a one-shot 1.0 on the next observation."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    name = f"_policy_reset_flag_{side}"
    flags = getattr(env, name, None)
    if flags is None:
        flags = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        setattr(env, name, flags)
    flags[env_ids] = True


def reset_flag(env: ManagerBasedEnv, side: int) -> torch.Tensor:
    name = f"_policy_reset_flag_{side}"
    flags = getattr(env, name, None)
    if flags is None:
        return torch.zeros((env.num_envs, 1), dtype=torch.float32, device=env.device)
    result = flags.to(dtype=torch.float32).unsqueeze(-1)
    flags.zero_()
    return result


def reset_own_robot_ready_pose(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg
) -> None:
    """Initialize own robot strictly to calibrated athletic ready stance (``q_ready`` + ``READY_ROOT_Z``)."""
    robot: Articulation = env.scene[asset_cfg.name]
    dev = robot.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=dev)
    if len(env_ids) == 0:
        return
    k = len(env_ids)

    side = 1 if asset_cfg.name.endswith("1") else 0
    spawn_x = (-3.02, -2.90) if side == 0 else (2.90, 3.02)
    spawn_y = (-0.08, 0.02) if side == 0 else (-0.02, 0.08)
    spawn_yaw = (-0.04, 0.04) if side == 0 else (math.pi - 0.04, math.pi + 0.04)

    x = spawn_x[0] + torch.rand(k, device=dev) * (spawn_x[1] - spawn_x[0])
    y = spawn_y[0] + torch.rand(k, device=dev) * (spawn_y[1] - spawn_y[0])
    yaw = spawn_yaw[0] + torch.rand(k, device=dev) * (spawn_yaw[1] - spawn_yaw[0])

    root_state = robot.data.default_root_state[env_ids].clone()
    root_state[:, 0] = env.scene.env_origins[env_ids, 0] + x
    root_state[:, 1] = env.scene.env_origins[env_ids, 1] + y
    root_state[:, 2] = env.scene.env_origins[env_ids, 2] + _READY_ROOT_Z
    root_state[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(k, device=dev),
        torch.full((k,), _READY_PITCH_RAD, device=dev),
        yaw,
    )
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    q_ready = torch.tensor([_Q_READY_DICT[name] for name in robot.joint_names], dtype=torch.float32, device=dev)
    q0 = q_ready.unsqueeze(0).expand(k, -1).clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, env_ids=env_ids)


if SIDE == 0:

    @configclass
    class EventsCfg:
        mark_player_0_policy_reset = EventTerm(func=mark_policy_reset, mode="reset", params={"side": 0})
        reset_player_0_ready = EventTerm(
            func=reset_own_robot_ready_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_0")},
        )

else:

    @configclass
    class EventsCfg:
        mark_player_1_policy_reset = EventTerm(func=mark_policy_reset, mode="reset", params={"side": 1})
        reset_player_1_ready = EventTerm(
            func=reset_own_robot_ready_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot_1")},
        )


@configclass
class ObsCfg(ObsGroup):
    side = ObsTerm(func=side_flag, params={"side": SIDE})
    root_pos = ObsTerm(func=root_position_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    root_vel = ObsTerm(func=root_velocity_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    root_quat = ObsTerm(func=root_orientation, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    gravity_b = ObsTerm(func=projected_gravity, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    ang_vel_b = ObsTerm(func=base_ang_vel, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    q_rel_default = ObsTerm(func=joint_pos_rel, scale=1.0, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    qd = ObsTerm(func=joint_vel_rel, scale=1.0, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}")})
    pelvis_pos = ObsTerm(
        func=body_position_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "Waist"}
    )
    pelvis_vel = ObsTerm(
        func=body_velocity_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "Waist"}
    )
    pelvis_quat = ObsTerm(
        func=body_orientation, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "Waist"}
    )
    left_foot_pos = ObsTerm(
        func=body_position_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "left_foot_link"}
    )
    right_foot_pos = ObsTerm(
        func=body_position_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "right_foot_link"}
    )
    left_foot_vel = ObsTerm(
        func=body_velocity_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "left_foot_link"}
    )
    right_foot_vel = ObsTerm(
        func=body_velocity_court, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "right_foot_link"}
    )
    racket_pos = ObsTerm(
        func=body_position_court,
        params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "racket_sweet_spot"},
    )
    racket_vel = ObsTerm(
        func=body_velocity_court,
        params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "racket_sweet_spot"},
    )
    racket_quat = ObsTerm(
        func=body_orientation, params={"asset_cfg": SceneEntityCfg(f"robot_{SIDE}"), "body_name": "racket_link"}
    )
    opp_pos = ObsTerm(func=root_position_court, params={"asset_cfg": SceneEntityCfg(f"robot_{OPPONENT}")})
    opp_vel = ObsTerm(func=root_velocity_court, params={"asset_cfg": SceneEntityCfg(f"robot_{OPPONENT}")})
    opp_quat = ObsTerm(func=root_orientation, params={"asset_cfg": SceneEntityCfg(f"robot_{OPPONENT}")})
    opp_gravity_b = ObsTerm(func=projected_gravity, params={"asset_cfg": SceneEntityCfg(f"robot_{OPPONENT}")})
    ball_pos = ObsTerm(func=ball_position_court, params={"asset_cfg": SceneEntityCfg("shuttle")})
    ball_vel = ObsTerm(func=ball_velocity_court, params={"asset_cfg": SceneEntityCfg("shuttle")})
    reset = ObsTerm(func=reset_flag, params={"side": SIDE})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
