"""AMP 判别器用的状态特征，以及参考动作数据集。

改编自课程组 BadmintonLab-Motion 的 ``tasks/amp_motion.py``（MIT 许可，Copyright (c) 2026 BadmintonLab1898）。
参考动作一侧的特征计算与原版逐行相同，改动只有两处：

1. 只保留 T1 的 23 个关节；
2. 参考动作可以用多个文件名模式挑选，例如站立加八方向步法。

每帧状态 52 维：躯干线速度、角速度（躯干坐标系）、23 个关节角（绝对角度）、23 个关节角速度。
判别器看连续 4 帧（相邻两帧相隔一个控制步 20 ms，参考动作为 50 fps）。
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

T1_DOF_NAMES = (
    "AAHead_yaw",
    "Head_pitch",
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
    "Waist",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
)
TRANSITION_STEPS = 4
STATE_DIM = 3 + 3 + 2 * len(T1_DOF_NAMES)
DEFAULT_MOTION_DIR = Path(__file__).resolve().parents[1] / "data" / "t1"


def _normalize_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-8)


def _quaternion_conjugate(quaternion: torch.Tensor) -> torch.Tensor:
    result = quaternion.clone()
    result[..., 1:] = -result[..., 1:]
    return result


def _quaternion_multiply(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """标量在前（wxyz）的四元数乘法。"""
    lw, lx, ly, lz = lhs.unbind(dim=-1)
    rw, rx, ry, rz = rhs.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def _quaternion_rotate_inverse(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    vector_quaternion = torch.cat((torch.zeros_like(vector[..., :1]), vector), dim=-1)
    return _quaternion_multiply(_quaternion_multiply(_quaternion_conjugate(quaternion), vector_quaternion), quaternion)[
        ..., 1:
    ]


def _make_quaternion_sequence_continuous(quaternion: torch.Tensor) -> torch.Tensor:
    result = quaternion.clone()
    for frame in range(1, result.shape[0]):
        if torch.dot(result[frame - 1], result[frame]) < 0:
            result[frame] = -result[frame]
    return result


def _finite_difference(values: torch.Tensor, dt: float) -> torch.Tensor:
    if values.shape[0] < 2:
        raise ValueError("A reference motion needs at least two frames")
    velocity = torch.empty_like(values)
    velocity[0] = (values[1] - values[0]) / dt
    velocity[-1] = (values[-1] - values[-2]) / dt
    if values.shape[0] > 2:
        velocity[1:-1] = (values[2:] - values[:-2]) / (2.0 * dt)
    return velocity


def _body_angular_velocity(quaternion: torch.Tensor, dt: float) -> torch.Tensor:
    relative = _quaternion_multiply(_quaternion_conjugate(quaternion[:-1]), quaternion[1:])
    relative = _normalize_quaternion(relative)
    relative = torch.where(relative[:, :1] < 0, -relative, relative)
    sin_half_angle = torch.linalg.vector_norm(relative[:, 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half_angle, relative[:, :1].clamp_min(1.0e-8))
    scale = torch.where(sin_half_angle > 1.0e-7, angle / sin_half_angle, torch.full_like(angle, 2.0))
    pair_velocity = relative[:, 1:] * scale / dt
    return torch.cat((pair_velocity, pair_velocity[-1:]), dim=0)


def build_amp_state(
    root_lin_vel_b: torch.Tensor, root_ang_vel_b: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor
) -> torch.Tensor:
    """仿真和参考动作共用的 52 维状态。"""
    state = torch.cat((root_lin_vel_b, root_ang_vel_b, joint_pos, joint_vel), dim=-1)
    if state.shape[-1] != STATE_DIM:
        raise ValueError(f"Expected {STATE_DIM} AMP state features, got {state.shape[-1]}")
    return state


def reference_clip_to_amp_states(
    base_pos: torch.Tensor, root_rot_xyzw: torch.Tensor, dof_pos: torch.Tensor, fps: float
) -> torch.Tensor:
    """把一段参考动作换算成仿真里的状态特征。参考文件的四元数是 xyzw，这里换成 Isaac Lab 的 wxyz。"""
    if dof_pos.shape[-1] != len(T1_DOF_NAMES):
        raise ValueError(f"Expected {len(T1_DOF_NAMES)} T1 joints, got {dof_pos.shape[-1]}")
    if not (torch.isfinite(base_pos).all() and torch.isfinite(root_rot_xyzw).all() and torch.isfinite(dof_pos).all()):
        raise ValueError("Reference motion contains non-finite values")
    root_quat_wxyz = root_rot_xyzw[:, (3, 0, 1, 2)]
    root_quat_wxyz = _make_quaternion_sequence_continuous(_normalize_quaternion(root_quat_wxyz))
    dt = 1.0 / float(fps)
    root_lin_vel_w = _finite_difference(base_pos, dt)
    return build_amp_state(
        _quaternion_rotate_inverse(root_quat_wxyz, root_lin_vel_w),
        _body_angular_velocity(root_quat_wxyz, dt),
        dof_pos,
        _finite_difference(dof_pos, dt),
    )


def resolve_motion_directory(configured: str | Path | None) -> Path:
    env_path = os.environ.get("BADMINTONLAB_MOTION_DIR")
    path = Path(env_path or configured or DEFAULT_MOTION_DIR).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.is_dir():
        raise FileNotFoundError(f"AMP motion directory not found: {path}")
    return path.resolve()


class ReferenceMotionDataset:
    """把挑出的参考动作切成连续 4 帧的样本，放在显存里随机抽取。"""

    def __init__(self, motion_directory: str | Path | None, patterns: Sequence[str], device: str | torch.device):
        self.motion_directory = resolve_motion_directory(motion_directory)
        files: set[Path] = set()
        for pattern in patterns:
            files.update(self.motion_directory.glob(pattern))
        self.files = sorted(files)
        if not self.files:
            raise FileNotFoundError(f"No AMP motion files match {list(patterns)} in {self.motion_directory}")
        transitions = []
        self.clip_seconds = []
        for motion_file in self.files:
            with np.load(motion_file, allow_pickle=False) as data:
                missing = {"fps", "dof_pos", "base_pos", "root_rot"}.difference(data.files)
                if missing:
                    raise ValueError(f"{motion_file.name} is missing fields: {sorted(missing)}")
                fps = float(data["fps"])
                states = reference_clip_to_amp_states(
                    torch.as_tensor(data["base_pos"], dtype=torch.float32),
                    torch.as_tensor(data["root_rot"], dtype=torch.float32),
                    torch.as_tensor(data["dof_pos"], dtype=torch.float32),
                    fps,
                )
            windows = states.unfold(0, TRANSITION_STEPS, 1)  # (帧数-3, 52, 4)
            transitions.append(windows.permute(0, 2, 1).reshape(windows.shape[0], -1))
            self.clip_seconds.append(states.shape[0] / fps)
        self.transition_dim = TRANSITION_STEPS * STATE_DIM
        self.transitions = torch.cat(transitions, dim=0).to(device)
        self.feature_mean = self.transitions.mean(dim=0)
        self.feature_std = self.transitions.std(dim=0).clamp_min(0.05)
        if self.transitions.shape[-1] != self.transition_dim or not torch.isfinite(self.transitions).all():
            raise ValueError("Preprocessed AMP transitions are invalid")

    def normalize(self, transitions: torch.Tensor) -> torch.Tensor:
        return (transitions - self.feature_mean) / self.feature_std

    def sample(self, num_samples: int) -> torch.Tensor:
        indices = torch.randint(self.transitions.shape[0], (num_samples,), device=self.transitions.device)
        return self.transitions[indices]
