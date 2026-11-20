"""Forward kinematics of the T1 URDF in pure torch (no simulator).

Used to design the racket-ready pose and the Stage 1B swing keyframes, and to
check sweet-spot position / face normal for a joint configuration.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import torch

URDF_PATH = Path(__file__).resolve().parents[4] / "robots" / "T1" / "T1_23dof.urdf"
ROOT_LINK = "Trunk"


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float


def _floats(text: str | None, default=(0.0, 0.0, 0.0)) -> tuple[float, ...]:
    return tuple(float(v) for v in text.split()) if text else default


def load_joints(path: Path = URDF_PATH) -> dict[str, Joint]:
    root = ET.parse(path).getroot()
    joints = {}
    for node in root.findall("joint"):
        origin = node.find("origin")
        axis = node.find("axis")
        limit = node.find("limit")
        joints[node.get("name")] = Joint(
            name=node.get("name"),
            kind=node.get("type"),
            parent=node.find("parent").get("link"),
            child=node.find("child").get("link"),
            xyz=_floats(origin.get("xyz") if origin is not None else None),
            rpy=_floats(origin.get("rpy") if origin is not None else None),
            axis=_floats(axis.get("xyz") if axis is not None else None, (1.0, 0.0, 0.0)),
            lower=float(limit.get("lower")) if limit is not None and limit.get("lower") else -math.inf,
            upper=float(limit.get("upper")) if limit is not None and limit.get("upper") else math.inf,
        )
    return joints


def rpy_matrix(rpy: tuple[float, float, float]) -> torch.Tensor:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=torch.float64,
    )


def axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Batched Rodrigues rotation (B, 3, 3)."""
    axis = axis / axis.norm()
    k = torch.zeros((3, 3), dtype=torch.float64)
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=torch.float64)
    return eye + s * k + (1 - c) * (k @ k)


class T1Kinematics:
    """Link poses in the Trunk (root) frame for batched joint configurations."""

    def __init__(self, path: Path = URDF_PATH):
        self.joints = load_joints(path)
        self.child_joint = {j.child: j for j in self.joints.values()}
        self.revolute = [j.name for j in self.joints.values() if j.kind == "revolute"]

    def chain(self, link: str) -> list[Joint]:
        out = []
        while link != ROOT_LINK:
            joint = self.child_joint[link]
            out.append(joint)
            link = joint.parent
        return out[::-1]

    def link_pose(self, link: str, q: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """(R (B,3,3), p (B,3)) of ``link`` in the Trunk frame; missing joints are 0."""
        batch = next(iter(q.values())).shape[0] if q else 1
        rot = torch.eye(3, dtype=torch.float64).expand(batch, 3, 3).clone()
        pos = torch.zeros((batch, 3), dtype=torch.float64)
        for joint in self.chain(link):
            fixed_r = rpy_matrix(joint.rpy)
            pos = pos + (rot @ torch.tensor(joint.xyz, dtype=torch.float64).unsqueeze(-1)).squeeze(-1)
            rot = rot @ fixed_r
            if joint.kind == "revolute":
                angle = q.get(joint.name, torch.zeros(batch, dtype=torch.float64)).to(torch.float64)
                rot = rot @ axis_angle(torch.tensor(joint.axis, dtype=torch.float64), angle)
        return rot, pos

    def racket(self, q: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Sweet spot position, face normal (racket x axis) and tip position in the Trunk frame."""
        rot, pos = self.link_pose("racket_link", q)
        sweet = pos + rot[:, :, 2] * 0.52
        tip = pos + rot[:, :, 2] * 0.62
        return {"sweet": sweet, "normal": rot[:, :, 0], "axis": rot[:, :, 2], "tip": tip, "grip": pos}

    def foot_sole(self, q: dict[str, torch.Tensor], side: str = "left") -> torch.Tensor:
        """Sole centre (foot link origin minus the sole offset along the foot z axis)."""
        rot, pos = self.link_pose(f"{side}_foot_link", q)
        return pos + rot[:, :, 2] * -0.0432

    def standing_height(self, q: dict[str, torch.Tensor]) -> torch.Tensor:
        """Trunk height above flat ground when the lower sole touches it (Trunk kept upright)."""
        left = self.foot_sole(q, "left")[:, 2]
        right = self.foot_sole(q, "right")[:, 2]
        return -torch.minimum(left, right)


SOLE_BOX = ((0.0101079, 0.0, -0.0214208), (0.224868, 0.1, 0.04366))
"""Foot collision box (origin offset, size) from the URDF; its bottom face is the sole."""
SOLE_CLEARANCE = 0.001
"""Initial clearance of the lowest sole corner (matches the original S1b reset)."""


def _foot_chain_cache(
    fk: T1Kinematics, joint_names: list[str], device: torch.device, dtype: torch.dtype
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None, torch.Tensor | None]]],
]:
    """Cache foot FK chain tensors on ``device`` so ``grounded_root_height`` needs zero CPU round-trips."""
    cache = getattr(fk, "_gpu_foot_cache", None)
    if cache is None:
        cache = {}
        fk._gpu_foot_cache = cache
    key = (str(device), dtype, tuple(joint_names))
    if key in cache:
        return cache[key]
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    (ox, oy, oz), (sx, sy, sz) = SOLE_BOX
    corners_t = torch.tensor(
        [(ox + dx * sx / 2, oy + dy * sy / 2, oz - sz / 2) for dx in (-1, 1) for dy in (-1, 1)],
        device=device,
        dtype=dtype,
    ).T.contiguous()  # (3, 4)
    eye = torch.eye(3, device=device, dtype=dtype)
    chains = []
    for foot in ("left_foot_link", "right_foot_link"):
        steps = []
        for joint in fk.chain(foot):
            fixed_r = rpy_matrix(joint.rpy).to(device=device, dtype=dtype)
            xyz = torch.tensor(joint.xyz, device=device, dtype=dtype)
            if joint.kind == "revolute":
                j_idx = name_to_idx.get(joint.name, -1)
                ax = torch.tensor(joint.axis, device=device, dtype=dtype)
                ax = ax / ax.norm()
                k_mat = torch.zeros((3, 3), device=device, dtype=dtype)
                k_mat[0, 1], k_mat[0, 2] = -ax[2], ax[1]
                k_mat[1, 0], k_mat[1, 2] = ax[2], -ax[0]
                k_mat[2, 0], k_mat[2, 1] = -ax[1], ax[0]
                k_sq = k_mat @ k_mat
                steps.append((fixed_r, xyz, j_idx, k_mat, k_sq))
            else:
                steps.append((fixed_r, xyz, -1, None, None))
        chains.append(steps)
    cache[key] = (corners_t, eye, chains)
    return corners_t, eye, chains


def grounded_root_height_fast(
    fk: T1Kinematics, joint_pos: torch.Tensor, joint_names: list[str], root_rot: torch.Tensor
) -> torch.Tensor:
    """Pure-device vectorized float32 ``grounded_root_height`` (zero CPU-GPU sync/round-trip)."""
    dev, dtype = joint_pos.device, torch.float32
    q = joint_pos.detach().to(dtype)
    rot_w_z = root_rot.detach().to(dtype)[:, 2, :]  # (B, 3) world z row of R_w
    batch = q.shape[0]
    corners_t, eye, chains = _foot_chain_cache(fk, joint_names, dev, dtype)
    lowest = None
    for steps in chains:
        rot = eye.unsqueeze(0).expand(batch, 3, 3)
        pos = torch.zeros((batch, 3), device=dev, dtype=dtype)
        for fixed_r, xyz, j_idx, k_mat, k_sq in steps:
            pos = pos + torch.matmul(rot, xyz)
            rot = torch.matmul(rot, fixed_r)
            if k_mat is not None and j_idx >= 0:
                ang = q[:, j_idx]
                s = torch.sin(ang)[:, None, None]
                c = torch.cos(ang)[:, None, None]
                r_j = eye + s * k_mat + (1.0 - c) * k_sq
                rot = torch.bmm(rot, r_j)
        # pts: (B, 3, 4) in Trunk frame; world z = rot_w_z @ pts -> (B, 4)
        pts = pos.unsqueeze(-1) + torch.matmul(rot, corners_t)
        z = torch.bmm(rot_w_z.unsqueeze(1), pts).squeeze(1).amin(dim=1)
        lowest = z if lowest is None else torch.minimum(lowest, z)
    return -lowest + SOLE_CLEARANCE


def grounded_root_height(
    fk: T1Kinematics, joint_pos: torch.Tensor, joint_names: list[str], root_rot: torch.Tensor
) -> torch.Tensor:
    """Root (Trunk) height that puts the lowest sole corner ``SOLE_CLEARANCE`` above flat ground.

    ``joint_pos`` (N, J) in ``joint_names`` order, ``root_rot`` (N, 3, 3) world-from-trunk.
    """
    if joint_pos.is_cuda:
        return grounded_root_height_fast(fk, joint_pos, joint_names, root_rot)
    device = joint_pos.device
    q = {name: joint_pos[:, i].detach().double().cpu() for i, name in enumerate(joint_names)}
    rot_w = root_rot.detach().double().cpu()
    (ox, oy, oz), (sx, sy, sz) = SOLE_BOX
    corners = torch.tensor(
        [(ox + dx * sx / 2, oy + dy * sy / 2, oz - sz / 2) for dx in (-1, 1) for dy in (-1, 1)], dtype=torch.float64
    )
    lowest = None
    for foot in ("left_foot_link", "right_foot_link"):
        rot, pos = fk.link_pose(foot, q)
        pts = pos.unsqueeze(1) + torch.einsum("nij,kj->nki", rot, corners)  # trunk frame
        z = torch.einsum("nij,nkj->nki", rot_w, pts)[..., 2].amin(dim=1)
        lowest = z if lowest is None else torch.minimum(lowest, z)
    return (-lowest + SOLE_CLEARANCE).float().to(device)
