"""按 URDF 脚底碰撞盒计算站立初始根高度。"""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


def _rpy(values, device):
    roll, pitch, yaw = values
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    return torch.tensor(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        device=device,
    )


class StandingKinematics:
    """精确使用URDF两脚碰撞盒角点，批量求初始根高度；不推进物理。"""

    def __init__(self, joint_names, device):
        tree = ET.parse(Path(__file__).resolve().parents[1] / "robots/T1/T1_23dof.urdf").getroot()
        by_child = {j.find("child").get("link"): j for j in tree.findall("joint")}
        self.chains, self.vertices = [], []
        for foot in ("left_foot_link", "right_foot_link"):
            chain, link = [], foot
            while link != "Trunk":
                joint = by_child[link]
                origin = joint.find("origin")
                xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()]
                rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()]
                transform = torch.eye(4, device=device)
                transform[:3, :3] = _rpy(rpy, device)
                transform[:3, 3] = torch.tensor(xyz, device=device)
                if joint.get("type") != "fixed":
                    axis = torch.tensor([float(x) for x in joint.find("axis").get("xyz").split()], device=device)
                    index = joint_names.index(joint.get("name"))
                else:
                    axis, index = torch.zeros(3, device=device), -1
                chain.append((transform, axis, index))
                link = joint.find("parent").get("link")
            self.chains.append(list(reversed(chain)))
            collision = tree.find(f"link[@name='{foot}']/collision")
            size = torch.tensor([float(x) for x in collision.find("geometry/box").get("size").split()], device=device)
            origin = collision.find("origin")
            offset = torch.tensor([float(x) for x in origin.get("xyz", "0 0 0").split()], device=device)
            rotation = _rpy([float(x) for x in origin.get("rpy", "0 0 0").split()], device)
            vertices = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=3)), device=device) * size
            self.vertices.append(vertices @ rotation.T + offset)

    def foot_corners(self, joints, root_rotation):
        result = []
        n, device = len(joints), joints.device
        for chain, vertices in zip(self.chains, self.vertices):
            transform = torch.eye(4, device=device).expand(n, 4, 4).clone()
            transform[:, :3, :3] = root_rotation
            for origin, axis, index in chain:
                transform = transform @ origin
                if index < 0:
                    continue
                angle = joints[:, index]
                x, y, z = axis
                zero = torch.zeros_like(x)
                skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                rotation = (
                    torch.eye(3, device=device)
                    + angle.sin()[:, None, None] * skew
                    + (1 - angle.cos())[:, None, None] * (skew @ skew)
                )
                transform_new = transform.clone()
                transform_new[:, :3, :3] = transform[:, :3, :3] @ rotation
                transform = transform_new
            result.append(torch.einsum("nij,kj->nki", transform[:, :3, :3], vertices) + transform[:, None, :3, 3])
        return torch.stack(result, 1)

    def grounded_height(self, joints, root_rotation):
        corners = self.foot_corners(joints, root_rotation)
        return -corners[..., 2].amin(dim=(1, 2)) + 0.001
