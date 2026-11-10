"""共享站位采样和按 URDF 脚底几何计算的初始高度。"""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


def court_points(count, device, generator=None):
    """36格连续采样，内部/边缘/角为50/30/20，不截边改变目标。"""
    groups = [[], [], []]
    for x, y in itertools.product(range(6), repeat=2):
        boundary_count = int(x in (0, 5)) + int(y in (0, 5))
        groups[boundary_count].append((x, y))
    kind = torch.multinomial(torch.tensor((0.5, 0.3, 0.2), device=device), count, replacement=True, generator=generator)
    cells = torch.empty((count, 2), device=device)
    for index, group in enumerate(groups):
        ids = (kind == index).nonzero(as_tuple=False).flatten()
        choices = torch.randint(len(group), (len(ids),), device=device, generator=generator)
        cells[ids] = torch.tensor(group, device=device, dtype=cells.dtype)[choices]
    unit = (cells + torch.rand((count, 2), device=device, generator=generator)) / 6
    points = unit * torch.tensor((6.0, 4.48), device=device) + torch.tensor((-6.35, -2.24), device=device)
    return points, (cells[:, 0] * 6 + cells[:, 1]).long()


def target_from_start(start, lower, upper, generator=None):
    """给定起点的拒绝采样；不悄悄把拒绝样本缩距或裁剪到边界。"""
    n, device = len(start), start.device
    result = torch.zeros_like(start)
    pending = torch.ones(n, device=device, dtype=torch.bool)
    attempts = torch.zeros(n, device=device, dtype=torch.long)
    for _ in range(16):
        ids = pending.nonzero(as_tuple=False).flatten()
        angle = torch.rand(len(ids), device=device, generator=generator) * (2 * math.pi)
        distance = lower + (upper - lower) * torch.rand(len(ids), device=device, generator=generator)
        point = start[ids] + distance[:, None] * torch.stack((angle.cos(), angle.sin()), -1)
        good = (point[:, 0] >= -6.35) & (point[:, 0] <= -0.35) & (point[:, 1].abs() <= 2.24)
        result[ids[good]] = point[good]
        pending[ids[good]] = False
        attempts[ids] += 1
    # 使用预生成的方向库补齐拒绝样本，保留原距离区间，绝不裁边/缩距。
    if bool(pending.any()):
        ids = pending.nonzero(as_tuple=False).flatten()
        angles = torch.arange(256, device=device) * (2 * math.pi / 256)
        directions = torch.stack((angles.cos(), angles.sin()), -1)
        distance = lower + (upper - lower) * torch.rand(len(ids), device=device, generator=generator)
        candidates = start[ids, None] + distance[:, None, None] * directions
        good = (candidates[..., 0] >= -6.35) & (candidates[..., 0] <= -0.35) & (candidates[..., 1].abs() <= 2.24)
        if bool((~good.any(-1)).any()):
            raise RuntimeError("点对库中没有可行目标；该距离/起点格不可发行")
        chosen = torch.multinomial(good.float(), 1, generator=generator).squeeze(-1)
        result[ids] = candidates[torch.arange(len(ids), device=device), chosen]
        attempts[ids] += 1
    return result, attempts


def target_from_start_mixed(start, lower, upper, short_mix=0.0, short_range=(0.25, 0.5), generator=None):
    """按试次混合短距和当前距离档；两个分布都独立拒绝边界外目标。"""
    if not 0 <= short_mix <= 1:
        raise ValueError("短距混合概率必须在0–1")
    if short_mix == 0:
        return target_from_start(start, lower, upper, generator)
    if short_mix == 1:
        return target_from_start(start, *short_range, generator)
    use_short = torch.rand(len(start), device=start.device, generator=generator) < short_mix
    result = torch.empty_like(start)
    attempts = torch.zeros(len(start), dtype=torch.long, device=start.device)
    if bool(use_short.any()):
        result[use_short], attempts[use_short] = target_from_start(start[use_short], *short_range, generator)
    use_main = ~use_short
    if bool(use_main.any()):
        result[use_main], attempts[use_main] = target_from_start(start[use_main], lower, upper, generator)
    return result, attempts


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
        root = Path(__file__).resolve()
        urdf = next(
            parent / "robots/T1/T1_23dof.urdf"
            for parent in root.parents
            if (parent / "robots/T1/T1_23dof.urdf").is_file()
        )
        tree = ET.parse(urdf).getroot()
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
                    if not torch.isclose(axis.norm(), torch.ones((), device=device), atol=1e-5):
                        raise ValueError(f"URDF关节轴不是单位向量：{joint.get('name')}")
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
