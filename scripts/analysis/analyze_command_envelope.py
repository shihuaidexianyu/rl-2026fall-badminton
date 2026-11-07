"""离线核算 T1 举拍几何、球过网弹道、距离对应的参考时间。

不启动仿真、不加载或修改策略。几何可达不等于稳定动态可达；时间参数是
课程设计的假设初值，不是 T1 的实测能力。输出保留全部假设和源文件摘要。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "robots/T1/T1_23dof.urdf"
ARM_NAMES = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")
DEFAULTS = (
    (".*_Shoulder_Pitch", 0.2),
    ("Left_Shoulder_Roll", -1.3),
    ("Right_Shoulder_Roll", 1.3),
    ("Left_Elbow_Yaw", -0.5),
    ("Right_Elbow_Yaw", 0.5),
    (".*_Hip_Pitch", -0.2),
    (".*_Knee_Pitch", 0.4),
    (".*_Ankle_Pitch", -0.2),
)


def vector(value, default="0 0 0"):
    return np.fromstring(value or default, sep=" ")


def origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, :3] = Rotation.from_euler("xyz", vector(element.get("rpy"))).as_matrix()
        transform[:3, 3] = vector(element.get("xyz"))
    return transform


class Robot:
    def __init__(self):
        tree = ET.parse(URDF).getroot()
        self.links = {link.get("name"): link for link in tree.findall("link")}
        self.joints = tree.findall("joint")
        self.by_name = {joint.get("name"): joint for joint in self.joints}
        self.children = {}
        for joint in self.joints:
            self.children.setdefault(joint.find("parent").get("link"), []).append(joint)
        self.defaults = {
            name: next((q for pattern, q in DEFAULTS if re.fullmatch(pattern, name)), 0.0) for name in self.by_name
        }
        self.arm_chain = [self.by_name[name] for name in ARM_NAMES]
        self.arm_chain += [self.by_name[name] for name in ("right_hand_to_racket", "racket_to_sweet_spot")]

    def joint_transform(self, joint, q):
        result = origin(joint.find("origin"))
        if joint.get("type") != "fixed":
            axis = vector(joint.find("axis").get("xyz"))
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * q).as_matrix()
            result = result @ rotation
        return result

    def fk(self, positions=None, root_z=0.7):
        positions = self.defaults if positions is None else positions
        trunk = np.eye(4)
        trunk[2, 3] = root_z
        frames = {"Trunk": trunk}

        def walk(parent):
            for joint in self.children.get(parent, []):
                child = joint.find("child").get("link")
                frames[child] = frames[parent] @ self.joint_transform(joint, positions.get(joint.get("name"), 0.0))
                walk(child)

        walk("Trunk")
        return frames

    def arm(self, angles, root_z):
        frame = np.eye(4)
        frame[2, 3] = root_z
        for i, joint in enumerate(self.arm_chain):
            frame = frame @ self.joint_transform(joint, angles[i] if i < 4 else 0.0)
        return frame[:3, 3], frame[:3, 0]

    def points(self, name, kind, frame):
        all_points = []
        for item in self.links[name].findall(kind):
            geom = item.find("geometry")
            mesh, box, sphere, cylinder = (geom.find(tag) for tag in ("mesh", "box", "sphere", "cylinder"))
            if mesh is not None:
                loaded = trimesh.load(URDF.parent / mesh.get("filename"), force="mesh", process=False)
                points = np.asarray(loaded.vertices) * vector(mesh.get("scale"), "1 1 1")
            elif box is not None:
                points = np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * vector(box.get("size"))
            elif sphere is not None:
                points = trimesh.creation.icosphere(subdivisions=2, radius=float(sphere.get("radius"))).vertices
            elif cylinder is not None:
                points = trimesh.creation.cylinder(
                    radius=float(cylinder.get("radius")), height=float(cylinder.get("length"))
                ).vertices
            else:
                raise ValueError(f"未知几何: {name}")
            transform = frame @ origin(item.find("origin"))
            all_points.append(points @ transform[:3, :3].T + transform[:3, 3])
        return np.concatenate(all_points) if all_points else np.empty((0, 3))

    def max_reach(self, root_z, factor, directed=False):
        bounds = []
        for name in ARM_NAMES:
            limit = self.by_name[name].find("limit")
            low, high = float(limit.get("lower")), float(limit.get("upper"))
            midpoint = (low + high) / 2
            bounds.append((midpoint + factor * (low - midpoint), midpoint + factor * (high - midpoint)))
        desired = np.array((math.cos(math.radians(20)), 0, -math.sin(math.radians(20))))

        def objective(angles):
            point, normal = self.arm(angles, root_z)
            penalty = 0.0
            if directed:
                penalty = 1000 * (
                    max(0, 0.1 - point[0]) ** 2
                    + max(0, point[0] - 0.8) ** 2
                    + max(0, math.cos(math.radians(5)) - abs(normal @ desired)) ** 2
                )
            return -point[2] + penalty

        result = differential_evolution(
            objective, bounds, seed=20261107, popsize=20, maxiter=240, tol=1e-10, polish=True
        )
        if directed:
            # 惩罚目标只找初值；最后用显式约束修正，不能把小违约当成可达。
            _, candidate_normal = self.arm(result.x, root_z)
            sign = 1.0 if candidate_normal @ desired >= 0 else -1.0

            def constraints(angles):
                point, normal = self.arm(angles, root_z)
                return np.array([point[0] - 0.1, 0.8 - point[0], sign * normal @ desired - math.cos(math.radians(5))])

            result = minimize(
                lambda angles: -self.arm(angles, root_z)[0][2],
                result.x,
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "ineq", "fun": constraints},
                options={"ftol": 1e-12, "maxiter": 1000},
            )
        point, normal = self.arm(result.x, root_z)
        alignment = abs(float(normal @ desired))
        return {
            "joint_position_rad": dict(zip(ARM_NAMES, result.x.tolist())),
            "sweet_spot_xyz_m": point.tolist(),
            "racket_normal_xyz": normal.tolist(),
            "joint_limit_factor": factor,
            "directed_constraint": directed,
            "directed_normal_target_xyz": desired.tolist() if directed else None,
            "directed_normal_tolerance_deg": 5.0 if directed else None,
            "directed_alignment_abs_cos": alignment,
            "directed_constraint_satisfied": bool(
                0.1 - 1e-8 <= point[0] <= 0.8 + 1e-8 and alignment >= math.cos(math.radians(5)) - 1e-8
            )
            if directed
            else None,
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
        }


def motion_time(distance, acceleration=1.0, braking=1.0, speed=1.5):
    """静止到静止、直线路径的时间最优点质量参考；输入均为假设值。"""
    transition = speed**2 / (2 * acceleration) + speed**2 / (2 * braking)
    if distance <= transition:
        peak = math.sqrt(2 * distance / (1 / acceleration + 1 / braking))
        return peak / acceleration + peak / braking
    return speed / acceleration + speed / braking + (distance - transition) / speed


def flight(start, velocity):
    # 与项目相同的5ms步长、重力和二次阻力；不模拟拍球碰撞。
    initial_velocity = list(velocity)
    position = np.asarray(start, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    net = None
    for step in range(4000):
        previous = position.copy()
        velocity += (np.array((0, 0, -9.81)) - 0.00110 / 0.00519 * np.linalg.norm(velocity) * velocity) * 0.005
        position += velocity * 0.005
        if net is None and previous[0] < 0 <= position[0]:
            alpha = -previous[0] / (position[0] - previous[0])
            crossing = previous + alpha * (position - previous)
            height = 1.524 + (1.55 - 1.524) * min(abs(crossing[1]) / 3.05, 1)
            net = {
                "xyz_m": crossing.tolist(),
                "time_s": (step + alpha) * 0.005,
                "net_height_m": height,
                "clearance_m": float(crossing[2] - height),
                "center_over_net": bool(crossing[2] >= height),
            }
        if position[2] <= 0:
            alpha = previous[2] / (previous[2] - position[2])
            landing = previous + alpha * (position - previous)
            return {
                "start_xyz_m": list(start),
                "post_hit_velocity_mps": initial_velocity,
                "net_crossing": net,
                "landing_xyz_m": landing.tolist(),
                "landing_time_s": (step + alpha) * 0.005,
                "landing_in_opponent_singles": bool(0 < landing[0] <= 6.7 and abs(landing[1]) <= 2.59),
            }
    raise RuntimeError("弹道积分超时")


def analyze():
    robot = Robot()
    default = robot.fk()
    feet = np.concatenate(
        [robot.points(name, "collision", default[name]) for name in ("left_foot_link", "right_foot_link")]
    )
    foot_z = float(feet[:, 2].min())
    root_grounded = 0.7 - foot_z
    frames = robot.fk(root_z=root_grounded)
    arm_point, _ = robot.arm([robot.defaults[name] for name in ARM_NAMES], root_grounded)
    fk_residual = float(np.max(np.abs(arm_point - frames["racket_sweet_spot"][:3, 3])))
    if fk_residual > 1e-12:
        raise RuntimeError("手臂链与整机正向运动学不一致")
    body_points = np.concatenate(
        [
            robot.points(name, "visual", frames[name])
            for name in robot.links
            if name not in ("racket_link", "racket_sweet_spot")
        ]
    )
    joint_data = []
    for joint in robot.arm_chain:
        joint_data.append(
            {
                "name": joint.get("name"),
                "origin": dict(joint.find("origin").attrib),
                "axis": None if joint.find("axis") is None else joint.find("axis").get("xyz"),
                "limit": None if joint.find("limit") is None else dict(joint.find("limit").attrib),
            }
        )
    geometry = {
        "reference": "脚底碰撞盒最低点贴z=0，默认腿姿、躯干竖直、基座不动；无自碰撞/平衡/力矩/速度检查",
        "default_root_z_m": 0.7,
        "default_foot_collision_min_z_m": foot_z,
        "grounded_root_z_m": root_grounded,
        "grounded_body_visual_min_z_m": float(body_points[:, 2].min()),
        "grounded_head_top_z_m": float(robot.points("H2", "visual", frames["H2"])[:, 2].max()),
        "body_visual_extent_z_m": float(np.ptp(body_points[:, 2])),
        "shoulder_joint_xyz_m": (frames["Trunk"] @ origin(robot.by_name[ARM_NAMES[0]].find("origin")))[:3, 3].tolist(),
        "default_sweet_spot_xyz_m": frames["racket_sweet_spot"][:3, 3].tolist(),
        "arm_vs_full_fk_max_error_m": fk_residual,
        "arm_triangle_inequality_upper_bound_z_m": root_grounded
        + 0.219
        + sum(np.linalg.norm(vector(joint.find("origin").get("xyz"))) for joint in robot.arm_chain[1:]),
        "max_reach_root_0_7_soft": robot.max_reach(0.7, 0.9),
        "max_reach_grounded_soft": robot.max_reach(root_grounded, 0.9),
        "max_reach_grounded_hard": robot.max_reach(root_grounded, 1.0),
        "directed_forward_down_reach_grounded_soft": robot.max_reach(root_grounded, 0.9, directed=True),
        "arm_chain": joint_data,
    }
    diagonal = math.hypot(6.7, 5.18)
    margin = 0.35
    center_diagonal = math.hypot(6.7 - 2 * margin, 5.18 - 2 * margin)
    time_rows = []
    for distance in (0.0, 0.5, 1.0, 1.5, 3.0, 5.0, center_diagonal, diagonal):
        travel = motion_time(distance)
        time_rows.append(
            {
                "distance_m": distance,
                "ideal_travel_s": travel,
                "reference_including_start_and_settle_s": 0.5 + travel,
                "fast_s": 0.5 + 1.15 * travel,
                "normal_s": 0.5 + 1.5 * travel,
                "relaxed_s": 0.5 + 2.0 * travel,
            }
        )
    timing = {
        "assumptions_unmeasured": True,
        "start_at_rest_end_at_rest": True,
        "acceleration_mps2": 1.0,
        "braking_mps2": 1.0,
        "speed_cap_mps": 1.5,
        "startup_s": 0.2,
        "settle_s": 0.3,
        "extra_turn_and_arm_preparation_s": "按方向/姿态实测校准；本表为0，不含击球准备",
        "court_diagonal_m": diagonal,
        "example_center_margin_m": margin,
        "example_center_diagonal_m": center_diagonal,
        "rows": time_rows,
    }
    flights = []
    for start, velocity in (
        ((-3, 0, 1), (8, 0, 0)),
        ((-3, 0, 1), (8, 0, 6)),
        ((-1, 0, 1.7), (12, 0, -1)),
        ((-3, 0, 1.7), (12, 0, -1)),
        ((-3, 0, 1.8), (25, 0, -1)),
    ):
        flights.append(flight(start, velocity))
    sources = [
        URDF,
        Path(__file__),
        ROOT / "source/badmintonlab_game/badmintonlab_game/assets/robots/booster.py",
        ROOT / "source/badmintonlab_game/badmintonlab_game/assets/court.py",
        ROOT / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/strike_env.py",
    ]
    return {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "离线几何/简化弹道/假设时间模型，不代表已验证动态可行",
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "geometry": geometry,
        "timing": timing,
        "flight_examples": flights,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(args.out)
    print(
        json.dumps(
            {
                "head_top_m": result["geometry"]["grounded_head_top_z_m"],
                "sweet_spot_soft_max_m": result["geometry"]["max_reach_grounded_soft"]["sweet_spot_xyz_m"][2],
                "timing": result["timing"]["rows"],
                "flights": result["flight_examples"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
