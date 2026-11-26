"""Core URDF kinematics, static equilibrium, actuator torque-speed, and PD dynamics for Booster T1.

Reads ``robots/T1/T1_23dof.urdf`` directly from the repository and pairs it with the exact
motor models from ``source/badmintonlab_game/badmintonlab_game/assets/robots/{booster,actuator}.py``.
Pure NumPy + standard library (zero Isaac Sim dependency) so diagnostics run in seconds.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = REPO_ROOT / "robots" / "T1" / "T1_23dof.urdf"
G = 9.81

# Sole collision box from robots/T1/T1_23dof.urdf (left_foot_link / right_foot_link)
SOLE_ORIGIN = np.array([0.0101079, 0.0, -0.0214208], dtype=np.float64)
SOLE_SIZE = np.array([0.224868, 0.1, 0.04366], dtype=np.float64)
SOLE_CORNERS_LOCAL = np.array(
    [
        [
            SOLE_ORIGIN[0] + dx * SOLE_SIZE[0] / 2.0,
            SOLE_ORIGIN[1] + dy * SOLE_SIZE[1] / 2.0,
            SOLE_ORIGIN[2] - SOLE_SIZE[2] / 2.0,
        ]
        for dx, dy in ((-1, -1), (-1, 1), (1, 1), (1, -1))
    ],
    dtype=np.float64,
)

# Default standing pose from BOOSTER_T1_CFG (booster.py)
DEFAULT_Q: dict[str, float] = {
    "Left_Shoulder_Pitch": 0.2,
    "Right_Shoulder_Pitch": 0.2,
    "Left_Shoulder_Roll": -1.3,
    "Right_Shoulder_Roll": 1.3,
    "Left_Elbow_Yaw": -0.5,
    "Right_Elbow_Yaw": 0.5,
    "Left_Hip_Pitch": -0.2,
    "Right_Hip_Pitch": -0.2,
    "Left_Knee_Pitch": 0.4,
    "Right_Knee_Pitch": 0.4,
    "Left_Ankle_Pitch": -0.2,
    "Right_Ankle_Pitch": -0.2,
}

RIGHT_ARM_JOINTS = (
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
)
HIT_CHAIN_JOINTS = (*RIGHT_ARM_JOINTS, "Waist")


@dataclass(frozen=True)
class MotorSpec:
    model: str
    effort: float
    vel: float
    knee: float
    armature: float
    natural_freq: float = 4.0
    damping_ratio: float = 1.5

    @property
    def kp(self) -> float:
        w = 2.0 * math.pi * self.natural_freq
        return self.armature * (w**2)

    @property
    def kd(self) -> float:
        w = 2.0 * math.pi * self.natural_freq
        return 2.0 * self.damping_ratio * self.armature * w

    @property
    def official_scale(self) -> float:
        return 0.5 * self.effort / self.kp

    def max_effort_at_vel(self, qd: float) -> float:
        v_abs = abs(qd)
        if v_abs <= self.knee:
            return self.effort
        if v_abs >= self.vel:
            return 0.0
        return self.effort * (self.vel - v_abs) / max(self.vel - self.knee, 1e-6)


# Exact motor specs from booster.py + actuator.py
E4310 = MotorSpec("E4310", 38.3, 17.59, 7.85, 0.0282528)
E6408 = MotorSpec("E6408", 68.0, 14.66, 1.88, 0.0478125)
E8112 = MotorSpec("E8112", 98.8, 15.29, 7.53, 0.0523908)
E8116 = MotorSpec("E8116", 130.5, 14.76, 6.71, 0.0636012)
DM4310 = MotorSpec("DM4310", 7.0, 41.89, 26.18, 0.0018)
ANKLE_PITCH = MotorSpec("E4315-Para[Pitch]", 1.7 * 76.0, 0.6 * 12.57, 1.0 * 2.62, 2.0 * 0.0339552)
ANKLE_ROLL = MotorSpec("E4315-Para[Roll]", 0.4 * 76.0, 1.0 * 12.57, 1.0 * 2.62, 0.6 * 0.0339552)


def motor_for_joint(jname: str) -> MotorSpec:
    if "Head" in jname:
        return DM4310
    if "Shoulder" in jname or "Elbow" in jname:
        return E4310
    if jname == "Waist":
        return E6408
    if "Hip_Pitch" in jname:
        return E8112
    if "Hip_Roll" in jname or "Hip_Yaw" in jname:
        return E6408
    if "Knee_Pitch" in jname:
        return E8116
    if "Ankle_Pitch" in jname:
        return ANKLE_PITCH
    if "Ankle_Roll" in jname:
        return ANKLE_ROLL
    raise ValueError(f"Unknown joint name: {jname}")


def rpy_to_mat(rpy: tuple[float, float, float] | list[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rot_axis(axis: list[float] | np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    x, y, z = ax
    k_mat = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * k_mat + (1.0 - math.cos(angle)) * (k_mat @ k_mat)


class T1Model:
    """Parsed Booster T1 URDF with exact single-pose & batched FK, statics, and PD dynamics."""

    def __init__(self, urdf_path: Path = URDF_PATH):
        self.urdf_path = Path(urdf_path)
        self.links: dict[str, dict] = {}
        self.joints: dict[str, dict] = {}
        self.joint_order: list[str] = []
        self._parse()

        self.children: dict[str, list[tuple[str, str]]] = {ln: [] for ln in self.links}
        for jn in self.joint_order:
            j = self.joints[jn]
            self.children[j["parent"]].append((jn, j["child"]))

        self.subtrees: dict[str, list[str]] = {}
        for ln in self.links:
            self.subtrees[ln] = self._build_subtree(ln)

        self.revolute_joints: list[str] = [jn for jn in self.joint_order if self.joints[jn]["type"] == "revolute"]
        self.total_mass: float = float(sum(v["mass"] for v in self.links.values()))

    def _parse(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        for node in root.findall("link"):
            name = node.get("name")
            inert = node.find("inertial")
            mass = 0.0
            com = [0.0, 0.0, 0.0]
            inertia = [0.0] * 6
            if inert is not None:
                m = inert.find("mass")
                if m is not None:
                    mass = float(m.get("value"))
                o = inert.find("origin")
                if o is not None and o.get("xyz"):
                    com = [float(x) for x in o.get("xyz").split()]
                i_node = inert.find("inertia")
                if i_node is not None:
                    inertia = [float(i_node.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")]
            self.links[name] = {"name": name, "mass": mass, "com": com, "inertia": inertia}

        for node in root.findall("joint"):
            name = node.get("name")
            jtype = node.get("type")
            parent = node.find("parent").get("link")
            child = node.find("child").get("link")
            o = node.find("origin")
            xyz = [float(x) for x in o.get("xyz").split()] if (o is not None and o.get("xyz")) else [0.0, 0.0, 0.0]
            rpy = [float(x) for x in o.get("rpy").split()] if (o is not None and o.get("rpy")) else [0.0, 0.0, 0.0]
            ax = node.find("axis")
            axis = [float(x) for x in ax.get("xyz").split()] if (ax is not None and ax.get("xyz")) else [1.0, 0.0, 0.0]
            lim = node.find("limit")
            lower = float(lim.get("lower")) if (lim is not None and lim.get("lower")) else -math.inf
            upper = float(lim.get("upper")) if (lim is not None and lim.get("upper")) else math.inf
            urdf_eff = float(lim.get("effort")) if (lim is not None and lim.get("effort")) else 0.0
            urdf_vel = float(lim.get("velocity")) if (lim is not None and lim.get("velocity")) else 0.0
            self.joints[name] = {
                "name": name,
                "type": jtype,
                "parent": parent,
                "child": child,
                "xyz": xyz,
                "rpy": rpy,
                "axis": axis,
                "lower": lower,
                "upper": upper,
                "urdf_effort": urdf_eff,
                "urdf_vel": urdf_vel,
            }
            self.joint_order.append(name)

    def _build_subtree(self, link: str) -> list[str]:
        out = [link]
        for _, ch in self.children[link]:
            out.extend(self._build_subtree(ch))
        return out

    def soft_limits(self, jname: str, factor: float = 0.9) -> tuple[float, float]:
        j = self.joints[jname]
        mid = 0.5 * (j["lower"] + j["upper"])
        half = 0.5 * (j["upper"] - j["lower"]) * factor
        return mid - half, mid + half

    def fk(
        self,
        q_dict: dict[str, float],
        root_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        root_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]]]:
        r0 = rpy_to_mat(root_rpy)
        p0 = np.asarray(root_pos, dtype=np.float64)
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {"Trunk": (r0, p0)}
        joint_world: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for jname in self.joint_order:
            j = self.joints[jname]
            rp, pp = poses[j["parent"]]
            pj = pp + rp @ np.asarray(j["xyz"])
            rj_pre = rp @ rpy_to_mat(j["rpy"])
            if j["type"] == "revolute":
                ang = float(q_dict.get(jname, 0.0))
                ax_w = rj_pre @ np.asarray(j["axis"])
                rj = rj_pre @ rot_axis(j["axis"], ang)
                joint_world[jname] = (pj, ax_w)
            else:
                rj = rj_pre
            poses[j["child"]] = (rj, pj)
        return poses, joint_world

    def ground_pose(
        self,
        q_dict: dict[str, float],
        root_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        z_lift: float = 0.0,
        keep_feet_facing_net: bool = True,
    ) -> dict:
        """Ground the robot (lowest sole corner at z=0, plus optional z_lift) and compute full statics."""
        yaw = root_rpy[2] - (float(q_dict.get("Waist", 0.0)) if keep_feet_facing_net else 0.0)
        eff_rpy = (float(root_rpy[0]), float(root_rpy[1]), yaw)
        poses0, _ = self.fk(q_dict, root_pos=(0.0, 0.0, 0.0), root_rpy=eff_rpy)
        min_z = 1e9
        for foot in ("left_foot_link", "right_foot_link"):
            rf, pf = poses0[foot]
            pts = pf[None, :] + (rf @ SOLE_CORNERS_LOCAL.T).T
            min_z = min(min_z, float(pts[:, 2].min()))
        root_z = -min_z + float(z_lift)
        poses, jw = self.fk(q_dict, root_pos=(0.0, 0.0, root_z), root_rpy=eff_rpy)
        statics = self.compute_statics(poses, jw)

        r_rk, p_rk = poses["racket_link"]
        nx = r_rk[:, 0]
        az = r_rk[:, 2]
        sweet = p_rk + 0.52 * az
        tip = p_rk + 0.62 * az
        elev_fh = math.degrees(math.asin(float(np.clip(nx[2], -1.0, 1.0))))
        elev_bh = math.degrees(math.asin(float(np.clip(-nx[2], -1.0, 1.0))))

        # Limit checks
        soft_violations = []
        hard_violations = []
        for jn in self.revolute_joints:
            val = float(q_dict.get(jn, 0.0))
            j = self.joints[jn]
            slo, shi = self.soft_limits(jn, 0.9)
            if val < j["lower"] - 1e-4 or val > j["upper"] + 1e-4:
                hard_violations.append(jn)
            elif val < slo - 1e-4 or val > shi + 1e-4:
                soft_violations.append(jn)

        return {
            "root_z": root_z,
            "root_rpy": eff_rpy,
            "poses": poses,
            "joint_world": jw,
            "sweet": sweet,
            "tip": tip,
            "grip": p_rk,
            "elbow": poses["AR3"][1],
            "shoulder": poses["AR1"][1],
            "nx": nx,
            "az": az,
            "elev_fh_deg": elev_fh,
            "elev_bh_deg": elev_bh,
            "soft_violations": soft_violations,
            "hard_violations": hard_violations,
            **statics,
        }

    def compute_statics(
        self,
        poses: dict[str, tuple[np.ndarray, np.ndarray]],
        jw: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict:
        com_sum = np.zeros(3)
        link_com_w = {}
        for lname, linfo in self.links.items():
            rl, pl = poses[lname]
            cw = pl + rl @ np.asarray(linfo["com"])
            link_com_w[lname] = cw
            com_sum += linfo["mass"] * cw
        com = com_sum / self.total_mass

        rl, pl = poses["left_foot_link"]
        rr, pr = poses["right_foot_link"]
        l_pts = pl[None, :] + (rl @ SOLE_CORNERS_LOCAL.T).T
        r_pts = pr[None, :] + (rr @ SOLE_CORNERS_LOCAL.T).T
        l_on = float(l_pts[:, 2].min()) < 0.025
        r_on = float(r_pts[:, 2].min()) < 0.025

        if l_on and r_on:
            ly, ry = float(l_pts[:, 1].mean()), float(r_pts[:, 1].mean())
            w_l = float(np.clip((com[1] - ry) / (ly - ry), 0.1, 0.9)) if abs(ly - ry) > 1e-4 else 0.5
            w_r = 1.0 - w_l
        elif l_on:
            w_l, w_r = 1.0, 0.0
        elif r_on:
            w_l, w_r = 0.0, 1.0
        else:
            w_l, w_r = 0.0, 0.0

        l_cop = np.array(
            [
                np.clip(com[0], l_pts[:, 0].min(), l_pts[:, 0].max()),
                np.clip(com[1], l_pts[:, 1].min(), l_pts[:, 1].max()),
                0.0,
            ]
        )
        r_cop = np.array(
            [
                np.clip(com[0], r_pts[:, 0].min(), r_pts[:, 0].max()),
                np.clip(com[1], r_pts[:, 1].min(), r_pts[:, 1].max()),
                0.0,
            ]
        )

        g_vec = np.array([0.0, 0.0, -G])
        torques: dict[str, float] = {}
        for jname in self.revolute_joints:
            j = self.joints[jname]
            pj, ax = jw[jname]
            sub = self.subtrees[j["child"]]
            tau_g = np.zeros(3)
            for ln in sub:
                m = self.links[ln]["mass"]
                tau_g += np.cross(link_com_w[ln] - pj, m * g_vec)
            tau_grf = np.zeros(3)
            if "left_foot_link" in sub and w_l > 0.0:
                tau_grf += np.cross(l_cop - pj, np.array([0.0, 0.0, w_l * self.total_mass * G]))
            if "right_foot_link" in sub and w_r > 0.0:
                tau_grf += np.cross(r_cop - pj, np.array([0.0, 0.0, w_r * self.total_mass * G]))
            torques[jname] = -float(np.dot(tau_g + tau_grf, ax))

        grounded = []
        if l_on:
            grounded.append(l_pts[:, :2])
        if r_on:
            grounded.append(r_pts[:, :2])
        sup_xy = np.vstack(grounded) if grounded else np.vstack([l_pts[:, :2], r_pts[:, :2]])
        sup_box = [
            float(sup_xy[:, 0].min()),
            float(sup_xy[:, 0].max()),
            float(sup_xy[:, 1].min()),
            float(sup_xy[:, 1].max()),
        ]
        margin_x = min(float(com[0]) - sup_box[0], sup_box[1] - float(com[0]))
        margin_y = min(float(com[1]) - sup_box[2], sup_box[3] - float(com[1]))
        return {
            "com": com,
            "torques": torques,
            "left_on_ground": l_on,
            "right_on_ground": r_on,
            "support_box": sup_box,
            "com_margin_x": margin_x,
            "com_margin_y": margin_y,
            "left_sole_pts": l_pts,
            "right_sole_pts": r_pts,
        }

    def fk_hit_chain_batch(
        self,
        q_sh_p: np.ndarray,
        q_sh_r: np.ndarray,
        q_el_p: np.ndarray,
        q_el_y: np.ndarray,
        q_waist: np.ndarray,
        root_z: float = 0.6791,
    ) -> dict[str, np.ndarray]:
        """Vectorized FK for Waist + Right Arm + Racket with feet kept facing +X."""
        n = len(q_sh_p)
        cw, sw = np.cos(-q_waist), np.sin(-q_waist)
        r_mat = np.zeros((n, 3, 3), dtype=np.float64)
        r_mat[:, 0, 0] = cw
        r_mat[:, 0, 1] = -sw
        r_mat[:, 1, 0] = sw
        r_mat[:, 1, 1] = cw
        r_mat[:, 2, 2] = 1.0

        p_tr = np.einsum("nij,j->ni", r_mat, np.array([-0.0625, 0.0, 0.1155]))
        p_trunk_w = p_tr + np.array([0.0625, 0.0, -0.1155 + root_z])
        r_trunk_t = np.transpose(r_mat, (0, 2, 1))

        def step(rc: np.ndarray, pc: np.ndarray, jname: str, angle: np.ndarray | None = None):
            j = self.joints[jname]
            pn = pc + np.einsum("nij,j->ni", rc, np.array(j["xyz"]))
            rn = rc @ rpy_to_mat(j["rpy"])
            if angle is not None:
                ax = np.array(j["axis"], dtype=np.float64)
                ax /= np.linalg.norm(ax)
                x, y, z = ax
                k_mat = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
                k2 = k_mat @ k_mat
                s = np.sin(angle)[:, None, None]
                c = np.cos(angle)[:, None, None]
                r_rot = np.eye(3)[None] + s * k_mat[None] + (1.0 - c) * k2[None]
                rn = np.einsum("nij,njk->nik", rn, r_rot)
            return rn, pn

        r_mat, p_sh = step(r_mat, p_trunk_w, "Right_Shoulder_Pitch", q_sh_p)
        r_mat, p_shr = step(r_mat, p_sh, "Right_Shoulder_Roll", q_sh_r)
        r_mat, p_el = step(r_mat, p_shr, "Right_Elbow_Pitch", q_el_p)
        r_mat, p_hd = step(r_mat, p_el, "Right_Elbow_Yaw", q_el_y)
        r_mat, p_grip = step(r_mat, p_hd, "right_hand_to_racket", None)

        nx = r_mat[:, :, 0]
        az = r_mat[:, :, 2]
        sweet = p_grip + 0.52 * az
        tip = p_grip + 0.62 * az

        # Fast geometric self-collision check (racket shaft & hand vs Trunk box + Head sphere)
        valid = np.ones(n, dtype=bool)
        for frac in (0.0, 0.30, 0.65, 1.0):
            pt = p_grip + frac * 0.62 * az
            pt_t = np.einsum("nij,nj->ni", r_trunk_t, pt - p_trunk_w)
            in_trunk = (
                (np.abs(pt_t[:, 0] - 0.06) < 0.105) & (np.abs(pt_t[:, 1]) < 0.11) & (np.abs(pt_t[:, 2] - 0.12) < 0.165)
            )
            in_head = np.linalg.norm(pt_t - np.array([0.0725, 0.0, 0.415]), axis=-1) < 0.105
            valid &= ~(in_trunk | in_head)

        return {
            "shoulder": p_sh,
            "elbow": p_el,
            "grip": p_grip,
            "sweet": sweet,
            "tip": tip,
            "nx": nx,
            "az": az,
            "valid": valid,
        }

    def export_urdf_dict(self) -> dict:
        """Compact URDF kinematics/mass/actuator payload for browser JS engine."""
        return {
            "links": {k: {"mass": v["mass"], "com": v["com"]} for k, v in self.links.items()},
            "joints": [
                {
                    "name": jn,
                    "type": self.joints[jn]["type"],
                    "parent": self.joints[jn]["parent"],
                    "child": self.joints[jn]["child"],
                    "xyz": self.joints[jn]["xyz"],
                    "rpy": self.joints[jn]["rpy"],
                    "axis": self.joints[jn]["axis"],
                    "lower": self.joints[jn]["lower"] if math.isfinite(self.joints[jn]["lower"]) else -3.14,
                    "upper": self.joints[jn]["upper"] if math.isfinite(self.joints[jn]["upper"]) else 3.14,
                    "effort": motor_for_joint(jn).effort if self.joints[jn]["type"] == "revolute" else 0.0,
                    "vel": motor_for_joint(jn).vel if self.joints[jn]["type"] == "revolute" else 0.0,
                    "knee": motor_for_joint(jn).knee if self.joints[jn]["type"] == "revolute" else 0.0,
                    "kp": round(motor_for_joint(jn).kp, 2) if self.joints[jn]["type"] == "revolute" else 0.0,
                    "kd": round(motor_for_joint(jn).kd, 2) if self.joints[jn]["type"] == "revolute" else 0.0,
                    "model": motor_for_joint(jn).model if self.joints[jn]["type"] == "revolute" else "fixed",
                }
                for jn in self.joint_order
            ],
        }


def racket_target_score_np(
    sweet: np.ndarray,
    nx: np.ndarray,
    p_ball: np.ndarray,
    n_target: np.ndarray,
    face_sign: int = 1,
    sigma: float = 0.30,
    sigma_wide: float = 0.95,
    normal_sigma: float = 0.50,
    normal_sigma_wide: float = 1.60,
) -> tuple[float, float, float, float, float]:
    """Exact NumPy mirror of ``be2e/rewards.py:racket_target_score``."""
    d = float(np.linalg.norm(sweet - p_ball))
    pos_k = 0.55 * math.exp(-(d * d) / (sigma_wide * sigma_wide)) + 0.45 * math.exp(-(d * d) / (sigma * sigma))
    cos_a = float(np.clip(face_sign * np.dot(nx, n_target), -1.0, 1.0))
    ang = math.acos(cos_a)
    norm_k = 0.55 * math.exp(-(ang * ang) / (normal_sigma_wide * normal_sigma_wide)) + 0.45 * math.exp(
        -(ang * ang) / (normal_sigma * normal_sigma)
    )
    return pos_k * norm_k, pos_k, norm_k, d, math.degrees(ang)
