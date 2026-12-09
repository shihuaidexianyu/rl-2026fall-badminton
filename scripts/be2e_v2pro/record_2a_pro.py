"""Fast non-RTX 3D broadcast showcase recorder for V2-Pro L1 Stage 2A-Pro policies.

Runs pure headless GPU PhysX (exact 1 ms eval-play physics by default, zero Vulkan/RTX
rendering dependencies) and renders a smooth 1280x720 50 fps 3D perspective video with
Chinese telemetry HUD, dynamic velocity/target overlays, and top-down court minimap.

Example:
    python scripts/be2e_v2pro/record_2a_pro.py \
        --checkpoint logs/v2pro/s1a_2a_pro_5ms/model_500.pt \
        --output outputs/videos/v2pro_2a_iter500.mp4 \
        --tag "V2-Pro L1 (iter 500)"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Path to Stage 2A-Pro model_*.pt checkpoint.")
parser.add_argument("--output", required=True, help="Output MP4 path.")
parser.add_argument("--tag", default="V2-Pro 2A", help="Short label shown in the HUD.")
parser.add_argument("--mode", choices=("exact", "fast"), default="exact", help="Physics mode: exact=1ms, fast=5ms.")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# IsaacLab 0.54.2 + IsaacSim urdf 2.4.30 compatibility shim
import isaaclab.sim.converters.urdf_converter as _uc  # noqa: E402


def _safe_get_urdf_import_config(self):
    cfg = _uc._urdf.ImportConfig()
    cfg.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
    if hasattr(cfg, "set_merge_fixed_ignore_inertia"):
        cfg.set_merge_fixed_ignore_inertia(getattr(self.cfg, "merge_fixed_joints", False))
    cfg.set_convex_decomp(self.cfg.convex_decompose_mesh)
    cfg.set_import_inertia_tensor(True)
    cfg.set_fix_base(self.cfg.fix_base)
    cfg.set_self_collision(self.cfg.self_collision)
    cfg.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
    cfg.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
    return cfg


if hasattr(_uc, "_urdf"):
    _uc.UrdfConverter._get_urdf_import_config = _safe_get_urdf_import_config

import badmintonlab_game.tasks  # noqa: E402, F401
import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.assets.court import BadmintonCourtCfg  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.be2e_v2.upper_disturbance import MODE_EXPLOSIVE_SWING, MODE_READY  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2a_pro_env import T1V2ProStage2AEnv, make_stage2a_pro_env_cfg  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi, yaw_from_quat  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DT = 0.02
_COURT = BadmintonCourtCfg()

_SKELETON_BONES: tuple[tuple[str, str, float, str], ...] = (
    ("Waist", "Trunk", 0.105, "jersey"),
    ("Trunk", "H2", 0.060, "dark"),
    ("Trunk", "AL1", 0.055, "jersey"),
    ("AL1", "AL2", 0.048, "jersey"),
    ("AL2", "AL3", 0.042, "dark"),
    ("AL3", "left_hand_link", 0.036, "dark"),
    ("Trunk", "AR1", 0.055, "jersey"),
    ("AR1", "AR2", 0.048, "jersey"),
    ("AR2", "AR3", 0.042, "dark"),
    ("AR3", "right_hand_link", 0.036, "dark"),
    ("Waist", "Hip_Pitch_Left", 0.068, "jersey"),
    ("Hip_Pitch_Left", "Shank_Left", 0.058, "jersey"),
    ("Shank_Left", "Ankle_Cross_Left", 0.046, "dark"),
    ("Ankle_Cross_Left", "left_foot_link", 0.042, "foot"),
    ("Waist", "Hip_Pitch_Right", 0.068, "jersey"),
    ("Hip_Pitch_Right", "Shank_Right", 0.058, "jersey"),
    ("Shank_Right", "Ankle_Cross_Right", 0.046, "dark"),
    ("Ankle_Cross_Right", "right_foot_link", 0.042, "foot"),
)

_FONT_REG = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/mnt/c/Windows/Fonts/msyh.ttc", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)
_FONT_BOLD = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/mnt/c/Windows/Fonts/msyhbd.ttc", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
)


def _load_font(size: int, bold: bool = False):
    for fp, idx in (_FONT_BOLD if bold else _FONT_REG):
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


F_TITLE = _load_font(27, True)
F_TEXT = _load_font(20, False)
F_BOLD = _load_font(20, True)
F_SMALL = _load_font(16, False)
F_BADGE = _load_font(26, True)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _pitch_deg_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return math.degrees(math.asin(sinp))


class FollowCamera3D:
    """Smooth perspective 3D camera supporting dynamic follow / closeup framing."""

    def __init__(self, width: int = 1280, height: int = 720, fov_deg: float = 42.0) -> None:
        self.w = int(width)
        self.h = int(height)
        self.eye = np.array([-6.0, -5.5, 3.2], dtype=np.float32)
        self.R = np.eye(3, dtype=np.float32)
        self.fy = 0.5 * self.h / math.tan(0.5 * math.radians(fov_deg))
        self.fx = self.fy
        self.cx = 0.5 * self.w
        self.cy = 0.5 * self.h
        self.look_at(self.eye, np.array([-3.2, 0.0, 0.65], dtype=np.float32))

    def look_at(self, eye: np.ndarray, target: np.ndarray) -> None:
        self.eye = np.asarray(eye, dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        fwd = np.asarray(target, dtype=np.float32) - self.eye
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        right = np.cross(fwd, up)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        true_up = np.cross(right, fwd)
        self.R = np.stack((right, -true_up, fwd), axis=0)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = pts - self.eye
        cam = rel @ self.R.T
        z = np.maximum(cam[..., 2], 0.15)
        u = self.cx + self.fx * (cam[..., 0] / z)
        v = self.cy + self.fy * (cam[..., 1] / z)
        return np.stack((u, v), axis=-1), cam[..., 2]

    def px_radius(self, world_r: float, depth: float) -> int:
        return max(1, int(round(self.fx * world_r / max(depth, 0.2))))


def _render_arena_and_court(cam: FollowCamera3D) -> np.ndarray:
    w, h = cam.w, cam.h
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = (20 + 18 * y_grad).astype(np.uint8)
    frame[:, :, 1] = (22 + 20 * y_grad).astype(np.uint8)
    frame[:, :, 2] = (30 + 20 * y_grad).astype(np.uint8)

    def _fill_quad(pts3, bgr):
        # Subdivide large floor quads into 4x4 tiles so closeup cameras never drop the whole court!
        p00, p10, p11, p01 = [np.array(p, dtype=np.float32) for p in pts3]
        n = 6
        for i in range(n):
            u0, u1 = i / n, (i + 1) / n
            for j in range(n):
                v0, v1 = j / n, (j + 1) / n
                tile = np.stack(
                    (
                        (1 - u0) * (1 - v0) * p00 + u0 * (1 - v0) * p10 + u0 * v0 * p11 + (1 - u0) * v0 * p01,
                        (1 - u1) * (1 - v0) * p00 + u1 * (1 - v0) * p10 + u1 * v0 * p11 + (1 - u1) * v0 * p01,
                        (1 - u1) * (1 - v1) * p00 + u1 * (1 - v1) * p10 + u1 * v1 * p11 + (1 - u1) * v1 * p01,
                        (1 - u0) * (1 - v1) * p00 + u0 * (1 - v1) * p10 + u0 * v1 * p11 + (1 - u0) * v1 * p01,
                    ),
                    axis=0,
                )
                uv, d = cam.project(tile)
                if np.all(d > 0.2):
                    cv2.fillConvexPoly(frame, np.round(uv).astype(np.int32), bgr, lineType=cv2.LINE_AA)

    def _draw_line(p0, p1, bgr, th=2):
        uv, d = cam.project(np.array([p0, p1], dtype=np.float32))
        if np.all(d > 0.2):
            cv2.line(frame, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), bgr, th, cv2.LINE_AA)

    hl = _COURT.half_length
    dw = _COURT.doubles_half_width
    sw = _COURT.singles_half_width
    ss = 1.98
    ls = hl - 0.76

    # Outer surround & green court
    _fill_quad([(-8.8, -5.2, 0.0), (8.8, -5.2, 0.0), (8.8, 5.2, 0.0), (-8.8, 5.2, 0.0)], (55, 65, 36))
    _fill_quad([(-hl, -dw, 0.0), (hl, -dw, 0.0), (hl, dw, 0.0), (-hl, dw, 0.0)], (80, 132, 52))
    _fill_quad([(-hl, -sw, 0.0), (hl, -sw, 0.0), (hl, sw, 0.0), (-hl, sw, 0.0)], (88, 146, 58))

    # Subtle 1m distance grid on left half-court for motion/speed feel
    for gx in (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0):
        _draw_line((gx, -sw, 0.001), (gx, sw, 0.001), (78, 130, 50), 1)
    for gy in (-2.0, -1.0, 1.0, 2.0):
        _draw_line((-hl, gy, 0.001), (0.0, gy, 0.001), (78, 130, 50), 1)

    white = (242, 246, 248)
    _draw_line((-hl, -dw, 0.002), (hl, -dw, 0.002), white, 2)
    _draw_line((-hl, dw, 0.002), (hl, dw, 0.002), white, 2)
    _draw_line((-hl, -dw, 0.002), (-hl, dw, 0.002), white, 3)
    _draw_line((hl, -dw, 0.002), (hl, dw, 0.002), white, 3)
    _draw_line((-hl, -sw, 0.003), (hl, -sw, 0.003), (255, 255, 255), 3)
    _draw_line((-hl, sw, 0.003), (hl, sw, 0.003), (255, 255, 255), 3)
    _draw_line((-ss, -dw, 0.002), (-ss, dw, 0.002), white, 2)
    _draw_line((ss, -dw, 0.002), (ss, dw, 0.002), white, 2)
    _draw_line((-ls, -dw, 0.002), (-ls, dw, 0.002), (200, 222, 200), 1)
    _draw_line((-hl, 0.0, 0.002), (-ss, 0.0, 0.002), white, 2)
    _draw_line((0.0, -dw, 0.002), (0.0, dw, 0.002), (45, 76, 35), 3)

    # 3D Net
    net_top = np.array(
        [[0.0, -dw, _COURT.net_edge_height], [0.0, 0.0, _COURT.net_center_height], [0.0, dw, _COURT.net_edge_height]],
        dtype=np.float32,
    )
    net_bot = np.array([[0.0, -dw, 0.76], [0.0, 0.0, 0.76], [0.0, dw, 0.76]], dtype=np.float32)
    poly3 = np.concatenate((net_top, net_bot[::-1]), axis=0)
    uv_poly, d_poly = cam.project(poly3)
    if np.all(d_poly > 0.2):
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.round(uv_poly).astype(np.int32)], (210, 216, 222), lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0.0, dst=frame)
        uv_top, _ = cam.project(net_top)
        cv2.polylines(frame, [np.round(uv_top).astype(np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
        for y in (-dw, dw):
            _draw_line((0.0, y, 0.0), (0.0, y, _COURT.net_edge_height + 0.04), (65, 72, 82), 4)
    return frame


def _draw_floor_overlays(
    frame: np.ndarray,
    cam: FollowCamera3D,
    target_xy: np.ndarray,
    target_yaw: float,
    pelvis_xy: np.ndarray,
    vel_xy: np.ndarray,
    trail_xy: list[np.ndarray],
    target_h: float,
    arrived: bool,
) -> None:
    # 1. Pelvis trail on floor
    if len(trail_xy) >= 2:
        pts3 = np.array([[p[0], p[1], 0.012] for p in trail_xy], dtype=np.float32)
        uv, d = cam.project(pts3)
        pts2 = np.round(uv).astype(np.int32)
        n = len(pts2)
        for k in range(1, n):
            if d[k - 1] > 0.2 and d[k] > 0.2:
                a = k / float(n)
                col = (int(30 + 40 * a), int(110 + 110 * a), int(200 + 55 * a))
                cv2.line(frame, tuple(pts2[k - 1]), tuple(pts2[k]), col, max(2, int(round(1.5 + 3.0 * a))), cv2.LINE_AA)

    # 2. Target 0.16m green ring + glowing inner pin + desired heading arrow
    ring_col = (95, 255, 130) if not arrived else (110, 255, 240)
    ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    ring3 = np.stack(
        (target_xy[0] + 0.16 * np.cos(ang), target_xy[1] + 0.16 * np.sin(ang), np.full_like(ang, 0.015)),
        axis=-1,
    ).astype(np.float32)
    uv_r, d_r = cam.project(ring3)
    if np.all(d_r > 0.2):
        cv2.polylines(frame, [np.round(uv_r).astype(np.int32)], True, ring_col, 3, cv2.LINE_AA)

    # Dashed target-yaw direction arrow
    tip = np.array(
        [target_xy[0] + 0.38 * math.cos(target_yaw), target_xy[1] + 0.38 * math.sin(target_yaw), 0.02], dtype=np.float32
    )
    ctr = np.array([target_xy[0], target_xy[1], 0.02], dtype=np.float32)
    uv_y, d_y = cam.project(np.stack((ctr, tip), axis=0))
    if np.all(d_y > 0.2):
        cv2.arrowedLine(
            frame,
            tuple(np.round(uv_y[0]).astype(int)),
            tuple(np.round(uv_y[1]).astype(int)),
            (80, 235, 255),
            3,
            cv2.LINE_AA,
            tipLength=0.28,
        )
        cv2.circle(frame, tuple(np.round(uv_y[0]).astype(int)), 6, (50, 225, 255), -1, cv2.LINE_AA)

    # 3. Target height reference horizontal ring around robot (helpful during height-lunge)
    h_ring = np.stack(
        (pelvis_xy[0] + 0.24 * np.cos(ang), pelvis_xy[1] + 0.24 * np.sin(ang), np.full_like(ang, target_h)),
        axis=-1,
    ).astype(np.float32)
    uv_h, d_h = cam.project(h_ring)
    if np.all(d_h > 0.2):
        cv2.polylines(frame, [np.round(uv_h).astype(np.int32)], True, (110, 220, 255), 1, cv2.LINE_AA)

    # 4. Pelvis floor projection + live cyan velocity vector
    p_floor = np.array([pelvis_xy[0], pelvis_xy[1], 0.018], dtype=np.float32)
    spd = float(np.linalg.norm(vel_xy))
    if spd > 0.12:
        v_tip = np.array([pelvis_xy[0] + 0.35 * vel_xy[0], pelvis_xy[1] + 0.35 * vel_xy[1], 0.025], dtype=np.float32)
        uv_v, d_v = cam.project(np.stack((p_floor, v_tip), axis=0))
        if np.all(d_v > 0.2):
            cv2.arrowedLine(
                frame,
                tuple(np.round(uv_v[0]).astype(int)),
                tuple(np.round(uv_v[1]).astype(int)),
                (255, 240, 60),
                4,
                cv2.LINE_AA,
                tipLength=0.25,
            )
    uv_p, d_p = cam.project(p_floor[None, :])
    if d_p[0] > 0.2:
        cv2.circle(frame, tuple(np.round(uv_p[0]).astype(int)), 5, (45, 95, 255), -1, cv2.LINE_AA)


def _draw_robot_3d(
    frame: np.ndarray,
    cam: FollowCamera3D,
    body_pos: np.ndarray,
    racket_quat: np.ndarray | None,
    bone_idx: list[tuple[int, int, float, str]],
    special_idx: dict[str, int],
    feet_contact_flags: tuple[bool, bool],
    fell: bool,
) -> None:
    jersey_bgr = (242, 138, 44)  # Vibrant electric blue-cyan for V2-Pro
    jersey_hi = (255, 195, 108)
    dark_bgr = (54, 58, 68)
    foot_bgr = (34, 38, 46)
    head_bgr = (216, 226, 238)

    # Ground shadow
    pelvis_p = body_pos[special_idx["Waist"]]
    sh_pts = np.array(
        [[pelvis_p[0] + 0.27 * math.cos(a), pelvis_p[1] + 0.21 * math.sin(a), 0.005] for a in np.linspace(0, 2 * math.pi, 18)],
        dtype=np.float32,
    )
    uv_sh, d_sh = cam.project(sh_pts)
    if np.all(d_sh > 0.2):
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.round(uv_sh).astype(np.int32)], (22, 42, 18), lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0.0, dst=frame)

    # Foot contact rings
    for fname, in_contact in zip(("left_foot_link", "right_foot_link"), feet_contact_flags):
        if in_contact and fname in special_idx:
            fp = body_pos[special_idx[fname]]
            ring = np.array(
                [[fp[0] + 0.09 * math.cos(a), fp[1] + 0.09 * math.sin(a), 0.008] for a in np.linspace(0, 2 * math.pi, 14)],
                dtype=np.float32,
            )
            uv_f, d_f = cam.project(ring)
            if np.all(d_f > 0.2):
                cv2.polylines(frame, [np.round(uv_f).astype(np.int32)], True, (110, 255, 160), 2, cv2.LINE_AA)

    uv_all, d_all = cam.project(body_pos)
    prims: list[tuple[float, str, tuple]] = []

    for ia, ib, rad, grp in bone_idx:
        depth = 0.5 * (float(d_all[ia]) + float(d_all[ib]))
        if depth <= 0.2:
            continue
        p0 = tuple(np.round(uv_all[ia]).astype(int))
        p1 = tuple(np.round(uv_all[ib]).astype(int))
        th = max(2, 2 * cam.px_radius(rad, depth))
        col = jersey_bgr if grp == "jersey" else (foot_bgr if grp == "foot" else dark_bgr)
        hi = jersey_hi if grp == "jersey" else (96, 102, 114)
        prims.append((depth, "bone", (p0, p1, th, col, hi)))

    ih = special_idx["H2"]
    dh = float(d_all[ih])
    if dh > 0.2:
        prims.append((dh - 0.05, "sphere", (tuple(np.round(uv_all[ih]).astype(int)), cam.px_radius(0.095, dh), head_bgr, jersey_bgr)))

    if "racket_sweet_spot" in special_idx and racket_quat is not None:
        p_hand = body_pos[special_idx["right_hand_link"]]
        p_sw = body_pos[special_idx["racket_sweet_spot"]]
        shaft_vec = p_sw - p_hand
        shaft_len = float(np.linalg.norm(shaft_vec))
        rot_r = _quat_to_rotmat(racket_quat)
        u_long = shaft_vec / shaft_len if shaft_len > 1e-4 else rot_r[:, 2]
        face_n = rot_r[:, 0]
        u_wide = np.cross(face_n, u_long)
        wn = float(np.linalg.norm(u_wide))
        u_wide = rot_r[:, 1] if wn < 1e-4 else u_wide / wn
        throat_p = p_sw - u_long * 0.14
        uv_s, d_s = cam.project(np.stack((p_hand, throat_p), axis=0))
        if np.all(d_s > 0.2):
            prims.append((float(d_s.mean()), "shaft", (tuple(np.round(uv_s[0]).astype(int)), tuple(np.round(uv_s[1]).astype(int)))))
        angles = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
        hoop3 = p_sw[None, :] + 0.13 * np.cos(angles)[:, None] * u_long[None, :] + 0.10 * np.sin(angles)[:, None] * u_wide[None, :]
        uv_hoop, d_hoop = cam.project(hoop3.astype(np.float32))
        if np.all(d_hoop > 0.2):
            prims.append((float(d_hoop.mean()), "hoop", (np.round(uv_hoop).astype(np.int32), jersey_hi)))

    prims.sort(key=lambda x: x[0], reverse=True)
    for _, kind, payload in prims:
        if kind == "bone":
            p0, p1, th, col, hi = payload
            cv2.line(frame, p0, p1, (18, 22, 28), th + 2, cv2.LINE_AA)
            cv2.line(frame, p0, p1, col, th, cv2.LINE_AA)
            if th >= 6:
                cv2.line(frame, p0, p1, hi, max(2, th // 3), cv2.LINE_AA)
        elif kind == "sphere":
            ctr, r_px, col, ring_col = payload
            cv2.circle(frame, ctr, r_px + 1, (20, 24, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, ctr, r_px, col, -1, cv2.LINE_AA)
            cv2.circle(frame, ctr, r_px, ring_col, 2, cv2.LINE_AA)
        elif kind == "shaft":
            p0, p1 = payload
            cv2.line(frame, p0, p1, (225, 230, 238), 3, cv2.LINE_AA)
        elif kind == "hoop":
            pts2, col = payload
            cv2.polylines(frame, [pts2], True, (245, 248, 255), 3, cv2.LINE_AA)
            cv2.polylines(frame, [pts2], True, col, 1, cv2.LINE_AA)

    if fell and dh > 0.2:
        bc = tuple(np.round(uv_all[ih]).astype(int))
        cv2.putText(frame, "FALL!", (bc[0] - 28, bc[1] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 120, 255), 2, cv2.LINE_AA)


def _draw_minimap_and_speedbar(
    frame: np.ndarray,
    pelvis_xy: np.ndarray,
    pelvis_yaw: float,
    target_xy: np.ndarray,
    trail_xy: list[np.ndarray],
    speed: float,
    peak_speed: float,
) -> None:
    h, w = frame.shape[:2]
    mw, mh = 236, 200
    x0, y0 = w - mw - 18, h - mh - 18

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + mw, y0 + mh), (14, 18, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), (150, 165, 185), 1, cv2.LINE_AA)

    # Half-court box: x in [-7.0, 0.2], y in [-3.4, 3.4]
    cx0, cy0, cw, ch = x0 + 16, y0 + 16, mw - 32, mh - 52
    cv2.rectangle(frame, (cx0, cy0), (cx0 + cw, cy0 + ch), (68, 118, 46), -1)

    def _m(wx: float, wy: float) -> tuple[int, int]:
        u = cx0 + int(round((wx - (-7.0)) / 7.2 * cw))
        v = cy0 + int(round((3.4 - wy) / 6.8 * ch))
        return u, v

    # Singles box & short service line & net
    cv2.rectangle(frame, _m(-6.7, 2.59), _m(0.0, -2.59), (245, 248, 250), 1, cv2.LINE_AA)
    cv2.line(frame, _m(-1.98, 2.59), _m(-1.98, -2.59), (210, 220, 215), 1, cv2.LINE_AA)
    cv2.line(frame, _m(0.0, 3.05), _m(0.0, -3.05), (255, 255, 255), 2, cv2.LINE_AA)

    if len(trail_xy) >= 2:
        pts = np.array([_m(float(p[0]), float(p[1])) for p in trail_xy], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (65, 195, 255), 2, cv2.LINE_AA)

    tx, ty = _m(float(target_xy[0]), float(target_xy[1]))
    cv2.circle(frame, (tx, ty), 6, (95, 255, 130), 2, cv2.LINE_AA)
    cv2.circle(frame, (tx, ty), 2, (70, 235, 255), -1, cv2.LINE_AA)

    rx, ry = _m(float(pelvis_xy[0]), float(pelvis_xy[1]))
    hx, hy = _m(float(pelvis_xy[0] + 0.55 * math.cos(pelvis_yaw)), float(pelvis_xy[1] + 0.55 * math.sin(pelvis_yaw)))
    cv2.arrowedLine(frame, (rx, ry), (hx, hy), (255, 240, 80), 2, cv2.LINE_AA, tipLength=0.35)
    cv2.circle(frame, (rx, ry), 5, (255, 155, 55), -1, cv2.LINE_AA)

    # Speed gauge bar at bottom of minimap (0 -> 4.5 m/s)
    bx0, by0, bw, bh = x0 + 16, y0 + mh - 24, mw - 32, 12
    cv2.rectangle(frame, (bx0, by0), (bx0 + bw, by0 + bh), (42, 48, 58), -1)
    frac = min(1.0, max(0.0, speed / 4.5))
    pfrac = min(1.0, max(0.0, peak_speed / 4.5))
    fill_w = int(round(bw * frac))
    bar_col = (95, 235, 120) if speed < 2.2 else ((60, 215, 255) if speed < 3.2 else (70, 110, 255))
    if fill_w > 0:
        cv2.rectangle(frame, (bx0, by0), (bx0 + fill_w, by0 + bh), bar_col, -1)
    px = bx0 + int(round(bw * pfrac))
    cv2.line(frame, (px, by0 - 2), (px, by0 + bh + 2), (255, 255, 255), 2)


def _draw_hud(
    frame_bgr: np.ndarray,
    lines: list[tuple[str, object, tuple[int, int, int]]],
    badge: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    box_w = min(900, img.size[0] - 36)
    box_h = sum(getattr(f, "size", 20) + 10 for _, f, _ in lines) + 18
    draw.rounded_rectangle((16, 14, 16 + box_w, 14 + box_h), 12, fill=(10, 14, 24, 195), outline=(255, 255, 255, 70), width=1)
    cy = 22
    for txt, font, col in lines:
        draw.text((30, cy), txt, font=font, fill=(*col, 255))
        cy += getattr(font, "size", 20) + 10

    if badge is not None:
        btxt, bcol = badge
        bw = int(draw.textlength(btxt, font=F_BADGE)) + 32
        bx = img.size[0] - bw - 16
        draw.rounded_rectangle((bx, 14, bx + bw, 62), 12, fill=(14, 18, 28, 210), outline=(*bcol, 235), width=2)
        draw.text((bx + 16, 22), btxt, font=F_BADGE, fill=(*bcol, 255))

    out_rgb = np.array(Image.alpha_composite(img, layer).convert("RGB"))
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def _load_deterministic_actor(ckpt_path: str, device: str) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    msd = payload["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in msd.items() if k.startswith("actor.")}
    hidden = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    in_dim = int(actor_sd["0.weight"].shape[1])
    if in_dim != STAGE2A_ACTOR_DIM:
        raise ValueError(f"Expected actor input dim {STAGE2A_ACTOR_DIM}, got {in_dim}")
    actor = build_ln_mlp(in_dim, NUM_LEG_JOINTS, hidden, activation="elu")
    actor.load_state_dict(actor_sd, strict=True)
    return actor.to(device).eval()


def _setup_scene_state(
    env_u: T1V2ProStage2AEnv,
    *,
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    target_yaw_rad: float = 0.0,
    upper_mode: int = MODE_READY,
    i_non_strike: bool = True,
    target_h: float = READY_ROOT_Z,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, dev = env_u.num_envs, env_u.device
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    env_u._reset_idx(all_ids)

    q_spawn = env_u.contract.q_ready.unsqueeze(0).expand(n, -1).clone()
    q_spawn[:, env_u.head_idx] = 0.0

    state = env_u.robot.data.default_root_state.clone()
    state[:, 0] = float(start_xy[0]) + env_u.scene.env_origins[:, 0]
    state[:, 1] = float(start_xy[1]) + env_u.scene.env_origins[:, 1]
    state[:, 2] = READY_ROOT_Z + env_u.scene.env_origins[:, 2]
    state[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(n, device=dev), torch.full((n,), READY_PITCH_RAD, device=dev), torch.zeros(n, device=dev)
    )
    state[:, 7:] = 0.0

    env_u.robot.write_root_state_to_sim(state, env_ids=all_ids)
    env_u.robot.write_joint_state_to_sim(q_spawn, torch.zeros_like(q_spawn), env_ids=all_ids)
    env_u.robot.set_joint_position_target(env_u.contract.q_anchor.unsqueeze(0).expand(n, -1).clone(), env_ids=all_ids)
    env_u.scene.write_data_to_sim()
    env_u.sim.forward()

    env_u.clock.zero_()
    env_u.episode_length_buf.zero_()
    env_u.fallen.zero_()
    env_u.subtask.fill_(2)
    env_u.stand_quiet.fill_(upper_mode == MODE_READY)
    env_u.upper_disturb.reset(all_ids, torch.full((n,), upper_mode, dtype=torch.long, device=dev))
    env_u.next_command_time.fill_(math.inf)
    env_u.retarget_time.fill_(math.inf)
    env_u.push_next_t.fill_(math.inf)
    env_u.active_move.zero_()
    env_u.arrive_paid.fill_(True)

    pelvis_xy0 = (env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]).clone()
    pelvis_yaw0 = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id]).clone()
    tgt_xy = torch.tensor(target_xy, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1)
    if abs(target_xy[0] - start_xy[0]) < 1e-6 and abs(target_xy[1] - start_xy[1]) < 1e-6:
        env_u.target_xy.copy_(pelvis_xy0)
    else:
        env_u.target_xy.copy_(tgt_xy)
    env_u.target_yaw.fill_(float(target_yaw_rad))
    env_u.target_h.fill_(float(target_h))
    env_u.i_non_strike.fill_(bool(i_non_strike))

    pos_err = (env_u.target_xy - pelvis_xy0).norm(dim=-1)
    yaw_err = wrap_to_pi(env_u.target_yaw - pelvis_yaw0).abs()
    spd0 = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=spd0))

    env_u.a_leg.zero_()
    env_u.prev_a_leg.zero_()
    q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
    env_u.history.reset(all_ids, q_leg_rel)
    env_u._last_obs_cache = None
    return pelvis_xy0, pelvis_yaw0


@torch.no_grad()
def _step_frozen(env_u: T1V2ProStage2AEnv, actor: torch.nn.Module) -> torch.Tensor:
    obs = env_u._get_observations()
    act = actor(obs["policy"])
    env_u._pre_physics_step(act)
    for _ in range(env_u.cfg.decimation):
        env_u._sim_step_counter += 1
        env_u._apply_action()
        env_u.scene.write_data_to_sim()
        env_u.sim.step(render=False)
        env_u.scene.update(dt=env_u.physics_dt)
    env_u.clock += env_u.step_dt
    env_u.episode_length_buf += 1
    fallen, _ = env_u._get_dones()
    pelvis_xy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
    pelvis_yaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
    pos_err = (env_u.target_xy - pelvis_xy).norm(dim=-1)
    yaw_err = wrap_to_pi(env_u.target_yaw - pelvis_yaw).abs()
    spd = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=spd))
    env_u._last_obs_cache = env_u._compute_obs_idx(None)
    q_leg_rel = env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx]
    env_u.history.push(q_leg_rel, env_u.a_leg)
    return fallen


def main() -> None:
    t_start = time.perf_counter()
    cfg = make_stage2a_pro_env_cfg(fast_5ms=(args_cli.mode == "fast"), num_envs=1)
    cfg.episode_length_s = 60.0
    cfg.seed = args_cli.seed
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    env_u = T1V2ProStage2AEnv(cfg=cfg)
    env_u.reset()
    dev = env_u.device
    actor = _load_deterministic_actor(args_cli.checkpoint, dev)

    body_names = list(env_u.robot.body_names)
    name_to_idx = {n: i for i, n in enumerate(body_names)}
    bone_idx = [(name_to_idx[a], name_to_idx[b], r, g) for a, b, r, g in _SKELETON_BONES if a in name_to_idx and b in name_to_idx]
    special_idx = {k: name_to_idx[k] for k in ("Waist", "H2", "right_hand_link", "racket_link", "racket_sweet_spot", "left_foot_link", "right_foot_link") if k in name_to_idx}

    out_path = Path(args_cli.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{args_cli.width}x{args_cli.height}", "-r", str(args_cli.fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    cam = FollowCamera3D(args_cli.width, args_cli.height)
    phys_label = "1ms×20 (竞赛精确物理)" if args_cli.mode == "exact" else "5ms×4 (预训练物理)"

    scenarios = [
        {
            "kind": "quiet_ready",
            "title": "1/7 原地准备姿态吸引子（静立稳态 2.5 s）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_READY,
            "steps": 125,
            "camera": "closeup",
        },
        {
            "kind": "waist_whip",
            "title": "2/7 爆发挥拍抗扰动（上身全力挥拍下盘稳态 2.5 s）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_EXPLOSIVE_SWING,
            "steps": 125,
            "camera": "closeup",
        },
        {
            "kind": "sprint",
            "title": "3/7 前冲上网 3.2m 急停 → 自动锁回准备姿",
            "start_xy": (-4.7, 0.0),
            "target_xy": (-1.5, 0.0),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_READY,
            "settle_steps": 15,
            "move_steps": 170,
            "post_hold_steps": 35,
            "camera": "follow",
        },
        {
            "kind": "sprint",
            "title": "4/7 纯侧向高速滑步防守 2.8m → 急停回正",
            "start_xy": (-3.2, -1.4),
            "target_xy": (-3.2, 1.4),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_READY,
            "settle_steps": 15,
            "move_steps": 170,
            "post_hold_steps": 35,
            "camera": "follow",
        },
        {
            "kind": "sprint",
            "title": "5/7 后退侧身急撤 3.1m → 急停不倒（核心防摔体检）",
            "start_xy": (-2.0, 0.5),
            "target_xy": (-5.0, -0.4),
            "target_yaw_rad": math.radians(45.0),
            "upper_mode": MODE_READY,
            "settle_steps": 15,
            "move_steps": 175,
            "post_hold_steps": 35,
            "camera": "follow",
        },
        {
            "kind": "reversal",
            "title": "6/7 前冲中突然折返后撤（急停变向极限考验）",
            "start_xy": (-4.8, -0.7),
            "target_xy": (-1.7, 0.5),
            "retarget_step": 65,
            "retarget_xy": (-4.5, 1.0),
            "retarget_yaw_rad": math.radians(-45.0),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_READY,
            "settle_steps": 12,
            "move_steps": 210,
            "post_hold_steps": 35,
            "camera": "follow",
        },
        {
            "kind": "height_lunge",
            "title": "7/7 动态弓步高度跟踪（0.54m 低救 → 0.70m 高球 → 0.655m）",
            "start_xy": (-3.2, 0.0),
            "target_xy": (-3.2, 0.0),
            "target_yaw_rad": 0.0,
            "upper_mode": MODE_READY,
            "heights": (0.54, 0.70, READY_ROOT_Z),
            "steps_per_h": 65,
            "camera": "closeup",
        },
    ]

    summary: list[dict] = []
    frames_written = 0

    try:
        for sc in scenarios:
            kind = sc["kind"]
            title = sc["title"]
            s_xy = sc["start_xy"]
            t_xy = sc["target_xy"]
            t_yaw = float(sc["target_yaw_rad"])

            p0, y0 = _setup_scene_state(
                env_u,
                start_xy=s_xy,
                target_xy=t_xy,
                target_yaw_rad=t_yaw,
                upper_mode=sc["upper_mode"],
                i_non_strike=True,
                target_h=READY_ROOT_Z,
            )

            origin = env_u.scene.env_origins[0].cpu().numpy()
            pelvis0 = (env_u.robot.data.body_link_pos_w[0, env_u.waist_id].cpu().numpy() - origin)
            cam_focus = pelvis0.copy()

            settle_steps = sc.get("settle_steps", 0)
            if kind in ("quiet_ready", "waist_whip"):
                total_steps = sc["steps"]
            elif kind == "height_lunge":
                total_steps = sc["steps_per_h"] * len(sc["heights"])
            else:
                total_steps = settle_steps + sc["move_steps"]

            if kind in ("sprint", "reversal"):
                env_u.target_xy.copy_(p0)
                env_u.target_yaw.copy_(y0)

            fell = False
            peak_speed = 0.0
            max_xy_drift_cm = 0.0
            max_yaw_err_deg = 0.0
            q_rms_list: list[float] = []
            h_err_sq_steady: list[float] = []
            arrived_t: float | None = None
            stable_s = 0.0
            post_arrive_hold = 0
            retargeted = False
            trail_xy: list[np.ndarray] = []
            last_frame: np.ndarray | None = None

            tgt_tensor = torch.tensor([t_xy], device=dev, dtype=torch.float32)

            for step in range(total_steps):
                if kind in ("sprint", "reversal") and step == settle_steps:
                    env_u.target_xy.copy_(tgt_tensor)
                    env_u.target_yaw.fill_(t_yaw)
                    env_u._last_obs_cache = None

                if kind == "reversal" and step == settle_steps + sc["retarget_step"]:
                    rt_xy = sc["retarget_xy"]
                    env_u.target_xy.copy_(torch.tensor([rt_xy], device=dev, dtype=torch.float32))
                    env_u.target_yaw.fill_(float(sc["retarget_yaw_rad"]))
                    env_u._last_obs_cache = None
                    retargeted = True
                    arrived_t = None
                    stable_s = 0.0

                if kind == "height_lunge":
                    stage_idx = min(step // sc["steps_per_h"], len(sc["heights"]) - 1)
                    h_val = float(sc["heights"][stage_idx])
                    env_u.target_h.fill_(h_val)
                    env_u.i_non_strike.fill_(abs(h_val - READY_ROOT_Z) < 1e-3)
                    env_u._last_obs_cache = None

                f = _step_frozen(env_u, actor)
                fell_now = bool(f[0].item())
                fell = fell or fell_now

                data = env_u.robot.data
                body_pos_local = data.body_link_pos_w[0].cpu().numpy() - origin[None, :]
                pelvis_local = body_pos_local[env_u.waist_id]
                root_z = float(data.root_pos_w[0, 2].cpu().item() - origin[2])
                vel_xy = data.body_com_lin_vel_w[0, env_u.waist_id, :2].cpu().numpy()
                speed = float(np.linalg.norm(vel_xy))
                tgt_cur_xy = env_u.target_xy[0].cpu().numpy()
                tgt_cur_yaw = float(env_u.target_yaw[0].cpu().item())
                tgt_cur_h = float(env_u.target_h[0].cpu().item())
                dist = float(np.linalg.norm(pelvis_local[:2] - tgt_cur_xy))
                drift_p0_cm = 100.0 * float(np.linalg.norm(pelvis_local[:2] - p0[0].cpu().numpy()))

                waist_quat = data.body_link_quat_w[0, env_u.waist_id].cpu().numpy()
                pyaw = float(yaw_from_quat(data.body_link_quat_w[:, env_u.waist_id])[0].cpu().item())
                yaw_err_deg = math.degrees(float(wrap_to_pi(env_u.target_yaw - pyaw)[0].cpu().item()))
                pitch_deg = _pitch_deg_from_quat(waist_quat)
                q_rms = float(
                    (data.joint_pos[0, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
                    .square()
                    .mean()
                    .sqrt()
                    .cpu()
                    .item()
                )
                g_r = float(env_u.g_ready[0].cpu().item())

                racket_quat = (
                    data.body_link_quat_w[0, special_idx["racket_link"]].cpu().numpy()
                    if "racket_link" in special_idx
                    else None
                )
                fc = env_u.feet_contact.data.net_forces_w[0, env_u.feet_sensor_order, 2].cpu().numpy()
                feet_flags = (bool(fc[0] > 8.0), bool(fc[1] > 8.0))

                max_xy_drift_cm = max(max_xy_drift_cm, drift_p0_cm)
                max_yaw_err_deg = max(max_yaw_err_deg, abs(yaw_err_deg))
                q_rms_list.append(q_rms)
                trail_xy.append(pelvis_local[:2].copy())
                if len(trail_xy) > 75:
                    trail_xy.pop(0)

                if kind in ("sprint", "reversal") and step >= settle_steps:
                    t_move = (step - settle_steps) * DT
                    peak_speed = max(peak_speed, speed)
                    if dist <= 0.16 and speed <= 0.25 and abs(math.radians(yaw_err_deg)) <= 0.22 and not fell_now:
                        stable_s += DT
                    else:
                        stable_s = 0.0
                    can_arrive = (kind == "sprint") or retargeted
                    if can_arrive and arrived_t is None and stable_s >= 0.25 - 1e-6:
                        arrived_t = t_move

                if kind == "height_lunge":
                    local_s = step % sc["steps_per_h"]
                    if local_s >= sc["steps_per_h"] // 2:
                        h_err_sq_steady.append((root_z - tgt_cur_h) ** 2)

                # Update smooth 3D camera
                if sc["camera"] == "closeup":
                    focus = np.array([pelvis_local[0] + 0.05, pelvis_local[1], 0.56], dtype=np.float32)
                    eye = np.array([pelvis_local[0] - 1.65, pelvis_local[1] - 2.35, 1.48], dtype=np.float32)
                else:
                    vis_t = tgt_cur_xy if step >= settle_steps else np.array(t_xy, dtype=np.float32)
                    mid = 0.68 * pelvis_local + 0.32 * np.array([vis_t[0], vis_t[1], 0.55], dtype=np.float32)
                    cam_focus = 0.88 * cam_focus + 0.12 * mid
                    focus = np.array([cam_focus[0] + 0.25, cam_focus[1], 0.52], dtype=np.float32)
                    eye = np.array([cam_focus[0] - 2.55, cam_focus[1] - 3.65, 2.38], dtype=np.float32)
                cam.look_at(eye, focus)

                frame = _render_arena_and_court(cam)
                vis_target_xy = tgt_cur_xy if (kind not in ("sprint", "reversal") or step >= settle_steps) else np.array(t_xy, dtype=np.float32)
                _draw_floor_overlays(
                    frame,
                    cam,
                    vis_target_xy,
                    tgt_cur_yaw if step >= settle_steps else t_yaw,
                    pelvis_local[:2],
                    vel_xy,
                    trail_xy,
                    tgt_cur_h,
                    arrived=(arrived_t is not None),
                )
                _draw_robot_3d(frame, cam, body_pos_local, racket_quat, bone_idx, special_idx, feet_flags, fell_now)
                _draw_minimap_and_speedbar(frame, pelvis_local[:2], pyaw, vis_target_xy, trail_xy, speed, peak_speed)

                # Build Chinese telemetry lines
                badge = None
                if fell_now:
                    badge = ("跌倒!", (255, 85, 85))
                elif kind in ("sprint", "reversal") and arrived_t is not None:
                    badge = ("已锁稳准备姿!", (110, 255, 150))
                elif kind == "reversal" and retargeted and (step - (settle_steps + sc["retarget_step"])) < 25:
                    badge = ("紧急变向!", (255, 215, 80))

                if kind == "quiet_ready":
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (f"准备态吸引子保持 (g_ready={g_r:.2f})  |  t={step * DT:.2f} s  |  俯仰 {pitch_deg:+.1f}°", F_BOLD, (125, 255, 155)),
                        (f"XY 漂移 {drift_p0_cm:4.2f} cm  |  腿关节误差 {q_rms:.3f} rad  |  质心高 {root_z:.3f} m", F_TEXT, (232, 238, 245)),
                        (f"{args_cli.tag}  ·  {phys_label}  ·  右下角：俯视轨迹 + 速度条(满格4.5m/s)", F_SMALL, (185, 198, 212)),
                    ]
                elif kind == "waist_whip":
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (f"上身爆发挥拍扰动下脚底稳态  |  t={step * DT:.2f} s  |  骨盆偏角 {yaw_err_deg:+5.1f}°", F_BOLD, (255, 220, 120)),
                        (f"XY 漂移 {drift_p0_cm:4.2f} cm  |  俯仰 {pitch_deg:+.1f}°  |  质心高 {root_z:.3f} m", F_TEXT, (232, 238, 245)),
                        (f"{args_cli.tag}  ·  {phys_label}  ·  脚底绿圈=稳定着地接触", F_SMALL, (185, 198, 212)),
                    ]
                elif kind in ("sprint", "reversal"):
                    if step < settle_steps:
                        st_txt, st_col = "起跑前稳态准备...", (210, 225, 240)
                    elif arrived_t is not None:
                        st_txt, st_col = f"已急停锁稳！(用时 {arrived_t:.2f} s · 峰值 {peak_speed:.2f} m/s)", (120, 255, 155)
                    elif dist < 0.85:
                        st_txt, st_col = f"急停制动区 · 距目标 {dist:.2f} m · 俯仰 {pitch_deg:+.1f}°", (255, 215, 110)
                    else:
                        st_txt, st_col = f"高速冲刺 · 实测 {speed:.2f} m/s (峰值 {peak_speed:.2f} m/s)", (110, 225, 255)
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (st_txt, F_BOLD, st_col),
                        (f"距目标 {dist:4.2f} m  |  偏航误差 {yaw_err_deg:+5.1f}°  |  质心高 {root_z:.3f} m  |  g_ready={g_r:.2f}", F_TEXT, (232, 238, 245)),
                        (f"{args_cli.tag}  ·  {phys_label}  ·  绿圈=0.16m目标  ·  青箭=速度矢量  ·  橙轨=骨盆轨迹", F_SMALL, (185, 198, 212)),
                    ]
                else:
                    h_err_cm = 100.0 * abs(root_z - tgt_cur_h)
                    lines = [
                        (title, F_TITLE, (255, 255, 255)),
                        (f"目标高 h={tgt_cur_h:.3f} m  |  实测 {root_z:.3f} m  |  跟踪误差 {h_err_cm:4.2f} cm", F_BOLD, (115, 230, 255)),
                        (f"XY 漂移 {drift_p0_cm:4.2f} cm  |  俯仰 {pitch_deg:+.1f}°  |  t={step * DT:.2f} s", F_TEXT, (232, 238, 245)),
                        (f"{args_cli.tag}  ·  {phys_label}  ·  青色腰环=目标重心高度参考面", F_SMALL, (185, 198, 212)),
                    ]

                frame = _draw_hud(frame, lines, badge=badge)
                last_frame = frame
                proc.stdin.write(frame.tobytes())
                frames_written += 1

                if fell_now:
                    for _ in range(25):
                        proc.stdin.write(frame.tobytes())
                        frames_written += 1
                    break

                if kind in ("sprint", "reversal") and arrived_t is not None:
                    post_arrive_hold += 1
                    if post_arrive_hold >= sc["post_hold_steps"]:
                        break

            if last_frame is not None and not fell:
                for _ in range(12):
                    proc.stdin.write(last_frame.tobytes())
                    frames_written += 1

            row: dict = {"scenario": title, "fell": fell}
            if kind == "quiet_ready":
                row["max_xy_drift_cm"] = round(max_xy_drift_cm, 2)
                row["mean_q_leg_rms_rad"] = round(sum(q_rms_list) / max(len(q_rms_list), 1), 4)
            elif kind == "waist_whip":
                row["max_xy_drift_cm"] = round(max_xy_drift_cm, 2)
                row["max_pelvis_yaw_err_deg"] = round(max_yaw_err_deg, 2)
            elif kind in ("sprint", "reversal"):
                row["peak_speed_mps"] = round(peak_speed, 3)
                row["arrived_s"] = round(arrived_t, 3) if arrived_t is not None else None
                if kind == "sprint" and arrived_t is not None:
                    d_init = math.hypot(t_xy[0] - s_xy[0], t_xy[1] - s_xy[1])
                    row["avg_speed_mps"] = round(d_init / max(arrived_t - 0.25, 0.15), 3)
                row["final_dist_cm"] = round(100.0 * dist, 1)
            else:
                rmse_cm = 100.0 * math.sqrt(sum(h_err_sq_steady) / max(len(h_err_sq_steady), 1))
                row["steady_height_rmse_cm"] = round(rmse_cm, 2)
            summary.append(row)
            print(f"[record_2a_pro] {row}", flush=True)

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_out[-400:]}")

        json_path = out_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": os.path.abspath(args_cli.checkpoint),
                    "mode": args_cli.mode,
                    "dt": env_u.physics_dt,
                    "decimation": env_u.cfg.decimation,
                    "frames": frames_written,
                    "duration_s": round(frames_written / float(args_cli.fps), 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                    "scenarios": summary,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        size_mb = out_path.stat().st_size / 1e6
        print(
            f"[record_2a_pro] DONE: {out_path} ({size_mb:.2f} MB, {frames_written} frames, "
            f"{frames_written / args_cli.fps:.1f}s video in {time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
    finally:
        env_u.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(exit_code)
