"""Fast non-RTX 1 ms PhysX showcase recorder + diagonal 3D perspective broadcast renderer for V8.

Simulates 8 x 40 steady-state, 50/50 side-balanced rallies in a single headless GPU Isaac Lab session:
  1. V8 vs V1 (40 rallies)
  2. V8 vs V2 (40 rallies)
  3. V8 vs V3 (40 rallies)
  4. V8 vs V4 (40 rallies)
  5. V8 vs V5 (40 rallies)
  6. V8 vs V6 (40 rallies)
  7. V8 vs V7 (40 rallies)
  8. V8 vs V8 self-play (40 rallies)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_courts", type=int, default=40)
parser.add_argument("--pre_steps", type=int, default=100)
parser.add_argument("--render_stride", type=int, default=2)
parser.add_argument("--max_steps", type=int, default=3200)
parser.add_argument("--seed", type=int, default=701)
parser.add_argument("--video_width", type=int, default=1280)
parser.add_argument("--video_height", type=int, default=720)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--mirror_dir", default=None)
parser.add_argument("--v8_pt", required=True)
parser.add_argument("--v1_pt", required=True)
parser.add_argument("--v2_pt", required=True)
parser.add_argument("--v3_pt", required=True)
parser.add_argument("--v4_pt", required=True)
parser.add_argument("--v5_pt", required=True)
parser.add_argument("--v6_pt", required=True)
parser.add_argument("--v7_pt", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.assets.court import BadmintonCourtCfg  # noqa: E402
from badmintonlab_game.be2e_v3.rewards import own_side_landing_loss  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor, V2TeacherGPU, reset_v1_side_pose  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_COURT = BadmintonCourtCfg()

# Skeleton bone connections (link_a, link_b, radius_m, part_group)
# part_group: "jersey" (team color), "dark" (joints/shins/forearms), "head", "foot"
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
    ("/mnt/c/Windows/Fonts/msyh.ttc", 0),
    ("/mnt/c/Windows/Fonts/simhei.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)
_FONT_BOLD = (
    ("/mnt/c/Windows/Fonts/msyhbd.ttc", 0),
    ("/mnt/c/Windows/Fonts/msyh.ttc", 0),
    ("/mnt/c/Windows/Fonts/simhei.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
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


F_TEAM = _load_font(24, True)
F_SCORE = _load_font(34, True)
F_SUB = _load_font(18, False)
F_POPUP = _load_font(27, True)
F_POPUP_SUB = _load_font(20, True)
F_BANNER = _load_font(34, True)
F_TAG = _load_font(15, True)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


class BroadcastCamera3D:
    """Perspective broadcast camera looking from side-elevated vantage point."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.w = int(width)
        self.h = int(height)
        self.eye = np.array([3.6, -10.8, 6.2], dtype=np.float32)
        target = np.array([0.0, 0.0, 0.70], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        fwd = target - self.eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        true_up = np.cross(right, fwd)
        self.R = np.stack((right, -true_up, fwd), axis=0)  # rows: +u, +v(down), +depth
        fov_y = math.radians(44.0)
        self.fy = 0.5 * self.h / math.tan(0.5 * fov_y)
        self.fx = self.fy
        self.cx = 0.5 * self.w
        self.cy = 0.5 * self.h

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (..., 3) world points -> (uv (..., 2), depth (...))."""
        rel = pts - self.eye
        cam = rel @ self.R.T
        z = np.maximum(cam[..., 2], 0.15)
        u = self.cx + self.fx * (cam[..., 0] / z)
        v = self.cy + self.fy * (cam[..., 1] / z)
        return np.stack((u, v), axis=-1), cam[..., 2]

    def px_radius(self, world_r: float, depth: float) -> int:
        return max(1, int(round(self.fx * world_r / max(depth, 0.2))))


def _build_static_court_canvas(cam: BroadcastCamera3D) -> tuple[np.ndarray, list]:
    """Pre-render arena backdrop, tournament green court, white markings, and net geometry."""
    w, h = cam.w, cam.h
    # Dark studio arena vertical gradient
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = (18 + 16 * y_grad).astype(np.uint8)  # B
    bg[:, :, 1] = (20 + 18 * y_grad).astype(np.uint8)  # G
    bg[:, :, 2] = (28 + 20 * y_grad).astype(np.uint8)  # R

    def _fill_quad(pts3: list[tuple[float, float, float]], bgr: tuple[int, int, int]) -> None:
        uv, _ = cam.project(np.array(pts3, dtype=np.float32))
        cv2.fillConvexPoly(bg, np.round(uv).astype(np.int32), bgr, lineType=cv2.LINE_AA)

    def _draw_line(p0: tuple[float, float, float], p1: tuple[float, float, float], bgr: tuple[int, int, int], th: int = 2) -> None:
        uv, _ = cam.project(np.array([p0, p1], dtype=np.float32))
        cv2.line(bg, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), bgr, th, cv2.LINE_AA)

    hl = _COURT.half_length  # 6.70
    dw = _COURT.doubles_half_width  # 3.05
    sw = _COURT.singles_half_width  # 2.59
    ss = 1.98  # short service line
    ls = hl - 0.76  # doubles long service line

    # Outer dark-teal surround mat
    _fill_quad([(-8.8, -5.0, 0.0), (8.8, -5.0, 0.0), (8.8, 5.0, 0.0), (-8.8, 5.0, 0.0)], (58, 66, 36))
    # Main badminton court green mat
    _fill_quad([(-hl, -dw, 0.0), (hl, -dw, 0.0), (hl, dw, 0.0), (-hl, dw, 0.0)], (82, 134, 52))
    # Subtle lighter green inside singles court for crystal-clear in/out visibility
    _fill_quad([(-hl, -sw, 0.0), (hl, -sw, 0.0), (hl, sw, 0.0), (-hl, sw, 0.0)], (90, 148, 58))
    # Subtle side tint markers (left red zone / right blue zone outside baselines)
    _fill_quad([(-hl - 0.35, -dw, 0.0), (-hl - 0.05, -dw, 0.0), (-hl - 0.05, dw, 0.0), (-hl - 0.35, dw, 0.0)], (60, 62, 165))
    _fill_quad([(hl + 0.05, -dw, 0.0), (hl + 0.35, -dw, 0.0), (hl + 0.35, dw, 0.0), (hl + 0.05, dw, 0.0)], (175, 95, 45))

    white = (242, 246, 248)
    # Baselines & doubles sidelines
    _draw_line((-hl, -dw, 0.002), (hl, -dw, 0.002), white, 2)
    _draw_line((-hl, dw, 0.002), (hl, dw, 0.002), white, 2)
    _draw_line((-hl, -dw, 0.002), (-hl, dw, 0.002), white, 3)
    _draw_line((hl, -dw, 0.002), (hl, dw, 0.002), white, 3)
    # Singles sidelines (brighter/thicker since singles bounds are used!)
    _draw_line((-hl, -sw, 0.003), (hl, -sw, 0.003), (255, 255, 255), 3)
    _draw_line((-hl, sw, 0.003), (hl, sw, 0.003), (255, 255, 255), 3)
    # Service lines & center line
    _draw_line((-ss, -dw, 0.002), (-ss, dw, 0.002), white, 2)
    _draw_line((ss, -dw, 0.002), (ss, dw, 0.002), white, 2)
    _draw_line((-ls, -dw, 0.002), (-ls, dw, 0.002), (200, 220, 200), 1)
    _draw_line((ls, -dw, 0.002), (ls, dw, 0.002), (200, 220, 200), 1)
    _draw_line((-hl, 0.0, 0.002), (-ss, 0.0, 0.002), white, 2)
    _draw_line((ss, 0.0, 0.002), (hl, 0.0, 0.002), white, 2)
    # Net ground shadow line
    _draw_line((0.0, -dw, 0.002), (0.0, dw, 0.002), (45, 75, 35), 3)

    # Precompute 3D net vertices for overlay rendering
    net_top = np.array(
        [
            [0.0, -dw, _COURT.net_edge_height],
            [0.0, 0.0, _COURT.net_center_height],
            [0.0, dw, _COURT.net_edge_height],
        ],
        dtype=np.float32,
    )
    net_bot = np.array([[0.0, -dw, 0.76], [0.0, 0.0, 0.76], [0.0, dw, 0.76]], dtype=np.float32)
    return bg, [net_top, net_bot, dw]


def _draw_net_overlay(frame: np.ndarray, cam: BroadcastCamera3D, net_info: list) -> None:
    net_top, net_bot, dw = net_info
    overlay = frame.copy()
    poly3 = np.concatenate((net_top, net_bot[::-1]), axis=0)
    uv_poly, _ = cam.project(poly3)
    cv2.fillPoly(overlay, [np.round(uv_poly).astype(np.int32)], (210, 215, 220), lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.24, frame, 0.76, 0.0, dst=frame)

    # Vertical mesh lines
    for y in np.linspace(-dw, dw, 17):
        h_top = _COURT.net_center_height + (_COURT.net_edge_height - _COURT.net_center_height) * abs(y) / dw
        uv, _ = cam.project(np.array([[0.0, y, 0.76], [0.0, y, h_top]], dtype=np.float32))
        cv2.line(frame, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), (195, 200, 205), 1, cv2.LINE_AA)
    # Horizontal mesh lines
    for z_frac in (0.0, 0.33, 0.67):
        pts = np.array(
            [
                [0.0, -dw, 0.76 + z_frac * (_COURT.net_edge_height - 0.76)],
                [0.0, 0.0, 0.76 + z_frac * (_COURT.net_center_height - 0.76)],
                [0.0, dw, 0.76 + z_frac * (_COURT.net_edge_height - 0.76)],
            ],
            dtype=np.float32,
        )
        uv, _ = cam.project(pts)
        cv2.polylines(frame, [np.round(uv).astype(np.int32)], False, (195, 200, 205), 1, cv2.LINE_AA)

    # White net top tape
    uv_top, _ = cam.project(net_top)
    cv2.polylines(frame, [np.round(uv_top).astype(np.int32)], False, (255, 255, 255), 4, cv2.LINE_AA)
    # Net posts
    for y in (-dw, dw):
        uv_p, _ = cam.project(np.array([[0.0, y, 0.0], [0.0, y, _COURT.net_edge_height + 0.04]], dtype=np.float32))
        cv2.line(frame, tuple(np.round(uv_p[0]).astype(int)), tuple(np.round(uv_p[1]).astype(int)), (65, 70, 80), 5, cv2.LINE_AA)


def _draw_robot_3d(
    frame: np.ndarray,
    cam: BroadcastCamera3D,
    body_pos: np.ndarray,
    racket_quat: np.ndarray,
    bone_idx: list[tuple[int, int, float, str]],
    special_idx: dict[str, int],
    side: int,
    fell: bool,
) -> None:
    """Draw depth-sorted 3D articulated Booster T1 robot + racket + shadow + overhead team beacon."""
    jersey_bgr = (58, 58, 232) if side == 0 else (238, 134, 42)
    jersey_hi = (105, 110, 255) if side == 0 else (255, 178, 92)
    dark_bgr = (52, 56, 66)
    foot_bgr = (34, 38, 46)
    head_bgr = (210, 218, 228) if side == 0 else (200, 220, 238)

    # 1. Ground shadow ellipse under pelvis + feet
    pelvis_p = body_pos[special_idx["Waist"]]
    sh_pts = np.array(
        [[pelvis_p[0] + 0.28 * math.cos(a), pelvis_p[1] + 0.22 * math.sin(a), 0.004] for a in np.linspace(0, 2 * math.pi, 16)],
        dtype=np.float32,
    )
    uv_sh, _ = cam.project(sh_pts)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [np.round(uv_sh).astype(np.int32)], (22, 42, 18), lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0.0, dst=frame)

    # 2. Collect depth-sorted draw primitives (bones, head, racket)
    uv_all, d_all = cam.project(body_pos)
    prims: list[tuple[float, str, tuple]] = []

    for ia, ib, rad, grp in bone_idx:
        depth = 0.5 * (float(d_all[ia]) + float(d_all[ib]))
        p0 = tuple(np.round(uv_all[ia]).astype(int))
        p1 = tuple(np.round(uv_all[ib]).astype(int))
        th = max(2, 2 * cam.px_radius(rad, depth))
        col = jersey_bgr if grp == "jersey" else (foot_bgr if grp == "foot" else dark_bgr)
        hi = jersey_hi if grp == "jersey" else (90, 96, 108)
        prims.append((depth, "bone", (p0, p1, th, col, hi)))

    # Head sphere
    ih = special_idx["H2"]
    dh = float(d_all[ih])
    prims.append((dh - 0.05, "sphere", (tuple(np.round(uv_all[ih]).astype(int)), cam.px_radius(0.095, dh), head_bgr, jersey_bgr)))

    # Racket shaft + oriented 3D oval head
    ir_hand = special_idx["right_hand_link"]
    ir_sw = special_idx["racket_sweet_spot"]
    p_hand = body_pos[ir_hand]
    p_sw = body_pos[ir_sw]
    shaft_vec = p_sw - p_hand
    shaft_len = float(np.linalg.norm(shaft_vec))
    rot_r = _quat_to_rotmat(racket_quat)
    if shaft_len > 1e-4:
        u_long = shaft_vec / shaft_len
    else:
        u_long = rot_r[:, 2]
    # Racket face normal is local +X; in-plane width axis is perpendicular to both normal and shaft
    face_n = rot_r[:, 0]
    u_wide = np.cross(face_n, u_long)
    wn = float(np.linalg.norm(u_wide))
    if wn < 1e-4:
        u_wide = rot_r[:, 1]
    else:
        u_wide /= wn
    throat_p = p_sw - u_long * 0.14
    uv_sh0, d_sh0 = cam.project(np.stack((p_hand, throat_p), axis=0))
    prims.append((float(d_sh0.mean()), "shaft", (tuple(np.round(uv_sh0[0]).astype(int)), tuple(np.round(uv_sh0[1]).astype(int)))))

    # 20-point 3D oval hoop centered at sweet_spot (semi-axes: 0.13m along shaft, 0.10m wide)
    angles = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
    hoop3 = p_sw[None, :] + 0.13 * np.cos(angles)[:, None] * u_long[None, :] + 0.10 * np.sin(angles)[:, None] * u_wide[None, :]
    uv_hoop, d_hoop = cam.project(hoop3.astype(np.float32))
    prims.append((float(d_hoop.mean()), "hoop", (np.round(uv_hoop).astype(np.int32), jersey_hi)))

    # Draw far-to-near (painter's algorithm)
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
            cv2.line(frame, p0, p1, (220, 225, 232), 3, cv2.LINE_AA)
        elif kind == "hoop":
            pts2, col = payload
            cv2.polylines(frame, [pts2], True, (245, 248, 255), 3, cv2.LINE_AA)
            cv2.polylines(frame, [pts2], True, col, 1, cv2.LINE_AA)

    # 3. Overhead glowing Red/Blue team beacon
    beacon_p = body_pos[ih].copy()
    beacon_p[2] = max(float(beacon_p[2]) + 0.42, 0.85)
    uv_b, d_b = cam.project(beacon_p[None, :])
    bc = tuple(np.round(uv_b[0]).astype(int))
    br = max(6, cam.px_radius(0.085, float(d_b[0])))
    glow = (80, 90, 255) if side == 0 else (255, 175, 70)
    cv2.circle(frame, bc, br + 4, glow, 2, cv2.LINE_AA)
    cv2.circle(frame, bc, br, jersey_bgr, -1, cv2.LINE_AA)
    cv2.circle(frame, bc, max(2, br // 3), (255, 255, 255), -1, cv2.LINE_AA)
    if fell:
        cv2.putText(frame, "FALL!", (bc[0] - 24, bc[1] - br - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 220, 255), 2, cv2.LINE_AA)


def _draw_hud(
    frame_bgr: np.ndarray,
    *,
    p0_name: str,
    p1_name: str,
    s0: int,
    s1: int,
    rally_idx: int,
    total_rallies: int,
    cur_hits: int,
    server: int,
    last_event: str,
    score_popup: tuple[int, str, str] | None = None,
    winner_banner: str | None = None,
) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    box_w, box_h = 860, 86
    x0 = (w - box_w) // 2
    y0 = 14
    draw.rounded_rectangle((x0, y0, x0 + box_w, y0 + box_h), 14, fill=(12, 16, 26, 205), outline=(255, 255, 255, 90), width=1)

    red_flash = score_popup is not None and score_popup[0] == 0
    blue_flash = score_popup is not None and score_popup[0] == 1
    red_bg = (245, 70, 70, 245) if red_flash else (200, 42, 42, 220)
    blue_bg = (60, 150, 255, 245) if blue_flash else (34, 108, 220, 220)

    draw.rounded_rectangle((x0 + 14, y0 + 10, x0 + 284, y0 + 48), 9, fill=red_bg, outline=(255, 220, 120, 255) if red_flash else None, width=2 if red_flash else 0)
    draw.rounded_rectangle((x0 + box_w - 284, y0 + 10, x0 + box_w - 14, y0 + 48), 9, fill=blue_bg, outline=(255, 220, 120, 255) if blue_flash else None, width=2 if blue_flash else 0)

    p0_lbl = f"● {p0_name}" + (" [发]" if server == 0 else "")
    p1_lbl = ("[发] " if server == 1 else "") + f"{p1_name} ●"
    w0 = draw.textlength(p0_lbl, font=F_TEAM)
    w1 = draw.textlength(p1_lbl, font=F_TEAM)
    draw.text((x0 + 14 + (270 - w0) / 2, y0 + 14), p0_lbl, font=F_TEAM, fill=(255, 255, 255, 255))
    draw.text((x0 + box_w - 284 + (270 - w1) / 2, y0 + 14), p1_lbl, font=F_TEAM, fill=(255, 255, 255, 255))

    sc_txt = f"{s0}  :  {s1}"
    sc_w = draw.textlength(sc_txt, font=F_SCORE)
    draw.text((x0 + (box_w - sc_w) / 2, y0 + 7), sc_txt, font=F_SCORE, fill=(255, 242, 155, 255))

    sub_text = f"第 {rally_idx}/{total_rallies} 球  |  当前 {cur_hits} 拍" + (f"  |  {last_event}" if last_event else "")
    sw = draw.textlength(sub_text, font=F_SUB)
    draw.text((x0 + (box_w - sw) / 2, y0 + 56), sub_text, font=F_SUB, fill=(215, 230, 245, 255))

    if score_popup is not None and not winner_banner:
        win_side, msg, reason_txt = score_popup
        r_line = f"得分原因：{reason_txt}"
        pw = int(max(draw.textlength(msg, font=F_POPUP), draw.textlength(r_line, font=F_POPUP_SUB))) + 56
        ph = 94
        px = (w // 4 - pw // 2) if win_side == 0 else (3 * w // 4 - pw // 2)
        px = max(24, min(w - pw - 24, px))
        py = 114
        bg = (210, 38, 38, 235) if win_side == 0 else (28, 102, 225, 235)
        draw.rounded_rectangle((px, py, px + pw, py + ph), 12, fill=bg, outline=(255, 235, 130, 245), width=2)
        tw = draw.textlength(msg, font=F_POPUP)
        rw = draw.textlength(r_line, font=F_POPUP_SUB)
        draw.text((px + (pw - tw) / 2, py + 11), msg, font=F_POPUP, fill=(255, 255, 255, 255))
        draw.text((px + (pw - rw) / 2, py + 53), r_line, font=F_POPUP_SUB, fill=(255, 244, 165, 255))

    if winner_banner:
        bw = int(draw.textlength(winner_banner, font=F_BANNER)) + 84
        bh = 86
        bx = (w - bw) // 2
        by = (h - bh) // 2
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), 16, fill=(10, 16, 28, 232), outline=(255, 215, 90, 255), width=3)
        tw = draw.textlength(winner_banner, font=F_BANNER)
        draw.text((bx + (bw - tw) / 2, by + 22), winner_banner, font=F_BANNER, fill=(255, 242, 160, 255))

    out_rgb = np.array(Image.alpha_composite(img, overlay).convert("RGB"))
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def _render_match_video(
    rallies: list[dict],
    body_names: list[str],
    out_mp4: Path,
    p0_name: str,
    p1_name: str,
    width: int,
    height: int,
    fps: int = 25,
) -> dict:
    t0 = time.perf_counter()
    name_to_idx = {n: i for i, n in enumerate(body_names)}
    bone_idx = [(name_to_idx[a], name_to_idx[b], r, g) for a, b, r, g in _SKELETON_BONES]
    special_idx = {k: name_to_idx[k] for k in ("Waist", "H2", "right_hand_link", "racket_link", "racket_sweet_spot")}

    cam = BroadcastCamera3D(width, height)
    static_bg, net_info = _build_static_court_canvas(cam)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    s0 = 0
    s1 = 0
    last_event = ""
    frames_written = 0
    reason_counts: dict[str, int] = {}
    total_r = len(rallies)

    def _draw_scene(r0_p, r0_rq, r1_p, r1_rq, sh_p, trail, f0, f1, land_mark=None):
        frame = static_bg.copy()
        # Sort robots and net by true camera depth (further drawn first)
        pts_depth = np.stack((r0_p[special_idx["Waist"]], r1_p[special_idx["Waist"]], np.array([0.0, 0.0, 0.8], dtype=np.float32)), axis=0)
        _, depths = cam.project(pts_depth)
        order = [(float(depths[0]), 0), (float(depths[1]), 1), (float(depths[2]), 2)]
        order.sort(key=lambda x: x[0], reverse=True)
        for _, obj_id in order:
            if obj_id == 0:
                _draw_robot_3d(frame, cam, r0_p, r0_rq, bone_idx, special_idx, 0, f0)
            elif obj_id == 1:
                _draw_robot_3d(frame, cam, r1_p, r1_rq, bone_idx, special_idx, 1, f1)
            else:
                _draw_net_overlay(frame, cam, net_info)

        # Shuttle ground shadow + trail + bright orb
        sh_g = np.array([[sh_p[0], sh_p[1], 0.005]], dtype=np.float32)
        uv_sg, _ = cam.project(sh_g)
        cv2.circle(frame, tuple(np.round(uv_sg[0]).astype(int)), 4, (25, 48, 22), -1, cv2.LINE_AA)

        if len(trail) >= 2:
            uv_tr, _ = cam.project(np.array(trail, dtype=np.float32))
            pts_tr = np.round(uv_tr).astype(np.int32)
            n_tr = len(pts_tr)
            for k in range(1, n_tr):
                alpha = k / float(n_tr)
                col = (int(90 + 165 * alpha), int(215 + 40 * alpha), int(235 + 20 * alpha))
                cv2.line(frame, tuple(pts_tr[k - 1]), tuple(pts_tr[k]), col, max(1, int(round(1 + 2.5 * alpha))), cv2.LINE_AA)

        uv_sh, d_sh = cam.project(sh_p[None, :])
        sc = tuple(np.round(uv_sh[0]).astype(int))
        sr = max(4, cam.px_radius(0.055, float(d_sh[0])))
        cv2.circle(frame, sc, sr + 2, (40, 200, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, sc, sr, (255, 255, 255), -1, cv2.LINE_AA)

        if land_mark is not None:
            lm_p, is_in = land_mark
            ring_pts = np.array(
                [[lm_p[0] + 0.20 * math.cos(a), lm_p[1] + 0.20 * math.sin(a), 0.01] for a in np.linspace(0, 2 * math.pi, 20)],
                dtype=np.float32,
            )
            uv_lm, _ = cam.project(ring_pts)
            col_lm = (80, 255, 110) if is_in else (70, 70, 255)
            cv2.polylines(frame, [np.round(uv_lm).astype(np.int32)], True, col_lm, 3, cv2.LINE_AA)
        return frame

    try:
        for r_i, rec in enumerate(rallies, start=1):
            r0_ps = rec["r0_pos"]
            r0_rqs = rec["r0_rquat"]
            r1_ps = rec["r1_pos"]
            r1_rqs = rec["r1_rquat"]
            sh_ps = rec["sh_pos"]
            hits_seq = rec["hits_seq"]
            f0_seq = rec["f0_seq"]
            f1_seq = rec["f1_seq"]
            server = int(rec["server"])
            winner = int(rec["winner"])
            reason = str(rec["reason"])
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

            trail: list[np.ndarray] = []
            for fi in range(len(sh_ps)):
                trail.append(sh_ps[fi])
                if len(trail) > 14:
                    trail.pop(0)
                frame = _draw_scene(r0_ps[fi], r0_rqs[fi], r1_ps[fi], r1_rqs[fi], sh_ps[fi], trail, bool(f0_seq[fi]), bool(f1_seq[fi]))
                frame = _draw_hud(
                    frame,
                    p0_name=p0_name, p1_name=p1_name, s0=s0, s1=s1,
                    rally_idx=r_i, total_rallies=total_r, cur_hits=int(hits_seq[fi]),
                    server=server, last_event=last_event,
                )
                proc.stdin.write(frame.tobytes())
                frames_written += 1

            # Update score & hold popup for 1.0s (25 frames)
            if winner == 0:
                s0 += 1
                win_msg = f"+1 {p0_name} 得分!"
                last_event = f"第{r_i}球: 红方+1 ({rec['hits']}拍 · {reason})"
            else:
                s1 += 1
                win_msg = f"+1 {p1_name} 得分!"
                last_event = f"第{r_i}球: 蓝方+1 ({rec['hits']}拍 · {reason})"

            last_sh = sh_ps[-1]
            is_in = abs(float(last_sh[0])) <= _COURT.half_length and abs(float(last_sh[1])) <= _COURT.singles_half_width
            base_hold = _draw_scene(
                r0_ps[-1], r0_rqs[-1], r1_ps[-1], r1_rqs[-1], last_sh, trail,
                bool(f0_seq[-1]), bool(f1_seq[-1]), land_mark=(last_sh, is_in),
            )
            hold_frame = _draw_hud(
                base_hold,
                p0_name=p0_name, p1_name=p1_name, s0=s0, s1=s1,
                rally_idx=r_i, total_rallies=total_r, cur_hits=int(rec["hits"]),
                server=server, last_event=last_event,
                score_popup=(winner, win_msg, reason),
            )
            hold_bytes = hold_frame.tobytes()
            for _ in range(25):
                proc.stdin.write(hold_bytes)
                frames_written += 1

        # Final match summary banner for 2.0s (50 frames)
        win_banner = (
            f"全场结束  {p0_name} {s0} : {s1} {p1_name}  ({p0_name}胜)"
            if s0 > s1
            else (f"全场结束  {p0_name} {s0} : {s1} {p1_name}  ({p1_name}胜)" if s1 > s0 else f"全场结束  {p0_name} {s0} : {s1} {p1_name}  (平局)")
        )
        end_frame = _draw_hud(
            base_hold,
            p0_name=p0_name, p1_name=p1_name, s0=s0, s1=s1,
            rally_idx=total_r, total_rallies=total_r, cur_hits=int(rallies[-1]["hits"]),
            server=int(rallies[-1]["server"]), last_event=last_event,
            winner_banner=win_banner,
        )
        end_bytes = end_frame.tobytes()
        for _ in range(50):
            proc.stdin.write(end_bytes)
            frames_written += 1
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr[-500:]}")

    return {
        "p0_score": s0,
        "p1_score": s1,
        "total_rallies": total_r,
        "render_wall_time_s": round(time.perf_counter() - t0, 1),
        "video_fps": fps,
        "total_video_frames": frames_written,
        "total_video_duration_s": round(frames_written / float(fps), 2),
        "reason_counts": reason_counts,
        "full_video": str(out_mp4),
    }


def _classify_reason_from_env(base, i: int, winner: int, hits: int) -> str:
    if bool(base.serve_height_fault[i].item()):
        return "对手发球超高 (>1.15m)"
    if bool(base.double_hit_fault[i].item()):
        return "对手二次连击违例"
    if hits == 0:
        return "对手发球漏接"
    if bool(base.net_fault[i].item()):
        return "对手下网失误"
    if bool(base.out_fault[i].item()):
        sh_local = (base._shuttle.data.root_pos_w[i] - base.scene.env_origins[i]).cpu()
        return "对手打底线出界" if abs(float(sh_local[0])) > _COURT.half_length else "对手打边线出界"
    loser = 1 - winner
    last_h = int(base.last_hitter[i].item())
    if bool(base.shuttle_landed[i].item()) and last_h == loser:
        return "对手回球未过网"
    return "界内落地得分"


def _rot_z180_pos(pts: np.ndarray) -> np.ndarray:
    out = pts.copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def _rot_z180_quat(q: np.ndarray) -> np.ndarray:
    # q_z180 (0,0,0,1) * (w,x,y,z) = (-z, -y, x, w)
    return np.array([-q[3], -q[2], q[1], q[0]], dtype=np.float32)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    n_courts = int(args_cli.num_courts)
    stride = max(1, int(args_cli.render_stride))
    pre_steps = max(0, int(args_cli.pre_steps))
    env_cfg.scene.num_envs = n_courts
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    out_root = Path(args_cli.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mirror_dir = Path(args_cli.mirror_dir).expanduser().resolve() if args_cli.mirror_dir else None
    if mirror_dir:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        extractor = CourtRawObsExtractor(base)
        all_courts = torch.arange(n_courts, dtype=torch.long, device=dev)
        body_names = list(base._robots[0].body_names)
        rk_id0 = int(base._robots[0].find_bodies("racket_link")[0][0])
        rk_id1 = int(base._robots[1].find_bodies("racket_link")[0][0])
        v2_gpu = V2TeacherGPU.from_default_v2(
            n_courts, dev, base._robots[0], repo_root="/home/hw/badminton/BadmintonLab-Game"
        )

        # 50/50 balanced side assignment (0..19: V8 on side 0; 20..39: V8 on side 1, visually canonicalized so Red is always on left)
        v8_side = torch.zeros(n_courts, dtype=torch.long, device=dev)
        v8_side[n_courts // 2 :] = 1
        opp_side = 1 - v8_side
        v8_side_cpu = v8_side.cpu().tolist()

        matchups = [
            ("v8_vs_v1", f"01_v8_vs_v1_{n_courts}rallies.mp4", "V8-收口(红)", "V1-冠军(蓝)", args_cli.v1_pt, "v1", args_cli.seed + 0),
            ("v8_vs_v2", f"02_v8_vs_v2_{n_courts}rallies.mp4", "V8-收口(红)", "V2-50Hz(蓝)", args_cli.v2_pt, "v2", args_cli.seed + 1),
            ("v8_vs_v3", f"03_v8_vs_v3_{n_courts}rallies.mp4", "V8-收口(红)", "V3-GRU(蓝)", args_cli.v3_pt, "v3", args_cli.seed + 2),
            ("v8_vs_v4", f"04_v8_vs_v4_{n_courts}rallies.mp4", "V8-收口(红)", "V4-GRU(蓝)", args_cli.v4_pt, "v4", args_cli.seed + 3),
            ("v8_vs_v5", f"05_v8_vs_v5_{n_courts}rallies.mp4", "V8-收口(红)", "V5-低失误(蓝)", args_cli.v5_pt, "v5", args_cli.seed + 4),
            ("v8_vs_v6", f"06_v8_vs_v6_{n_courts}rallies.mp4", "V8-收口(红)", "V6-强稳(蓝)", args_cli.v6_pt, "v6", args_cli.seed + 5),
            ("v8_vs_v7", f"07_v8_vs_v7_{n_courts}rallies.mp4", "V8-收口(红)", "V7-特训(蓝)", args_cli.v7_pt, "v7", args_cli.seed + 6),
            ("v8_vs_self", f"08_v8_vs_v8_{n_courts}rallies.mp4", "V8-红队(红)", "V8-蓝队(蓝)", args_cli.v8_pt, "self", args_cli.seed + 7),
        ]

        all_summaries = {}
        for sub, fname, p0_name, p1_name, opp_pt, opp_kind, m_seed in matchups:
            print(f"\n=== [V8-Showcase] Simulating {sub} ({n_courts} steady-state balanced rallies, seed={m_seed}) ===", flush=True)
            t_sim0 = time.perf_counter()
            torch.manual_seed(m_seed)
            p0 = torch.jit.load(args_cli.v8_pt, map_location=dev).eval()
            p1 = None if opp_kind == "v2" else torch.jit.load(opp_pt, map_location=dev).eval()

            raw_env.reset()
            if opp_kind == "v1":
                for s in (0, 1):
                    m = opp_side == s
                    if m.any():
                        reset_v1_side_pose(base, all_courts[m], s)
            base.scene.write_data_to_sim()
            base.sim.forward()

            court_reset = torch.ones(n_courts, dtype=torch.bool, device=dev)
            v1_last_a = torch.zeros((n_courts, 23), device=dev)
            court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)
            court_armed = [pre_steps == 0] * n_courts
            court_done = [False] * n_courts
            cur_frames: list[list[tuple]] = [[] for _ in range(n_courts)]
            cur_server_canon = [
                0 if int(base.initial_hitter[i].item()) == v8_side_cpu[i] else 1 for i in range(n_courts)
            ]
            collected: list[dict] = []

            r0 = base._robots[0].data
            r1 = base._robots[1].data
            sh = base._shuttle.data
            origins = base.scene.env_origins

            for step_i in range(1, pre_steps + args_cli.max_steps + 1):
                if len(collected) >= n_courts:
                    break

                raw0 = extractor.build_raw_115(0, court_reset)
                raw1 = extractor.build_raw_115(1, court_reset)
                raw_both = torch.stack((raw0, raw1), dim=1)
                v8_raw = raw_both[all_courts, v8_side]
                opp_raw = raw_both[all_courts, opp_side]

                with torch.inference_mode():
                    a_v8 = p0(v8_raw).to(device=dev, dtype=torch.float32)
                    if opp_kind == "v2":
                        a_opp, _, _ = v2_gpu.step_raw_115(opp_raw)
                    elif opp_kind == "v1":
                        if court_reset.any():
                            v1_last_a = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(v1_last_a), v1_last_a)
                        r116_0 = extractor.build_raw_116_v1(0, v1_last_a, court_reset, all_courts)
                        r116_1 = extractor.build_raw_116_v1(1, v1_last_a, court_reset, all_courts)
                        r116 = torch.where((opp_side == 0).unsqueeze(-1), r116_0, r116_1)
                        a_opp = p1(r116).to(device=dev, dtype=torch.float32)
                        v1_last_a = a_opp.clone()
                    else:
                        a_opp = p1(opp_raw).to(device=dev, dtype=torch.float32)

                act_both = torch.empty((n_courts, 2, 23), device=dev)
                act_both[all_courts, v8_side] = a_v8
                act_both[all_courts, opp_side] = a_opp
                _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                for s in (0, 1):
                    rd = base._robots[s].data
                    h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                    tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                    court_fell[:, s] |= (h_rel < 0.45) | (tilt > 1.25)

                term_mask = base.rally_resolved | terminated
                tout_mask = (~term_mask) & truncated
                done_mask = term_mask | tout_mask

                # Capture frames ONLY for armed active courts after steady-state warmup
                any_armed = any(court_armed[i] and (not court_done[i]) for i in range(n_courts))
                need_capture = any_armed and ((step_i % stride == 0) or bool(done_mask.any().item()))
                if need_capture:
                    r0_pos_cpu = (r0.body_link_pos_w - origins.unsqueeze(1)).cpu().numpy().astype(np.float32)
                    r1_pos_cpu = (r1.body_link_pos_w - origins.unsqueeze(1)).cpu().numpy().astype(np.float32)
                    r0_rq_cpu = r0.body_link_quat_w[:, rk_id0].cpu().numpy().astype(np.float32)
                    r1_rq_cpu = r1.body_link_quat_w[:, rk_id1].cpu().numpy().astype(np.float32)
                    sh_pos_cpu = (sh.root_pos_w - origins).cpu().numpy().astype(np.float32)
                    hits_cpu = base.hit_count.sum(dim=-1).cpu().tolist()
                    f0_cpu = court_fell[:, 0].cpu().tolist()
                    f1_cpu = court_fell[:, 1].cpu().tolist()
                    dm_cpu = done_mask.cpu().tolist()

                    for i in range(n_courts):
                        if (not court_armed[i]) or court_done[i]:
                            continue
                        if (step_i % stride == 0) or dm_cpu[i]:
                            if v8_side_cpu[i] == 0:
                                cur_frames[i].append(
                                    (r0_pos_cpu[i], r0_rq_cpu[i], r1_pos_cpu[i], r1_rq_cpu[i], sh_pos_cpu[i], hits_cpu[i], f0_cpu[i], f1_cpu[i])
                                )
                            else:
                                # 180-deg visual canonicalization so Red is always on the left
                                cur_frames[i].append(
                                    (
                                        _rot_z180_pos(r1_pos_cpu[i]),
                                        _rot_z180_quat(r1_rq_cpu[i]),
                                        _rot_z180_pos(r0_pos_cpu[i]),
                                        _rot_z180_quat(r0_rq_cpu[i]),
                                        _rot_z180_pos(sh_pos_cpu[i]),
                                        hits_cpu[i],
                                        f1_cpu[i],
                                        f0_cpu[i],
                                    )
                                )

                court_reset = done_mask.clone()
                if done_mask.any():
                    done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                    for cid_t in done_ids:
                        i = int(cid_t.item())
                        if court_armed[i] and (not court_done[i]):
                            loser_phys = int(base.rally_loser[i].item())
                            if (not bool(tout_mask[i].item())) and loser_phys in (0, 1) and len(cur_frames[i]) >= 2:
                                winner_phys = 1 - loser_phys
                                winner_canon = 0 if winner_phys == v8_side_cpu[i] else 1
                                hits = int(base.hit_count[i].sum().item())
                                reason = _classify_reason_from_env(base, i, winner_phys, hits)
                                v8_s = v8_side_cpu[i]
                                p0_fell = bool(court_fell[i, v8_s].item())
                                p1_fell = bool(court_fell[i, 1 - v8_s].item())
                                foul = bool(base.serve_height_fault[i].item() or base.double_hit_fault[i].item())
                                out = (not foul) and bool(base.out_fault[i].item())
                                net = (not foul) and (not out) and bool(base.net_fault[i].item())
                                onside = bool(
                                    own_side_landing_loss(
                                        base.shuttle_landed[i : i + 1],
                                        base.rally_loser[i : i + 1],
                                        base.last_hitter[i : i + 1],
                                        torch.tensor([foul or out or net], device=dev),
                                    ).item()
                                )
                                p0_lost = winner_canon == 1
                                fr = cur_frames[i]
                                collected.append(
                                    {
                                        "server": cur_server_canon[i],
                                        "winner": winner_canon,
                                        "hits": hits,
                                        "shf": bool(base.serve_height_fault[i].item()),
                                        "dhf": bool(base.double_hit_fault[i].item()),
                                        "p0_fell": p0_fell,
                                        "p1_fell": p1_fell,
                                        "p0_own_net": p0_lost and (not p0_fell) and net,
                                        "p0_own_out": p0_lost and (not p0_fell) and out,
                                        "p0_own_onside": p0_lost and (not p0_fell) and onside,
                                        "p0_own_foul": p0_lost and (not p0_fell) and foul,
                                        "reason": reason,
                                        "r0_pos": np.stack([x[0] for x in fr], axis=0),
                                        "r0_rquat": np.stack([x[1] for x in fr], axis=0),
                                        "r1_pos": np.stack([x[2] for x in fr], axis=0),
                                        "r1_rquat": np.stack([x[3] for x in fr], axis=0),
                                        "sh_pos": np.stack([x[4] for x in fr], axis=0),
                                        "hits_seq": [x[5] for x in fr],
                                        "f0_seq": [x[6] for x in fr],
                                        "f1_seq": [x[7] for x in fr],
                                    }
                                )
                                court_done[i] = True
                        cur_frames[i] = []
                        if step_i >= pre_steps and (not court_armed[i]):
                            court_armed[i] = True

                    base._reset_idx(done_ids)
                    court_fell[done_ids] = False
                    if opp_kind == "v1":
                        for s in (0, 1):
                            m = opp_side[done_ids] == s
                            if m.any():
                                reset_v1_side_pose(base, done_ids[m], s)
                    base.scene.write_data_to_sim()
                    base.sim.forward()
                    for cid_t in done_ids:
                        i = int(cid_t.item())
                        cur_server_canon[i] = 0 if int(base.initial_hitter[i].item()) == v8_side_cpu[i] else 1

            sim_s = round(time.perf_counter() - t_sim0, 1)
            rallies = collected[:n_courts]
            if not rallies:
                raise RuntimeError(f"[V8-Showcase] {sub}: collected 0 rallies in {sim_s}s; aborting.")
            sub_dir = out_root / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = sub_dir / fname

            print(f"[V8-Showcase] {sub}: simulated {len(rallies)} rallies in {sim_s}s; rendering video...", flush=True)
            rstat = _render_match_video(
                rallies, body_names, mp4_path, p0_name, p1_name, args_cli.video_width, args_cli.video_height, fps=25
            )
            hits_list = [r["hits"] for r in rallies]
            own_err_cnt = sum(
                1 for r in rallies if (r["p0_fell"] or r["p0_own_net"] or r["p0_own_out"] or r["p0_own_onside"] or r["p0_own_foul"])
            )
            summary = {
                "match": sub,
                "p0_name": p0_name,
                "p1_name": p1_name,
                "sim_wall_time_s": sim_s,
                "avg_hits_per_rally": round(sum(hits_list) / max(1, len(hits_list)), 2),
                "max_hits_in_rally": max(hits_list) if hits_list else 0,
                "rallies_ge_4_hits": sum(1 for h in hits_list if h >= 4),
                "p0_falls": sum(1 for r in rallies if r["p0_fell"]),
                "p1_falls": sum(1 for r in rallies if r["p1_fell"]),
                "p0_own_err": own_err_cnt,
                "p0_own_net": sum(1 for r in rallies if r["p0_own_net"]),
                "p0_own_out": sum(1 for r in rallies if r["p0_own_out"]),
                "p0_own_onside": sum(1 for r in rallies if r["p0_own_onside"]),
                "total_serve_height_faults": sum(1 for r in rallies if r["shf"]),
                "total_double_hit_faults": sum(1 for r in rallies if r["dhf"]),
                **rstat,
            }
            (sub_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            shutil.copy2(mp4_path, out_root / fname)
            if mirror_dir:
                shutil.copy2(mp4_path, mirror_dir / fname)
            all_summaries[sub] = summary
            (out_root / "all_summaries.json").write_text(
                json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[V8-Showcase] DONE {sub}: score={summary['p0_score']}:{summary['p1_score']} | "
                f"ownErr={summary['p0_own_err']}/{len(rallies)}(net={summary['p0_own_net']},out={summary['p0_own_out']},own={summary['p0_own_onside']},fall={summary['p0_falls']}) | "
                f"avg_hits={summary['avg_hits_per_rally']} max={summary['max_hits_in_rally']} | "
                f"dur={summary['total_video_duration_s']}s (render={summary['render_wall_time_s']}s) -> {out_root / fname}",
                flush=True,
            )

        (out_root / "all_summaries.json").write_text(
            json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[V8-Showcase] ALL 8 VIDEOS COMPLETE!", flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    simulation_app.close()
    os._exit(rc)
