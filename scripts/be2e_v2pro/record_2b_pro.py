"""Fast headless 1ms 3D broadcast showcase & visual-biomechanical auditor for Stage 2B-Pro / 2C-Pro policies.

Runs 8 canonical badminton scenarios at exact 1ms x 20 eval-play physics (zero Vulkan/RTX dependencies):
  1. S1 Legal Serve                2. S2 Forehand Drive            3. S3 Backhand Wide Receive
  4. S4 Tight Low Net Rescue       5. S5 Overhead High Smash       6. S6 Body-Jam Chest Defense
  7. S7 Far Diagonal Chase+Recover 8. S8 OOB Long Let-Go IQ

Outputs:
  - 1280x720 50fps MP4 showcase video (unless --no_video)
  - Per-scenario biomechanical & striking audit JSON (contact/legal/net_clear/land_in/letgo/fall/gait)
  - 8-row x 5-col frame-by-frame visual striking contact sheet PNG (--audit / --contact_sheet)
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
parser.add_argument("--checkpoint", required=True, help="Path to Stage 2B-Pro or 2C-Pro model_*.pt checkpoint.")
parser.add_argument("--stage2a_checkpoint", default=None, help="Frozen Stage 2A-Pro checkpoint (auto-read from ckpt infos if omitted).")
parser.add_argument("--stage2b_base_checkpoint", default=None, help="Optional Stage 2B base checkpoint for Stage 2C.")
parser.add_argument("--output", required=True, help="Output MP4 path.")
parser.add_argument("--tag", default="V2-Pro 2B", help="Short HUD label.")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--audit", action="store_true", help="Write 8-row x 5-col visual striking contact sheet PNG.")
parser.add_argument("--contact_sheet", default=None, help="Optional explicit contact sheet PNG path.")
parser.add_argument("--no_video", action="store_true", help="Skip MP4 encoding (only JSON + contact sheet PNG).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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
from badmintonlab_game.be2e import ball_feeder as BF  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e import rewards as RW  # noqa: E402
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.be2e_v2pro.networks import V2ProStage2BFlatActor  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2b_pro_env import T1V2ProStage2BEnv, make_stage2b_pro_env_cfg  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e_v2.stage2b_cfg import SUBTASK_2B_RECEIVE, SUBTASK_2B_SERVE  # noqa: E402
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
    ("Waist", "Hip_Pitch_Left", 0.068, "leg_l"),
    ("Hip_Pitch_Left", "Shank_Left", 0.058, "leg_l"),
    ("Shank_Left", "Ankle_Cross_Left", 0.046, "dark"),
    ("Ankle_Cross_Left", "left_foot_link", 0.042, "foot_l"),
    ("Waist", "Hip_Pitch_Right", 0.068, "leg_r"),
    ("Hip_Pitch_Right", "Shank_Right", 0.058, "leg_r"),
    ("Shank_Right", "Ankle_Cross_Right", 0.046, "dark"),
    ("Ankle_Cross_Right", "right_foot_link", 0.042, "foot_r"),
)


def _load_font(size: int, bold: bool = False):
    cands = (
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ) if bold else (
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    )
    for fp, idx in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


F_TITLE = _load_font(25, True)
F_BOLD = _load_font(19, True)
F_TEXT = _load_font(18, False)
F_SMALL = _load_font(15, False)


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


class Camera3D:
    def __init__(self, width: int = 1280, height: int = 720, fov_deg: float = 44.0) -> None:
        self.w, self.h = int(width), int(height)
        self.eye = np.array([-6.5, -5.8, 3.6], dtype=np.float32)
        self.R = np.eye(3, dtype=np.float32)
        self.fy = 0.5 * self.h / math.tan(0.5 * math.radians(fov_deg))
        self.fx = self.fy
        self.cx, self.cy = 0.5 * self.w, 0.5 * self.h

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


def _render_court(cam: Camera3D) -> np.ndarray:
    w, h = cam.w, cam.h
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = (20 + 16 * y_grad).astype(np.uint8)
    frame[:, :, 1] = (22 + 18 * y_grad).astype(np.uint8)
    frame[:, :, 2] = (30 + 18 * y_grad).astype(np.uint8)

    def _fill_quad(pts3, bgr):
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

    def _line(p0, p1, bgr, th=2):
        uv, d = cam.project(np.array([p0, p1], dtype=np.float32))
        if np.all(d > 0.2):
            cv2.line(frame, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), bgr, th, cv2.LINE_AA)

    hl, dw, sw, ss = _COURT.half_length, _COURT.doubles_half_width, _COURT.singles_half_width, 1.98
    _fill_quad([(-8.8, -5.2, 0.0), (8.8, -5.2, 0.0), (8.8, 5.2, 0.0), (-8.8, 5.2, 0.0)], (52, 62, 34))
    _fill_quad([(-hl, -dw, 0.0), (hl, -dw, 0.0), (hl, dw, 0.0), (-hl, dw, 0.0)], (78, 128, 50))
    _fill_quad([(-hl, -sw, 0.0), (hl, -sw, 0.0), (hl, sw, 0.0), (-hl, sw, 0.0)], (88, 146, 58))
    white = (242, 246, 248)
    for a, b, th in (
        ((-hl, -dw, 0.002), (hl, -dw, 0.002), 2), ((-hl, dw, 0.002), (hl, dw, 0.002), 2),
        ((-hl, -dw, 0.002), (-hl, dw, 0.002), 3), ((hl, -dw, 0.002), (hl, dw, 0.002), 3),
        ((-hl, -sw, 0.003), (hl, -sw, 0.003), 3), ((-hl, sw, 0.003), (hl, sw, 0.003), 3),
        ((-ss, -dw, 0.002), (-ss, dw, 0.002), 2), ((ss, -dw, 0.002), (ss, dw, 0.002), 2),
        ((-hl, 0.0, 0.002), (-ss, 0.0, 0.002), 2), ((ss, 0.0, 0.002), (hl, 0.0, 0.002), 2),
    ):
        _line(a, b, white, th)
    # 3D Net
    net_top = np.array([[0.0, -dw, _COURT.net_edge_height], [0.0, 0.0, _COURT.net_center_height], [0.0, dw, _COURT.net_edge_height]], dtype=np.float32)
    net_bot = np.array([[0.0, -dw, 0.76], [0.0, 0.0, 0.76], [0.0, dw, 0.76]], dtype=np.float32)
    uv_poly, d_poly = cam.project(np.concatenate((net_top, net_bot[::-1]), axis=0))
    if np.all(d_poly > 0.2):
        ov = frame.copy()
        cv2.fillPoly(ov, [np.round(uv_poly).astype(np.int32)], (215, 222, 228), lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.26, frame, 0.74, 0.0, dst=frame)
        uv_top, _ = cam.project(net_top)
        cv2.polylines(frame, [np.round(uv_top).astype(np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
        for y in (-dw, dw):
            _line((0.0, y, 0.0), (0.0, y, _COURT.net_edge_height + 0.05), (65, 72, 82), 4)
    return frame


def _draw_scene_objects(
    frame: np.ndarray,
    cam: Camera3D,
    body_pos: np.ndarray,
    racket_quat: np.ndarray | None,
    bone_idx: list[tuple[int, int, float, str]],
    special_idx: dict[str, int],
    feet_flags: tuple[bool, bool],
    ball_pos: np.ndarray,
    ball_trail: list[np.ndarray],
    target_opp_xy: np.ndarray,
    is_letgo: bool,
    fell: bool,
) -> None:
    ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    # Target ring on opponent court
    if not is_letgo:
        t_ring = np.stack((target_opp_xy[0] + 0.45 * np.cos(ang), target_opp_xy[1] + 0.45 * np.sin(ang), np.full_like(ang, 0.015)), axis=-1).astype(np.float32)
        uv_t, d_t = cam.project(t_ring)
        if np.all(d_t > 0.2):
            cv2.polylines(frame, [np.round(uv_t).astype(np.int32)], True, (90, 255, 130), 3, cv2.LINE_AA)

    # Robot ground shadow & foot rings (Cyan=L, Orange=R)
    pel = body_pos[special_idx["Waist"]]
    sh = np.stack((pel[0] + 0.26 * np.cos(ang), pel[1] + 0.20 * np.sin(ang), np.full_like(ang, 0.005)), axis=-1).astype(np.float32)
    uv_sh, d_sh = cam.project(sh)
    if np.all(d_sh > 0.2):
        ov = frame.copy()
        cv2.fillPoly(ov, [np.round(uv_sh).astype(np.int32)], (22, 42, 18), lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.42, frame, 0.58, 0.0, dst=frame)
    for fn, ic, rc in zip(("left_foot_link", "right_foot_link"), feet_flags, ((255, 230, 70), (65, 180, 255))):
        if ic and fn in special_idx:
            fp = body_pos[special_idx[fn]]
            rg = np.stack((fp[0] + 0.10 * np.cos(ang), fp[1] + 0.10 * np.sin(ang), np.full_like(ang, 0.008)), axis=-1).astype(np.float32)
            uv_f, d_f = cam.project(rg)
            if np.all(d_f > 0.2):
                cv2.polylines(frame, [np.round(uv_f).astype(np.int32)], True, rc, 3, cv2.LINE_AA)

    # Robot 3D bones + head + racket
    uv_all, d_all = cam.project(body_pos)
    prims: list[tuple[float, str, tuple]] = []
    cols = {
        "jersey": ((232, 134, 46), (255, 195, 108)),
        "leg_l": ((255, 200, 48), (255, 240, 145)),
        "foot_l": ((210, 145, 25), (255, 240, 145)),
        "leg_r": ((52, 150, 255), (145, 212, 255)),
        "foot_r": ((30, 108, 225), (145, 212, 255)),
        "dark": ((54, 58, 68), (96, 102, 114)),
    }
    for ia, ib, rad, grp in bone_idx:
        depth = 0.5 * (float(d_all[ia]) + float(d_all[ib]))
        if depth <= 0.2:
            continue
        col, hi = cols.get(grp, cols["dark"])
        prims.append((depth, "bone", (tuple(np.round(uv_all[ia]).astype(int)), tuple(np.round(uv_all[ib]).astype(int)), max(2, 2 * cam.px_radius(rad, depth)), col, hi)))
    ih = special_idx["H2"]
    if float(d_all[ih]) > 0.2:
        prims.append((float(d_all[ih]) - 0.05, "sphere", (tuple(np.round(uv_all[ih]).astype(int)), cam.px_radius(0.095, float(d_all[ih])), (216, 226, 238), (232, 134, 46))))
    if "racket_sweet_spot" in special_idx and racket_quat is not None:
        p_hand = body_pos[special_idx["right_hand_link"]]
        p_sw = body_pos[special_idx["racket_sweet_spot"]]
        sv = p_sw - p_hand
        sl = float(np.linalg.norm(sv))
        rr = _quat_to_rotmat(racket_quat)
        u_long = sv / sl if sl > 1e-4 else rr[:, 2]
        u_wide = np.cross(rr[:, 0], u_long)
        wn = float(np.linalg.norm(u_wide))
        u_wide = rr[:, 1] if wn < 1e-4 else u_wide / wn
        uv_s, d_s = cam.project(np.stack((p_hand, p_sw - 0.14 * u_long), axis=0))
        if np.all(d_s > 0.2):
            prims.append((float(d_s.mean()), "shaft", (tuple(np.round(uv_s[0]).astype(int)), tuple(np.round(uv_s[1]).astype(int)))))
        h3 = p_sw[None, :] + 0.13 * np.cos(ang)[:, None] * u_long[None, :] + 0.10 * np.sin(ang)[:, None] * u_wide[None, :]
        uv_h, d_h = cam.project(h3.astype(np.float32))
        if np.all(d_h > 0.2):
            prims.append((float(d_h.mean()), "hoop", (np.round(uv_h).astype(np.int32), (255, 220, 120))))

    prims.sort(key=lambda x: x[0], reverse=True)
    for _, kind, pl in prims:
        if kind == "bone":
            p0, p1, th, col, hi = pl
            cv2.line(frame, p0, p1, (18, 22, 28), th + 2, cv2.LINE_AA)
            cv2.line(frame, p0, p1, col, th, cv2.LINE_AA)
            if th >= 6:
                cv2.line(frame, p0, p1, hi, max(2, th // 3), cv2.LINE_AA)
        elif kind == "sphere":
            ctr, r_px, col, rc = pl
            cv2.circle(frame, ctr, r_px + 1, (20, 24, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, ctr, r_px, col, -1, cv2.LINE_AA)
            cv2.circle(frame, ctr, r_px, rc, 2, cv2.LINE_AA)
        elif kind == "shaft":
            cv2.line(frame, pl[0], pl[1], (230, 236, 244), 3, cv2.LINE_AA)
        elif kind == "hoop":
            cv2.polylines(frame, [pl[0]], True, (250, 252, 255), 3, cv2.LINE_AA)
            cv2.polylines(frame, [pl[0]], True, pl[1], 1, cv2.LINE_AA)

    # 3D Shuttlecock trail + shadow + bright neon yellow shuttlecock!
    if len(ball_trail) >= 2:
        pts3 = np.array(ball_trail, dtype=np.float32)
        uv_tr, d_tr = cam.project(pts3)
        pts2 = np.round(uv_tr).astype(np.int32)
        for k in range(1, len(pts2)):
            if d_tr[k - 1] > 0.2 and d_tr[k] > 0.2:
                a = k / float(len(pts2))
                c = (int(60 * (1 - a)), int(215 + 40 * a), int(255))
                cv2.line(frame, tuple(pts2[k - 1]), tuple(pts2[k]), c, max(2, int(round(1.5 + 3.0 * a))), cv2.LINE_AA)
    if ball_pos[2] > -0.2:
        b_sh = np.array([[ball_pos[0], ball_pos[1], 0.01]], dtype=np.float32)
        uv_bs, d_bs = cam.project(b_sh)
        if d_bs[0] > 0.2:
            cv2.circle(frame, tuple(np.round(uv_bs[0]).astype(int)), 5, (30, 48, 25), -1, cv2.LINE_AA)
        uv_b, d_b = cam.project(ball_pos[None, :].astype(np.float32))
        if d_b[0] > 0.2:
            bc = tuple(np.round(uv_b[0]).astype(int))
            rb = max(6, cam.px_radius(0.065, float(d_b[0])))
            cv2.circle(frame, bc, rb + 2, (20, 25, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, bc, rb, (55, 250, 255) if not is_letgo else (90, 120, 255), -1, cv2.LINE_AA)
    if fell and float(d_all[ih]) > 0.2:
        bc = tuple(np.round(uv_all[ih]).astype(int))
        cv2.putText(frame, "FALL!", (bc[0] - 28, bc[1] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 120, 255), 2, cv2.LINE_AA)


def _stamp_tile(img_bgr: np.ndarray, top_l: str, bot_l: str, alert_col: tuple[int, int, int] | None = None) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    hdr_h = 42
    tile = np.zeros((h + hdr_h, w, 3), dtype=np.uint8)
    tile[:hdr_h, :] = (20, 24, 34) if alert_col is None else (24, 22, 48)
    tile[hdr_h:, :] = img_bgr
    c1 = (245, 248, 255) if alert_col is None else alert_col
    cv2.putText(tile, top_l, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c1, 1, cv2.LINE_AA)
    cv2.putText(tile, bot_l, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 215, 235), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (w - 1, h + hdr_h - 1), (90, 102, 122) if alert_col is None else alert_col, 2)
    return tile


def _compose_sheet(rows: list[tuple[str, list[np.ndarray]]], title: str, sub: str, out_path: Path) -> None:
    valid = [(lbl, tiles) for lbl, tiles in rows if tiles]
    if not valid:
        return
    th, tw = valid[0][1][0].shape[:2]
    mc = max(len(t) for _, t in valid)
    pad, bh, rh = 8, 60, 28
    canvas = np.full((bh + len(valid) * (rh + th + pad) + pad, pad + mc * (tw + pad), 3), (14, 17, 24), dtype=np.uint8)
    cv2.putText(canvas, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, sub, (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (165, 210, 255), 1, cv2.LINE_AA)
    y = bh
    for lbl, tiles in valid:
        cv2.rectangle(canvas, (pad, y), (canvas.shape[1] - pad, y + rh - 4), (26, 33, 48), -1)
        cv2.putText(canvas, lbl, (pad + 10, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 255), 1, cv2.LINE_AA)
        y += rh
        for ci, tile in enumerate(tiles):
            x = pad + ci * (tw + pad)
            if tile.shape[:2] != (th, tw):
                tile = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
            canvas[y : y + th, x : x + tw] = tile
        y += th + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _draw_hud(frame_bgr: np.ndarray, lines: list[tuple[str, object, tuple[int, int, int]]]) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    bw = min(920, img.size[0] - 32)
    bh = sum(getattr(f, "size", 18) + 9 for _, f, _ in lines) + 16
    draw.rounded_rectangle((16, 14, 16 + bw, 14 + bh), 12, fill=(10, 14, 24, 195), outline=(255, 255, 255, 70), width=1)
    cy = 22
    for txt, font, col in lines:
        draw.text((28, cy), txt, font=font, fill=(*col, 255))
        cy += getattr(font, "size", 18) + 9
    return cv2.cvtColor(np.array(Image.alpha_composite(img, layer).convert("RGB")), cv2.COLOR_RGB2BGR)


def _load_2b_ckpt(path: str, device: str) -> tuple[V2ProStage2BFlatActor, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    out_dim = int(actor_sd["core.trunk.9.weight"].shape[0])
    actor = V2ProStage2BFlatActor(action_dim=out_dim)
    actor.load_state_dict(actor_sd, strict=True)
    infos = ckpt.get("infos") if isinstance(ckpt.get("infos"), dict) else {}
    return actor.to(device).eval(), infos


def _reset_2b(env_u: T1V2ProStage2BEnv, xy: tuple[float, float], yaw: float, subtask: int) -> None:
    dev = env_u.device
    ids = torch.zeros(1, dtype=torch.long, device=dev)
    env_u.subtask.fill_(subtask)
    root = env_u.robot.data.default_root_state.clone()
    root[:, 0] = env_u.scene.env_origins[:, 0] + xy[0]
    root[:, 1] = env_u.scene.env_origins[:, 1] + xy[1]
    root[:, 2] = env_u.scene.env_origins[:, 2] + READY_ROOT_Z
    root[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(1, device=dev), torch.full((1,), READY_PITCH_RAD, device=dev), torch.full((1,), yaw, device=dev)
    )
    root[:, 7:] = 0.0
    env_u.robot.write_root_state_to_sim(root, ids)
    q0 = env_u.contract.q_ready.unsqueeze(0).clone()
    env_u.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, ids)
    env_u.q_target.copy_(env_u.contract.q_anchor.unsqueeze(0))
    env_u.robot.set_joint_position_target(env_u.q_target, env_ids=ids)
    env_u.scene.write_data_to_sim()
    env_u.sim.forward()

    env_u.clock.zero_()
    env_u.episode_length_buf.zero_()
    env_u.a_2b.zero_()
    env_u.prev_a_2b.zero_()
    env_u.delta_a_2b.zero_()
    env_u.prev_delta_a_2b.zero_()
    env_u.delta_a_leg.zero_()
    env_u.prev_delta_a_leg.zero_()
    env_u.a_leg.zero_()
    env_u.fallen.zero_()
    env_u.home_xy[:, 0] = -3.4
    env_u.home_xy[:, 1] = 0.0
    env_u.leg_history.reset(ids, q0[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
    env_u.upper_history.reset(ids, q0[:, env_u.upper_idx] - env_u.contract.q_ready[env_u.upper_idx])
    env_u._last_obs_cache = None


@torch.no_grad()
def _step_2b(env_u: T1V2ProStage2BEnv, actor: torch.nn.Module) -> bool:
    obs = env_u._get_observations()
    act = actor(obs["policy"])
    env_u._pre_physics_step(act)
    for k in range(env_u.cfg.decimation):
        env_u._record_substep(k)
        env_u._apply_shuttle_forces()
        env_u._sim_step_counter += 1
        env_u._apply_action()
        env_u.scene.write_data_to_sim()
        env_u.sim.step(render=False)
        env_u.scene.update(dt=env_u.physics_dt)
    env_u._record_substep(env_u.cfg.decimation)
    env_u._locate_fall_substep()
    env_u._latch_ball_events()
    env_u.clock += env_u.step_dt
    env_u.episode_length_buf += 1
    fallen, _ = env_u._get_dones()

    release = env_u.serve_pending & (env_u.clock >= env_u.serve_release_t - 1e-6)
    if release.any():
        r_ids = release.nonzero(as_tuple=False).squeeze(-1)
        env_u._launch_shuttle(r_ids, env_u._serve_release_local.unsqueeze(0), torch.zeros((1, 3), device=env_u.device))
        env_u.serve_pending[r_ids] = False
        env_u.serve_release_t[r_ids] = math.inf

    env_u._refresh_ball_predictions()
    env_u.latched |= (
        env_u.ball_active
        & (~env_u.has_contact)
        & (~env_u.has_landed)
        & (~env_u.i_non_strike)
        & (env_u.intercept_t_imp <= env_u.cfg.task.latch_time_s)
    )
    done_hit = (env_u.has_contact | env_u.has_landed | env_u.missed) & (~env_u.i_non_strike)
    if done_hit.any():
        env_u.i_non_strike |= done_hit
        env_u.latched[done_hit] = False

    pelvis_xy = env_u._pelvis_pos_local()[:, :2]
    pelvis_yaw = env_u._pelvis_yaw()
    speed = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
    pos_err = (env_u.home_xy - pelvis_xy).norm(dim=-1)
    yaw_err = wrap_to_pi(0.0 - pelvis_yaw).abs()
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), pos_err, yaw_err, speed=speed))
    env_u._last_obs_cache = env_u._compute_obs_idx(None)
    q_up_rel = env_u.robot.data.joint_pos[:, env_u.upper_idx] - env_u.contract.q_ready[env_u.upper_idx]
    env_u.upper_history.push(q_up_rel, env_u.a_2b)
    return bool(fallen[0].item())


def main() -> None:
    t0 = time.perf_counter()
    probe_actor, infos = _load_2b_ckpt(args_cli.checkpoint, "cpu")
    del probe_actor
    s2a_ckpt = args_cli.stage2a_checkpoint or str(infos.get("stage2a_checkpoint", ""))
    if not s2a_ckpt:
        raise ValueError("Must pass --stage2a_checkpoint or have stage2a_checkpoint saved in ckpt infos.")
    s2b_base = args_cli.stage2b_base_checkpoint or str(infos.get("stage2b_base_checkpoint", ""))
    cfg = make_stage2b_pro_env_cfg(
        stage2a_checkpoint=os.path.abspath(s2a_ckpt),
        num_envs=1,
        reward_mode="minimal",
        stage2b_base_checkpoint=os.path.abspath(s2b_base) if s2b_base else "",
        upper_residual_scale=float(infos.get("upper_residual_scale", 0.0)),
        offset_residual_scale=float(infos.get("offset_residual_scale", 0.0)),
        leg_residual_scale=float(infos.get("leg_residual_scale", 0.0)),
        feeder_cruise_speed=float(infos.get("feeder_cruise_speed", infos.get("v_reach", 1.75))),
        feeder_react_s=float(infos.get("feeder_react_s", 0.32)),
    )
    cfg.episode_length_s = 60.0
    cfg.seed = args_cli.seed
    if args_cli.device is not None:
        cfg.sim.device = args_cli.device

    env_u = T1V2ProStage2BEnv(cfg=cfg)
    env_u.reset()
    dev = env_u.device
    actor, _ = _load_2b_ckpt(args_cli.checkpoint, dev)

    name_to_idx = {n: i for i, n in enumerate(env_u.robot.body_names)}
    bone_idx = [(name_to_idx[a], name_to_idx[b], r, g) for a, b, r, g in _SKELETON_BONES if a in name_to_idx and b in name_to_idx]
    special_idx = {k: name_to_idx[k] for k in ("Waist", "H2", "right_hand_link", "racket_link", "racket_sweet_spot", "left_foot_link", "right_foot_link") if k in name_to_idx}

    out_path = Path(args_cli.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_path = Path(args_cli.contact_sheet).resolve() if args_cli.contact_sheet else (out_path.with_name(f"{out_path.stem}_sheet.png") if args_cli.audit else None)

    proc = None
    if not args_cli.no_video:
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{args_cli.width}x{args_cli.height}", "-r", str(args_cli.fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None

    cam = Camera3D(args_cli.width, args_cli.height)
    scenarios = [
        {"id": "s1_serve", "short": "S1 Serve", "title": "1/8 合法下压发球", "kind": "serve", "start_xy": (-2.45, -0.35), "target_xy": (3.8, 0.7), "arc": 0.20, "steps": 130},
        {"id": "s2_fh_drive", "short": "S2 FH Drive", "title": "2/8 正手中场平抽对攻", "kind": "recv", "start_xy": (-3.4, 0.0), "launch": (3.6, 0.6, 1.45), "hit": (-2.7, -0.85, 1.05), "flight_s": 0.85, "target_xy": (4.8, -1.2), "arc": -0.35, "req_face": 1, "letgo": False, "steps": 135},
        {"id": "s3_bh_wide", "short": "S3 BH Wide", "title": "3/8 反手大角度拉吊", "kind": "recv", "start_xy": (-3.4, 0.0), "launch": (3.8, -0.5, 1.70), "hit": (-3.2, 1.55, 0.98), "flight_s": 1.08, "target_xy": (4.8, 1.3), "arc": 0.15, "req_face": -1, "letgo": False, "steps": 145},
        {"id": "s4_tight_net", "short": "S4 Tight Net", "title": "4/8 贴网低球深弓步救球", "kind": "recv", "start_xy": (-2.6, 0.0), "launch": (1.8, 0.4, 1.40), "hit": (-1.35, -0.45, 0.48), "flight_s": 1.10, "target_xy": (3.4, 0.6), "arc": 0.55, "req_face": 0, "letgo": False, "steps": 145},
        {"id": "s5_smash", "short": "S5 High Smash", "title": "5/8 头顶高点暴力杀球", "kind": "recv", "start_xy": (-3.5, 0.1), "launch": (4.2, 0.4, 1.55), "hit": (-3.7, -0.35, 1.65), "flight_s": 1.20, "target_xy": (4.2, -1.3), "arc": -0.80, "req_face": 1, "letgo": False, "steps": 150},
        {"id": "s6_body_jam", "short": "S6 Body-Jam", "title": "6/8 追身贴胸快球闪避防守", "kind": "recv", "start_xy": (-3.4, 0.0), "launch": (3.4, 0.1, 1.48), "hit": (-3.35, -0.05, 1.15), "flight_s": 0.72, "target_xy": (4.5, 0.9), "arc": 0.10, "req_face": 0, "letgo": False, "steps": 125},
        {"id": "s7_far_chase", "short": "S7 Far 3.4m Chase", "title": "7/8 3.4m 大对角冲刺救球+回中", "kind": "recv", "start_xy": (-2.3, -1.0), "launch": (4.6, -1.0, 1.80), "hit": (-5.0, 1.15, 0.95), "flight_s": 1.65, "target_xy": (4.8, -1.1), "arc": 0.45, "req_face": -1, "letgo": False, "steps": 170},
        {"id": "s8_oob_letgo", "short": "S8 OOB Let-Go", "title": "8/8 底线出界球克制放球不碰", "kind": "recv", "start_xy": (-3.4, 0.0), "launch": (4.5, 0.0, 1.80), "hit": (-7.40, 0.35, 0.05), "flight_s": 1.25, "target_xy": (3.5, 0.0), "arc": 0.0, "req_face": 0, "letgo": True, "steps": 125},
    ]

    summary: list[dict] = []
    sheet_rows: list[tuple[str, list[np.ndarray]]] = []
    frames_written = 0
    origin = env_u.scene.env_origins[0].cpu().numpy()

    try:
        for sc in scenarios:
            kind = sc["kind"]
            is_letgo = bool(sc.get("letgo", False))
            ids = torch.zeros(1, dtype=torch.long, device=dev)
            _reset_2b(env_u, sc["start_xy"], 0.0, SUBTASK_2B_SERVE if kind == "serve" else SUBTASK_2B_RECEIVE)
            env_u._clear_shot(ids)
            if kind == "serve":
                env_u.is_serve_shot.fill_(True)
                env_u.serve_pending.fill_(True)
                env_u.serve_release_t.fill_(0.22)
                env_u.i_non_strike.fill_(False)
                env_u.target_landing_court.copy_(torch.tensor([sc["target_xy"]], device=dev, dtype=torch.float32))
                env_u.shot_arc.fill_(float(sc["arc"]))
                env_u.required_face.fill_(0)
                env_u._refresh_ball_predictions()
                exp_hit_step = 34
            else:
                start_t = torch.tensor([sc["launch"]], device=dev, dtype=torch.float32)
                hit_t = torch.tensor([sc["hit"]], device=dev, dtype=torch.float32)
                tf = torch.tensor([float(sc["flight_s"])], device=dev, dtype=torch.float32)
                vel, _ = BF.solve_launch(start_t, hit_t, tf, iters=6)
                env_u._launch_shuttle(ids, start_t, vel)
                env_u.target_landing_court.copy_(torch.tensor([sc["target_xy"]], device=dev, dtype=torch.float32))
                env_u.shot_arc.fill_(float(sc["arc"]))
                env_u.required_face.fill_(int(sc["req_face"]))
                env_u._is_letgo_shot.fill_(is_letgo)
                env_u.i_non_strike.fill_(is_letgo)
                v_in = (hit_t - start_t) / max(float(sc["flight_s"]), 0.25)
                v_in[:, 2] = (v_in[:, 2] - 3.5).clamp(-12.0, -0.5)
                env_u._plan_target_normal(ids, hit_t, v_in, RW.arc_net_height(env_u.shot_arc, tempo=True))
                env_u._refresh_ball_predictions()
                exp_hit_step = int(round(float(sc["flight_s"]) / DT))

            fell = False
            contact_step: int | None = None
            pred_info: dict | None = None
            ball_trail: list[np.ndarray] = []
            saved_frames: dict[str, tuple[np.ndarray, str, str, tuple[int, int, int] | None]] = {}
            min_rb_d = 99.0
            in_phase_air = 0
            move_cnt = 0
            min_home_after = 9.9
            tgt_opp_np = np.array(sc["target_xy"], dtype=np.float32)

            for step in range(sc["steps"]):
                fell_now = _step_2b(env_u, actor)
                fell = fell or fell_now
                data = env_u.robot.data
                body_pos = data.body_link_pos_w[0].cpu().numpy() - origin[None, :]
                pel = body_pos[env_u.waist_id]
                ball_pos = env_u.shuttle.data.root_pos_w[0].cpu().numpy() - origin
                ball_vel = env_u.shuttle.data.root_lin_vel_w[0].cpu().numpy()
                if env_u.ball_active[0].item() or env_u.has_contact[0].item():
                    ball_trail.append(ball_pos.copy())
                    if len(ball_trail) > 45:
                        ball_trail.pop(0)
                if "racket_sweet_spot" in special_idx:
                    rb_d = float(np.linalg.norm(body_pos[special_idx["racket_sweet_spot"]] - ball_pos))
                    min_rb_d = min(min_rb_d, rb_d)
                fc = env_u.feet_contact.data.net_forces_w[0, env_u.feet_sensor_order, 2].cpu().numpy()
                feet_flags = (bool(fc[0] > 8.0), bool(fc[1] > 8.0))
                spd = float(np.linalg.norm(data.body_com_lin_vel_w[0, env_u.waist_id, :2].cpu().numpy()))
                if spd > 0.55:
                    move_cnt += 1
                    l_xy = body_pos[special_idx["left_foot_link"], :2]
                    r_xy = body_pos[special_idx["right_foot_link"], :2]
                    pyaw = float(env_u._pelvis_yaw()[0].item())
                    dlr = abs(float(np.dot(l_xy - r_xy, np.array([math.cos(pyaw), math.sin(pyaw)]))))
                    if (not feet_flags[0]) and (not feet_flags[1]) and dlr < 0.14:
                        in_phase_air += 1

                if contact_step is None and bool(env_u.has_contact[0].item()):
                    contact_step = step
                if contact_step is not None and pred_info is None and step == contact_step + 2:
                    bp_t = torch.tensor(ball_pos[None, :], device=dev, dtype=torch.float32)
                    bv_t = torch.tensor(ball_vel[None, :], device=dev, dtype=torch.float32)
                    pv = BS.preview_ball_trajectory_fast(bp_t, bv_t)
                    lp = pv["land_p"][0, :2].cpu().numpy()
                    pred_info = {
                        "net_clear": bool(pv["net_clear"][0].item()),
                        "land_in_opp": bool(pv["land_in_opp"][0].item()),
                        "land_err_m": round(float(np.linalg.norm(lp - tgt_opp_np)), 2),
                        "land_xy": [round(float(lp[0]), 2), round(float(lp[1]), 2)],
                        "t_land_s": round(float(pv["t_land"][0].item()), 2),
                    }
                if contact_step is not None and step > contact_step + 10:
                    min_home_after = min(min_home_after, float(np.linalg.norm(pel[:2] - np.array([-3.4, 0.0]))))

                # Determine which 5 audit keyframes to capture
                cap_key = None
                if step == max(6, exp_hit_step // 2):
                    cap_key = "1_approach"
                elif step == max(10, exp_hit_step - 6):
                    cap_key = "2_windup"
                elif (contact_step is not None and step == contact_step) or (contact_step is None and step == exp_hit_step):
                    cap_key = "3_contact"
                elif (contact_step is not None and step == contact_step + 9) or (contact_step is None and step == exp_hit_step + 10):
                    cap_key = "4_post"
                elif step == sc["steps"] - 8 or fell_now:
                    cap_key = "5_recover"

                need_render = (proc is not None) or (sheet_path is not None and cap_key is not None and cap_key not in saved_frames)
                if need_render:
                    # Wide court broadcast camera framing robot + net + opponent court!
                    focus = np.array([-0.8, 0.0, 0.85], dtype=np.float32)
                    eye = np.array([-6.6, -5.9, 3.65], dtype=np.float32)
                    cam.look_at(eye, focus)
                    fr = _render_court(cam)
                    rk_q = data.body_link_quat_w[0, special_idx["racket_link"]].cpu().numpy() if "racket_link" in special_idx else None
                    _draw_scene_objects(fr, cam, body_pos, rk_q, bone_idx, special_idx, feet_flags, ball_pos, ball_trail, tgt_opp_np, is_letgo, fell_now)
                    if sheet_path is not None and cap_key is not None and cap_key not in saved_frames:
                        thumb = cv2.resize(fr, (360, 202), interpolation=cv2.INTER_AREA)
                        st_lbl = "HIT!" if (contact_step is not None and step >= contact_step) else ("LETGO" if is_letgo else "CHASE")
                        al = (70, 90, 255) if fell_now else ((95, 255, 130) if cap_key == "3_contact" and contact_step is not None else None)
                        saved_frames[cap_key] = (
                            thumb,
                            f"{cap_key[2:]} t={step*DT:.2f}s [{st_lbl}]",
                            f"ball=({ball_pos[0]:+.1f},{ball_pos[1]:+.1f},z={ball_pos[2]:.2f}) z_r={pel[2]:.2f}",
                            al,
                        )
                    if proc is not None:
                        p_str = (
                            f"过网={'是' if pred_info['net_clear'] else '否'} 落界内={'是' if pred_info['land_in_opp'] else '否'} 落点误差={pred_info['land_err_m']:.2f}m"
                            if pred_info is not None
                            else ("放球判断中..." if is_letgo else f"追球/挥拍中 · 球高 {ball_pos[2]:.2f}m · 拍球最近 {min_rb_d:.2f}m")
                        )
                        fr_hud = _draw_hud(
                            fr,
                            [
                                (sc["title"], F_TITLE, (255, 255, 255)),
                                (p_str, F_BOLD, (120, 255, 155) if (pred_info and pred_info["land_in_opp"]) else (255, 220, 115)),
                                (f"{args_cli.tag}  ·  1ms×20精确物理  ·  左腿青/右腿橙  ·  绿圈=目标落点", F_SMALL, (185, 198, 212)),
                            ],
                        )
                        proc.stdin.write(fr_hud.tobytes())
                        frames_written += 1
                if fell_now:
                    break

            hit_ok = contact_step is not None
            fault = bool(env_u.fault[0].item())
            sweet = bool(env_u.sweet_hit[0].item())
            letgo_clean = is_letgo and (not hit_ok) and (not fell)
            khop_pct = 100.0 * in_phase_air / max(move_cnt, 1)
            flags = []
            if fell:
                flags.append("FAIL_FALL")
            if khop_pct > 10.0:
                flags.append("FAIL_KANGAROO_HOP")
            if is_letgo:
                if hit_ok:
                    flags.append("FAIL_LETGO_TOUCH")
            else:
                if not hit_ok:
                    flags.append("FAIL_MISS")
                elif fault:
                    flags.append("FAIL_FAULT")
                elif pred_info is None or (not pred_info["net_clear"]) or (not pred_info["land_in_opp"]):
                    flags.append("FAIL_OUT_OR_NET")

            row = {
                "id": sc["id"],
                "scenario": sc["title"],
                "is_letgo": is_letgo,
                "fell": fell,
                "contact": hit_ok,
                "fault": fault,
                "sweet": sweet,
                "contact_z_m": round(float(env_u.contact_z_w[0].item()), 2) if hit_ok else None,
                "min_rb_dist_m": round(min_rb_d, 3),
                "net_clear": pred_info["net_clear"] if pred_info else False,
                "land_in_opp": pred_info["land_in_opp"] if pred_info else False,
                "land_err_m": pred_info["land_err_m"] if pred_info else None,
                "letgo_clean": letgo_clean if is_letgo else None,
                "min_home_after_m": round(min_home_after, 2) if min_home_after < 9.0 else None,
                "chassis_in_phase_air_pct": round(khop_pct, 1),
                "verdict": "PASS" if not flags else "FAIL",
                "flags": flags,
            }
            summary.append(row)
            print(f"[record_2b_pro] {row}", flush=True)

            if sheet_path is not None:
                ordered_tiles = [
                    _stamp_tile(*saved_frames[k])
                    for k in ("1_approach", "2_windup", "3_contact", "4_post", "5_recover")
                    if k in saved_frames
                ]
                hdr = (
                    f"{sc['short']} | hit={hit_ok} in={row['land_in_opp']} err={row['land_err_m']}m "
                    f"z={row['contact_z_m']} | letgo={row['letgo_clean']} | khop={khop_pct:.0f}% | {'PASS' if not flags else ','.join(flags)}"
                )
                sheet_rows.append((hdr, ordered_tiles))

        if proc is not None:
            proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_out[-400:]}")

        n_pass = sum(1 for r in summary if r["verdict"] == "PASS")
        all_flags = [f"{r['id']}:{fl}" for r in summary for fl in r["flags"]]
        if sheet_path is not None:
            _compose_sheet(
                sheet_rows,
                f"Stage 2B/2C 8-Scenario Striking Visual Audit - {args_cli.tag}",
                f"Passed: {n_pass}/{len(summary)} | Left=CYAN, Right=ORANGE | Flags: {', '.join(all_flags) if all_flags else 'NONE'}",
                sheet_path,
            )
            print(f"[record_2b_pro] CONTACT_SHEET: {sheet_path}", flush=True)

        json_path = out_path.with_suffix(".json")
        json_path.write_text(
            json.dumps(
                {
                    "checkpoint": os.path.abspath(args_cli.checkpoint),
                    "passed": n_pass,
                    "total": len(summary),
                    "all_flags": all_flags,
                    "contact_sheet": str(sheet_path) if sheet_path else None,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "scenarios": summary,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[record_2b_pro] DONE [{n_pass}/{len(summary)} PASS]: flags={all_flags} in {time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        env_u.close()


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
    os._exit(rc)
