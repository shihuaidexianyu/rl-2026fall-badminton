"""Comprehensive 12-Scenario 1ms Clinical Stress Showcase for Stage 2A-Pro Lower-Body Chassis.

Tests every locomotion, disturbance, command-change, and static<->dynamic homeostasis capability at exact 1ms x 20:
  S01. Static Ready Homeostasis + 4-Direction External Physical Push Impulses (+-0.65 m/s)
  S02. Multi-Position Corner Ready Stance + Explosive Upper-Body Swing Disturbance (front/back corners + yaw)
  S03. Mid-Sprint Dual Disturbance (High-speed sprint + live explosive swing + mid-run lateral/back push!)
  S04. Pure Forward 0-deg Sprint 3.4m + Emergency Brake -> Static Ready Lock
  S05. Bilateral Pure Lateral Chasse (90-deg Left <-> 270-deg Right symmetry check)
  S06. High-Speed Backward Side-Shuffle Retreat 3.2m + Emergency Brake (anti-fall core)
  S07. Four-Corner Diagonal Footwork Chain (45 -> 225 -> 315 -> 135 deg)
  S08. Double Sudden Mid-Sprint Command Reversals (Forward -> 180-deg Back -> 90-deg Lateral)
  S09. Continuous Smooth Moving Target + Rotating Yaw Real-Time Tracking
  S10. High-Frequency Badminton Micro-Steps (0.35-0.55m quick adjustments + +-60 deg hip turns)
  S11. Multi-Height & Wide-Yaw Lunge Homeostasis (0.52m low -> 0.72m tall -> 0.56m @ +80 deg -> 0.655m ready)
  S12. Static Ready <-> Dynamic Sprint Homeostasis Rapid Alternation Cycle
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

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", "source", "badmintonlab_game"))
for _p in (_REPO_SRC, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Stage 2A-Pro model_*.pt checkpoint.")
parser.add_argument("--output", required=True, help="Output 1280x720 50fps MP4 path.")
parser.add_argument("--tag", default="V2-Pro 2A v5_turbo iter 449", help="Short HUD label.")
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
from badmintonlab_game.be2e_v2.ready_anchor import READY_PITCH_RAD, READY_ROOT_Z  # noqa: E402
from badmintonlab_game.be2e_v2.upper_disturbance import MODE_EXPLOSIVE_SWING, MODE_READY  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2a_pro_env import T1V2ProStage2AEnv, make_stage2a_pro_env_cfg  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi, yaw_from_quat  # noqa: E402

# Reuse crisp 3D broadcast renderer, camera, minimap, HUD, and contact sheet builder from record_2a_pro.py
# (avoid executing record_2a_pro's top-level AppLauncher by loading helper functions safely)
import importlib.util  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from badmintonlab_game.assets.court import BadmintonCourtCfg  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM, compute_ready_gate  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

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
    ("Waist", "Hip_Pitch_Left", 0.068, "left_leg"),
    ("Hip_Pitch_Left", "Shank_Left", 0.056, "left_leg"),
    ("Shank_Left", "Ankle_Cross_Left", 0.046, "left_leg"),
    ("Ankle_Cross_Left", "left_foot_link", 0.044, "left_leg"),
    ("Waist", "Hip_Pitch_Right", 0.068, "right_leg"),
    ("Hip_Pitch_Right", "Shank_Right", 0.056, "right_leg"),
    ("Shank_Right", "Ankle_Cross_Right", 0.046, "right_leg"),
    ("Ankle_Cross_Right", "right_foot_link", 0.044, "right_leg"),
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = _load_font(25, bold=True)
F_BOLD = _load_font(18, bold=True)
F_TEXT = _load_font(15, bold=False)
F_SMALL = _load_font(13, bold=False)


class FollowCamera3D:
    def __init__(self, width: int, height: int, fov_deg: float = 46.0) -> None:
        self.w = width
        self.h = height
        self.f = 0.5 * height / math.tan(math.radians(fov_deg * 0.5))
        self.cx = width * 0.5
        self.cy = height * 0.5
        self.eye = np.array([-6.0, -5.0, 3.0], dtype=np.float32)
        self.R = np.eye(3, dtype=np.float32)

    def look_at(self, eye: np.ndarray, target: np.ndarray) -> None:
        self.eye = np.asarray(eye, dtype=np.float32)
        fwd = np.asarray(target, dtype=np.float32) - self.eye
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(fwd, up)
        right = right / max(float(np.linalg.norm(right)), 1e-6)
        cam_up = np.cross(right, fwd)
        self.R = np.stack((right, -cam_up, fwd), axis=0)

    def project(self, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts_w, dtype=np.float32)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        rel = pts - self.eye[None, :]
        cam = rel @ self.R.T
        z = cam[:, 2]
        safe_z = np.where(z > 0.08, z, 0.08)
        u = self.cx + self.f * (cam[:, 0] / safe_z)
        v = self.cy + self.f * (cam[:, 1] / safe_z)
        uv = np.stack((u, v), axis=-1)
        return (uv[0], float(z[0])) if single else (uv, z)

    def project_poly(self, pts_w: np.ndarray) -> np.ndarray | None:
        uv, z = self.project(pts_w)
        if np.any(z <= 0.12):
            return None
        return np.round(uv).astype(np.int32)

    def px_radius(self, radius_m: float, depth_m: float) -> int:
        return max(2, int(round(self.f * radius_m / max(depth_m, 0.15))))


def _render_court(cam: FollowCamera3D) -> np.ndarray:
    w, h = cam.w, cam.h
    img = np.zeros((h, w, 3), dtype=np.uint8)
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    img[:, :, 0] = (34 + 14 * (1.0 - y_grad)).astype(np.uint8)
    img[:, :, 1] = (28 + 10 * (1.0 - y_grad)).astype(np.uint8)
    img[:, :, 2] = (24 + 8 * (1.0 - y_grad)).astype(np.uint8)

    hl, hw_d, hw_s = _COURT.half_length, _COURT.doubles_half_width, _COURT.singles_half_width
    for poly, col in (
        (np.array([[-hl - 2.6, -hw_d - 2.2, 0.0], [hl + 2.6, -hw_d - 2.2, 0.0], [hl + 2.6, hw_d + 2.2, 0.0], [-hl - 2.6, hw_d + 2.2, 0.0]]), (54, 62, 54)),
        (np.array([[-hl, -hw_d, 0.002], [hl, -hw_d, 0.002], [hl, hw_d, 0.002], [-hl, hw_d, 0.002]]), (74, 118, 60)),
        (np.array([[-hl, -hw_s, 0.003], [hl, -hw_s, 0.003], [hl, hw_s, 0.003], [-hl, hw_s, 0.003]]), (84, 134, 68)),
    ):
        p = cam.project_poly(poly)
        if p is not None:
            cv2.fillConvexPoly(img, p, col, lineType=cv2.LINE_AA)

    lines_3d = [
        ([-hl, -hw_d, 0.006], [hl, -hw_d, 0.006]),
        ([-hl, hw_d, 0.006], [hl, hw_d, 0.006]),
        ([-hl, -hw_s, 0.006], [hl, -hw_s, 0.006]),
        ([-hl, hw_s, 0.006], [hl, hw_s, 0.006]),
        ([-hl, -hw_d, 0.006], [-hl, hw_d, 0.006]),
        ([hl, -hw_d, 0.006], [hl, hw_d, 0.006]),
        ([0.0, -hw_d, 0.006], [0.0, hw_d, 0.006]),
        ([-1.98, -hw_d, 0.006], [-1.98, hw_d, 0.006]),
        ([1.98, -hw_d, 0.006], [1.98, hw_d, 0.006]),
        ([-hl, 0.0, 0.006], [-1.98, 0.0, 0.006]),
        ([1.98, 0.0, 0.006], [hl, 0.0, 0.006]),
    ]
    for a, b in lines_3d:
        p = cam.project_poly(np.array([a, b], dtype=np.float32))
        if p is not None:
            cv2.line(img, tuple(p[0]), tuple(p[1]), (235, 240, 235), 2, cv2.LINE_AA)

    net_poly = cam.project_poly(np.array([[0.0, -hw_d, 0.76], [0.0, hw_d, 0.76], [0.0, hw_d, 1.55], [0.0, -hw_d, 1.55]], dtype=np.float32))
    if net_poly is not None:
        ov = img.copy()
        cv2.fillConvexPoly(ov, net_poly, (35, 38, 42), lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.35, img, 0.65, 0.0, img)
        cv2.line(img, tuple(net_poly[3]), tuple(net_poly[2]), (245, 248, 250), 3, cv2.LINE_AA)
    return img


def _draw_overlays(
    img: np.ndarray,
    cam: FollowCamera3D,
    target_xy: np.ndarray,
    target_yaw: float,
    pelvis_xy: np.ndarray,
    vel_xy: np.ndarray,
    trail_xy: list[np.ndarray],
    target_h: float,
    arrived: bool,
    push_vec: np.ndarray | None = None,
) -> None:
    ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    tx, ty = float(target_xy[0]), float(target_xy[1])
    ring = np.stack((tx + 0.18 * np.cos(ang), ty + 0.18 * np.sin(ang), np.full_like(ang, 0.012)), axis=-1)
    rp = cam.project_poly(ring)
    if rp is not None:
        col = (95, 255, 130) if arrived else (70, 225, 255)
        cv2.polylines(img, [rp], True, col, 3, cv2.LINE_AA)

    # Target yaw arrow
    ya = cam.project_poly(np.array([[tx, ty, 0.015], [tx + 0.45 * math.cos(target_yaw), ty + 0.45 * math.sin(target_yaw), 0.015]], dtype=np.float32))
    if ya is not None:
        cv2.arrowedLine(img, tuple(ya[0]), tuple(ya[1]), (90, 240, 255), 3, cv2.LINE_AA, tipLength=0.28)

    # Target height ring around pelvis
    px, py = float(pelvis_xy[0]), float(pelvis_xy[1])
    hr = np.stack((px + 0.28 * np.cos(ang), py + 0.28 * np.sin(ang), np.full_like(ang, target_h)), axis=-1)
    hrp = cam.project_poly(hr)
    if hrp is not None:
        cv2.polylines(img, [hrp], True, (245, 215, 75), 1, cv2.LINE_AA)

    # Trail
    if len(trail_xy) >= 2:
        pts3 = np.array([[p[0], p[1], 0.015] for p in trail_xy], dtype=np.float32)
        uv, z = cam.project(pts3)
        for i in range(1, len(pts3)):
            if z[i - 1] > 0.12 and z[i] > 0.12:
                cv2.line(img, tuple(np.round(uv[i - 1]).astype(int)), tuple(np.round(uv[i]).astype(int)), (65, 200, 255), 2, cv2.LINE_AA)

    # Velocity arrow
    if float(np.linalg.norm(vel_xy)) > 0.12:
        va = cam.project_poly(np.array([[px, py, 0.03], [px + 0.42 * vel_xy[0], py + 0.42 * vel_xy[1], 0.03]], dtype=np.float32))
        if va is not None:
            cv2.arrowedLine(img, tuple(va[0]), tuple(va[1]), (255, 225, 70), 3, cv2.LINE_AA, tipLength=0.28)

    # External push impulse flash arrow (bright RED)
    if push_vec is not None and float(np.linalg.norm(push_vec)) > 0.05:
        u = push_vec / float(np.linalg.norm(push_vec))
        pa = cam.project_poly(np.array([[px - 0.85 * u[0], py - 0.85 * u[1], 0.72], [px - 0.12 * u[0], py - 0.12 * u[1], 0.72]], dtype=np.float32))
        if pa is not None:
            cv2.arrowedLine(img, tuple(pa[0]), tuple(pa[1]), (65, 75, 255), 6, cv2.LINE_AA, tipLength=0.35)


def _draw_robot(
    img: np.ndarray,
    cam: FollowCamera3D,
    body_pos: np.ndarray,
    rk_quat: np.ndarray | None,
    bone_idx: list[tuple[int, int, float, str]],
    special_idx: dict[str, int],
    feet_flags: tuple[bool, bool],
    fell: bool,
) -> None:
    colors = {
        "jersey": (215, 130, 50),
        "dark": (72, 78, 88),
        "left_leg": (240, 225, 45),
        "right_leg": (45, 155, 255),
    }
    if fell:
        colors = {k: (65, 75, 235) for k in colors}

    for k, on in (("left_foot_link", feet_flags[0]), ("right_foot_link", feet_flags[1])):
        if k in special_idx and on:
            fp = body_pos[special_idx[k]]
            ang = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
            r3 = np.stack((fp[0] + 0.11 * np.cos(ang), fp[1] + 0.11 * np.sin(ang), np.full_like(ang, 0.015)), axis=-1)
            rp = cam.project_poly(r3)
            if rp is not None:
                c = (240, 225, 45) if k == "left_foot_link" else (45, 155, 255)
                cv2.polylines(img, [rp], True, c, 3, cv2.LINE_AA)

    segs = []
    for i0, i1, rad, grp in bone_idx:
        p0, p1 = body_pos[i0], body_pos[i1]
        uv0, z0 = cam.project(p0)
        uv1, z1 = cam.project(p1)
        if z0 > 0.12 and z1 > 0.12:
            segs.append((0.5 * (z0 + z1), uv0, uv1, rad, colors[grp]))
    segs.sort(key=lambda x: x[0], reverse=True)
    for zm, uv0, uv1, rad, col in segs:
        t = max(3, int(round(cam.px_radius(rad, zm) * 1.45)))
        cv2.line(img, tuple(np.round(uv0).astype(int)), tuple(np.round(uv1).astype(int)), col, t, cv2.LINE_AA)

    if "H2" in special_idx:
        hp = body_pos[special_idx["H2"]] + np.array([0.0, 0.0, 0.07], dtype=np.float32)
        uv, z = cam.project(hp)
        if z > 0.12:
            cv2.circle(img, tuple(np.round(uv).astype(int)), cam.px_radius(0.105, z), (235, 238, 242), -1, cv2.LINE_AA)

    if "right_hand_link" in special_idx and "racket_sweet_spot" in special_idx:
        hp = body_pos[special_idx["right_hand_link"]]
        sp = body_pos[special_idx["racket_sweet_spot"]]
        p2 = cam.project_poly(np.array([hp, sp], dtype=np.float32))
        if p2 is not None:
            cv2.line(img, tuple(p2[0]), tuple(p2[1]), (225, 232, 240), 3, cv2.LINE_AA)
        uv, z = cam.project(sp)
        if z > 0.12:
            cv2.circle(img, tuple(np.round(uv).astype(int)), cam.px_radius(0.11, z), (120, 240, 255), 3, cv2.LINE_AA)


def _draw_hud(img: np.ndarray, lines: list[tuple[str, ImageFont.ImageFont, tuple[int, int, int]]], badge: tuple[str, tuple[int, int, int]] | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    ov = img.copy()
    cv2.rectangle(ov, (14, 12), (w - 14, 122), (16, 20, 28), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0.0, img)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    y = 18
    for txt, font, col in lines:
        draw.text((28, y), txt, font=font, fill=col)
        y += 28 if font is F_TITLE else (23 if font is F_BOLD else 19)
    if badge is not None:
        btxt, bcol = badge
        bx0, by0, bx1, by1 = w - 280, 20, w - 26, 60
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=bcol)
        draw.text((bx0 + 16, by0 + 9), btxt, font=F_BOLD, fill=(15, 18, 22))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _draw_minimap(img: np.ndarray, pelvis_xy: np.ndarray, pyaw: float, target_xy: np.ndarray, trail_xy: list[np.ndarray], speed: float, peak_speed: float) -> None:
    h, w = img.shape[:2]
    mx0, my0, mw, mh = w - 216, h - 190, 200, 174
    ov = img.copy()
    cv2.rectangle(ov, (mx0, my0), (mx0 + mw, my0 + mh), (16, 20, 26), -1)
    cv2.addWeighted(ov, 0.78, img, 0.22, 0.0, img)
    cv2.rectangle(img, (mx0, my0), (mx0 + mw, my0 + mh), (90, 105, 120), 1)

    def to_px(xy):
        nx = (float(xy[0]) + 7.2) / 7.8
        ny = (float(xy[1]) + 3.2) / 6.4
        return (int(mx0 + 10 + nx * (mw - 20)), int(my0 + mh - 14 - ny * (mh - 36)))

    cv2.rectangle(img, to_px((-6.7, 2.59)), to_px((0.0, -2.59)), (80, 145, 90), 1)
    if len(trail_xy) >= 2:
        pts = np.array([to_px(p) for p in trail_xy], dtype=np.int32)
        cv2.polylines(img, [pts], False, (80, 210, 255), 2, cv2.LINE_AA)
    cv2.circle(img, to_px(target_xy), 6, (90, 255, 130), 2, cv2.LINE_AA)
    rp = to_px(pelvis_xy)
    cv2.circle(img, rp, 5, (70, 185, 255), -1, cv2.LINE_AA)
    hp = (int(rp[0] + 12 * math.cos(pyaw)), int(rp[1] - 12 * math.sin(pyaw)))
    cv2.line(img, rp, hp, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"v={speed:.2f} pk={peak_speed:.2f} m/s", (mx0 + 10, my0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)


def _load_actor(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    hdims = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hdims, activation="elu").to(device)
    actor.load_state_dict(actor_sd, strict=True)
    return actor.eval()


@torch.no_grad()
def _setup_state(env_u: T1V2ProStage2AEnv, start_xy: tuple[float, float], start_yaw: float, upper_mode: int, target_xy: tuple[float, float], target_yaw: float, target_h: float, i_non_strike: bool) -> None:
    dev = env_u.device
    all_ids = torch.zeros(1, dtype=torch.long, device=dev)
    rs = env_u.robot.data.default_root_state.clone()
    rs[:, 0] = env_u.scene.env_origins[:, 0] + float(start_xy[0])
    rs[:, 1] = env_u.scene.env_origins[:, 1] + float(start_xy[1])
    rs[:, 2] = env_u.scene.env_origins[:, 2] + READY_ROOT_Z
    rs[:, 3:7] = quat_from_euler_xyz(torch.zeros(1, device=dev), torch.full((1,), READY_PITCH_RAD, device=dev), torch.full((1,), float(start_yaw), device=dev))
    rs[:, 7:] = 0.0
    env_u.robot.write_root_state_to_sim(rs, all_ids)
    q0 = env_u.contract.q_ready.unsqueeze(0).clone()
    env_u.robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, all_ids)
    env_u.scene.write_data_to_sim()
    env_u.sim.forward()
    env_u.scene.update(dt=0.0)

    env_u.clock.zero_()
    env_u.episode_length_buf.zero_()
    env_u.fallen.zero_()
    env_u.subtask.fill_(2)
    env_u._allow_running_swing.fill_(True)
    env_u.stand_quiet.fill_(upper_mode == MODE_READY)
    env_u.upper_disturb.reset(all_ids, torch.full((1,), upper_mode, dtype=torch.long, device=dev))
    env_u.next_command_time.fill_(math.inf)
    env_u.retarget_time.fill_(math.inf)
    env_u.push_next_t.fill_(math.inf)
    env_u.active_move.zero_()
    env_u.arrive_paid.fill_(True)

    env_u.target_xy.copy_(torch.tensor([target_xy], device=dev, dtype=torch.float32))
    env_u.target_yaw.fill_(float(target_yaw))
    env_u.target_h.fill_(float(target_h))
    env_u.i_non_strike.fill_(bool(i_non_strike))

    pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
    pyaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), (env_u.target_xy - pxy).norm(dim=-1), wrap_to_pi(env_u.target_yaw - pyaw).abs(), speed=torch.zeros(1, device=dev)))
    env_u.a_leg.zero_()
    env_u.prev_a_leg.zero_()
    env_u.history.reset(all_ids, env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx])
    env_u._last_obs_cache = None


@torch.no_grad()
def _step(env_u: T1V2ProStage2AEnv, actor: torch.nn.Module) -> bool:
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
    pxy = env_u.robot.data.body_link_pos_w[:, env_u.waist_id, :2] - env_u.scene.env_origins[:, :2]
    pyaw = yaw_from_quat(env_u.robot.data.body_link_quat_w[:, env_u.waist_id])
    spd = env_u.robot.data.body_com_lin_vel_w[:, env_u.waist_id, :2].norm(dim=-1)
    env_u.g_ready.copy_(compute_ready_gate(env_u.i_non_strike.float(), (env_u.target_xy - pxy).norm(dim=-1), wrap_to_pi(env_u.target_yaw - pyaw).abs(), speed=spd))
    env_u._last_obs_cache = env_u._compute_obs_idx(None)
    env_u.history.push(env_u.robot.data.joint_pos[:, env_u.leg_idx] - env_u.contract.q_ready[env_u.leg_idx], env_u.a_leg)
    return bool(fallen[0].item())


def _pitch_deg(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))


def _compose_sheet(rows: list[tuple[str, list[np.ndarray]]], title: str, subtitle: str, out_path: Path) -> None:
    tw, th, pad, hdr_h, top_h = 300, 170, 6, 26, 62
    cols = max(len(r[1]) for r in rows)
    cw = pad + cols * (tw + pad)
    ch = top_h + len(rows) * (hdr_h + th + pad) + pad
    canvas = np.full((ch, cw, 3), (18, 22, 28), dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((14, 10), title, font=F_TITLE, fill=(255, 255, 255))
    draw.text((14, 40), subtitle, font=F_SMALL, fill=(180, 215, 250))
    canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    y = top_h
    for hdr, tiles in rows:
        cv2.rectangle(canvas, (pad, y), (cw - pad, y + hdr_h - 2), (32, 38, 48), -1)
        pil_h = Image.fromarray(cv2.cvtColor(canvas[y : y + hdr_h, :], cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil_h).text((pad + 6, 4), hdr, font=F_SMALL, fill=(135, 255, 165) if "PASS" in hdr else (255, 120, 120))
        canvas[y : y + hdr_h, :] = cv2.cvtColor(np.asarray(pil_h), cv2.COLOR_RGB2BGR)
        y += hdr_h
        for c, tile in enumerate(tiles):
            x = pad + c * (tw + pad)
            canvas[y : y + th, x : x + tw] = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
        y += th + pad
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    t0 = time.perf_counter()
    cfg = make_stage2a_pro_env_cfg(fast_5ms=False, num_envs=1, reward_mode="minimal")
    cfg.sim.physx.gpu_max_rigid_patch_count = 2**18
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**19
    cfg.episode_length_s = 60.0
    cfg.seed = args_cli.seed
    env_u = T1V2ProStage2AEnv(cfg=cfg)
    env_u.reset()
    dev = env_u.device
    actor = _load_actor(args_cli.checkpoint, dev)

    name_to_idx = {n: i for i, n in enumerate(env_u.robot.body_names)}
    bone_idx = [(name_to_idx[a], name_to_idx[b], r, g) for a, b, r, g in _SKELETON_BONES if a in name_to_idx and b in name_to_idx]
    special_idx = {k: name_to_idx[k] for k in ("Waist", "H2", "right_hand_link", "racket_link", "racket_sweet_spot", "left_foot_link", "right_foot_link") if k in name_to_idx}

    out_path = Path(args_cli.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_path = out_path.with_name(f"{out_path.stem}_sheet.png")

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{args_cli.width}x{args_cli.height}", "-r", str(args_cli.fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    cam = FollowCamera3D(args_cli.width, args_cli.height)

    # 12 comprehensive chassis scenarios covering EVERY capability requested by user
    scenarios = [
        {
            "id": "s01_static_push",
            "title": "1/12 静立稳态 + 4向外部物理推力冲击 (±0.65m/s)",
            "short": "S01 Static+4Push",
            "start_xy": (-3.2, 0.0), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "closeup", "steps": 220,
            "waypoints": [(0, (-3.2, 0.0), 0.0, READY_ROOT_Z, True, "静立准备稳态")],
            "pushes": [(35, 0.65, 0.0, "前推 +0.65m/s"), (85, -0.65, 0.0, "后推 -0.65m/s"), (135, 0.0, 0.65, "左推 +0.65m/s"), (180, 0.0, -0.65, "右推 -0.65m/s")],
        },
        {
            "id": "s02_multi_pos_whip",
            "title": "2/12 多位置爆发挥拍抗扰动（前场角/后场角/±45°静立下盘稳态）",
            "short": "S02 Corner+Whip",
            "start_xy": (-1.5, -1.6), "start_yaw": math.radians(35.0), "upper_mode": MODE_EXPLOSIVE_SWING, "camera": "closeup", "steps": 210,
            "waypoints": [
                (0, (-1.5, -1.6), math.radians(35.0), READY_ROOT_Z, True, "前右角+35°爆发挥拍稳态"),
                (105, (-5.2, 1.5), math.radians(-45.0), READY_ROOT_Z, True, "切换后左角-45°冲刺+稳态"),
            ],
            "pushes": [],
        },
        {
            "id": "s03_midrun_dual_disturb",
            "title": "3/12 运动中双重干扰（高速冲刺 + 同步全力挥拍 + 途中突发推力）",
            "short": "S03 Sprint+Swing+Push",
            "start_xy": (-5.0, -0.5), "start_yaw": 0.0, "upper_mode": MODE_EXPLOSIVE_SWING, "camera": "follow", "steps": 220,
            "waypoints": [
                (0, (-5.0, -0.5), 0.0, READY_ROOT_Z, True, "准备"),
                (12, (-1.5, 0.6), 0.0, READY_ROOT_Z, True, "全力挥拍+冲刺上网"),
            ],
            "pushes": [(50, 0.0, 0.60, "冲刺中突发左侧推 +0.60m/s!"), (90, -0.55, -0.35, "减速区突发后斜推!")],
        },
        {
            "id": "s04_fwd_sprint",
            "title": "4/12 0°正前极限冲刺 3.4m → 急停锁回准备姿",
            "short": "S04 Fwd 3.4m",
            "start_xy": (-4.9, 0.0), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 190,
            "waypoints": [(0, (-4.9, 0.0), 0.0, READY_ROOT_Z, True, "起跑准备"), (15, (-1.5, 0.0), 0.0, READY_ROOT_Z, True, "0°全速前冲+急停")],
            "pushes": [],
        },
        {
            "id": "s05_bilateral_lat",
            "title": "5/12 90°左 ↔ 270°右纯侧向高速滑步往返（对称步法）",
            "short": "S05 Lat L<->R",
            "start_xy": (-3.2, -1.4), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 270,
            "waypoints": [
                (0, (-3.2, -1.4), 0.0, READY_ROOT_Z, True, "准备"),
                (12, (-3.2, 1.4), 0.0, READY_ROOT_Z, True, "90°向左滑步 2.8m"),
                (135, (-3.2, -1.4), 0.0, READY_ROOT_Z, True, "270°向右折返滑步 2.8m"),
            ],
            "pushes": [],
        },
        {
            "id": "s06_back_retreat",
            "title": "6/12 后退侧身急撤 3.2m → 急停不倒（核心后退防摔）",
            "short": "S06 Back 3.2m",
            "start_xy": (-1.8, 0.6), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 200,
            "waypoints": [(0, (-1.8, 0.6), 0.0, READY_ROOT_Z, True, "网前准备"), (15, (-5.0, -0.4), math.radians(45.0), READY_ROOT_Z, True, "后退侧身急撤+急停")],
            "pushes": [(70, -0.45, 0.0, "后退途中再补后推 -0.45m/s!")],
        },
        {
            "id": "s07_4corner_diag",
            "title": "7/12 四大对角斜线步法连环跑（45°→225°→315°→135°）",
            "short": "S07 4-Corner Diag",
            "start_xy": (-4.5, -1.4), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 340,
            "waypoints": [
                (0, (-4.5, -1.4), 0.0, READY_ROOT_Z, True, "后右角准备"),
                (10, (-1.8, 1.3), 0.0, READY_ROOT_Z, True, "45°前左对角冲刺"),
                (115, (-4.6, -1.3), math.radians(35.0), READY_ROOT_Z, True, "225°后右对角撤退"),
                (225, (-1.9, -1.3), math.radians(-20.0), READY_ROOT_Z, True, "前右角上网+锁稳"),
            ],
            "pushes": [],
        },
        {
            "id": "s08_double_reversal",
            "title": "8/12 高速中两次极限指令突变（前冲→180°折返→90°侧切急停）",
            "short": "S08 Double Reversal",
            "start_xy": (-4.9, -0.8), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 265,
            "waypoints": [
                (0, (-4.9, -0.8), 0.0, READY_ROOT_Z, True, "准备"),
                (10, (-1.5, 0.4), 0.0, READY_ROOT_Z, True, "全速前冲"),
                (62, (-4.8, 0.9), math.radians(-45.0), READY_ROOT_Z, True, "突发180°折返后撤!"),
                (132, (-3.4, -1.5), math.radians(25.0), READY_ROOT_Z, True, "二次90°侧切变向急停!"),
            ],
            "pushes": [],
        },
        {
            "id": "s09_moving_target",
            "title": "9/12 连续移动目标 + 实时转髋动态追踪（平滑指令流）",
            "short": "S09 Moving Target",
            "start_xy": (-3.4, 0.0), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 240,
            "waypoints": [],
            "moving": True,
            "pushes": [],
        },
        {
            "id": "s10_microsteps",
            "title": "10/12 高频小碎步微调 + ±60°瞬时转髋（0.40-0.55m 垫步）",
            "short": "S10 Micro-Steps",
            "start_xy": (-3.2, 0.0), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "closeup", "steps": 250,
            "waypoints": [
                (0, (-3.2, 0.0), 0.0, READY_ROOT_Z, True, "中心准备"),
                (20, (-2.75, 0.40), math.radians(55.0), READY_ROOT_Z, True, "右前垫步+55°"),
                (75, (-3.30, -0.45), math.radians(-60.0), READY_ROOT_Z, True, "左后垫步-60°"),
                (130, (-2.85, -0.35), math.radians(40.0), READY_ROOT_Z, True, "前左垫步+40°"),
                (185, (-3.20, 0.0), 0.0, READY_ROOT_Z, True, "回正锁稳"),
            ],
            "pushes": [],
        },
        {
            "id": "s11_lunge_heights",
            "title": "11/12 极限弓步与高点稳态（0.52m极低→0.72m高点→+80°侧弓步→回中）",
            "short": "S11 Height+80deg",
            "start_xy": (-3.2, 0.0), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "closeup", "steps": 260,
            "waypoints": [
                (0, (-3.2, 0.0), 0.0, 0.52, False, "0.52m 极低贴网深弓步"),
                (65, (-3.2, 0.0), 0.0, 0.72, False, "0.72m 头顶高点伸展"),
                (130, (-2.9, 0.3), math.radians(80.0), 0.56, False, "0.56m +80°大侧身低弓步"),
                (195, (-3.2, 0.0), 0.0, READY_ROOT_Z, True, "0.655m 锁回准备姿"),
            ],
            "pushes": [],
        },
        {
            "id": "s12_static_dynamic_cycle",
            "title": "12/12 静态稳态 ↔ 动态冲刺稳态高频交替全循环",
            "short": "S12 Static<->Dyn",
            "start_xy": (-4.4, -0.8), "start_yaw": 0.0, "upper_mode": MODE_READY, "camera": "follow", "steps": 360,
            "waypoints": [
                (0, (-4.4, -0.8), 0.0, READY_ROOT_Z, True, "① 静态准备稳态"),
                (35, (-1.8, 0.7), 0.0, READY_ROOT_Z, True, "② 爆冲上网(动态稳态)→急停"),
                (125, (-1.8, 0.7), 0.0, 0.54, False, "③ 静态深弓步稳态 (0.54m)"),
                (170, (-4.5, 0.9), math.radians(40.0), READY_ROOT_Z, True, "④ 爆撤后场(动态稳态)→急停"),
                (270, (-3.2, 0.0), 0.0, READY_ROOT_Z, True, "⑤ 回中锁死准备态吸引子"),
            ],
            "pushes": [],
        },
    ]

    summary: list[dict] = []
    sheet_rows: list[tuple[str, list[np.ndarray]]] = []
    origin = env_u.scene.env_origins[0].cpu().numpy()

    try:
        for sc in scenarios:
            wp0 = sc["waypoints"][0] if sc["waypoints"] else (0, sc["start_xy"], sc["start_yaw"], READY_ROOT_Z, True, "动态追踪")
            _setup_state(env_u, sc["start_xy"], sc["start_yaw"], sc["upper_mode"], wp0[1], wp0[2], wp0[3], wp0[4])
            pel0 = env_u.robot.data.body_link_pos_w[0, env_u.waist_id].cpu().numpy() - origin
            cam_focus = pel0.copy()
            trail_xy: list[np.ndarray] = []
            fell = False
            peak_spd = 0.0
            max_pitch = 0.0
            in_phase_air = 0
            move_steps = 0
            wp_map = {w[0]: w for w in sc["waypoints"]}
            push_map = {p[0]: p for p in sc["pushes"]}
            cur_phase = wp0[5]
            active_push_vec: np.ndarray | None = None
            active_push_ttl = 0
            active_push_lbl = ""
            cap_steps = set(int(round(k * (sc["steps"] - 10) / 5.0)) + 5 for k in range(6))
            tiles: list[np.ndarray] = []

            for step in range(sc["steps"]):
                if step in wp_map:
                    _, txy, tyaw, th, ins, lbl = wp_map[step]
                    env_u.target_xy.copy_(torch.tensor([txy], device=dev, dtype=torch.float32))
                    env_u.target_yaw.fill_(float(tyaw))
                    env_u.target_h.fill_(float(th))
                    env_u.i_non_strike.fill_(bool(ins))
                    env_u._last_obs_cache = None
                    cur_phase = lbl

                if sc.get("moving", False):
                    t_s = step * DT
                    mx = -3.4 + 1.35 * math.sin(1.25 * t_s)
                    my = 1.45 * math.sin(0.85 * t_s) * math.cos(0.45 * t_s)
                    myaw = 0.70 * math.sin(0.95 * t_s)
                    env_u.target_xy.copy_(torch.tensor([[mx, my]], device=dev, dtype=torch.float32))
                    env_u.target_yaw.fill_(myaw)
                    env_u.target_h.fill_(READY_ROOT_Z)
                    env_u.i_non_strike.fill_(True)
                    env_u._last_obs_cache = None
                    cur_phase = f"连续8字移动目标 + 实时转髋 ({math.degrees(myaw):+.0f}°)"

                if step in push_map:
                    _, dvx, dvy, plbl = push_map[step]
                    rv = env_u.robot.data.root_vel_w.clone()
                    rv[:, 0] += float(dvx)
                    rv[:, 1] += float(dvy)
                    env_u.robot.write_root_velocity_to_sim(rv, torch.zeros(1, dtype=torch.long, device=dev))
                    active_push_vec = np.array([dvx, dvy], dtype=np.float32)
                    active_push_ttl = 18
                    active_push_lbl = plbl

                fell_now = _step(env_u, actor)
                fell = fell or fell_now
                data = env_u.robot.data
                body_pos = data.body_link_pos_w[0].cpu().numpy() - origin[None, :]
                pel = body_pos[env_u.waist_id]
                root_z = float(data.root_pos_w[0, 2].cpu().item() - origin[2])
                vel_xy = data.body_com_lin_vel_w[0, env_u.waist_id, :2].cpu().numpy()
                spd = float(np.linalg.norm(vel_xy))
                peak_spd = max(peak_spd, spd)
                tgt_xy = env_u.target_xy[0].cpu().numpy()
                tgt_yaw = float(env_u.target_yaw[0].cpu().item())
                tgt_h = float(env_u.target_h[0].cpu().item())
                dist = float(np.linalg.norm(pel[:2] - tgt_xy))
                pyaw = float(yaw_from_quat(data.body_link_quat_w[:, env_u.waist_id])[0].cpu().item())
                yaw_err = math.degrees(float(wrap_to_pi(env_u.target_yaw - pyaw)[0].cpu().item()))
                pitch_d = _pitch_deg(data.body_link_quat_w[0, env_u.waist_id].cpu().numpy())
                max_pitch = max(max_pitch, abs(pitch_d))
                g_r = float(env_u.g_ready[0].cpu().item())
                fc = env_u.feet_contact.data.net_forces_w[0, env_u.feet_sensor_order, 2].cpu().numpy()
                feet_flags = (bool(fc[0] > 8.0), bool(fc[1] > 8.0))
                if spd > 0.55:
                    move_steps += 1
                    lxy = body_pos[special_idx["left_foot_link"], :2]
                    rxy = body_pos[special_idx["right_foot_link"], :2]
                    dlr = abs(float(np.dot(lxy - rxy, np.array([math.cos(pyaw), math.sin(pyaw)]))))
                    if (not feet_flags[0]) and (not feet_flags[1]) and dlr < 0.14:
                        in_phase_air += 1

                trail_xy.append(pel[:2].copy())
                if len(trail_xy) > 90:
                    trail_xy.pop(0)

                if sc["camera"] == "closeup":
                    focus = np.array([pel[0] + 0.05, pel[1], 0.58], dtype=np.float32)
                    eye = np.array([pel[0] - 1.75, pel[1] - 2.45, 1.55], dtype=np.float32)
                else:
                    mid = 0.68 * pel + 0.32 * np.array([tgt_xy[0], tgt_xy[1], 0.55], dtype=np.float32)
                    cam_focus = 0.88 * cam_focus + 0.12 * mid
                    focus = np.array([cam_focus[0] + 0.20, cam_focus[1], 0.55], dtype=np.float32)
                    eye = np.array([cam_focus[0] - 2.65, cam_focus[1] - 3.75, 2.45], dtype=np.float32)
                cam.look_at(eye, focus)

                fr = _render_court(cam)
                pvec_show = active_push_vec if active_push_ttl > 0 else None
                _draw_overlays(fr, cam, tgt_xy, tgt_yaw, pel[:2], vel_xy, trail_xy, tgt_h, arrived=(dist < 0.18 and spd < 0.25), push_vec=pvec_show)
                rk_q = data.body_link_quat_w[0, special_idx["racket_link"]].cpu().numpy() if "racket_link" in special_idx else None
                _draw_robot(fr, cam, body_pos, rk_q, bone_idx, special_idx, feet_flags, fell_now)

                if step in cap_steps and len(tiles) < 6:
                    t_img = cv2.resize(fr, (300, 170), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(t_img, (0, 0), (300, 22), (16, 20, 26), -1)
                    cv2.putText(t_img, f"t={step*DT:.2f}s v={spd:.2f} d={dist:.2f} z={root_z:.2f}", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160) if not fell_now else (80, 90, 255), 1, cv2.LINE_AA)
                    tiles.append(t_img)

                _draw_minimap(fr, pel[:2], pyaw, tgt_xy, trail_xy, spd, peak_spd)
                badge = None
                if fell_now:
                    badge = ("跌倒 FAIL!", (255, 75, 75))
                elif active_push_ttl > 0:
                    badge = (active_push_lbl[:16], (255, 95, 75))
                elif g_r > 0.70 and dist < 0.20:
                    badge = (f"稳态锁死 g={g_r:.2f}", (100, 255, 145))

                fr_hud = _draw_hud(
                    fr,
                    [
                        (sc["title"], F_TITLE, (255, 255, 255)),
                        (f"阶段: {cur_phase}  |  t={step*DT:.2f}s  |  速度 {spd:.2f} m/s (峰 {peak_spd:.2f})", F_BOLD, (115, 235, 255)),
                        (f"距目标 {dist:.2f}m  |  偏航差 {yaw_err:+.1f}°  |  前倾 {pitch_d:+.1f}°  |  重心高 {root_z:.3f}/{tgt_h:.3f}m  |  g_ready={g_r:.2f}", F_TEXT, (230, 238, 245)),
                        (f"{args_cli.tag}  ·  原生1ms×20精确物理  ·  左腿青 / 右腿橙 · 绿圈=目标 · 红箭=外力推冲", F_SMALL, (185, 198, 212)),
                    ],
                    badge=badge,
                )
                proc.stdin.write(fr_hud.tobytes())
                if active_push_ttl > 0:
                    active_push_ttl -= 1
                if fell_now:
                    for _ in range(15):
                        proc.stdin.write(fr_hud.tobytes())
                    break

            khop_pct = 100.0 * in_phase_air / max(move_steps, 1)
            final_err_cm = round(100.0 * dist, 1)
            row = {
                "id": sc["id"],
                "title": sc["title"],
                "fell": fell,
                "peak_speed_mps": round(peak_spd, 2),
                "max_pitch_deg": round(max_pitch, 1),
                "final_err_cm": final_err_cm,
                "khop_pct": round(khop_pct, 1),
                "verdict": "PASS" if (not fell and khop_pct <= 12.0) else "FAIL",
            }
            summary.append(row)
            print(f"[2A-FullStress] {row}", flush=True)
            hdr = f"{sc['short']} | peak={peak_spd:.2f}m/s | maxPit={max_pitch:.1f}deg | endErr={final_err_cm:.1f}cm | khop={khop_pct:.0f}% | {row['verdict']}"
            sheet_rows.append((hdr, tiles))

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_out[-400:]}")

        n_pass = sum(1 for r in summary if r["verdict"] == "PASS")
        _compose_sheet(
            sheet_rows,
            f"Stage 2A-Pro 12-Scenario Full Clinical Stress Audit - {args_cli.tag}",
            f"Passed: {n_pass}/{len(summary)} | Exact 1ms x 20 PhysX | Disturbances + Reversals + All Directions + Static<->Dynamic Homeostasis",
            sheet_path,
        )
        out_path.with_suffix(".json").write_text(
            json.dumps({"checkpoint": os.path.abspath(args_cli.checkpoint), "passed": n_pass, "total": len(summary), "elapsed_s": round(time.perf_counter() - t0, 1), "scenarios": summary}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[2A-FullStress DONE] {n_pass}/{len(summary)} PASS -> {out_path} + {sheet_path} in {time.perf_counter()-t0:.1f}s", flush=True)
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
