"""Fast non-RTX 1 ms PhysX showcase recorder + diagonal 3D perspective broadcast renderer.

Self-play edition: records ONE matchup (by default the exported model against itself) using the exact
``player_cfg.py`` that ships with the submission, so the serve spawn box, ready stance and pelvis height
come from the submitted configuration instead of the wider training-environment spawn range.

  --player_cfg   player_cfg.py of the submitted model (spawn/stance constants are parsed from it)
  --p0_pt/--p1_pt  TorchScript policies for the red (canonical left) and blue players
  --matchup      sub-directory / output file stem
"""

from __future__ import annotations

import argparse
import ast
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
parser.add_argument("--num_courts", type=int, default=64)
parser.add_argument("--pre_steps", type=int, default=0)
parser.add_argument("--render_stride", type=int, default=2)
parser.add_argument("--max_steps", type=int, default=3200)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=25.0,
    help="Per-rally timeout; default matches the self-play env. Use 120 and max_steps>=6000 for 50-hit acceptance.",
)
parser.add_argument("--seed", type=int, default=701)
parser.add_argument("--video_width", type=int, default=1280)
parser.add_argument("--video_height", type=int, default=720)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--mirror_dir", default=None)
parser.add_argument("--player_cfg", required=True, help="Submitted player_cfg.py; spawn/stance constants are parsed from it.")
parser.add_argument("--p0_pt", required=True, help="TorchScript policy for the red (canonical left) player.")
parser.add_argument("--p1_pt", required=True, help="TorchScript policy for the blue player.")
parser.add_argument("--matchup", default="selfplay", help="Sub-directory and output file stem.")
parser.add_argument(
    "--spawn_profile",
    choices=("cfg", "robust"),
    default="cfg",
    help="cfg preserves the submitted narrow spawn; robust samples role-aware serve/receive ranges.",
)
parser.add_argument("--skip_video", action="store_true", help="Write JSON/JSONL evidence without rendering MP4.")
parser.add_argument("--p0_name", default="红方")
parser.add_argument("--p1_name", default="蓝方")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.episode_length_s <= 0.0:
    parser.error("--episode_length_s must be positive")
if args_cli.num_courts < 1:
    parser.error("--num_courts must be positive")
if args_cli.num_courts < 128:
    small_scene_defaults = {
        "gpu_max_rigid_patch_count": 131072,
        "gpu_max_rigid_contact_count": 2097152,
        "gpu_found_lost_pairs_capacity": 131072,
        "gpu_found_lost_aggregate_pairs_capacity": 2097152,
        "gpu_total_aggregate_pairs_capacity": 131072,
        "gpu_collision_stack_size": 8388608,
        "gpu_heap_capacity": 8388608,
    }
    supplied = {arg.partition("=")[0].lstrip("+") for arg in hydra_args}
    for field, value in small_scene_defaults.items():
        key = f"env.sim.physx.{field}"
        if key not in supplied:
            hydra_args.append(f"{key}={value}")
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import carb.settings  # noqa: E402
import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.assets.court import BadmintonCourtCfg  # noqa: E402
from badmintonlab_game.be2e_v2 import spawn_robustness  # noqa: E402
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward, own_side_landing_loss  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_COURT = BadmintonCourtCfg()


def _load_cfg_constants(cfg_path: Path) -> dict:
    """Parse module-level constants from a submitted ``player_cfg.py`` without importing Isaac Lab."""
    tree = ast.parse(cfg_path.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            if "isaaclab" in mod + " " + " ".join(a.name for a in node.names):
                continue
        if isinstance(node, ast.ClassDef):
            continue
        keep.append(node)
    ns: dict = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])), str(cfg_path), "exec"), ns)
    missing = [k for k in ("_SPAWN_X", "_SPAWN_Y", "_SPAWN_YAW", "_READY_ROOT_Z", "_READY_PITCH_RAD", "_Q_READY_DICT") if k not in ns]
    if missing:
        raise KeyError(f"{cfg_path} is missing required constants: {missing}")
    return ns


def _cfg_ready_reset(env, env_ids, asset_cfg, side: int, consts: dict, *, role_aware: bool = False):
    """Spawn from the submitted stance, using either its cfg box or robust role-aware boxes."""
    from isaaclab.utils.math import quat_from_euler_xyz

    if len(env_ids) == 0:
        return
    robot = env.scene[asset_cfg.name]
    k = len(env_ids)
    dev = robot.device
    if role_aware:
        x, y, yaw = spawn_robustness.sample_role_aware_spawn(env.initial_hitter[env_ids], side)
    else:
        x_lo, x_hi = consts["_SPAWN_X"] if side == 0 else (-consts["_SPAWN_X"][1], -consts["_SPAWN_X"][0])
        y_lo, y_hi = consts["_SPAWN_Y"] if side == 0 else (-consts["_SPAWN_Y"][1], -consts["_SPAWN_Y"][0])
        yaw_lo, yaw_hi = (
            consts["_SPAWN_YAW"] if side == 0 else (math.pi + consts["_SPAWN_YAW"][0], math.pi + consts["_SPAWN_YAW"][1])
        )
        x = x_lo + torch.rand(k, device=dev) * (x_hi - x_lo)
        y = y_lo + torch.rand(k, device=dev) * (y_hi - y_lo)
        yaw = yaw_lo + torch.rand(k, device=dev) * (yaw_hi - yaw_lo)

    root_state = robot.data.default_root_state[env_ids].clone()
    root_state[:, 0] = env.scene.env_origins[env_ids, 0] + x
    root_state[:, 1] = env.scene.env_origins[env_ids, 1] + y
    root_state[:, 2] = env.scene.env_origins[env_ids, 2] + float(consts["_READY_ROOT_Z"])
    root_state[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(k, device=dev), torch.full((k,), float(consts["_READY_PITCH_RAD"]), device=dev), yaw
    )
    root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    q_ready = torch.tensor([consts["_Q_READY_DICT"][n] for n in robot.joint_names], dtype=torch.float32, device=dev)
    q0 = q_ready.unsqueeze(0).expand(k, -1).clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), None, env_ids=env_ids)


_CFG_CONSTS = _load_cfg_constants(Path(args_cli.player_cfg).expanduser().resolve())
print(
    "[CfgShowcase] player_cfg constants: x={} y={} yaw={} root_z={} pitch={:.6f}".format(
        _CFG_CONSTS["_SPAWN_X"],
        _CFG_CONSTS["_SPAWN_Y"],
        _CFG_CONSTS["_SPAWN_YAW"],
        _CFG_CONSTS["_READY_ROOT_Z"],
        _CFG_CONSTS["_READY_PITCH_RAD"],
    ),
    flush=True,
)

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
        r_line = f"{'得分' if win_side in (0, 1) else '结束'}原因：{reason_txt}"
        pw = int(max(draw.textlength(msg, font=F_POPUP), draw.textlength(r_line, font=F_POPUP_SUB))) + 56
        ph = 94
        if win_side == 0:
            px = w // 4 - pw // 2
            bg = (210, 38, 38, 235)
        elif win_side == 1:
            px = 3 * w // 4 - pw // 2
            bg = (28, 102, 225, 235)
        else:
            px = (w - pw) // 2
            bg = (64, 74, 92, 235)
        px = max(24, min(w - pw - 24, px))
        py = 114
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
            elif winner == 1:
                s1 += 1
                win_msg = f"+1 {p1_name} 得分!"
                last_event = f"第{r_i}球: 蓝方+1 ({rec['hits']}拍 · {reason})"
            else:
                win_msg = "回合超时 · 无胜方"
                last_event = f"第{r_i}球: 超时 ({rec['hits']}拍)"

            last_sh = sh_ps[-1]
            is_in = abs(float(last_sh[0])) <= _COURT.half_length and abs(float(last_sh[1])) <= _COURT.singles_half_width
            base_hold = _draw_scene(
                r0_ps[-1], r0_rqs[-1], r1_ps[-1], r1_rqs[-1], last_sh, trail,
                bool(f0_seq[-1]), bool(f1_seq[-1]),
                land_mark=None if winner < 0 else (last_sh, is_in),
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
    env_cfg.episode_length_s = float(args_cli.episode_length_s)
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    out_root = Path(args_cli.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mirror_dir = Path(args_cli.mirror_dir).expanduser().resolve() if args_cli.mirror_dir else None
    if mirror_dir:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    def check_physics() -> None:
        for line in log_reader:
            if "[Error]" in line and "[omni.physx" in line:
                raise RuntimeError(f"Invalid PhysX evaluation ({kit_log}): {line.strip()}")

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
        origins = base.scene.env_origins

        def _apply_cfg_spawn(court_ids: torch.Tensor) -> None:
            """Apply the selected spawn profile to both physical players on each court."""
            for s in (0, 1):
                m = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                m[court_ids] = True
                if m.any():
                    _cfg_ready_reset(
                        base,
                        m.nonzero(as_tuple=False).squeeze(-1),
                        SceneEntityCfg(f"robot_{s}"),
                        s,
                        _CFG_CONSTS,
                        role_aware=args_cli.spawn_profile == "robust",
                    )

        # 50/50 balanced side assignment (first half: red on side 0; second half: red on side 1, visually canonicalized so Red is always on left)
        v8_side = torch.zeros(n_courts, dtype=torch.long, device=dev)
        v8_side[n_courts // 2 :] = 1
        opp_side = 1 - v8_side
        v8_side_cpu = v8_side.cpu().tolist()
        cur_spawn: list[dict] = [{} for _ in range(n_courts)]

        def _snapshot_spawn(court_ids: torch.Tensor) -> None:
            for cid_t in court_ids:
                cid = int(cid_t.item())
                poses = {}
                for side in (0, 1):
                    data = base._robots[side].data
                    position = (data.root_pos_w[cid] - origins[cid]).cpu().tolist()
                    qw, qx, qy, qz = data.root_quat_w[cid].cpu().tolist()
                    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    poses[f"side{side}"] = {"x": position[0], "y": position[1], "yaw": yaw}
                cur_spawn[cid] = {
                    "initial_hitter_physical": int(base.initial_hitter[cid].item()),
                    "poses": poses,
                }

        matchups = [
            (
                args_cli.matchup,
                f"{args_cli.matchup}_{n_courts}rallies.mp4",
                args_cli.p0_name,
                args_cli.p1_name,
                args_cli.p1_pt,
                "cfg",
                args_cli.seed,
            ),
        ]

        all_summaries = {}
        for sub, fname, p0_name, p1_name, opp_pt, opp_kind, m_seed in matchups:
            print(f"\n=== [CfgShowcase] Simulating {sub} ({n_courts} steady-state balanced rallies, seed={m_seed}) ===", flush=True)
            t_sim0 = time.perf_counter()
            torch.manual_seed(m_seed)
            p0 = torch.jit.load(args_cli.p0_pt, map_location=dev).eval()
            p1 = torch.jit.load(opp_pt, map_location=dev).eval()

            raw_env.reset()
            # Re-apply the submitted ready stance with the selected spawn profile.
            # "cfg" reproduces its narrow box; "robust" uses current-rally server/receiver roles.
            _apply_cfg_spawn(all_courts)
            base.scene.write_data_to_sim()
            base.sim.forward()
            _snapshot_spawn(all_courts)

            court_reset = torch.ones(n_courts, dtype=torch.bool, device=dev)
            court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)
            court_armed = [pre_steps == 0] * n_courts
            court_done = [False] * n_courts
            cur_frames: list[list[tuple]] = [[] for _ in range(n_courts)]
            cur_speeds = [[[], []] for _ in range(n_courts)]
            cur_net_clearances = [[[], []] for _ in range(n_courts)]
            cur_flight_times = [[[], []] for _ in range(n_courts)]
            cur_landings = [[[], []] for _ in range(n_courts)]

            def _empty_serve() -> dict:
                return {
                    "contacted": False,
                    "clean_legal": False,
                    "serve_height_fault": False,
                    "double_hit_fault": False,
                    "outgoing_speed": None,
                    "net_clearance": None,
                    "flight_time": None,
                }

            cur_serve = [_empty_serve() for _ in range(n_courts)]
            cur_server_canon = [
                0 if int(base.initial_hitter[i].item()) == v8_side_cpu[i] else 1 for i in range(n_courts)
            ]
            collected: list[dict] = []

            r0 = base._robots[0].data
            r1 = base._robots[1].data
            sh = base._shuttle.data

            check_physics()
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
                    a_opp = p1(opp_raw).to(device=dev, dtype=torch.float32)

                act_both = torch.empty((n_courts, 2, 23), device=dev)
                act_both[all_courts, v8_side] = a_v8
                act_both[all_courts, opp_side] = a_opp
                _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                check_physics()
                for s in (0, 1):
                    rd = base._robots[s].data
                    h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                    tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                    court_fell[:, s] |= (h_rel < 0.45) | (tilt > 1.25)

                # Ballistic quality from each actual post-contact state; never fed to either policy.
                for s in (0, 1):
                    hit_ids = base.just_hit[:, s].nonzero(as_tuple=False).squeeze(-1)
                    if len(hit_ids) == 0:
                        continue
                    sh_pos_c = (sh.root_pos_w[hit_ids] - origins[hit_ids]).clone()
                    sh_vel_c = sh.root_lin_vel_w[hit_ids].clone()
                    sign = 1.0 if s == 0 else -1.0
                    sh_pos_c[:, :2] *= sign
                    sh_vel_c[:, :2] *= sign
                    _, quality = outgoing_shot_quality_reward(sh_pos_c, sh_vel_c)
                    opening = (
                        (base.initial_hitter[hit_ids] == s)
                        & (base.hit_count[hit_ids, s] == 1)
                        & (base.hit_count[hit_ids, 1 - s] == 0)
                    )
                    foul = base.serve_height_fault[hit_ids] | base.double_hit_fault[hit_ids]
                    valid = quality["clean_legal"] & quality["landed"] & (~opening) & (~foul)
                    speeds = sh_vel_c.norm(dim=-1)
                    for local, cid_t in enumerate(hit_ids):
                        cid = int(cid_t.item())
                        if not court_armed[cid] or court_done[cid]:
                            continue
                        if bool(opening[local].item()):
                            cur_serve[cid] = {
                                "contacted": True,
                                "clean_legal": bool((quality["clean_legal"] & quality["landed"])[local].item()),
                                "serve_height_fault": bool(base.serve_height_fault[cid].item()),
                                "double_hit_fault": bool(base.double_hit_fault[cid].item()),
                                "outgoing_speed": float(speeds[local].item()),
                                "net_clearance": float(quality["net_clearance"][local].item()),
                                "flight_time": float(quality["t_land"][local].item()),
                            }
                        if not bool(valid[local].item()):
                            continue
                        cur_speeds[cid][s].append(float(speeds[local].item()))
                        cur_net_clearances[cid][s].append(float(quality["net_clearance"][local].item()))
                        cur_flight_times[cid][s].append(float(quality["t_land"][local].item()))
                        cur_landings[cid][s].append(quality["land_xy"][local].cpu().tolist())

                term_mask = base.rally_resolved | terminated
                tout_mask = (~term_mask) & truncated
                done_mask = term_mask | tout_mask

                # JSON-only long evaluations must not retain thousands of rendered frames per court.
                any_armed = any(court_armed[i] and (not court_done[i]) for i in range(n_courts))
                need_capture = (
                    not args_cli.skip_video
                    and any_armed
                    and ((step_i % stride == 0) or bool(done_mask.any().item()))
                )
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
                            is_timeout = bool(tout_mask[i].item())
                            if is_timeout and base.hit_count[i].sum().item() == 0 and args_cli.episode_length_s >= 2:
                                raise RuntimeError(f"Untouched opening drop timed out on court {i}; inspect {kit_log}")
                            resolved = (not is_timeout) and loser_phys in (0, 1)
                            if (resolved or is_timeout) and (args_cli.skip_video or len(cur_frames[i]) >= 2):
                                winner_phys = 1 - loser_phys if resolved else -1
                                winner_canon = (0 if winner_phys == v8_side_cpu[i] else 1) if resolved else -1
                                hits = int(base.hit_count[i].sum().item())
                                reason = (
                                    _classify_reason_from_env(base, i, winner_phys, hits)
                                    if resolved
                                    else f"回合超时 ({float(args_cli.episode_length_s):g}s) · 无胜方"
                                )
                                v8_s = v8_side_cpu[i]
                                p0_fell = bool(court_fell[i, v8_s].item())
                                p1_fell = bool(court_fell[i, 1 - v8_s].item())
                                foul = bool(base.serve_height_fault[i].item() or base.double_hit_fault[i].item())
                                out = resolved and (not foul) and bool(base.out_fault[i].item())
                                net = resolved and (not foul) and (not out) and bool(base.net_fault[i].item())
                                onside = resolved and bool(
                                    own_side_landing_loss(
                                        base.shuttle_landed[i : i + 1],
                                        base.rally_loser[i : i + 1],
                                        base.last_hitter[i : i + 1],
                                        torch.tensor([foul or out or net], device=dev),
                                    ).item()
                                )
                                p0_lost = resolved and winner_canon == 1
                                p1_lost = resolved and winner_canon == 0
                                fr = cur_frames[i]
                                spawn_record = cur_spawn[i]
                                server_physical = int(spawn_record["initial_hitter_physical"])
                                serve_record = dict(cur_serve[i])
                                # A high opening contact resolves the rally before just_hit/hit_count advance.
                                if not serve_record["contacted"] and base.serve_contact[i, server_physical].item():
                                    serve_record.update(
                                        contacted=True,
                                        serve_height_fault=bool(base.serve_height_fault[i].item()),
                                        double_hit_fault=bool(base.double_hit_fault[i].item()),
                                        outgoing_speed=float(sh.root_lin_vel_w[i].norm().item()),
                                    )
                                if (
                                    serve_record["contacted"]
                                    and bool(base.double_hit_fault[i].item())
                                    and int(base.hit_count[i, 1 - server_physical].item()) == 0
                                ):
                                    serve_record["double_hit_fault"] = True
                                p0_speeds = cur_speeds[i][v8_s]
                                p1_speeds = cur_speeds[i][1 - v8_s]
                                p0_nets = cur_net_clearances[i][v8_s]
                                p1_nets = cur_net_clearances[i][1 - v8_s]
                                p0_times = cur_flight_times[i][v8_s]
                                p1_times = cur_flight_times[i][1 - v8_s]
                                p0_landings = cur_landings[i][v8_s]
                                p1_landings = cur_landings[i][1 - v8_s]
                                if args_cli.skip_video:
                                    n_bodies = len(body_names)
                                    r0_pos = np.empty((0, n_bodies, 3), dtype=np.float32)
                                    r0_rquat = np.empty((0, 4), dtype=np.float32)
                                    r1_pos = np.empty((0, n_bodies, 3), dtype=np.float32)
                                    r1_rquat = np.empty((0, 4), dtype=np.float32)
                                    sh_pos = np.empty((0, 3), dtype=np.float32)
                                    hits_seq: list[int] = []
                                    f0_seq: list[bool] = []
                                    f1_seq: list[bool] = []
                                else:
                                    r0_pos = np.stack([x[0] for x in fr], axis=0)
                                    r0_rquat = np.stack([x[1] for x in fr], axis=0)
                                    r1_pos = np.stack([x[2] for x in fr], axis=0)
                                    r1_rquat = np.stack([x[3] for x in fr], axis=0)
                                    sh_pos = np.stack([x[4] for x in fr], axis=0)
                                    hits_seq = [x[5] for x in fr]
                                    f0_seq = [x[6] for x in fr]
                                    f1_seq = [x[7] for x in fr]
                                collected.append(
                                    {
                                        "server": cur_server_canon[i],
                                        "winner": winner_canon,
                                        "ended_by_timeout": is_timeout,
                                        "hits": hits,
                                        "spawn_profile": args_cli.spawn_profile,
                                        "server_physical": server_physical,
                                        "server_spawn": spawn_record["poses"][f"side{server_physical}"],
                                        "receiver_spawn": spawn_record["poses"][f"side{1 - server_physical}"],
                                        "serve": serve_record,
                                        "p0_clean_hits": len(p0_speeds),
                                        "p1_clean_hits": len(p1_speeds),
                                        "p0_mean_outgoing_speed": sum(p0_speeds) / max(1, len(p0_speeds)),
                                        "p1_mean_outgoing_speed": sum(p1_speeds) / max(1, len(p1_speeds)),
                                        "p0_mean_net_clearance": sum(p0_nets) / max(1, len(p0_nets)),
                                        "p1_mean_net_clearance": sum(p1_nets) / max(1, len(p1_nets)),
                                        "p0_mean_flight_time": sum(p0_times) / max(1, len(p0_times)),
                                        "p1_mean_flight_time": sum(p1_times) / max(1, len(p1_times)),
                                        "p0_outgoing_speeds": p0_speeds,
                                        "p1_outgoing_speeds": p1_speeds,
                                        "p0_landing_xy": p0_landings,
                                        "p1_landing_xy": p1_landings,
                                        "shf": bool(base.serve_height_fault[i].item()),
                                        "dhf": bool(base.double_hit_fault[i].item()),
                                        "p0_fell": p0_fell,
                                        "p1_fell": p1_fell,
                                        "p0_own_net": p0_lost and (not p0_fell) and net,
                                        "p0_own_out": p0_lost and (not p0_fell) and out,
                                        "p0_own_onside": p0_lost and (not p0_fell) and onside,
                                        "p0_own_foul": p0_lost and (not p0_fell) and foul,
                                        "p1_own_net": p1_lost and (not p1_fell) and net,
                                        "p1_own_out": p1_lost and (not p1_fell) and out,
                                        "p1_own_onside": p1_lost and (not p1_fell) and onside,
                                        "p1_own_foul": p1_lost and (not p1_fell) and foul,
                                        "reason": reason,
                                        "r0_pos": r0_pos,
                                        "r0_rquat": r0_rquat,
                                        "r1_pos": r1_pos,
                                        "r1_rquat": r1_rquat,
                                        "sh_pos": sh_pos,
                                        "hits_seq": hits_seq,
                                        "f0_seq": f0_seq,
                                        "f1_seq": f1_seq,
                                    }
                                )
                                court_done[i] = True
                        cur_frames[i] = []
                        cur_speeds[i] = [[], []]
                        cur_net_clearances[i] = [[], []]
                        cur_flight_times[i] = [[], []]
                        cur_landings[i] = [[], []]
                        cur_serve[i] = _empty_serve()
                        if step_i >= pre_steps and (not court_armed[i]):
                            court_armed[i] = True

                    base._reset_idx(done_ids)
                    court_fell[done_ids] = False
                    # Re-apply the submitted ready stance and selected spawn profile after deferred reset.
                    _apply_cfg_spawn(done_ids)
                    base.scene.write_data_to_sim()
                    base.sim.forward()
                    _snapshot_spawn(done_ids)
                    for cid_t in done_ids:
                        i = int(cid_t.item())
                        cur_server_canon[i] = 0 if int(base.initial_hitter[i].item()) == v8_side_cpu[i] else 1

            sim_s = round(time.perf_counter() - t_sim0, 1)
            rallies = collected[:n_courts]
            check_physics()
            if len(rallies) != n_courts:
                raise RuntimeError(f"{sub}: collected {len(rallies)}/{n_courts} rallies in {sim_s}s")
            sub_dir = out_root / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            frame_keys = {"r0_pos", "r0_rquat", "r1_pos", "r1_rquat", "sh_pos", "hits_seq", "f0_seq", "f1_seq"}
            with (sub_dir / "rally_metrics.jsonl").open("w", encoding="utf-8") as handle:
                for rally_index, rally in enumerate(rallies, start=1):
                    stable_50 = (
                        rally["hits"] >= 50
                        and not rally["shf"]
                        and not rally["dhf"]
                        and not rally["p0_fell"]
                        and not rally["p1_fell"]
                    )
                    record = {key: value for key, value in rally.items() if key not in frame_keys}
                    handle.write(
                        json.dumps({"rally_index": rally_index, "stable_50": stable_50, **record}, ensure_ascii=False)
                        + "\n"
                    )
            mp4_path = sub_dir / fname

            if args_cli.skip_video:
                print(f"[CfgShowcase] {sub}: simulated {len(rallies)} rallies in {sim_s}s; video skipped.", flush=True)
                rstat = {
                    "p0_score": sum(int(r["winner"] == 0) for r in rallies),
                    "p1_score": sum(int(r["winner"] == 1) for r in rallies),
                    "reason_counts": {
                        reason: sum(int(r["reason"] == reason) for r in rallies)
                        for reason in sorted({r["reason"] for r in rallies})
                    },
                    "render_wall_time_s": 0.0,
                    "video_fps": 0,
                    "total_video_frames": 0,
                    "total_video_duration_s": 0.0,
                    "full_video": None,
                }
            else:
                print(f"[CfgShowcase] {sub}: simulated {len(rallies)} rallies in {sim_s}s; rendering video...", flush=True)
                rstat = _render_match_video(
                    rallies, body_names, mp4_path, p0_name, p1_name, args_cli.video_width, args_cli.video_height, fps=25
                )
            hits_list = [r["hits"] for r in rallies]

            def _own_err(r: dict, side: int) -> bool:
                fell = r["p0_fell"] if side == 0 else r["p1_fell"]
                return bool(
                    fell
                    or r[f"p{side}_own_net"]
                    or r[f"p{side}_own_out"]
                    or r[f"p{side}_own_onside"]
                    or r[f"p{side}_own_foul"]
                )

            def _stable_50(r: dict) -> bool:
                return bool(r["hits"] >= 50 and not r["shf"] and not r["dhf"] and not r["p0_fell"] and not r["p1_fell"])

            all_speeds = [speed for r in rallies for side in (0, 1) for speed in r[f"p{side}_outgoing_speeds"]]
            all_landings = [point for r in rallies for side in (0, 1) for point in r[f"p{side}_landing_xy"]]
            long_rally_details = [
                {
                    "rally_index": index,
                    "hits": r["hits"],
                    "stable_50": _stable_50(r),
                    "ended_by_timeout": r["ended_by_timeout"],
                    "reason": r["reason"],
                    "p0_mean_outgoing_speed": r["p0_mean_outgoing_speed"],
                    "p1_mean_outgoing_speed": r["p1_mean_outgoing_speed"],
                    "p0_own_err": _own_err(r, 0),
                    "p1_own_err": _own_err(r, 1),
                }
                for index, r in enumerate(rallies, start=1)
                if r["hits"] >= 50
            ]
            def _serve_clean(r: dict) -> bool:
                serve = r["serve"]
                return bool(
                    serve["contacted"]
                    and serve["clean_legal"]
                    and not serve["serve_height_fault"]
                    and not serve["double_hit_fault"]
                )

            def _spawn_zone(r: dict) -> str:
                spawn = r["server_spawn"]
                sign = 1.0 if r["server_physical"] == 0 else -1.0
                dx = sign * spawn["x"] + 2.55
                y_canon = sign * spawn["y"]
                x_zone = "behind_drop" if dx < -0.40 else ("ahead_drop" if dx > 0.40 else "near_drop_x")
                y_zone = "left" if y_canon < -0.40 else ("right" if y_canon > 0.40 else "center_y")
                return f"{x_zone}/{y_zone}"

            serve_by_zone: dict[str, dict] = {}
            for rally in rallies:
                zone = _spawn_zone(rally)
                stats = serve_by_zone.setdefault(
                    zone, {"rallies": 0, "serve_contacts": 0, "serve_clean": 0, "hits_sum": 0}
                )
                stats["rallies"] += 1
                stats["serve_contacts"] += int(rally["serve"]["contacted"])
                stats["serve_clean"] += int(_serve_clean(rally))
                stats["hits_sum"] += int(rally["hits"])
            for stats in serve_by_zone.values():
                stats["serve_contact_rate"] = stats["serve_contacts"] / stats["rallies"]
                stats["serve_clean_rate"] = stats["serve_clean"] / stats["rallies"]
                stats["avg_hits"] = stats["hits_sum"] / stats["rallies"]
            serve_speeds = [r["serve"]["outgoing_speed"] for r in rallies if r["serve"]["contacted"]]
            summary = {
                "match": sub,
                "p0_name": p0_name,
                "p1_name": p1_name,
                "p0_pt": str(Path(args_cli.p0_pt).resolve()),
                "p1_pt": str(Path(args_cli.p1_pt).resolve()),
                "player_cfg": str(Path(args_cli.player_cfg).resolve()),
                "spawn_profile": args_cli.spawn_profile,
                "robust_spawn_bounds": {
                    "serve_x": list(spawn_robustness.ROBUST_SERVE_SPAWN_X),
                    "serve_y": list(spawn_robustness.ROBUST_SERVE_SPAWN_Y),
                    "serve_yaw": list(spawn_robustness.ROBUST_SERVE_SPAWN_YAW),
                    "receive_x": list(spawn_robustness.ROBUST_RECEIVE_SPAWN_X),
                    "receive_y": list(spawn_robustness.ROBUST_RECEIVE_SPAWN_Y),
                    "receive_yaw": list(spawn_robustness.ROBUST_RECEIVE_SPAWN_YAW),
                },
                "serve_contacts": sum(int(r["serve"]["contacted"]) for r in rallies),
                "serve_contact_rate": sum(int(r["serve"]["contacted"]) for r in rallies) / len(rallies),
                "serve_clean": sum(int(_serve_clean(r)) for r in rallies),
                "serve_clean_rate": sum(int(_serve_clean(r)) for r in rallies) / len(rallies),
                "serve_no_contact": sum(int(not r["serve"]["contacted"]) for r in rallies),
                "serve_opening_height_faults": sum(int(r["serve"]["serve_height_fault"]) for r in rallies),
                "serve_opening_double_hit_faults": sum(int(r["serve"]["double_hit_fault"]) for r in rallies),
                "mean_contacted_serve_speed": sum(serve_speeds) / max(1, len(serve_speeds)),
                "serve_by_spawn_zone": serve_by_zone,
                "cfg_spawn": {
                    "x": list(_CFG_CONSTS["_SPAWN_X"]),
                    "y": list(_CFG_CONSTS["_SPAWN_Y"]),
                    "yaw": list(_CFG_CONSTS["_SPAWN_YAW"]),
                    "root_z": _CFG_CONSTS["_READY_ROOT_Z"],
                    "pitch_rad": _CFG_CONSTS["_READY_PITCH_RAD"],
                },
                "seed": m_seed,
                "episode_length_s": float(args_cli.episode_length_s),
                "max_control_steps": int(args_cli.max_steps),
                "sim_wall_time_s": sim_s,
                "avg_hits_per_rally": round(sum(hits_list) / max(1, len(hits_list)), 2),
                "max_hits_in_rally": max(hits_list) if hits_list else 0,
                "rallies_ge_4_hits": sum(1 for h in hits_list if h >= 4),
                "rallies_ge_20_hits": sum(1 for h in hits_list if h >= 20),
                "rallies_ge_30_hits": sum(1 for h in hits_list if h >= 30),
                "rallies_ge_40_hits": sum(1 for h in hits_list if h >= 40),
                "rallies_ge_50_hits": sum(1 for h in hits_list if h >= 50),
                "rallies_ge_50_stable": sum(1 for r in rallies if _stable_50(r)),
                "timeout_rallies": sum(1 for r in rallies if r["ended_by_timeout"]),
                "timeout_rallies_ge_50": sum(1 for r in rallies if r["ended_by_timeout"] and r["hits"] >= 50),
                "target_50_hit_achieved": any(h >= 50 for h in hits_list),
                "target_50_hit_stable_achieved": any(_stable_50(r) for r in rallies),
                "rallies_ge_50_detail": long_rally_details,
                "total_clean_hits": len(all_speeds),
                "mean_clean_outgoing_speed": sum(all_speeds) / max(1, len(all_speeds)),
                "landing_coordinate_frame": "per-hitter canonical opponent court x>0; deterministic ballistic rollout from actual post-contact state",
                "mean_landing_sideline_margin": sum(_COURT.singles_half_width - abs(p[1]) for p in all_landings) / max(1, len(all_landings)),
                "mean_landing_baseline_margin": sum(_COURT.half_length - abs(p[0]) for p in all_landings) / max(1, len(all_landings)),
                "rally_metrics_file": str((sub_dir / "rally_metrics.jsonl").resolve()),
                "p0_falls": sum(1 for r in rallies if r["p0_fell"]),
                "p1_falls": sum(1 for r in rallies if r["p1_fell"]),
                "p0_own_err": sum(1 for r in rallies if _own_err(r, 0)),
                "p1_own_err": sum(1 for r in rallies if _own_err(r, 1)),
                "p0_own_net": sum(1 for r in rallies if r["p0_own_net"]),
                "p1_own_net": sum(1 for r in rallies if r["p1_own_net"]),
                "p0_own_out": sum(1 for r in rallies if r["p0_own_out"]),
                "p1_own_out": sum(1 for r in rallies if r["p1_own_out"]),
                "p0_own_onside": sum(1 for r in rallies if r["p0_own_onside"]),
                "p1_own_onside": sum(1 for r in rallies if r["p1_own_onside"]),
                "total_serve_height_faults": sum(1 for r in rallies if r["shf"]),
                "total_double_hit_faults": sum(1 for r in rallies if r["dhf"]),
                **rstat,
            }
            (sub_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            if not args_cli.skip_video:
                shutil.copy2(mp4_path, out_root / fname)
                if mirror_dir:
                    shutil.copy2(mp4_path, mirror_dir / fname)
            all_summaries[sub] = summary
            (out_root / "all_summaries.json").write_text(
                json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            output_target = sub_dir / "summary.json" if args_cli.skip_video else out_root / fname
            print(
                f"[CfgShowcase] DONE {sub}: score={summary['p0_score']}:{summary['p1_score']} | "
                f"ownErr p0={summary['p0_own_err']} p1={summary['p1_own_err']} /{len(rallies)} "
                f"(p0 net={summary['p0_own_net']},out={summary['p0_own_out']},own={summary['p0_own_onside']},fall={summary['p0_falls']} | "
                f"p1 net={summary['p1_own_net']},out={summary['p1_own_out']},own={summary['p1_own_onside']},fall={summary['p1_falls']}) | "
                f"avg_hits={summary['avg_hits_per_rally']} max={summary['max_hits_in_rally']} "
                f"spawn={summary['spawn_profile']} serve={summary['serve_clean']}/{summary['serve_contacts']}contact "
                f"({summary['serve_clean_rate']:.1%} clean) "
                f"ge50={summary['rallies_ge_50_hits']}/{summary['rallies_ge_50_stable']}stable "
                f"speed={summary['mean_clean_outgoing_speed']:.2f}m/s | "
                f"dur={summary['total_video_duration_s']}s (render={summary['render_wall_time_s']}s) -> {output_target}",
                flush=True,
            )

        (out_root / "all_summaries.json").write_text(
            json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[CfgShowcase] ALL REQUESTED SELF-PLAY EVALUATIONS COMPLETE!", flush=True)
    finally:
        log_reader.close()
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
    if rc == 0:
        simulation_app.close()
    os._exit(rc)
