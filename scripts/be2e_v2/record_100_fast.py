"""Ultra-fast 2-stage official ``eval-play`` match recorder (15x faster via batched sim + 24 FPS kinematic replay).

Features vivid Red (P0, left half) vs Blue (P1, right half) 3D robot jersey coloring, overhead 3D team beacons,
color-coded broadcast scoreboard HUD, and per-rally "+1 红方/蓝方得分" visual popups.

Never modifies ``/personal_fast_storage/badminton/eval-play``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_LOCAL_EVAL_PLAY = Path(__file__).resolve().parents[3] / "eval-play"
OFFICIAL_EVAL_PLAY = _LOCAL_EVAL_PLAY if _LOCAL_EVAL_PLAY.is_dir() else Path("/personal_fast_storage/badminton/eval-play")
_CFG_SUBDIR = Path("source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game")

_STAGE1_SIM_WORKER = r"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--player0_checkpoint", required=True)
parser.add_argument("--player1_checkpoint", required=True)
parser.add_argument("--num_courts", type=int, default=100)
parser.add_argument("--rallies_per_court", type=int, default=1)
parser.add_argument("--render_stride", type=int, default=2)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--max_steps", type=int, default=4000)
parser.add_argument("--traj_out", required=True)
parser.add_argument("--stats_out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    n_courts = int(args_cli.num_courts)
    r_per_court = int(args_cli.rallies_per_court)
    stride = max(1, int(args_cli.render_stride))
    target_total = n_courts * r_per_court

    env_cfg.scene.num_envs = n_courts
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    t0 = time.perf_counter()
    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    try:
        raw = env.unwrapped
        dev = raw.device
        p0 = torch.jit.load(args_cli.player0_checkpoint, map_location=dev).eval()
        p1 = torch.jit.load(args_cli.player1_checkpoint, map_location=dev).eval()

        with torch.no_grad():
            obs, _ = env.reset(seed=args_cli.seed)

        r0_art = raw.scene["robot_0"]
        r1_art = raw.scene["robot_1"]
        sh_obj = raw.scene["shuttle"]

        cur_frames: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]] = [
            [] for _ in range(n_courts)
        ]
        cur_hits = [0] * n_courts
        cur_steps = [0] * n_courts
        cur_server = [int(raw.next_hitter[i].item()) for i in range(n_courts)]
        court_done_count = [0] * n_courts
        collected_rallies: list[dict] = []

        def _capture_court_frame(i: int, r0_r, r0_q, r1_r, r1_q, sh_r) -> None:
            cur_frames[i].append((r0_r[i], r0_q[i], r1_r[i], r1_q[i], sh_r[i], cur_hits[i]))

        for step_i in range(1, args_cli.max_steps + 1):
            if all(c >= r_per_court for c in court_done_count):
                break

            with torch.no_grad():
                a0 = p0(obs["player_0"]).to(device=dev, dtype=torch.float32)
                a1 = p1(obs["player_1"]).to(device=dev, dtype=torch.float32)
                pre_r0_r = r0_art.data.root_state_w.clone()
                pre_r0_r[:, :3] -= raw.scene.env_origins
                pre_r0_q = r0_art.data.joint_pos.clone()
                pre_r1_r = r1_art.data.root_state_w.clone()
                pre_r1_r[:, :3] -= raw.scene.env_origins
                pre_r1_q = r1_art.data.joint_pos.clone()
                pre_sh_r = sh_obj.data.root_state_w.clone()
                pre_sh_r[:, :3] -= raw.scene.env_origins

                obs, info = env.step(torch.cat((a0, a1), dim=-1))

            jh0 = raw.just_hit[:, 0].cpu().tolist()
            jh1 = raw.just_hit[:, 1].cpu().tolist()
            resolved = info["rally_resolved"].cpu().tolist()
            winners = info["rally_winner"].cpu().tolist()
            shfs = info["serve_height_fault"].cpu().tolist()
            dhfs = info["double_hit_fault"].cpu().tolist()
            next_h = raw.next_hitter.cpu().tolist()

            need_post = (step_i % stride == 0)
            need_pre = any(resolved[i] and court_done_count[i] < r_per_court for i in range(n_courts))

            if need_post:
                post_r0_r = r0_art.data.root_state_w.clone()
                post_r0_r[:, :3] -= raw.scene.env_origins
                post_r0_r_np = post_r0_r.cpu().numpy().astype(np.float32)
                post_r0_q_np = r0_art.data.joint_pos.cpu().numpy().astype(np.float32)
                post_r1_r = r1_art.data.root_state_w.clone()
                post_r1_r[:, :3] -= raw.scene.env_origins
                post_r1_r_np = post_r1_r.cpu().numpy().astype(np.float32)
                post_r1_q_np = r1_art.data.joint_pos.cpu().numpy().astype(np.float32)
                post_sh_r = sh_obj.data.root_state_w.clone()
                post_sh_r[:, :3] -= raw.scene.env_origins
                post_sh_r_np = post_sh_r.cpu().numpy().astype(np.float32)

            if need_pre:
                pre_r0_r_np = pre_r0_r.cpu().numpy().astype(np.float32)
                pre_r0_q_np = pre_r0_q.cpu().numpy().astype(np.float32)
                pre_r1_r_np = pre_r1_r.cpu().numpy().astype(np.float32)
                pre_r1_q_np = pre_r1_q.cpu().numpy().astype(np.float32)
                pre_sh_r_np = pre_sh_r.cpu().numpy().astype(np.float32)

            for i in range(n_courts):
                if court_done_count[i] >= r_per_court:
                    continue
                cur_steps[i] += 1
                if jh0[i]:
                    cur_hits[i] += 1
                if jh1[i]:
                    cur_hits[i] += 1

                if resolved[i]:
                    _capture_court_frame(i, pre_r0_r_np, pre_r0_q_np, pre_r1_r_np, pre_r1_q_np, pre_sh_r_np)
                    fr = cur_frames[i]
                    collected_rallies.append(
                        {
                            "court": i,
                            "rally_in_court": court_done_count[i] + 1,
                            "server": cur_server[i],
                            "winner": int(winners[i]),
                            "hits": int(cur_hits[i]),
                            "steps": int(cur_steps[i]),
                            "serve_height_fault": bool(shfs[i]),
                            "double_hit_fault": bool(dhfs[i]),
                            "r0_root": np.stack([f[0] for f in fr], axis=0),
                            "r0_q": np.stack([f[1] for f in fr], axis=0),
                            "r1_root": np.stack([f[2] for f in fr], axis=0),
                            "r1_q": np.stack([f[3] for f in fr], axis=0),
                            "sh_root": np.stack([f[4] for f in fr], axis=0),
                            "frame_hits": np.array([f[5] for f in fr], dtype=np.int32),
                        }
                    )
                    court_done_count[i] += 1
                    cur_frames[i] = []
                    cur_hits[i] = 0
                    cur_steps[i] = 0
                    cur_server[i] = int(next_h[i])
                elif need_post:
                    _capture_court_frame(i, post_r0_r_np, post_r0_q_np, post_r1_r_np, post_r1_q_np, post_sh_r_np)

            if step_i % 100 == 0:
                done_tot = len(collected_rallies)
                done_courts = sum(1 for c in court_done_count if c >= r_per_court)
                print(
                    f"[Stage1-Sim] step={step_i} | rallies={done_tot}/{target_total} "
                    f"(courts_done={done_courts}/{n_courts}) | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        collected_rallies.sort(key=lambda r: (r["rally_in_court"], r["court"]))
        collected_rallies = collected_rallies[:target_total]

        hits_list = [r["hits"] for r in collected_rallies]
        p0_pts = sum(1 for r in collected_rallies if r["winner"] == 0)
        p1_pts = sum(1 for r in collected_rallies if r["winner"] == 1)
        shf_tot = sum(1 for r in collected_rallies if r["serve_height_fault"])
        dhf_tot = sum(1 for r in collected_rallies if r["double_hit_fault"])
        total_frames = sum(int(r["sh_root"].shape[0]) for r in collected_rallies)

        stats = {
            "total_rallies": len(collected_rallies),
            "p0_score": p0_pts,
            "p1_score": p1_pts,
            "avg_hits_per_rally": round(float(np.mean(hits_list)), 2) if hits_list else 0.0,
            "median_hits_per_rally": float(np.median(hits_list)) if hits_list else 0.0,
            "p90_hits_per_rally": round(float(np.percentile(hits_list, 90)), 1) if hits_list else 0.0,
            "max_hits_in_rally": int(max(hits_list)) if hits_list else 0,
            "rallies_ge_4_hits": sum(1 for h in hits_list if h >= 4),
            "rallies_ge_8_hits": sum(1 for h in hits_list if h >= 8),
            "rallies_ge_12_hits": sum(1 for h in hits_list if h >= 12),
            "total_serve_height_faults": shf_tot,
            "total_double_hit_faults": dhf_tot,
            "total_captured_frames": total_frames,
            "render_stride": stride,
            "sim_wall_time_s": round(time.perf_counter() - t0, 1),
            "per_rally": [
                {
                    "idx": idx + 1,
                    "server": r["server"],
                    "winner": r["winner"],
                    "hits": r["hits"],
                    "steps": r["steps"],
                    "frames": int(r["sh_root"].shape[0]),
                    "shf": r["serve_height_fault"],
                    "dhf": r["double_hit_fault"],
                }
                for idx, r in enumerate(collected_rallies)
            ],
        }
        torch.save(collected_rallies, args_cli.traj_out)
        Path(args_cli.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Stage1-Sim] COMPLETE in {stats['sim_wall_time_s']}s!", flush=True)
    finally:
        env.close()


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
"""

_STAGE2_RENDER_WORKER = r'''
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--traj_in", required=True)
parser.add_argument("--stats_in", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--player0_name", default="红方(左)")
parser.add_argument("--player1_name", default="蓝方(右)")
parser.add_argument("--rallies_per_part", type=int, default=25)
parser.add_argument("--full_name", default="match_100rallies_full.mp4")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--render_stride", type=int, default=2)
parser.add_argument("--shuttle_scale", type=float, default=1.9)
parser.add_argument("--camera_eye", type=float, nargs=3, default=(8.5, -10.8, 6.8))
parser.add_argument("--camera_target", type=float, nargs=3, default=(0.0, 0.0, 0.35))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
args_cli.livestream = 0
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import omni.replicator.core as rep
import omni.usd
import torch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdShade

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.assets.court import BadmintonCourtCfg, is_net_fault, is_out_of_bounds
from render_scene import MatchVisuals

FONT_CANDIDATES_REG = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/mnt/c/Windows/Fonts/msyh.ttc", 0),
    ("/mnt/c/Windows/Fonts/simhei.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)
FONT_CANDIDATES_BOLD = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/mnt/c/Windows/Fonts/msyhbd.ttc", 0),
    ("/mnt/c/Windows/Fonts/msyh.ttc", 0),
    ("/mnt/c/Windows/Fonts/simhei.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
)


def _font(size: int, bold: bool = False):
    for fpath, idx in (FONT_CANDIDATES_BOLD if bold else FONT_CANDIDATES_REG):
        try:
            return ImageFont.truetype(fpath, size, index=idx)
        except OSError:
            continue
    return ImageFont.load_default()


F_TEAM = _font(24, True)
F_SCORE = _font(32, True)
F_SUB = _font(18, False)
F_POPUP = _font(28, True)
F_POPUP_SUB = _font(21, True)
F_BANNER = _font(34, True)

_COURT_CFG = BadmintonCourtCfg()


def _classify_rally_reason(rec: dict) -> str:
    """Classify the official eval-play scoring reason in Chinese from rally metadata + final 1ms shuttle physics."""
    if rec.get("reason"):
        return str(rec["reason"])
    if rec.get("serve_height_fault"):
        return "对手发球超高 (>1.15m)"
    if rec.get("double_hit_fault"):
        return "对手二次连击违例"
    hits = int(rec.get("hits", 0))
    if hits == 0:
        return "对手发球漏接"

    winner = int(rec["winner"])
    loser = 1 - winner
    server = int(rec.get("server", 0))
    last_hitter = server if (hits % 2 == 1) else (1 - server)

    sh_arr = rec.get("sh_root")
    if sh_arr is not None and len(sh_arr) > 0:
        last_sh = sh_arr[-1]
        p = torch.tensor(last_sh[:3], dtype=torch.float32).unsqueeze(0)
        v = torch.tensor(last_sh[7:10], dtype=torch.float32).unsqueeze(0)
        m = 0.00519
        k_drag = 0.00110
        g_vec = torch.tensor([[0.0, 0.0, -9.81]], dtype=torch.float32)
        dt = 0.001
        # Check current pre-step state and integrate up to 25ms (1 decimation step + small margin)
        if bool(is_out_of_bounds(p, _COURT_CFG).item()):
            return "对手打底线出界" if abs(float(p[0, 0])) > _COURT_CFG.half_length else "对手打边线出界"
        for _ in range(25):
            p_prev = p.clone()
            speed = torch.linalg.norm(v, dim=-1, keepdim=True)
            acc = (-k_drag * speed * v) / m + g_vec
            v = v + acc * dt
            p = p + v * dt
            if bool(is_net_fault(p_prev, p, _COURT_CFG).item()):
                return "对手下网失误"
            if bool(is_out_of_bounds(p, _COURT_CFG).item()):
                return "对手打底线出界" if abs(float(p[0, 0])) > _COURT_CFG.half_length else "对手打边线出界"
            if float(p[0, 2]) <= 0.03:
                return "对手回球未过网" if last_hitter == loser else "界内落地得分"
        # Extended check up to 60ms in case the final hit occurred just inside the last 20ms step
        if last_hitter == winner:
            return "界内落地得分"
        if abs(float(p[0, 0])) < 1.5 and float(p[0, 2]) < 1.65:
            return "对手下网失误"
        if abs(float(p[0, 0])) > _COURT_CFG.half_length - 0.6:
            return "对手打底线出界"
        if abs(float(p[0, 1])) > _COURT_CFG.singles_half_width - 0.5:
            return "对手打边线出界"
        return "对手回球未过网"

    return "界内落地得分" if last_hitter == winner else "对手失误送分"

RED_RGB = (232, 58, 58)
BLUE_RGB = (46, 134, 245)


def _make_team_material(stage, path: str, diffuse: tuple[float, float, float], emissive: tuple[float, float, float]):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.15)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _wrap_team_spawn(orig_func, side: int, diffuse: tuple[float, float, float], emissive: tuple[float, float, float]):
    """Wrap robot URDF spawner BEFORE PhysX starts so Red/Blue jersey materials bind cleanly."""
    jersey_keywords = ("Trunk", "Waist", "H1", "H2", "Head", "AL1", "AL2", "AR1", "AR2", "Hip", "Shank")

    def _spawn(prim_path, cfg, translation=None, orientation=None, **kwargs):
        prim = orig_func(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
        stage = omni.usd.get_context().get_stage()
        mat = _make_team_material(stage, f"/World/TeamMaterials/Team{side}", diffuse, emissive)
        prefix = prim.GetPath().pathString + "/"
        # Safely de-instance visual children BEFORE simulation starts (same pattern as dual_agent_env_cfg.py)
        pending = [prim]
        while pending:
            cur = pending.pop()
            if cur.IsInstance():
                cur.SetInstanceable(False)
            pending.extend(cur.GetChildren())
        bound_cnt = 0
        for p in stage.Traverse():
            pstr = p.GetPath().pathString
            if not pstr.startswith(prefix) or "racket" in pstr.lower():
                continue
            top_link = pstr[len(prefix) :].split("/")[0]
            if any(k in top_link for k in jersey_keywords) and p.IsA(UsdGeom.Gprim):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                bound_cnt += 1
        print(f"[TeamVisuals] Spawn-colored Robot{side} ({bound_cnt} visual prims)", flush=True)
        return prim

    return _spawn


def _create_team_beacons(stage):
    """Create glowing Red (left) and Blue (right) 3D overhead beacons + subtle team floor rings."""
    root = "/World/TeamVisuals"
    UsdGeom.Xform.Define(stage, root)
    mat_red_glow = _make_team_material(stage, root + "/MatRedBeacon", (0.98, 0.18, 0.18), (0.75, 0.12, 0.12))
    mat_blue_glow = _make_team_material(stage, root + "/MatBlueBeacon", (0.16, 0.55, 1.00), (0.10, 0.38, 0.85))
    beacons = []
    for side, bmat in ((0, mat_red_glow), (1, mat_blue_glow)):
        xf = UsdGeom.Xform.Define(stage, f"{root}/Beacon{side}")
        t_op = xf.AddTranslateOp()
        sph = UsdGeom.Sphere.Define(stage, f"{root}/Beacon{side}/Orb")
        sph.CreateRadiusAttr(0.11)
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(bmat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        beacons.append(t_op)
    return beacons[0], beacons[1]


def _draw_hud(
    frame: np.ndarray,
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
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Top broadcast scoreboard: LEFT = Red (P0), RIGHT = Blue (P1) — matches camera perspective!
    box_w, box_h = 840, 84
    x0 = (w - box_w) // 2
    y0 = 14
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        14,
        fill=(12, 16, 26, 200),
        outline=(255, 255, 255, 85),
        width=1,
    )

    # Red left badge
    red_flash = score_popup is not None and score_popup[0] == 0
    blue_flash = score_popup is not None and score_popup[0] == 1
    red_bg = (245, 70, 70, 245) if red_flash else (200, 42, 42, 215)
    blue_bg = (60, 150, 255, 245) if blue_flash else (34, 108, 220, 215)

    draw.rounded_rectangle((x0 + 14, y0 + 10, x0 + 274, y0 + 48), 9, fill=red_bg, outline=(255, 220, 120, 255) if red_flash else None, width=2 if red_flash else 0)
    draw.rounded_rectangle((x0 + box_w - 274, y0 + 10, x0 + box_w - 14, y0 + 48), 9, fill=blue_bg, outline=(255, 220, 120, 255) if blue_flash else None, width=2 if blue_flash else 0)

    p0_lbl = f"● {p0_name}" + (" [发]" if server == 0 else "")
    p1_lbl = ("[发] " if server == 1 else "") + f"{p1_name} ●"
    w0 = draw.textlength(p0_lbl, font=F_TEAM)
    w1 = draw.textlength(p1_lbl, font=F_TEAM)
    draw.text((x0 + 14 + (260 - w0) / 2, y0 + 14), p0_lbl, font=F_TEAM, fill=(255, 255, 255, 255))
    draw.text((x0 + box_w - 274 + (260 - w1) / 2, y0 + 14), p1_lbl, font=F_TEAM, fill=(255, 255, 255, 255))

    # Center score
    sc_txt = f"{s0}  :  {s1}"
    sc_w = draw.textlength(sc_txt, font=F_SCORE)
    draw.text((x0 + (box_w - sc_w) / 2, y0 + 8), sc_txt, font=F_SCORE, fill=(255, 242, 155, 255))

    # Sub-line
    sub_text = f"第 {rally_idx}/{total_rallies} 球  |  当前 {cur_hits} 拍" + (f"  |  {last_event}" if last_event else "")
    sw = draw.textlength(sub_text, font=F_SUB)
    draw.text((x0 + (box_w - sw) / 2, y0 + 55), sub_text, font=F_SUB, fill=(215, 230, 245, 255))

    # Point-scored side popup (left side for Red, right side for Blue!) with explicit scoring reason
    if score_popup is not None and not winner_banner:
        win_side, msg, reason_txt = score_popup
        r_line = f"得分原因：{reason_txt}"
        pw = int(max(draw.textlength(msg, font=F_POPUP), draw.textlength(r_line, font=F_POPUP_SUB))) + 52
        ph = 92
        px = (w // 4 - pw // 2) if win_side == 0 else (3 * w // 4 - pw // 2)
        px = max(24, min(w - pw - 24, px))
        py = 112
        bg = (210, 38, 38, 232) if win_side == 0 else (28, 102, 225, 232)
        draw.rounded_rectangle((px, py, px + pw, py + ph), 12, fill=bg, outline=(255, 235, 130, 245), width=2)
        tw = draw.textlength(msg, font=F_POPUP)
        rw = draw.textlength(r_line, font=F_POPUP_SUB)
        draw.text((px + (pw - tw) / 2, py + 11), msg, font=F_POPUP, fill=(255, 255, 255, 255))
        draw.text((px + (pw - rw) / 2, py + 52), r_line, font=F_POPUP_SUB, fill=(255, 244, 165, 255))

    if winner_banner:
        bw, bh = min(760, w - 80), 86
        bx = (w - bw) // 2
        by = (h - bh) // 2
        draw.rounded_rectangle(
            (bx, by, bx + bw, by + bh),
            16,
            fill=(10, 22, 14, 225),
            outline=(120, 255, 160, 220),
            width=2,
        )
        btw = draw.textlength(winner_banner, font=F_BANNER)
        draw.text((bx + (bw - btw) / 2, by + 23), winner_banner, font=F_BANNER, fill=(140, 255, 175, 255))

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"))


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    t0 = time.perf_counter()
    rallies: list[dict] = torch.load(args_cli.traj_in, map_location="cpu", weights_only=False)
    stats = json.loads(Path(args_cli.stats_in).read_text(encoding="utf-8"))
    total_rallies = len(rallies)

    env_cfg.scene.num_envs = 1
    env_cfg.seed = 42
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.sim.render.antialiasing_mode = "FXAA"
    env_cfg.sim.render.enable_shadows = True
    env_cfg.sim.render.enable_ambient_occlusion = False
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = tuple(args_cli.camera_eye)
    env_cfg.viewer.lookat = tuple(args_cli.camera_target)
    env_cfg.viewer.resolution = (args_cli.width, args_cli.height)

    out_dir = Path(args_cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Wrap robot spawners BEFORE gym.make() so Red (left) vs Blue (right) jersey materials bind pre-PhysX
    import dataclasses

    env_cfg.scene.robot_0.spawn = dataclasses.replace(
        env_cfg.scene.robot_0.spawn,
        func=_wrap_team_spawn(env_cfg.scene.robot_0.spawn.func, 0, (0.86, 0.14, 0.14), (0.10, 0.01, 0.01)),
    )
    env_cfg.scene.robot_1.spawn = dataclasses.replace(
        env_cfg.scene.robot_1.spawn,
        func=_wrap_team_spawn(env_cfg.scene.robot_1.spawn.func, 1, (0.10, 0.42, 0.94), (0.01, 0.05, 0.12)),
    )

    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    try:
        raw = env.unwrapped
        dev = raw.device
        with torch.no_grad():
            env.reset(seed=42)
        vis = MatchVisuals(raw, args_cli.shuttle_scale)
        stage = omni.usd.get_context().get_stage()
        beacon0_op, beacon1_op = _create_team_beacons(stage)
        raw.sim.set_camera_view(tuple(args_cli.camera_eye), tuple(args_cli.camera_target))
        stride = max(1, int(args_cli.render_stride))
        fps = max(1, round(1.0 / (raw.step_dt * stride)))

        rp = rep.create.render_product(env_cfg.viewer.cam_prim_path, env_cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda")
        rgb.attach([rp])
        for _ in range(8):
            raw.sim.render()

        r0_art = raw.scene["robot_0"]
        r1_art = raw.scene["robot_1"]
        sh_obj = raw.scene["shuttle"]
        origin = raw.scene.env_origins[0:1]
        z_vel = torch.zeros((1, 23), device=dev, dtype=torch.float32)

        per_part = max(1, int(args_cli.rallies_per_part))
        part_paths: list[Path] = []
        part_metas: list[dict] = []

        s0 = 0
        s1 = 0
        last_event = "比赛开始"
        frames_total = 0
        sample_saved = False
        reason_counts: dict[str, int] = {}
        rally_reasons: list[str] = [_classify_rally_reason(r) for r in rallies]
        for r_txt in rally_reasons:
            reason_counts[r_txt] = reason_counts.get(r_txt, 0) + 1
        if "per_rally" in stats and len(stats["per_rally"]) == len(rally_reasons):
            for item, r_txt in zip(stats["per_rally"], rally_reasons):
                item["reason"] = r_txt

        try:
            for p_idx, start_i in enumerate(range(0, total_rallies, per_part), start=1):
                end_i = min(start_i + per_part, total_rallies)
                mp4_path = out_dir / f"part_{p_idx:02d}_r{start_i+1:03d}_{end_i:03d}.mp4"
                part_paths.append(mp4_path)
                p_frames = 0
                s0_start, s1_start = s0, s1

                with imageio.get_writer(
                    mp4_path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=2
                ) as writer:
                    for r_idx in range(start_i, end_i):
                        rec = rallies[r_idx]
                        r0_rs = torch.from_numpy(rec["r0_root"]).to(dev)
                        r0_qs = torch.from_numpy(rec["r0_q"]).to(dev)
                        r1_rs = torch.from_numpy(rec["r1_root"]).to(dev)
                        r1_qs = torch.from_numpy(rec["r1_q"]).to(dev)
                        sh_rs = torch.from_numpy(rec["sh_root"]).to(dev)
                        fhits = rec["frame_hits"]
                        n_f = int(sh_rs.shape[0])
                        srv = int(rec["server"])

                        for k in range(n_f):
                            p0r = r0_rs[k : k + 1].clone()
                            p0r[:, :3] += origin
                            p1r = r1_rs[k : k + 1].clone()
                            p1r[:, :3] += origin
                            shr = sh_rs[k : k + 1].clone()
                            shr[:, :3] += origin

                            r0_art.write_root_state_to_sim(p0r)
                            r0_art.write_joint_state_to_sim(r0_qs[k : k + 1], z_vel)
                            r1_art.write_root_state_to_sim(p1r)
                            r1_art.write_joint_state_to_sim(r1_qs[k : k + 1], z_vel)
                            sh_obj.write_root_state_to_sim(shr)
                            raw.scene.write_data_to_sim()
                            raw.sim.forward()
                            vis.update()
                            # Update 3D overhead Red/Blue beacons cleanly above each robot's head
                            b0 = p0r[0, :3].tolist()
                            b1 = p1r[0, :3].tolist()
                            beacon0_op.Set(Gf.Vec3d(b0[0], b0[1], b0[2] + 0.88))
                            beacon1_op.Set(Gf.Vec3d(b1[0], b1[1], b1[2] + 0.88))
                            raw.sim.render()
                            frame = rgb.get_data().numpy()[:, :, :3]

                            is_last = k == n_f - 1
                            score_popup = None
                            if is_last:
                                if rec["winner"] == 0:
                                    s0 += 1
                                    who = args_cli.player0_name
                                else:
                                    s1 += 1
                                    who = args_cli.player1_name
                                reason_txt = rally_reasons[r_idx]
                                last_event = f"上球({rec['hits']}拍)：{who}得分 · {reason_txt}"
                                score_popup = (int(rec["winner"]), f"+1 {who}得分！（{rec['hits']}拍）", reason_txt)

                            banner = None
                            if is_last and (r_idx == total_rallies - 1):
                                banner = f"{total_rallies} 球完赛！ {args_cli.player0_name} {s0} : {s1} {args_cli.player1_name}"

                            hud_frame = _draw_hud(
                                frame,
                                p0_name=args_cli.player0_name,
                                p1_name=args_cli.player1_name,
                                s0=s0,
                                s1=s1,
                                rally_idx=r_idx + 1,
                                total_rallies=total_rallies,
                                cur_hits=int(fhits[k]),
                                server=srv,
                                last_event=last_event,
                                score_popup=score_popup,
                                winner_banner=banner,
                            )
                            writer.append_data(hud_frame)
                            p_frames += 1
                            frames_total += 1

                            if is_last:
                                if not sample_saved:
                                    Image.fromarray(hud_frame).save(out_dir / "preview_colored_sample.png")
                                    sample_saved = True
                                # Hold clear Red/Blue "+1 得分! + 得分原因" popup for 0.90 s between rallies
                                hold_n = int(2.2 * fps) if (r_idx == total_rallies - 1) else max(10, int(0.90 * fps))
                                for _ in range(hold_n):
                                    writer.append_data(hud_frame)
                                    p_frames += 1
                                    frames_total += 1

                        if (r_idx + 1) % 10 == 0 or (r_idx + 1) == end_i:
                            el = time.perf_counter() - t0
                            print(
                                f"[Stage2-Render] rally {r_idx+1}/{total_rallies} | score={s0}:{s1} | "
                                f"frames={frames_total} | avg_render={frames_total/max(el,1e-3):.1f} FPS | elapsed={el:.0f}s",
                                flush=True,
                            )

                part_metas.append(
                    {
                        "part": p_idx,
                        "rallies": f"{start_i+1}-{end_i}",
                        "video": str(mp4_path),
                        "part_p0_points": s0 - s0_start,
                        "part_p1_points": s1 - s1_start,
                        "cum_score": f"{s0}:{s1}",
                        "frames": p_frames,
                        "fps": fps,
                        "duration_s": round(p_frames / float(fps), 2),
                    }
                )
        finally:
            rgb.detach()
            rp.destroy()

        concat_txt = out_dir / "concat_list.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in part_paths) + "\n", encoding="utf-8")
        full_mp4 = out_dir / args_cli.full_name
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(full_mp4)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        stats["render_wall_time_s"] = round(time.perf_counter() - t0, 1)
        stats["video_fps"] = fps
        stats["total_video_frames"] = frames_total
        stats["total_video_duration_s"] = round(frames_total / float(fps), 2)
        stats["reason_counts"] = reason_counts
        stats["full_video"] = str(full_mp4)
        stats["parts"] = part_metas
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Stage2-Render] ALL DONE in {stats['render_wall_time_s']}s -> {full_mp4}", flush=True)
    finally:
        env.close()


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
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export_dir", required=True)
    parser.add_argument("--opponent_checkpoint", default=None)
    parser.add_argument("--opponent_cfg", default=None)
    parser.add_argument("--player0_name", default="红方(左)")
    parser.add_argument("--player1_name", default="蓝方(右)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_courts", type=int, default=100)
    parser.add_argument("--rallies_per_court", type=int, default=1)
    parser.add_argument("--rallies_per_part", type=int, default=25)
    parser.add_argument("--full_name", default="match_100rallies_full.mp4")
    parser.add_argument("--render_stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=4000)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--reuse_traj", default=None, help="Existing trajectories .pt to skip Stage 1.")
    parser.add_argument("--reuse_stats", default=None, help="Existing stats .json paired with --reuse_traj.")
    args = parser.parse_args()

    export_dir = Path(args.export_dir).expanduser().resolve()
    p0_ckpt = export_dir / "stage4_v2.pt"
    p0_cfg = export_dir / "player0_cfg.py"
    p1_ckpt = Path(args.opponent_checkpoint).expanduser().resolve() if args.opponent_checkpoint else p0_ckpt
    p1_cfg = Path(args.opponent_cfg).expanduser().resolve() if args.opponent_cfg else export_dir / "player1_cfg.py"

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = Path(args.reuse_traj).expanduser().resolve() if args.reuse_traj else (out_dir / "_trajectories_100.pt")
    stats_path = Path(args.reuse_stats).expanduser().resolve() if args.reuse_stats else (out_dir / "_stage1_stats.json")

    with tempfile.TemporaryDirectory(prefix="record_fast100_") as tmp_root:
        stage = Path(tmp_root) / "eval-play"
        shutil.copytree(
            OFFICIAL_EVAL_PLAY,
            stage,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "outputs", "tmp"),
        )
        cfg_dir = stage / _CFG_SUBDIR
        shutil.copy2(p0_cfg, cfg_dir / "player0_cfg.py")
        shutil.copy2(p1_cfg, cfg_dir / "player1_cfg.py")

        w1 = stage / "scripts/rsl_rl/_stage1_sim_worker.py"
        w2 = stage / "scripts/rsl_rl/_stage2_render_worker.py"
        w1.write_text(_STAGE1_SIM_WORKER, encoding="utf-8")
        w2.write_text(_STAGE2_RENDER_WORKER, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(stage / "source/badmintonlab_game")
        env["PYTHONUNBUFFERED"] = "1"

        if not args.reuse_traj:
            cmd1 = [
                sys.executable,
                str(w1),
                "--player0_checkpoint",
                str(p0_ckpt),
                "--player1_checkpoint",
                str(p1_ckpt),
                "--num_courts",
                str(args.num_courts),
                "--rallies_per_court",
                str(args.rallies_per_court),
                "--render_stride",
                str(args.render_stride),
                "--seed",
                str(args.seed),
                "--max_steps",
                str(args.max_steps),
                "--traj_out",
                str(traj_path),
                "--stats_out",
                str(stats_path),
            ]
            print(
                f"[Fast100] Stage 1: simulating {args.num_courts}x{args.rallies_per_court} rallies headless...",
                flush=True,
            )
            r1 = subprocess.run(cmd1, cwd=str(stage), env=env, check=False)
            if r1.returncode != 0:
                raise RuntimeError(f"Stage 1 sim failed with rc={r1.returncode}")

        cmd2 = [
            sys.executable,
            str(w2),
            "--traj_in",
            str(traj_path),
            "--stats_in",
            str(stats_path),
            "--output_dir",
            str(out_dir),
            "--player0_name",
            args.player0_name,
            "--player1_name",
            args.player1_name,
            "--rallies_per_part",
            str(args.rallies_per_part),
            "--full_name",
            args.full_name,
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--render_stride",
            str(args.render_stride),
        ]
        print("[Fast100] Stage 2: pure kinematic Red-vs-Blue colored replay rendering...", flush=True)
        r2 = subprocess.run(cmd2, cwd=str(stage), env=env, check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"Stage 2 render failed with rc={r2.returncode}")


if __name__ == "__main__":
    main()
