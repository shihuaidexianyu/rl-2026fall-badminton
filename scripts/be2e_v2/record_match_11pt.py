"""Record official ``eval-play`` badminton matches as MP4 videos (first-to-K-point or fixed-rally chunks).

Never modifies ``/personal_fast_storage/badminton/eval-play``: copies it into a temporary staging directory,
launches Isaac Sim once, and records crisp real-time MP4 video(s) with a Chinese scoreboard HUD + JSON summary.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OFFICIAL_EVAL_PLAY = Path("/personal_fast_storage/badminton/eval-play")
_CFG_SUBDIR = Path("source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game")

_WORKER_SCRIPT = r"""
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
parser.add_argument("--player0_name", default="V2-50Hz 红方(P0)")
parser.add_argument("--player1_name", default="V2-50Hz 蓝方(P1)")
parser.add_argument("--output_dir", required=True)
parser.add_argument("--file_prefix", default="game")
parser.add_argument("--num_games", type=int, default=1)
parser.add_argument("--target_score", type=int, default=11)
parser.add_argument("--fixed_rallies", type=int, default=0, help="If >0, play exactly this many rallies per video.")
parser.add_argument("--rally_offset", type=int, default=0, help="Starting rally index offset for HUD display.")
parser.add_argument("--total_rallies_label", type=int, default=0, help="Optional total rallies across chunks for HUD.")
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--max_steps_per_game", type=int, default=20000)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--render_stride", type=int, default=2, help="Render 1 frame every N 50Hz steps (2 -> 25 FPS 1x).")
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
import numpy as np
import omni.replicator.core as rep
import torch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
from PIL import Image, ImageDraw, ImageFont

import badmintonlab_game.tasks  # noqa: F401
from render_scene import MatchVisuals

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)
    except OSError:
        return ImageFont.load_default()


F_SCORE = _font(26, True)
F_SUB = _font(18, False)
F_BANNER = _font(34, True)


def _draw_hud(
    frame: np.ndarray,
    *,
    header_tag: str,
    p0_name: str,
    p1_name: str,
    s0: int,
    s1: int,
    rally_label: str,
    cur_hits: int,
    last_event: str,
    winner_banner: str | None = None,
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    box_w, box_h = min(840, w - 36), 76
    x0 = (w - box_w) // 2
    y0 = 14
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        12,
        fill=(12, 16, 26, 190),
        outline=(255, 255, 255, 75),
        width=1,
    )
    top_text = f"{header_tag}   {p0_name}  {s0} : {s1}  {p1_name}"
    sub_text = f"{rally_label}  |  当前 {cur_hits} 拍" + (f"  |  {last_event}" if last_event else "")
    tw = draw.textlength(top_text, font=F_SCORE)
    sw = draw.textlength(sub_text, font=F_SUB)
    draw.text((x0 + (box_w - tw) / 2, y0 + 9), top_text, font=F_SCORE, fill=(255, 240, 160, 255))
    draw.text((x0 + (box_w - sw) / 2, y0 + 46), sub_text, font=F_SUB, fill=(215, 230, 245, 255))

    if winner_banner:
        bw, bh = min(680, w - 80), 82
        bx = (w - bw) // 2
        by = (h - bh) // 2
        draw.rounded_rectangle(
            (bx, by, bx + bw, by + bh),
            16,
            fill=(10, 22, 14, 220),
            outline=(120, 255, 160, 200),
            width=2,
        )
        btw = draw.textlength(winner_banner, font=F_BANNER)
        draw.text((bx + (bw - btw) / 2, by + 21), winner_banner, font=F_BANNER, fill=(140, 255, 175, 255))

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"))


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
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

    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    try:
        raw = env.unwrapped
        device = raw.device
        p0_policy = torch.jit.load(args_cli.player0_checkpoint, map_location=device).eval()
        p1_policy = torch.jit.load(args_cli.player1_checkpoint, map_location=device).eval()
        with torch.no_grad():
            obs, _ = env.reset(seed=args_cli.seed)
        visuals = MatchVisuals(raw, args_cli.shuttle_scale)
        stride = max(1, int(args_cli.render_stride))
        fps = max(1, round(1.0 / (raw.step_dt * stride)))

        render_product = rep.create.render_product(env_cfg.viewer.cam_prim_path, env_cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda")
        rgb.attach([render_product])

        for _ in range(8):
            raw.sim.render()

        def grab_rgb() -> np.ndarray:
            data = rgb.get_data()
            if hasattr(data, "numpy"):
                arr = data.numpy()
            elif isinstance(data, np.ndarray):
                arr = data
            else:
                arr = torch.as_tensor(data, device="cuda").cpu().numpy()
            return arr[:, :, :3]

        games_summary: list[dict] = []
        try:
            for g in range(1, args_cli.num_games + 1):
                t_game0 = time.perf_counter()
                game_seed = args_cli.seed + g - 1
                torch.manual_seed(game_seed)
                with torch.no_grad():
                    obs, _ = env.reset(seed=game_seed)
                visuals.update()

                s0 = 0
                s1 = 0
                rallies_done = 0
                cur_hits = 0
                total_hits = 0
                max_hits = 0
                serve_faults = 0
                double_hits = 0
                init_srv = int(raw.next_hitter[0].item())
                last_event = f"先发球：{args_cli.player0_name if init_srv == 0 else args_cli.player1_name}"
                mp4_name = (
                    f"{args_cli.file_prefix}.mp4"
                    if args_cli.num_games == 1
                    else f"{args_cli.file_prefix}_{g:02d}.mp4"
                )
                mp4_path = out_dir / mp4_name
                frames = 0

                fixed_n = int(args_cli.fixed_rallies)
                if fixed_n > 0:
                    r_lo = args_cli.rally_offset + 1
                    r_hi = args_cli.rally_offset + fixed_n
                    header_tag = f"第 {r_lo}-{r_hi} 球"
                else:
                    header_tag = f"第 {g}/{args_cli.num_games} 局（抢 {args_cli.target_score} 分）"

                with imageio.get_writer(
                    mp4_path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=2
                ) as writer:
                    for step_i in range(1, args_cli.max_steps_per_game + 1):
                        if not simulation_app.is_running():
                            break
                        with torch.no_grad():
                            a0 = p0_policy(obs["player_0"]).to(device=device, dtype=torch.float32)
                            a1 = p1_policy(obs["player_1"]).to(device=device, dtype=torch.float32)
                            obs, info = env.step(torch.cat((a0, a1), dim=-1))
                        visuals.update()

                        hit_inc = int(bool(raw.just_hit[0, 0])) + int(bool(raw.just_hit[0, 1]))
                        cur_hits += hit_inc

                        resolved = bool(info["rally_resolved"][0].item())
                        if resolved:
                            w_id = int(info["rally_winner"][0].item())
                            shf = bool(info["serve_height_fault"][0].item())
                            dhf = bool(info["double_hit_fault"][0].item())
                            if shf:
                                serve_faults += 1
                            if dhf:
                                double_hits += 1
                            if w_id == 0:
                                s0 += 1
                                who = args_cli.player0_name
                            else:
                                s1 += 1
                                who = args_cli.player1_name
                            rallies_done += 1
                            total_hits += cur_hits
                            max_hits = max(max_hits, cur_hits)
                            tag = "（发球超高）" if shf else ("（连击）" if dhf else "")
                            last_event = f"上球({cur_hits}拍)：{who} 得分{tag}"
                            cur_hits = 0
                            if rallies_done % 5 == 0:
                                elapsed = time.perf_counter() - t_game0
                                print(
                                    f"[Record:{args_cli.file_prefix}] {rallies_done}/{fixed_n or args_cli.target_score} "
                                    f"score={s0}:{s1} avg_hits={total_hits/rallies_done:.1f} shf={serve_faults} "
                                    f"dhf={double_hits} elapsed={elapsed:.0f}s",
                                    flush=True,
                                )

                        done_game = (
                            (rallies_done >= fixed_n)
                            if fixed_n > 0
                            else ((s0 >= args_cli.target_score) or (s1 >= args_cli.target_score))
                        )

                        if (step_i % stride == 0) or resolved or done_game:
                            raw.sim.render()
                            last_rgb = grab_rgb()
                            banner = None
                            if done_game:
                                if s0 > s1:
                                    banner = f"本段结束：{args_cli.player0_name} 领先 {s0} : {s1}"
                                elif s1 > s0:
                                    banner = f"本段结束：{args_cli.player1_name} 领先 {s0} : {s1}"
                                else:
                                    banner = f"本段结束：双方战平 {s0} : {s1}"

                            global_r = args_cli.rally_offset + min(rallies_done + 1, fixed_n if fixed_n > 0 else rallies_done + 1)
                            tot_lbl = args_cli.total_rallies_label if args_cli.total_rallies_label > 0 else (fixed_n or 0)
                            rally_label = f"第 {global_r}/{tot_lbl} 球" if tot_lbl > 0 else f"第 {rallies_done + 1} 回合"

                            frame_hud = _draw_hud(
                                last_rgb,
                                header_tag=header_tag,
                                p0_name=args_cli.player0_name,
                                p1_name=args_cli.player1_name,
                                s0=s0,
                                s1=s1,
                                rally_label=rally_label,
                                cur_hits=cur_hits,
                                last_event=last_event,
                                winner_banner=banner,
                            )
                            writer.append_data(frame_hud)
                            frames += 1

                            if done_game:
                                for _ in range(int(1.5 * fps)):
                                    writer.append_data(frame_hud)
                                    frames += 1
                                break

                winner = 0 if s0 > s1 else (1 if s1 > s0 else -1)
                rec = {
                    "game": g,
                    "prefix": args_cli.file_prefix,
                    "seed": game_seed,
                    "video": str(mp4_path),
                    "p0_score": s0,
                    "p1_score": s1,
                    "winner": f"player_{winner}" if winner >= 0 else "draw",
                    "rallies": rallies_done,
                    "avg_hits_per_rally": round(total_hits / max(rallies_done, 1), 2),
                    "max_hits_in_rally": max_hits,
                    "serve_height_faults": serve_faults,
                    "double_hit_faults": double_hits,
                    "frames": frames,
                    "fps": fps,
                    "duration_s": round(frames / float(fps), 2),
                }
                games_summary.append(rec)
                print(
                    f"[Record:{args_cli.file_prefix}] DONE {s0}:{s1} ({rallies_done} rallies, "
                    f"avg_hits={rec['avg_hits_per_rally']}, max_hits={max_hits}, shf={serve_faults}, "
                    f"dhf={double_hits}, {rec['duration_s']:.1f}s) -> {mp4_path}",
                    flush=True,
                )
        finally:
            rgb.detach()
            render_product.destroy()

        summary_name = f"{args_cli.file_prefix}_summary.json" if args_cli.num_games == 1 else "summary.json"
        summary_path = out_dir / summary_name
        summary = {
            "player0_checkpoint": args_cli.player0_checkpoint,
            "player1_checkpoint": args_cli.player1_checkpoint,
            "player0_name": args_cli.player0_name,
            "player1_name": args_cli.player1_name,
            "target_score": args_cli.target_score,
            "fixed_rallies": args_cli.fixed_rallies,
            "num_games": args_cli.num_games,
            "p0_total_points": sum(r["p0_score"] for r in games_summary),
            "p1_total_points": sum(r["p1_score"] for r in games_summary),
            "total_rallies": sum(r["rallies"] for r in games_summary),
            "total_serve_height_faults": sum(r["serve_height_faults"] for r in games_summary),
            "total_double_hit_faults": sum(r["double_hit_faults"] for r in games_summary),
            "games": games_summary,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        env.close()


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
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export_dir", required=True, help="Export directory containing stage4_v2.pt & player*_cfg.py."
    )
    parser.add_argument("--opponent_checkpoint", default=None, help="Optional opponent .pt (default: self-vs-self).")
    parser.add_argument("--opponent_cfg", default=None, help="Optional opponent player1_cfg.py.")
    parser.add_argument("--player0_name", default="V2-50Hz 红方(P0)")
    parser.add_argument("--player1_name", default="V2-50Hz 蓝方(P1)")
    parser.add_argument("--output_dir", required=True, help="Output directory for MP4s & summary JSON.")
    parser.add_argument("--file_prefix", default="game")
    parser.add_argument("--num_games", type=int, default=1)
    parser.add_argument("--target_score", type=int, default=11)
    parser.add_argument("--fixed_rallies", type=int, default=0)
    parser.add_argument("--rally_offset", type=int, default=0)
    parser.add_argument("--total_rallies_label", type=int, default=0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--render_stride", type=int, default=2)
    args = parser.parse_args()

    export_dir = Path(args.export_dir).expanduser().resolve()
    p0_ckpt = export_dir / "stage4_v2.pt"
    p0_cfg = export_dir / "player0_cfg.py"
    if not p0_ckpt.is_file() or not p0_cfg.is_file():
        raise FileNotFoundError(f"Missing stage4_v2.pt or player0_cfg.py in {export_dir}")

    if args.opponent_checkpoint is None:
        p1_ckpt = p0_ckpt
        p1_cfg: Path | None = export_dir / "player1_cfg.py"
    else:
        p1_ckpt = Path(args.opponent_checkpoint).expanduser().resolve()
        p1_cfg = Path(args.opponent_cfg).expanduser().resolve() if args.opponent_cfg else None

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="record_match_") as tmp_root:
        stage = Path(tmp_root) / "eval-play"
        shutil.copytree(
            OFFICIAL_EVAL_PLAY,
            stage,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "outputs", "tmp"),
        )
        cfg_dir = stage / _CFG_SUBDIR
        shutil.copy2(p0_cfg, cfg_dir / "player0_cfg.py")
        if p1_cfg is not None:
            shutil.copy2(p1_cfg, cfg_dir / "player1_cfg.py")

        worker_path = stage / "scripts/rsl_rl/_record_match_worker.py"
        worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(stage / "source/badmintonlab_game")
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable,
            str(worker_path),
            "--player0_checkpoint",
            str(p0_ckpt),
            "--player1_checkpoint",
            str(p1_ckpt),
            "--player0_name",
            args.player0_name,
            "--player1_name",
            args.player1_name,
            "--output_dir",
            str(out_dir),
            "--file_prefix",
            args.file_prefix,
            "--num_games",
            str(args.num_games),
            "--target_score",
            str(args.target_score),
            "--fixed_rallies",
            str(args.fixed_rallies),
            "--rally_offset",
            str(args.rally_offset),
            "--total_rallies_label",
            str(args.total_rallies_label),
            "--seed",
            str(args.seed),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--render_stride",
            str(args.render_stride),
        ]
        proc = subprocess.run(cmd, cwd=str(stage), env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Match recorder exited with code {proc.returncode}")


if __name__ == "__main__":
    main()
