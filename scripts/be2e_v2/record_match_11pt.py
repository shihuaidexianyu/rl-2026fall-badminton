"""Record N independent first-to-K-point badminton games as separate MP4 videos in isolated official ``eval-play``.

Never modifies ``/personal_fast_storage/badminton/eval-play``: copies it into a temporary staging directory,
launches Isaac Sim once, and records ``num_games`` distinct matches (each running until either player reaches
``target_score`` points, default 11) with a live scoreboard HUD into ``game_01.mp4 .. game_NN.mp4`` + ``summary.json``.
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

_WORKER_SCRIPT = r'''
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--player0_checkpoint", required=True)
parser.add_argument("--player1_checkpoint", required=True)
parser.add_argument("--player0_name", default="V2-Player0")
parser.add_argument("--player1_name", default="V2-Player1")
parser.add_argument("--output_dir", required=True)
parser.add_argument("--num_games", type=int, default=10)
parser.add_argument("--target_score", type=int, default=11)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--max_steps_per_game", type=int, default=9000)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--shuttle_scale", type=float, default=1.8)
parser.add_argument("--camera_eye", type=float, nargs=3, default=(8.5, -11.0, 7.0))
parser.add_argument("--camera_target", type=float, nargs=3, default=(0.0, 0.0, 0.2))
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


F_SCORE = _font(28, True)
F_SUB = _font(19, False)
F_BANNER = _font(36, True)


def _draw_hud(
    frame: np.ndarray,
    *,
    game_idx: int,
    num_games: int,
    target_score: int,
    p0_name: str,
    p1_name: str,
    s0: int,
    s1: int,
    rally_num: int,
    last_event: str,
    winner_banner: str | None = None,
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    box_w, box_h = min(760, w - 40), 78
    x0 = (w - box_w) // 2
    y0 = 16
    draw.rounded_rectangle((x0, y0, x0 + box_w, y0 + box_h), 12, fill=(12, 16, 26, 185), outline=(255, 255, 255, 70), width=1)
    top_text = f"第 {game_idx}/{num_games} 局（抢 {target_score} 分）   {p0_name}  {s0} : {s1}  {p1_name}"
    sub_text = f"第 {rally_num} 回合" + (f"  |  {last_event}" if last_event else "")
    tw = draw.textlength(top_text, font=F_SCORE)
    sw = draw.textlength(sub_text, font=F_SUB)
    draw.text((x0 + (box_w - tw) / 2, y0 + 10), top_text, font=F_SCORE, fill=(255, 240, 160, 255))
    draw.text((x0 + (box_w - sw) / 2, y0 + 47), sub_text, font=F_SUB, fill=(215, 230, 245, 255))

    if winner_banner:
        bw, bh = min(640, w - 80), 84
        bx = (w - bw) // 2
        by = (h - bh) // 2
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), 16, fill=(10, 22, 14, 215), outline=(120, 255, 160, 200), width=2)
        btw = draw.textlength(winner_banner, font=F_BANNER)
        draw.text((bx + (bw - btw) / 2, by + 22), winner_banner, font=F_BANNER, fill=(140, 255, 175, 255))

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"))


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.sim.render.antialiasing_mode = "DLAA"
    env_cfg.sim.render.enable_shadows = True
    env_cfg.sim.render.enable_ambient_occlusion = True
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
        obs, _ = env.reset(seed=args_cli.seed)
        visuals = MatchVisuals(raw, args_cli.shuttle_scale)
        fps = round(1.0 / raw.step_dt)

        render_product = rep.create.render_product(env_cfg.viewer.cam_prim_path, env_cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([render_product])

        for _ in range(10):
            raw.sim.render()

        games_summary: list[dict] = []
        try:
            for g in range(1, args_cli.num_games + 1):
                # Fresh game reset with distinct seed; unmodified official eval-play handles server selection.
                game_seed = args_cli.seed + g - 1
                torch.manual_seed(game_seed)
                obs, _ = env.reset(seed=game_seed)
                visuals.update()

                s0 = 0
                s1 = 0
                rally_num = 1
                serve_faults = 0
                double_hits = 0
                init_srv = int(raw.next_hitter[0].item())
                last_event = f"先发球：{args_cli.player0_name if init_srv == 0 else args_cli.player1_name}"
                mp4_path = out_dir / f"game_{g:02d}.mp4"
                frames = 0
                last_rgb = None

                with imageio.get_writer(
                    mp4_path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=2
                ) as writer:
                    for _ in range(args_cli.max_steps_per_game):
                        if not simulation_app.is_running():
                            break
                        with torch.inference_mode():
                            a0 = p0_policy(obs["player_0"]).to(device=device, dtype=torch.float32)
                            a1 = p1_policy(obs["player_1"]).to(device=device, dtype=torch.float32)
                            obs, info = env.step(torch.cat((a0, a1), dim=-1))
                        visuals.update()
                        raw.sim.render()
                        last_rgb = rgb.get_data()[:, :, :3]

                        if bool(info["rally_resolved"][0].item()):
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
                            tag = "（发球超高违例）" if shf else ("（连击违例）" if dhf else "")
                            last_event = f"{who} 得分{tag}"
                            rally_num += 1

                        done_game = (s0 >= args_cli.target_score) or (s1 >= args_cli.target_score)
                        banner = None
                        if done_game:
                            win_name = args_cli.player0_name if s0 > s1 else args_cli.player1_name
                            banner = f"{win_name} 获胜！ {s0} : {s1}"
                        frame_hud = _draw_hud(
                            last_rgb,
                            game_idx=g,
                            num_games=args_cli.num_games,
                            target_score=args_cli.target_score,
                            p0_name=args_cli.player0_name,
                            p1_name=args_cli.player1_name,
                            s0=s0,
                            s1=s1,
                            rally_num=min(rally_num, s0 + s1 + 1),
                            last_event=last_event,
                            winner_banner=banner,
                        )
                        writer.append_data(frame_hud)
                        frames += 1

                        if done_game:
                            # Hold final winner banner cleanly for 1.5 s
                            for _ in range(int(1.5 * fps)):
                                writer.append_data(frame_hud)
                                frames += 1
                            break

                winner = 0 if s0 > s1 else (1 if s1 > s0 else -1)
                rec = {
                    "game": g,
                    "seed": game_seed,
                    "video": str(mp4_path),
                    "p0_score": s0,
                    "p1_score": s1,
                    "winner": f"player_{winner}" if winner >= 0 else "draw",
                    "rallies": s0 + s1,
                    "serve_height_faults": serve_faults,
                    "double_hit_faults": double_hits,
                    "frames": frames,
                    "duration_s": round(frames / float(fps), 2),
                }
                games_summary.append(rec)
                print(
                    f"[Match11] Game {g:02d}/{args_cli.num_games}: {s0}:{s1} ({rec['winner']}, "
                    f"{rec['duration_s']:.1f}s, shf={serve_faults}, dhf={double_hits}) -> {mp4_path}",
                    flush=True,
                )
        finally:
            rgb.detach()
            render_product.destroy()

        p0_wins = sum(1 for r in games_summary if r["winner"] == "player_0")
        p1_wins = sum(1 for r in games_summary if r["winner"] == "player_1")
        summary = {
            "player0_checkpoint": args_cli.player0_checkpoint,
            "player1_checkpoint": args_cli.player1_checkpoint,
            "player0_name": args_cli.player0_name,
            "player1_name": args_cli.player1_name,
            "target_score": args_cli.target_score,
            "num_games": args_cli.num_games,
            "p0_game_wins": p0_wins,
            "p1_game_wins": p1_wins,
            "p0_total_points": sum(r["p0_score"] for r in games_summary),
            "p1_total_points": sum(r["p1_score"] for r in games_summary),
            "total_serve_height_faults": sum(r["serve_height_faults"] for r in games_summary),
            "total_double_hit_faults": sum(r["double_hit_faults"] for r in games_summary),
            "games": games_summary,
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Match11] All {args_cli.num_games} games saved -> {summary_path}", flush=True)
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
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export_dir", required=True, help="Export directory containing stage4_v2.pt & player*_cfg.py.")
    parser.add_argument("--opponent_checkpoint", default=None, help="Optional opponent .pt (default: self-vs-self).")
    parser.add_argument("--opponent_cfg", default=None, help="Optional opponent player1_cfg.py.")
    parser.add_argument("--player0_name", default="V2-红方(P0)")
    parser.add_argument("--player1_name", default="V2-蓝方(P1)")
    parser.add_argument("--output_dir", required=True, help="Directory for game_01.mp4..game_NN.mp4 & summary.json.")
    parser.add_argument("--num_games", type=int, default=10)
    parser.add_argument("--target_score", type=int, default=11)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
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

    with tempfile.TemporaryDirectory(prefix="record_11pt_") as tmp_root:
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

        worker_path = stage / "scripts/rsl_rl/_record_match_11pt_worker.py"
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
            "--num_games",
            str(args.num_games),
            "--target_score",
            str(args.target_score),
            "--seed",
            str(args.seed),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
        ]
        print(f"[Record11] Launching official eval-play 10x11pt recorder -> {out_dir}", flush=True)
        proc = subprocess.run(cmd, cwd=str(stage), env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"11-pt match recorder exited with code {proc.returncode}")


if __name__ == "__main__":
    main()
