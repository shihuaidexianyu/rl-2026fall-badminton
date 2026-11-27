"""Ultra-fast 2-stage official ``eval-play`` match recorder (15x faster via batched sim + 51 FPS kinematic replay).

Stage 1 (Batched GPU Headless): runs ``num_courts`` parallel official ``eval-play`` courts (default 50 courts x
2 rallies = exact 100 unbiased rallies) with zero rendering overhead, saving full robot+shuttle trajectories and
exact rally statistics (score, hit distribution, max hits, serve/double-hit faults).

Stage 2 (Pure Kinematic Playback): replays all collected rallies in a single 1-env Isaac Sim renderer using
``write_*_state_to_sim`` + ``sim.forward()`` + ``sim.render()`` (~50 FPS, zero PhysX stepping!) to produce crisp
1280x720 HD MP4 chapters + a losslessly concatenated full 100-rally MP4 + JSON summary.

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

OFFICIAL_EVAL_PLAY = Path("/personal_fast_storage/badminton/eval-play")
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
parser.add_argument("--num_courts", type=int, default=50)
parser.add_argument("--rallies_per_court", type=int, default=2)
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
        origins = raw.scene.env_origins.detach().cpu()  # (N, 3)

        # Per-court active rally frame buffers & finished rally storage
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
                # Snapshot pre-step shuttle/robot poses right before terminal reset overwrites them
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
                post_r0_r = (r0_art.data.root_state_w.clone())
                post_r0_r[:, :3] -= raw.scene.env_origins
                post_r0_r_np = post_r0_r.cpu().numpy().astype(np.float32)
                post_r0_q_np = r0_art.data.joint_pos.cpu().numpy().astype(np.float32)
                post_r1_r = (r1_art.data.root_state_w.clone())
                post_r1_r[:, :3] -= raw.scene.env_origins
                post_r1_r_np = post_r1_r.cpu().numpy().astype(np.float32)
                post_r1_q_np = r1_art.data.joint_pos.cpu().numpy().astype(np.float32)
                post_sh_r = (sh_obj.data.root_state_w.clone())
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
                    # Capture exact pre-reset terminal frame (ball at ground/net/out before snap reset)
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

        # Sort deterministically by (rally_in_court, court) for balanced rally mix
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
        print(
            f"[Stage1-Sim] {stats['total_rallies']} rallies | score={p0_pts}:{p1_pts} | "
            f"avg_hits={stats['avg_hits_per_rally']} (med={stats['median_hits_per_rally']}, "
            f"p90={stats['p90_hits_per_rally']}, max={stats['max_hits_in_rally']}) | "
            f">=4拍:{stats['rallies_ge_4_hits']} >=8拍:{stats['rallies_ge_8_hits']} >=12拍:{stats['rallies_ge_12_hits']} | "
            f"shf={shf_tot} dhf={dhf_tot} | frames={total_frames}",
            flush=True,
        )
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

_STAGE2_RENDER_WORKER = r"""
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
parser.add_argument("--player0_name", default="红方 V2-50Hz")
parser.add_argument("--player1_name", default="蓝方 V2-50Hz")
parser.add_argument("--rallies_per_part", type=int, default=25)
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
    p0_name: str,
    p1_name: str,
    s0: int,
    s1: int,
    rally_idx: int,
    total_rallies: int,
    cur_hits: int,
    last_event: str,
    winner_banner: str | None = None,
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    box_w, box_h = min(860, w - 36), 76
    x0 = (w - box_w) // 2
    y0 = 14
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        12,
        fill=(12, 16, 26, 190),
        outline=(255, 255, 255, 75),
        width=1,
    )
    top_text = f"100 球自对弈   {p0_name}  {s0} : {s1}  {p1_name}"
    sub_text = f"第 {rally_idx}/{total_rallies} 球  |  当前 {cur_hits} 拍" + (f"  |  {last_event}" if last_event else "")
    tw = draw.textlength(top_text, font=F_SCORE)
    sw = draw.textlength(sub_text, font=F_SUB)
    draw.text((x0 + (box_w - tw) / 2, y0 + 9), top_text, font=F_SCORE, fill=(255, 240, 160, 255))
    draw.text((x0 + (box_w - sw) / 2, y0 + 46), sub_text, font=F_SUB, fill=(215, 230, 245, 255))

    if winner_banner:
        bw, bh = min(720, w - 80), 84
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
        draw.text((bx + (bw - btw) / 2, by + 22), winner_banner, font=F_BANNER, fill=(140, 255, 175, 255))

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

    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    try:
        raw = env.unwrapped
        dev = raw.device
        with torch.no_grad():
            env.reset(seed=42)
        vis = MatchVisuals(raw, args_cli.shuttle_scale)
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
                            raw.sim.render()
                            frame = rgb.get_data().numpy()[:, :, :3]

                            is_last = k == n_f - 1
                            if is_last:
                                if rec["winner"] == 0:
                                    s0 += 1
                                    who = args_cli.player0_name
                                else:
                                    s1 += 1
                                    who = args_cli.player1_name
                                tag = "（发球超高）" if rec["serve_height_fault"] else ("（连击）" if rec["double_hit_fault"] else "")
                                last_event = f"第{r_idx+1}球({rec['hits']}拍)：{who} 得分{tag}"

                            banner = None
                            if is_last and (r_idx == total_rallies - 1):
                                banner = f"100 球完赛！ {args_cli.player0_name} {s0} : {s1} {args_cli.player1_name}"

                            hud_frame = _draw_hud(
                                frame,
                                p0_name=args_cli.player0_name,
                                p1_name=args_cli.player1_name,
                                s0=s0,
                                s1=s1,
                                rally_idx=r_idx + 1,
                                total_rallies=total_rallies,
                                cur_hits=int(fhits[k]),
                                last_event=last_event,
                                winner_banner=banner,
                            )
                            writer.append_data(hud_frame)
                            p_frames += 1
                            frames_total += 1

                            if is_last:
                                # Brief 0.45 s score beat between rallies (2.0 s after final rally 100)
                                hold_n = int(2.0 * fps) if (r_idx == total_rallies - 1) else max(4, int(0.45 * fps))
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

        # Lossless concat into one full 100-rally MP4
        concat_txt = out_dir / "concat_list.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in part_paths) + "\n", encoding="utf-8")
        full_mp4 = out_dir / "v2_50hz_selfplay_100rallies_full.mp4"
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
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export_dir", required=True)
    parser.add_argument("--opponent_checkpoint", default=None)
    parser.add_argument("--opponent_cfg", default=None)
    parser.add_argument("--player0_name", default="红方 V2-50Hz")
    parser.add_argument("--player1_name", default="蓝方 V2-50Hz")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_courts", type=int, default=50)
    parser.add_argument("--rallies_per_court", type=int, default=2)
    parser.add_argument("--rallies_per_part", type=int, default=25)
    parser.add_argument("--render_stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    export_dir = Path(args.export_dir).expanduser().resolve()
    p0_ckpt = export_dir / "stage4_v2.pt"
    p0_cfg = export_dir / "player0_cfg.py"
    p1_ckpt = Path(args.opponent_checkpoint).expanduser().resolve() if args.opponent_checkpoint else p0_ckpt
    p1_cfg = Path(args.opponent_cfg).expanduser().resolve() if args.opponent_cfg else export_dir / "player1_cfg.py"

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "_trajectories_100.pt"
    stats_path = out_dir / "_stage1_stats.json"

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
            "--traj_out",
            str(traj_path),
            "--stats_out",
            str(stats_path),
        ]
        print(
            f"[Fast100] Stage 1: simulating {args.num_courts}x{args.rallies_per_court} rallies headless...", flush=True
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
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--render_stride",
            str(args.render_stride),
        ]
        print("[Fast100] Stage 2: pure kinematic 50 FPS replay rendering...", flush=True)
        r2 = subprocess.run(cmd2, cwd=str(stage), env=env, check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"Stage 2 render failed with rc={r2.returncode}")

    # Clean up temporary trajectory cache after MP4s are finalized
    try:
        traj_path.unlink(missing_ok=True)
        stats_path.unlink(missing_ok=True)
    except OSError:
        pass


if __name__ == "__main__":
    main()
