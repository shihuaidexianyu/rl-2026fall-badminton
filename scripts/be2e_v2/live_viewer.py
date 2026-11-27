"""Live real-time browser MJPEG viewer for official ``eval-play`` matches (zero disk recording).

Copies ``/personal_fast_storage/badminton/eval-play`` into an isolated temporary staging directory,
launches headless Isaac Sim with camera rendering, and serves a live broadcast webpage + MJPEG stream
on ``http://127.0.0.1:<port>/`` (viewable directly inside T3 Code's preview pane).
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
import io
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--player0_checkpoint", required=True)
parser.add_argument("--player1_checkpoint", required=True)
parser.add_argument("--player0_name", default="红方 V2-50Hz")
parser.add_argument("--player1_name", default="蓝方 V2-50Hz")
parser.add_argument("--target_score", type=int, default=11)
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--shuttle_scale", type=float, default=1.9)
parser.add_argument("--render_stride", type=int, default=2)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
args_cli.livestream = 0
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import omni.replicator.core as rep
import torch
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
from PIL import Image

import badmintonlab_game.tasks  # noqa: F401
from render_scene import MatchVisuals

CAMERAS = {
    "broadcast": {"label": "转播斜视角", "eye": (8.5, -10.8, 6.8), "target": (0.0, 0.0, 0.35)},
    "side": {"label": "边线平视角", "eye": (0.0, -11.5, 4.2), "target": (0.0, 0.0, 0.6)},
    "overhead": {"label": "高空俯视角", "eye": (0.0, -2.2, 14.5), "target": (0.0, 0.0, 0.0)},
    "p0_behind": {"label": "红方后场视角", "eye": (-9.5, -1.5, 4.4), "target": (2.5, 0.0, 0.5)},
    "p1_behind": {"label": "蓝方后场视角", "eye": (9.5, 1.5, 4.4), "target": (-2.5, 0.0, 0.5)},
}

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BadmintonLab 实时对弈直播</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0f17; color: #e6edf7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif;
    display: flex; flex-direction: column; min-height: 100vh; padding: 12px 16px; gap: 10px;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    background: #131b29; border: 1px solid #24324a; border-radius: 12px; padding: 10px 16px;
  }
  .badge {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700;
    background: rgba(239,68,68,.16); color: #f87171; border: 1px solid rgba(239,68,68,.35);
    padding: 3px 9px; border-radius: 999px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #ef4444; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
  .scoreboard {
    display: flex; align-items: center; gap: 14px; font-size: 20px; font-weight: 800;
  }
  .p0 { color: #fb923c; }
  .p1 { color: #60a5fa; }
  .score-num {
    background: #0b0f17; border: 1px solid #30425f; border-radius: 8px;
    padding: 4px 14px; font-size: 24px; letter-spacing: 2px; color: #fde68a;
  }
  .meta { font-size: 13px; color: #9fb2cc; display: flex; gap: 14px; align-items: center; }
  .stage {
    position: relative; width: 100%; max-width: 1120px; margin: 0 auto;
    border-radius: 12px; overflow: hidden; border: 1px solid #24324a; background: #05080f;
    aspect-ratio: 16 / 9;
  }
  .stage img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .banner {
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
    background: rgba(10, 22, 16, 0.90); border: 2px solid #4ade80; color: #86efac;
    padding: 14px 28px; border-radius: 14px; font-size: 26px; font-weight: 800;
    display: none; pointer-events: none; text-align: center; box-shadow: 0 10px 30px rgba(0,0,0,.6);
  }
  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: center;
    max-width: 1120px; margin: 0 auto; width: 100%;
  }
  button {
    background: #172235; color: #dbe7f7; border: 1px solid #2d3f5e; border-radius: 8px;
    padding: 7px 13px; font-size: 13px; font-weight: 600; cursor: pointer; transition: .15s;
  }
  button:hover { background: #22324d; border-color: #4b6796; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  .logbox {
    max-width: 1120px; margin: 0 auto; width: 100%;
    background: #111827; border: 1px solid #223047; border-radius: 10px; padding: 8px 12px;
    font-size: 12.5px; color: #a7bad4; display: flex; flex-wrap: wrap; gap: 6px 16px;
  }
  .log-item { white-space: nowrap; }
</style>
</head>
<body>
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:10px;">
      <span class="badge"><span class="dot"></span>LIVE 实时物理</span>
      <span id="gameLabel" style="font-weight:700;font-size:15px;">第 1 局（抢 11 分）</span>
    </div>
    <div class="scoreboard">
      <span class="p0" id="p0Name">红方</span>
      <span class="score-num" id="scoreNum">0 : 0</span>
      <span class="p1" id="p1Name">蓝方</span>
    </div>
    <div class="meta">
      <span id="matchWins">总盘分 0 : 0</span>
      <span id="rallyInfo">第 1 回合 · 0 拍</span>
      <span id="fpsInfo">-- FPS</span>
    </div>
  </div>

  <div class="stage">
    <img id="streamImg" src="/stream.mjpg" alt="Live Badminton Match" />
    <div id="winnerBanner" class="banner"></div>
  </div>

  <div class="controls">
    <button id="pauseBtn" onclick="sendCmd('toggle_pause')">⏸ 暂停</button>
    <button onclick="sendCmd('reset_game')">🔄 重开本局</button>
    <span style="width:1px;height:20px;background:#26344d;margin:0 4px;"></span>
    <button id="spd1" class="active" onclick="sendCmd('speed', '2')">⚡ 正常速度 (1x)</button>
    <button id="spd05" onclick="sendCmd('speed', '1')">🐢 慢动作 (0.5x)</button>
    <span style="width:1px;height:20px;background:#26344d;margin:0 4px;"></span>
    <button id="cam_broadcast" class="active" onclick="sendCmd('camera', 'broadcast')">🎥 转播斜视角</button>
    <button id="cam_side" onclick="sendCmd('camera', 'side')">📐 边线平视角</button>
    <button id="cam_overhead" onclick="sendCmd('camera', 'overhead')">🛰 高空俯视角</button>
    <button id="cam_p0_behind" onclick="sendCmd('camera', 'p0_behind')">🔴 红方后场</button>
    <button id="cam_p1_behind" onclick="sendCmd('camera', 'p1_behind')">🔵 蓝方后场</button>
  </div>

  <div class="logbox" id="logBox">正在连接实时物理仿真流...</div>

<script>
async function sendCmd(cmd, val = "") {
  await fetch(`/control?cmd=${encodeURIComponent(cmd)}&val=${encodeURIComponent(val)}`);
  pollState();
}
async function pollState() {
  try {
    const r = await fetch("/state", { cache: "no-store" });
    const s = await r.json();
    document.getElementById("gameLabel").textContent = `第 ${s.game_idx} 局（抢 ${s.target_score} 分）`;
    document.getElementById("p0Name").textContent = s.p0_name;
    document.getElementById("p1Name").textContent = s.p1_name;
    document.getElementById("scoreNum").textContent = `${s.s0} : ${s.s1}`;
    document.getElementById("matchWins").textContent = `总盘分 ${s.games_p0} : ${s.games_p1}`;
    document.getElementById("rallyInfo").textContent = `第 ${s.rally_num} 回合 · 当前 ${s.cur_hits} 拍 · 发球:${s.server}`;
    document.getElementById("fpsInfo").textContent = `${s.fps.toFixed(1)} FPS`;
    document.getElementById("pauseBtn").textContent = s.paused ? "▶ 继续" : "⏸ 暂停";
    document.getElementById("spd1").classList.toggle("active", s.stride >= 2);
    document.getElementById("spd05").classList.toggle("active", s.stride === 1);
    for (const c of ["broadcast", "side", "overhead", "p0_behind", "p1_behind"]) {
      document.getElementById("cam_" + c).classList.toggle("active", s.camera === c);
    }
    const wb = document.getElementById("winnerBanner");
    if (s.banner) { wb.textContent = s.banner; wb.style.display = "block"; }
    else { wb.style.display = "none"; }
    const box = document.getElementById("logBox");
    box.innerHTML = s.events.length
      ? s.events.map(e => `<span class="log-item">${e}</span>`).join("")
      : "比赛进行中...";
  } catch (e) {}
}
setInterval(pollState, 250);
pollState();
</script>
</body>
</html>
"""


class LiveState:
    def __init__(self, p0_name: str, p1_name: str, target_score: int, stride: int) -> None:
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.latest_jpeg: bytes | None = None
        self.frame_seq: int = 0
        self.p0_name = p0_name
        self.p1_name = p1_name
        self.target_score = target_score
        self.game_idx = 1
        self.s0 = 0
        self.s1 = 0
        self.games_p0 = 0
        self.games_p1 = 0
        self.rally_num = 1
        self.cur_hits = 0
        self.server = "红方"
        self.fps = 0.0
        self.paused = False
        self.stride = max(1, int(stride))
        self.camera = "broadcast"
        self.pending_camera: str | None = None
        self.pending_reset_game = False
        self.banner = ""
        self.events: deque[str] = deque(maxlen=6)

    def set_frame(self, jpeg_bytes: bytes) -> None:
        with self.frame_cond:
            self.latest_jpeg = jpeg_bytes
            self.frame_seq += 1
            self.frame_cond.notify_all()

    def snapshot_json(self) -> dict:
        with self.lock:
            return {
                "p0_name": self.p0_name,
                "p1_name": self.p1_name,
                "target_score": self.target_score,
                "game_idx": self.game_idx,
                "s0": self.s0,
                "s1": self.s1,
                "games_p0": self.games_p0,
                "games_p1": self.games_p1,
                "rally_num": self.rally_num,
                "cur_hits": self.cur_hits,
                "server": self.server,
                "fps": self.fps,
                "paused": self.paused,
                "stride": self.stride,
                "camera": self.camera,
                "banner": self.banner,
                "events": list(self.events),
            }


def _make_handler(state: LiveState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/state":
                body = json.dumps(state.snapshot_json(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/control":
                qs = parse_qs(parsed.query)
                cmd = qs.get("cmd", [""])[0]
                val = qs.get("val", [""])[0]
                with state.lock:
                    if cmd == "toggle_pause":
                        state.paused = not state.paused
                    elif cmd == "speed":
                        state.stride = 1 if val == "1" else 2
                    elif cmd == "camera" and val in CAMERAS:
                        state.camera = val
                        state.pending_camera = val
                    elif cmd == "reset_game":
                        state.pending_reset_game = True
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with state.frame_cond:
                            state.frame_cond.wait_for(lambda: state.frame_seq != last_seq, timeout=2.0)
                            frame = state.latest_jpeg
                            last_seq = state.frame_seq
                        if not frame:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
                        self.wfile.write(str(len(frame)).encode("ascii"))
                        self.wfile.write(b"\r\n\r\n")
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            self.send_error(404)

    return Handler


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg: ManagerBasedEnvCfg, _agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.sim.render.antialiasing_mode = "FXAA"
    env_cfg.sim.render.enable_shadows = False
    env_cfg.sim.render.enable_ambient_occlusion = False
    cam0 = CAMERAS["broadcast"]
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = cam0["eye"]
    env_cfg.viewer.lookat = cam0["target"]
    env_cfg.viewer.resolution = (args_cli.width, args_cli.height)

    state = LiveState(args_cli.player0_name, args_cli.player1_name, args_cli.target_score, args_cli.render_stride)
    server = ThreadingHTTPServer(("0.0.0.0", args_cli.port), _make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[LiveViewer] HTTP server listening on http://127.0.0.1:{args_cli.port}/", flush=True)

    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    try:
        raw = env.unwrapped
        device = raw.device
        p0_policy = torch.jit.load(args_cli.player0_checkpoint, map_location=device).eval()
        p1_policy = torch.jit.load(args_cli.player1_checkpoint, map_location=device).eval()
        obs, _ = env.reset(seed=args_cli.seed)
        visuals = MatchVisuals(raw, args_cli.shuttle_scale)
        raw.sim.set_camera_view(cam0["eye"], cam0["target"])

        render_product = rep.create.render_product(env_cfg.viewer.cam_prim_path, env_cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda")
        rgb.attach([render_product])

        for _ in range(8):
            raw.sim.render()

        def grab_jpeg() -> bytes | None:
            data = rgb.get_data()
            if data is None:
                return None
            if hasattr(data, "numpy"):
                arr = data.numpy()
            elif isinstance(data, np.ndarray):
                arr = data
            else:
                arr = torch.as_tensor(data, device="cuda").cpu().numpy()
            if arr.ndim != 3 or arr.shape[2] < 3:
                return None
            buf = io.BytesIO()
            Image.fromarray(arr[:, :, :3]).save(buf, format="JPEG", quality=80)
            return buf.getvalue()

        with state.lock:
            state.server = "红方" if int(raw.next_hitter[0]) == 0 else "蓝方"

        first_jpg = grab_jpeg()
        if first_jpg:
            state.set_frame(first_jpg)
        print("[LiveViewer] READY — streaming live frames!", flush=True)

        step_counter = 0
        t_fps = time.perf_counter()
        frames_sent = 0
        banner_until = 0.0
        seed_cursor = args_cli.seed

        while simulation_app.is_running():
            with state.lock:
                paused = state.paused
                stride = state.stride
                new_cam = state.pending_camera
                state.pending_camera = None
                do_reset = state.pending_reset_game
                state.pending_reset_game = False

            if new_cam is not None:
                c = CAMERAS[new_cam]
                raw.sim.set_camera_view(c["eye"], c["target"])
                raw.sim.render()
                jpg = grab_jpeg()
                if jpg:
                    state.set_frame(jpg)

            if do_reset:
                seed_cursor += 1
                with torch.no_grad():
                    obs, _ = env.reset(seed=seed_cursor)
                visuals.update()
                with state.lock:
                    state.s0 = 0
                    state.s1 = 0
                    state.rally_num = 1
                    state.cur_hits = 0
                    state.banner = ""
                    state.server = "红方" if int(raw.next_hitter[0]) == 0 else "蓝方"
                    state.events.appendleft(f"第 {state.game_idx} 局已重置")

            if paused:
                time.sleep(0.05)
                continue

            if banner_until > 0.0:
                if time.perf_counter() < banner_until:
                    time.sleep(0.05)
                    continue
                # Start next game cleanly after banner pause
                banner_until = 0.0
                seed_cursor += 1
                with torch.no_grad():
                    obs, _ = env.reset(seed=seed_cursor)
                visuals.update()
                with state.lock:
                    state.game_idx += 1
                    state.s0 = 0
                    state.s1 = 0
                    state.rally_num = 1
                    state.cur_hits = 0
                    state.banner = ""
                    state.server = "红方" if int(raw.next_hitter[0]) == 0 else "蓝方"

            with torch.no_grad():
                a0 = p0_policy(obs["player_0"]).to(device=device, dtype=torch.float32)
                a1 = p1_policy(obs["player_1"]).to(device=device, dtype=torch.float32)
                obs, info = env.step(torch.cat((a0, a1), dim=-1))
            visuals.update()
            step_counter += 1

            hit_inc = int(bool(raw.just_hit[0, 0])) + int(bool(raw.just_hit[0, 1]))
            if hit_inc > 0:
                with state.lock:
                    state.cur_hits += hit_inc

            if bool(info["rally_resolved"][0]):
                winner = int(info["rally_winner"][0])
                shf = bool(info["serve_height_fault"][0])
                dhf = bool(info["double_hit_fault"][0])
                tag = "发球过高" if shf else ("连击违例" if dhf else "得分")
                with state.lock:
                    if winner == 0:
                        state.s0 += 1
                        w_txt = state.p0_name
                    else:
                        state.s1 += 1
                        w_txt = state.p1_name
                    state.events.appendleft(
                        f"第{state.rally_num}回合: {w_txt}{tag} ({state.cur_hits}拍) -> {state.s0}:{state.s1}"
                    )
                    state.rally_num += 1
                    state.cur_hits = 0
                    state.server = "红方" if int(raw.next_hitter[0]) == 0 else "蓝方"
                    if state.s0 >= state.target_score or state.s1 >= state.target_score:
                        if state.s0 > state.s1:
                            state.games_p0 += 1
                            champ = state.p0_name
                        else:
                            state.games_p1 += 1
                            champ = state.p1_name
                        state.banner = f"第 {state.game_idx} 局结束：{champ} 胜（{state.s0} : {state.s1}）"
                        banner_until = time.perf_counter() + 2.5

            if step_counter % stride == 0 or banner_until > 0.0:
                raw.sim.render()
                jpg = grab_jpeg()
                if jpg:
                    state.set_frame(jpg)
                    frames_sent += 1
                    now = time.perf_counter()
                    if now - t_fps >= 1.0:
                        with state.lock:
                            state.fps = frames_sent / (now - t_fps)
                        frames_sent = 0
                        t_fps = now
    finally:
        server.shutdown()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player0_checkpoint", required=True)
    parser.add_argument("--player0_cfg", required=True)
    parser.add_argument("--player1_checkpoint", default=None)
    parser.add_argument("--player1_cfg", default=None)
    parser.add_argument("--player0_name", default="红方 V2-50Hz")
    parser.add_argument("--player1_name", default="蓝方 V2-50Hz")
    parser.add_argument("--target_score", type=int, default=11)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--render_stride", type=int, default=2)
    args = parser.parse_args()

    p0_ckpt = Path(args.player0_checkpoint).expanduser().resolve()
    p0_cfg = Path(args.player0_cfg).expanduser().resolve()
    p1_ckpt = Path(args.player1_checkpoint).expanduser().resolve() if args.player1_checkpoint else p0_ckpt
    p1_cfg = Path(args.player1_cfg).expanduser().resolve() if args.player1_cfg else p0_cfg.with_name("player1_cfg.py")

    with tempfile.TemporaryDirectory(prefix="eval_play_live_") as tmp_root:
        stage = Path(tmp_root) / "eval-play"
        shutil.copytree(
            OFFICIAL_EVAL_PLAY,
            stage,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "outputs", "tmp"),
        )
        cfg_dir = stage / _CFG_SUBDIR
        shutil.copy2(p0_cfg, cfg_dir / "player0_cfg.py")
        shutil.copy2(p1_cfg, cfg_dir / "player1_cfg.py")
        worker_path = stage / "scripts/rsl_rl/_live_viewer_worker.py"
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
            "--target_score",
            str(args.target_score),
            "--port",
            str(args.port),
            "--seed",
            str(args.seed),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--render_stride",
            str(args.render_stride),
        ]
        subprocess.run(cmd, cwd=str(stage), env=env, check=True)


if __name__ == "__main__":
    main()
