"""步法回放录像：单个球场，镜头跟着机器人，画出要站的位置（绿圈，半径即 0.3 m 的到位容差）和击球参考点（蓝球）。

考题与技能体检相同（footwork_eval.py）：从半场中心出发，按 8 个方向轮流往返，每个方向先去再回。

用法（在仓库根目录下运行）::

    python scripts/rsl_rl/play_footwork.py fw_big@500                  # 默认 1 m、30 s
    python scripts/rsl_rl/play_footwork.py fw_fix --distance 0.5 --seconds 40

输出到 ``<训练目录>/videos/``：``footwork_<轮数>_<距离>m.mp4``（50 帧/秒，1280×720），以及同名
``_sheet.jpg``：均匀抽 16 帧拼成一张图，每帧标注时间、离要站的位置多远、球的阶段，方便不看视频也能判断动作。
"""

import argparse
import math
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="步法回放录像")
parser.add_argument("run", help="训练名（如 fw_big）、训练目录，或 <训练名>@<轮数>")
parser.add_argument("--distance", type=float, default=1.0, help="往返的距离（m）")
parser.add_argument("--seconds", type=float, default=30.0, help="录多长（s）")
parser.add_argument("--flight", type=float, default=None, help="每球的飞行时间（s）；默认按技能体检的宽松预算")
parser.add_argument("--sheet_frames", type=int, default=16, help="拼图抽几帧")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import imageio.v2 as imageio
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game import footwork_eval as fe
from badmintonlab_game.tasks.manager_based.badmintonlab_game.footwork_env_cfg import (
    FootworkEnvCfg,
    FootworkSmallEnvCfg,
)

from export import list_checkpoints, load_policy
from footwork_runs import find_run_dir, split_run_spec

PHASE_NAMES = {0: "waiting", 1: "incoming", 2: "settled"}


def build_video_plan(distance: float, flight: float | None = None) -> dict:
    """一个球场：8 个方向依次往返（去、回），共 16 球一轮。"""
    offsets, flights = [], []
    for theta in fe.DIRECTIONS_DEG:
        o = (distance * math.cos(math.radians(theta)), distance * math.sin(math.radians(theta)))
        offsets += [o, (-o[0], -o[1])]
        flights += [fe.reach_flight_time(distance) if flight is None else flight] * 2
    return {
        "spawn": torch.tensor([fe.CENTER], dtype=torch.float32),
        "offsets": torch.tensor([offsets], dtype=torch.float32),
        "flight": torch.tensor([flights], dtype=torch.float32),
        "condition": torch.zeros(1, dtype=torch.long),
        "conditions": [{"mode": "reach", "distance": distance, "direction_deg": None, "direction": "轮流"}],
    }


def make_markers() -> VisualizationMarkers:
    cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Footwork",
        markers={
            "target": sim_utils.CylinderCfg(
                radius=0.3,
                height=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 0.2)),
            ),
            "hit": sim_utils.SphereCfg(
                radius=0.05,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 1.0)),
            ),
        },
    )
    return VisualizationMarkers(cfg)


def annotate(frame: np.ndarray, text: str) -> Image.Image:
    """在帧的顶部写一行字。拼图里每帧缩到 480 像素宽，所以字要大。"""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 56), fill=(0, 0, 0))
    try:
        font = ImageFont.load_default(size=40)
    except (TypeError, OSError):  # Pillow 太旧或没有 FreeType 时退回默认的小字体
        font = ImageFont.load_default()
    draw.text((14, 8), text, fill=(255, 255, 255), font=font)
    return image


def contact_sheet(images: list[Image.Image], columns: int = 4, width: int = 480) -> Image.Image:
    thumbs = [im.resize((width, int(im.height * width / im.width))) for im in images]
    rows = math.ceil(len(thumbs) / columns)
    sheet = Image.new("RGB", (columns * width, rows * thumbs[0].height), (0, 0, 0))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % columns) * width, (i // columns) * im.height))
    return sheet


def main() -> None:
    spec, only = split_run_spec(args.run)
    run_dir = find_run_dir(spec)
    checkpoints = list_checkpoints(run_dir)
    if not checkpoints:
        raise SystemExit(f"{run_dir} 里没有存档")
    iteration = only if only is not None else max(checkpoints)
    if iteration not in checkpoints:
        raise SystemExit(f"没有第 {iteration} 轮的存档；现有：{', '.join(map(str, sorted(checkpoints)))}")
    policy, _, num_obs, _ = load_policy(checkpoints[iteration])
    env_cfg = FootworkEnvCfg() if num_obs == 189 else FootworkSmallEnvCfg()
    plan = build_video_plan(args.distance, args.flight)
    env_cfg = fe.prepare_eval_cfg(env_cfg, 1, episode_length_s=args.seconds + 5.0)
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot_0"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (-2.2, -3.4, 1.9)
    env_cfg.viewer.lookat = (0.4, 0.0, 0.6)
    env_cfg.viewer.resolution = (1280, 720)
    env = fe.FootworkEvalEnv(env_cfg, plan, render_mode="rgb_array")
    markers = make_markers()
    policy = policy.to(env.device)

    out_dir = run_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"footwork_{iteration}_{args.distance:g}m" + ("" if args.flight is None else f"_{args.flight:g}s")
    video_path = out_dir / f"{stem}.mp4"
    steps = int(round(args.seconds / env.step_dt))
    picks = set(np.linspace(0, steps - 1, args.sheet_frames).round().astype(int).tolist())
    sheet_frames: list[Image.Image] = []
    torch.manual_seed(args.seed)
    obs, _ = env.reset()
    origin = env.scene.env_origins[0]
    # 渲染器刚启动的几帧是全黑的：先空渲染几帧预热，录像时也跳过全黑的帧
    for _ in range(20):
        env.render()
    writer = imageio.get_writer(video_path, fps=int(round(1.0 / env.step_dt)), codec="libx264", quality=7)
    try:
        for t in range(steps):
            with torch.inference_mode():
                actions = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[1]))
                obs, _, terminated, _, _ = env.step(actions)
            launched = int(env.eval_ball_index[0]) > 0
            # 本局第一球发出之前还没有“要站的位置”，标记藏到地面以下
            depth = 0.0 if launched else -10.0
            target = torch.cat((env.stand_target[0] + origin[:2], origin[2:3] + 0.005 + depth))
            hit = torch.cat((env.hit_point[0] + origin[:2], origin[2:3] + float(env.cfg.hit_ref_height) + depth))
            markers.visualize(translations=torch.stack((target, hit)), marker_indices=torch.tensor([0, 1]))
            frame = env.render()
            if frame.max() == 0:
                continue
            writer.append_data(frame)
            if t in picks:
                base = (env._robot.data.root_pos_w[0, :2] - origin[:2]).cpu()
                dist = float(torch.linalg.norm(base - env.stand_target[0].cpu()))
                phase = PHASE_NAMES.get(int(env.ball_state[0]), "?")
                note = " FELL" if bool(terminated[0]) else ""
                where = f"d={dist:.2f}m" if launched else "d=-"
                sheet_frames.append(annotate(frame, f"t={t * env.step_dt:5.2f}s  {where}  {phase}{note}"))
    finally:
        writer.close()
        env.close()
    sheet_path = out_dir / f"{stem}_sheet.jpg"
    contact_sheet(sheet_frames).save(sheet_path, quality=85)
    print(f"[video] {video_path}\n[video] {sheet_path}", flush=True)


if __name__ == "__main__":
    # simulation_app.close() 默认立即结束进程（Isaac Sim 的 fast_shutdown），出错时 Python 来不及打印报错，所以先自己打印
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code, file=sys.stderr, flush=True)
        raise
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        simulation_app.close()
