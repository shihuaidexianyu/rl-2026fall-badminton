"""以同一连续考题、固定镜头录制 M1-b 起点与三条最终策略，输出四格对比视频。"""

# ruff: noqa: E402,I001
import argparse
import datetime as dt
import json
import subprocess
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seconds-per-case", type=float, default=6.8)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import imageio.v2 as imageio
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_env_cfg import ContinuationControlCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_eval import (
    ContinuationEvalEnv,
    build_continuation_plan,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.footwork_eval import CENTER, prepare_ready_cfg
from export import load_policy
from footwork_runs import find_run_dir, split_run_spec

SPECS = [
    ("baseline", "Baseline M1-b @11000", "fw_m1b@11000"),
    ("control", "Control @11499", "fw_m1b_ctrl@11499"),
    ("time", "Time @11499", "fw_m1b_time@11499"),
    ("sequence", "Sequence @11499", "fw_m1b_seq@11499"),
]
# 预先固定案例，不按哪条策略成功挑片；从正式连续考题中取条件。
CASES = [
    ("Right-front", {"approach_deg": 0, "turn_deg": 315, "gap_s": 0.2, "distance_m": 2.0, "budget_s": 2.0}),
    ("Reverse", {"approach_deg": 0, "turn_deg": 180, "gap_s": 0.5, "distance_m": 1.0, "budget_s": 1.5}),
    ("Wait", {"approach_deg": 0, "turn_deg": None, "gap_s": 1.0, "distance_m": 0.0, "budget_s": 1.5}),
]
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
SMALL_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def annotate(frame, title, case_name, case, elapsed, env):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 68), fill=(16, 20, 27))
    draw.text((10, 4), title, font=FONT, fill="white")
    draw.text((10, 30), f"{case_name}: B {case['distance_m']:g}m / {case['budget_s']:g}s; gap {case['gap_s']:g}s",
              font=SMALL_FONT, fill=(220, 225, 235))
    stage = int(env.exam_stage[0])
    phase = "before A" if stage == 0 else "A" if stage == 1 else "B"
    if bool(env.exam_done[0]):
        phase += " done"
    base = env._robot.data.root_pos_w[0, :2] - env.scene.env_origins[0, :2]
    distance = float(torch.linalg.norm(base - env.stand_target[0])) if stage else None
    state = f"t={elapsed:4.2f}s  {phase}  target={'-' if distance is None else f'{distance:.2f}m'}"
    if bool(env.exam_fell[0]):
        state += "  FELL"
    draw.rectangle((0, image.height - 28, image.width, image.height), fill=(16, 20, 27))
    draw.text((10, image.height - 24), state, font=SMALL_FONT, fill="white")
    return np.asarray(image)


def make_markers():
    return VisualizationMarkers(VisualizationMarkersCfg(
        prim_path="/Visuals/Comparison",
        markers={
            "target": sim_utils.CylinderCfg(
                radius=0.3, height=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 0.2))),
            "hit": sim_utils.SphereCfg(
                radius=0.05,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 1.0))),
        },
    ))


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    full_plan = build_continuation_plan(repeats=1)
    selected = []
    for _, case in CASES:
        selected.append(next(i for i, condition in enumerate(full_plan["conditions"])
                             if all(condition[k] == v for k, v in case.items())))
    plan = {**full_plan, "rows": full_plan["rows"][:1].clone()}
    cfg = prepare_ready_cfg(ContinuationControlCfg(), 1, episode_length_s=args.seconds_per_case + 5)
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.feeder_start = {"x": (3.0, 3.0), "y": (0.0, 0.0), "z": (2.0, 2.0)}
    for actuator in cfg.scene.robot_0.actuators.values():
        actuator.min_delay = 5
        actuator.max_delay = 5
    cfg.viewer.origin_type = "env"
    cfg.viewer.env_index = 0
    cfg.viewer.eye = (CENTER[0] - 2.2, -3.8, 2.2)
    cfg.viewer.lookat = (CENTER[0] + 0.9, -0.3, 0.65)
    cfg.viewer.resolution = (640, 360)
    cfg.sim.render_interval = cfg.decimation * 2
    env = ContinuationEvalEnv(cfg, plan, render_mode="rgb_array")
    markers = make_markers()
    steps = 2 * round(args.seconds_per_case / env.step_dt / 2)
    fps = round(1 / (2 * env.step_dt))
    snapshots = {}
    results = {}
    manifest = {"seed": args.seed, "seconds_per_case": steps * env.step_dt, "fps": fps,
                "cases": [dict(name=name, **case) for name, case in CASES],
                "camera": {"eye": cfg.viewer.eye, "lookat": cfg.viewer.lookat}, "policies": []}
    try:
        for key, title, spec in SPECS:
            name, iteration = split_run_spec(spec)
            checkpoint = find_run_dir(name) / f"model_{iteration}.pt"
            policy = load_policy(checkpoint)[0].to(env.device)
            manifest["policies"].append({"name": title, "spec": spec, "checkpoint": str(checkpoint)})
            video = args.out / f"{key}.mp4"
            results[key] = []
            with imageio.get_writer(video, fps=fps, codec="libx264", quality=8, macro_block_size=2) as writer:
                for case_index, (case_name, case) in enumerate(CASES):
                    print(f"开始 {spec} / {case_name}", flush=True)
                    env._exam_running = False
                    env.exam_plan[0] = full_plan["rows"][selected[case_index]].to(env.device)
                    torch.manual_seed(args.seed)
                    obs, _ = env.reset()
                    env.begin_exam()
                    markers.visualize(translations=torch.tensor([[0, 0, -10], [0, 0, -10]], device=env.device),
                                      marker_indices=torch.tensor([0, 1]))
                    for _ in range(20):
                        env.sim.render()
                        env.render()
                    # 同一环境会反复 reset；保留普通张量，避免后续 reset 原地更新 inference tensor。
                    with torch.no_grad():
                        for step in range(steps):
                            action = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[1]))
                            obs, *_ = env.step(action)
                            if step % 2:
                                continue
                            origin = env.scene.env_origins[0]
                            depth = 0 if int(env.exam_stage[0]) else -10
                            target = torch.cat((env.stand_target[0] + origin[:2], origin[2:3] + 0.005 + depth))
                            hit = torch.cat((env.hit_point[0] + origin[:2], origin[2:3] + cfg.hit_ref_height + depth))
                            markers.visualize(translations=torch.stack((target, hit)),
                                              marker_indices=torch.tensor([0, 1]))
                            frame = env.render()
                            # 第一次创建 RGB 读取器后，渲染管线还需预热；不推进物理时间。
                            for _ in range(40):
                                if frame is not None and frame.max() > 0:
                                    break
                                env.sim.render()
                                frame = env.render()
                            if frame is None or frame.max() == 0:
                                raise RuntimeError("渲染得到空白帧，不能输出伪录像")
                            frame = annotate(frame, title, case_name, case, (step + 1) * env.step_dt, env)
                            writer.append_data(frame)
                            if step == 2 * round(5.2 / env.step_dt / 2):
                                snapshots[key, case_index] = Image.fromarray(frame)
                    records = env.result_rows()
                    results[key].append({"case": case_name, "ok": records["ok"][0].tolist(),
                                         "seen": records["seen"][0].tolist(), "fell": bool(records["fell"][0])})
                    print(f"完成 {spec} / {case_name}: {results[key][-1]}", flush=True)
            del policy
        # 每个案例一行四格缩略图；整张表保留所有三个预设案例。
        sheet = Image.new("RGB", (4 * 640, 3 * 360))
        for col, (key, _, _) in enumerate(SPECS):
            for row in range(len(CASES)):
                sheet.paste(snapshots[key, row], (col * 640, row * 360))
        sheet.save(args.out / "comparison_sheet.jpg", quality=90)
        preview = Image.new("RGB", (1280, 720))
        for i, (key, _, _) in enumerate(SPECS):
            preview.paste(snapshots[key, 0], ((i % 2) * 640, (i // 2) * 360))
        preview.save(args.out / "comparison_preview.jpg", quality=90)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for key, _, _ in SPECS:
            command += ["-i", str(args.out / f"{key}.mp4")]
        command += ["-filter_complex", "[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "19",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out / "comparison.mp4")]
        subprocess.run(command, check=True)
        manifest["rendered_cases"] = results
        write_json(args.out / "manifest.json", manifest)
        write_json(args.out / "comparison.done.json", {
            "complete": True, "time": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
            "outputs": [str(args.out / name) for name in ("comparison.mp4", "comparison_preview.jpg", "comparison_sheet.jpg")],
        })
        print(f"四格对比完成：{args.out / 'comparison.mp4'}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
