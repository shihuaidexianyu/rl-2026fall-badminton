"""录制指令击球最终策略：固定案例、真实碰撞、指令/实测标注和接触慢放。"""

# ruff: noqa: E402,I001
import argparse
import json
import math
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--font", type=Path, required=True)
parser.add_argument("--suite", choices=("standard", "long_range"), default="standard")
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

from badmintonlab_game.tasks.manager_based.badmintonlab_game.strike_env import StrikeEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strike_env_cfg import StrikeEnvCfg
from export import load_policy

CASES = [
    dict(name="正前方 · 中等力度", azimuth=0, speed=8.0),
    dict(name="方向 +40° · 中等力度", azimuth=40, speed=8.0),
    dict(name="方向 −40° · 中等力度", azimuth=-40, speed=8.0),
    dict(name="正前方 · 轻击", azimuth=0, speed=5.0),
    dict(name="正前方 · 重击", azimuth=0, speed=12.0),
    dict(name="移动约1米后击球", azimuth=25, speed=9.0, point=(-2.65, 0.40, 0.95), offset=(-0.90, 0.45), deadline=3.2),
]
if args.suite == "long_range":
    # 全部案例预先固定；同一方向、同一球点，起点及站位都在己方单打场内。
    # 球点在第5级已训练范围边缘，仅扩大移动距离及预约时间。
    CASES = [
        dict(
            name=f"移动{distance}米 · {label}",
            azimuth=0,
            speed=8.0,
            point=(-2.2, 0.8, 1.0),
            offset=(-math.sqrt(1.0 - 0.68**2) * distance, -0.68 * distance),
            deadline=distance + extra,
        )
        for distance in (3, 4, 5)
        for label, extra in (("较短预算", 0.5), ("较长预算", 2.5))
    ]
GREEN, ORANGE = (60, 225, 140), (255, 172, 55)
FONT = ImageFont.truetype(str(args.font), 26)
SMALL = ImageFont.truetype(str(args.font), 20)
TITLE = ImageFont.truetype(str(args.font), 31)


class RecordingStrikeEnv(StrikeEnv):
    """仅在重置前额外保留终局站位，物理、动作和计分沿用原环境。"""

    def _record_results(self, ids, angle, magnitude, timing):
        super()._record_results(ids, angle, magnitude, timing)
        root = self.robot.data.root_pos_w[ids] - self.scene.env_origins[ids]
        self.completed_rows[-1].update(
            root_position=root.cpu(),
            stand_error=(root[:, :2] - self.stand_target[ids]).norm(dim=-1).cpu(),
        )


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def arrow(draw, start, end, color, width=4):
    draw.line((start, end), fill=color, width=width)
    delta = np.asarray(end) - np.asarray(start)
    norm = float(np.linalg.norm(delta))
    if norm < 2:
        return
    unit = delta / norm
    side = np.array([-unit[1], unit[0]])
    tip = np.asarray(end)
    draw.polygon([tuple(tip), tuple(tip - 12 * unit + 5 * side), tuple(tip - 12 * unit - 5 * side)], fill=color)


def annotate(frame, index, case, record, elapsed, measured, ball_xy, slow=False):
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 1280, 116), fill=(17, 23, 33))
    title = "长距离击球测试" if args.suite == "long_range" else "指令击球"
    draw.text((24, 7), f"{title} · 模型5728   {index + 1}/{len(CASES)}  {case['name']}", font=TITLE, fill="white")
    draw.text(
        (24, 54),
        f"预约 {record['deadline']:.1f}s   方位 {case['azimuth']:+d}°   目标速度变化 {case['speed']:g}m/s",
        font=FONT,
        fill=GREEN,
    )
    note = (
        "超出1.5米击球训练范围；固定六例全部保留；黄色标记仅显示真实球轨迹"
        if args.suite == "long_range"
        else "黄色小球/轨迹为真实球位置的可视化标记；每段独立重置"
    )
    draw.text((24, 87), note, font=SMALL, fill=(190, 199, 212))

    # 水平投影只用于帮助看清方向；箭头长度统一按速度变化大小缩放。
    if args.suite == "long_range":
        draw.rounded_rectangle((948, 136, 1262, 508), radius=12, fill=(17, 23, 33))
        draw.text((970, 145), "移动路径 · 俯视", font=FONT, fill="white")

        def xy(point):
            return 966 + (point[0] + 6.7) * 41.0, 418 - (point[1] + 2.59) * 41.0

        draw.rectangle((*xy((-6.7, 2.59)), *xy((0, -2.59))), outline=(115, 127, 143), width=2)
        arrow(draw, xy(record["initial_root"][:2]), xy(record["stand_target"]), GREEN)
        visible = [p for p in record.get("trajectory", []) if p["time"] <= elapsed + 1e-6]
        if len(visible) > 1:
            draw.line([xy(p["xy"]) for p in visible], fill=ORANGE, width=4)
        if visible:
            current = xy(visible[-1]["xy"])
            draw.ellipse((current[0] - 5, current[1] - 5, current[0] + 5, current[1] + 5), fill=ORANGE)
            draw.text((966, 435), f"距目标 {visible[-1]['distance']:.2f}m", font=FONT, fill="white")
        draw.text((966, 478), "绿：起点→目标  橙：实走", font=SMALL, fill="white")
    else:
        draw.rounded_rectangle((948, 136, 1262, 430), radius=12, fill=(17, 23, 33))
        draw.text((970, 145), "冲量方向 · 俯视", font=FONT, fill="white")
        center = np.array([1104.0, 378.0])
        draw.line((968, 378, 1240, 378), fill=(65, 76, 94), width=1)
        draw.line((1104, 188, 1104, 407), fill=(65, 76, 94), width=1)
        goal = np.asarray(record["target_delta_v"])
        scale = 11.5
        arrow(draw, tuple(center), tuple(center + np.array([-goal[1], -goal[0]]) * scale), GREEN)
        if measured is not None:
            arrow(draw, tuple(center), tuple(center + np.array([-measured[1], -measured[0]]) * scale), ORANGE)
        draw.text((966, 397), "绿：指令   橙：实测", font=SMALL, fill="white")

    draw.rectangle((0, 624, 1280, 720), fill=(17, 23, 33))
    mode = "接触慢放 ×0.25" if slow else "正常速度"
    draw.text((24, 632), f"{mode}   t={elapsed:.2f}s", font=FONT, fill="white")
    if record.get("result"):
        r = record["result"]
        status = "达标" if r["success"] else "未达标"
        if r["fall"]:
            status += " · 摔倒"
        result_text = (
            f"{status}   方向 {r['angle_error']:.1f}°   大小误差 {r['magnitude_error']:.1%}   时间误差 {1000 * r['time_error']:.1f}ms"
            if r["hit"]
            else f"{status} · 未触球   结束距目标 {r['stand_error']:.2f}m"
        )
        draw.text(
            (390, 632),
            result_text,
            font=FONT,
            fill=ORANGE,
        )
    elif measured is not None:
        draw.text((390, 632), f"已触球   实测速度变化 {np.linalg.norm(measured):.2f}m/s", font=FONT, fill=ORANGE)
    else:
        draw.text((390, 632), "移动 / 准备击球", font=FONT, fill="white")
    draw.text((24, 677), "当前为课程投放球展示；尚未进行正式比赛过网与连续回合验收", font=SMALL, fill=(190, 199, 212))
    return np.asarray(im)


def make_markers():
    return VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/StrikeDemo",
            markers={
                "ball": sim_utils.SphereCfg(
                    radius=0.025, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.8, 0.08))
                ),
                "trail": sim_utils.SphereCfg(
                    radius=0.010, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.04))
                ),
                "stand": sim_utils.CylinderCfg(
                    radius=0.20,
                    height=0.008,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.55, 0.25)),
                ),
            },
        )
    )


def set_case(env, case):
    point = torch.tensor(case.get("point", (-3.0, 0.0, 1.0)), device=env.device)
    env.strike_target[0] = point
    env.stand_target[0] = point[:2] + torch.tensor((-0.45, 0.45), device=env.device)
    root = env.robot.data.root_state_w.clone()
    root[0, :2] = env.stand_target[0] + torch.tensor(case.get("offset", (-0.15, -0.10)), device=env.device)
    root[0, :3] += env.scene.env_origins[0] * torch.tensor((1.0, 1.0, 0.0), device=env.device)
    env.robot.write_root_pose_to_sim(root[:, :7])
    env.distance_prev[0] = (root[0, :2] - env.scene.env_origins[0, :2] - env.stand_target[0]).norm()
    env.deadline[0] = case.get("deadline", 2.3)
    az, el = math.radians(case["azimuth"]), 0.7
    vector = torch.tensor((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)), device=env.device)
    env.target_impulse[0] = vector * case["speed"] * env.cfg.shuttle_mass
    env.scene.write_data_to_sim()
    env.completed_rows.clear()
    obs = env.observation_manager.compute(update_history=False)
    return obs, {
        "case": case,
        "deadline": float(env.deadline[0]),
        "target_point": point.cpu().tolist(),
        "target_delta_v": (env.target_impulse[0] / env.cfg.shuttle_mass).cpu().tolist(),
        "stand_target": env.stand_target[0].cpu().tolist(),
        "initial_distance": float(env.distance_prev[0]),
        "initial_root": root[0].cpu().tolist(),
        "initial_joints": env.robot.data.joint_pos[0].cpu().tolist(),
    }


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cfg = StrikeEnvCfg()
    cfg.stage, cfg.scene.num_envs, cfg.old_probability = 5, 1, 0.0
    cfg.seed, cfg.evaluation, cfg.sim.device = 20261107, True, args.device
    # 长预约仍等待击球，不能被原6秒回合上限提前截断。
    cfg.episode_length_s = max(6.0, max(c.get("deadline", 2.3) for c in CASES) + cfg.recovery_s + 1.0)
    cfg.viewer.origin_type, cfg.viewer.env_index = "env", 0
    cfg.viewer.eye, cfg.viewer.lookat = (-5.5, -3.7, 2.35), (-2.55, 0.25, 0.83)
    if args.suite == "long_range":
        cfg.viewer.eye, cfg.viewer.lookat = (-8.0, -7.0, 5.0), (-4.10, -0.45, 0.70)
    cfg.viewer.resolution = (1280, 720)
    cfg.sim.render_interval = cfg.decimation * 2
    env = RecordingStrikeEnv(cfg, render_mode="rgb_array")
    policy = load_policy(args.checkpoint)[0].to(env.device).eval()
    markers = make_markers()
    records, snapshots = [], []
    fps = round(1 / (2 * env.step_dt))
    path = args.out / ("strike_long_range.mp4" if args.suite == "long_range" else "strike_final_demo.mp4")
    try:
        with imageio.get_writer(
            path, fps=fps, codec="libx264", quality=8, macro_block_size=2, ffmpeg_params=["-movflags", "+faststart"]
        ) as writer:
            for index, case in enumerate(CASES):
                print(f"录制案例 {index + 1}/{len(CASES)}: {case['name']}", flush=True)
                torch.manual_seed(cfg.seed)
                with torch.no_grad():
                    env.reset()
                    obs, record = set_case(env, case)
                    if args.suite == "long_range":
                        start, target = record["initial_root"], record["stand_target"]
                        assert -6.7 <= start[0] <= 0 and abs(start[1]) <= 2.59
                        assert -6.7 <= target[0] <= 0 and abs(target[1]) <= 2.59
                    record["trajectory"] = [
                        {"time": 0.0, "xy": record["initial_root"][:2], "distance": record["initial_distance"]}
                    ]
                    saved, trail = [], []
                    markers.visualize(
                        translations=torch.tensor([[0, 0, -10]], device=env.device), marker_indices=torch.tensor([0])
                    )
                    for _ in range(12):
                        env.sim.render()
                        env.render()
                    steps = round((record["deadline"] + cfg.recovery_s) / env.step_dt) + 5
                    for step in range(steps):
                        action = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[1]))
                        obs, *_ = env.step(action)
                        elapsed = (step + 1) * env.step_dt
                        if env.completed_rows:
                            record["result"] = {key: value[0].tolist() for key, value in env.completed_rows[0].items()}
                            r = record["result"]
                            record["trajectory"].append(
                                {"time": elapsed, "xy": r["root_position"][:2], "distance": r["stand_error"]}
                            )
                            break
                        root_xy = (env.robot.data.root_pos_w[0, :2] - env.scene.env_origins[0, :2]).cpu().tolist()
                        record["trajectory"].append(
                            {
                                "time": elapsed,
                                "xy": root_xy,
                                "distance": float(
                                    (
                                        env.robot.data.root_pos_w[0, :2]
                                        - env.scene.env_origins[0, :2]
                                        - env.stand_target[0]
                                    ).norm()
                                ),
                            }
                        )
                        if step % 2:
                            continue
                        measured = None
                        if bool(env.hit_seen[0]):
                            measured = (env.measured_impulse[0] / cfg.shuttle_mass).cpu().numpy().copy()
                            record.setdefault("hit_time", float(env.hit_time[0]))
                        ball = env.ball.data.root_pos_w[0].clone()
                        if bool(env.released[0]):
                            trail.append(ball.clone())
                        positions = [ball if bool(env.released[0]) else torch.tensor((0, 0, -10), device=env.device)]
                        kinds = [0]
                        positions += trail[-55:]
                        kinds += [1] * len(trail[-55:])
                        positions.append(
                            torch.cat((env.stand_target[0], torch.tensor([0.012], device=env.device)))
                            + env.scene.env_origins[0]
                        )
                        kinds.append(2)
                        markers.visualize(translations=torch.stack(positions), marker_indices=torch.tensor(kinds))
                        frame = env.render()
                        for _ in range(30):
                            if frame is not None and frame.max() > 0:
                                break
                            env.sim.render()
                            frame = env.render()
                        if frame is None or frame.max() == 0:
                            raise RuntimeError("空白渲染帧，停止生成录像")
                        saved.append((frame.copy(), elapsed, measured, ball[:2].cpu().tolist()))
                    if "result" not in record:
                        raise RuntimeError(f"案例未完成，不能用下个回合结果替代：{case}")
                hit = record.get("hit_time", record["deadline"])
                for frame, elapsed, measured, xy in saved:
                    # 结果只在触球后显示，先前帧保留其真实的进行中状态。
                    visible = (
                        record
                        if record["result"]["hit"] and elapsed >= hit + 0.05
                        else {k: v for k, v in record.items() if k != "result"}
                    )
                    writer.append_data(annotate(frame, index, case, visible, elapsed, measured, xy))
                slow = [(f, t, m, xy) for f, t, m, xy in saved if hit - 0.20 <= t <= hit + 0.24]
                for frame, elapsed, measured, xy in slow:
                    replay = annotate(frame, index, case, record, elapsed, measured, xy, slow=True)
                    for _ in range(4):
                        writer.append_data(replay)
                final = annotate(saved[-1][0], index, case, record, saved[-1][1], saved[-1][2], saved[-1][3])
                for _ in range(fps // 2):
                    writer.append_data(final)
                image_index = min(range(len(saved)), key=lambda j: abs(saved[j][1] - hit - 0.12))
                snap = saved[image_index]
                snapshots.append(Image.fromarray(annotate(snap[0], index, case, record, snap[1], snap[2], snap[3])))
                records.append(record)
                write_json(
                    args.out / "manifest.json",
                    {
                        "checkpoint": str(args.checkpoint),
                        "fps": fps,
                        "seed": cfg.seed,
                        "suite": args.suite,
                        "episode_length_s": cfg.episode_length_s,
                        "selection": "案例在录制前固定，保留全部成功和失败",
                        "records": records,
                    },
                )
                print(f"案例完成: {record['result']}", flush=True)
        sheet = Image.new("RGB", (1280, 1080))
        for i, shot in enumerate(snapshots):
            sheet.paste(shot.resize((640, 360)), ((i % 2) * 640, (i // 2) * 360))
        sheet.save(args.out / "preview.jpg", quality=90)
        snapshots[0].save(args.out / "cover.jpg", quality=90)
        write_json(
            args.out / "render.done.json",
            {"complete": True, "video": str(path), "cases": len(records), "checkpoint": str(args.checkpoint)},
        )
        print(f"录像完成：{path}", flush=True)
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
