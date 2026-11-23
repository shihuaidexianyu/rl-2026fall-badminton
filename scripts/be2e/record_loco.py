"""Record a clean Chinese-annotated MP4 showcase video of a trained Stage 1 be2e locomotion policy.

Example:
    python scripts/be2e/record_loco.py \
        --checkpoint logs/rsl_rl/t1_be2e/2026-11-20_21-04-20_s1_fast/model_2999.pt \
        --output outputs/videos/be2e_s1_loco_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="Path to Stage 1 model_*.pt checkpoint.")
parser.add_argument("--task", default="T1-Be2e-Loco-v0", help="Env task (default: official 1ms T1-Be2e-Loco-v0).")
parser.add_argument("--output", default="outputs/videos/be2e_s1_loco_demo.mp4", help="Output MP4 path.")
parser.add_argument("--tag", default="be2e_s1", help="Short label shown in the HUD.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--seg_seconds", type=float, default=4.2, help="Max duration (s) per movement segment.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.skill import s1b  # noqa: E402
from badmintonlab_game.skill.contract import wrap_to_pi  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eLocoPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import (  # noqa: E402
    T1Be2eLocoEnvCfg,
    T1Be2eLocoFastEnvCfg,
)
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DT = 0.02


def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_TEXT, F_SMALL = _font(32, True), _font(24), _font(19)


def _compose(frame: np.ndarray, lines: list[tuple[str, object, tuple[int, int, int]]], width: int = 760) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    height = sum(getattr(f, "size", 20) + 10 for _, f, _ in lines) + 16
    draw.rounded_rectangle((16, 16, 16 + width, 16 + height), 12, fill=(0, 0, 0, 155))
    cy = 24
    for text, f, color in lines:
        draw.text((30, cy), text, font=f, fill=color)
        cy += getattr(f, "size", 20) + 10
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _badge(frame: np.ndarray, text: str, color: tuple[int, int, int] = (255, 100, 100)) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w = int(draw.textlength(text, font=F_TITLE)) + 28
    x = image.size[0] - w - 16
    draw.rounded_rectangle((x, 16, x + w, 16 + getattr(F_TITLE, "size", 32) + 22), 12, fill=(0, 0, 0, 175))
    draw.text((x + 14, 24), text, font=F_TITLE, fill=color)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def _frame_of(base, eye: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    base.sim.set_camera_view(eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in target))
    return base.render()


def _warm_up(base, eye: torch.Tensor, target: torch.Tensor, steps: int = 30) -> None:
    for _ in range(steps):
        frame = _frame_of(base, eye, target)
        if frame is not None and frame.any():
            return
    print("[record_loco] warning: renderer still empty after warm-up", flush=True)


# Scripted badminton court footwork showcase:
# (title, start_xy, start_yaw_deg, target_xy, target_yaw_deg)
SCENARIOS = [
    ("1/6 前冲上网急停 (前进 2.2m)", (-4.4, 0.0), 0.0, (-2.2, 0.0), 0.0),
    ("2/6 左侧滑步防守 (左移 1.8m · 面朝球网)", (-3.5, -0.9), 0.0, (-3.5, 0.9), 0.0),
    ("3/6 右后斜撤步法 (斜后 2.2m · 面朝球网)", (-2.8, 0.7), 0.0, (-4.6, -0.6), 0.0),
    ("4/6 正向后退回底线 (后退 1.8m · 面朝球网)", (-2.8, 0.0), 0.0, (-4.6, 0.0), 0.0),
    ("5/6 右前斜冲上网 (斜前 2.3m · 面朝球网)", (-4.5, 0.9), 0.0, (-2.5, -0.3), 0.0),
    ("6/6 大角度转身回中 (转身 120° 跑回中场)", (-4.8, -1.2), -120.0, (-3.3, 0.1), 0.0),
]


def main() -> None:
    cfg = T1Be2eLocoFastEnvCfg() if "Fast" in args.task else T1Be2eLocoEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.episode_length_s = 60.0
    cfg.curriculum.enabled = False
    cfg.curriculum.start_level = cfg.curriculum.max_level
    cfg.loco.recoil_env_fraction = 0.0
    if args.device is not None:
        cfg.sim.device = args.device

    start_xy = torch.tensor([-3.5, 0.0])
    start_yaw = {"val": 0.0}
    orig_points = s1b.points
    orig_yaw_range = s1b.YAW_RANGE
    orig_pose_scale = s1b.POSE_SCALE

    s1b.POSE_SCALE = 0.0
    s1b.YAW_RANGE = 0.0
    s1b.points = lambda n, device: (start_xy.to(device).expand(n, 2).clone(), torch.zeros(n, dtype=torch.long))

    raw_env = gym.make(args.task, cfg=cfg, render_mode="rgb_array")
    vec_env = Be2eVecEnv(raw_env)
    base = vec_env.unwrapped
    try:
        runner_cfg = Be2eLocoPPORunnerCfg()
        runner_cfg.seed = args.seed
        runner = OnPolicyRunner(vec_env, runner_cfg.to_dict(), log_dir=None, device=vec_env.device)
        init_s, min_s, max_s = per_joint_std_bounds(base.joint_names)
        runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        runner.load(args.checkpoint, load_optimizer=False)
        policy = runner.alg.policy.eval()

        # Ground markers: green target ring (0) + bright target center (1) + orange robot projection (2)
        dots = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/be2e_loco",
                markers={
                    "ring": sim_utils.SphereCfg(
                        radius=0.035,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.15, 0.95, 0.35), emissive_color=(0.15, 0.95, 0.35)
                        ),
                    ),
                    "center": sim_utils.SphereCfg(
                        radius=0.065,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.85, 0.15), emissive_color=(1.0, 0.85, 0.15)
                        ),
                    ),
                    "robot": sim_utils.SphereCfg(
                        radius=0.04,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.30, 0.10), emissive_color=(1.0, 0.30, 0.10)
                        ),
                    ),
                },
            )
        )

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        writer = imageio.get_writer(
            args.output, fps=int(round(1.0 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
        )

        ring_angles = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
        ring_offsets = torch.stack((0.20 * ring_angles.cos(), 0.20 * ring_angles.sin()), dim=-1)
        summary: list[dict] = []
        warmed = False

        for title, s_xy, s_yaw_deg, t_xy, t_yaw_deg in SCENARIOS:
            start_xy[:] = torch.tensor(s_xy, dtype=torch.float32)
            start_yaw["val"] = math.radians(s_yaw_deg)
            vec_env.reset()

            # Apply exact scripted starting yaw if non-zero
            if abs(start_yaw["val"]) > 1e-4:
                from isaaclab.utils.math import quat_from_euler_xyz

                rstate = base.robot.data.root_state_w.clone()
                z0 = torch.zeros(1, device=base.device)
                rstate[:, 3:7] = quat_from_euler_xyz(z0, z0, torch.tensor([start_yaw["val"]], device=base.device))
                base.robot.write_root_state_to_sim(rstate)
                base.scene.write_data_to_sim()
                base.sim.step(render=False)
                base.scene.update(dt=base.physics_dt)

            # Freeze automatic command scheduler and issue the single scripted target
            base.next_command_time[:] = math.inf
            base.window_end[:] = math.inf
            base.retarget_time[:] = math.inf
            base.planned_commands[:] = 1
            base.issued_commands[:] = 0
            tgt = torch.tensor([t_xy], device=base.device, dtype=torch.float32)
            tgt_yaw = torch.tensor([math.radians(t_yaw_deg)], device=base.device, dtype=torch.float32)
            base._issue_command(torch.tensor([0], device=base.device), tgt, tgt_yaw)
            base.deadline[:] = 30.0
            base._obs_cache = None
            obs = vec_env.get_observations()

            origin = base.scene.env_origins[0].cpu()
            root = base.robot.data.root_pos_w[0].cpu()
            cam_pos = root.clone()
            if not warmed:
                _warm_up(base, cam_pos + torch.tensor([-2.6, -3.5, 2.2]), cam_pos + torch.tensor([0.5, 0.0, 0.55]))
                warmed = True

            settle_steps = 25  # 0.50 s brief stance before command
            max_steps = int(round(args.seg_seconds / DT))
            init_dist = float((root[:2] - origin[:2] - torch.tensor(t_xy)).norm())
            peak_speed = 0.0
            min_dist = init_dist
            arrived_t: float | None = None
            fell = False
            last_frame: np.ndarray | None = None
            post_arrive_hold = 0

            # Hold briefly at start position so viewer sees the initial pose + target ring
            saved_tgt = base.stand_target.clone()
            saved_yaw = base.target_yaw.clone()
            base.stand_target[:] = base._root_local()[:, :2]
            base.target_yaw[:] = base._yaw()
            base._obs_cache = None
            obs = vec_env.get_observations()

            for step in range(settle_steps + max_steps):
                if step == settle_steps:
                    base.stand_target.copy_(saved_tgt)
                    base.target_yaw.copy_(saved_yaw)
                    base.stable_time[:] = 0.0
                    base._obs_cache = None
                    obs = vec_env.get_observations()

                with torch.no_grad():
                    action = policy.act_inference(obs)
                obs, _, dones, _ = vec_env.step(action)

                if bool(dones[0]):
                    # reset_terminated also contains task_done (a completed hold window), so read the fall flag.
                    fell = bool(base.fallen[0])
                    if last_frame is not None:
                        badged = _badge(last_frame, "摔倒" if fell else "结束", (255, 85, 85))
                        for _ in range(35):
                            writer.append_data(badged)
                    break

                data = base.robot.data
                root = data.root_pos_w[0].cpu()
                local_xy = root[:2] - origin[:2]
                dist = float((local_xy - torch.tensor(t_xy)).norm())
                speed = float(data.root_lin_vel_w[0, :2].norm().cpu())
                ang_sp = float(data.root_ang_vel_w[0].norm().cpu())
                yaw_err_deg = math.degrees(float(wrap_to_pi(tgt_yaw - base._yaw())[0].cpu()))
                stable_s = float(base.stable_time[0].cpu())

                moving_phase = step >= settle_steps
                t_move = max(0.0, (step - settle_steps) * DT)
                if moving_phase:
                    peak_speed = max(peak_speed, speed)
                    min_dist = min(min_dist, dist)
                    if arrived_t is None and stable_s >= s1b.STABLE_HOLD - 1e-6:
                        arrived_t = t_move

                # Update 3D target ring (0.20 m S1b radius) + center + robot foot projection
                tgt_w = origin[:2] + torch.tensor(t_xy)
                ring_pts = torch.cat(
                    (tgt_w.unsqueeze(0) + ring_offsets, torch.full((len(ring_offsets), 1), origin[2] + 0.03)), dim=-1
                )
                center_pt = torch.tensor([[tgt_w[0], tgt_w[1], origin[2] + 0.05]])
                robot_pt = torch.tensor([[root[0], root[1], origin[2] + 0.035]])
                all_pts = torch.cat((ring_pts, center_pt, robot_pt), dim=0)
                all_ids = torch.cat(
                    (torch.zeros(len(ring_offsets), dtype=torch.long), torch.tensor([1, 2], dtype=torch.long))
                )
                dots.visualize(all_pts, marker_indices=all_ids)

                # Smooth follow camera showing full half-court & target ring clearly
                mid = 0.72 * root + 0.28 * torch.tensor([tgt_w[0], tgt_w[1], root[2]])
                cam_pos = 0.88 * cam_pos + 0.12 * mid
                focus = torch.tensor([cam_pos[0] + 0.25, cam_pos[1], 0.55])
                eye = torch.tensor([cam_pos[0] - 2.35, cam_pos[1] - 3.35, 2.25])
                frame = _frame_of(base, eye, focus)

                if not moving_phase:
                    status = "准备起步..."
                    st_col = (230, 230, 230)
                elif arrived_t is not None:
                    status = f"✅ 到点稳住 (用时 {arrived_t:.2f} s)"
                    st_col = (120, 255, 150)
                elif dist <= s1b.STABLE_RADIUS:
                    status = f"刹停稳态中 ({stable_s:.2f}/0.30 s)"
                    st_col = (255, 230, 120)
                else:
                    status = f"全速移动中 · t={t_move:.2f} s"
                    st_col = (120, 210, 255)

                lines = [
                    (f"{title}", F_TITLE, (255, 255, 255)),
                    (f"状态：{status}", F_TEXT, st_col),
                    (
                        f"距目标 {dist:4.2f} m  |  水平速度 {speed:4.2f} m/s  |  角速度 {ang_sp:4.2f} rad/s  |  朝向误差 {yaw_err_deg:+5.1f}°",
                        F_TEXT,
                        (235, 235, 235),
                    ),
                    (
                        f"{args.tag} · {args.task} (dt={cfg.sim.dt * 1000:.0f}ms×{cfg.decimation}) · 绿圈=0.20m 达标范围 · 黄点=目标点 · 红点=机器人投影",
                        F_SMALL,
                        (195, 205, 215),
                    ),
                ]
                frame = _compose(frame, lines, width=880)
                last_frame = frame
                writer.append_data(frame)

                if arrived_t is not None:
                    post_arrive_hold += 1
                    if post_arrive_hold >= 45:  # hold 0.9 s after stable arrival so viewer clearly sees crisp stop
                        break

            row = {
                "scenario": title,
                "init_dist_m": round(init_dist, 3),
                "min_dist_m": round(min_dist, 3),
                "peak_speed_mps": round(peak_speed, 3),
                "arrived_s": round(arrived_t, 3) if arrived_t is not None else None,
                "fell": fell,
            }
            summary.append(row)
            print(f"[record_loco] {row}", flush=True)

        writer.close()
        json_path = os.path.splitext(args.output)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {"checkpoint": os.path.abspath(args.checkpoint), "task": args.task, "scenarios": summary},
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[record_loco] saved video: {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB)", flush=True)
    finally:
        s1b.points = orig_points
        s1b.YAW_RANGE = orig_yaw_range
        s1b.POSE_SCALE = orig_pose_scale
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
