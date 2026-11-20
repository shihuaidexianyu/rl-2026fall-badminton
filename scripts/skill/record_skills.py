"""Record scripted demonstration videos of trained T1 skill policies (viewing only, not an evaluation).

Footwork: the robot is placed facing the net and given straight-line heading-frame velocity commands in
eight directions and several speeds (settle -> run -> stop per segment).  Swing: the ball-free stationary
racket-trajectory task with a forced grid of contact offsets and heights.  Each clip gets a Chinese overlay
with the command/target and the measured result; a JSON summary is written next to the videos.

    python scripts/skill/record_skills.py --mode footwork --checkpoint X --tag speed_probe_400 --caps 2.0,1.6,1.25
    python scripts/skill/record_skills.py --mode swing --checkpoint X --tag static_band_400
"""

import argparse
import json
import math
import os
import sys
import types

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", choices=("footwork", "swing"), required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--tag", required=True, help="Checkpoint label printed on every frame, e.g. speed_probe_400.")
parser.add_argument("--output_dir", default="outputs/videos")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--speeds", default="0.5,1.0,1.5,2.0")
parser.add_argument("--directions", default="0,45,90,135,180,-135,-90,-45", help="Heading-frame degrees, 0 = forward.")
parser.add_argument("--caps", default=None, help="Trained forward,lateral,backward caps of this checkpoint (label).")
parser.add_argument("--preview", action="store_true", help="Only write a few PNG frames of the first clip.")
parser.add_argument("--limit", type=int, default=0, help="Record only the first N clips (0 = all).")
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
from rsl_rl.runners import OnPolicyRunner

import gymnasium as gym

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill import racket_trajectory, s1b
from badmintonlab_game.skill.contract import world_to_heading
from badmintonlab_game.skill.obs_layout import MODE_STRIKE
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.skill.speed_curriculum import cap_along
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1SkillEnvCfg, T1StaticReturnEnvCfg

install_ppo_classes()

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DIRECTION_NAMES = {0: "前进", 45: "左前", 90: "左移", 135: "左后", 180: "后退", -135: "右后", -90: "右移", -45: "右前"}
DT = 0.02


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size, index=2)  # index 2 = Simplified Chinese


F_TITLE, F_TEXT, F_SMALL = font(34, True), font(26), font(20)


def panel(draw, xy, lines, width):
    """Semi-transparent text box; ``lines`` are (text, font, color)."""
    x, y = xy
    height = sum(f.size + 10 for _, f, _ in lines) + 14
    draw.rounded_rectangle((x, y, x + width, y + height), 12, fill=(0, 0, 0, 150))
    cy = y + 8
    for text, f, color in lines:
        draw.text((x + 14, cy), text, font=f, fill=color)
        cy += f.size + 10


def compose(frame, lines, width=640, extra=None):
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    panel(draw, (16, 16), lines, width)
    if extra is not None:
        extra(draw, image.size)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def badge(frame, text, color=(255, 230, 120)):
    """Small label in the top-right corner (does not cover the main panel)."""
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w = int(draw.textlength(text, font=F_TITLE)) + 28
    x = image.size[0] - w - 16
    draw.rounded_rectangle((x, 16, x + w, 16 + F_TITLE.size + 22), 12, fill=(0, 0, 0, 170))
    draw.text((x + 14, 24), text, font=F_TITLE, fill=color)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def load_policy(env):
    runner_cfg = SkillPPORunnerCfg()
    runner_cfg.seed = args.seed
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    return runner.alg.policy.eval()


def markers(path, colors_radii):
    cfg = VisualizationMarkersCfg(
        prim_path=path,
        markers={
            name: sim_utils.SphereCfg(
                radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color)
            )
            for name, (color, radius) in colors_radii.items()
        },
    )
    return VisualizationMarkers(cfg)


def frame_of(base, eye, target):
    base.sim.set_camera_view(eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in target))
    return base.render()


class Writer:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.writer = imageio.get_writer(
            path, fps=int(round(1 / DT)), codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8
        )
        self.frames = 0

    def add(self, frame, repeat=1):
        for _ in range(repeat):
            self.writer.append_data(frame)
            self.frames += 1

    def close(self):
        self.writer.close()


def warm_up(base, eye, target, steps=30):
    """The RTX annotator returns empty frames while it warms up; render until real pixels arrive."""
    for _ in range(steps):
        frame = frame_of(base, eye, target)
        if frame.any():
            return
    print("[record] warning: renderer still empty after warm-up")


# ====================================================================== footwork
def footwork():
    speeds = [float(v) for v in args.speeds.split(",")]
    directions = [int(v) for v in args.directions.split(",")]
    caps = [float(v) for v in args.caps.split(",")] if args.caps else None

    cfg = T1SkillEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.curriculum.enabled = False  # omnidirectional, official random 10-40 ms delay
    cfg.task_weights = (1.0, 0.0, 0.0, 0.0, 0.0)
    if args.device is not None:
        cfg.sim.device = args.device

    start = torch.zeros(2)
    # viewer-only placement: face the net (yaw 0), no joint spread, start where the run stays on the court
    s1b.YAW_RANGE = 0.0
    s1b.POSE_SCALE = 0.0
    s1b.points = lambda n, device: (start.to(device).expand(n, 2).clone(), torch.zeros(n, dtype=torch.long))

    env = SkillVecEnv(gym.make("T1-Skill-Move-v0", cfg=cfg, render_mode="rgb_array"))
    base = env.unwrapped
    policy = load_policy(env)
    dots = markers("/Visuals/footwork", {"cmd": ((0.1, 0.35, 1.0), 0.03), "act": ((1.0, 0.2, 0.0), 0.03)})
    out_dir = os.path.join(args.output_dir, f"footwork_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)
    overview = None if args.preview else Writer(os.path.join(out_dir, "all_directions.mp4"))
    cam = {"pos": None}
    summary = []

    clips = [(d, v) for d in directions for v in speeds]
    if args.limit:
        clips = clips[: args.limit]
    per_direction = {}
    for index, (deg, speed) in enumerate(clips):
        rad = math.radians(deg)
        unit = torch.tensor([math.cos(rad), math.sin(rad)])
        run_s = min(3.0, max(2.0, 4.0 / speed))
        travel = speed * run_s
        start[:] = torch.tensor([-3.9, 0.0]) - unit * travel / 2
        cap = float(cap_along(unit.unsqueeze(0), torch.tensor(caps))[0]) if caps else None
        name = DIRECTION_NAMES.get(deg, f"{deg}°")

        env.reset()
        base.next_resample[:] = math.inf
        base.vel_cmd_h[:] = 0.0
        base.yaw_rate_cmd[:] = 0.0
        base._obs_cache = None
        obs = env.get_observations()
        root = base.robot.data.root_pos_w[0].cpu()
        cam["pos"] = root.clone()
        warm_up(base, root + torch.tensor([-2.4, -3.2, 1.9]), root + torch.tensor([0.4, 0.0, 0.55]))

        settle_s, stop_s = 1.0, 1.4
        total = int(round((settle_s + run_s + stop_s) / DT))
        along, rel_err, peak, fell, last = [], [], 0.0, False, None
        if deg not in per_direction and not args.preview:
            per_direction[deg] = Writer(os.path.join(out_dir, f"dir_{deg:+04d}_{name}.mp4"))
        for k in range(total):
            t = k * DT
            running = settle_s <= t < settle_s + run_s
            # set before the step: obs_{t+1} carries the new command, exactly as a resample inside step()
            base.vel_cmd_h[:] = (unit * speed).to(base.device) if running else 0.0
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy.act_inference(obs))
            if bool(dones[0]):  # the env already auto-reset: keep the last real frame
                fell = bool(base.reset_terminated[0])
                if last is not None:
                    frame = badge(last, "摔倒" if fell else "回合结束", (255, 80, 80))
                    if not args.preview:
                        overview.add(frame, 40)
                        per_direction[deg].add(frame, 40)
                break
            data = base.robot.data
            yaw = base._yaw()
            vel_h = world_to_heading(data.root_lin_vel_w[:, :2], yaw)[0].cpu()
            v_along = float((vel_h * unit).sum())
            horizontal = float(vel_h.norm())
            if running and t >= settle_s + 1.0:
                along.append(v_along)
                rel_err.append(min(1.0, float((vel_h - unit * speed).norm()) / speed))
            if running:
                peak = max(peak, horizontal)

            # camera: low-pass follow of the root so body sway does not shake the view
            root = data.root_pos_w[0].cpu()
            cam["pos"] = 0.9 * cam["pos"] + 0.1 * root
            focus = cam["pos"].clone()
            focus[2] = 0.0
            # ground dots: commanded (blue) and measured (orange) velocity, 0.6 s ahead
            c, s = math.cos(float(yaw[0])), math.sin(float(yaw[0]))
            cmd_w = torch.tensor([c * unit[0] - s * unit[1], s * unit[0] + c * unit[1]]) * (speed if running else 0.0)
            act_w = data.root_lin_vel_w[0, :2].cpu()
            pts, ids = [], []
            for which, vec in ((0, cmd_w), (1, act_w)):
                for j in range(1, 9):
                    p = torch.tensor([root[0], root[1], 0.04 + 0.03 * which]) + torch.cat(
                        (vec * 0.6 * j / 8, torch.zeros(1))
                    )
                    pts.append(p)
                    ids.append(which)
            dots.visualize(torch.stack(pts), marker_indices=torch.tensor(ids))
            frame = frame_of(base, focus + torch.tensor([-2.4, -3.2, 2.2]), focus + torch.tensor([0.4, 0.0, 0.55]))

            phase = "起步前站立" if t < settle_s else ("跑动中" if running else "停止指令（应刹停站稳）")
            over = caps is not None and speed > cap + 1e-6
            lines = [
                (f"步法 · {name} {speed:.1f} m/s", F_TITLE, (255, 255, 255)),
                (f"阶段：{phase}   t={t:4.2f} s", F_TEXT, (230, 230, 230)),
                (
                    f"指令 {speed if running else 0.0:4.2f} m/s → 实测沿指令 {v_along:+4.2f} m/s（水平合速 {horizontal:4.2f}）",
                    F_TEXT,
                    (120, 200, 255),
                ),
            ]
            if caps is not None:
                note = "（超过该方向课程上限）" if over else "（在课程上限内）"
                lines.append(
                    (
                        f"测速课程在该方向的上限 {cap:.2f} m/s {note}",
                        F_SMALL,
                        (255, 160, 120) if over else (180, 230, 180),
                    )
                )
            lines.append((f"{args.tag} · 蓝点=指令速度 红点=实际速度 · 面朝球网", F_SMALL, (200, 200, 200)))
            frame = compose(frame, lines, width=760)
            last = frame
            if args.preview:
                if k in (int(settle_s / DT) + 60, total - 10):
                    Image.fromarray(frame).save(os.path.join(out_dir, f"preview_{index}_{k}.png"))
            else:
                overview.add(frame)
                per_direction[deg].add(frame)
        row = {
            "direction_deg": deg,
            "direction": name,
            "command_mps": speed,
            "trained_cap_mps": cap,
            "mean_along_speed_mps": float(np.mean(along)) if along else None,
            "mean_rel_error": float(np.mean(rel_err)) if rel_err else None,
            "peak_speed_mps": peak,
            "fell": fell,
        }
        summary.append(row)
        print(
            f"[footwork] {name:>3} {speed:.1f} m/s cap={cap if cap else float('nan'):.2f} "
            f"along={row['mean_along_speed_mps'] or float('nan'):.2f} err={row['mean_rel_error'] or float('nan'):.2f} "
            f"peak={peak:.2f} fell={fell}",
            flush=True,
        )
        if args.preview:
            break
    for writer in [overview, *per_direction.values()]:
        if writer is not None:
            writer.close()
    write_summary(out_dir, {"mode": "footwork", "caps_forward_lateral_backward": caps, "clips": summary})
    env.close()


# ====================================================================== swing
def swing():
    cfg = T1StaticReturnEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    if args.device is not None:
        cfg.sim.device = args.device
    env = SkillVecEnv(gym.make("T1-Skill-StaticReturn-v0", cfg=cfg, render_mode="rgb_array"))
    base = env.unwrapped
    policy = load_policy(env)
    tcfg, scfg = base.cfg.racket_trajectory, base.cfg.static_return_rewards
    forced = {}

    def plan(self, ids):
        """``_plan_static_return`` with a forced contact offset, height, speed and t* (same planner call)."""
        m, dev = len(ids), self.device
        root = self._root_local()[ids, :2]
        offset = torch.tensor(self.serve_ref.stance_offset_xy, device=dev, dtype=torch.float)
        target = torch.empty((m, 3), device=dev)
        target[:, :2] = root - offset + torch.tensor(forced["dxy"], device=dev)
        target[:, 2] = forced["z"]
        hit_time = torch.full((m,), math.ceil(forced["t"] / self.step_dt - 1e-6) * self.step_dt, device=dev)
        normal = torch.tensor(self.serve_ref.impact.normal, device=dev).expand(m, 3)
        velocity = forced["speed"] * normal
        self.mode[ids] = MODE_STRIKE
        self.strike_point[ids] = target
        self.strike_time[ids] = hit_time
        self.strike_vel[ids] = velocity
        self.target_racket_pos_w[ids] = target + self.scene.env_origins[ids]
        self.target_racket_vel_w[ids] = velocity
        self.target_racket_normal_w[ids] = normal
        self._plan_racket_trajectory(ids)
        self.window_end[ids] = hit_time + self.cfg.static_return.episode_post_hit_s

    base._plan_static_return = types.MethodType(plan, base)
    dots = markers(
        "/Visuals/swing",
        {
            "target": ((1.0, 0.1, 0.1), 0.035),
            "path": ((1.0, 0.85, 0.1), 0.012),
            "dir": ((0.85, 0.2, 1.0), 0.014),
            "sweet": ((0.1, 1.0, 0.3), 0.022),
        },
    )
    out_dir = os.path.join(args.output_dir, f"swing_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)
    overview = None if args.preview else Writer(os.path.join(out_dir, "all_swings.mp4"))

    lo, hi = base.cfg.static_return.hit_height
    jitter = base.cfg.static_return.xy_jitter
    grid = []
    for z in (0.9, 1.0, 1.1):
        for dxy, where in (
            ((0.0, 0.0), "正中"),
            ((jitter, 0.0), f"靠前 {jitter * 100:.0f} cm"),
            ((-jitter, 0.0), f"靠后 {jitter * 100:.0f} cm"),
            ((0.0, jitter), f"偏左 {jitter * 100:.0f} cm"),
            ((0.0, -jitter), f"偏右 {jitter * 100:.0f} cm"),
        ):
            grid.append((dxy, where, z, True))
    for dxy, where, z in (
        ((0.0, 0.0), "正中", 0.80),
        ((0.0, 0.0), "正中", 1.25),
        ((0.20, 0.0), "靠前 20 cm", 1.0),
        ((0.0, -0.20), "偏右 20 cm", 1.0),
    ):
        grid.append((dxy, where, z, False))
    if args.limit:
        grid = grid[: args.limit]

    summary = []
    speed, t_star = 8.0, 1.2
    for index, (dxy, where, z, inside) in enumerate(grid):
        forced.update(dxy=dxy, z=z, speed=speed, t=t_star)
        env.reset()
        obs = env.get_observations()
        data = base.robot.data
        root = data.root_pos_w[0].cpu()
        target = base.target_racket_pos_w[0].cpu()
        focus = torch.tensor([target[0], (root[1] + target[1]) / 2, 0.85])
        eye = focus + torch.tensor([1.9, -2.6, 0.75])
        warm_up(base, eye, focus)

        # planned reference path (yellow) and terminal velocity direction (orange)
        times = torch.linspace(0.0, float(base.strike_time[0]) + tcfg.recovery_s, 48, device=base.device)
        n = len(times)

        def rep(x):
            return x[0:1].expand(n, *x.shape[1:])

        path, _, _ = racket_trajectory.evaluate(
            times,
            rep(base.strike_time),
            rep(base.traj_start_pos_w),
            rep(base.traj_start_normal_w),
            rep(base.target_racket_pos_w),
            rep(base.target_racket_vel_w),
            rep(base.target_racket_normal_w),
            rep(base.traj_swing_duration),
            rep(base.traj_backswing_distance),
            rep(base.traj_follow_duration),
            rep(base.traj_follow_distance),
            tcfg.recovery_s,
        )
        direction = base.target_racket_vel_w[0].cpu() / speed
        arrow = torch.stack([target + direction * 0.04 * j for j in range(1, 9)])
        static_pts = torch.cat((target.unsqueeze(0), path.cpu(), arrow))
        static_ids = torch.cat((torch.zeros(1), torch.ones(n), torch.full((8,), 2))).long()

        result, frames, impact_index = None, [], None
        total = int(round((float(base.strike_time[0]) + base.cfg.static_return.episode_post_hit_s) / DT))
        for k in range(total + 15):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy.act_inference(obs))
            if bool(dones[0]):  # auto-reset already happened; the last real frame is in ``frames``
                if bool(base.reset_terminated[0]) and frames:
                    frames.extend([badge(frames[-1], "摔倒", (255, 80, 80))] * 40)
                break
            t = (k + 1) * DT
            sweet = data.body_link_pos_w[0, base.sweet_id].cpu()
            speed_now = float(data.body_com_lin_vel_w[0, base.sweet_id].norm())
            if result is None and bool(base.racket_state_paid[0]):
                result = {
                    "position_error_m": float(base.racket_pos_error[0]),
                    "velocity_error_mps": float(base.racket_vel_error[0]),
                    "face_error_deg": math.degrees(float(base.racket_angle_error[0])),
                    "actual_speed_mps": float(base.racket_state_actual_vel[0].norm()),
                    "success": bool(base.racket_state_success[0]),
                }
                impact_index = len(frames)
            dots.visualize(
                torch.cat((static_pts, sweet.unsqueeze(0))), marker_indices=torch.cat((static_ids, torch.tensor([3])))
            )
            frame = frame_of(base, eye, focus)
            lines = [
                (f"定点挥拍（无球）· {where} · 击球高度 {z:.2f} m", F_TITLE, (255, 255, 255)),
                (
                    f"目标：t*={t_star:.2f} s 时甜区到红点，拍速 {speed:.1f} m/s，拍速方向沿紫色虚线",
                    F_TEXT,
                    (230, 230, 230),
                ),
                (f"t={t:4.2f} s   甜区当前速度 {speed_now:4.1f} m/s", F_TEXT, (120, 200, 255)),
            ]
            if result is not None:
                ok = "达标" if result["success"] else "未达标"
                lines.append(
                    (
                        f"t* 终点拍态：位置误差 {result['position_error_m'] * 100:.1f} cm，拍速 {result['actual_speed_mps']:.1f} m/s"
                        f"（误差 {result['velocity_error_mps']:.1f}），拍面误差 {result['face_error_deg']:.1f}° → {ok}",
                        F_TEXT,
                        (140, 255, 160) if result["success"] else (255, 170, 120),
                    )
                )
            lines.append(
                (
                    f"容差 {scfg.position_tol * 100:.0f} cm / {scfg.velocity_tol:.0f} m/s / {scfg.face_tol_deg:.0f}° · "
                    f"{'训练范围内' if inside else '训练范围外（高度 %.1f–%.1f m、平移 ±%.0f cm）' % (lo, hi, jitter * 100)}",
                    F_SMALL,
                    (180, 230, 180) if inside else (255, 160, 120),
                )
            )
            lines.append(
                (
                    f"{args.tag} · 黄点=参考轨迹 红点=接触点 绿点=当前甜区 · 无球无碰撞，不代表真实击球",
                    F_SMALL,
                    (200, 200, 200),
                )
            )
            frames.append(compose(frame, lines, width=1060))
        if args.preview:
            for k in (10, impact_index or 0, len(frames) - 1):
                Image.fromarray(frames[k]).save(os.path.join(out_dir, f"preview_{index}_{k}.png"))
            print(f"[swing] preview written, result={result}")
            break
        writer = Writer(os.path.join(out_dir, f"swing_{index:02d}_z{z:.2f}_dx{dxy[0]:+.2f}_dy{dxy[1]:+.2f}.mp4"))
        for frame in frames:
            writer.add(frame)
            overview.add(frame)
        if impact_index is not None:  # 1/4-speed replay of the swing around t*
            for frame in frames[max(0, impact_index - 22) : impact_index + 12]:
                slow = badge(frame, "慢放 1/4")
                writer.add(slow, 4)
                overview.add(slow, 4)
        writer.close()
        row = {"offset_xy_m": dxy, "where": where, "height_m": z, "inside_training_range": inside, **(result or {})}
        summary.append(row)
        print(f"[swing] {where} z={z:.2f} inside={inside} result={result}", flush=True)
    if overview is not None:
        overview.close()
    write_summary(
        out_dir,
        {"mode": "swing", "target_speed_mps": speed, "t_star_s": t_star, "ball_free": True, "clips": summary},
    )
    env.close()


def write_summary(out_dir, payload):
    payload.update(checkpoint=os.path.abspath(args.checkpoint), tag=args.tag, seed=args.seed)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[record] wrote {out_dir}")


if __name__ == "__main__":
    try:
        # every reset and step under inference mode: env buffers created inside it cannot be edited outside it
        with torch.inference_mode():
            footwork() if args.mode == "footwork" else swing()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
