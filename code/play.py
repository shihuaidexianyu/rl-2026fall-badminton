"""在训练环境里回放存档（确定性动作），可录一段视频；用于调试自己的环境和奖励。

    python code/play.py --checkpoint /abs/model_N.pt --num_envs 4 env.lesson=5
    python code/play.py --checkpoint /abs/model_N.pt --headless --video --video_length 500
"""

import argparse
import json
import os
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="BadmintonLab-Pipeline-v4")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--real-time", action="store_true", help="按仿真时间放慢回放")
parser.add_argument("--video", action="store_true", help="录一段视频后退出")
parser.add_argument("--video_length", type=int, default=200, help="视频长度（控制步）")
parser.add_argument("--video_folder", default=None, help="默认 <存档目录>/videos/play")
parser.add_argument("--video_hud", action="store_true", help="录像显示命令状态；参考跟踪任务显示跟踪误差和回合重置")
parser.add_argument("--follow", action="store_true", help="相机跟随 0 号环境的机器人（右前方 3 m 近景），默认是固定的半场全景")
parser.add_argument("--hybrid_teacher", action="store_true", help="远处用 env.footwork_teacher 的动作，近处用 checkpoint 策略")
parser.add_argument("--episodes", type=int, default=0, help="每个环境统计指定数目的完整 episode 后退出")
parser.add_argument("--max_steps", type=int, default=None, help="诊断控制步上限；未完成会保存结果并报错")
parser.add_argument("--metrics", default=None, help="独立诊断 JSON 路径，需与 --episodes 一起使用")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
tracking_task = args.task == "BadmintonLab-GaitTracking-v0"
if tracking_task and (args.episodes or args.hybrid_teacher):
    parser.error("参考跟踪回放使用 --video；不支持 Pipeline 的 --episodes 或 --hybrid_teacher")
if args.episodes < 0 or (args.metrics and not args.episodes) or (args.max_steps is not None and args.max_steps < 1):
    parser.error("--episodes 必须非负，--metrics 需要正的 --episodes，--max_steps 必须为正数")
if args.video_hud and not args.video:
    parser.error("--video_hud 需要 --video")
args.enable_cameras = args.enable_cameras or args.video
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args).app

import gymnasium as gym
import rsl_rl.runners.on_policy_runner
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.checkpoint import install_saved_config
from badmintonlab_game.gait_playback import GaitPlaybackRecorder, tracking_overlay
from badmintonlab_game.motion_prior import MotionPriorPPO
from badmintonlab_game.policy import PipelinePPO

rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO
rsl_rl.runners.on_policy_runner.MotionPriorPPO = MotionPriorPPO


class VideoHUD(gym.Wrapper):
    """仅绘制物理状态和目标，不修改观测、命令或控制动作。"""

    def __init__(self, env):
        super().__init__(env)
        self.samples = []
        self.last_attempt = 0
        self.reset_notice_until = -1

    def render(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        frame = self.env.render()
        if frame is None:
            return frame
        base = self.unwrapped
        if tracking_task:
            recorder = base.playback_recorder
            records = [r for r in recorder.records if r["env"] == 0]
            attempt = len(records)+1
            if attempt != self.last_attempt:
                if self.last_attempt:
                    self.reset_notice_until = len(self.samples)+15
                self.last_attempt = attempt
            errors = base.errors()
            item = {
                "frame_index": len(self.samples), "attempt": attempt,
                "reference_frame": int(base.frame[0]), "reference_time_s": float(base.frame[0])*base.step_dt,
                "speed_m_s": float(base.robot.data.root_lin_vel_w[0, :2].norm()),
                "instant_error": {name: float(error[0].sqrt()) for name, error in errors.items()},
                "completed_attempts": len(records), "failed_attempts": sum(r["failed"] for r in records),
            }
            self.samples.append(item)
            return tracking_overlay(frame, item, os.path.basename(args.checkpoint), base.last_frame*base.step_dt,
                                    os.path.basename(base.reference["metadata"]["source"]),
                                    len(self.samples) <= self.reset_notice_until)
        root = (base.robot.data.root_pos_w[0] - base.scene.env_origins[0]).detach().cpu()
        target = base.stand_target[0].detach().cpu()
        speed = float(base.robot.data.root_lin_vel_w[0, :2].norm())
        distance = float((target - root[:2]).norm())
        active = bool((base.issued_commands[0] > 0) & ~base.command_scored[0] & ~base.holding[0])
        remaining = float(base.deadline[0] - base.clock[0]) if active else None
        state = "等待 / 保持" if not active else "到位停稳" if bool(base.ready_seen[0]) else "执行移动"
        item = {"frame_index": len(self.samples), "episode_time_s": float(base.clock[0]),
                "command_uid": int(base.command_uid[0]), "active": active, "state": state,
                "root_xy_m": root[:2].tolist(), "target_xy_m": target.tolist(),
                "distance_m": distance, "speed_m_s": speed, "remaining_s": remaining,
                "stable_time_s": float(base.stable_time[0])}
        self.samples.append(item)
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        font = ImageFont.truetype(font_path, 24)
        small = ImageFont.truetype(font_path, 19)
        width, _ = image.size
        draw.rectangle((0, 0, width, 102), fill=(17, 31, 47))
        mode = "混合老师接管" if args.hybrid_teacher else "学生独立控制 · 确定性动作"
        title = f"{os.path.basename(args.checkpoint)}  |  {mode}  |  课程 {int(base.lesson[0])}"
        draw.text((18, 10), title, font=font, fill="white")
        deadline = f"剩余 {remaining:.2f} s" if remaining is not None else "无活动命令"
        draw.text((18, 53), f"{state}  |  距目标 {distance:.2f} m  |  速度 {speed:.2f} m/s  |  {deadline}",
                  font=font, fill=(210, 230, 244))
        # 固定半场小地图，目标和身体均使用原世界坐标；不随跟拍镜头移动。
        x0, y0, x1, y1 = width-255, 145, width-20, 345
        draw.rectangle((x0-9, y0-38, x1+9, y1+36), fill=(243, 247, 250))
        draw.text((x0, y0-33), "蓝点身体 / 绿圈目标", font=small, fill=(23, 44, 66))
        draw.rectangle((x0, y0, x1, y1), outline=(122, 144, 162), width=2)

        def point(xy):
            # 俯视：场地纵向X朝上，横向Y朝右。
            x, y = xy
            return (x0+(float(y)+2.44)/4.88*(x1-x0), y1-(float(x)+6.55)/5.30*(y1-y0))

        tx, ty = point(target)
        rx, ry = point(root[:2])
        draw.line((rx, ry, tx, ty), fill=(154, 179, 191), width=2)
        draw.ellipse((tx-7, ty-7, tx+7, ty+7), outline=(42, 151, 103), width=3)
        draw.ellipse((rx-5, ry-5, rx+5, ry+5), fill=(43, 125, 204))
        draw.text((x0, y1+7), f"回合时钟 {float(base.clock[0]):.2f} s", font=small, fill=(23, 44, 66))
        return np.asarray(image)


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
    if args.follow:
        # asset_name 默认是 None，Hydra 不让改成字符串，只能在这里设；eye/lookat 是相对机器人根部的偏移
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot_0"
        env_cfg.viewer.eye = (1.8, -2.4, 0.5)
        env_cfg.viewer.lookat = (0.0, 0.0, -0.15)
        if tracking_task or args.task == "BadmintonLab-GaitGoal-v0":
            # Keep the full body visible below the telemetry panels.
            env_cfg.viewer.eye = (2.4, -3.2, 0.8)
            env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device
    if tracking_task or args.task == "BadmintonLab-GaitGoal-v0":
        # Playback must not rewrite the training run's params/reference snapshot.
        env_cfg.log_dir = None
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    tracking_recorder = GaitPlaybackRecorder(env.unwrapped) if tracking_task else None
    if tracking_recorder is not None:
        env.unwrapped.playback_recorder = tracking_recorder
    video_hud = VideoHUD(env) if args.video_hud else None
    if video_hud is not None:
        env = video_hud
    if args.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=args.video_folder or os.path.join(os.path.dirname(args.checkpoint), "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args.video_length,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    base = env.unwrapped
    if args.hybrid_teacher and base.teacher is None:
        raise ValueError("--hybrid_teacher 需要同时设置 env.footwork_teacher")
    counts = [0] * base.num_envs
    records = []
    if args.episodes:
        original_log = base._episode_log

        def record_episodes(ids, success, fell):
            fields = ("issued_commands", "planned_commands", "recovery_commands",
                      "successful_commands", "successful_hit_commands", "contact_commands", "single_contact_commands",
                      "timely_hit_commands", "positioned_hit_commands", "legal_return_commands")
            goal_metrics = base.goal_motion_metrics(ids) if hasattr(base, "goal_motion_metrics") else {}
            for row, index in enumerate(ids.tolist()):
                if counts[index] >= args.episodes:
                    continue
                record = {name: int(getattr(base, name)[index]) for name in fields}
                record["hit_commands"] = int(base.hit_command_slots[index].sum())
                measured_delta_v = base.measured_impulse[index] / base.cfg.shuttle_mass
                record.update(
                    env=index, episode=counts[index], lesson=int(base.lesson[index]),
                    fell=bool(fell[index]),
                    success=bool(success[index] & (base.clock[index] >= base.window_end[index] - base.physics_dt * 0.1)),
                    duration_s=float(base.clock[index]),
                    hold_quality=float(base.hold_good_steps[index] / base.hold_total_steps[index].clamp_min(1)),
                    angle_error_deg=float(base.angle_error[index]),
                    magnitude_error=float(base.magnitude_error[index]),
                    time_error_s=float(base.time_error[index]),
                    position_error_m=float(base.hit_position_error[index]),
                    ready_seen=bool(base.ready_seen[index]), hit_ready=bool(base.hit_ready[index]),
                    legal_return=bool(base.legal_return[index]),
                    measured_delta_v=measured_delta_v.cpu().tolist(),
                    target_delta_v=base.target_delta_v[index].cpu().tolist(),
                    incoming_at_hit=base.incoming_at_hit[index].cpu().tolist(),
                    outgoing_velocity=(base.incoming_at_hit[index] + measured_delta_v).cpu().tolist(),
                    hit_sweet_velocity=base.hit_sweet_velocity[index].cpu().tolist(),
                    hit_racket_normal=base.hit_racket_normal[index].cpu().tolist(),
                    hit_ball_local=base.hit_ball_local[index].cpu().tolist(),
                )
                if goal_metrics:
                    root = base.robot.data.root_pos_w[index] - base.scene.env_origins[index]
                    record["goal"] = {
                        "initial_distance_m": float(base.initial_distance[index]),
                        "final_distance_m": float((root[:2] - base.stand_target[index]).norm()),
                        "final_root_xy_m": root[:2].cpu().tolist(),
                        "target_xy_m": base.stand_target[index].cpu().tolist(),
                        "deadline_stable": bool(base.deadline_ready[index]),
                        **{name: float(value[row]) for name, value in goal_metrics.items()},
                    }
                records.append(record)
                counts[index] += 1
            return original_log(ids, success, fell)

        base._episode_log = record_episodes
    limit = args.max_steps or (base.max_episode_length * args.episodes if args.episodes else None)
    obs = env.get_observations()
    step = 0
    while simulation_app.is_running() and not (args.video and step >= args.video_length):
        if (limit is not None and step >= limit) or (args.episodes and min(counts) >= args.episodes):
            break
        start = time.perf_counter()
        with torch.inference_mode():
            action = policy(obs)
            if args.hybrid_teacher:
                action = torch.where(base.teacher.mask[:, None], base.teacher.action, action)
            obs, _, _, _ = env.step(action)
        step += 1
        if args.real_time:
            time.sleep(max(env.unwrapped.step_dt - (time.perf_counter() - start), 0.0))
    if args.episodes:
        attempts = sum(item["issued_commands"] - item["recovery_commands"] for item in records)
        hits = sum(item["hit_commands"] for item in records)
        result = {
            "checkpoint": os.path.abspath(args.checkpoint), "seed": args.seed, "control_steps": step,
            "num_envs": base.num_envs, "episodes_per_env": args.episodes, "complete": min(counts) >= args.episodes,
            "completed_episodes": len(records), "per_env_completed": counts,
            "contact_warmup": bool(env_cfg.contact_warmup), "contact_warmup_level": float(env_cfg.contact_warmup_level),
            "official_serve": bool(env_cfg.official_serve),
            "success_rate": sum(item["success"] for item in records) / max(len(records), 1),
            "fall_rate": sum(item["fell"] for item in records) / max(len(records), 1),
            "command_success_rate": sum(item["successful_commands"] for item in records) / attempts if attempts else None,
            "contact_rate": sum(item["contact_commands"] for item in records) / hits if hits else None,
            "angle_error_deg_mean": sum(item["angle_error_deg"] for item in records) / max(len(records), 1),
            "magnitude_error_mean": sum(item["magnitude_error"] for item in records) / max(len(records), 1),
            "legal_return_count": sum(item["legal_return"] for item in records),
            "hold_quality_mean": sum(item["hold_quality"] for item in records) / max(len(records), 1),
            "episodes": records,
        }
        if hasattr(env_cfg, "goal_budget_s"):
            result["goal_budget_s"] = float(env_cfg.goal_budget_s)
            result["velocity_reference_cap_m_s"] = float(env_cfg.velocity_tracking_speed)
            result["early_arrival_weight"] = float(env_cfg.early_arrival_weight)
        print("[诊断] " + json.dumps({key: value for key, value in result.items() if key != "episodes"}))
        if args.metrics:
            destination = os.path.abspath(args.metrics)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            with open(destination, "w") as file:
                json.dump(result, file, ensure_ascii=False, indent=2)
                file.write("\n")
    env.close()
    if video_hud is not None:
        folder = args.video_folder or os.path.join(os.path.dirname(args.checkpoint), "videos", "play")
        info = {"checkpoint": os.path.abspath(args.checkpoint), "seed": args.seed,
                "task": args.task, "lesson": getattr(env_cfg, "lesson", None),
                "control_steps": step, "control_dt_s": base.step_dt,
                "deterministic": True, "teacher_action_override": args.hybrid_teacher,
                "samples": video_hud.samples,
                "note": "小地图/文字仅显示真实状态；自动reset导致回合时钟归零，录像保留该过程。"}
        if tracking_task:
            info.update(reference=base.reference["metadata"], random_start=env_cfg.random_start,
                        reset_joint_noise=env_cfg.reset_joint_noise, reset_velocity_noise=env_cfg.reset_velocity_noise,
                        attempts=tracking_recorder.records,
                        note="每段有限参考从配置指定相位初始化；保留全部回合和失败。末帧或失败后自动reset，不代表连续长时行走。")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "video_hud.json"), "w") as stream:
            json.dump(info, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    if args.episodes and not result["complete"]:
        raise RuntimeError("诊断未完成全部指定 episode；请检查已保存的计数，不将部分结果当作通过")


if __name__ == "__main__":
    try:
        install_saved_config(args.task, args.checkpoint)
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.app.post_quit(1)
        raise
    finally:
        simulation_app.close()
