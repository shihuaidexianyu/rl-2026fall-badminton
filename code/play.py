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
parser.add_argument("--follow", action="store_true", help="相机跟随 0 号环境的机器人（右前方 3 m 近景），默认是固定的半场全景")
parser.add_argument("--hybrid_teacher", action="store_true", help="远处用 env.footwork_teacher 的动作，近处用 checkpoint 策略")
parser.add_argument("--episodes", type=int, default=0, help="每个环境统计指定数目的完整 episode 后退出")
parser.add_argument("--max_steps", type=int, default=None, help="诊断控制步上限；未完成会保存结果并报错")
parser.add_argument("--metrics", default=None, help="独立诊断 JSON 路径，需与 --episodes 一起使用")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.episodes < 0 or (args.metrics and not args.episodes) or (args.max_steps is not None and args.max_steps < 1):
    parser.error("--episodes 必须非负，--metrics 需要正的 --episodes，--max_steps 必须为正数")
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
from badmintonlab_game.policy import PipelinePPO

rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO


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
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device
    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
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
            for index in ids.tolist():
                if counts[index] >= args.episodes:
                    continue
                record = {name: int(getattr(base, name)[index]) for name in fields}
                record["hit_commands"] = int(base.hit_command_slots[index].sum())
                record.update(
                    env=index, episode=counts[index], lesson=int(base.lesson[index]),
                    fell=bool(fell[index]),
                    success=bool(success[index] & (base.clock[index] >= base.window_end[index] - base.physics_dt * 0.1)),
                    duration_s=float(base.clock[index]),
                    hold_quality=float(base.hold_good_steps[index] / base.hold_total_steps[index].clamp_min(1)),
                )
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
            "hold_quality_mean": sum(item["hold_quality"] for item in records) / max(len(records), 1),
            "episodes": records,
        }
        print("[诊断] " + json.dumps({key: value for key, value in result.items() if key != "episodes"}))
        if args.metrics:
            destination = os.path.abspath(args.metrics)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            with open(destination, "w") as file:
                json.dump(result, file, ensure_ascii=False, indent=2)
                file.write("\n")
    env.close()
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
