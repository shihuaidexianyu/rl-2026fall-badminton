"""在训练环境里回放存档（确定性动作），可录一段视频；用于调试自己的环境和奖励。

    python code/play.py --checkpoint /abs/model_N.pt --num_envs 4 env.lesson=5
    python code/play.py --checkpoint /abs/model_N.pt --headless --video --video_length 500
"""

import argparse
import os
import sys
import time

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
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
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
from badmintonlab_game.policy import PipelinePPO

rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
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
    obs = env.get_observations()
    step = 0
    while simulation_app.is_running() and not (args.video and step >= args.video_length):
        start = time.perf_counter()
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        step += 1
        if args.real_time:
            time.sleep(max(env.unwrapped.step_dt - (time.perf_counter() - start), 0.0))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
