"""Record a frozen velocity-tracking skill policy in the T1 training scene.

Example:
    python scripts/skill/record_velocity.py --checkpoint logs/frozen/M_1a1.pt
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default="logs/frozen/M_1a1.pt")
parser.add_argument("--output_dir", default="outputs/videos/velocity_tracking")
parser.add_argument("--steps", type=int, default=600, help="Playback steps at 50 Hz; 600 steps is 12 s.")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--num_envs", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1SkillEnvCfg

install_ppo_classes()


def main():
    cfg = T1SkillEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.curriculum.start_level = cfg.curriculum.max_level
    cfg.velocity.resample_s = (3.0, 3.0)
    if args.device is not None:
        cfg.sim.device = args.device

    os.makedirs(args.output_dir, exist_ok=True)
    base_env = gym.make("T1-Skill-Move-v0", cfg=cfg, render_mode="rgb_array")
    video_env = gym.wrappers.RecordVideo(
        base_env,
        video_folder=args.output_dir,
        episode_trigger=lambda _: True,
        video_length=args.steps,
        name_prefix="M_1a1_velocity_tracking",
        disable_logger=True,
    )
    env = SkillVecEnv(video_env)
    try:
        runner_cfg = SkillPPORunnerCfg()
        runner_cfg.seed = args.seed
        runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.device)
        runner.load(args.checkpoint, load_optimizer=False)
        policy = runner.alg.policy.eval()
        obs = env.get_observations()
        with torch.inference_mode():
            for _ in range(args.steps):
                obs, _, _, _ = env.step(policy.act_inference(obs))
        print(f"[video] recorded {args.steps} steps to {args.output_dir}")
    finally:
        env.close()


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
