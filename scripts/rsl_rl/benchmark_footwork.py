"""只采样、不训练的吞吐短测。比较球场数，打印 CPU/GPU 等待及每秒环境步。"""

# ruff: noqa: E402,I001
import argparse
import json
import time
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--torch_threads", type=int, default=4)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import torch
from tensordict import TensorDict
from export import load_policy
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_env_cfg import ContinuationControlCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_env import FootworkContinuationEnv


def main():
    torch.set_num_threads(args.torch_threads)
    cfg = ContinuationControlCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = 0
    env = FootworkContinuationEnv(cfg)
    try:
        policy = load_policy(Path(args.checkpoint))[0].to(env.device)
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(args.warmup):
                obs, *_ = env.step(
                    policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
                )
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(args.steps):
                obs, *_ = env.step(
                    policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - begin
        result = {
            "num_envs": args.num_envs,
            "steps": args.steps,
            "wall_s": seconds,
            "environment_steps_per_s": args.num_envs * args.steps / seconds,
            "control_steps_per_s": args.steps / seconds,
            "torch_threads": torch.get_num_threads(),
            "cuda_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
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
