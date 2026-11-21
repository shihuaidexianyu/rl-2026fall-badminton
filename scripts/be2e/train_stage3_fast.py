"""Train Stage 3 tactical policy at 100x speed in the pure-GPU calibrated surrogate arena.

Zero Isaac Sim / zero PhysX dependency. Produces checkpoints (``model_*.pt`` + ``pfsp_pool.pt``)
that are **100% drop-in compatible** with real 1 ms PhysX ``scripts/be2e/train_stage3.py --resume``
and ``scripts/be2e/eval_stage3.py``.

Example:
    python scripts/be2e/train_stage3_fast.py --num_envs 32768 --max_iterations 800 --run_name s3_fast_alphago
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv  # noqa: E402
from badmintonlab_game.be2e.ppo import install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.tactical import HL_INIT_STD, HL_MAX_STD, HL_MIN_STD  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_be2e_ppo_classes()


def _prune_old_checkpoints(log_dir: str, keep: int) -> None:
    if keep <= 0:
        return
    files = glob.glob(os.path.join(log_dir, "model_*.pt"))
    numbered = []
    for path in files:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        if m:
            numbered.append((int(m.group(1)), path))
    numbered.sort()
    for _, path in numbered[:-keep]:
        try:
            os.remove(path)
        except OSError:
            pass


def build_agent_cfg(args: argparse.Namespace) -> dict:
    return {
        "seed": args.seed,
        "device": args.device,
        "num_steps_per_env": args.num_steps_per_env,
        "max_iterations": args.max_iterations,
        "save_interval": args.save_interval,
        "experiment_name": "t1_be2e_selfplay",
        "run_name": args.run_name,
        "logger": "console",
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "clip_actions": None,
        "policy": {
            "class_name": "Be2eActorCritic",
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
            "actor_hidden_dims": [256, 256],
            "critic_hidden_dims": [256, 256],
            "activation": "elu",
            "init_noise_std": 0.45,
            "noise_std_type": "log",
        },
        "algorithm": {
            "class_name": "Be2ePPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.005,
            "num_learning_epochs": 8,
            "num_mini_batches": args.num_mini_batches,
            "learning_rate": 3.0e-4,
            "critic_learning_rate": 5.0e-4,
            "schedule": "adaptive",
            "gamma": 0.985,
            "lam": 0.95,
            "desired_kl": 0.015,
            "max_kl": 0.04,
            "min_actor_lr": 3.0e-5,
            "max_actor_lr": 6.0e-4,
            "max_grad_norm": 1.0,
            "critic_unfreeze_ev": 0.70,
            "critic_warmup_max_iterations": 0,
            "critic_unfreeze_patience": 2,
            "actor_warmup_iterations": 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num_envs", type=int, default=65536, help="Parallel surrogate courts on GPU.")
    parser.add_argument("--num_steps_per_env", type=int, default=16)
    parser.add_argument("--num_mini_batches", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run_name", default="s3_fast_alphago")
    parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
    parser.add_argument("--promote_win_rate", type=float, default=0.65)
    parser.add_argument("--min_warmup_rallies", type=int, default=80000)
    parser.add_argument("--archive_interval", type=int, default=40)
    parser.add_argument("--jitter_start_iter", type=int, default=380)
    parser.add_argument("--fine50hz_start_iter", type=int, default=450)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--keep_checkpoints", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    sp_cfg = FastSelfPlayCfg(
        num_courts=args.num_envs,
        initial_phase=args.phase,
        promote_win_rate=args.promote_win_rate,
        min_warmup_rallies=args.min_warmup_rallies,
    )

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", "t1_be2e_selfplay"))
    run_tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.join(log_root, run_tag)
    os.makedirs(log_dir, exist_ok=True)
    print(
        f"[Stage3-Fast] Pure-GPU Surrogate Arena | courts={args.num_envs} steps/env={args.num_steps_per_env} "
        f"phase={args.phase} promote_wr={args.promote_win_rate:.2f} -> {log_dir}",
        flush=True,
    )

    vec_env = FastTacticalSelfPlayVecEnv(cfg=sp_cfg, device=args.device)
    agent_cfg = build_agent_cfg(args)
    runner = ConsoleOnPolicyRunner(vec_env, agent_cfg, log_dir=log_dir, device=args.device)
    runner.alg.policy.set_std_bounds(
        list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not args.resume
    )
    vec_env.set_live_policy(runner.alg.policy)

    pool_ckpt_path = os.path.join(log_dir, "pfsp_pool.pt")
    if args.resume and args.checkpoint:
        print(f"[Stage3-Fast] Resuming from: {args.checkpoint}", flush=True)
        runner.load(args.checkpoint)
        src_pool = os.path.join(os.path.dirname(args.checkpoint), "pfsp_pool.pt")
        if os.path.isfile(src_pool):
            vec_env.pool.load_state_dict(torch.load(src_pool, map_location="cpu", weights_only=False))

    orig_update = runner.alg.update

    def hooked_update():
        res = orig_update()
        it = int(runner.current_learning_iteration) + 1
        vec_env.on_iteration_end(it, runner.alg.policy, archive_interval=args.archive_interval)
        if args.fine50hz_start_iter > 0 and it >= args.fine50hz_start_iter:
            vec_env.set_macro_steps_range(1, 1)
        elif args.jitter_start_iter > 0 and it >= args.jitter_start_iter:
            vec_env.set_macro_steps_range(1, sp_cfg.macro_steps)
        return res

    runner.alg.update = hooked_update

    orig_save = runner.save

    def save_with_pool(path, infos=None):
        orig_save(path, infos=infos)
        torch.save(vec_env.pool.state_dict(), pool_ckpt_path)
        _prune_old_checkpoints(log_dir, args.keep_checkpoints)

    runner.save = save_with_pool
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
