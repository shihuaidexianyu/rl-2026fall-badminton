"""Train Stage 3 tactical policy at 100x speed in the pure-GPU calibrated surrogate arena.

Zero Isaac Sim / zero PhysX dependency. Each ``model_*.pt`` embeds its same-iteration PFSP pool and has
an optional ``pfsp_pool_N.pt`` sidecar, so resume is compatible with real 1 ms PhysX
``scripts/be2e/train_stage3.py --resume`` and never pairs an old model with a newer shared pool.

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
from swanlab_cli import add_swanlab_args, apply_swanlab_args

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
from badmintonlab_game.be2e.fast_selfplay_env import FastSelfPlayCfg, FastTacticalSelfPlayVecEnv  # noqa: E402
from badmintonlab_game.be2e.launch_metadata import build_launch_metadata, write_launch_yaml  # noqa: E402
from badmintonlab_game.be2e.ppo import install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.stage3_checkpoint import (  # noqa: E402
    TRAINING_STATE_KEY,
    load_stage3_pool,
    save_stage3_checkpoint,
)
from badmintonlab_game.be2e.stage3_schedule import (  # noqa: E402
    Stage3UpdateClock,
    capture_training_state,
    prepare_first_rollout,
    scheduled_macro_steps,
)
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
            numbered.append((int(m.group(1)), path, os.path.join(log_dir, f"pfsp_pool_{m.group(1)}.pt")))
    numbered.sort()
    for _, path, pool_path in numbered[:-keep]:
        for artifact in (path, pool_path):
            try:
                os.remove(artifact)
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
    parser.add_argument("--log_dir", default=None, help="Explicit new run directory used by the pipeline.")
    parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
    parser.add_argument("--promote_win_rate", type=float, default=0.65)
    parser.add_argument("--min_warmup_rallies", type=int, default=80000)
    parser.add_argument("--archive_interval", type=int, default=40)
    parser.add_argument("--jitter_start_iter", type=int, default=380)
    parser.add_argument("--fine50hz_start_iter", type=int, default=450)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--source_eval_report",
        default=None,
        help="Optional previous-stage evaluation JSON to bind to this run's launch metadata.",
    )
    parser.add_argument(
        "--gate_override_reason",
        default=None,
        help="Required when promotion acceptance gates differ from their defaults; recorded in params/launch.yaml.",
    )
    parser.add_argument("--keep_checkpoints", type=int, default=8)
    parser.add_argument(
        "--legacy_pool_warmstart",
        action="store_true",
        help="Explicitly warm-start from an unversioned shared pfsp_pool.pt when resuming an old model.",
    )
    add_swanlab_args(parser)
    raw_argv = sys.argv.copy()
    args = parser.parse_args()
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint; refusing to silently start a fresh policy")
    if args.checkpoint and not args.resume:
        parser.error("--checkpoint requires --resume; use a fresh run without --checkpoint to train from scratch")

    torch.manual_seed(args.seed)
    sp_cfg = FastSelfPlayCfg(
        num_courts=args.num_envs,
        initial_phase=args.phase,
        promote_win_rate=args.promote_win_rate,
        min_warmup_rallies=args.min_warmup_rallies,
    )

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", "t1_be2e_selfplay"))
    run_tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.abspath(args.log_dir) if args.log_dir else os.path.join(log_root, run_tag)
    run_tag = os.path.basename(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    print(
        f"[Stage3-Fast] Pure-GPU Surrogate Arena | courts={args.num_envs} steps/env={args.num_steps_per_env} "
        f"phase={args.phase} promote_wr={args.promote_win_rate:.2f} -> {log_dir}",
        flush=True,
    )

    vec_env = FastTacticalSelfPlayVecEnv(cfg=sp_cfg, device=args.device)
    agent_cfg = apply_swanlab_args(
        build_agent_cfg(args),
        args,
        run_name=run_tag,
        context={
            "task": "fast_surrogate_selfplay",
            "num_envs": args.num_envs,
            "seed": args.seed,
            "resume": bool(args.resume),
            "phase": args.phase,
        },
    )
    runner = ConsoleOnPolicyRunner(vec_env, agent_cfg, log_dir=log_dir, device=args.device)
    runner.alg.policy.set_std_bounds(
        list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not args.resume
    )
    vec_env.set_live_policy(runner.alg.policy)

    resume_training_state = None
    if args.resume and args.checkpoint:
        print(f"[Stage3-Fast] Resuming from: {args.checkpoint}", flush=True)
        runner.load(args.checkpoint)
        model_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        pool_state, pool_source, pool_warmstart = load_stage3_pool(
            args.checkpoint, model_payload, legacy_pool_warmstart=args.legacy_pool_warmstart
        )
        vec_env.pool.load_state_dict(pool_state)
        resume_training_state = model_payload.get(TRAINING_STATE_KEY)
        runner.current_learning_iteration += 1  # model_N is complete; the next update is N+1
        vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))
        print(f"[Stage3-Fast] Restored pool from {pool_source} (warmstart={pool_warmstart})", flush=True)

    initial_macro = prepare_first_rollout(
        vec_env,
        next_iteration=int(runner.current_learning_iteration),
        training_state=resume_training_state,
        jitter_start_iter=args.jitter_start_iter,
        fine50hz_start_iter=args.fine50hz_start_iter,
        base_macro_steps=sp_cfg.macro_steps,
    )
    print(
        f"[Stage3-Fast] First rollout iteration={runner.current_learning_iteration} "
        f"macro_steps={initial_macro[0]}..{initial_macro[1]}",
        flush=True,
    )

    # RSL-RL updates current_learning_iteration only after alg.update() returns, so use an
    # independent clock for archiving and preparing the next rollout.
    orig_update = runner.alg.update
    update_clock = Stage3UpdateClock(int(runner.current_learning_iteration))

    def hooked_update():
        res = orig_update()
        it = update_clock.complete_update()
        vec_env.on_iteration_end(it, runner.alg.policy, archive_interval=args.archive_interval)
        next_iteration = it + 1
        vec_env.current_iteration = next_iteration
        vec_env.set_macro_steps_range(
            *scheduled_macro_steps(
                next_iteration,
                jitter_start_iter=args.jitter_start_iter,
                fine50hz_start_iter=args.fine50hz_start_iter,
                base_macro_steps=sp_cfg.macro_steps,
            )
        )
        return res

    runner.alg.update = hooked_update

    orig_save = runner.save

    def save_with_pool(path, infos=None):
        save_stage3_checkpoint(
            path,
            lambda temporary: orig_save(temporary, infos=infos),
            vec_env.pool.state_dict(),
            capture_training_state(vec_env, int(runner.current_learning_iteration)),
        )
        _prune_old_checkpoints(log_dir, args.keep_checkpoints)

    runner.save = save_with_pool
    launch_metadata = build_launch_metadata(
        resolved_args=vars(args),
        raw_argv=raw_argv,
        seed=args.seed,
        source_checkpoints={"resume": args.checkpoint if args.resume else None},
        source_eval_report=args.source_eval_report,
        gate_values={"promote_win_rate": args.promote_win_rate, "min_warmup_rallies": args.min_warmup_rallies},
        gate_defaults={"promote_win_rate": 0.65, "min_warmup_rallies": 80000},
        gate_override_reason=args.gate_override_reason,
        extra={
            "environment": "fast_surrogate",
            "phase": args.phase,
            "jitter_start_iter": args.jitter_start_iter,
            "fine50hz_start_iter": args.fine50hz_start_iter,
        },
    )
    launch_path = write_launch_yaml(log_dir, launch_metadata)
    print(f"[Stage3-Fast] Launch metadata: {launch_path}", flush=True)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
