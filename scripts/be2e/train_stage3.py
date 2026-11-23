"""Train Stage 3 high-level 5 Hz tactical policy (warmup vs hardcoded baseline -> PFSP self-play).

Example (automatic 2-stage warmup -> PFSP "左脚踩右脚" self-play):
    python scripts/be2e/train_stage3.py --headless \
      --low_level_checkpoint logs/rsl_rl/t1_be2e_hit/<run>/model_XXXX.pt \
      --num_envs 2048 --max_iterations 1500 --run_name s3_pfsp_v1

Optional end-of-training 5->50 Hz jitter & 50 Hz stateless polish schedule:
      --jitter_start_iter 1350 --fine50hz_start_iter 1450
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
import cli_args  # noqa: E402
from swanlab_cli import add_swanlab_args, apply_swanlab_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2e-SelfPlay-v0")
parser.add_argument("--log_dir", default=None, help="Explicit new run directory used by the pipeline.")
parser.add_argument("--low_level_checkpoint", required=True, help="Frozen Stage 2BPolish/2C low-level checkpoint.")
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit low-level PD target overshoot override; otherwise read checkpoint metadata or its params/env.yaml.",
)
parser.add_argument("--num_envs", type=int, default=16384, help="Number of parallel two-player badminton courts.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=600)
parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
parser.add_argument("--promote_win_rate", type=float, default=0.65, help="Baseline win rate to unlock self-play.")
parser.add_argument("--min_warmup_rallies", type=int, default=30000)
parser.add_argument(
    "--archive_interval", type=int, default=25, help="Fallback max snapshot interval (iters) in self-play."
)
parser.add_argument(
    "--archive_min_interval", type=int, default=8, help="Minimum cooldown iters between adaptive PFSP archives."
)
parser.add_argument(
    "--archive_win_rate", type=float, default=0.65, help="Archive new PFSP snapshot once win_vs_hist >= this."
)
parser.add_argument("--both_sides_selfplay", action="store_true", help="Use 1.5N layout (requires --phase selfplay).")
parser.add_argument(
    "--jitter_start_iter",
    type=int,
    default=0,
    help="If > 0, randomize macro_steps in [1, 10] (5–50 Hz) starting at this iter.",
)
parser.add_argument(
    "--fine50hz_start_iter",
    type=int,
    default=0,
    help="If > 0, switch to pure 50 Hz (macro_steps=1) starting at this iter for eval-play parity.",
)
parser.add_argument(
    "--init_weights",
    default=None,
    help="Warm-start Actor/Critic weights from a fast surrogate checkpoint (fresh optimizer, log_std, and real PFSP pool).",
)
parser.add_argument(
    "--source_eval_report",
    default=None,
    help="Optional Stage 2 evaluation JSON to bind to this run's launch metadata.",
)
parser.add_argument(
    "--gate_override_reason",
    default=None,
    help="Required when promotion acceptance gates differ from their defaults; recorded in params/launch.yaml.",
)
parser.add_argument("--keep_checkpoints", type=int, default=6)
parser.add_argument(
    "--legacy_pool_warmstart",
    action="store_true",
    help="Explicitly warm-start the PFSP pool from an unversioned shared pfsp_pool.pt when resuming an old model.",
)
cli_args.add_rsl_rl_args(parser)
add_swanlab_args(parser)
AppLauncher.add_app_launcher_args(parser)
raw_argv = sys.argv.copy()
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import obs_layout as OL  # noqa: E402
from badmintonlab_game.be2e.launch_metadata import build_launch_metadata, write_launch_yaml  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.ppo import install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.selfplay_env import SelfPlayHierarchicalVecEnv  # noqa: E402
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
from badmintonlab_game.be2e.tactical import (  # noqa: E402
    HL_INIT_STD,
    HL_MAX_STD,
    HL_MIN_STD,
    load_frozen_actor_mlp,
)
from badmintonlab_game.skill.contract import NUM_JOINTS  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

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


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.num_envs >= 16384:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**24)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**25)
        env_cfg.sim.physx.gpu_found_lost_pairs_capacity = max(env_cfg.sim.physx.gpu_found_lost_pairs_capacity, 2**24)
        env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = max(
            env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, 2**25
        )
        env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = max(
            env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity, 2**24
        )
        env_cfg.sim.physx.gpu_collision_stack_size = max(env_cfg.sim.physx.gpu_collision_stack_size, 2**28)
        env_cfg.sim.physx.gpu_heap_capacity = max(env_cfg.sim.physx.gpu_heap_capacity, 2**28)
    elif env_cfg.scene.num_envs >= 4096:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    env_cfg.seed = agent_cfg.seed

    env_cfg.selfplay.initial_phase = args_cli.phase
    env_cfg.selfplay.promote_win_rate = args_cli.promote_win_rate
    env_cfg.selfplay.min_warmup_rallies = args_cli.min_warmup_rallies
    env_cfg.selfplay.archive_interval = args_cli.archive_interval
    env_cfg.selfplay.both_sides_selfplay = args_cli.both_sides_selfplay
    ll_contract = resolve_low_level_contract(
        args_cli.low_level_checkpoint,
        target_overshoot_override=args_cli.ll_overshoot_scale,
    )
    env_cfg.selfplay.ll_action_target_overshoot_scale = ll_contract["target_overshoot_scale"]

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(args_cli.log_dir) if args_cli.log_dir else os.path.join(log_root, run_name)
    run_name = os.path.basename(log_dir)
    env_cfg.log_dir = log_dir

    print(
        f"[Stage3] task={args_cli.task} courts={env_cfg.scene.num_envs} phase={args_cli.phase} "
        f"promote_wr={args_cli.promote_win_rate:.2f} low_level={args_cli.low_level_checkpoint} "
        f"ll_overshoot={ll_contract['target_overshoot_scale']:.3f} "
        f"source={ll_contract['contract_source']} overridden={ll_contract['overshoot_overridden']}",
        flush=True,
    )
    print(f"[Stage3] Logging experiment in: {log_dir}", flush=True)

    low_level = load_frozen_actor_mlp(
        args_cli.low_level_checkpoint,
        device=agent_cfg.device,
        expected_in_dim=OL.ACTOR_DIM,
        expected_out_dim=NUM_JOINTS,
    )
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = SelfPlayHierarchicalVecEnv(raw_env, low_level, selfplay_cfg=env_cfg.selfplay)
        runner_cfg = apply_swanlab_args(
            agent_cfg.to_dict(),
            args_cli,
            run_name=run_name,
            context={
                "task": args_cli.task,
                "num_envs": env_cfg.scene.num_envs,
                "seed": agent_cfg.seed,
                "resume": bool(agent_cfg.resume),
                "phase": args_cli.phase,
                "sim_dt": env_cfg.sim.dt,
                "decimation": env_cfg.decimation,
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"
        runner = ConsoleOnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)
        runner.alg.policy.set_std_bounds(
            list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not agent_cfg.resume
        )
        vec_env.set_live_policy(runner.alg.policy)

        resume_training_state = None
        resume_checkpoint = None
        if args_cli.init_weights and not agent_cfg.resume:
            print(
                f"[Stage3] Warm-starting Actor/Critic weights (fresh optimizer & real PFSP pool): {args_cli.init_weights}",
                flush=True,
            )
            payload = torch.load(args_cli.init_weights, map_location=agent_cfg.device, weights_only=False)
            sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            critic_sd = {k[len("critic.") :]: v for k, v in sd.items() if k.startswith("critic.")}
            runner.alg.policy.actor.load_state_dict(actor_sd, strict=True)
            runner.alg.policy.critic.load_state_dict(critic_sd, strict=True)
            print(
                f"[Stage3] Loaded actor ({len(actor_sd)} tensors) + critic ({len(critic_sd)} tensors); fresh log_std & optimizer",
                flush=True,
            )
            # Moderate fresh exploration std so warm-started brain adapts smoothly to real 1 ms PhysX
            runner.alg.policy.set_std_bounds(
                [0.32, 0.32, 0.32, 0.25, 0.25, 0.45], list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=True
            )
        elif agent_cfg.resume:
            path = args_cli.checkpoint or get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
            resume_checkpoint = path
            print(f"[Stage3] Resuming high-level policy from: {path}", flush=True)
            runner.load(path)
            model_payload = torch.load(path, map_location="cpu", weights_only=False)
            pool_state, pool_source, pool_warmstart = load_stage3_pool(
                path, model_payload, legacy_pool_warmstart=args_cli.legacy_pool_warmstart
            )
            vec_env.pool.load_state_dict(pool_state)
            resume_training_state = model_payload.get(TRAINING_STATE_KEY)
            runner.current_learning_iteration += 1  # model_N is complete; the next update is N+1
            vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))
            print(
                f"[Stage3] Restored PFSP pool from {pool_source} "
                f"(warmstart={pool_warmstart}, in_selfplay={vec_env.pool.in_selfplay}, "
                f"snapshots={vec_env.pool.num_active_snapshots})",
                flush=True,
            )

        initial_macro = prepare_first_rollout(
            vec_env,
            next_iteration=int(runner.current_learning_iteration),
            training_state=resume_training_state,
            jitter_start_iter=args_cli.jitter_start_iter,
            fine50hz_start_iter=args_cli.fine50hz_start_iter,
            base_macro_steps=env_cfg.selfplay.macro_steps,
        )
        print(
            f"[Stage3] First rollout iteration={runner.current_learning_iteration} "
            f"macro_steps={initial_macro[0]}..{initial_macro[1]}",
            flush=True,
        )

        # RSL-RL updates current_learning_iteration only after alg.update() returns, so use an
        # independent clock for archiving, shaping, and the next rollout's macro-step schedule.
        orig_update = runner.alg.update
        update_clock = Stage3UpdateClock(int(runner.current_learning_iteration))

        def hooked_update():
            res = orig_update()
            it = update_clock.complete_update()
            vec_env.on_iteration_end(
                it,
                runner.alg.policy,
                archive_interval=args_cli.archive_interval,
                archive_min_interval=args_cli.archive_min_interval,
                archive_win_rate=args_cli.archive_win_rate,
            )
            next_iteration = it + 1
            vec_env.current_iteration = next_iteration
            vec_env.set_macro_steps_range(
                *scheduled_macro_steps(
                    next_iteration,
                    jitter_start_iter=args_cli.jitter_start_iter,
                    fine50hz_start_iter=args_cli.fine50hz_start_iter,
                    base_macro_steps=env_cfg.selfplay.macro_steps,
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
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_with_pool

        launch_metadata = build_launch_metadata(
            resolved_args=vars(args_cli),
            raw_argv=raw_argv,
            hydra_args=hydra_args,
            seed=agent_cfg.seed,
            source_checkpoints={
                "low_level": args_cli.low_level_checkpoint,
                "high_level_init": args_cli.init_weights,
                "resume": resume_checkpoint,
            },
            source_eval_report=args_cli.source_eval_report,
            low_level_contract=ll_contract,
            gate_values={
                "promote_win_rate": args_cli.promote_win_rate,
                "min_warmup_rallies": args_cli.min_warmup_rallies,
            },
            gate_defaults={"promote_win_rate": 0.65, "min_warmup_rallies": 30000},
            gate_override_reason=args_cli.gate_override_reason,
            extra={
                "task": args_cli.task,
                "phase": args_cli.phase,
                "jitter_start_iter": args_cli.jitter_start_iter,
                "fine50hz_start_iter": args_cli.fine50hz_start_iter,
            },
        )
        launch_path = write_launch_yaml(log_dir, launch_metadata)
        print(f"[Stage3] Launch metadata: {launch_path}", flush=True)
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        # Keep init_at_random_ep_len=False so every rally starts cleanly from opening serve
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    finally:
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
    simulation_app.close()
    os._exit(0)
