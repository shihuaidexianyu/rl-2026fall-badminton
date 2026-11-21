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

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2e-SelfPlay-v0")
parser.add_argument("--low_level_checkpoint", required=True, help="Frozen Stage 2BPolish/2C low-level checkpoint.")
parser.add_argument("--num_envs", type=int, default=16384, help="Number of parallel two-player badminton courts.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=600)
parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
parser.add_argument("--promote_win_rate", type=float, default=0.65, help="Baseline win rate to unlock self-play.")
parser.add_argument("--min_warmup_rallies", type=int, default=30000)
parser.add_argument("--archive_interval", type=int, default=25, help="Fallback max snapshot interval (iters) in self-play.")
parser.add_argument("--archive_min_interval", type=int, default=8, help="Minimum cooldown iters between adaptive PFSP archives.")
parser.add_argument("--archive_win_rate", type=float, default=0.65, help="Archive new PFSP snapshot once win_vs_hist >= this.")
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
    "--serve_min_x",
    type=float,
    default=2.30,
    help="Minimum opponent-half x (m) for opening serve targets when > 0 (default 2.30 clears 1.98m white line; <=0 disables).",
)
parser.add_argument(
    "--no_short_serve_line",
    action="store_true",
    help="Disable BWF short-service-line (< 1.98m) serve fault adjudication during Stage 3 policy training.",
)
parser.add_argument("--keep_checkpoints", type=int, default=6)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import obs_layout as OL  # noqa: E402
from badmintonlab_game.be2e.ppo import install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.selfplay_env import SelfPlayHierarchicalVecEnv  # noqa: E402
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
            numbered.append((int(m.group(1)), path))
    numbered.sort()
    for _, path in numbered[:-keep]:
        try:
            os.remove(path)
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
    env_cfg.selfplay.serve_min_x = args_cli.serve_min_x if args_cli.serve_min_x > 0.0 else None
    env_cfg.selfplay.enforce_short_service_line = not args_cli.no_short_serve_line

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir

    print(
        f"[Stage3] task={args_cli.task} courts={env_cfg.scene.num_envs} phase={args_cli.phase} "
        f"promote_wr={args_cli.promote_win_rate:.2f} serve_min_x={env_cfg.selfplay.serve_min_x} "
        f"short_srv_line={env_cfg.selfplay.enforce_short_service_line} low_level={args_cli.low_level_checkpoint}",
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
        runner = ConsoleOnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)
        runner.alg.policy.set_std_bounds(
            list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not agent_cfg.resume
        )
        vec_env.set_live_policy(runner.alg.policy)

        pool_ckpt_path = os.path.join(log_dir, "pfsp_pool.pt")
        if args_cli.init_weights and not agent_cfg.resume:
            print(f"[Stage3] Warm-starting Actor/Critic weights (fresh optimizer & real PFSP pool): {args_cli.init_weights}", flush=True)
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
                [0.32, 0.32, 0.32, 0.25, 0.25], list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=True
            )
        elif agent_cfg.resume:
            path = args_cli.checkpoint or get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[Stage3] Resuming high-level policy from: {path}", flush=True)
            runner.load(path)
            src_pool = os.path.join(os.path.dirname(path), "pfsp_pool.pt")
            if os.path.isfile(src_pool):
                vec_env.pool.load_state_dict(torch.load(src_pool, map_location="cpu", weights_only=False))
                print(
                    f"[Stage3] Restored PFSP pool from {src_pool} "
                    f"(in_selfplay={vec_env.pool.in_selfplay}, snapshots={len(vec_env.pool.snapshots)})",
                    flush=True,
                )

        # Hook PFSP snapshot archiving, 5->50 Hz jitter schedule, and PFSP pool checkpointing
        orig_update = runner.alg.update

        def hooked_update():
            res = orig_update()
            it = int(runner.current_learning_iteration) + 1
            vec_env.on_iteration_end(
                it,
                runner.alg.policy,
                archive_interval=args_cli.archive_interval,
                archive_min_interval=args_cli.archive_min_interval,
                archive_win_rate=args_cli.archive_win_rate,
            )
            if args_cli.fine50hz_start_iter > 0 and it >= args_cli.fine50hz_start_iter:
                vec_env.set_macro_steps_range(1, 1)
            elif args_cli.jitter_start_iter > 0 and it >= args_cli.jitter_start_iter:
                vec_env.set_macro_steps_range(1, env_cfg.selfplay.macro_steps)
            return res

        runner.alg.update = hooked_update

        orig_save = runner.save

        def save_with_pool(path, infos=None):
            orig_save(path, infos=infos)
            torch.save(vec_env.pool.state_dict(), pool_ckpt_path)
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_with_pool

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
