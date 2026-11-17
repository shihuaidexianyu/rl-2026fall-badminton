"""Staged 103/109 PPO training; every invocation performs an explicit update budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROCESS_STARTED_WALL_TIME = time.time()

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher  # noqa: E402

STAGES = ("a0", "a1", "a2", "a_move", "a_move_swing", "serve", "receive_near", "receive_wide")
MOVEMENT_STAGES = ("a_move", "a_move_swing")


def task_variant_for(stage, complete_task, reward_design="legacy"):
    discovery_variants = {
        "r33_discovery_v1": "r33_discovery_move300",
        "r34_discovery_stability_v1": "r34_discovery_stability_move300",
    }
    if reward_design in discovery_variants:
        if stage == "a_move":
            return discovery_variants[reward_design]
        raise ValueError(f"{reward_design} is defined only for a_move")
    if reward_design == "r32_v1":
        if stage == "a_move":
            return "r32_move300"
        if stage == "a_move_swing":
            return "r32_mixed300"
        raise ValueError("r32_v1 is defined only for movement stages")
    if stage == "a_move":
        return "movement300"
    if stage == "a_move_swing":
        return "move_swing300"
    return "complete200" if complete_task else "legacy"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", choices=STAGES, default=None)
parser.add_argument(
    "--reward_design",
    choices=("legacy", "r32_v1", "r33_discovery_v1", "r34_discovery_stability_v1"),
    default="legacy",
)
parser.add_argument(
    "--height_tiers", type=float, nargs=3, default=None, help="Physically screened r32 mixed heights in metres."
)
parser.add_argument("--task", default=None, help=argparse.SUPPRESS)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument(
    "--max_iterations", type=int, default=None, help="Additional PPO updates in this invocation (required)."
)
parser.add_argument("--run_name", default=None)
parser.add_argument("--save_interval", type=int, default=50, help="Checkpoint interval in PPO updates.")
parser.add_argument(
    "--complete_task",
    action="store_true",
    help="A-stage 4 s task: post-command recovery, final 1 s hold, braking cost and one terminal hold reward.",
)
parser.add_argument("--run_dir", type=Path, default=None, help=argparse.SUPPRESS)
parser.add_argument("--resume", action="store_true", help="Full same-stage restore, then add max_iterations updates.")
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument(
    "--init_from",
    type=Path,
    default=None,
    help="Actor/normalizer/std only; same stage is allowed only for explicit legacy -> complete200 migration.",
)
parser.add_argument(
    "--a_move_fast_path",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Explicit ball-free a_move physics fast path; default False preserves historical execution (doc/36).",
)
parser.add_argument(
    "--gpu_max_rigid_patch_count",
    type=int,
    default=None,
    help="Optional movement-task PhysX patch capacity; default remains 1048576 (doc/36 benchmarks).",
)
parser.add_argument(
    "--allow_command_change",
    action="store_true",
    help="Allow a changed planner on load. Not used by the first-round experiments.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.stage is None or args_cli.max_iterations is None:
    parser.error("--stage and --max_iterations are required")
if args_cli.resume and args_cli.init_from:
    parser.error("--resume and --init_from are mutually exclusive")
if args_cli.resume and not args_cli.checkpoint:
    parser.error("--resume requires an explicit --checkpoint")
if args_cli.checkpoint and not args_cli.resume:
    parser.error("--checkpoint is only used with --resume; use --init_from for a new stage")
if args_cli.max_iterations <= 0 or args_cli.num_envs <= 0 or args_cli.save_interval <= 0:
    parser.error("--max_iterations, --num_envs and --save_interval must be positive")
if args_cli.complete_task and not args_cli.stage.startswith("a"):
    parser.error("--complete_task is only valid with A-stage ball-free command training")
if args_cli.reward_design == "r32_v1" and args_cli.stage not in MOVEMENT_STAGES:
    parser.error("r32_v1 is only valid with --stage a_move or a_move_swing")
if args_cli.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1") and args_cli.stage != "a_move":
    parser.error(f"{args_cli.reward_design} is only valid with --stage a_move")
if args_cli.height_tiers is not None and not (args_cli.reward_design == "r32_v1" and args_cli.stage == "a_move_swing"):
    parser.error("--height_tiers is only valid with r32_v1 mixed training")
if args_cli.a_move_fast_path and args_cli.stage != "a_move":
    parser.error("--a_move_fast_path is only valid with --stage a_move")
if args_cli.gpu_max_rigid_patch_count is not None:
    if args_cli.stage not in MOVEMENT_STAGES:
        parser.error("--gpu_max_rigid_patch_count is only valid for movement tasks")
    if args_cli.gpu_max_rigid_patch_count <= 0:
        parser.error("--gpu_max_rigid_patch_count must be positive")
args_cli.task = args_cli.task or (
    "BadmintonLab-Game-Command-Train" if args_cli.stage.startswith("a") else "BadmintonLab-Game-Play-Train"
)
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import (  # noqa: E402
    LearnerRunner,
    LearnerVecEnvWrapper,
    load_actor_initialization,
    set_leg_action_std,
)
from common import prepare_agent_cfg  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from resume_check import check_resume  # noqa: E402

COMMAND_CFG = (
    REPO
    / "source"
    / "badmintonlab_game"
    / "badmintonlab_game"
    / "tasks"
    / "manager_based"
    / "badmintonlab_game"
    / "command_player_cfg.py"
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def configure_agent(agent_cfg: RslRlOnPolicyRunnerCfg):
    """The frozen first-round PPO configuration from doc/26, in actual cfg objects."""
    agent_cfg = prepare_agent_cfg(agent_cfg)
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.num_steps_per_env = 24
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.experiment_name = "r26"
    agent_cfg.run_name = args_cli.run_name
    agent_cfg.resume = args_cli.resume
    agent_cfg.obs_groups = {"policy": ["policy"], "critic": ["policy", "privileged"]}
    agent_cfg.policy.init_noise_std = 0.35
    agent_cfg.policy.noise_std_type = "log"
    agent_cfg.policy.actor_obs_normalization = True
    agent_cfg.policy.critic_obs_normalization = True
    agent_cfg.policy.actor_hidden_dims = [512, 256, 128]
    agent_cfg.policy.critic_hidden_dims = [512, 256, 128]
    agent_cfg.policy.activation = "elu"
    agent_cfg.algorithm.num_learning_epochs = 5
    agent_cfg.algorithm.num_mini_batches = 16
    agent_cfg.algorithm.learning_rate = 3.0e-4
    agent_cfg.algorithm.schedule = "adaptive"
    agent_cfg.algorithm.desired_kl = 0.01
    agent_cfg.algorithm.gamma = 0.995
    agent_cfg.algorithm.lam = 0.95
    agent_cfg.algorithm.clip_param = 0.2
    agent_cfg.algorithm.entropy_coef = (
        0.003 if args_cli.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1") else 0.001
    )
    agent_cfg.algorithm.max_grad_norm = 1.0
    return agent_cfg


def new_run_dir():
    if args_cli.run_dir is not None:
        path = args_cli.run_dir.expanduser().resolve()
    else:
        name = args_cli.run_name or f"r26_{args_cli.stage}_s{args_cli.seed}"
        path = REPO / "runs" / "r26" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{name}"
    if path.exists():
        raise FileExistsError(f"Refusing to reuse/overwrite run directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = configure_agent(agent_cfg)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.stage = args_cli.stage
    env_cfg.reward_design = args_cli.reward_design
    env_cfg.a_move_fast_path = args_cli.a_move_fast_path
    if args_cli.complete_task:
        env_cfg.complete_task = True
        env_cfg.aux_episode_steps = (200, 200)
    if args_cli.stage in MOVEMENT_STAGES:
        env_cfg.complete_task = True
        env_cfg.aux_episode_steps = (300, 300)
        env_cfg.sim.physx.gpu_max_rigid_patch_count = args_cli.gpu_max_rigid_patch_count or 1048576
    if args_cli.reward_design == "r32_v1":
        env_cfg.movement_target_time_s = (2.5, 3.0)
        if args_cli.height_tiers is not None:
            env_cfg.movement_height_tiers_m = tuple(args_cli.height_tiers)
    if not args_cli.stage.startswith("a"):
        env_cfg.reward_gamma = agent_cfg.algorithm.gamma
        env_cfg.feed_probability = 0.7 if args_cli.stage.startswith("receive") else 0.0
    log_dir = new_run_dir()
    env_cfg.log_dir = str(log_dir)
    print(f"[RUN] directory: {log_dir}", flush=True)
    print(f"[STAGE] {args_cli.stage}; seed={args_cli.seed}; additional updates={args_cli.max_iterations}", flush=True)
    print(
        f"[PHYSICS] a_move_fast_path={bool(args_cli.a_move_fast_path)}; "
        f"gpu_max_rigid_patch_count={env_cfg.sim.physx.gpu_max_rigid_patch_count}",
        flush=True,
    )

    source = args_cli.checkpoint if args_cli.resume else args_cli.init_from
    same_stage_actor_init = False
    source_task_variant = None
    source_reward_design = None
    current_task_variant = task_variant_for(args_cli.stage, args_cli.complete_task, args_cli.reward_design)
    if source:
        source = source.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        saved_layout_path = source.parent / "params" / "obs_layout.json"
        saved_layout = json.loads(saved_layout_path.read_text())
        saved_stage = saved_layout.get("stage")
        source_task_variant = saved_layout.get("task_variant", "legacy")
        if args_cli.resume and saved_stage != args_cli.stage:
            raise RuntimeError(
                f"Same-stage resume required: checkpoint stage={saved_stage}, requested={args_cli.stage}"
            )
        if args_cli.resume and source_task_variant != current_task_variant:
            raise RuntimeError(
                f"Full resume cannot change task variant {source_task_variant!r} -> {current_task_variant!r}; "
                "use explicit actor-only --init_from so critic and optimizer are fresh"
            )
        source_reward_design = saved_layout.get("reward_design", "legacy")
        if args_cli.resume and source_reward_design != args_cli.reward_design:
            raise RuntimeError(
                f"Full resume cannot change reward design {source_reward_design!r} -> {args_cli.reward_design!r}; "
                "use explicit actor-only --init_from"
            )
        if args_cli.init_from and saved_stage == args_cli.stage:
            explicit_migration = source_task_variant != current_task_variant and (
                args_cli.complete_task
                or args_cli.reward_design in ("r32_v1", "r33_discovery_v1", "r34_discovery_stability_v1")
            )
            if not explicit_migration:
                raise RuntimeError(
                    "Same-stage actor-only initialization requires an explicit legacy/complete/r32/r33/r34 migration; "
                    "otherwise use --resume --checkpoint or a new stage"
                )
            same_stage_actor_init = True

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env = LearnerVecEnvWrapper(env)
        environment_ready_wall_time = time.time()
        layout = env.obs_layout
        layout.update(
            {
                "command_mode": getattr(env_cfg, "command_mode", "racket"),
                "stage": args_cli.stage,
                "reward_design": args_cli.reward_design,
                "a_move_fast_path": bool(args_cli.a_move_fast_path),
                "task_variant": current_task_variant,
                "aux_episode_steps": list(getattr(env_cfg, "aux_episode_steps", [])),
                "actor_dim": len(env.obs_layout["columns"]),
                "privileged_dim": 6,
                "critic_dim": len(env.obs_layout["columns"]) + 6,
                "critic_semantics": "relative ball position and world velocity in yaw heading frame; zeros without ball",
            }
        )
        if (layout["actor_dim"], layout["critic_dim"]) != (103, 109):
            raise RuntimeError(f"Unexpected actor/critic dimensions: {layout['actor_dim']}/{layout['critic_dim']}")
        print("[OBS] actor=103, critic=109 (103 policy + 6 privileged)", flush=True)
        params = log_dir / "params"
        params.mkdir(parents=True)
        (params / "obs_layout.json").write_text(json.dumps(layout, indent=2) + "\n")
        shutil.copy(COMMAND_CFG, params / "command_player_cfg.py")
        dump_yaml(str(params / "env.yaml"), env_cfg)
        dump_yaml(str(params / "agent.yaml"), agent_cfg)
        run_meta = {
            "stage": args_cli.stage,
            "seed": args_cli.seed,
            "num_envs": args_cli.num_envs,
            "rollout_steps": agent_cfg.num_steps_per_env,
            "source_checkpoint": str(source) if source else None,
            "load_mode": "resume" if args_cli.resume else "init_from" if args_cli.init_from else "scratch",
            "started": datetime.now().isoformat(),
            "task": args_cli.task,
            "complete_task": bool(env_cfg.complete_task),
            "task_variant": current_task_variant,
            "reward_design": args_cli.reward_design,
            "a_move_fast_path": bool(args_cli.a_move_fast_path),
            "gpu_max_rigid_patch_count": env_cfg.sim.physx.gpu_max_rigid_patch_count,
            "save_interval": args_cli.save_interval,
            "source_task_variant": source_task_variant,
            "source_reward_design": source_reward_design,
            "same_stage_actor_init": same_stage_actor_init,
        }
        (params / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        runner = LearnerRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
        digest = hashlib.sha1(
            b"".join(t.detach().cpu().numpy().tobytes() for t in runner.alg.policy.state_dict().values())
        ).hexdigest()[:12]
        print(
            f"[INIT] policy digest {digest}; feed bank {getattr(env.unwrapped, 'feed_bank_digest', 'none')}",
            flush=True,
        )
        if (REPO / ".git").is_dir():
            runner.add_git_repo_to_log(__file__)
        if source:
            check_resume(
                str(source.parent),
                str(log_dir),
                layout,
                args_cli.allow_command_change,
                allow_task_variant_change=bool(args_cli.init_from),
            )
            if args_cli.resume:
                print(f"[LOAD] same-stage FULL resume: {source}", flush=True)
                runner.load(str(source))
                restored_iteration = runner.current_learning_iteration
                # RSL-RL stores the zero-based iteration just completed and its
                # learn() range includes start_iter. Advance both the runner and
                # curriculum to the next update so labels and curricula neither
                # repeat nor fall one update behind after each process resume.
                next_iteration = restored_iteration + 1
                runner.current_learning_iteration = next_iteration
                env.set_learning_iteration(next_iteration)
                run_meta["source_checkpoint_iteration"] = restored_iteration
                run_meta["first_update_this_process"] = next_iteration
                print(
                    f"[LOAD] restored checkpoint iteration={restored_iteration}; "
                    f"next update={next_iteration}; lr={runner.alg.learning_rate:.8g}; "
                    f"will add {args_cli.max_iterations} updates",
                    flush=True,
                )
            else:
                info = load_actor_initialization(runner, str(source))
                if args_cli.reward_design == "r33_discovery_v1":
                    info["leg_std_initialization"] = set_leg_action_std(
                        runner, env.unwrapped.scene["robot_0"].joint_names, target_std=0.50
                    )
                info.update(
                    {
                        "same_stage_actor_init": same_stage_actor_init,
                        "source_task_variant": source_task_variant,
                        "source_reward_design": source_reward_design,
                        "target_reward_design": args_cli.reward_design,
                        "target_task_variant": current_task_variant,
                        "actor_normalizer_initialization": "transferred from source checkpoint",
                        "critic_and_critic_normalizer_initialization": "fresh",
                        "optimizer_initialization": "fresh Adam; no source optimizer state",
                        "optimizer_state_entry_Count_before_learning": len(runner.alg.optimizer.state),
                        "iteration_before_learning": runner.current_learning_iteration,
                        "learning_rate_before_learning": runner.alg.learning_rate,
                        "action_std_after_migration_min": float(runner.alg.policy.log_std.exp().min()),
                        "action_std_after_migration_median": float(runner.alg.policy.log_std.exp().median()),
                        "action_std_after_migration_max": float(runner.alg.policy.log_std.exp().max()),
                        "entropy_coefficient": agent_cfg.algorithm.entropy_coef,
                    }
                )
                if args_cli.stage in MOVEMENT_STAGES:
                    initial_obs = env.get_observations()["policy"]
                    with torch.inference_mode():
                        normalized = runner.alg.policy.actor_obs_normalizer(initial_obs)
                    if not bool(torch.isfinite(normalized).all()):
                        raise RuntimeError("Non-finite normalized observations at movement-task initialization")
                    stand_normalized = normalized[:, 92:94].abs()
                    info["initial_obs_normalization"] = {
                        "Count": int(initial_obs.shape[0]),
                        "source_statistics_explicitly_transferred": True,
                        "normalized_abs_median": float(normalized.abs().median()),
                        "normalized_abs_max": float(normalized.abs().max()),
                        "stand_command_columns": [92, 93],
                        "stand_raw_abs_max_m": float(initial_obs[:, 92:94].abs().max()),
                        "stand_normalized_abs_median": float(stand_normalized.median()),
                        "stand_normalized_abs_max": float(stand_normalized.max()),
                        "normalized_abs_max_per_column": normalized.abs().amax(dim=0).cpu().tolist(),
                    }
                    print(
                        "[MIGRATION] source actor normalizer retained; initial stand command "
                        f"raw |delta| max={info['initial_obs_normalization']['stand_raw_abs_max_m']:.4g}, "
                        f"normalized |delta| median={info['initial_obs_normalization']['stand_normalized_abs_median']:.4g}, "
                        f"max={info['initial_obs_normalization']['stand_normalized_abs_max']:.4g}",
                        flush=True,
                    )
                (params / "migration.json").write_text(json.dumps(info, indent=2) + "\n")
                print(
                    f"[LOAD] {'same-stage' if same_stage_actor_init else 'new-stage'} ACTOR migration: "
                    f"{source} (source iter {info['source_iteration']}); "
                    f"task variant {source_task_variant} -> {current_task_variant}; "
                    "actor normalization and source log_std restored; "
                    + (
                        "then exactly 12 leg std were set to 0.50; "
                        if args_cli.reward_design == "r33_discovery_v1"
                        else ""
                    )
                    + "critic, critic normalization, optimizer, iteration and lr=3e-4 are fresh; "
                    f"pre-update actor mean max error={info['actor_mean_max_abs_error']:.3g}",
                    flush=True,
                )
        training_ready_wall_time = time.time()
        run_meta.update(
            {
                "process_started_wall_time": PROCESS_STARTED_WALL_TIME,
                "environment_ready_wall_time": environment_ready_wall_time,
                "training_ready_wall_time": training_ready_wall_time,
                "environment_initialization_s": environment_ready_wall_time - PROCESS_STARTED_WALL_TIME,
                "runner_restore_initialization_s": training_ready_wall_time - environment_ready_wall_time,
                "initialization_to_training_ready_s": training_ready_wall_time - PROCESS_STARTED_WALL_TIME,
            }
        )
        (params / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
        print(
            f"[PERF] initialization to training ready={run_meta['initialization_to_training_ready_s']:.3f}s "
            f"(environment={run_meta['environment_initialization_s']:.3f}s, "
            f"runner/restore={run_meta['runner_restore_initialization_s']:.3f}s)",
            flush=True,
        )
        runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)
        run_meta["finished"] = datetime.now().isoformat()
        run_meta["final_iteration"] = runner.current_learning_iteration
        run_meta["completed_additional_updates"] = args_cli.max_iterations
        run_meta["stage_updates"] = runner.current_learning_iteration + 1
        run_meta["learner_transitions_this_process"] = (
            args_cli.num_envs * agent_cfg.num_steps_per_env * args_cli.max_iterations
        )
        print(
            f"[DONE] additional updates={args_cli.max_iterations}; "
            f"stage updates={run_meta['stage_updates']}; final checkpoint iteration={run_meta['final_iteration']}",
            flush=True,
        )
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            run_meta["gpu_device_used_gib_at_finish"] = (total - free) / 2**30
            run_meta["gpu_device_total_gib"] = total / 2**30
            run_meta["gpu_max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            run_meta["gpu_max_memory_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            print(
                f"[PERF] device used at finish={run_meta['gpu_device_used_gib_at_finish']:.3f} GiB; "
                f"PyTorch peak allocated={run_meta['gpu_max_memory_allocated_gib']:.3f} GiB; "
                f"reserved={run_meta['gpu_max_memory_reserved_gib']:.3f} GiB",
                flush=True,
            )
        (params / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
    # Do not call simulation_app.close(): Kit may turn a prior exception into
    # exit status 0. Normal interpreter shutdown closes it without hiding errors.
