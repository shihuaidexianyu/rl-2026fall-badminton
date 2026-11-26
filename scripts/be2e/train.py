"""Train clean-sheet T1 be2e policies (plan_ac.md).

python scripts/be2e/train.py --task T1-Be2e-Loco-v0 --headless --run_name be2e_s1
"""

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
parser.add_argument("--task", default="T1-Be2e-Loco-v0")
parser.add_argument(
    "--log_dir",
    default=None,
    help="Explicit new run directory used by the pipeline; default keeps timestamped logs/rsl_rl layout.",
)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument(
    "--resume_next_iteration", action="store_true", help="Resume from the update after a completed pipeline checkpoint."
)
parser.add_argument(
    "--init_checkpoint",
    default=None,
    help="Load Actor weights (fresh Critic & optimizer) for stage transfer (e.g., Stage 1 -> Stage 2).",
)
parser.add_argument(
    "--zero_stage2_obs_weights",
    action="store_true",
    help="Zero Actor first-layer columns for Stage 2-only ball/target obs (prevents untrained-weight shock).",
)
parser.add_argument(
    "--std_profile",
    choices=("default", "finetune", "precision", "athletic", "stroke"),
    default=None,
    help=(
        "Per-joint exploration std profile from action_contract.STD_PROFILES. Fresh runs and --init_checkpoint "
        "default to 'default'; --resume inherits the checkpoint unless this option is explicitly supplied."
    ),
)
parser.add_argument(
    "--inherit_init_log_std",
    action="store_true",
    help="With --init_checkpoint, also inherit the source Actor log_std instead of the selected profile's init std.",
)
parser.add_argument(
    "--source_eval_report",
    default=None,
    help="Optional previous-stage evaluation JSON to bind to this run's launch metadata.",
)
parser.add_argument(
    "--pool_path",
    default=None,
    help="Optional Stage 2C StratifiedBallPool .pt path override (sets env_cfg.hit.pool_path).",
)
parser.add_argument("--keep_checkpoints", type=int, default=4, help="Keep only the newest N model_*.pt checkpoints.")
parser.add_argument(
    "--skill_ladder_mode",
    choices=("legacy", "windowed"),
    default=None,
    help="Select the Stage 2C ladder. Fresh runs default to legacy, and resume inherits the checkpoint mode.",
)
parser.add_argument(
    "--reset_curriculum_on_resize",
    action="store_true",
    help="On resume with a different --num_envs, explicitly reinitialize per-env curriculum instead of raising.",
)
cli_args.add_rsl_rl_args(parser)
add_swanlab_args(parser)
AppLauncher.add_app_launcher_args(parser)
raw_argv = sys.argv.copy()
args_cli, hydra_args = parser.parse_known_args()
if args_cli.resume_next_iteration and not args_cli.resume:
    parser.error("--resume_next_iteration requires --resume")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.checkpoint_transfer import (  # noqa: E402
    CURRICULUM_STATE_KEY,
    SKILL_LADDER_STATE_KEY,
    apply_resume_std_override,
    load_actor_transfer,
    save_low_level_checkpoint,
)
from badmintonlab_game.be2e.launch_metadata import build_launch_metadata, write_launch_yaml  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import make_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.network import actor_split_from_state_dict  # noqa: E402
from badmintonlab_game.be2e.obs_layout import ACTOR_DIM, ACTOR_SLICES, STAGE2_NEW_ACTOR_FIELDS  # noqa: E402
from badmintonlab_game.be2e.pipeline import interrupt_on_termination  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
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
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.num_envs >= 32768:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    elif env_cfg.scene.num_envs >= 16384:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**22)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**23)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    if args_cli.pool_path is not None and hasattr(env_cfg, "hit"):
        env_cfg.hit.pool_path = args_cli.pool_path
    env_cfg.seed = agent_cfg.seed

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(args_cli.log_dir) if args_cli.log_dir else os.path.join(log_root, run_name)
    run_name = os.path.basename(log_dir)
    env_cfg.log_dir = log_dir
    resume_checkpoint = None
    resume_payload = {}
    if agent_cfg.resume:
        resume_checkpoint = args_cli.checkpoint or get_checkpoint_path(
            log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
        )
        resume_payload = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
    init_payload = (
        torch.load(args_cli.init_checkpoint, map_location="cpu", weights_only=False)
        if args_cli.init_checkpoint and not agent_cfg.resume
        else None
    )
    # The actor architecture (plain MLP or a named split) must be fixed before the runner builds the optimizer.
    source_payload = resume_payload or init_payload
    if source_payload:
        ckpt_split = actor_split_from_state_dict(source_payload["model_state_dict"])
        cfg_split = agent_cfg.policy.actor_split or None
        if cfg_split is not None and cfg_split != ckpt_split:
            raise ValueError(
                f"agent.policy.actor_split={cfg_split} but the checkpoint actor is {ckpt_split or 'a plain MLP'}; "
                "build a split checkpoint with scripts/be2e/make_split_actor.py instead"
            )
        agent_cfg.policy.actor_split = ckpt_split
    if agent_cfg.policy.actor_split:
        print(f"[INFO] Split actor: {agent_cfg.policy.actor_split}")
    ladder_state = resume_payload.get(SKILL_LADDER_STATE_KEY)
    hit_curriculum = getattr(env_cfg, "hit_curriculum", None)
    uses_ladder = hit_curriculum is not None and hit_curriculum.use_skill_ladder
    if args_cli.skill_ladder_mode is not None and not uses_ladder:
        raise ValueError("--skill_ladder_mode requires a task with the Stage 2C skill ladder enabled")
    if uses_ladder:
        if args_cli.skill_ladder_mode is not None:
            hit_curriculum.ladder_mode = args_cli.skill_ladder_mode
        elif ladder_state is not None:
            hit_curriculum.ladder_mode = ladder_state.get("mode", "legacy")
        print(f"[INFO] Stage 2C skill ladder mode: {hit_curriculum.ladder_mode}")
    print(f"[INFO] task={args_cli.task} envs={env_cfg.scene.num_envs} dt={env_cfg.sim.dt}x{env_cfg.decimation}")
    print(f"[INFO] Logging experiment in: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = Be2eVecEnv(env)
        loco_curriculum = getattr(vec_env.unwrapped, "loco_curriculum", None)
        hit_2ab_curriculum = getattr(vec_env.unwrapped, "hit_2ab_curriculum", None)
        runner_cfg = apply_swanlab_args(
            agent_cfg.to_dict(),
            args_cli,
            run_name=run_name,
            context={
                "task": args_cli.task,
                "num_envs": env_cfg.scene.num_envs,
                "seed": agent_cfg.seed,
                "resume": bool(agent_cfg.resume),
                "sim_dt": env_cfg.sim.dt,
                "decimation": env_cfg.decimation,
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"
        runner = ConsoleOnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)

        # A fresh task starts at the selected profile. Resume restores the complete checkpoint first;
        # only an explicitly requested profile changes its persisted bounds, retaining learned log_std.
        std_profile = args_cli.std_profile or "default"
        init_s, min_s, max_s = per_joint_std_bounds(vec_env.unwrapped.joint_names, profile=std_profile)
        if not agent_cfg.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
        print(
            f"[INFO] std_profile={std_profile} "
            f"(mean init={sum(init_s) / len(init_s):.3f}, mean cap={sum(max_s) / len(max_s):.3f})"
        )

        if agent_cfg.resume:
            print(f"[INFO] Resuming (weights + SplitOptimizer) from: {resume_checkpoint}")
            runner.load(resume_checkpoint)
            if args_cli.resume_next_iteration:
                runner.current_learning_iteration += 1
            apply_resume_std_override(
                runner.alg.policy,
                init_std=init_s,
                min_std=min_s,
                max_std=max_s,
                override=args_cli.std_profile is not None,
            )
            if args_cli.std_profile is not None:
                print(f"[INFO] Applied explicit std_profile override after checkpoint load: {std_profile}")
            env_u = vec_env.unwrapped
            ladder = getattr(env_u, "skill_ladder", None)
            curriculum_payload = resume_payload.get(CURRICULUM_STATE_KEY)
            load_curriculum = getattr(env_u, "load_curriculum_state", None)
            if ladder is None and ladder_state is not None:
                raise ValueError("Checkpoint contains a skill ladder, but the selected resume task does not")
            if load_curriculum is None and curriculum_payload is not None:
                raise ValueError("Checkpoint contains global curriculum state, but the selected resume task does not")
            if ladder is not None and ladder_state is not None:
                restored = ladder.load_state_dict(
                    ladder_state,
                    allow_resize=args_cli.reset_curriculum_on_resize,
                    resize_init_level=env_cfg.hit_curriculum.ladder_init_level,
                )
                print(f"[INFO] Per-env skill ladder restore: restored={restored} num_envs={ladder.num_envs}")
            if load_curriculum is not None and curriculum_payload is not None:
                load_curriculum(curriculum_payload, allow_resize=args_cli.reset_curriculum_on_resize)
                print(
                    f"[INFO] Curriculum restore: mode={'per-env' if loco_curriculum is not None or hit_2ab_curriculum is not None else 'fixed/global'} "
                    f"stage={getattr(env_u, 'hit_stage', '-')} "
                    f"in_2b_plus={getattr(env_u, 'in_2b_plus', '-')}"
                )
            if (ladder_state is None and ladder is not None) or (curriculum_payload is None and load_curriculum):
                print("[INFO] Legacy checkpoint lacks curriculum state; using configured initial levels.")
            if ladder is not None or curriculum_payload is not None:
                print("[INFO] Training-state resume: restarting all physical episodes with restored curriculum.")
                vec_env.reset()
        elif args_cli.init_checkpoint:
            inherit_std = args_cli.inherit_init_log_std
            print(f"[INFO] Stage continuation (Actor weights only, fresh Critic) from: {args_cli.init_checkpoint}")
            print(
                f"[INFO] Actor exploration std: {'inherited source log_std' if inherit_std else std_profile + ' init'}"
            )
            sd = init_payload["model_state_dict"]
            load_actor_transfer(
                runner.alg.policy,
                sd,
                init_std=init_s,
                min_std=min_s,
                max_std=max_s,
                inherit_log_std=inherit_std,
            )
            if args_cli.zero_stage2_obs_weights:
                cols = [c for fname in STAGE2_NEW_ACTOR_FIELDS for c in range(*ACTOR_SLICES[fname].indices(ACTOR_DIM))]
                runner.alg.policy.zero_actor_obs_columns(cols)
                print(f"[INFO] Zero-initialized {len(cols)} newly activated Stage 2 Actor input columns.")
            source_curriculum = init_payload.get(CURRICULUM_STATE_KEY)
            if loco_curriculum is not None and source_curriculum and "in_2b_plus" not in source_curriculum:
                vec_env.unwrapped.restore_loco_levels(source_curriculum, transfer=True)
                vec_env.reset()
                print("[INFO] Stage 1 transfer: inherited the training level distribution with fresh evidence windows.")
            runner.current_learning_iteration = 0

        # Hook checkpoint pruning into runner.save to protect persistent disk quota
        orig_save = runner.save

        low_level_contract = make_low_level_contract(args_cli.task, env_cfg.action_target_overshoot_scale)

        def save_and_prune(path, infos=None):
            env_u = vec_env.unwrapped
            ladder = getattr(env_u, "skill_ladder", None)
            ladder_state = ladder.state_dict() if ladder is not None else None
            snapshot = getattr(env_u, "curriculum_state_dict", None)
            save_low_level_checkpoint(
                path,
                lambda temporary: orig_save(temporary, infos=infos),
                ladder_state,
                low_level_contract,
                snapshot() if snapshot is not None else None,
            )
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_and_prune

        launch_metadata = build_launch_metadata(
            resolved_args=vars(args_cli),
            raw_argv=raw_argv,
            hydra_args=hydra_args,
            seed=agent_cfg.seed,
            source_checkpoints={"actor_init": args_cli.init_checkpoint, "resume": resume_checkpoint},
            source_eval_report=args_cli.source_eval_report,
            low_level_contract=low_level_contract,
            extra={
                "task": args_cli.task,
                "std_profile_argument": args_cli.std_profile,
                "inherit_init_log_std": args_cli.inherit_init_log_std,
                "training_state_resume": bool(agent_cfg.resume),
                "skill_ladder_mode": hit_curriculum.ladder_mode if uses_ladder else None,
                "loco_per_env_curriculum": loco_curriculum is not None,
                "hit_2ab_per_env_curriculum": hit_2ab_curriculum is not None,
            },
        )
        launch_path = write_launch_yaml(log_dir, launch_metadata)
        print(f"[INFO] Launch metadata: {launch_path}")
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        # kill / a closed tmux pane -> KeyboardInterrupt, so the runner closes the SwanLab run as "aborted".
        interrupt_on_termination()
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations,
            init_at_random_ep_len=loco_curriculum is None and hit_2ab_curriculum is None,
        )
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
    simulation_app.close()
