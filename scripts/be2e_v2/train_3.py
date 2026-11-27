"""Train ``be2e_v2`` Stage 3 5 Hz tactical self-play over frozen Stage 2A + Stage 2B + ballistic_solver.

Example:
    python scripts/be2e_v2/train_3.py --headless \
      --stage2a_checkpoint logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt \
      --stage2b_checkpoint logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms/model_1599.pt \
      --num_envs 4096 --max_iterations 300 --run_name s3_v2_physx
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "be2e"))
import cli_args  # noqa: E402
from swanlab_cli import add_swanlab_args, apply_swanlab_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--stage2a_checkpoint", required=True, help="Frozen Stage 2A 12-DoF leg checkpoint.")
parser.add_argument(
    "--stage2b_checkpoint",
    required=True,
    help="Frozen Stage 2B (13-D) or Stage 2C (25-D leg-residual) checkpoint.",
)
parser.add_argument(
    "--leg_residual_scale",
    type=float,
    default=None,
    help="Override Stage 2C leg residual scale (auto-read from checkpoint infos or 0.30 for 25-D checkpoints).",
)
parser.add_argument("--log_dir", default=None)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=300)
parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
parser.add_argument("--promote_win_rate", type=float, default=0.65)
parser.add_argument("--min_warmup_rallies", type=int, default=15000)
parser.add_argument("--archive_interval", type=int, default=20)
parser.add_argument("--archive_min_interval", type=int, default=6)
parser.add_argument("--archive_win_rate", type=float, default=0.65)
parser.add_argument("--jitter_start_iter", type=int, default=0)
parser.add_argument("--fine50hz_start_iter", type=int, default=0)
parser.add_argument("--init_weights", default=None, help="Warm-start from fast surrogate Stage 3 checkpoint.")
parser.add_argument("--keep_checkpoints", type=int, default=6)
cli_args.add_rsl_rl_args(parser)
add_swanlab_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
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
from badmintonlab_game.be2e_v2.obs_2b import (  # noqa: E402
    DEFAULT_LEG_RESIDUAL_SCALE,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2C_ACTION_DIM,
    infer_stage2b_actor_out_dim,
)
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS  # noqa: E402
from badmintonlab_game.be2e_v2.selfplay_v2_env import V2SelfPlayHierarchicalVecEnv  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_be2e_ppo_classes()


def _load_frozen_ln_actor(
    ckpt_path: str, in_dim: int, out_dim: int | None, device: str
) -> tuple[torch.nn.Module, int, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    infos = payload.get("infos") if isinstance(payload, dict) and isinstance(payload.get("infos"), dict) else {}
    inferred_out = infer_stage2b_actor_out_dim(sd) if out_dim is None else int(out_dim)
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor = build_ln_mlp(in_dim, inferred_out, hdims).to(device)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, inferred_out, infos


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
    if env_cfg.scene.num_envs >= 8192:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**24)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**25)
    elif env_cfg.scene.num_envs >= 2048:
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

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(args_cli.log_dir) if args_cli.log_dir else os.path.join(log_root, run_name)
    run_name = os.path.basename(log_dir)
    env_cfg.log_dir = log_dir
    os.makedirs(log_dir, exist_ok=True)

    print(
        f"[Stage3-V2] task={args_cli.task} courts={env_cfg.scene.num_envs} phase={args_cli.phase} "
        f"s2a={args_cli.stage2a_checkpoint} s2b={args_cli.stage2b_checkpoint} -> {log_dir}",
        flush=True,
    )

    stage2a_actor, _, _ = _load_frozen_ln_actor(
        args_cli.stage2a_checkpoint, STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, agent_cfg.device
    )
    loaded_2b, s2b_out_dim, s2b_infos = _load_frozen_ln_actor(
        args_cli.stage2b_checkpoint, STAGE2B_ACTOR_DIM, None, agent_cfg.device
    )
    if s2b_out_dim not in (STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM):
        raise ValueError(f"Unsupported Stage 2B/2C actor out_dim={s2b_out_dim} in {args_cli.stage2b_checkpoint}")
    residual_actor = None
    res_mode = str(s2b_infos.get("residual_mode", "none"))
    if res_mode == "dual_frozen":
        base_2b_ckpt = str(s2b_infos.get("stage2b_base_checkpoint", ""))
        if not base_2b_ckpt or not os.path.isfile(base_2b_ckpt):
            raise FileNotFoundError(f"Stage 2C dual_frozen base checkpoint missing: {base_2b_ckpt!r}")
        stage2b_actor, _, _ = _load_frozen_ln_actor(
            base_2b_ckpt, STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM, agent_cfg.device
        )
        residual_actor = loaded_2b
        env_cfg.selfplay.upper_residual_scale = float(s2b_infos.get("upper_residual_scale", 0.25))
        env_cfg.selfplay.offset_residual_scale = float(s2b_infos.get("offset_residual_scale", 0.25))
        env_cfg.selfplay.leg_residual_scale = float(
            args_cli.leg_residual_scale
            if args_cli.leg_residual_scale is not None
            else s2b_infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE)
        )
        print(
            f"[Stage3-V2] Loaded dual-frozen Stage 2C adapter ({args_cli.stage2b_checkpoint}) over base "
            f"{base_2b_ckpt} | scales=({env_cfg.selfplay.upper_residual_scale},"
            f"{env_cfg.selfplay.offset_residual_scale},{env_cfg.selfplay.leg_residual_scale})",
            flush=True,
        )
    else:
        stage2b_actor = loaded_2b
        if args_cli.leg_residual_scale is not None:
            leg_res_scale = float(args_cli.leg_residual_scale)
        elif "leg_residual_scale" in s2b_infos:
            leg_res_scale = float(s2b_infos["leg_residual_scale"])
        else:
            leg_res_scale = DEFAULT_LEG_RESIDUAL_SCALE if s2b_out_dim >= STAGE2C_ACTION_DIM else 0.0
        env_cfg.selfplay.leg_residual_scale = leg_res_scale
        print(f"[Stage3-V2] Loaded Stage 2B/2C actor out_dim={s2b_out_dim}, leg_residual_scale={leg_res_scale}", flush=True)

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = V2SelfPlayHierarchicalVecEnv(
            raw_env, stage2a_actor, stage2b_actor, residual_actor=residual_actor, selfplay_cfg=env_cfg.selfplay
        )
        runner_cfg = apply_swanlab_args(
            agent_cfg.to_dict(),
            args_cli,
            run_name=run_name,
            context={
                "task": args_cli.task,
                "num_envs": env_cfg.scene.num_envs,
                "seed": agent_cfg.seed,
                "phase": args_cli.phase,
                "stage2a_checkpoint": args_cli.stage2a_checkpoint,
                "stage2b_checkpoint": args_cli.stage2b_checkpoint,
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"
        runner = ConsoleOnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.alg.policy.set_std_bounds(
            list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not agent_cfg.resume
        )
        vec_env.set_live_policy(runner.alg.policy)

        resume_training_state = None
        if args_cli.init_weights and not agent_cfg.resume:
            payload = torch.load(args_cli.init_weights, map_location=agent_cfg.device, weights_only=False)
            sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            critic_sd = {k[len("critic.") :]: v for k, v in sd.items() if k.startswith("critic.")}
            runner.alg.policy.actor.load_state_dict(actor_sd, strict=True)
            runner.alg.policy.critic.load_state_dict(critic_sd, strict=True)
            runner.alg.policy.set_std_bounds(
                [0.32, 0.32, 0.32, 0.25, 0.25, 0.45], list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=True
            )
            print(f"[Stage3-V2] Warm-started actor/critic from {args_cli.init_weights}", flush=True)
        elif agent_cfg.resume and args_cli.checkpoint:
            runner.load(args_cli.checkpoint)
            model_payload = torch.load(args_cli.checkpoint, map_location="cpu", weights_only=False)
            pool_state, pool_source, _ = load_stage3_pool(args_cli.checkpoint, model_payload)
            vec_env.pool.load_state_dict(pool_state)
            resume_training_state = model_payload.get(TRAINING_STATE_KEY)
            runner.current_learning_iteration += 1
            vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))
            print(f"[Stage3-V2] Resumed from {args_cli.checkpoint} (pool={pool_source})", flush=True)

        prepare_first_rollout(
            vec_env,
            next_iteration=int(runner.current_learning_iteration),
            training_state=resume_training_state,
            jitter_start_iter=args_cli.jitter_start_iter,
            fine50hz_start_iter=args_cli.fine50hz_start_iter,
            base_macro_steps=env_cfg.selfplay.macro_steps,
        )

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
            next_it = it + 1
            vec_env.current_iteration = next_it
            vec_env.set_macro_steps_range(
                *scheduled_macro_steps(
                    next_it,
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
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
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
