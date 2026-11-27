"""Train ``be2e_v2`` Stage 2B (strictly 1 ms x 20 upper-body hitting + 4D lower-body offset with frozen Stage 2A).

Example:
    python scripts/be2e_v2/train_2b.py \
        --stage2a_checkpoint logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_polish/model_399.pt \
        --headless --num_envs 8192 --max_iterations 2000 \
        --swanlab --swanlab_metrics full \
        --swanlab_project badmintonlab-be2e-v2 \
        --swanlab_group be2e_v2_phase2 \
        --swanlab_name s2b_v2_1ms
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
_BE2E_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "be2e")
_RSL_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "rsl_rl")
sys.path.insert(0, _BE2E_SCRIPTS)
sys.path.insert(0, _RSL_SCRIPTS)

import cli_args  # noqa: E402
from swanlab_cli import add_swanlab_args, apply_swanlab_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-Stage2B-v0")
parser.add_argument("--stage2a_checkpoint", required=True, help="Frozen verified Stage 2A checkpoint (.pt).")
parser.add_argument(
    "--stage2b_base_checkpoint",
    default=None,
    help="Frozen verified Stage 2B checkpoint (.pt) for dual-frozen Stage 2C whole-body residual adapter mode.",
)
parser.add_argument("--log_dir", default=None, help="Explicit output directory.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument(
    "--init_checkpoint",
    default=None,
    help="Load Stage 2B Actor weights only (fresh 3-head Critic & SplitOptimizer).",
)
parser.add_argument(
    "--reset_is_serve_weights",
    action="store_true",
    help="Zero actor first-layer column for is_serve when warm-starting from a checkpoint with serve-avoidance weights.",
)
parser.add_argument(
    "--std_profile",
    choices=("default", "polish", "explore", "residual", "residual_polish", "dual_residual"),
    default=None,
)
parser.add_argument("--upper_residual_scale", type=float, default=None)
parser.add_argument("--offset_residual_scale", type=float, default=None)
parser.add_argument(
    "--leg_residual_scale",
    type=float,
    default=None,
    help="Optional override for Stage 2C bounded leg residual scale (e.g. 0.25).",
)
parser.add_argument("--keep_checkpoints", type=int, default=5)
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
from badmintonlab_game.be2e.pipeline import interrupt_on_termination  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv  # noqa: E402
from badmintonlab_game.be2e_v2.multi_critic_ppo import install_v2_ppo_classes  # noqa: E402
from badmintonlab_game.be2e_v2.obs_2b import (  # noqa: E402
    STAGE2B_ACTOR_SLICES,
    STAGE2C_ACTION_DIM,
    expand_stage2b_actor_to_2c,
    infer_stage2b_actor_out_dim,
    per_stage2b_std_bounds,
    zero_init_actor_output,
)
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_v2_ppo_classes()


class V2OnPolicyRunner(ConsoleOnPolicyRunner):
    """Reduces union of all keys across ``ep_infos`` so late-step RewMean/RewStd/Hit/Serve logs never drop."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        ep_infos = locs.get("ep_infos") or []
        if ep_infos:
            groups: dict[str, list[torch.Tensor]] = {}
            for info in ep_infos:
                for key, value in info.items():
                    t = torch.as_tensor(value, device=self.device).reshape(-1)
                    if t.numel() > 0:
                        groups.setdefault(key, []).append(t.float())
            merged = {k: torch.cat(vals).mean() for k, vals in groups.items()}
            locs = {**locs, "ep_infos": [merged]}
        super().log(locs, width=width, pad=pad)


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


def _load_actor_weights_only(policy: torch.nn.Module, model_sd: dict[str, torch.Tensor]) -> bool:
    """Load Stage 2B/2C actor weights, auto-expanding 13-D -> 25-D with zero-init leg residual head if needed.

    Returns True when a 13-D -> 25-D expansion was performed.
    """
    src_out = infer_stage2b_actor_out_dim(model_sd)
    dst_sd = policy.actor.state_dict()
    w_keys = [k for k, v in dst_sd.items() if k.endswith(".weight") and v.ndim == 2]
    w_keys.sort(key=lambda s: int(s.split(".")[0]))
    dst_out = int(dst_sd[w_keys[-1]].shape[0])
    if src_out != dst_out:
        expand_stage2b_actor_to_2c(model_sd, policy.actor)
        return True
    actor_sd = {k[len("actor.") :]: v for k, v in model_sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError("Checkpoint has no 'actor.*' weights")
    policy.actor.load_state_dict(actor_sd, strict=True)
    return False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.stage2a_checkpoint = os.path.abspath(args_cli.stage2a_checkpoint)
    if not os.path.isfile(env_cfg.stage2a_checkpoint):
        raise FileNotFoundError(f"Frozen Stage 2A checkpoint not found: {env_cfg.stage2a_checkpoint}")
    if args_cli.stage2b_base_checkpoint:
        env_cfg.stage2b_base_checkpoint = os.path.abspath(args_cli.stage2b_base_checkpoint)
        if not os.path.isfile(env_cfg.stage2b_base_checkpoint):
            raise FileNotFoundError(f"Frozen Stage 2B base checkpoint not found: {env_cfg.stage2b_base_checkpoint}")
    if args_cli.upper_residual_scale is not None:
        env_cfg.upper_residual_scale = float(args_cli.upper_residual_scale)
    if args_cli.offset_residual_scale is not None:
        env_cfg.offset_residual_scale = float(args_cli.offset_residual_scale)
    if args_cli.leg_residual_scale is not None:
        env_cfg.leg_residual_scale = float(args_cli.leg_residual_scale)
    use_dual_res = bool(getattr(env_cfg, "stage2b_base_checkpoint", ""))
    use_leg_res = use_dual_res or (float(getattr(env_cfg, "leg_residual_scale", 0.0)) > 0.0)
    if use_leg_res:
        env_cfg.action_space = STAGE2C_ACTION_DIM

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.num_envs >= 16384:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    env_cfg.seed = agent_cfg.seed

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(args_cli.log_dir) if args_cli.log_dir else os.path.join(log_root, run_name)
    run_name = os.path.basename(log_dir)
    env_cfg.log_dir = log_dir

    stage_tag = "v2-2C-DualRes" if use_dual_res else ("v2-2C" if use_leg_res else "v2-2B")
    print(
        f"[{stage_tag}] task={args_cli.task} envs={env_cfg.scene.num_envs} "
        f"dt={env_cfg.sim.dt}x{env_cfg.decimation} delay={env_cfg.delay_s} "
        f"res_scales=({env_cfg.upper_residual_scale},{env_cfg.offset_residual_scale},{env_cfg.leg_residual_scale}) "
        f"stage2a={env_cfg.stage2a_checkpoint} stage2b_base={env_cfg.stage2b_base_checkpoint or 'none'} "
        f"log_dir={log_dir}",
        flush=True,
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = Be2eVecEnv(env)
        runner_cfg = apply_swanlab_args(
            agent_cfg.to_dict(),
            args_cli,
            run_name=run_name,
            context={
                "task": args_cli.task,
                "num_envs": env_cfg.scene.num_envs,
                "seed": agent_cfg.seed,
                "sim_dt": env_cfg.sim.dt,
                "decimation": env_cfg.decimation,
                "stage2a_checkpoint": env_cfg.stage2a_checkpoint,
                "stage2b_base_checkpoint": env_cfg.stage2b_base_checkpoint,
                "upper_residual_scale": float(env_cfg.upper_residual_scale),
                "offset_residual_scale": float(env_cfg.offset_residual_scale),
                "leg_residual_scale": float(env_cfg.leg_residual_scale),
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"

        runner = V2OnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)

        default_prof = (
            "dual_residual"
            if use_dual_res
            else ("residual" if use_leg_res else ("polish" if args_cli.init_checkpoint else "default"))
        )
        std_profile = args_cli.std_profile or default_prof
        init_s, min_s, max_s = per_stage2b_std_bounds(std_profile, include_leg_residual=use_leg_res)
        if not agent_cfg.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)

        if agent_cfg.resume:
            ckpt_path = args_cli.checkpoint or get_checkpoint_path(
                log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
            )
            print(f"[{stage_tag}] Resuming full training state from: {ckpt_path}", flush=True)
            runner.load(ckpt_path)
            if args_cli.std_profile is not None:
                runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        elif args_cli.init_checkpoint:
            payload = torch.load(args_cli.init_checkpoint, map_location="cpu", weights_only=False)
            expanded = _load_actor_weights_only(runner.alg.policy, payload["model_state_dict"])
            if args_cli.reset_is_serve_weights:
                with torch.no_grad():
                    runner.alg.policy.actor[0].weight[:, STAGE2B_ACTOR_SLICES["is_serve"]].zero_()
                print(f"[{stage_tag}] Zeroed actor first-layer is_serve column", flush=True)
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
            runner.current_learning_iteration = 0
            exp_note = " (expanded 13-D -> 25-D with zero-init leg residual head)" if expanded else ""
            print(
                f"[{stage_tag}] Loaded Actor weights from {args_cli.init_checkpoint}{exp_note} "
                f"with std_profile={std_profile}",
                flush=True,
            )
        elif use_dual_res:
            zero_init_actor_output(runner.alg.policy.actor)
            print(
                f"[{stage_tag}] Zero-initialized 25-D dual-frozen residual adapter output layer "
                f"(exact Iter-0 parity with frozen Stage 2A + Stage 2B, std_profile={std_profile})",
                flush=True,
            )

        orig_save = runner.save

        def save_and_prune(path: str, infos=None):
            merged_infos = dict(infos) if isinstance(infos, dict) else {}
            merged_infos["residual_mode"] = "dual_frozen" if use_dual_res else ("leg_only" if use_leg_res else "none")
            merged_infos["stage2b_base_checkpoint"] = env_cfg.stage2b_base_checkpoint
            merged_infos["upper_residual_scale"] = float(env_cfg.upper_residual_scale)
            merged_infos["offset_residual_scale"] = float(env_cfg.offset_residual_scale)
            merged_infos["leg_residual_scale"] = float(env_cfg.leg_residual_scale)
            orig_save(path, infos=merged_infos)
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_and_prune
        os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        interrupt_on_termination()
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(exit_code)
