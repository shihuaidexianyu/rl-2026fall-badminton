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
parser.add_argument("--std_profile", choices=("default", "polish", "explore"), default=None)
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
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTOR_SLICES, per_stage2b_std_bounds  # noqa: E402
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


def _load_actor_weights_only(policy: torch.nn.Module, model_sd: dict[str, torch.Tensor]) -> None:
    actor_sd = {k[len("actor.") :]: v for k, v in model_sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError("Checkpoint has no 'actor.*' weights")
    policy.actor.load_state_dict(actor_sd, strict=True)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.stage2a_checkpoint = os.path.abspath(args_cli.stage2a_checkpoint)
    if not os.path.isfile(env_cfg.stage2a_checkpoint):
        raise FileNotFoundError(f"Frozen Stage 2A checkpoint not found: {env_cfg.stage2a_checkpoint}")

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

    print(
        f"[v2-2B] task={args_cli.task} envs={env_cfg.scene.num_envs} "
        f"dt={env_cfg.sim.dt}x{env_cfg.decimation} delay={env_cfg.delay_s} "
        f"stage2a={env_cfg.stage2a_checkpoint} log_dir={log_dir}",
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
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"

        runner = V2OnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)

        std_profile = args_cli.std_profile or ("polish" if args_cli.init_checkpoint else "default")
        init_s, min_s, max_s = per_stage2b_std_bounds(std_profile)
        if not agent_cfg.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)

        if agent_cfg.resume:
            ckpt_path = args_cli.checkpoint or get_checkpoint_path(
                log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
            )
            print(f"[v2-2B] Resuming full training state from: {ckpt_path}", flush=True)
            runner.load(ckpt_path)
            if args_cli.std_profile is not None:
                runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        elif args_cli.init_checkpoint:
            payload = torch.load(args_cli.init_checkpoint, map_location="cpu", weights_only=False)
            _load_actor_weights_only(runner.alg.policy, payload["model_state_dict"])
            if args_cli.reset_is_serve_weights:
                with torch.no_grad():
                    runner.alg.policy.actor[0].weight[:, STAGE2B_ACTOR_SLICES["is_serve"]].zero_()
                print("[v2-2B] Zeroed actor first-layer is_serve column to transfer FH swing prior to serves", flush=True)
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
            runner.current_learning_iteration = 0
            print(f"[v2-2B] Loaded Actor weights from {args_cli.init_checkpoint} with std_profile={std_profile}", flush=True)

        orig_save = runner.save

        def save_and_prune(path: str, infos=None):
            orig_save(path, infos=infos)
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
