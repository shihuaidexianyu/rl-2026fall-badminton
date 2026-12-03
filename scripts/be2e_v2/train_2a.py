"""Train ``be2e_v2`` Stage 2A (Multi-Critic Asymmetric Actor-Critic lower-body chassis).

Examples:
    python scripts/be2e_v2/train_2a.py --task T1-Be2eV2-Stage2AFast-v0 --headless --num_envs 32768
    python scripts/be2e_v2/train_2a.py --task T1-Be2eV2-Stage2A-v0 --headless --init_checkpoint <fast_ckpt>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import sys
from copy import deepcopy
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
parser.add_argument("--task", default="T1-Be2eV2-Stage2AFast-v0")
parser.add_argument("--log_dir", default=None, help="Explicit output directory.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument(
    "--init_checkpoint",
    default=None,
    help="Load Actor weights (fresh 3-head Critic & SplitOptimizer) e.g. 5 ms -> 1 ms polish.",
)
parser.add_argument("--std_profile", choices=("default", "polish", "unleash"), default=None)
parser.add_argument("--keep_checkpoints", type=int, default=5)
parser.add_argument("--source_eval_report", help="Acceptance report for the starting checkpoint.")
parser.add_argument("--actor_reference_checkpoint", help="Frozen Stage 2A actor used to preserve existing motion.")
parser.add_argument("--actor_reference_coef", type=float, default=20.0, help="Action MSE weight with a frozen actor.")
cli_args.add_rsl_rl_args(parser)
add_swanlab_args(parser)
AppLauncher.add_app_launcher_args(parser)
raw_argv = sys.argv.copy()
args_cli, hydra_args = parser.parse_known_args()
if args_cli.actor_reference_checkpoint and args_cli.actor_reference_coef <= 0.0:
    parser.error("--actor_reference_coef must be positive when using --actor_reference_checkpoint")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.launch_metadata import build_launch_metadata, write_launch_yaml  # noqa: E402
from badmintonlab_game.be2e.pipeline import interrupt_on_termination  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv  # noqa: E402
from badmintonlab_game.be2e_v2.multi_critic_ppo import install_v2_ppo_classes  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import per_leg_std_bounds  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_v2_ppo_classes()


class V2OnPolicyRunner(ConsoleOnPolicyRunner):
    """Reduces union of all keys across ``ep_infos`` so late-step RewMean/RewStd/Task logs never drop."""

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


def _load_actor_weights_only(actor: torch.nn.Module, model_sd: dict[str, torch.Tensor]) -> None:
    actor_sd = {k[len("actor.") :]: v for k, v in model_sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError("Checkpoint has no 'actor.*' weights")
    actor.load_state_dict(actor_sd, strict=True)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.num_envs >= 32768:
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
        f"[v2-2A] task={args_cli.task} envs={env_cfg.scene.num_envs} "
        f"dt={env_cfg.sim.dt}x{env_cfg.decimation} delay={env_cfg.delay_s} log_dir={log_dir}",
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
            },
        )
        if args_cli.swanlab:
            agent_cfg.logger = "swanlab"

        runner = V2OnPolicyRunner(vec_env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)

        std_profile = args_cli.std_profile or (
            "polish" if (args_cli.init_checkpoint or args_cli.task == "T1-Be2eV2-Stage2A-v0") else "default"
        )
        init_s, min_s, max_s = per_leg_std_bounds(std_profile)
        ckpt_path = args_cli.init_checkpoint
        if not agent_cfg.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)

        if agent_cfg.resume:
            ckpt_path = args_cli.checkpoint or get_checkpoint_path(
                log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
            )
            print(f"[v2-2A] Resuming full training state from: {ckpt_path}", flush=True)
            runner.load(ckpt_path)
            if args_cli.std_profile is not None:
                runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        elif args_cli.init_checkpoint:
            payload = torch.load(args_cli.init_checkpoint, map_location="cpu", weights_only=False)
            _load_actor_weights_only(runner.alg.policy.actor, payload["model_state_dict"])
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
            runner.current_learning_iteration = 0
            print(f"[v2-2A] Loaded Actor weights from {args_cli.init_checkpoint} with std_profile={std_profile}", flush=True)

        reference_path = args_cli.actor_reference_checkpoint
        reference_digest = None
        if reference_path:
            reference = deepcopy(runner.alg.policy.actor)
            with open(reference_path, "rb") as checkpoint:
                reference_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
                checkpoint.seek(0)
                reference_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            _load_actor_weights_only(reference, reference_state["model_state_dict"])
            runner.alg.set_actor_reference(reference, args_cli.actor_reference_coef)
            print(f"[v2-2A] Using frozen actor from: {reference_path}", flush=True)

        orig_save = runner.save

        def save_and_prune(path: str, infos=None):
            orig_save(path, infos=infos)
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_and_prune
        os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        source_digest = None
        if ckpt_path:
            with open(ckpt_path, "rb") as checkpoint:
                source_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        write_launch_yaml(
            log_dir,
            build_launch_metadata(
                resolved_args={**vars(args_cli), "std_profile": std_profile},
                raw_argv=raw_argv,
                hydra_args=hydra_args,
                seed=agent_cfg.seed,
                source_checkpoints={"stage2a": ckpt_path, "actor_reference": reference_path},
                source_eval_report=args_cli.source_eval_report,
                extra={
                    "stage2a_source_sha256": source_digest,
                    "actor_reference_sha256": reference_digest,
                    "torch_version": str(torch.__version__),
                },
            ),
        )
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
