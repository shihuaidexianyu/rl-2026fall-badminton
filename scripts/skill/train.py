"""Train a T1 skill policy from scratch with PPO (TODO §3.3, Stage 1A).

Examples::

    python scripts/skill/train.py --task T1-Skill-Move-v0 --headless --run_name p1a1
    python scripts/skill/train.py --task T1-Skill-MoveStop-v0 --headless --run_name p1a2 \
        --init_checkpoint logs/rsl_rl/t1_skill/<run>/model_XXXX.pt
"""

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
import cli_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Skill-Move-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument(
    "--init_checkpoint",
    default=None,
    help="Continue the same network from a checkpoint of THIS pipeline (weights + normalisers, fresh optimiser).",
)
parser.add_argument("--debug_clock", action="store_true", help="5 ms x 4 physics; ball-free debugging only.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_ppo_classes()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    if args_cli.debug_clock:
        env_cfg.debug_clock = True
        env_cfg.__post_init__()
    env_cfg.seed = agent_cfg.seed

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    print(f"[INFO] task={args_cli.task} physics_dt={env_cfg.sim.dt} decimation={env_cfg.decimation}")
    print(f"[INFO] Logging experiment in: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = SkillVecEnv(env)
        runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)
        if agent_cfg.resume:
            path = args_cli.checkpoint or get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[INFO] Resuming (optimizer + iteration) from: {path}")
            runner.load(path)
        elif args_cli.init_checkpoint:
            print(f"[INFO] Same-network continuation from: {args_cli.init_checkpoint}")
            runner.load(args_cli.init_checkpoint, load_optimizer=False)
            runner.current_learning_iteration = 0
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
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
        os._exit(1)  # SimulationApp.close() can hang after an exception; never leave a zombie run
    simulation_app.close()
