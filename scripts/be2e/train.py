"""Train clean-sheet T1 be2e policies (plan_ac.md).

python scripts/be2e/train.py --task T1-Be2e-Loco-v0 --headless --run_name be2e_s1
"""

import argparse
import glob
import math
import os
import re
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
import cli_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2e-Loco-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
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
    "--boost_arm_std",
    type=float,
    default=0.0,
    help="If > 0 on --init_checkpoint, raise Right_Shoulder/Right_Elbow/Waist exploration std to at least this value.",
)
parser.add_argument(
    "--boost_leg_std",
    type=float,
    default=0.0,
    help="If > 0 on --init_checkpoint, raise Hip/Knee/Waist exploration std to at least this value (keeps ankles crisp).",
)
parser.add_argument(
    "--clamp_head_std",
    type=float,
    default=0.0,
    help="If > 0 on --init_checkpoint, cap AAHead_yaw/Head_pitch exploration std at this value for smooth gimbal lock.",
)
parser.add_argument(
    "--reset_finetune_std",
    action="store_true",
    help="On --init_checkpoint, reset per-joint std to crisp athletic fine-tune profile (hip/knee/waist 0.22, ankle 0.14, arm 0.15, head 0.04).",
)
parser.add_argument(
    "--precision_std_bounds",
    action="store_true",
    help="Enforce tight precision max_std bounds (legs<=0.38, arms/ankles<=0.28, head<=0.10) and crisp init std (~0.15) on --init_checkpoint.",
)
parser.add_argument(
    "--pool_path",
    default=None,
    help="Optional Stage 2C StratifiedBallPool .pt path override (sets env_cfg.hit.pool_path).",
)
parser.add_argument("--keep_checkpoints", type=int, default=4, help="Keep only the newest N model_*.pt checkpoints.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.obs_layout import ACTOR_SLICES, STAGE2_NEW_ACTOR_FIELDS  # noqa: E402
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
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    print(f"[INFO] task={args_cli.task} envs={env_cfg.scene.num_envs} dt={env_cfg.sim.dt}x{env_cfg.decimation}")
    print(f"[INFO] Logging experiment in: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = Be2eVecEnv(env)
        runner = ConsoleOnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        runner.add_git_repo_to_log(__file__)

        # Apply per-joint-group physical std bounds from actual robot joint order
        init_s, min_s, max_s = per_joint_std_bounds(vec_env.unwrapped.joint_names)
        if args_cli.precision_std_bounds:
            max_s = []
            for jname in vec_env.unwrapped.joint_names:
                if "Head" in jname:
                    max_s.append(0.10)
                elif "Shoulder" in jname or "Elbow" in jname:
                    max_s.append(0.28)
                elif "_Ankle_" in jname:
                    max_s.append(0.32)
                else:
                    max_s.append(0.45)
            print(f"[INFO] Applied precision max_std bounds (mean cap={sum(max_s) / len(max_s):.3f})")
        runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=not agent_cfg.resume)

        if agent_cfg.resume:
            path = args_cli.checkpoint or get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[INFO] Resuming (weights + SplitOptimizer) from: {path}")
            runner.load(path)
        elif args_cli.init_checkpoint:
            print(f"[INFO] Stage continuation (Actor weights only, fresh Critic) from: {args_cli.init_checkpoint}")
            sd = torch.load(args_cli.init_checkpoint, map_location=agent_cfg.device, weights_only=False)[
                "model_state_dict"
            ]
            actor_sd = {k: v for k, v in sd.items() if k.startswith("actor.") or k == "log_std"}
            runner.alg.policy.load_state_dict(actor_sd, strict=False)
            if args_cli.zero_stage2_obs_weights:
                with torch.no_grad():
                    w0 = runner.alg.policy.actor[0].weight
                    zeroed = 0
                    for fname in STAGE2_NEW_ACTOR_FIELDS:
                        sl = ACTOR_SLICES[fname]
                        w0[:, sl].zero_()
                        zeroed += sl.stop - sl.start
                print(f"[INFO] Zero-initialized {zeroed} newly activated Stage 2 Actor input columns.")
            if args_cli.precision_std_bounds:
                with torch.no_grad():
                    for idx, jname in enumerate(vec_env.unwrapped.joint_names):
                        if "Head" in jname:
                            tgt_s = 0.06
                        elif "Shoulder" in jname or "Elbow" in jname:
                            tgt_s = 0.15
                        elif "_Ankle_" in jname:
                            tgt_s = 0.20
                        else:
                            tgt_s = 0.28
                        runner.alg.policy.log_std[idx] = math.log(tgt_s)
                print(
                    f"[INFO] Reset crisp precision fine-tune std (mean={runner.alg.policy.log_std.exp().mean().item():.3f})"
                )
            elif args_cli.reset_finetune_std:
                with torch.no_grad():
                    summary = []
                    for idx, jname in enumerate(vec_env.unwrapped.joint_names):
                        if "Head" in jname:
                            tgt_s = 0.10  # 2.5x calmer than 0.25 without 1/(2*sigma^2) KL explosion on Adam warmup!
                        elif "_Ankle_" in jname:
                            tgt_s = 0.20  # room to explore unlocked PD torque overshoot past +0.29 rad!
                        elif "Shoulder" in jname or "Elbow" in jname:
                            tgt_s = 0.15
                        else:
                            tgt_s = 0.28  # athletic hip/knee/waist stride & knee-extension push-off exploration
                        runner.alg.policy.log_std[idx] = math.log(tgt_s)
                        summary.append(f"{jname}={tgt_s:.2f}")
                print(f"[INFO] Reset crisp athletic fine-tune std (mean={runner.alg.policy.log_std.exp().mean().item():.3f})")
            if args_cli.boost_arm_std > 0.0:
                target_log_s = math.log(args_cli.boost_arm_std)
                boosted = []
                with torch.no_grad():
                    for idx, jname in enumerate(vec_env.unwrapped.joint_names):
                        if jname.startswith("Right_Shoulder_") or jname.startswith("Right_Elbow_") or jname == "Waist":
                            old_s = float(runner.alg.policy.log_std[idx].exp().item())
                            if runner.alg.policy.log_std[idx].item() < target_log_s:
                                runner.alg.policy.log_std[idx] = target_log_s
                                boosted.append(f"{jname}:{old_s:.2f}->{args_cli.boost_arm_std:.2f}")
                print(f"[INFO] Boosted right-arm/waist exploration std: {', '.join(boosted) or 'none'}")
            if args_cli.boost_leg_std > 0.0:
                target_log_s = math.log(args_cli.boost_leg_std)
                boosted = []
                with torch.no_grad():
                    for idx, jname in enumerate(vec_env.unwrapped.joint_names):
                        if any(k in jname for k in ("_Hip_", "_Knee_")) or jname == "Waist":
                            old_s = float(runner.alg.policy.log_std[idx].exp().item())
                            if runner.alg.policy.log_std[idx].item() < target_log_s:
                                runner.alg.policy.log_std[idx] = target_log_s
                                boosted.append(f"{jname}:{old_s:.2f}->{args_cli.boost_leg_std:.2f}")
                print(f"[INFO] Boosted hip/knee/waist exploration std: {', '.join(boosted) or 'none'}")
            if args_cli.clamp_head_std > 0.0:
                cap_log_s = math.log(args_cli.clamp_head_std)
                capped = []
                with torch.no_grad():
                    for idx, jname in enumerate(vec_env.unwrapped.joint_names):
                        if "Head" in jname:
                            old_s = float(runner.alg.policy.log_std[idx].exp().item())
                            if runner.alg.policy.log_std[idx].item() > cap_log_s:
                                runner.alg.policy.log_std[idx] = cap_log_s
                                capped.append(f"{jname}:{old_s:.2f}->{args_cli.clamp_head_std:.2f}")
                print(f"[INFO] Capped head exploration std: {', '.join(capped) or 'none'}")
            runner.alg.policy.clamp_log_std_()
            runner.current_learning_iteration = 0

        # Hook checkpoint pruning into runner.save to protect persistent disk quota
        orig_save = runner.save

        def save_and_prune(path, infos=None):
            orig_save(path, infos=infos)
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_and_prune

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
        os._exit(1)
    simulation_app.close()
