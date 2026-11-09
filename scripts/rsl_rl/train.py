# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train one PPO policy controlling both players on each badminton court."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args
from performance import add_performance_args, configure_actuators, configure_launcher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game", help="Registered badminton task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of two-player courts.")
parser.add_argument("--seed", type=int, default=None, help="Random seed (-1 samples a seed).")
parser.add_argument("--cpu_threads", type=int, default=None, help="限制 PyTorch CPU 线程数；不指定时沿用环境默认值。")
parser.add_argument("--log_root", type=Path, default=None, help="显式训练输出根；续接队列必须指向工作区runs，避免worktree兼容链接歧义。")
parser.add_argument("--max_iterations", type=int, default=None, help="Number of PPO iterations.")
parser.add_argument("--distributed", action="store_true", help="Train using multiple GPUs.")
parser.add_argument("--video", action="store_true", help="Record training videos.")
parser.add_argument("--video_length", type=int, default=200, help="Video length in control steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Control steps between videos.")
parser.add_argument("--transfer_policy", default=None, help="189维步法策略迁移至202维指令策略，价值网络与优化器重新初始化。")
parser.add_argument("--freeze_actor_normalizer", action="store_true", help="固定策略输入归一化，避免迁移后旧特征统计漂移。")
parser.add_argument("--ground_completion_file", default=None, help="地面诊断结束hook的JSON路径，供后台队列接续。")
parser.add_argument("--ground_operation_id", default=None, help="队列预注册的唯一操作ID；写入进度和完成hook以防陈旧证据。")
parser.add_argument("--ground_revise_hold", action="store_true", help="显式迁移旧S0 Critic字段语义；必须价值预热。")
parser.add_argument("--ground_reset_action_std", type=float, help="load之后显式重设探索标准差并记录；不改变均值动作。")
parser.add_argument(
    "--critic_warmup",
    type=int,
    default=0,
    help="续训换了奖励时，前这么多轮冻结策略网络（含探索噪声）、只训练价值网络，学习率不自适应；算在 max_iterations 里。",
)
cli_args.add_rsl_rl_args(parser)
add_performance_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
performance_settings = configure_launcher(args_cli)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import prepare_agent_cfg

torch.backends.cuda.matmul.allow_tf32 = True


def set_init_noise_by_joint(runner, env) -> None:
    """按 env.cfg.init_noise_std_by_joint 逐关节设置初始探索噪声：((关节名正则, 标准差), ...)，取第一个匹配。

    只影响从头训练；续训时 runner.load 会用存档里学到的噪声覆盖这里的值。
    """
    rules = getattr(env.cfg, "init_noise_std_by_joint", None)
    if not rules:
        return
    import re

    term = env.action_manager.get_term("player_0")
    names = list(term._joint_names)
    std = []
    for name in names:
        for pattern, value in rules:
            if re.fullmatch(pattern, name):
                std.append(float(value))
                break
        else:
            raise ValueError(f"关节 {name} 没有匹配的初始噪声规则")
    policy = runner.alg.policy
    std_t = torch.tensor(std, device=next(policy.parameters()).device)
    with torch.no_grad():
        if getattr(policy, "noise_std_type", "scalar") == "log":
            policy.log_std.copy_(torch.log(std_t))
        else:
            policy.std.copy_(std_t)
    print("[INFO] 初始探索噪声：" + "，".join(f"{n} {v:.2f}" for n, v in zip(names, std)))


torch.backends.cudnn.allow_tf32 = True


def learn_with_critic_warmup(runner, warmup: int, total: int) -> None:
    """先冻结策略网络（除价值网络以外的参数，含探索噪声）训练 warmup 轮，只更新价值网络，再全部放开训练剩下的轮数。

    冻结期间策略不变，KL 恒为 0，自适应学习率会一路升到上限，所以这段时间改成固定学习率（沿用存档里的值）。
    """
    policy = runner.alg.policy
    frozen = [(name, p) for name, p in policy.named_parameters() if not name.startswith("critic")]
    for _, p in frozen:
        p.requires_grad_(False)
    schedule = runner.alg.schedule
    runner.alg.schedule = "fixed"
    # 预热的真实优化器学习率必须和日志一致，不能偷偷沿用存档的自适应LR。
    runner.alg.learning_rate = .0003
    for group in runner.alg.optimizer.param_groups:
        group["lr"] = runner.alg.learning_rate
    print(f"[INFO] 价值网络预热 {warmup} 轮：冻结 {len(frozen)} 组参数（{', '.join(n for n, _ in frozen[:4])} …）")
    runner.learn(num_learning_iterations=warmup, init_at_random_ep_len=not hasattr(runner.env.unwrapped, "strike_target"))
    for _, p in frozen:
        p.requires_grad_(True)
    runner.alg.schedule = schedule
    print(f"[INFO] 预热结束，全部参数一起训练 {total - warmup} 轮")
    if total > warmup:
        # learn() 结束时轮号停在最后一轮，接着从下一轮编号，免得日志里同一轮出现两次
        runner.current_learning_iteration += 1
        runner.learn(num_learning_iterations=total - warmup, init_at_random_ep_len=False)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Collect both players' experience and update their shared policy."""
    if args_cli.cpu_threads is not None:
        if args_cli.cpu_threads < 1:
            raise ValueError("--cpu_threads 必须为正整数")
        torch.set_num_threads(args_cli.cpu_threads)
    agent_cfg = prepare_agent_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    if args_cli.distributed:
        if "cpu" in env_cfg.sim.device:
            raise ValueError("Distributed training requires a CUDA device.")
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = env_cfg.sim.device
        agent_cfg.seed += app_launcher.local_rank
    env_cfg.seed = agent_cfg.seed
    performance_settings['actuators'] = configure_actuators(env_cfg, args_cli.actuator_backend)
    print(f'[INFO] 底层性能设置：{performance_settings}')
    ground_guard = None
    if args_cli.task in ("BadmintonLab-Ground-Command-v2", "BadmintonLab-Ground-Persistent-v3", "BadmintonLab-Pipeline-v4", "BadmintonLab-Pipeline-v4-S0c-Recovery", "BadmintonLab-Pipeline-v4-StrictHold"):
        import carb.settings
        from ground_command_run import EngineLogGuard

        ground_guard = EngineLogGuard(carb.settings.get_settings().get("/log/file"))

    log_root = os.path.abspath(os.path.join(str(args_cli.log_root or os.path.join("logs", "rsl_rl")), agent_cfg.experiment_name))
    resume_path = None
    if agent_cfg.resume:
        resume_path = (
            retrieve_file_path(args_cli.checkpoint)
            if args_cli.checkpoint
            else get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
        )
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_name += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    print(f"[INFO] Logging experiment in: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    try:
        if ground_guard is not None:
            ground_guard.check()
            env.unwrapped.ground_engine_guard = ground_guard
        if args_cli.video:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=os.path.join(log_dir, "videos", "train"),
                step_trigger=lambda step: step % args_cli.video_interval == 0,
                video_length=args_cli.video_length,
                disable_logger=True,
            )
        if hasattr(env.unwrapped, "single_agent_action_dim"):
            # 双机自对弈：两侧机器人作为同一个策略的两份样本
            env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            print(f"[INFO] Self-play: {env.court_count} courts, {env.num_envs} player samples per step.")
        else:
            # 单机任务（步法训练等）：Isaac Lab 标准包装器，观测组 policy / critic 原样交给 RSL-RL
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            print(f"[INFO] Single-robot task: {env.num_envs} courts.")
        runner_class = OnPolicyRunner
        if getattr(agent_cfg.algorithm, "class_name", "PPO") == "AMPPPO":
            # AMP：带判别器存档的 runner；导入它时会把 AMPPPO 注册给 RSL-RL
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.amp.runner import AMPOnPolicyRunner

            runner_class = AMPOnPolicyRunner
        elif getattr(agent_cfg.algorithm, "class_name", "PPO") == "LCPPPO":
            # LCP 对照线：导入时把 LCPPPO 注册给 RSL-RL
            import badmintonlab_game.tasks.manager_based.badmintonlab_game.lcp_ppo  # noqa: F401
        elif getattr(agent_cfg.algorithm, "class_name", "PPO") == "GroundPPO":
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import register_runner_classes

            register_runner_classes()
        runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        set_init_noise_by_joint(runner, env.unwrapped)
        if os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "..", ".git")):
            runner.add_git_repo_to_log(__file__)
        if resume_path:
            print(f"[INFO] Resuming from: {resume_path}")
            runner.load(resume_path)
            if args_cli.task in ("BadmintonLab-Pipeline-v4-S0c-Recovery", "BadmintonLab-Pipeline-v4-StrictHold"):
                rates = {float(group['lr']) for group in runner.alg.optimizer.param_groups}
                if len(rates) != 1:
                    raise RuntimeError('S0c父优化器学习率不唯一，拒绝静默选择')
                restored_rate = rates.pop()
                configured_rate = runner.alg.learning_rate
                runner.alg.learning_rate = restored_rate
                env.unwrapped.learning_rate_restore = dict(configured=configured_rate,
                    optimizer=restored_rate, algorithm=runner.alg.learning_rate)
                if ground_guard is None:
                    raise RuntimeError('S0c缺少真实引擎日志guard')
            if hasattr(env.unwrapped, "control_steps_executed"):
                runner.current_learning_iteration += 1
        if args_cli.transfer_policy:
            if resume_path:
                raise ValueError("--resume 与 --transfer_policy 不能同时使用")
            import json
            from strike_transfer import transfer_policy

            report = transfer_policy(runner.alg.policy, args_cli.transfer_policy)
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "transfer.json"), "w") as output:
                json.dump(report, output, ensure_ascii=False, indent=2)
            print(f"[INFO] 指令策略迁移：{report}")
        if hasattr(env.unwrapped, "control_steps_executed"):
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import prepare_hold_revision
            from ground_command_run import atomic_json

            source_version = None
            if resume_path:
                saved = torch.load(resume_path, map_location="cpu", weights_only=False)
                source_version = (saved.get("infos") or {}).get("ground_progress", {}).get("critic_interface_version", "legacy_zero_history")
            if args_cli.ground_revise_hold and (not resume_path or args_cli.critic_warmup < 25):
                raise ValueError("旧S0语义迁移要求明确resume及至少25轮价值预热")
            report = prepare_hold_revision(runner.alg, env_cfg, source_version,
                                           args_cli.ground_revise_hold, args_cli.ground_reset_action_std)
            env.unwrapped.hold_revision_report = report
            atomic_json(os.path.join(log_dir, "hold_revision.json"), report)
            print(f"[INFO] S0学习修订：{report}", flush=True)
        if args_cli.freeze_actor_normalizer:
            runner.alg.policy.actor_obs_normalizer.until = 0
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        ground_progress = None
        if hasattr(env.unwrapped, "control_steps_executed"):
            from ground_command_run import attach_progress

            ground_progress = attach_progress(runner, env.unwrapped, log_dir, resume_path, args_cli.ground_completion_file,
                                              args_cli.ground_operation_id)
        warmup = min(max(int(args_cli.critic_warmup), 0), agent_cfg.max_iterations)
        if warmup > 0:
            learn_with_critic_warmup(runner, warmup, agent_cfg.max_iterations)
        else:
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=not hasattr(env.unwrapped, "strike_target"))
        if ground_progress is not None:
            ground_guard.check()
            ground_progress("completed")
    except BaseException as error:
        if "ground_progress" in locals() and ground_progress is not None:
            ground_progress("failed", repr(error))
        raise
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        if args_cli.ground_completion_file:
            import json
            from ground_command_run import atomic_json

            failure = {"state": "failed", "error": repr(error), "formal_training_ready": False,
                       "operation_id": args_cli.ground_operation_id}
            hook = Path(args_cli.ground_completion_file)
            if hook.is_file():
                try:
                    previous = json.loads(hook.read_text())
                    if previous.get("operation_id") == args_cli.ground_operation_id:
                        failure = dict(previous, **failure)
                except (OSError, ValueError):
                    pass
            atomic_json(hook, failure)
        raise
    finally:
        simulation_app.close()
