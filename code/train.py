"""训练和续训入口。

    python code/train.py --headless --run_name test --num_envs 4 --max_iterations 2
    python code/train.py --headless --run_name next --resume --checkpoint /abs/model_N.pt [--reset_optimizer --learning_rate 3e-4]
    python code/train.py --headless --run_name new_stage --resume --checkpoint /abs/model_N.pt --reset_training_state

argparse 不认识的参数作为 Hydra 覆盖项交给配置，例如 env.lesson=5 env.contact_warmup=true agent.num_steps_per_env=24。
"""

import argparse
import math
import os
import sys
import traceback
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="BadmintonLab-Pipeline-v4")
parser.add_argument("--run_name", default="", help="训练目录名后缀：<log_root>/<实验名>/<时间>_<run_name>")
parser.add_argument("--log_root", default="logs/rsl_rl", help="训练目录的根目录（仓库里 logs/rsl_rl 链接到工作区 runs/）")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None, help="本次新增的 PPO 更新次数")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--resume", action="store_true", help="从 --checkpoint 加载策略、价值网络和 Adam 状态")
parser.add_argument("--checkpoint", default=None, help="续训用的 model_N.pt")
parser.add_argument("--reset_optimizer", action="store_true", help="续训时只加载网络权重，Adam 从头开始（换课程或奖励时用）")
parser.add_argument("--reset_curriculum", action="store_true", help="更换课程集合或权重时，重新初始化选课状态")
parser.add_argument(
    "--reset_training_state",
    action="store_true",
    help="显式开启新训练阶段：重置 warmup 进度、BC 日程和 BC Adam；PPO Adam 是否重置仍由 --reset_optimizer 决定",
)
parser.add_argument(
    "--reset_action_std",
    type=float,
    default=None,
    help="续训加载后把所有关节的探索标准差重置为该值；用于从保持课切换到新技能",
)
parser.add_argument("--learning_rate", type=float, default=None, help="改用这个学习率（续训时覆盖存档里的值）")
parser.add_argument("--cpu_threads", type=int, default=None, help="PyTorch CPU 线程数")
parser.add_argument("--sim_threads", type=int, default=16, help="Kit/TBB 工作线程数")
parser.add_argument("--physics_threads", type=int, default=4, help="PhysX CPU 工作线程数")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.resume != bool(args.checkpoint):
    parser.error("续训必须同时给出 --resume 和 --checkpoint")
if (args.reset_optimizer or args.reset_curriculum or args.reset_training_state) and not args.resume:
    parser.error("--reset_optimizer/--reset_curriculum/--reset_training_state 需要 --resume")
if args.reset_action_std is not None and (not args.resume or args.reset_action_std <= 0):
    parser.error("--reset_action_std 必须与 --resume 一起使用，且数值大于 0")
if args.max_iterations is not None and args.max_iterations < 1:
    parser.error("--max_iterations 必须为正数")
if args.learning_rate is not None and (not 1e-5 <= args.learning_rate <= 1e-3):
    parser.error("--learning_rate 必须在 [1e-5, 1e-3] 内")
sys.argv = [sys.argv[0]] + hydra_args
args.kit_args = " ".join(
    (
        args.kit_args,
        f"--/plugins/carb.tasking.plugin/threadCount={args.sim_threads}",
        f"--/plugins/omni.tbb.globalcontrol/maxThreadCount={args.sim_threads}",
        f"--/persistent/physics/numThreads={args.physics_threads}",
    )
).strip()
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch
import rsl_rl.runners.on_policy_runner
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.checkpoint import install_saved_config
from badmintonlab_game.motion_prior import MotionPriorPPO
from badmintonlab_game.policy import PipelinePPO, PipelineRunner

# rsl-rl 用 eval(class_name) 在 on_policy_runner 模块里找算法类
rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO
rsl_rl.runners.on_policy_runner.MotionPriorPPO = MotionPriorPPO
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.seed is not None:
        agent_cfg.seed = args.seed
    if args.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args.learning_rate
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device
    agent_cfg.run_name = args.run_name
    env_cfg.seed = agent_cfg.seed
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.abspath(os.path.join(args.log_root, agent_cfg.experiment_name, run_dir))
    env_cfg.log_dir = log_dir
    print(f"[INFO] 训练目录：{log_dir}")

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    # PipelineRunner 把选课器接到 PPO 更新上，并保存选课、warmup/BC 进度、学习率和随机流
    runner = PipelineRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args.resume:
        print(f"[INFO] 续训：{args.checkpoint}")
        configured_rate = runner.alg.learning_rate
        runner.load(
            args.checkpoint,
            load_optimizer=not args.reset_optimizer,
            reset_curriculum=args.reset_curriculum,
            restore_rng=args.seed is None,
            reset_training_state=args.reset_training_state,
        )
        # runner 构造时环境已 reset；恢复选课概率后重新为初始 episode 抽课。
        env.reset()
        if args.reset_action_std is not None:
            with torch.no_grad():
                runner.alg.policy.log_std.fill_(math.log(args.reset_action_std))
        if args.learning_rate is not None:
            runner.alg.learning_rate = args.learning_rate
        elif args.reset_optimizer:
            runner.alg.learning_rate = configured_rate
        else:
            runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
            if runner.alg.learning_rate <= 2e-5:
                print(
                    f"[WARN] 存档学习率 {runner.alg.learning_rate:.3g} 已贴近自适应调度下限 1e-5，策略几乎不会更新；"
                    "需要继续学习时显式给 --learning_rate；标准差小（约 0.1）的策略建议沿用 Adam、给 1e-4，并加 agent.algorithm.critic_warmup_iterations=50（3e-4 加 --reset_optimizer 会在几次更新内把策略带坏）"
                )
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = runner.alg.learning_rate
        runner.current_learning_iteration += 1
        print(f"[INFO] Adam {'重置' if args.reset_optimizer else '沿用存档'}，学习率 {runner.alg.learning_rate:.6g}")
    elif args.learning_rate is not None:
        runner.alg.learning_rate = args.learning_rate
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = runner.alg.learning_rate
    runner.alg.clamp_action_std()
    if args.reset_action_std is not None:
        actual_std = float(runner.alg.policy.log_std.exp()[0])
        agent_cfg.policy.init_noise_std = actual_std
        print(f"[INFO] 探索标准差已统一重置为 {actual_std:.6g}（请求值 {args.reset_action_std:.6g}）")
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # episode 由命令时间线截断，不随机化初始 episode 长度
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    try:
        if args.resume:
            # 续训默认继承存档目录里的 env/agent 配置；本次命令行的显式覆盖仍然优先
            install_saved_config(args.task, args.checkpoint)
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.app.post_quit(1)
        raise
    finally:
        simulation_app.close()
