"""固定 S1b 确定性诊断：移动速度、严格到位、截止稳定、摔倒及方向/距离分组。

单模型模式会清空两个教师；只有显式 --hybrid_teacher 才用教师标签替换学生动作。
"""

import argparse
import math
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Pipeline-v4")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=750)
parser.add_argument("--seed", type=int, default=None, help="默认沿用 checkpoint 的 seed；跨模型对照时显式指定同一 seed")
parser.add_argument("--stochastic", action="store_true")
parser.add_argument("--std_scale", type=float, default=1.0, help="仅在本评测进程内缩放实际探索 std，不回写 checkpoint")
parser.add_argument("--hybrid_teacher", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.std_scale <= 0:
    parser.error("--std_scale 必须大于 0")
if args.std_scale != 1.0 and not args.stochastic:
    parser.error("--std_scale 只用于 --stochastic 采样诊断")
# 固定验收课程放在用户覆盖之后，防止误把其他课程当成 S1b 成绩。
fixed_overrides = ["env.adaptive_curriculum=false", "env.lesson=3"]
if not args.hybrid_teacher:
    fixed_overrides += [
        "env.footwork_teacher=",
        "env.stability_teacher=",
        "agent.algorithm.teacher_learning_rate=0.0",
    ]
sys.argv = [sys.argv[0], *hydra_args, *fixed_overrides]
simulation_app = AppLauncher(args).app

import gymnasium as gym
import rsl_rl.runners.on_policy_runner
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
import isaaclab.utils.math as math_utils
from badmintonlab_game.checkpoint import install_saved_config
from badmintonlab_game.metrics import s1b_acceptance
from badmintonlab_game.observations import foot_support
from badmintonlab_game.policy import PipelinePPO

rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    if args.seed is not None:
        env_cfg.seed = agent_cfg.seed = args.seed
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy
    if args.std_scale != 1.0:
        with torch.no_grad():
            actor.log_std.add_(math.log(args.std_scale))
    base = env.unwrapped
    action_term = base.action_manager.get_term("player_0")
    action_scale = action_term._scale
    if isinstance(action_scale, torch.Tensor):
        action_scale = action_scale[0]
    physical_std = actor.log_std.exp().detach() * action_scale
    print(
        f"[噪声] std_scale={args.std_scale}；动作 std 均值 {actor.log_std.exp().mean():.4f}，"
        f"物理目标角 std 均值 {physical_std.mean():.4f} rad"
    )
    for name, action_std, joint_std in zip(
        action_term._joint_names, actor.log_std.exp().detach().cpu(), physical_std.cpu(), strict=True
    ):
        print(f"  {name}: action_std={action_std:.4f}，目标角_std={joint_std:.4f} rad")
    n = base.num_envs
    dev = base.device
    uid = torch.full((n,), -1, device=dev, dtype=torch.long)
    d0 = torch.zeros(n, device=dev)
    dmin = torch.zeros(n, device=dev)
    dend = torch.full((n,), float("nan"), device=dev)
    budget = torch.zeros(n, device=dev)
    air_steps = torch.zeros(n, device=dev)
    landings = torch.zeros(n, device=dev)
    speed_sum = torch.zeros(n, device=dev)
    moving_steps = torch.zeros(n, device=dev)
    prev_air = torch.zeros((n, 2), device=dev)
    ready = torch.zeros(n, device=dev)
    bearing = torch.zeros(n, device=dev)
    fell = torch.zeros(n, device=dev)
    stable_end = torch.full((n,), float("nan"), device=dev)
    travel_speed_sum = torch.zeros(n, device=dev)
    travel_steps = torch.zeros(n, device=dev)
    ready_elapsed = torch.full((n,), float("nan"), device=dev)
    rows = []

    def flush(ids):
        for i in ids.tolist():
            if uid[i] >= 0 and moving_steps[i] > 0:
                rows.append((
                    d0[i].item(), dmin[i].item(), dend[i].item(), budget[i].item(),
                    air_steps[i].item() / moving_steps[i].item(), landings[i].item(),
                    speed_sum[i].item() / moving_steps[i].item(), ready[i].item(), fell[i].item(),
                    stable_end[i].item(), bearing[i].item(),
                    (travel_speed_sum[i] / travel_steps[i].clamp_min(1)).item(), ready_elapsed[i].item(),
                ))

    print(f"[诊断] checkpoint={args.checkpoint}，seed={agent_cfg.seed}，固定 S1b")
    obs = env.get_observations()
    for _ in range(args.steps):
        with torch.inference_mode():
            action = actor.act(obs) if args.stochastic else actor.act_inference(obs)
            if args.hybrid_teacher:
                if base.teacher is None:
                    raise ValueError("混合控制诊断需要 env.footwork_teacher")
                action = torch.where(base.teacher.mask[:, None], base.teacher.action, action)
            obs, _, dones, extras = env.step(action)
        died = dones.bool() & ~extras["time_outs"].bool()
        fell = torch.where(died & (uid >= 0), 1.0, fell)
        root = base.robot.data.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        dist = (root - base.stand_target).norm(dim=-1)
        active = (base.planned_commands > 0) & (base.issued_commands > 0)
        new = active & (base.command_uid != uid)
        flush(new.nonzero().flatten())
        uid[new] = base.command_uid[new]
        d0[new] = base.initial_distance[new]
        dmin[new] = dist[new]
        dend[new] = float("nan")
        budget[new] = base.command_budget[new]
        air_steps[new] = 0
        landings[new] = 0
        speed_sum[new] = 0
        moving_steps[new] = 0
        ready[new] = 0
        rel = base.stand_target - root
        fwd = math_utils.quat_apply(
            base.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        )[:, :2]
        ang = torch.atan2(fwd[:, 0] * rel[:, 1] - fwd[:, 1] * rel[:, 0], (fwd * rel).sum(-1)).abs()
        bearing[new] = torch.rad2deg(ang[new])
        fell[new] = 0
        stable_end[new] = float("nan")
        travel_speed_sum[new] = 0
        travel_steps[new] = 0
        ready_elapsed[new] = float("nan")
        moving = active & ~base.command_scored & (base.clock <= base.deadline)
        support = foot_support(base)
        air = (~support).float()
        landed = (prev_air > 5) & support
        prev_air = torch.where(support, 0.0, prev_air + 1)
        dmin = torch.where(moving, torch.minimum(dmin, dist), dmin)
        at_deadline = active & torch.isnan(dend) & (base.clock >= base.deadline)
        dend = torch.where(at_deadline, dist, dend)
        stable_end = torch.where(at_deadline, (base.stable_time >= 0.3 - 1e-6).float(), stable_end)
        ready = torch.where(active & (base.command_uid == uid), torch.maximum(ready, base.ready_seen.float()), ready)
        air_steps += moving * air.sum(-1)
        landings += moving * landed.float().sum(-1)
        speed_sum += moving * base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        moving_steps += moving.float()
        traveling = moving & ~base.ready_seen
        travel_speed_sum += traveling * base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        travel_steps += traveling.float()
        just_ready = active & (base.command_uid == uid) & base.ready_seen & torch.isnan(ready_elapsed)
        ready_elapsed = torch.where(just_ready, base.clock - base.command_issue, ready_elapsed)
    flush(torch.arange(n, device=dev))
    if not rows:
        raise RuntimeError("诊断窗口内没有有效移动命令；不能据此计算验收指标")
    t = torch.tensor(rows)
    print(f"[诊断] 命令数 {len(t)}，{'随机' if args.stochastic else '确定性'}策略")
    names = ("起始距离", "最近距离", "截止时距离", "时限 s", "每步腾空脚数", "落脚次数(腾空>0.1s)", "平均水平速度", "到位", "命令期间摔倒", "截止时稳定")
    for k, name in enumerate(names):
        col = t[:, k]
        col = col[~torch.isnan(col)]
        q = torch.quantile(col, torch.tensor([0.1, 0.5, 0.9])) if len(col) else torch.zeros(3)
        print(f"  {name:20s} 均值 {col.mean():.3f}  10/50/90% {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}")
    elapsed = t[:, 12]
    travel_mask = torch.isnan(elapsed) | (elapsed > 0.05)
    travel_speed = torch.tensor(float("nan"))
    if travel_mask.any():
        col = t[travel_mask, 11]
        travel_speed = col.mean()
        q = torch.quantile(col, torch.tensor([0.1, 0.5, 0.9]))
        print(f"  停稳前移动速度         均值 {col.mean():.3f}  10/50/90% {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}")
    arrived = elapsed > 0.05
    if arrived.any():
        col = elapsed[arrived]
        q = torch.quantile(col, torch.tensor([0.1, 0.5, 0.9]))
        effective = t[arrived, 0] / col
        print(f"  首次停稳耗时           均值 {col.mean():.3f} s  10/50/90% {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}")
        print(f"  初始距离/停稳耗时      均值 {effective.mean():.3f} m/s  中位 {effective.median():.3f}")
    moved = t[:, 0] - t[:, 2]
    print(f"  截止时朝目标净挪动 均值 {torch.nanmean(moved):.3f} m；有落脚的命令占 {(t[:, 5] > 0).float().mean():.2%}")
    r = t[t[:, 7] > 0]
    if len(r):
        print(f"  到位的 {len(r)} 条：截止时距离均值 {torch.nanmean(r[:, 2]):.3f}，截止时稳定 {torch.nanmean(r[:, 9]):.2%}，之后摔倒 {r[:, 8].mean():.2%}")
    for lo, hi, name in ((0, 45, "前方"), (45, 135, "侧方"), (135, 181, "后方")):
        m = (t[:, 10] >= lo) & (t[:, 10] < hi)
        if m.any():
            x = t[m]
            tm = torch.isnan(x[:, 12]) | (x[:, 12] > 0.05)
            travel = x[tm, 11].mean() if tm.any() else torch.tensor(float("nan"))
            print(f"  目标在{name}：{int(m.sum())} 条，到位 {x[:, 7].mean():.2%}，摔倒 {x[:, 8].mean():.2%}，截止时稳定 {torch.nanmean(x[:, 9]):.2%}，停稳前速度 {travel:.3f}，净靠近 {torch.nanmean(x[:, 0] - x[:, 2]):.3f} m")
    for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 3.0)):
        m = (t[:, 0] >= lo) & (t[:, 0] < hi)
        if m.any():
            x = t[m]
            tm = torch.isnan(x[:, 12]) | (x[:, 12] > 0.05)
            travel = x[tm, 11].mean() if tm.any() else torch.tensor(float("nan"))
            print(f"  距离 {lo}–{hi} m：{int(m.sum())} 条，到位 {x[:, 7].mean():.2%}，摔倒 {x[:, 8].mean():.2%}，截止时稳定 {torch.nanmean(x[:, 9]):.2%}，停稳前速度 {travel:.3f}")
    stable_rate = torch.nanmean(t[:, 9])
    checks = s1b_acceptance(travel_speed, t[:, 7].mean(), stable_rate, t[:, 8].mean())
    print(
        f"[验收] 停稳前速度 {travel_speed:.3f}>=0.55；到位 {t[:, 7].mean():.2%}>=60%；"
        f"截止稳定 {stable_rate:.2%}>=60%；摔倒 {t[:, 8].mean():.2%}<=2%"
    )
    print(f"[验收] {'通过' if checks['passed'] else '未通过'}；分项目={checks}")
    env.close()


if __name__ == "__main__":
    try:
        install_saved_config(args.task, args.checkpoint)
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
