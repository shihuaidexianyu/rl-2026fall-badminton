"""用 CEM 搜索固定官方开球的平滑挥拍动作；以现有策略的完整动作序列为基底。

    python code/swing_search.py --headless --checkpoint /abs/model_N.pt --num_envs 1024 \
      --generations 100 --output /abs/results/skill/swing_search

预测合法弹道只用于加速搜索；最终仍需完整回放和官方 play 验收。
"""

import argparse
import json
import os
import sys
import traceback

import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="BadmintonLab-Pipeline-v4")
parser.add_argument("--checkpoint", required=True, help="提供基础动作序列与继承配置的存档")
parser.add_argument("--init", default=None, help="可选 best.pt：从其 CEM 参数继续搜索")
parser.add_argument("--output", required=True, help="best.pt 与 history.json 的输出目录")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--generations", type=int, default=100)
parser.add_argument("--steps", type=int, default=100, help="每代真实仿真控制步数，默认 2 秒并覆盖击后恢复")
parser.add_argument("--swing_steps", type=int, default=40, help="只在前 0.8 秒施加残差，末尾 5 步平滑归零")
parser.add_argument("--knots", type=int, default=10, help="每个优化关节的线性插值控制点数")
parser.add_argument("--elite_count", type=int, default=64)
parser.add_argument("--initial_std", type=float, default=0.35)
parser.add_argument("--min_std", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--replay", default=None, help="跳过搜索，完整回放 best.pt 中的动作")
parser.add_argument("--replay_steps", type=int, default=150, help="回放总控制步；动作结束后交还 checkpoint 策略")
parser.add_argument("--replay_metrics", default=None, help="真实弹道回放 JSON；默认 <output>/replay.json")
parser.add_argument("--video", action="store_true", help="回放 best.pt 时录制近景视频")
parser.add_argument("--video_folder", default=None, help="录像目录；默认 <output>/video")
parser.add_argument("--follow", action="store_true", help="相机跟随 0 号环境机器人")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.video and not args.replay:
    parser.error("--video 只用于 --replay 动作回放")
args.enable_cameras = args.enable_cameras or args.video
if not args.replay and (args.num_envs < 2 * args.elite_count or args.elite_count < 1):
    parser.error("num_envs 必须至少为 elite_count 的两倍，且 elite_count 为正数")
if args.generations < 1 or args.steps < 30 or not 6 <= args.swing_steps <= args.steps or not 2 <= args.knots <= args.swing_steps:
    parser.error("generations 必须为正数，steps 至少 30，swing_steps 在 [6,steps] 内，knots 在 [2,swing_steps] 内")
if args.initial_std <= 0 or not 0 < args.min_std <= args.initial_std:
    parser.error("initial_std 必须为正数，min_std 必须在 (0, initial_std] 内")
if args.replay_steps < 1:
    parser.error("replay_steps 必须为正数")
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args).app

import gymnasium as gym
import rsl_rl.runners.on_policy_runner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.checkpoint import install_saved_config
from badmintonlab_game.lessons import ballistic_valid
from badmintonlab_game.policy import PipelinePPO

rsl_rl.runners.on_policy_runner.PipelinePPO = PipelinePPO

JOINTS = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Waist")


def interpolate_knots(knots, steps):
    """把 [N,K,D] 控制点线性插值成 [N,steps,D] 的平滑动作残差。"""
    return torch.nn.functional.interpolate(
        knots.transpose(1, 2), size=steps, mode="linear", align_corners=True
    ).transpose(1, 2)


def swing_residual(knots, steps, swing_steps):
    """只在挥拍窗口施加残差，末 5 步归零，之后完全交还基础动作。"""
    residual = interpolate_knots(knots, swing_steps)
    envelope = torch.ones(swing_steps, device=knots.device)
    envelope[-5:] = torch.linspace(1.0, 0.0, 6, device=knots.device)[1:]
    residual = residual * envelope[None, :, None]
    padding = torch.zeros(len(knots), steps - swing_steps, knots.shape[-1], device=knots.device)
    return torch.cat((residual, padding), dim=1)


def elite_update(samples, fitness, elite_count, min_std):
    """CEM 精英更新；返回新均值、新标准差和本代最优索引。"""
    indices = torch.topk(fitness, elite_count).indices
    elite = samples[indices]
    mean = elite.mean(dim=0)
    std = elite.std(dim=0, unbiased=False).clamp(min=min_std, max=1.5)
    return mean, std, indices[0]


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else 0.0


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
    if args.follow:
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot_0"
        env_cfg.viewer.eye = (1.8, -2.4, 0.5)
        env_cfg.viewer.lookat = (0.0, 0.0, -0.15)
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device
    if not env_cfg.official_serve or env_cfg.lesson != 11 or env_cfg.adaptive_curriculum:
        raise ValueError("挥拍搜索只用于 official_serve=true、lesson=11、非自适应固定开球")
    raw_env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        raw_env = gym.wrappers.RecordVideo(
            raw_env, video_folder=args.video_folder or os.path.join(args.output, "video"),
            step_trigger=lambda step: step == 0, video_length=args.replay_steps, disable_logger=True,
        )
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    base = env.unwrapped
    n, device = base.num_envs, base.device
    joint_ids = torch.tensor([base.robot.joint_names.index(name) for name in JOINTS], device=device)
    d = len(joint_ids)
    if base.action_manager.total_action_dim != base.robot.num_joints:
        raise ValueError("搜索器要求动作顺序与 robot.joint_names 一致")

    if args.replay:
        payload = torch.load(args.replay, map_location=device, weights_only=False)
        replay = payload["actions"].to(device=device, dtype=torch.float32)
        if replay.ndim != 2 or replay.shape[1] != base.robot.num_joints or not replay.isfinite().all():
            raise ValueError("回放动作必须是有限的 [T,23] 张量")
        obs = env.reset()
        contact = torch.zeros(n, dtype=torch.bool, device=device)
        legal = torch.zeros(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        fault = torch.zeros(n, dtype=torch.bool, device=device)
        incoming = torch.zeros(n, 3, device=device)
        delta_v = torch.zeros(n, 3, device=device)
        for step in range(args.replay_steps):
            if step < len(replay):
                action = replay[step].expand(n, -1)
            else:
                with torch.inference_mode():
                    action = policy(obs)
            obs, _, _, _ = env.step(action)
            contact |= base.hit_seen
            legal |= base.legal_return
            fell |= base.reset_terminated
            fault |= base.serve_fault | base.double_fault | base.net_fault | base.out_fault
            first = base.hit_event
            incoming[first] = base.incoming_at_hit[first]
            active = base.hit_seen & ~base.reset_buf
            delta_v[active] = base.measured_impulse[active] / base.cfg.shuttle_mass
        outgoing = incoming + delta_v
        result = {
            "replay": os.path.abspath(args.replay), "num_envs": n, "control_steps": args.replay_steps,
            "contact": int(contact.sum()), "actual_legal": int(legal.sum()),
            "falls": int(fell.sum()), "faults": int(fault.sum()),
            "outgoing_x_mean": masked_mean(outgoing[:, 0], contact),
            "outgoing_z_mean": masked_mean(outgoing[:, 2], contact),
        }
        source_env = payload.get("source_env")
        if source_env is not None and 0 <= source_env < n:
            # 搜索保留逐环境基础动作；广播回放之外，单列原环境的可对照结果。
            result["source_env"] = source_env
            result["source_env_metrics"] = {
                "contact": bool(contact[source_env]), "actual_legal": bool(legal[source_env]),
                "fall": bool(fell[source_env]), "fault": bool(fault[source_env]),
                "outgoing": outgoing[source_env].cpu().tolist(),
            }
        print("[真实回放] " + json.dumps(result, ensure_ascii=False), flush=True)
        destination = args.replay_metrics or os.path.join(args.output, "replay.json")
        os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
        with open(destination, "w") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
        env.close()
        return

    # 每个环境先保存自己的确定性基础动作，保留腿部平衡和其余关节行为。
    obs = env.get_observations()
    base_actions = []
    for _ in range(args.steps):
        with torch.inference_mode():
            action = policy(obs)
        base_actions.append(action)
        obs, _, _, _ = env.step(action)
    base_actions = torch.stack(base_actions, dim=1)  # [N,T,23]
    print(f"[搜索] 已记录 O 系列基础动作：{tuple(base_actions.shape)}；优化关节 {JOINTS}", flush=True)

    mean = torch.zeros(args.knots, d, device=device)
    if args.init:
        initial = torch.load(args.init, map_location=device, weights_only=False)
        mean = initial["params"].to(device=device, dtype=torch.float32)
        if mean.shape != (args.knots, d) or not mean.isfinite().all():
            raise ValueError("init 中的 params 形状必须是 [knots,5] 且数值有限")
        print(f"[搜索] 从已有参数继续：{args.init}", flush=True)
    std = torch.full_like(mean, args.initial_std)
    best_params = None
    best_fitness = -torch.inf
    history = []
    os.makedirs(args.output, exist_ok=True)

    for generation in range(args.generations):
        params = mean + std * torch.randn(n, args.knots, d, device=device)
        params[0] = mean
        if best_params is not None:
            params[1] = best_params
        params.clamp_(-2.0, 2.0)
        residual = swing_residual(params, args.steps, args.swing_steps)
        env.reset()

        contact = torch.zeros(n, dtype=torch.bool, device=device)
        actual_legal = torch.zeros(n, dtype=torch.bool, device=device)
        centered = torch.zeros(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        fault = torch.zeros(n, dtype=torch.bool, device=device)
        alignment = torch.zeros(n, device=device)
        time_error = torch.full((n,), 2.0, device=device)
        incoming = torch.zeros(n, 3, device=device)
        delta_v = torch.zeros(n, 3, device=device)
        for step in range(args.steps):
            action = base_actions[:, step].clone()
            action[:, joint_ids] += residual[:, step]
            _, _, _, _ = env.step(action)
            fell |= base.reset_terminated
            fault |= base.serve_fault | base.double_fault | base.net_fault | base.out_fault
            first = base.hit_event
            contact |= base.hit_seen
            actual_legal |= base.legal_return
            if first.any():
                centered[first] = base.hit_ball_local[first, 1:].norm(dim=-1) <= 0.05 + 1e-6
                face = torch.where(base.hit_ball_local[first, :1] >= 0, 1.0, -1.0)
                target = base.target_delta_v[first]
                target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                alignment[first] = ((base.hit_racket_normal[first] * face) * target).sum(dim=-1)
                time_error[first] = base.time_error[first]
                incoming[first] = base.incoming_at_hit[first]
            active = base.hit_seen & ~base.reset_buf
            delta_v[active] = base.measured_impulse[active] / base.cfg.shuttle_mass

        target = base.official_plan.delta_v.expand(n, -1)
        goal_norm = target.norm(dim=-1)
        dv_norm = delta_v.norm(dim=-1)
        cosine = (delta_v * target).sum(dim=-1) / (dv_norm * goal_norm).clamp_min(1e-8)
        angle = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
        magnitude = (dv_norm - goal_norm).abs() / goal_norm.clamp_min(1e-8)
        predicted = ballistic_valid(
            base.official_plan.strike.expand(n, -1), delta_v,
            mass=base.cfg.shuttle_mass, drag=base.cfg.shuttle_drag_k, dt=0.005, incoming=incoming,
        )
        legal = actual_legal & contact & ~fault & ~fell
        outgoing = incoming + delta_v
        fitness = (
            100 * legal.float() + 5 * contact.float() + 2 * centered.float()
            + 2 * alignment.clamp(0, 1) + 8 * torch.exp(-(angle / 45).square())
            + 8 * torch.exp(-(magnitude / 0.5).square()) + 2 * torch.exp(-(time_error / 0.08).square())
            + 5 * (outgoing[:, 0] / 5).clamp(-1, 2) + 2 * (outgoing[:, 2] / 5).clamp(-1, 1)
            - 30 * fell.float() - 20 * fault.float()
        )
        mean, std, best = elite_update(params, fitness, args.elite_count, args.min_std)
        if float(fitness[best]) > float(best_fitness):
            best_fitness = fitness[best].clone()
            best_params = params[best].clone()
            best_residual = swing_residual(best_params[None], args.steps, args.swing_steps)[0]
            best_actions = base_actions[best].clone()
            best_actions[:, joint_ids] += best_residual
            torch.save(
                {
                    "actions": best_actions.cpu(), "joint_names": list(base.robot.joint_names),
                    "optimized_joints": list(JOINTS), "params": best_params.cpu(),
                    "checkpoint": os.path.abspath(args.checkpoint), "generation": generation,
                    "fitness": float(best_fitness), "step_dt": base.step_dt,
                    "steps": args.steps, "swing_steps": args.swing_steps,
                    "source_env": int(best),
                    "source_metrics": {
                        "contact": bool(contact[best]), "actual_legal": bool(actual_legal[best]),
                        "fall": bool(fell[best]), "fault": bool(fault[best]),
                        "outgoing": outgoing[best].cpu().tolist(),
                    },
                },
                os.path.join(args.output, "best.pt"),
            )
        row = {
            "generation": generation, "best_fitness": float(fitness[best]),
            "global_best_fitness": float(best_fitness), "predicted_legal": int(predicted.sum()),
            "actual_legal": int(legal.sum()),
            "contact": int(contact.sum()), "centered": int(centered.sum()),
            "face_within_60deg": int((alignment >= 0.5).sum()), "falls": int(fell.sum()),
            "faults": int(fault.sum()), "mean_std": float(std.mean()),
            "outgoing_x_mean": masked_mean(outgoing[:, 0], contact),
            "outgoing_z_mean": masked_mean(outgoing[:, 2], contact),
            "angle_error_mean": masked_mean(angle, contact),
            "magnitude_error_mean": masked_mean(magnitude, contact),
        }
        history.append(row)
        with open(os.path.join(args.output, "history.json"), "w") as file:
            json.dump(history, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print("[搜索] " + json.dumps(row, ensure_ascii=False), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        install_saved_config(args.task, args.checkpoint)
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        simulation_app.close()
