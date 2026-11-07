"""固定种子指令执行考题；每个场地只统计首次试次，失败和未完成保留分母。"""

# ruff: noqa: E402,I001
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--stage", type=int, default=0)
parser.add_argument("--direction_step", type=int, default=-1)
parser.add_argument("--seed", type=int, default=173)
parser.add_argument("--num_envs", type=int, default=768)
parser.add_argument("--validate", action="store_true")
parser.add_argument("--interface_only", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
from tensordict import TensorDict
from export import load_policy
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strike_env import StrikeEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.strike_env_cfg import StrikeEnvCfg


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    torch.set_num_threads(4)
    cfg = StrikeEnvCfg()
    cfg.stage, cfg.seed, cfg.scene.num_envs = args.stage, args.seed, args.num_envs
    cfg.direction_step = args.direction_step
    cfg.evaluation = True
    env = StrikeEnv(cfg)
    try:
        if args.interface_only:
            from isaaclab.managers import ObservationManager
            from badmintonlab_game.tasks.manager_based.badmintonlab_game import player_cfg

            obs, _ = env.reset()
            legacy = ObservationManager({"legacy": player_cfg.ObsCfg()}, env).compute()["legacy"]
            assert obs["policy"].shape == (args.num_envs, 202)
            assert obs["critic"].shape == (args.num_envs, 207)
            assert legacy.shape == (args.num_envs, 189)
            atomic_json(args.out, {"policy_dim": 202, "critic_dim": 207, "legacy_dim": 189, "passed": True})
            return
        policy = load_policy(args.checkpoint)[0].to(env.device).eval()
        torch.manual_seed(args.seed)
        obs, _ = env.reset()
        assert obs["policy"].shape == (args.num_envs, 202)
        assert obs["critic"].shape == (args.num_envs, 207)
        initial_kind = env.require_hit.cpu().clone()
        initial_deadline = env.deadline.cpu().clone()
        env.completed_rows.clear()
        checks = {}
        spec = env.stage_spec
        assert cfg.events.reset_player_0_joints.params["spread"] == spec["pose"]
        assert cfg.events.reset_player_0_root.params["canonical_pose_range"]["yaw"] == (-spec["yaw"], spec["yaw"])
        azimuth = torch.atan2(env.target_impulse[:, 1], env.target_impulse[:, 0])
        assert float(azimuth.abs().max()) <= spec["azimuth"] + 1e-6
        root = env.robot.data.root_pos_w - env.scene.env_origins
        if env.require_hit.any():
            distance = (root[:, :2] - env.stand_target).norm(dim=-1)
            assert float(distance[env.require_hit].max()) <= spec["radius"] + 1e-4
        checks["course_sampling_and_initialization"] = True
        if args.validate:
            from isaaclab.utils.math import quat_apply

            # 独立验证自由落球的时空一致性，以及拍球传感器和冲量积分确实能测到接触。
            env.require_hit[:] = True
            env.deadline[:] = 0.5
            env.action_manager.process_action(torch.zeros((env.num_envs, 23), device=env.device))
            for _ in range(100):
                env._sim_step_counter += 1
                env._physics()
            free = ~env.hit_seen
            if free.any():
                error = (env.ball.data.root_pos_w - env.scene.env_origins - env.strike_target).norm(dim=-1)
                assert float(error[free].median()) < 0.03, f"落球定时残差过大：{error[free].median()}"
            checks["free_flight_timing"] = True
            normal = torch.zeros((env.num_envs, 3), device=env.device)
            normal[:, 0] = 1.0
            normal = quat_apply(env.robot.data.body_quat_w[:, env.sweet_id], normal)
            state = torch.zeros((env.num_envs, 13), device=env.device)
            state[:, :3] = env.robot.data.body_pos_w[:, env.sweet_id] + 0.065 * normal
            state[:, 3] = 1.0
            state[:, 7:10] = -6.0 * normal
            env.ball.write_root_state_to_sim(state)
            env.released[:] = True
            env.hit_seen.zero_()
            env.measured_impulse.zero_()
            env.contact_prev.zero_()
            env.contact_open.zero_()
            for _ in range(20):
                env._sim_step_counter += 1
                env._physics()
            assert env.hit_seen.any(), "实际拍球碰撞没有被传感器识别"
            assert float(env.measured_impulse.norm(dim=-1).max()) > 0.005, "实际接触没有产生可测冲量"
            checks["physical_contact_and_impulse"] = True
            # 验证零冲量初始化以及独立重置不会保留上一球的接触状态。
            env.measured_impulse[0] = 1.0
            env.hit_seen[0] = True
            env._reset_idx(torch.tensor([0], device=env.device))
            assert not env.hit_seen[0] and not env.measured_impulse[0].any()
            checks["reset_clears_contact"] = True
            torch.manual_seed(args.seed)
            obs, _ = env.reset()
            env.completed_rows.clear()
            initial_kind = env.require_hit.cpu().clone()
            initial_deadline = env.deadline.cpu().clone()
        with torch.inference_mode():
            for _ in range(300):
                action = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
                assert torch.isfinite(action).all()
                obs, *_ = env.step(action)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(env.reward_buf).all()
        # 先创建全部计划试次，再填入首次结果，绝不只统计成功或有结果的子集。
        rows = [
            {
                "id": i,
                "hit_task": bool(initial_kind[i]),
                "success": False,
                "fall": False,
                "invalid_initial": False,
                "unfinished": True,
                "hit": False,
                "deadline": float(initial_deadline[i]),
            }
            for i in range(args.num_envs)
        ]
        for batch in env.completed_rows:
            for k, i in enumerate(batch["id"].tolist()):
                if rows[i]["unfinished"]:
                    rows[i] = {key: value[k].tolist() for key, value in batch.items()}
                    rows[i]["unfinished"] = False
        hit_rows = [r for r in rows if r["hit_task"]]
        old_rows = [r for r in rows if not r["hit_task"]]
        task_rows = hit_rows if hit_rows else old_rows

        def mean(group, key):
            return sum(float(r[key]) for r in group) / max(len(group), 1)

        metrics = {
            "trials": len(rows),
            "hit_trials": len(hit_rows),
            "old_trials": len(old_rows),
            "task_success_rate": mean(task_rows, "success"),
            "old_success_rate": mean(old_rows, "success"),
            "fall_rate": mean(rows, "fall"),
            "invalid_initial_rate": mean(rows, "invalid_initial"),
            "unfinished_rate": mean(rows, "unfinished"),
            "contact_rate": mean(hit_rows, "hit"),
        }
        contacts = [r for r in hit_rows if r["hit"]]
        for key in ("time_error", "angle_error", "magnitude_error", "position_error"):
            metrics[key + "_median_on_contact"] = (
                float(torch.tensor([r[key] for r in contacts]).median()) if contacts else None
            )
        checks["finite_observations_rewards_actions"] = True
        checks["all_trials_retained"] = len(rows) == args.num_envs
        raw = args.out.with_suffix(".pt")
        raw.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "rows": rows,
                "stage": args.stage,
                "direction_step": args.direction_step,
                "seed": args.seed,
                "checkpoint": str(args.checkpoint),
            },
            raw,
        )
        atomic_json(
            args.out,
            {
                "stage": args.stage,
                "direction_step": args.direction_step,
                "course_spec": spec,
                "seed": args.seed,
                "checkpoint": str(args.checkpoint),
                "metrics": metrics,
                "checks": checks,
                "raw": str(raw),
            },
        )
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
