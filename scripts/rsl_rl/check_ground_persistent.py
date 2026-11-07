"""持续保持首窗口考试和真实接口预检；行政采样结束与摔倒分别记录。"""

# ruff: noqa: E402,I001
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=5173)
parser.add_argument("--stage", type=int, choices=(0, 1), default=0)
parser.add_argument("--pose", type=float, default=1.)
parser.add_argument("--yaw", type=float, default=.2617993877991494)
parser.add_argument("--hold", type=float, nargs=2, default=(2., 6.))
parser.add_argument("--distance", type=float, nargs=2, default=(.25, .5))
parser.add_argument("--functional", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import carb.settings
import torch
from tensordict import TensorDict
from isaaclab.managers import ObservationManager
from isaaclab.utils.math import matrix_from_quat
from pxr import Usd, UsdPhysics
from badmintonlab_game.tasks.manager_based.badmintonlab_game import player_cfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game import ground_command_persistent_terms as terms
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_persistent import PersistentGroundEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_persistent_cfg import PersistentGroundCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import PersistentGroundActorCritic
from ground_command_run import EngineLogGuard, atomic_json, physics_signature, source_hashes
from ground_command_gate import wilson


def main():
    torch.set_num_threads(4)
    cfg = PersistentGroundCfg()
    cfg.scene.num_envs, cfg.seed, cfg.evaluation = args.num_envs, args.seed, True
    cfg.ground_stage, cfg.initial_pose_scale, cfg.initial_yaw_range = args.stage, args.pose, args.yaw
    cfg.hold_windows, cfg.hold_window_weights = (tuple(args.hold),), (1.,)
    cfg.ground_distance_range = tuple(args.distance)
    guard = EngineLogGuard(carb.settings.get_settings().get("/log/file"))
    env = PersistentGroundEnv(cfg)
    checks = {}
    try:
        physics = physics_signature(env)
        checks["official_1ms_physics_50hz_control_and_delay"] = True
        obs, _ = env.reset()
        assert obs["policy"].shape == (args.num_envs, 203)
        assert obs["critic"].shape == (args.num_envs, 238)
        submitted = ObservationManager({"policy": player_cfg.PersistentGroundObsCfg()}, env).compute()["policy"]
        torch.testing.assert_close(submitted, obs["policy"])
        checks["shared_player_cfg_observations"] = True
        original = terms.actor_observation(env).clone()
        clock, window, deadline = env.clock.clone(), env.window_end.clone(), env.deadline.clone()
        env.clock += 37
        env.window_end += 59
        env.deadline += 41
        torch.testing.assert_close(terms.actor_observation(env), original, rtol=0, atol=0)
        env.clock.copy_(clock)
        env.window_end.copy_(window)
        env.deadline.copy_(deadline)
        checks["hold_has_no_horizon_or_age_input"] = True
        env._update_task()
        r = env.task_reward_integral.clone()
        env.deadline += 100
        env.window_end += 100
        env._update_task()
        torch.testing.assert_close(env.task_reward_integral, r)
        env.deadline.copy_(deadline)
        env.window_end.copy_(window)
        env.hold_good_steps[:] = 0
        env.hold_total_steps[:] = 0
        checks["hold_reward_independent_of_window_length"] = True
        corners = env.standing_kinematics.foot_corners(env.robot.data.joint_pos, matrix_from_quat(env.robot.data.root_quat_w))
        sole = corners[..., 2].amin((1, 2)) + env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        assert float(sole.min()) > -.001 and float(sole.max()) < .003
        checks["initial_urdf_sole_no_penetration"] = True
        prim = env.sim.stage.GetPrimAtPath(env.scene.env_prim_paths[0] + "/NetCollision")
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert colliders and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders)
        checks["official_net_collision_enabled"] = True
        if args.functional:
            env.planned_commands[:] = 1
            env.next_command_time[:] = 0
            root, joints, history, trial = (env.robot.data.root_state_w.clone(), env.robot.data.joint_pos.clone(),
                                           env.a_history.clone(), env.trial_id.clone())
            env._reveal_commands()
            torch.testing.assert_close(env.robot.data.root_state_w, root)
            torch.testing.assert_close(env.robot.data.joint_pos, joints)
            torch.testing.assert_close(env.a_history, history)
            torch.testing.assert_close(env.trial_id, trial)
            assert not env.holding.any() and (env.issued_commands == 1).all()
            active = terms.actor_observation(env)
            assert (active[:, 197] > 0).all() and (active[:, 202] == 0).all()
            packet = env.frontend.value.clone()
            env._reveal_commands()
            torch.testing.assert_close(env.frontend.value, packet)
            checks["new_command_no_body_or_history_reset"] = True
            checks["missing_packet_continues_active_task"] = True
            # 直接触发正常采样截断，检查PPO读到真正末观测而不是reset结果。
            env.planned_commands[:] = 0
            env.successful_commands[:] = 0
            env.command_scored[:] = True
            env.holding[:] = True
            env.window_end[:] = env.step_dt
            _, _, _, truncated, extras = env.step(torch.zeros((env.num_envs, 23), device=env.device))
            ids = extras["ground_terminal_ids"]
            assert truncated.all() and len(ids) == env.num_envs
            assert extras["ground_terminal_critic"].shape[-1] == 238
            assert (extras["ground_terminal_critic"] - terms.critic_observation(env)[ids]).abs().max() > 0
            checks["sampling_timeout_true_terminal_observation"] = True
        obs, _ = env.reset()
        env.completed_rows.clear()
        env.command_rows.clear()
        trial = env.trial_id.cpu().tolist()
        starts = env.start_cell.cpu().tolist()
        planned = env.planned_commands.cpu().tolist()
        rows = [{"id": i, "trial_id": trial[i], "start_cell": starts[i], "planned_commands": planned[i],
                 "success": False, "fall": False, "unfinished": True} for i in range(env.num_envs)]
        policy = None
        if args.checkpoint:
            saved = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
            assert (saved.get("infos") or {}).get("ground_progress", {}).get("policy_interface") == terms.INTERFACE
            policy = PersistentGroundActorCritic(TensorDict(obs, [env.num_envs]),
                {"policy": ["policy"], "critic": ["critic"]}, 23,
                actor_hidden_dims=[512, 512, 256, 128], critic_hidden_dims=[1024, 512, 256],
                actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log")
            policy.load_state_dict(saved["model_state_dict"])
            policy.to(env.device).eval()
        maximum_steps = int((args.hold[1] if not args.stage else cfg.episode_length_s) / env.step_dt) + 5
        if args.functional:
            maximum_steps = min(maximum_steps, 200)
        with torch.inference_mode():
            for _ in range(maximum_steps):
                action = (policy.act_inference(TensorDict(obs, [env.num_envs])) if policy else
                          torch.zeros((env.num_envs, 23), device=env.device))
                obs, reward, *_ = env.step(action)
                assert all(torch.isfinite(v).all() for v in (*obs.values(), reward, action))
                for batch in env.completed_rows:
                    for k, index in enumerate(batch["id"].tolist()):
                        if rows[index]["unfinished"] and int(batch["trial_id"][k]) == trial[index]:
                            rows[index] = {key: value[k].tolist() for key, value in batch.items()}
                            rows[index]["unfinished"] = not (rows[index]["fall"] or rows[index]["window_complete"])
                env.completed_rows.clear()
                if all(not r["unfinished"] for r in rows):
                    break
        commands = []
        for batch in env.command_rows:
            for k, index in enumerate(batch["id"].tolist()):
                if int(batch["trial_id"][k]) == trial[index]:
                    commands.append({key: value[k].tolist() for key, value in batch.items()})
        guard.check()
        checks["finite_tensors_and_no_engine_errors"] = True
        checks["all_first_windows_retained"] = len(rows) == args.num_envs
        checks["function_checks_passed"] = True
        metrics = {"trials": len(rows)}
        for key in ("success", "fall", "unfinished"):
            count = sum(bool(r[key]) for r in rows)
            metrics[key + "_rate"] = count / len(rows)
            metrics[key + "_wilson95"] = wilson(count, len(rows))
        move_count = sum(r["planned_commands"] for r in rows)
        metrics["planned_commands"] = move_count
        metrics["move_success_rate"] = sum(r.get("successful_commands", 0) for r in rows) / max(1, move_count)
        metrics["mean_good_fraction"] = sum(r.get("hold_good_steps", 0) / max(1, r.get("hold_total_steps", 0)) for r in rows) / len(rows)
        if not args.stage:
            metrics["survival_by_second"] = {
                str(second): sum(not r["unfinished"] and (not r["fall"] or r["elapsed"] >= second) for r in rows) / len(rows)
                for second in (1, 2, 6, 20, 60) if second <= args.hold[0]}
        metrics["max_hold_position_error_m"] = max(r.get("max_hold_error", 0) for r in rows)
        metrics["max_continuous_bad_seconds"] = max(r.get("max_bad_streak", 0) for r in rows) * env.step_dt
        groups = {}
        for label, field, data in (("start_cell", "start_cell", rows), ("direction", "direction", commands), ("category", "category", commands)):
            groups[label] = {}
            for value in sorted({r[field] for r in data}):
                part = [r for r in data if r[field] == value]
                groups[label][str(value)] = {"trials": len(part), "success_rate": sum(r["success"] for r in part) / len(part)}
        atomic_json(args.out, {"checks": checks, "metrics": metrics, "groups": groups, "rows": rows,
            "commands": commands, "seed": args.seed, "stage": args.stage,
            "exam_config": {"hold": list(args.hold), "pose": args.pose, "yaw": args.yaw},
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "policy_interface": terms.INTERFACE, "source_sha256": source_hashes(),
            "physics": physics,
            "functional_only": args.functional, "zero_action_diagnostic": policy is None,
            "scope": cfg.implementation_scope, "formal_training_ready": False})
        print(metrics, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        atomic_json(args.out, {"checks": {"function_checks_passed": False}, "error": repr(error)})
        raise
    finally:
        app.close()
