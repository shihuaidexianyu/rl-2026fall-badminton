"""S0/S1真实仿真功能检查和首试次评测；失败/未完成始终保留分母。"""

# ruff: noqa: E402,I001
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--stage", type=int, choices=(0, 1), default=0)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=3173)
parser.add_argument("--pose_scale", type=float, default=1.)
parser.add_argument("--yaw_range", type=float, default=0.2617993877991494)
parser.add_argument("--hold_time", type=float, nargs=2, default=(2., 6.))
parser.add_argument("--distance", type=float, nargs=2, default=(.25, .5))
parser.add_argument("--short_mix", type=float, default=0.)
parser.add_argument("--timeout_probe", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import carb.settings
from pxr import Usd, UsdPhysics
from tensordict import TensorDict
from isaaclab.managers import ObservationManager
from isaaclab.utils.math import matrix_from_quat
from badmintonlab_game.tasks.manager_based.badmintonlab_game import player_cfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_env import GroundCommandEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_env_cfg import GroundCommandEnvCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import GroundActorCritic
from badmintonlab_game.tasks.manager_based.badmintonlab_game import ground_command_terms as gt
from ground_command_run import EngineLogGuard, atomic_json, source_hashes
from ground_command_gate import summarize_rows


def main():
    torch.set_num_threads(4)
    cfg = GroundCommandEnvCfg()
    cfg.scene.num_envs, cfg.seed, cfg.ground_stage, cfg.evaluation = args.num_envs, args.seed, args.stage, True
    cfg.initial_pose_scale, cfg.initial_yaw_range = args.pose_scale, args.yaw_range
    cfg.hold_time_range, cfg.ground_distance_range = tuple(args.hold_time), tuple(args.distance)
    cfg.ground_distance_short_mix = args.short_mix
    if args.timeout_probe:
        cfg.episode_length_s = .1
    engine_guard = EngineLogGuard(carb.settings.get_settings().get("/log/file"))
    env = GroundCommandEnv(cfg)
    try:
        engine_guard.check()
        obs, _ = env.reset()
        checks = {}
        assert obs["policy"].shape == (args.num_envs, 202)
        assert obs["critic"].shape == (args.num_envs, 237)
        submitted = ObservationManager({"policy": player_cfg.GroundObsCfg()}, env).compute()["policy"]
        torch.testing.assert_close(submitted, obs["policy"], atol=1e-6, rtol=1e-6)
        checks["shared_player_cfg_observations"] = True
        # 改私有真实命令，不改已收到的前端包：Actor必须完全不变。
        original = gt.actor_observation(env).clone()
        target, deadline = env.stand_target.clone(), env.deadline.clone()
        env.stand_target += 1
        env.deadline += 10
        torch.testing.assert_close(gt.actor_observation(env), original, atol=0, rtol=0)
        env.stand_target.copy_(target)
        env.deadline.copy_(deadline)
        checks["actor_does_not_read_hidden_command_truth"] = True
        corners = env.standing_kinematics.foot_corners(env.robot.data.joint_pos,
                                                       matrix_from_quat(env.robot.data.root_quat_w))
        root_z = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        sole = corners[..., 2].amin((1, 2)) + root_z
        assert float(sole.min()) > -.001 and float(sole.max()) < .003, str(sole)
        checks["initial_urdf_sole_no_penetration"] = True
        # 场景构造后cfg中的占位符已展开成env_.*，不能当作具体USD路径。
        net_path = env.scene.env_prim_paths[0] + "/NetCollision"
        net = env.sim.stage.GetPrimAtPath(net_path)
        assert net.IsValid(), "网碰撞体根prim缺失"
        colliders = [prim for prim in Usd.PrimRange(net) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        assert colliders, "网碰撞体子树没有CollisionAPI"
        assert all(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() for prim in colliders), "网碰撞被禁用"
        checks["official_net_collision_prim_enabled"] = True
        policy = None
        if args.checkpoint:
            policy = GroundActorCritic(TensorDict(obs, [env.num_envs]),
                                      {"policy": ["policy"], "critic": ["critic"]}, 23,
                                      actor_hidden_dims=[512, 512, 256, 128], critic_hidden_dims=[1024, 512, 256],
                                      actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log")
            saved = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
            policy.load_state_dict(saved["model_state_dict"])
            policy.to(env.device).eval()
        initial_kind = env.task_kind.cpu().tolist()
        initial_budget = env.deadline.cpu().tolist()
        initial_trial = env.trial_id.cpu().tolist()
        manifest = {"root_state": env.robot.data.root_state_w.cpu().tolist(),
                    "joint_positions": env.robot.data.joint_pos.cpu().tolist(),
                    "target": env.stand_target.cpu().tolist(), "budget": initial_budget,
                    "kind": initial_kind, "start_cell": env.start_cell.cpu().tolist()}
        rows = [{"id": i, "kind": initial_kind[i], "budget": initial_budget[i], "success": False,
                 "start_cell": manifest["start_cell"][i],
                 "fall": False, "timeout": False, "unfinished": True} for i in range(env.num_envs)]
        max_terminal_difference = 0.
        with torch.inference_mode():
            for _ in range(args.steps):
                action = (policy.act_inference(TensorDict(obs, [env.num_envs])) if policy is not None
                          else torch.zeros((env.num_envs, 23), device=env.device))
                obs, reward, terminated, truncated, extras = env.step(action)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
                assert torch.isfinite(reward).all() and torch.isfinite(action).all()
                ids = extras["ground_terminal_ids"]
                if len(ids):
                    terminal = extras["ground_terminal_critic"]
                    assert torch.isfinite(terminal).all()
                    max_terminal_difference = max(max_terminal_difference, float((terminal - obs["critic"][ids]).abs().max()))
        for batch in env.completed_rows:
            for k, index in enumerate(batch["id"].tolist()):
                if rows[index]["unfinished"] and int(batch["trial_id"][k]) == initial_trial[index]:
                    rows[index] = {key: value[k].tolist() for key, value in batch.items()}
                    rows[index]["unfinished"] = False
        engine_guard.check()
        checks["no_physics_engine_errors"] = True
        if args.timeout_probe:
            assert all(r["timeout"] and not r["success"] for r in rows)
            assert max_terminal_difference > 0
            checks["administrative_timeout_retains_true_terminal_observation"] = True
        checks["finite_observations_rewards_actions"] = True
        checks["all_first_trials_retained"] = len(rows) == args.num_envs
        checks["function_checks_passed"] = True
        metrics = summarize_rows(rows)
        for kind in (0, 1):
            group = [r for r in rows if r["kind"] == kind]
            metrics[f"kind_{kind}_trials"] = len(group)
            metrics[f"kind_{kind}_success_rate"] = sum(bool(r["success"]) for r in group) / len(group) if group else None
        groups = {}
        for label, field, moving_only in (("start_cell", "start_cell", False), ("move_category", "category", True),
                                          ("move_direction", "direction", True)):
            selected = [row for row in rows if (not moving_only or row["kind"] == 1)]
            groups[label] = {str(value): summarize_rows([r for r in selected if r.get(field) == value])
                             for value in sorted({r[field] for r in selected if field in r})}
        atomic_json(args.out, {"checks": checks, "metrics": metrics, "rows": rows,
                               "groups": groups, "manifest": manifest,
                               "exam_config": {"pose_scale": args.pose_scale, "yaw_range": args.yaw_range,
                                               "hold_time": args.hold_time, "distance": args.distance,
                                               "short_mix": args.short_mix},
                               "seed": args.seed, "stage": args.stage, "checkpoint": str(args.checkpoint),
                               "source_sha256": source_hashes(), "scope": cfg.implementation_scope,
                               "formal_training_ready": False, "zero_action_diagnostic": policy is None,
                               "max_terminal_reset_observation_difference": max_terminal_difference,
                               "remaining_validation": ["dynamic_body_and_racket_net_contact", "side1_deployment",
                                                        "S2_S8", "B_retention", "shared_exam_manifest"]})
        print(metrics, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        import traceback

        traceback.print_exc()
        atomic_json(args.out, {"checks": {"function_checks_passed": False}, "error": repr(error),
                               "formal_training_ready": False})
        raise
    finally:
        app.close()
