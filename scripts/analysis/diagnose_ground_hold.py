"""只评测S0既有模型，逐控制步记录首试次失败条件；不更新网络或课程。"""

# ruff: noqa: E402,I001
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=3173)
parser.add_argument("--mode", choices=("deterministic", "stochastic", "zero"), default="deterministic")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import carb.settings
import torch
from tensordict import TensorDict
from isaaclab.utils.math import matrix_from_quat
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_env import GroundCommandEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_env_cfg import GroundCommandEnvCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import GroundActorCritic
from ground_command_run import EngineLogGuard, atomic_json, source_hashes


def main():
    torch.set_num_threads(4)
    cfg = GroundCommandEnvCfg()
    cfg.scene.num_envs, cfg.seed, cfg.evaluation = args.num_envs, args.seed, True
    guard = EngineLogGuard(carb.settings.get_settings().get("/log/file"))
    env = GroundCommandEnv(cfg)
    try:
        guard.check()
        obs, _ = env.reset()
        trial_ids = env.trial_id.clone()
        initial_budget = env.deadline.clone()
        corners = env.standing_kinematics.foot_corners(env.robot.data.joint_pos,
                                                       matrix_from_quat(env.robot.data.root_quat_w))
        root_z = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        initial_foot_minimum_heights = corners[..., 2].amin(-1) + root_z[:, None]
        policy = GroundActorCritic(TensorDict(obs, [env.num_envs]),
                                  {"policy": ["policy"], "critic": ["critic"]}, 23,
                                  actor_hidden_dims=[512, 512, 256, 128], critic_hidden_dims=[1024, 512, 256],
                                  actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log")
        saved = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
        policy.load_state_dict(saved["model_state_dict"])
        policy.to(env.device).eval()
        frames = []
        production_update = env._update_task

        def capture_update():
            result = production_update()
            root = env.robot.data.root_pos_w - env.scene.env_origins
            speed = env.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
            angular = env.robot.data.root_ang_vel_w.norm(dim=-1)
            tilt = torch.acos((-env.robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
            foot_force = env.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1).amax(-1)
            racket_force = env.scene.sensors["racket_ground_contact_0"].data.net_forces_w.norm(dim=-1).amax(-1)
            ground_force = env.scene.sensors["racket_ground_contact_0"].data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2))
            distance = (root[:, :2] - env.frontend.value[:, :2]).norm(dim=-1)
            active = (env.trial_id == trial_ids) & (env.clock <= initial_budget + 1e-6)
            frames.append(torch.stack((env.clock, active, distance, speed, angular, tilt, foot_force, racket_force,
                                       env.task_reward_integral, env.stable_time, ground_force), -1).clone())
            return result

        env._update_task = capture_update
        with torch.inference_mode():
            for step in range(310):
                td = TensorDict(obs, [env.num_envs])
                if args.mode == "zero":
                    action = torch.zeros((env.num_envs, 23), device=env.device)
                else:
                    action = policy.act_inference(td) if args.mode == "deterministic" else policy.act(td)
                obs, *_ = env.step(action)
                if step % 100 == 0:
                    print(f"{args.mode} {step}/310", flush=True)
                assert torch.isfinite(obs["policy"]).all()
        guard.check()
        values = torch.stack(frames).cpu()
        active = values[..., 1].bool()
        violations = torch.stack((values[..., 2] > .2, values[..., 3] > .25, values[..., 4] > .5,
                                  values[..., 5] > torch.pi / 12, values[..., 6] <= 3, values[..., 7] > 3), -1)
        any_bad = violations.any(-1)
        denominator = active.sum(0)
        good = (active & ~any_bad).sum(0)
        rows = [None] * env.num_envs
        for batch in env.completed_rows:
            for k, index in enumerate(batch["id"].tolist()):
                if rows[index] is None and batch["trial_id"][k] == trial_ids[index]:
                    rows[index] = {key: value[k].tolist() for key, value in batch.items()}
        names = ("position", "horizontal_speed", "angular_speed", "tilt", "no_foot_support", "racket_support")
        bands = ((0., .1), (.1, .3), (.3, .5), (.5, 1.), (1., 2.), (2., 6.01))
        band_result = []
        for lower, upper in bands:
            mask = active & (values[..., 0] > lower) & (values[..., 0] <= upper)
            band_result.append({"seconds": [lower, upper], "active_control_steps": int(mask.sum()),
                                "bad_step_fraction": float((any_bad & mask).sum() / mask.sum()),
                                "violation_fractions": {name: float((violations[..., i] & mask).sum() / mask.sum())
                                                        for i, name in enumerate(names)}})
        bad_per_trial = (any_bad & active).sum(0)
        allowed = denominator.double() * .01
        all_criteria_pass = good.double() / denominator >= .99
        by_removing = {}
        for i, name in enumerate(names):
            reduced = torch.cat((violations[..., :i], violations[..., i+1:]), -1).any(-1)
            by_removing[name] = int((((~reduced & active).sum(0).double() / denominator) >= .99).sum())
        last_bad = torch.where(active & any_bad, values[..., 0], 0).amax(0)
        initial_gap = initial_foot_minimum_heights.cpu().amax(-1)
        reward = values[..., 8]
        filtered_violations = violations.clone()
        filtered_violations[..., -1] = values[..., 10] > 3
        actual_racket_support = active & (values[..., 10] > 3)
        misclassified = active & (values[..., 7] > 3) & (values[..., 10] <= 3)
        result = {
            "mode": args.mode, "seed": args.seed, "checkpoint": str(args.checkpoint), "num_envs": env.num_envs,
            "source_sha256": source_hashes(), "policy_updated": False,
            "complete_first_trial_rows": sum(row is not None for row in rows),
            "successes": sum(bool(row and row["success"]) for row in rows),
            "falls": sum(bool(row and row["fall"]) for row in rows),
            "recomputed_successes": int(all_criteria_pass.sum()),
            "criteria_violation_trial_counts": {name: int((violations[..., i] & active).any(0).sum())
                                                for i, name in enumerate(names)},
            "criteria_exceed_allowed_bad_steps_trial_counts": {
                name: int(((violations[..., i] & active).sum(0) > allowed + 1e-6).sum())
                for i, name in enumerate(names)},
            "success_counts_if_one_criterion_ignored_diagnostic_only": by_removing,
            "time_bands": band_result,
            "good_fraction_median": float((good.double() / denominator).median()),
            "last_bad_time_median_s": float(last_bad.median()),
            "bad_steps_after_1s_trial_count": int((any_bad & active & (values[..., 0] > 1.)).any(0).sum()),
            "initial_higher_foot_clearance_median_m": float(initial_gap.median()),
            "initial_higher_foot_clearance_max_m": float(initial_gap.max()),
            "bad_steps_median": float(bad_per_trial.float().median()),
            "task_reward_sum_median": float((reward * active).sum(0).median()),
            "racket_net_force_false_positive_trials": int(misclassified.any(0).sum()),
            "racket_net_force_false_positive_steps": int(misclassified.sum()),
            "actual_ground_contact_trials": int(actual_racket_support.any(0).sum()),
            "actual_ground_contact_steps": int(actual_racket_support.sum()),
            "counterfactual_filtered_contact_success_count_same_trajectory": int(
                (((~filtered_violations.any(-1) & active).sum(0).double() / denominator) >= .99).sum()),
            "rows": rows,
        }
        raw = args.out.with_suffix(".pt")
        raw.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"values": values, "columns": ["time", "active", "position_error", "horizontal_speed",
                   "angular_speed", "tilt", "foot_force", "racket_force", "task_reward", "stable_time", "racket_filtered_ground_force"],
                    "initial_budget": initial_budget.cpu(), "initial_foot_minimum_heights": initial_foot_minimum_heights.cpu(),
                    "log_std": policy.log_std.detach().cpu()}, raw)
        result["raw"] = str(raw)
        atomic_json(args.out, result)
        print({key: value for key, value in result.items() if key not in ("rows", "source_sha256")}, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        import traceback

        traceback.print_exc()
        atomic_json(args.out, {"error": repr(error), "policy_updated": False})
        raise
    finally:
        app.close()
