"""Evaluate the stationary, ball-free racket trajectory and specified terminal velocity.

The full sample includes early falls and episodes that never reach the designated terminal step.  Whole-path
position/velocity/face errors and terminal-state success are reported separately.  No shuttle or collision is
enabled, so this script does not claim physical return capability.

    python scripts/skill/eval_static_return.py --headless --checkpoint X
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=1024)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--varied_targets", action="store_true", help="Evaluate the mixed swing directions and heights.")
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_STATIC_RETURN, T1StaticReturnEvalEnvCfg

install_ppo_classes()


def distribution(values: torch.Tensor, scale: float = 1.0) -> dict | None:
    if not values.numel():
        return None
    return {
        "mean": float(values.float().mean()) * scale,
        "median": float(values.float().median()) * scale,
        "p90": float(torch.quantile(values.float(), 0.9)) * scale,
    }


def main():
    cfg = T1StaticReturnEvalEnvCfg()
    cfg.static_return.varied_targets = args.varied_targets
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.record_episodes = True
    env = SkillVecEnv(gym.make("T1-Skill-StaticReturnEval-v0", cfg=cfg))
    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.alg.policy
    policy.eval()
    base = env.unwrapped
    base.episode_records.clear()
    obs = env.get_observations()

    def collected():
        return sum(int((r["task"] == TASK_STATIC_RETURN).sum()) for r in base.episode_records)

    while collected() < args.episodes:
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy.act_inference(obs))
    rows = {key: torch.cat([r[key] for r in base.episode_records]) for key in base.episode_records[0]}
    keep = rows["task"] == TASK_STATIC_RETURN
    rows = {key: value[keep][: args.episodes] for key, value in rows.items()}
    n = int(rows["task"].numel())
    paid = rows["state_paid"]
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "episodes": n,
        "full_sample": True,
        "ball_free": True,
        "varied_targets": args.varied_targets,
        "state_success_rate": float(rows["state_success"].float().mean()),
        "state_evaluated_rate": float(paid.float().mean()),
        "position_error_m": distribution(rows["racket_pos_error"][paid]),
        "velocity_error_mps": distribution(rows["racket_vel_error"][paid]),
        "face_error_deg": distribution(rows["racket_angle_error"][paid], 180 / math.pi),
        "actual_racket_speed_mps": distribution(rows["racket_actual_vel"][paid].norm(dim=-1)),
        "target_racket_speed_mps": distribution(rows["racket_target_vel"][paid].norm(dim=-1)),
        "trajectory_position_error_m": distribution(rows["traj_position_error"]),
        "trajectory_velocity_error_mps": distribution(rows["traj_velocity_error"]),
        "trajectory_face_error_deg": distribution(rows["traj_angle_error"], 180 / math.pi),
        "trajectory_cost_mean": float(rows["trajectory_cost"].float().mean()),
        "fall_rate": float(rows["fell"].float().mean()),
        "physics_dt": base.physics_dt,
        "decimation": base.cfg.decimation,
        "tolerances": {
            "position_m": cfg.static_return_rewards.position_tol,
            "velocity_mps": cfg.static_return_rewards.velocity_tol,
            "face_deg": cfg.static_return_rewards.face_tol_deg,
        },
        "note": "Ball-free trajectory tracking only; no contact, collision, net or landing result is asserted.",
    }
    print(
        f"[racket trajectory] n={n} state_success={result['state_success_rate']:.2%} "
        f"fall={result['fall_rate']:.2%} "
        f"path_pos={result['trajectory_position_error_m']['mean']:.3f} m "
        f"path_vel={result['trajectory_velocity_error_mps']['mean']:.3f} m/s"
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"static_return_{'varied_' if args.varied_targets else ''}{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[racket trajectory] report: {out}")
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
    app.close()
