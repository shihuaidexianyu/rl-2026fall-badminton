"""Held-out planned-receive evaluation of the joint footwork + swing policy.

Every episode in which the shuttle was launched counts; falls, misses and faults stay in the denominator.  Scenarios are
the pool's evaluation split (disjoint from training), the whole speed range, deterministic actor mean.  Reported by the
approach speed the plan needs (distance to the stance over the time the planner leaves), because that is the
difficulty axis.

    python scripts/skill/eval_joint.py --headless --checkpoint X
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=2048)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillJointPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_RECEIVE, T1JointEvalEnvCfg

install_ppo_classes()
BINS = ((0.0, 1.0), (1.0, 1.5), (1.5, 2.25), (2.25, 99.0))


def rates(rows: dict, mask: torch.Tensor) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"episodes": 0}
    hit = rows["contact"][mask]
    legal = hit & ~rows["fault"][mask]
    return {
        "episodes": n,
        "arrived_rate": float(rows["arrived"][mask].float().mean()),
        "contact_rate": float(hit.float().mean()),
        "legal_contact_rate": float(legal.float().mean()),
        "sweet_spot_rate": float(rows["sweet"][mask].float().mean()),
        "legal_return_rate": float(rows["land_in"][mask].float().mean()),
        "net_cross_rate": float(rows["net"][mask].float().mean()),
        "fall_rate": float(rows["fell"][mask].float().mean()),
        "swing_state_rate": float(rows["state_success"][mask].float().mean()),
        "racket_pos_error_m": float(rows["racket_pos_error"][mask].mean()),
        "racket_vel_error_mps": float(rows["racket_vel_error"][mask].mean()),
    }


def main():
    cfg = T1JointEvalEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = SkillVecEnv(gym.make("T1-Skill-JointEval-v0", cfg=cfg))
    runner = OnPolicyRunner(env, SkillJointPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.alg.policy
    policy.eval()
    base = env.unwrapped
    base.episode_records.clear()
    obs = env.get_observations()

    def collected():
        return sum(int(((r["task"] == TASK_RECEIVE) & r["fed"]).sum()) for r in base.episode_records)

    while collected() < args.episodes:
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy.act_inference(obs))
    rows = {key: torch.cat([r[key] for r in base.episode_records]) for key in base.episode_records[0]}
    keep = (rows["task"] == TASK_RECEIVE) & rows["fed"]
    rows = {key: value[keep][: args.episodes] for key, value in rows.items()}
    speed = rows["required_speed"]
    everyone = torch.ones_like(speed, dtype=torch.bool)
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "full_sample": True,
        "split": "eval (held out from training)",
        "pool_rows": int(base.rp_pool["hit_time"].shape[0]),
        "all": rates(rows, everyone),
        "by_required_speed": {f"{lo:g}-{hi:g}": rates(rows, (speed >= lo) & (speed < hi)) for lo, hi in BINS},
        "policy": "deterministic mean",
        "physics_dt": base.physics_dt,
        "decimation": base.cfg.decimation,
    }
    a = result["all"]
    print(
        f"[joint] n={a['episodes']} arrived={a['arrived_rate']:.2%} contact={a['contact_rate']:.2%} "
        f"legal_return={a['legal_return_rate']:.2%} fall={a['fall_rate']:.2%} swing_state={a['swing_state_rate']:.2%}"
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"joint_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[joint] report: {out}")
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
