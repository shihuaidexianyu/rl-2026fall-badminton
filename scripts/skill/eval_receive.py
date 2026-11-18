"""Stage 2 receive evaluation: full-sample legal return rate at one curriculum level (TODO Stage 2).

Every episode in which the feeder actually launched a ball is counted; misses, faults and falls stay
in the denominator.  Deterministic actor mean.

    python scripts/skill/eval_receive.py --headless --checkpoint X --level 2a
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--level", choices=("2a", "2b", "2c"), required=True)
parser.add_argument("--episodes", type=int, default=1024)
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
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_RECEIVE, T1ReceiveEvalEnvCfg

install_ppo_classes()


def main():
    cfg = T1ReceiveEvalEnvCfg()
    cfg.receive.level = args.level
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.record_episodes = True
    env = SkillVecEnv(gym.make("T1-Skill-ReceiveEval-v0", cfg=cfg))
    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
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
    n = int(rows["task"].numel())
    hit = rows["contact"]
    legal = hit & ~rows["fault"]
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "level": args.level,
        "episodes": n,
        "full_sample": True,
        "legal_return_rate": float(rows["land_in"].float().mean()),
        "legal_contact_rate": float(legal.float().mean()),
        "contact_rate": float(hit.float().mean()),
        "miss_rate": float((~hit).float().mean()),
        "net_cross_rate": float(rows["net"].float().mean()),
        "double_hit_rate": float(rows["double_hit"].float().mean()),
        "high_fault_rate": float(rows["high_fault"].float().mean()),
        "fall_rate": float(rows["fell"].float().mean()),
        "goto_ready_rate": float(rows["goto_ready"].float().mean()),
        "sweet_spot_rate": float(rows["sweet"].float().mean()),
        "pre_u_contact_x_mean": float(rows["pre_u_x"][hit].mean()) if hit.any() else None,
        "contact_z_mean": float(rows["contact_z"][hit].mean()) if hit.any() else None,
        "v_out_mean": rows["v_out"][hit].mean(0).tolist() if hit.any() else None,
        "physics_dt": base.physics_dt,
        "decimation": base.cfg.decimation,
    }
    print(
        f"[receive {args.level}] n={n} legal_return={result['legal_return_rate']:.2%} "
        f"legal_contact={result['legal_contact_rate']:.2%} miss={result['miss_rate']:.2%} "
        f"fall={result['fall_rate']:.2%} high_fault={result['high_fault_rate']:.2%} (must be 0 for receives)"
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"receive_{args.level}_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[receive] report: {out}")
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
