"""Stage 1B serve acceptance on the official fixed release (TODO Stage 1B Step 4).

Deterministic actor mean, >= 500 serves.  Gate (phase 2 acceptance):
legal contact >= 90 %, real net-cross and land-in >= 80 %, high-serve fault <= 1 %, falls <= 2 %.

    python scripts/skill/eval_serve.py --headless --checkpoint logs/rsl_rl/t1_skill/<run>/model_N.pt [--phase 2]
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--phase", type=int, choices=(1, 2), default=2, help="Episode length / delay setting to evaluate.")
parser.add_argument("--episodes", type=int, default=1024)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=2024)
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
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_SERVE, T1ServeEnvCfg, T1ServePhase2EnvCfg

install_ppo_classes()
GATE = {"legal_contact": 0.90, "net_and_land_in": 0.80, "high_fault_max": 0.01, "fall_max": 0.02}


def main():
    cfg = T1ServePhase2EnvCfg() if args.phase == 2 else T1ServeEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.record_episodes = True
    cfg.serve.prior_anneal_steps = (0, 1)  # the prior is reward-only; irrelevant for evaluation
    env = SkillVecEnv(gym.make("T1-Skill-ServeP2-v0" if args.phase == 2 else "T1-Skill-Serve-v0", cfg=cfg))
    agent_cfg = SkillPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.alg.policy
    policy.eval()
    base = env.unwrapped
    base.episode_records.clear()
    obs = env.get_observations()

    def collected():
        return sum(int((r["task"] == TASK_SERVE).sum()) for r in base.episode_records)

    while collected() < args.episodes:
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy.act_inference(obs))
    rows = {key: torch.cat([r[key] for r in base.episode_records]) for key in base.episode_records[0]}
    keep = rows["task"] == TASK_SERVE
    rows = {key: value[keep][: args.episodes] for key, value in rows.items()}
    n = int(rows["task"].numel())
    legal = rows["contact"] & ~rows["fault"]
    hit = rows["contact"]
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "phase": args.phase,
        "episodes": n,
        "legal_contact_rate": float(legal.float().mean()),
        "contact_rate": float(hit.float().mean()),
        "sweet_spot_rate": float(rows["sweet"].float().mean()),
        "net_cross_rate": float(rows["net"].float().mean()),
        "net_and_land_in_rate": float(rows["land_in"].float().mean()),
        "high_fault_rate": float(rows["high_fault"].float().mean()),
        "double_hit_rate": float(rows["double_hit"].float().mean()),
        "fall_rate": float(rows["fell"].float().mean()),
        "pre_u_contact_x_mean": float(rows["pre_u_x"][hit].mean()) if hit.any() else None,
        "contact_z_mean": float(rows["contact_z"][hit].mean()) if hit.any() else None,
        "v_out_mean": rows["v_out"][hit].mean(0).tolist() if hit.any() else None,
        "physics_dt": base.physics_dt,
        "decimation": base.cfg.decimation,
    }
    checks = {
        "legal_contact": result["legal_contact_rate"] >= GATE["legal_contact"],
        "net_and_land_in": result["net_and_land_in_rate"] >= GATE["net_and_land_in"],
        "high_fault": result["high_fault_rate"] <= GATE["high_fault_max"],
        "fall": result["fall_rate"] <= GATE["fall_max"],
    }
    checks["passed"] = all(checks.values())
    result["acceptance"] = checks
    print(
        f"[serve] n={n} legal={result['legal_contact_rate']:.2%}>=90% "
        f"land_in={result['net_and_land_in_rate']:.2%}>=80% high={result['high_fault_rate']:.2%}<=1% "
        f"fall={result['fall_rate']:.2%}<=2% -> {'PASS' if checks['passed'] else 'FAIL'}"
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"serve_p{args.phase}_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[serve] report: {out}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # SimulationApp.close() can hang after an exception; never leave a zombie run
    app.close()
