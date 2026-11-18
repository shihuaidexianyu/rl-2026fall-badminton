"""Serve supplementary check (diagnostic, not a gate): outgoing speed, landing accuracy, robustness.

The phase-2 acceptance (``eval_serve.py``) only scores legal / land-in / high-fault / fall rates on the
nominal scene.  This script reruns the same policy under a set of scenarios and reports, per scenario:

* outgoing ball velocity one control step after contact: |v| mean/std/p5/p95, elevation and azimuth
  spread, error to the design velocity ``v_target``;
* landing point (real first landing, or the drag-model landing if still in flight at time-out):
  mean, spread, deviation from the design landing point (``v_target`` launched from the strike point),
  margin to the nearest singles line;
* the usual legal / land-in / high-fault / fall rates.

Scenarios change runtime config between full resets, so no env code is involved:
nominal (10-40 ms random delay, +-0.02 rad joint noise), fixed 10 ms / 40 ms delay, +-0.05 rad joint
noise, stance shifted 5 cm in +-x / +-y relative to the official release, and a planar root-velocity
push (0.3 m/s during the backswing at 0.2 s; 0.5 m/s after contact at 0.8 s).

    python scripts/skill/eval_serve_robust.py --headless --checkpoint logs/frozen/M_serve_pass.pt
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=512, help="Serves per scenario.")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=2024)
parser.add_argument("--scenarios", nargs="*", default=None, help="Subset of scenario names (default: all).")
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.skill.ballistics import predict_flight
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import TASK_SERVE, T1ServePhase2EnvCfg

install_ppo_classes()

# name: (delay_s or None, joint noise or None, stance offset xy, push (step, speed) or None)
SCENARIOS = {
    "nominal": (None, None, (0.0, 0.0), None),
    "delay_10ms": ((0.010, 0.010), None, (0.0, 0.0), None),
    "delay_40ms": ((0.040, 0.040), None, (0.0, 0.0), None),
    "joint_noise_0.05": (None, 0.05, (0.0, 0.0), None),
    "stance_x+5cm": (None, None, (0.05, 0.0), None),
    "stance_x-5cm": (None, None, (-0.05, 0.0), None),
    "stance_y+5cm": (None, None, (0.0, 0.05), None),
    "stance_y-5cm": (None, None, (0.0, -0.05), None),
    "push_backswing_0.3": (None, None, (0.0, 0.0), (10, 0.3)),
    "push_after_hit_0.5": (None, None, (0.0, 0.0), (40, 0.5)),
}


def stats(x: torch.Tensor) -> dict | None:
    if len(x) == 0:
        return None
    return {
        "mean": round(float(x.mean()), 3),
        "std": round(float(x.std()), 3) if len(x) > 1 else 0.0,
        "p5": round(float(x.quantile(0.05)), 3),
        "median": round(float(x.median()), 3),
        "p95": round(float(x.quantile(0.95)), 3),
    }


def main():
    cfg = T1ServePhase2EnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.record_episodes = True
    cfg.serve.prior_anneal_steps = (0, 1)
    env = SkillVecEnv(gym.make("T1-Skill-ServeP2-v0", cfg=cfg))
    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.alg.policy
    policy.eval()
    base = env.unwrapped
    dev = base.device
    court = base.cfg.court

    # landing point per recorded episode: real first landing, else drag-model landing of the ball in flight
    original_record = base._record_episodes

    def record_with_landing(env_ids):
        before = len(base.episode_records)
        original_record(env_ids)
        if len(base.episode_records) == before:
            return
        ran = env_ids[base.episode_length_buf[env_ids] > 0]
        pos = base.shuttle.data.root_pos_w[ran] - base.scene.env_origins[ran]
        flight = predict_flight(pos, base.shuttle.data.root_lin_vel_w[ran])
        landed = base.has_landed[ran]
        land = torch.where(landed.unsqueeze(-1), base.landing_xy[ran], flight["land"][:, :2])
        base.episode_records[-1].update(land_xy=land.cpu(), landed_real=landed.cpu())

    base._record_episodes = record_with_landing

    design = predict_flight(base.serve_intercept.unsqueeze(0), base.v_target.unsqueeze(0))["land"][0, :2].cpu()
    v_target = base.v_target.cpu()
    default_delay = tuple(base.cfg.delay_s)
    default_noise = base.cfg.serve.joint_noise_phase2
    default_stance = base.serve_stance.clone()
    names = args.scenarios or list(SCENARIOS)
    report = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "episodes_per_scenario": args.episodes,
        "design_v_target": v_target.tolist(),
        "design_landing_xy": [round(v, 3) for v in design.tolist()],
        "scenarios": {},
    }
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    for name in names:
        delay, noise, offset, push = SCENARIOS[name]
        base.cfg.delay_s = delay or default_delay
        base.cfg.serve.joint_noise_phase2 = default_noise if noise is None else noise
        base.serve_stance = default_stance + torch.tensor(offset, device=dev)
        # one inference context for reset and stepping: env buffers become inference tensors after the
        # first step, and an in-place reset outside inference mode would raise
        with torch.inference_mode():
            obs, _ = env.reset()
            base.episode_records.clear()
            while sum(int((r["task"] == TASK_SERVE).sum()) for r in base.episode_records) < args.episodes:
                if push is not None:
                    due = (base.episode_length_buf == push[0]) & (base.task == TASK_SERVE)
                    if bool(due.any()):
                        ids = due.nonzero().flatten()
                        angle = torch.rand(len(ids), device=dev, generator=gen) * 2 * math.pi
                        vel = base.robot.data.root_com_vel_w[ids].clone()
                        vel[:, 0] += push[1] * angle.cos()
                        vel[:, 1] += push[1] * angle.sin()
                        base.robot.write_root_com_velocity_to_sim(vel, env_ids=ids)
                obs, _, _, _ = env.step(policy.act_inference(obs))
        rows = {k: torch.cat([r[k] for r in base.episode_records]) for k in base.episode_records[0]}
        keep = rows["task"] == TASK_SERVE
        rows = {k: v[keep][: args.episodes] for k, v in rows.items()}
        legal = rows["contact"] & ~rows["fault"]
        v = rows["v_out"][legal]
        speed = v.norm(dim=-1)
        elevation = torch.rad2deg(torch.atan2(v[:, 2], v[:, :2].norm(dim=-1)))
        azimuth = torch.rad2deg(torch.atan2(v[:, 1], v[:, 0]))
        land = rows["land_xy"][legal]
        dev_design = (land - design).norm(dim=-1)
        dev_mean = (land - land.mean(0)).norm(dim=-1) if len(land) else land[:, 0]
        margin = torch.stack(
            (
                land[:, 0] - court.net_x,
                court.half_length - land[:, 0],
                court.singles_half_width - land[:, 1].abs(),
            ),
            -1,
        ).amin(-1)
        result = {
            "episodes": int(rows["task"].numel()),
            "legal_contact_rate": float(legal.float().mean()),
            "net_and_land_in_rate": float(rows["land_in"].float().mean()),
            "high_fault_rate": float(rows["high_fault"].float().mean()),
            "fall_rate": float(rows["fell"].float().mean()),
            "out_speed": stats(speed),
            "out_elevation_deg": stats(elevation),
            "out_azimuth_deg": stats(azimuth),
            "out_vel_mean": [round(x, 3) for x in v.mean(0).tolist()] if len(v) else None,
            "out_vel_error_to_target": stats((v - v_target).norm(dim=-1)),
            "landing_mean_xy": [round(x, 3) for x in land.mean(0).tolist()] if len(land) else None,
            "landing_std_xy": [round(x, 3) for x in land.std(0).tolist()] if len(land) > 1 else None,
            "landing_dev_from_design": stats(dev_design),
            "landing_dev_from_own_mean": stats(dev_mean),
            "landing_margin_to_line": stats(margin),
            "landing_predicted_in_flight_frac": float((~rows["landed_real"][legal]).float().mean())
            if len(land)
            else None,
        }
        report["scenarios"][name] = result
        s, d, m = (
            result["out_speed"] or {},
            result["landing_dev_from_design"] or {},
            result["landing_margin_to_line"] or {},
        )
        print(
            f"[serve-robust] {name:20s} legal={result['legal_contact_rate']:.1%} "
            f"land_in={result['net_and_land_in_rate']:.1%} high={result['high_fault_rate']:.1%} "
            f"fall={result['fall_rate']:.1%} |v_out| {s.get('mean')}+-{s.get('std')} m/s "
            f"landing dev median {d.get('median')} p95 {d.get('p95')} m, line margin p5 {m.get('p5')} m",
            flush=True,
        )
    base.cfg.delay_s, base.cfg.serve.joint_noise_phase2, base.serve_stance = (
        default_delay,
        default_noise,
        default_stance,
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"serve_robust_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[serve-robust] design landing {report['design_landing_xy']}; report: {out}")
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
