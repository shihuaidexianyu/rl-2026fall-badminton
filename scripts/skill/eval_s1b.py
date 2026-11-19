"""Frozen S1b footwork acceptance (TODO Stage 1A-2): travel speed, arrival, deadline stability, falls.

Port of ``code/diagnose_s1b.py`` (rl-2026fall-badminton commit 4b509d6): same scene
distribution, seed 42, 256 envs x 750 policy steps, deterministic actor mean, same
per-command rows and denominators.  Gate: travel >= 0.55 m/s, arrival >= 60 %,
deadline-stable >= 60 %, falls <= 2 %.

    python scripts/skill/eval_s1b.py --headless --checkpoint logs/rsl_rl/t1_skill/<run>/model_N.pt
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default=None, help="JSON report path (default: next to the checkpoint)")
parser.add_argument("--stochastic", action="store_true", help="Diagnostic only: sample actions instead of the mean.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import badmintonlab_game.tasks  # noqa: E402, F401
from badmintonlab_game.skill import s1b  # noqa: E402
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes  # noqa: E402
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1S1bEvalEnvCfg  # noqa: E402

install_ppo_classes()

BLOCKERS = ("speed", "ang_vel", "tilt", "no_foot", "racket")
"""The s1b.stable_now conditions, in the order of the diagnostic columns 14-18."""
COL_NEAR, COL_FAIL, COL_ANG, COL_ANG_XY, COL_ANG_Z, COL_MAX_STABLE, COL_NEAR_LAND = 13, 14, 19, 20, 21, 22, 23
COL_RACKET = 24
"""1 if the racket touched the ground (``_racket_on_ground``) between issue and deadline: the training-side
footwork failure, reported apart from falls (column 8)."""


def _median(x: torch.Tensor):
    return round(float(x.median()), 3) if len(x) else None


def failure_breakdown(x: torch.Tensor, step_dt: float) -> dict | None:
    """Diagnostic only: split commands into arrived / fell / never reached the stable radius /
    reached it but never held ``s1b.stable_now`` for ``STABLE_HOLD``; for the last group, which
    stability condition failed most often while inside the radius."""
    if len(x) == 0:
        return None
    arrived = x[:, 7] > 0.5
    fell = (x[:, 8] > 0.5) & ~arrived
    never_near = ~arrived & ~fell & (x[:, COL_NEAR] == 0)
    unstable = ~arrived & ~fell & ~never_near
    u = x[unstable]
    steps = u[:, COL_NEAR].clamp_min(1)
    frac = u[:, COL_FAIL : COL_FAIL + len(BLOCKERS)] / steps.unsqueeze(-1)
    top = frac.argmax(-1) if len(u) else torch.zeros(0, dtype=torch.long)
    nn = x[never_near]
    return {
        "commands": len(x),
        "arrived": float(arrived.float().mean()),
        "fell": float(fell.float().mean()),
        "never_near": float(never_near.float().mean()),
        "near_unstable": float(unstable.float().mean()),
        "racket_touch": float((x[:, COL_RACKET] > 0.5).float().mean()),
        "racket_touch_not_fell": float(((x[:, COL_RACKET] > 0.5) & ~(x[:, 8] > 0.5)).float().mean()),
        "never_near_min_distance_median": _median(nn[:, 1]),
        "unstable_top_blocker": {b: round(float((top == k).float().mean()), 3) for k, b in enumerate(BLOCKERS)}
        if len(u)
        else None,
        "unstable_fail_rate_near": {b: round(float(frac[:, k].mean()), 3) for k, b in enumerate(BLOCKERS)}
        if len(u)
        else None,
        "near_ang_median": _median(u[:, COL_ANG] / steps),
        "near_ang_xy_median": _median(u[:, COL_ANG_XY] / steps),
        "near_ang_z_median": _median(u[:, COL_ANG_Z] / steps),
        "near_time_median_s": _median(u[:, COL_NEAR] * step_dt),
        "max_stable_time_median_s": _median(u[:, COL_MAX_STABLE]),
        "near_steps_per_s_median": _median(u[:, COL_NEAR_LAND] / (steps * step_dt)),
    }


def main():
    env_cfg = T1S1bEvalEnvCfg()
    env_cfg.scene.num_envs = s1b.EVAL_NUM_ENVS
    env_cfg.seed = s1b.EVAL_SEED
    env_cfg.episode_length_s = s1b.EPISODE_LENGTH_S
    agent_cfg = SkillPPORunnerCfg()
    agent_cfg.seed = s1b.EVAL_SEED
    env = SkillVecEnv(gym.make("T1-Skill-S1b-v0", cfg=env_cfg))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy
    actor.eval()
    base = env.unwrapped
    n, dev = base.num_envs, base.device

    uid = torch.full((n,), -1, device=dev, dtype=torch.long)
    zeros = lambda: torch.zeros(n, device=dev)  # noqa: E731
    nans = lambda: torch.full((n,), float("nan"), device=dev)  # noqa: E731
    d0, dmin, dend, budget = zeros(), zeros(), nans(), zeros()
    air_steps, landings, speed_sum, moving_steps = zeros(), zeros(), zeros(), zeros()
    prev_air = torch.zeros((n, 2), device=dev)
    ready, bearing, fell, stable_end = zeros(), zeros(), zeros(), nans()
    travel_speed_sum, travel_steps, ready_elapsed = zeros(), zeros(), nans()
    # diagnostic-only failure attribution (columns 13+; the gate reads columns 0-12 only)
    near_steps, near_land, max_stable = zeros(), zeros(), zeros()
    near_fail = torch.zeros((n, len(BLOCKERS)), device=dev)
    near_ang, near_ang_xy, near_ang_z = zeros(), zeros(), zeros()
    racket_cmd = zeros()
    rows = []

    def flush(ids):
        for i in ids.tolist():
            if uid[i] >= 0 and moving_steps[i] > 0:
                rows.append(
                    (
                        d0[i].item(),
                        dmin[i].item(),
                        dend[i].item(),
                        budget[i].item(),
                        air_steps[i].item() / moving_steps[i].item(),
                        landings[i].item(),
                        speed_sum[i].item() / moving_steps[i].item(),
                        ready[i].item(),
                        fell[i].item(),
                        stable_end[i].item(),
                        bearing[i].item(),
                        (travel_speed_sum[i] / travel_steps[i].clamp_min(1)).item(),
                        ready_elapsed[i].item(),
                        near_steps[i].item(),
                        *near_fail[i].tolist(),
                        near_ang[i].item(),
                        near_ang_xy[i].item(),
                        near_ang_z[i].item(),
                        max_stable[i].item(),
                        near_land[i].item(),
                        racket_cmd[i].item(),
                    )
                )

    contract = base.contract
    sat_torque = torch.zeros((), device=dev)
    sat_clip = torch.zeros((), device=dev)
    sat_count = torch.zeros((), device=dev)
    obs = env.get_observations()
    for _ in range(s1b.EVAL_STEPS):
        with torch.inference_mode():
            action = actor.act(obs) if args.stochastic else actor.act_inference(obs)
            q_raw = contract.default_q + contract.scale * action
            clipped = (q_raw > contract.soft_upper) | (q_raw < contract.soft_lower)
            obs, _, dones, extras = env.step(action)
            torque_sat = base.robot.data.applied_torque.abs() >= 0.98 * base.rated_torque
            live = ((base.planned_commands > 0) & ~base.command_scored).float().unsqueeze(-1)
            sat_torque += (torque_sat.float() * live).sum()
            sat_clip += (clipped.float() * live).sum()
            sat_count += live.sum() * clipped.shape[1]
        died = dones.bool() & ~extras["time_outs"].bool()
        fell = torch.where(died & (uid >= 0), torch.ones_like(fell), fell)
        root = base.robot.data.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        dist = (root - base.stand_target).norm(dim=-1)
        active = (base.planned_commands > 0) & (base.issued_commands > 0)
        new = active & (base.command_uid != uid)
        flush(new.nonzero().flatten())
        uid[new] = base.command_uid[new]
        d0[new] = base.initial_distance[new]
        dmin[new] = dist[new]
        dend[new] = float("nan")
        budget[new] = base.command_budget[new]
        for buf in (air_steps, landings, speed_sum, moving_steps, ready, fell, travel_speed_sum, travel_steps):
            buf[new] = 0
        for buf in (near_steps, near_land, max_stable, near_fail, near_ang, near_ang_xy, near_ang_z, racket_cmd):
            buf[new] = 0
        rel = base.stand_target - root
        fwd = quat_apply(base.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3))[:, :2]
        ang = torch.atan2(fwd[:, 0] * rel[:, 1] - fwd[:, 1] * rel[:, 0], (fwd * rel).sum(-1)).abs()
        bearing[new] = torch.rad2deg(ang[new])
        stable_end[new] = float("nan")
        ready_elapsed[new] = float("nan")
        moving = active & ~base.command_scored & (base.clock <= base.deadline)
        support = base._foot_support()
        air = (~support).float()
        landed = (prev_air > 5) & support
        prev_air = torch.where(support, torch.zeros_like(prev_air), prev_air + 1)
        dmin = torch.where(moving, torch.minimum(dmin, dist), dmin)
        at_deadline = active & torch.isnan(dend) & (base.clock >= base.deadline)
        dend = torch.where(at_deadline, dist, dend)
        stable_end = torch.where(at_deadline, (base.stable_time >= s1b.STABLE_HOLD - 1e-6).float(), stable_end)
        ready = torch.where(active & (base.command_uid == uid), torch.maximum(ready, base.ready_seen.float()), ready)
        speed = base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        air_steps += moving * air.sum(-1)
        landings += moving * landed.float().sum(-1)
        speed_sum += moving * speed
        moving_steps += moving.float()
        traveling = moving & ~base.ready_seen
        travel_speed_sum += traveling * speed
        travel_steps += traveling.float()
        just_ready = active & (base.command_uid == uid) & base.ready_seen & torch.isnan(ready_elapsed)
        ready_elapsed = torch.where(just_ready, base.clock - base.command_issue, ready_elapsed)
        # which s1b.stable_now condition fails while inside the 0.2 m stable radius
        near = (moving & (dist <= s1b.STABLE_RADIUS + 1e-6)).float()
        w = base.robot.data.root_ang_vel_w
        w_norm = w.norm(dim=-1)
        upright = base.robot.data.projected_gravity_b[:, 2] <= -math.cos(s1b.STABLE_TILT)
        failing = torch.stack(
            (
                speed > s1b.STABLE_SPEED + 1e-6,
                w_norm > s1b.STABLE_ANG_SPEED + 1e-6,
                ~upright,
                ~support.any(-1),
                base._racket_on_ground(),
            ),
            -1,
        )
        near_steps += near
        near_fail += near.unsqueeze(-1) * failing.float()
        near_ang += near * w_norm
        near_ang_xy += near * w[:, :2].norm(dim=-1)
        near_ang_z += near * w[:, 2].abs()
        near_land += near * landed.float().sum(-1)
        max_stable = torch.where(moving, torch.maximum(max_stable, base.stable_time), max_stable)
        racket_cmd = torch.where(moving, torch.maximum(racket_cmd, base._racket_on_ground().float()), racket_cmd)
    flush(torch.arange(n, device=dev))
    table = torch.tensor(rows)
    result = s1b.summarize(table)

    def group(mask):
        x = table[mask]
        if len(x) == 0:
            return None
        tm = torch.isnan(x[:, 12]) | (x[:, 12] > s1b.TRAVEL_ELAPSED_MIN)
        return {
            "commands": len(x),
            "arrival": float(x[:, 7].mean()),
            "fall": float(x[:, 8].mean()),
            "deadline_stable": float(torch.nanmean(x[:, 9])),
            "travel_speed": float(x[tm, 11].mean()) if tm.any() else math.nan,
        }

    result["torque_saturation_rate"] = float(sat_torque / sat_count.clamp_min(1))
    result["target_clip_rate"] = float(sat_clip / sat_count.clamp_min(1))
    result["by_bearing"] = {
        name: group((table[:, 10] >= lo) & (table[:, 10] < hi))
        for lo, hi, name in ((0, 45, "front"), (45, 135, "side"), (135, 181, "back"))
    }
    bearing_bins = ((0, 45, "front"), (45, 135, "side"), (135, 181, "back"))
    distance_bins = ((0, 0.5), (0.5, 1.0), (1.0, 3.0))
    result["by_distance"] = {f"{lo}-{hi}m": group((table[:, 0] >= lo) & (table[:, 0] < hi)) for lo, hi in distance_bins}
    result["failure_breakdown"] = {
        "all": failure_breakdown(table, base.step_dt),
        "by_bearing": {
            name: failure_breakdown(table[(table[:, 10] >= lo) & (table[:, 10] < hi)], base.step_dt)
            for lo, hi, name in bearing_bins
        },
        "by_distance": {
            f"{lo}-{hi}m": failure_breakdown(table[(table[:, 0] >= lo) & (table[:, 0] < hi)], base.step_dt)
            for lo, hi in distance_bins
        },
    }
    result.update(
        checkpoint=os.path.abspath(args.checkpoint),
        seed=s1b.EVAL_SEED,
        num_envs=n,
        steps=s1b.EVAL_STEPS,
        policy="stochastic (diagnostic)" if args.stochastic else "deterministic mean",
        physics_dt=base.physics_dt,
        decimation=base.cfg.decimation,
    )
    a = result["acceptance"]
    print(
        f"[S1b] commands={result['commands']} travel={result['travel_speed']:.3f}>=0.55 "
        f"arrival={result['arrival_rate']:.2%}>=60% stable={result['deadline_stable_rate']:.2%}>=60% "
        f"fall={result['fall_rate']:.2%}<=2% -> {'PASS' if a['passed'] else 'FAIL'} {a}"
    )
    print(
        f"[S1b] torque saturation {result['torque_saturation_rate']:.2%}, "
        f"soft-limit clip {result['target_clip_rate']:.2%}; by bearing {result['by_bearing']}"
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"s1b_{os.path.splitext(os.path.basename(args.checkpoint))[0]}{'_stochastic' if args.stochastic else ''}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    fb = result["failure_breakdown"]["all"]
    print(
        f"[S1b] failures: arrived {fb['arrived']:.1%}, fell {fb['fell']:.1%}, "
        f"never within {s1b.STABLE_RADIUS} m {fb['never_near']:.1%}, near but unstable {fb['near_unstable']:.1%}; "
        f"racket touched ground in {fb['racket_touch']:.1%} of commands ({fb['racket_touch_not_fell']:.1%} without a fall); "
        f"top blocker among near-unstable {fb['unstable_top_blocker']}; "
        f"near |w| median {fb['near_ang_median']} (xy {fb['near_ang_xy_median']}, z {fb['near_ang_z_median']})"
    )
    print(f"[S1b] report: {out}")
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
