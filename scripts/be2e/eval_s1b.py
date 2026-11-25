"""Frozen S1b evaluation (+ optional upper-body recoil stress test) for T1 be2e policies.

Uses the exact frozen S1b scene, seed 42, 256 envs x 750 steps, deterministic mean,
and identical denominators to ``scripts/skill/eval_s1b.py``.

    python scripts/be2e/eval_s1b.py --headless --checkpoint logs/rsl_rl/t1_be2e/<run>/model_N.pt
    python scripts/be2e/eval_s1b.py --headless --recoil --checkpoint logs/rsl_rl/t1_be2e/<run>/model_N.pt
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default=None)
parser.add_argument("--recoil", action="store_true", help="Enable full-strength virtual swing recoil stress test.")
parser.add_argument(
    "--overshoot",
    type=float,
    default=None,
    help="PD target overshoot scale; defaults to the value recorded in the checkpoint's low-level contract.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.acceptance import evaluate_acceptance  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.motion_metrics import summarize_sprint_brake  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.skill import s1b  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eLocoPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eS1bEvalEnvCfg  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()


def main():
    env_cfg = T1Be2eS1bEvalEnvCfg()
    env_cfg.scene.num_envs = s1b.EVAL_NUM_ENVS
    env_cfg.seed = s1b.EVAL_SEED
    env_cfg.episode_length_s = s1b.EPISODE_LENGTH_S
    # Evaluate under the actuator-target contract the policy was trained with (eval-play never clips).
    contract_info = resolve_low_level_contract(args.checkpoint, target_overshoot_override=args.overshoot)
    env_cfg.action_target_overshoot_scale = float(contract_info["target_overshoot_scale"])
    if args.recoil:
        env_cfg.loco.recoil_env_fraction = 1.0
        env_cfg.loco.force_recoil_eval = True
    agent_cfg = Be2eLocoPPORunnerCfg()
    agent_cfg.seed = s1b.EVAL_SEED

    env = Be2eVecEnv(gym.make("T1-Be2e-S1bEval-v0", cfg=env_cfg))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
    init_s, min_s, max_s = per_joint_std_bounds(env.unwrapped.joint_names)
    runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy.eval()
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
    peak_speed, deadline_speed = zeros(), nans()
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
                        racket_cmd[i].item(),
                        peak_speed[i].item(),
                        deadline_speed[i].item(),
                    )
                )

    contract = base.contract
    sat_torque = torch.zeros((), device=dev)
    sat_clip = torch.zeros((), device=dev)
    sat_count = torch.zeros((), device=dev)
    obs = env.get_observations()
    for _ in range(s1b.EVAL_STEPS):
        with torch.inference_mode():
            action = actor.act_inference(obs)
            q_raw = contract.raw_joint_target(action)
            clipped = (q_raw > contract.target_upper) | (q_raw < contract.target_lower)
            obs, _, _, extras = env.step(action)
            torque_sat = base.robot.data.applied_torque.abs() >= 0.98 * base.rated_torque
            live = ((base.planned_commands > 0) & (~base.command_scored)).float().unsqueeze(-1)
            sat_torque += (torque_sat.float() * live).sum()
            sat_clip += (clipped.float() * live).sum()
            sat_count += live.sum() * clipped.shape[1]
        fell_now = extras["fallen"] & (extras["fallen_command_uid"] == uid) & (uid >= 0)
        fell = torch.where(fell_now, torch.ones_like(fell), fell)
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
        for buf in (
            air_steps,
            landings,
            speed_sum,
            moving_steps,
            ready,
            fell,
            travel_speed_sum,
            travel_steps,
            peak_speed,
            racket_cmd,
        ):
            buf[new] = 0
        deadline_speed[new] = float("nan")
        rel = base.stand_target - root
        fwd = quat_apply(base.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3))[:, :2]
        ang = torch.atan2(fwd[:, 0] * rel[:, 1] - fwd[:, 1] * rel[:, 0], (fwd * rel).sum(-1)).abs()
        bearing[new] = torch.rad2deg(ang[new])
        stable_end[new] = float("nan")
        ready_elapsed[new] = float("nan")
        moving = active & (~base.command_scored) & (base.clock <= base.deadline)
        support = base._foot_support()
        air = (~support).float()
        landed = (prev_air > 5) & support
        prev_air = torch.where(support, torch.zeros_like(prev_air), prev_air + 1)
        dmin = torch.where(moving, torch.minimum(dmin, dist), dmin)
        at_deadline = active & torch.isnan(dend) & (base.clock >= base.deadline)
        speed = base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        dend = torch.where(at_deadline, dist, dend)
        deadline_speed = torch.where(at_deadline, speed, deadline_speed)
        stable_end = torch.where(at_deadline, (base.stable_time >= s1b.STABLE_HOLD - 1e-6).float(), stable_end)
        ready = torch.where(active & (base.command_uid == uid), torch.maximum(ready, base.ready_seen.float()), ready)
        peak_speed = torch.where(moving, torch.maximum(peak_speed, speed), peak_speed)
        air_steps += moving * air.sum(-1)
        landings += moving * landed.float().sum(-1)
        speed_sum += moving * speed
        moving_steps += moving.float()
        traveling = moving & (~base.ready_seen)
        travel_speed_sum += traveling * speed
        travel_steps += traveling.float()
        just_ready = active & (base.command_uid == uid) & base.ready_seen & torch.isnan(ready_elapsed)
        ready_elapsed = torch.where(just_ready, base.clock - base.command_issue, ready_elapsed)
        racket_cmd = torch.where(moving, torch.maximum(racket_cmd, base._racket_on_ground().float()), racket_cmd)

    flush(torch.arange(n, device=dev))
    table = torch.tensor(rows)
    result = s1b.summarize(table[:, :13])
    result["sprint_brake"] = summarize_sprint_brake(table[:, 14:16], stop_speed=s1b.STABLE_SPEED)
    result["racket_touch_rate"] = float((table[:, 13] > 0.5).float().mean())
    result["torque_saturation_rate"] = float(sat_torque / sat_count.clamp_min(1))
    result["target_clip_rate"] = float(sat_clip / sat_count.clamp_min(1))
    result["target_overshoot_scale"] = env_cfg.action_target_overshoot_scale
    result["low_level_contract_source"] = contract_info["contract_source"]
    result["recoil_stress_test"] = bool(args.recoil)
    result["stage1_gate"] = evaluate_acceptance(
        "stage1_gate", result, target_overrides={"fall_1p5": 0.03} if args.recoil else None
    )
    tag = "S1b+Recoil" if args.recoil else "S1b"
    print(
        f"[{tag}] cmds={result['commands']} travel={result['travel_speed']:.3f} "
        f"arrival={result['arrival_rate']:.2%} stable={result['deadline_stable_rate']:.2%} "
        f"fall={result['fall_rate']:.2%} racket={result['racket_touch_rate']:.2%} "
        f"clip={result['target_clip_rate']:.2%} overshoot={env_cfg.action_target_overshoot_scale:g} "
        f"-> Stage1={'PASS' if result['stage1_gate']['passed'] else 'FAIL'}",
        flush=True,
    )
    suffix = "_recoil" if args.recoil else ""
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"s1b_{os.path.splitext(os.path.basename(args.checkpoint))[0]}{suffix}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{tag}] report: {out}")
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
