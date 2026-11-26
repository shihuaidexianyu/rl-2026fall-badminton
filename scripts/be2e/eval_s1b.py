"""Frozen S1b evaluation (+ optional upper-body recoil stress test) for T1 be2e policies.

Uses the exact frozen S1b scene, seed 42, 256 envs x 750 steps, deterministic mean,
and identical denominators to ``scripts/skill/eval_s1b.py``.

    python scripts/be2e/eval_s1b.py --headless --checkpoint logs/rsl_rl/t1_be2e/<run>/model_N.pt
    python scripts/be2e/eval_s1b.py --headless --recoil --checkpoint logs/rsl_rl/t1_be2e/<run>/model_N.pt
    python scripts/be2e/eval_s1b.py --headless --arm_sweep --checkpoint logs/rsl_rl/t1_be2e/<run>/model_N.pt
    python scripts/be2e/eval_s1b.py --headless --upper_sweep left_arm_head left_arm head --checkpoint X

``--arm_sweep`` (implied by ``--gate_key stage1_ready_gate``) reruns the same schedule after the plain pass with
the environment sweeping the right arm through screened poses in every episode (be2e/arm_sweep.py), so the
footwork is measured while the arm moves. The plain pass is unchanged: it draws nothing from the sweep.

``--upper_sweep GROUP...`` adds one more pass per group with the environment driving the left arm and/or head
(be2e/arm_sweep.py ``UPPER_SWEEP_GROUPS``) around their official default pose in every episode, while the policy
keeps its own right arm. A leg branch that still reads those joints can be tripped by them; one blind to them
(the ``upper_body`` split actor) only feels their physical reaction. Reported under ``upper_sweep/<group>``;
no gate reads them. Each pass reseeds the global RNG to the S1b seed, so every checkpoint starts it from the same
command schedule.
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
parser.add_argument(
    "--gate_key",
    choices=("stage1_gate", "stage1_ready_gate"),
    default="stage1_gate",
    help="Acceptance gate to evaluate ('stage1_ready_gate' adds the lifted right-arm ready check).",
)
parser.add_argument(
    "--arm_sweep",
    action="store_true",
    help="After the plain pass, rerun S1b with the environment sweeping the right arm in every episode "
    "(always on for 'stage1_ready_gate'); reported under 'arm_sweep'.",
)
parser.add_argument(
    "--upper_sweep",
    nargs="+",
    choices=("left_arm_head", "left_arm", "head"),
    default=(),
    help="Extra passes with the environment driving these upper-body joint groups (reported under 'upper_sweep').",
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
from badmintonlab_game.be2e.rewards import RACKET_READY_RIGHT_ARM  # noqa: E402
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

    sweep_pass = args.arm_sweep or args.gate_key == "stage1_ready_gate"
    if sweep_pass or args.upper_sweep:
        # Build the sweep machinery without taking over any arm: the plain pass keeps the frozen S1b RNG stream.
        env_cfg.arm_sweep.enabled = True
        env_cfg.arm_sweep.env_fraction = 0.0
        env_cfg.arm_sweep.force = False

    env = Be2eVecEnv(gym.make("T1-Be2e-S1bEval-v0", cfg=env_cfg))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
    init_s, min_s, max_s = per_joint_std_bounds(env.unwrapped.joint_names)
    runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy.eval()

    result = run_pass(env, actor, env.get_observations())
    if sweep_pass:
        # The plain pass stepped under inference mode, so the env buffers are inference tensors: reset there too.
        with torch.inference_mode():
            env.unwrapped.set_arm_sweep(force=True)
            obs, _ = env.reset()
        sweep = run_pass(env, actor, obs)
        result["arm_sweep"] = {key: sweep[key] for key in SWEEP_REPORT_KEYS}
        print(
            f"[S1b+ArmSweep] cmds={sweep['commands']} travel={sweep['travel_speed']:.3f} "
            f"arrival={sweep['arrival_rate']:.2%} stable={sweep['deadline_stable_rate']:.2%} "
            f"fall={sweep['fall_rate']:.2%} racket={sweep['racket_touch_rate']:.2%} "
            f"arm_rms={sweep['right_arm_ready_rms']:.3f} sweet_z={sweep['racket_sweet_z_mean']:.2f}m",
            flush=True,
        )
    if args.upper_sweep:
        base = env.unwrapped
        base.set_arm_sweep(force=False, env_fraction=0.0)
        result["upper_sweep"] = {}
        for group in args.upper_sweep:
            with torch.inference_mode():
                base.set_upper_sweep(group)
                torch.manual_seed(s1b.EVAL_SEED)
                obs, _ = env.reset()
            upper = run_pass(env, actor, obs)
            result["upper_sweep"][group] = {key: upper[key] for key in SWEEP_REPORT_KEYS}
            print(
                f"[S1b+UpperSweep:{group}] cmds={upper['commands']} travel={upper['travel_speed']:.3f} "
                f"arrival={upper['arrival_rate']:.2%} stable={upper['deadline_stable_rate']:.2%} "
                f"fall={upper['fall_rate']:.2%} racket={upper['racket_touch_rate']:.2%} "
                f"arm_rms={upper['right_arm_ready_rms']:.3f}",
                flush=True,
            )
        with torch.inference_mode():
            base.set_upper_sweep(None)
    result["target_overshoot_scale"] = env_cfg.action_target_overshoot_scale
    result["low_level_contract_source"] = contract_info["contract_source"]
    result["recoil_stress_test"] = bool(args.recoil)
    result[args.gate_key] = evaluate_acceptance(
        args.gate_key, result, target_overrides={"fall_1p5": 0.03} if args.recoil else None
    )
    tag = "S1b+Recoil" if args.recoil else "S1b"
    gate_label = "Stage1Ready" if args.gate_key == "stage1_ready_gate" else "Stage1"
    print(
        f"[{tag}] cmds={result['commands']} travel={result['travel_speed']:.3f} "
        f"arrival={result['arrival_rate']:.2%} stable={result['deadline_stable_rate']:.2%} "
        f"fall={result['fall_rate']:.2%} racket={result['racket_touch_rate']:.2%} "
        f"arm_rms={result['right_arm_ready_rms']:.3f} sweet_z={result['racket_sweet_z_mean']:.2f}m "
        f"clip={result['target_clip_rate']:.2%} overshoot={env_cfg.action_target_overshoot_scale:g} "
        f"-> {gate_label}={'PASS' if result[args.gate_key]['passed'] else 'FAIL'}",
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


SWEEP_REPORT_KEYS = (
    "commands",
    "travel_speed",
    "arrival_rate",
    "deadline_stable_rate",
    "fall_rate",
    "racket_touch_rate",
    "sprint_brake",
    "torque_saturation_rate",
    "target_clip_rate",
    "right_arm_ready_rms",
    "racket_sweet_z_mean",
)


def run_pass(env, actor, obs) -> dict:
    """Roll the frozen S1b schedule once (256 envs x 750 steps, deterministic mean) and summarize it."""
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
    ready_names = sorted(RACKET_READY_RIGHT_ARM)
    ready_ids = torch.tensor([base.joint_names.index(k) for k in ready_names], device=dev, dtype=torch.long)
    ready_q = torch.tensor([RACKET_READY_RIGHT_ARM[k] for k in ready_names], device=dev)
    arm_rms_sum = torch.zeros((), device=dev)
    sweet_z_sum = torch.zeros((), device=dev)
    arm_rms_count = torch.zeros((), device=dev)
    sat_torque = torch.zeros((), device=dev)
    sat_clip = torch.zeros((), device=dev)
    sat_count = torch.zeros((), device=dev)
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
            # Measure steady-state right-arm ready posture after the initial 0.5 s lift-up window from hanging spawn.
            settled = ((~base.fallen) & (base.clock >= 0.5)).float()
            arm_rms = (base.robot.data.joint_pos[:, ready_ids] - ready_q).square().mean(-1).sqrt()
            sweet_z = base.robot.data.body_link_pos_w[:, base.sweet_id, 2] - base.scene.env_origins[:, 2]
            arm_rms_sum += (arm_rms * settled).sum()
            sweet_z_sum += (sweet_z * settled).sum()
            arm_rms_count += settled.sum()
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
    result["right_arm_ready_rms"] = float(arm_rms_sum / arm_rms_count.clamp_min(1.0))
    result["racket_sweet_z_mean"] = float(sweet_z_sum / arm_rms_count.clamp_min(1.0))
    result["torque_saturation_rate"] = float(sat_torque / sat_count.clamp_min(1))
    result["target_clip_rate"] = float(sat_clip / sat_count.clamp_min(1))
    return result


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
