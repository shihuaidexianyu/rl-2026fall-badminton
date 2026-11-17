"""Generate actual fixed episodes and evaluate frozen actors in a separate process.

Formal evaluation uses ``--action_mode mean``. ``sample`` is an explicitly labelled
exploration diagnostic and never replaces the formal actor-mean result.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsl_rl"))

from isaaclab.app import AppLauncher  # noqa: E402

SUITES = ("commands", "serve", "receive_near", "receive_full")
DEFAULT_SAMPLES = {"commands": 640, "serve": 1024, "receive_near": 2048, "receive_full": 4096}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--suite", choices=SUITES, default=None)
parser.add_argument(
    "--stage", choices=("a0", "a1", "a2", "a_move", "a_move_swing"), default=None, help="Command-set curriculum."
)
parser.add_argument(
    "--reward_design",
    choices=("legacy", "r32_v1", "r33_discovery_v1", "r34_discovery_stability_v1"),
    default="legacy",
)
parser.add_argument("--height_tiers", type=float, nargs=3, default=None)
parser.add_argument("--eval_set", type=Path, default=None)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument(
    "--command_min_steps",
    type=int,
    default=None,
    help="Optional command-episode recovery audit: delay natural termination to at least this many control steps.",
)
parser.add_argument(
    "--complete_task",
    action="store_true",
    help="Evaluate the 4 s complete command task, including final 1 s hold and full-success gates.",
)
parser.add_argument("--output", type=Path)
parser.add_argument("--generate", action="store_true", help="Generate eval_set without loading a policy.")
parser.add_argument("--samples", type=int, default=None)
parser.add_argument("--seed", type=int, default=1007)
parser.add_argument(
    "--action_mode",
    choices=("mean", "sample"),
    default="mean",
    help="Formal actor-mean evaluation or a separately labelled fixed-seed sampling diagnostic.",
)
parser.add_argument(
    "--action_seed", type=int, default=1007, help="Independent noise-generator seed for --action_mode sample."
)
parser.add_argument(
    "--noise_scale",
    type=float,
    default=1.0,
    help="Counterfactual kappa in action=mean+kappa*std*epsilon; evaluation only, never a training change.",
)
parser.add_argument(
    "--kl_reference_checkpoint",
    type=Path,
    default=None,
    help="Optional reference checkpoint for post-hoc KL(N_reference || N_checkpoint) on visited observations.",
)
parser.add_argument(
    "--a_move_fast_path",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Explicit a_move physics fast path for equivalence checks; default False preserves formal evaluation.",
)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.suite is None or args.eval_set is None:
    parser.error("--suite and --eval_set are required")
args.samples = args.samples or (
    1024 if args.stage == "a_move_swing" and args.reward_design == "r32_v1" else DEFAULT_SAMPLES[args.suite]
)
if args.complete_task and args.suite != "commands":
    parser.error("--complete_task is only valid with --suite commands")
movement_task = args.stage in ("a_move", "a_move_swing")
if args.reward_design == "r32_v1" and not movement_task:
    parser.error("r32_v1 is only valid for movement command tasks")
if args.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1") and args.stage != "a_move":
    parser.error(f"{args.reward_design} is only valid with --stage a_move")
if args.a_move_fast_path and (args.suite != "commands" or args.stage != "a_move"):
    parser.error("--a_move_fast_path is only valid with --suite commands --stage a_move")
if args.height_tiers is not None and not (args.reward_design == "r32_v1" and args.stage == "a_move_swing"):
    parser.error("--height_tiers is only valid for r32_v1 mixed evaluation")
if movement_task:
    if args.command_min_steps not in (None, 300):
        parser.error("Movement tasks use exactly 300 control steps; do not override --command_min_steps")
    args.complete_task = True
    args.command_min_steps = 300
elif args.complete_task:
    if args.command_min_steps not in (None, 200):
        parser.error("--complete_task uses exactly 200 control steps; do not override --command_min_steps")
    args.command_min_steps = 200
if args.samples <= 0 or args.num_envs <= 0:
    parser.error("--samples and --num_envs must be positive")
if not math.isfinite(args.noise_scale) or args.noise_scale <= 0:
    parser.error("--noise_scale must be finite and positive")
if args.noise_scale != 1.0 and args.action_mode != "sample":
    parser.error("--noise_scale is only valid with --action_mode sample")
if args.command_min_steps is not None and args.command_min_steps <= 0:
    parser.error("--command_min_steps must be positive")
if args.command_min_steps is not None and args.suite != "commands":
    parser.error("--command_min_steps is only valid with --suite commands")
if args.suite == "commands" and args.stage is None:
    parser.error("--suite commands requires --stage a0|a1|a2|a_move|a_move_swing")
if not args.generate and (args.checkpoint is None or args.output is None):
    parser.error("Evaluation requires --checkpoint and --output")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game import command_player_cfg  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import CommandTrainEnvCfg  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.training_env import (  # noqa: E402
    CAUSES,
    DualAgentBadmintonTrainEnvCfg,
)
from export_policy import build, gaussian_kl_reference_to_current, generate_indexed_action_noise, load  # noqa: E402
from tensordict import TensorDict  # noqa: E402

CAUSE_INDEX = {name: index for index, name in enumerate(CAUSES)}
RESET_KEYS_REAL = (
    "shuttle_root",
    "is_feed",
    "idle_left",
    "held_velocity",
    "feed_landing_pred",
    "next_hitter",
    "last_hitter",
    "robot_0_root",
    "robot_0_joint_pos",
    "robot_0_joint_vel",
    "robot_1_root",
    "robot_1_joint_pos",
    "robot_1_joint_vel",
)
RESET_KEYS_COMMANDS = (
    "active",
    "target_center",
    "target_normal",
    "normal_speed",
    "stand_target",
    "target_time_s",
    "episode_end",
) + RESET_KEYS_REAL[7:]


def make_env(suite, stage=None):
    if suite == "commands":
        cfg = CommandTrainEnvCfg()
        cfg.stage = stage
        cfg.reward_design = args.reward_design
        cfg.a_move_fast_path = args.a_move_fast_path
        cfg.complete_task = args.complete_task
        if args.complete_task:
            cfg.aux_episode_steps = (300, 300) if movement_task else (200, 200)
        if args.reward_design == "r32_v1":
            cfg.movement_target_time_s = (2.5, 3.0)
            if args.height_tiers is not None:
                cfg.movement_height_tiers_m = tuple(args.height_tiers)
        task = "BadmintonLab-Game-Command-Train"
    else:
        cfg = DualAgentBadmintonTrainEnvCfg()
        cfg.stage = suite
        cfg.feed_probability = 0.0 if suite == "serve" else 1.0
        task = "BadmintonLab-Game-Play-Train"
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    return gym.make(task, cfg=cfg)


def cpu_sample(sample):
    return {key: value.detach().cpu().clone() for key, value in sample.items()}


def concat_samples(chunks):
    return {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}


def select_samples(samples, indices):
    return {key: value[indices] for key, value in samples.items()}


def quantiles(values):
    array = np.asarray([value for value in values if value is not None and math.isfinite(value)], dtype=float)
    if not len(array):
        return {"Count": 0, "median": None, "p90": None, "min": None, "max": None}
    return {
        "Count": int(len(array)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.9)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def analyze_plans(samples, cfg, serve):
    position = samples["shuttle_root"][:, :3]
    velocity = samples["held_velocity"]
    robot_xy = samples["robot_0_root"][:, :2]
    ok, strike, flight, incoming, dv, slack, reason = command_player_cfg.plan_return(
        position,
        velocity,
        robot_xy,
        float(cfg.shuttle_drag_k) / float(cfg.shuttle_mass),
        float(cfg.gravity_z),
        serve,
    )
    normal, speed = command_player_cfg.command_vector(dv, incoming, "racket")
    speed = speed[:, 0]
    executable = ok & (speed >= 1.0) & (speed <= 4.0)
    center = strike - 0.03 * normal
    stand = command_player_cfg._stand_for(strike)
    distance = (stand - robot_xy).norm(dim=-1)
    near = (
        executable
        & (strike[:, 2] >= 0.85)
        & (strike[:, 2] <= 1.20)
        & (flight >= 0.8)
        & (flight <= 1.5)
        & (distance <= 0.5)
        & (slack >= 0.15)
    )
    return {
        "plan_ok": executable,
        "plan_reason": reason,
        "plan_strike": strike,
        "plan_racket_target": center,
        "plan_normal": normal,
        "plan_speed": speed,
        "plan_flight_time_s": flight,
        "plan_slack_s": slack,
        "plan_stand_distance_m": distance,
        "near_eligible": near,
    }


def plan_statistics(samples):
    valid = samples["plan_ok"].numpy().astype(bool)
    result = {"valid_fraction": float(valid.mean()), "Count": int(len(valid))}
    for name in ("plan_speed", "plan_flight_time_s", "plan_slack_s", "plan_stand_distance_m"):
        result[name] = quantiles(samples[name].numpy()[valid])
    for name in ("plan_racket_target", "plan_normal"):
        vectors = samples[name].numpy()[valid]
        result[name] = {axis: quantiles(vectors[:, index]) for index, axis in enumerate(("x", "y", "z"))}
    result["near_eligible_fraction"] = float(samples["near_eligible"].float().mean())
    return result


def save_eval_set(samples, suite, stage, path, generation=None):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite fixed evaluation set: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "suite": suite,
        "stage": stage,
        "reward_design": args.reward_design,
        "seed": args.seed,
        "created": datetime.now().isoformat(),
        "samples": {key: value.cpu() for key, value in samples.items()},
    }
    if generation is not None:
        payload["generation"] = generation
        print(f"[GENERATION] {json.dumps(generation)}", flush=True)
    if "plan_ok" in samples:
        payload["plan_statistics"] = plan_statistics(samples)
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"[EVAL SET] {path}; samples={len(next(iter(samples.values())))}; sha256={digest}", flush=True)
    if "plan_ok" in samples:
        print(f"[PLAN] {json.dumps(payload['plan_statistics'])}", flush=True)


def generate_r32_mixed_commands(env, path):
    """512 move-only + 384 direction/height-balanced swings + 128 stand controls."""
    if args.samples != 1024:
        raise ValueError("The formal r32_v1 mixed set has exactly 1024 samples")
    move_only_count, active_count, stand_count = 512, 384, 128
    chunks = []
    for start in range(0, args.samples, args.num_envs):
        count = min(args.num_envs, args.samples - start)
        indices = torch.arange(start, start + count, device=env.unwrapped.device)
        move_only = indices < move_only_count
        active = (indices >= move_only_count) & (indices < move_only_count + active_count)
        moving = move_only | active
        local_active = (indices - move_only_count).clamp_min(0)
        direction = torch.where(active, local_active % 4, indices % 4)
        direction = torch.where(moving, direction, torch.full_like(direction, -1))
        replicate = torch.where(move_only, indices // 4, local_active // 12)
        distance_level = (replicate % 16).float() / 15.0
        distance = torch.where(moving, 0.4 + 0.4 * distance_level, torch.zeros_like(distance_level))
        height_tier = torch.where(active, (local_active // 4) % 3, torch.full_like(indices, -1))
        target_step = torch.where(active, 125 + local_active % 26, torch.zeros_like(indices))
        env.unwrapped.command_design = {
            "moving": moving,
            "active": active,
            "serve": torch.zeros_like(active),
            "direction": direction,
            "distance": distance,
            "height_tier": height_tier,
            "target_step": target_step,
        }
        env.reset()
        chunks.append(cpu_sample(env.unwrapped.capture_eval_samples()))
        print(f"[GENERATE] r32 mixed {start + count}/{args.samples}", flush=True)
    samples = concat_samples(chunks)
    assert int(samples["active"].sum()) == active_count
    assert int((samples["movement_distance"] > 0).sum()) == move_only_count + active_count
    for direction in range(4):
        assert int(((samples["movement_direction"] == direction) & ~samples["active"]).sum()) == 128
        for tier in range(3):
            selected = (
                samples["active"]
                & (samples["movement_direction"] == direction)
                & (samples["swing_height_tier"] == tier)
            )
            assert int(selected.sum()) == 32
    generation = {
        "move_only_Count": move_only_count,
        "move_swing_Count": active_count,
        "stand_Count": stand_count,
        "move_only_per_direction": [128] * 4,
        "move_swing_per_direction_height": 32,
        "direction_order": ["forward", "backward", "left", "right"],
        "racket_height_tiers_m": list(env.unwrapped.cfg.movement_height_tiers_m),
        "training_distribution": "50% move-only, 40% move-swing, 10% stand",
        "evaluation_distribution": "512 move-only, 384 move-swing, 128 stand",
        "target_step_balanced_inclusive": [125, 150],
    }
    save_eval_set(samples, "commands", args.stage, path, generation)


def generate_movement_commands(env, path):
    if args.reward_design == "r32_v1" and args.stage == "a_move_swing":
        return generate_r32_mixed_commands(env, path)
    stand_count = (
        0
        if args.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1")
        else (128 if args.samples >= 640 else max(1, args.samples // 5))
    )
    moving_count = args.samples - stand_count
    if moving_count % 4:
        raise ValueError("Movement fixed set requires the moving sample Count to be divisible by four")
    chunks = []
    for start in range(0, args.samples, args.num_envs):
        count = min(args.num_envs, args.samples - start)
        indices = torch.arange(start, start + count, device=env.unwrapped.device)
        moving = indices < moving_count
        active = moving & (args.stage == "a_move_swing")
        direction = torch.where(moving, indices % 4, torch.full_like(indices, -1))
        distance_level = ((indices // 4) % 16).float() / 15.0
        distance = torch.where(moving, 0.4 + 0.4 * distance_level, torch.zeros_like(distance_level))
        height_tier = torch.where(active, (indices // 4) % 3, torch.full_like(indices, -1))
        env.unwrapped.command_design = {
            "moving": moving,
            "active": active,
            "serve": torch.zeros_like(active),
            "direction": direction,
            "distance": distance,
            "height_tier": height_tier,
        }
        env.reset()
        chunks.append(cpu_sample(env.unwrapped.capture_eval_samples()))
        print(f"[GENERATE] {args.stage} {start + count}/{args.samples}", flush=True)
    samples = concat_samples(chunks)
    assert int(samples["movement_distance"].gt(0).sum()) == moving_count
    assert int(samples["active"].sum()) == (moving_count if args.stage == "a_move_swing" else 0)
    counts = [int((samples["movement_direction"] == index).sum()) for index in range(4)]
    assert counts == [moving_count // 4] * 4
    generation = {
        "moving_Count": moving_count,
        "stand_Count": stand_count,
        "moving_per_direction": counts,
        "active_swing_Count": int(samples["active"].sum()),
        "direction_order": ["forward", "backward", "left", "right"],
        "candidate_racket_height_tiers_m": [0.6, 0.9, 1.2],
        "height_tiers_are_pending_physical_reachability_freezing": args.stage == "a_move_swing",
    }
    save_eval_set(samples, "commands", args.stage, path, generation)


def generate_commands(env, path):
    if movement_task:
        return generate_movement_commands(env, path)
    stand_count = 128 if args.samples >= 640 else max(1, args.samples // 5)
    active_count = args.samples - stand_count
    chunks = []
    for start in range(0, args.samples, args.num_envs):
        count = min(args.num_envs, args.samples - start)
        indices = torch.arange(start, start + count, device=env.unwrapped.device)
        active = indices < active_count
        if args.stage == "a2":
            serve = active.clone()
        elif args.stage == "a1":
            serve = active & ((indices % 2) == 0)
        else:
            serve = torch.zeros_like(active)
        env.unwrapped.command_design = {"active": active, "serve": serve}
        env.reset()
        chunks.append(cpu_sample(env.unwrapped.capture_eval_samples()))
        print(f"[GENERATE] commands {start + count}/{args.samples}", flush=True)
    samples = concat_samples(chunks)
    assert int(samples["active"].sum()) == active_count
    save_eval_set(samples, "commands", args.stage, path)


def generate_real(env, path):
    chunks = []
    accepted = 0
    batches = 0
    plan_ok_count = 0
    near_count = 0
    max_batches = 500 if args.suite == "receive_near" else math.ceil(args.samples / args.num_envs)
    while accepted < args.samples and batches < max_batches:
        env.reset()
        sample = cpu_sample(env.unwrapped.capture_eval_samples())
        sample.update(
            {key: value.cpu() for key, value in analyze_plans(sample, env.unwrapped.cfg, args.suite == "serve").items()}
        )
        batches += 1
        plan_ok_count += int(sample["plan_ok"].sum())
        near_count += int(sample["near_eligible"].sum())
        if args.suite == "serve" and not bool(sample["plan_ok"].all()):
            failed = args.eval_set.with_suffix(".failed.pt")
            save_eval_set(sample, args.suite, None, failed)
            raise RuntimeError(f"Default official serve has invalid executable plans; saved {failed}")
        if args.suite == "receive_near":
            sample = select_samples(sample, sample["near_eligible"].nonzero(as_tuple=False).flatten())
        if len(next(iter(sample.values()))):
            chunks.append(sample)
            accepted += len(next(iter(sample.values())))
        print(
            f"[GENERATE] {args.suite} accepted={accepted}/{args.samples}, batches={batches}, "
            f"batch_near={float(sample['near_eligible'].float().mean()) if len(next(iter(sample.values()))) else 0.0:.3f}",
            flush=True,
        )
    if accepted < args.samples:
        raise RuntimeError(f"Only generated {accepted}/{args.samples} eligible samples after {batches} batches")
    samples = concat_samples(chunks)
    samples = select_samples(samples, torch.arange(args.samples))
    candidate_count = batches * args.num_envs
    generation = {
        "candidate_Count": candidate_count,
        "batches": batches,
        "plan_ok_Count": plan_ok_count,
        "plan_ok_fraction": plan_ok_count / candidate_count,
        "near_eligible_Count": near_count,
        "near_eligible_fraction": near_count / candidate_count,
        "selected_Count": args.samples,
        "selection": "near_eligible" if args.suite == "receive_near" else "unfiltered",
    }
    save_eval_set(samples, args.suite, None, path, generation)


def python_value(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    return value


def drain_records(base, episodes, contacts, sample_offset):
    # Contacts are drained before marking episode completion, because the final
    # contact measurement can settle in the same control step as the end.
    for record in base.pop_eval_contacts() if hasattr(base, "pop_eval_contacts") else []:
        ids = record["env_ids"].tolist()
        for row, env_id in enumerate(ids):
            if env_id in episodes:
                continue
            item = {key: python_value(value[row]) for key, value in record.items() if key != "env_ids"}
            item["sample_index"] = sample_offset + env_id
            contacts.append(item)
    for record in base.pop_eval_episodes():
        ids = record["env_ids"].tolist()
        for row, env_id in enumerate(ids):
            if env_id in episodes:
                continue
            item = {key: python_value(value[row]) for key, value in record.items() if key != "env_ids"}
            item["sample_index"] = sample_offset + env_id
            episodes[env_id] = item


def write_csv(path, rows, default_fields):
    fields = list(default_fields)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()}
            )


def rate(rows, key, predicate=None):
    selected = [row for row in rows if predicate is None or predicate(row)]
    return {
        "Count": len(selected),
        "rate": float(sum(bool(row[key]) for row in selected) / len(selected)) if selected else None,
    }


def outcome(rows, predicate):
    successes = sum(bool(predicate(row)) for row in rows)
    return {
        "Count": len(rows),
        "success_Count": successes,
        "rate": float(successes / len(rows)) if rows else None,
    }


def speed_bands(active, complete_task):
    if not active:
        return {}
    result = {}
    bands = ((0.5, 0.8), (0.8, 1.1), (1.1, 1.5))
    for index, (low, high) in enumerate(bands):
        rows = [
            row
            for row in active
            if low <= row["normal_speed"] < high or (index == len(bands) - 1 and row["normal_speed"] == high)
        ]
        item = {"target_swing": outcome(rows, lambda row: row["target_swing"])}
        if complete_task:
            item["full_success"] = outcome(rows, lambda row: row["full_success"])
        result[f"{low:.1f}-{high:.1f}_mps"] = item
    return result


def swing_timing_statistics(active):
    """Aligned target-time curves; the target event itself is never replaced by a peak."""
    if not active or "reward_total" not in active[0]:
        return {}
    curves = []
    for column in range(31):
        times = [row["swing_time_left_s"][column] for row in active]
        actual = [row["swing_actual_normal_speed_mps"][column] for row in active]
        command = [row["swing_command_normal_speed_mps"][column] for row in active]
        curves.append(
            {
                "column": column - 15,
                "time_left_s": quantiles(times),
                "actual_normal_speed_mps": quantiles(actual),
                "command_normal_speed_mps": quantiles(command),
            }
        )
    peak_errors, peak_speeds = [], []
    for row in active:
        times = np.asarray(row["swing_time_left_s"], dtype=float)
        speeds = np.asarray(row["swing_actual_normal_speed_mps"], dtype=float)
        valid = np.isfinite(times) & np.isfinite(speeds)
        if valid.any():
            index = int(np.argmax(np.where(valid, speeds, -np.inf)))
            peak_errors.append(float(-times[index]))
            peak_speeds.append(float(speeds[index]))
    return {
        "target_relative_curve": curves,
        "peak_minus_target_time_s": quantiles(peak_errors),
        "peak_actual_normal_speed_mps": quantiles(peak_speeds),
        "peak_is_diagnostic_not_target_success": True,
    }


def movement_statistics(episodes):
    moving = [row for row in episodes if row["target_distance_m"] > 0]
    stand = [row for row in episodes if row["target_distance_m"] == 0]

    def block(rows):
        arrived = [row for row in rows if row["arrival"]]
        active = [row for row in rows if row["active"]]
        result = {
            "arrival_5s": outcome(rows, lambda row: row["arrival"]),
            "arrival_time_s": quantiles([row["arrival_time_s"] for row in arrived]),
            "at_target_final": outcome(rows, lambda row: row["at_target"]),
            "hold": outcome(rows, lambda row: row["hold"]),
            "no_severe_fall": outcome(rows, lambda row: not row["severe_fall"]),
            "full_success": outcome(rows, lambda row: row["full_success"]),
            "root_displacement_m": quantiles([row["root_displacement_m"] for row in rows]),
            "root_delta_x_m": quantiles([row["root_delta_x_m"] for row in rows]),
            "root_delta_y_m": quantiles([row["root_delta_y_m"] for row in rows]),
            "signed_target_progress_m": quantiles([row["signed_target_progress_m"] for row in rows]),
            "distance_reduction_m": quantiles(
                [row["target_distance_m"] - row["hold_final_position_error_m"] for row in rows]
            ),
            "final_stand_distance_m": quantiles([row["hold_final_position_error_m"] for row in rows]),
            "min_stand_distance_m": quantiles([row["min_stand_distance_m"] for row in rows]),
        }
        if rows and args.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1"):
            result.update(
                {
                    "b_max_m": quantiles([row["b_max_m"] for row in rows]),
                    "max_valid_root_reduction_m": quantiles([row["max_valid_root_reduction_m"] for row in rows]),
                    "b01": outcome(rows, lambda row: row["b_max_m"] >= 0.10),
                    "b02": outcome(rows, lambda row: row["b_max_m"] >= 0.20),
                    "first_b01_time_s": quantiles([row["first_b01_time_s"] for row in rows]),
                    "first_b02_time_s": quantiles([row["first_b02_time_s"] for row in rows]),
                    "left_foot_max_z_m": quantiles([row["left_foot_max_z_m"] for row in rows]),
                    "right_foot_max_z_m": quantiles([row["right_foot_max_z_m"] for row in rows]),
                    "steps": quantiles([row["steps"] for row in rows]),
                    "severe_fall": outcome(rows, lambda row: row["severe_fall"]),
                }
            )
        if rows and args.reward_design == "r34_discovery_stability_v1":
            result.update(
                {
                    "final_linear_speed_mps": quantiles([row["hold_final_linear_speed_mps"] for row in rows]),
                    "final_angular_speed_radps": quantiles([row["hold_final_angular_speed_radps"] for row in rows]),
                    "final_lean_angle_deg": quantiles([row["hold_final_lean_angle_deg"] for row in rows]),
                    "final_root_height_m": quantiles([row["hold_final_root_height_m"] for row in rows]),
                }
            )
        if rows and "reward_total" in rows[0]:
            result["reward_total"] = quantiles([row["reward_total"] for row in rows])
            result["reward_components"] = {
                key: quantiles([row[key] for row in rows])
                for key in sorted(rows[0])
                if key.startswith(("reward_r32_", "reward_r33_", "reward_r34_"))
            }
        if active:
            result["target_swing"] = outcome(active, lambda row: row["target_swing"])
            result["actual_command_speed_ratio"] = quantiles(
                [
                    row["target_actual_normal_speed_mps"] / row["target_command_normal_speed_mps"]
                    for row in active
                    if row["target_command_normal_speed_mps"] > 0
                ]
            )
            if "strict_target_swing" in active[0]:
                result["strict_target_swing"] = outcome(active, lambda row: row["strict_target_swing"])
                result["stand_at_target_time"] = outcome(active, lambda row: row["stand_position_m"] <= 0.15)
                result["stand_position_at_target_time_m"] = quantiles([row["stand_position_m"] for row in active])
                result["directed_plane_angle_deg"] = quantiles([row["directed_plane_angle_deg"] for row in active])
            if "reward_total" in active[0]:
                result["swing_without_stand"] = outcome(active, lambda row: row["target_swing"])
                result["J_swing"] = outcome(active, lambda row: row["strict_target_swing"])
            result["signed_actual_normal_speed_mps"] = quantiles(
                [row["target_actual_normal_speed_mps"] for row in active]
            )
            result["command_normal_speed_mps"] = quantiles([row["target_command_normal_speed_mps"] for row in active])
            result["signed_normal_speed_error_mps"] = quantiles(
                [row["target_actual_normal_speed_mps"] - row["target_command_normal_speed_mps"] for row in active]
            )
        return result

    result = {
        "moving": block(moving),
        "move_only": block([row for row in moving if not row["active"]]),
        "move_swing": block([row for row in moving if row["active"]]),
        "stand": block(stand),
        "directions": {
            name: block([row for row in moving if int(row["movement_direction"]) == index])
            for index, name in enumerate(("forward", "backward", "left", "right"))
        },
    }
    active = [row for row in moving if row["active"]]
    if active:
        result["heights"] = {
            name: block([row for row in active if int(row["swing_height_tier"]) == index])
            for index, name in enumerate(("low", "medium", "high"))
        }
        result["direction_heights"] = {
            f"{direction}/{height}": block(
                [
                    row
                    for row in active
                    if int(row["movement_direction"]) == direction_index
                    and int(row["swing_height_tier"]) == height_index
                ]
            )
            for direction_index, direction in enumerate(("forward", "backward", "left", "right"))
            for height_index, height in enumerate(("low", "medium", "high"))
        }
        result["swing_timing"] = swing_timing_statistics(active)
    return result


def summarize(suite, stage, episodes, contacts):
    result = {"episode_Count": len(episodes), "contact_Count": len(contacts)}
    if suite == "commands":
        active = [row for row in episodes if row["active"]]
        stand = [row for row in episodes if (row["target_distance_m"] == 0 if movement_task else not row["active"])]
        result.update(
            {
                "active_Count": len(active),
                "stand_Count": len(stand),
                # Historical joint = target-time swing and no severe fall. The
                # complete task reports its three components separately below.
                "joint_completion": rate(active, "joint"),
                "no_severe_fall": rate(episodes, "severe_fall"),
                "stand_no_severe_fall": rate(stand, "severe_fall"),
                "completion_once": rate(active, "completion_count", lambda row: True),
                "target_swing": outcome(active, lambda row: row["target_swing"]),
                "signed_normal_speed": {
                    name: quantiles([row.get(name) for row in active])
                    for name in (
                        "target_actual_normal_speed_mps",
                        "target_command_normal_speed_mps",
                    )
                },
                "errors": {
                    name: quantiles([row.get(name) for row in active])
                    for name in (
                        "normal_position_m",
                        "tangent_y_position_m",
                        "tangent_z_position_m",
                        "signed_normal_position_m",
                        "signed_tangent_y_position_m",
                        "signed_tangent_z_position_m",
                        "plane_angle_deg",
                        "directed_plane_angle_deg",
                        "normal_velocity_mps",
                        "signed_normal_velocity_error_mps",
                        "tangent_velocity_mps",
                    )
                },
            }
        )
        for key in ("no_severe_fall", "stand_no_severe_fall"):
            value = result[key]["rate"]
            result[key]["rate"] = None if value is None else 1.0 - value
        result["completion_once"]["rate"] = (
            float(sum(row["completion_count"] == 1 for row in active) / len(active)) if active else None
        )
        if stage == "a0":
            result["speed_bands"] = speed_bands(active, args.complete_task)
        if movement_task:
            result["movement"] = movement_statistics(episodes)
            moving = result["movement"]["moving"]
            if args.reward_design in ("r33_discovery_v1", "r34_discovery_stability_v1"):
                directions = result["movement"]["directions"]
                covered = [name for name, item in directions.items() if item["b01"]["success_Count"] > 0]
                b01_count = moving["b01"]["success_Count"]
                result["r33_discovery_evidence"] = {
                    "action_mode": args.action_mode,
                    "b01_Count": b01_count,
                    "b01_directions_covered": covered,
                    "b01_direction_Count": len(covered),
                    "direction_b_max_p90_m": {name: item["b_max_m"]["p90"] for name, item in directions.items()},
                    "sample64_count_coverage_rule_passed": (
                        args.action_mode == "sample" and len(episodes) == 64 and b01_count >= 8 and len(covered) >= 2
                    ),
                    "direction_p90_source_increase_rule_requires_source_comparison": True,
                    "rapid_end_at_most_0p3s_without_b01": outcome(
                        [row for row in episodes if row["target_distance_m"] > 0],
                        lambda row: row["steps"] <= 15 and row["b_max_m"] < 0.10,
                    ),
                    "no_fall_rate_is_not_a_continuation_gate": True,
                }
                if args.reward_design == "r34_discovery_stability_v1":
                    b02_count = moving["b02"]["success_Count"]
                    arrival_count = moving["arrival_5s"]["success_Count"]
                    hold_count = moving["hold"]["success_Count"]
                    left_no_fall_count = directions["left"]["no_severe_fall"]["success_Count"]
                    applicable = args.action_mode == "mean" and len(episodes) == 64
                    movement_checks = {
                        "b01_at_least_53": b01_count >= 53,
                        "b02_at_least_48": b02_count >= 48,
                        "arrival_at_least_38": arrival_count >= 38,
                    }
                    stability_checks = {
                        "hold_at_least_16_from_baseline_10": hold_count >= 16,
                        "left_no_fall_at_least_4_from_baseline_0": left_no_fall_count >= 4,
                    }
                    result["r34_stability_evidence"] = {
                        "action_mode": args.action_mode,
                        "b01_Count": b01_count,
                        "b02_Count": b02_count,
                        "arrival_Count": arrival_count,
                        "hold_Count": hold_count,
                        "left_no_severe_fall_Count": left_no_fall_count,
                        "continuation_rule_applicable": applicable,
                        "movement_checks": movement_checks,
                        "stability_checks_either_suffices": stability_checks,
                        "continuation_10_updates_permitted": applicable
                        and all(movement_checks.values())
                        and any(stability_checks.values()),
                        "conservative_regression_64_mean": (
                            (b01_count < 48 or arrival_count < 32) if applicable else None
                        ),
                        "no_fall_rate_is_not_an_additional_continuation_gate": True,
                    }
                return result
            direction_medians = {
                name: item["distance_reduction_m"]["median"] for name, item in result["movement"]["directions"].items()
            }
            result["r32_next_stage_evidence"] = {
                "direction_distance_reduction_median_m": direction_medians,
                "all_episode_no_severe_fall": result["no_severe_fall"],
                "movement_gate_without_geometry": all(
                    value is not None and value >= 0.30 for value in direction_medians.values()
                )
                and result["no_severe_fall"]["rate"] >= 0.90,
                "three_height_geometry_must_be_checked_separately": True,
            }
            if stage == "a_move":
                result["thresholds"] = {
                    "arrival_5s": 0.80,
                    "each_direction_arrival_5s": 0.70,
                    "hold": 0.70,
                    "no_severe_fall": 0.95,
                }
                result["passes"] = {
                    "arrival_5s": moving["arrival_5s"]["rate"] >= 0.80,
                    "each_direction_arrival_5s": all(
                        item["arrival_5s"]["rate"] >= 0.70 for item in result["movement"]["directions"].values()
                    ),
                    "hold": moving["hold"]["rate"] >= 0.70,
                    "no_severe_fall": result["no_severe_fall"]["rate"] >= 0.95,
                }
            else:
                # The 384 active episodes, not the mixed total reward, gate real-ball entry.
                active_movement = result["movement"]["move_swing"]
                result["thresholds"] = {
                    "full_success": 0.30,
                    "no_severe_fall": 0.95,
                    "each_direction_height_success_Count": 3,
                }
                result["passes"] = {
                    "full_success": active_movement["full_success"]["rate"] is not None
                    and active_movement["full_success"]["rate"] >= 0.30,
                    "no_severe_fall": active_movement["no_severe_fall"]["rate"] is not None
                    and active_movement["no_severe_fall"]["rate"] >= 0.95,
                    "each_direction_height_full_success": all(
                        item["full_success"]["Count"] == 32 and item["full_success"]["success_Count"] >= 3
                        for item in result["movement"]["direction_heights"].values()
                    ),
                }
            result["all_passed"] = all(result["passes"].values())
            return result
        joint_threshold = {"a0": 0.50, "a1": 0.60, "a2": 0.70}[stage]
        if args.complete_task:
            hold_rows = [row for row in episodes if row["hold"]]
            result.update(
                {
                    "active_hold": outcome(active, lambda row: row["hold"]),
                    "stand_hold": outcome(stand, lambda row: row["hold"]),
                    "active_no_severe_fall": outcome(active, lambda row: not row["severe_fall"]),
                    "stand_no_severe_fall": outcome(stand, lambda row: not row["severe_fall"]),
                    "full_success": outcome(active, lambda row: row["full_success"]),
                    "hold_reward_once_given_hold": outcome(hold_rows, lambda row: row["hold_count"] == 1),
                    "no_hold_reward_without_hold": outcome(
                        [row for row in episodes if not row["hold"]], lambda row: row["hold_count"] == 0
                    ),
                    "stand_no_swing_completion": outcome(stand, lambda row: row["completion_count"] == 0),
                    "hold_streak": {
                        "active": quantiles([row["hold_streak"] for row in active]),
                        "stand": quantiles([row["hold_streak"] for row in stand]),
                    },
                    "hold_final_metrics": {
                        name: quantiles([row[f"hold_final_{name}"] for row in episodes])
                        for name in (
                            "position_error_m",
                            "linear_speed_mps",
                            "angular_speed_radps",
                            "lean_angle_deg",
                            "root_height_m",
                        )
                    },
                }
            )
            result["thresholds"] = {
                "target_swing": joint_threshold,
                "active_hold": 0.95,
                "stand_hold": 0.95,
                "active_no_severe_fall": 0.95,
                "stand_no_severe_fall": 0.95,
                "full_success": joint_threshold,
            }
            result["passes"] = {
                name: result[name]["rate"] >= threshold for name, threshold in result["thresholds"].items()
            }
        else:
            result["thresholds"] = {"joint_completion": joint_threshold, "no_severe_fall": 0.95}
            result["passes"] = {
                "joint_completion": result["joint_completion"]["rate"] >= joint_threshold,
                "no_severe_fall": result["no_severe_fall"]["rate"] >= 0.95,
            }
    else:
        result.update(
            {
                "legal_touch": rate(episodes, "legal_touch"),
                "legal_return": rate(episodes, "legal_return"),
                "net_crossed": rate(episodes, "net_crossed"),
                "severe_fall": rate(episodes, "severe_fall"),
                "serve_high": rate(episodes, "cause", lambda row: True),
                "opponent_touched": rate(episodes, "opponent_touched"),
                "planned": rate(episodes, "planned"),
                "legal_return_given_touch": rate([row for row in episodes if row["legal_touch"]], "legal_return"),
                "failure_causes": {
                    name: sum(row["cause"] == index for row in episodes) for name, index in CAUSE_INDEX.items()
                },
                "dv_relative_error": quantiles([row["dv_relative_error"] for row in contacts]),
                "contact_time_error_s": quantiles([abs(row["contact_time_error_s"]) for row in contacts]),
                "contact_errors": {
                    name: quantiles([row.get(name) for row in contacts])
                    for name in (
                        "normal_position_m",
                        "tangent_y_position_m",
                        "tangent_z_position_m",
                        "signed_normal_position_m",
                        "signed_tangent_y_position_m",
                        "signed_tangent_z_position_m",
                        "plane_angle_deg",
                        "directed_plane_angle_deg",
                        "normal_velocity_mps",
                        "signed_normal_velocity_error_mps",
                        "tangent_velocity_mps",
                    )
                },
            }
        )
        result["serve_high"]["rate"] = (
            sum(row["cause"] == CAUSE_INDEX["serve_high"] for row in episodes) / len(episodes) if episodes else None
        )
        if suite == "receive_full":
            # The full bank includes unreachable/out-of-course feeds. It is a
            # generalization report, not an early promotion gate (doc/26 §7).
            result["thresholds"] = {}
            result["passes"] = {}
            result["all_passed"] = None
            return result
        touch_threshold = 0.80 if suite == "serve" else 0.60
        return_threshold = 0.60 if suite == "serve" else 0.35
        result["thresholds"] = {
            "legal_touch": touch_threshold,
            "legal_return": return_threshold,
            "severe_fall_max": 0.05,
            "serve_high_max": 0.05 if suite == "serve" else None,
        }
        result["passes"] = {
            "legal_touch": result["legal_touch"]["rate"] >= touch_threshold,
            "legal_return": result["legal_return"]["rate"] >= return_threshold,
            "severe_fall": result["severe_fall"]["rate"] <= 0.05,
        }
        if suite == "serve":
            result["passes"]["serve_high"] = result["serve_high"]["rate"] <= 0.05
    result["all_passed"] = all(result["passes"].values())
    return result


def evaluate(env, checkpoint, eval_set, output):
    policy, layout, iteration = load(checkpoint)
    policy = policy.to(args.device).eval()
    model = build(policy, layout).to(args.device).eval()
    reference_model = None
    reference_policy = None
    reference_iteration = None
    if args.kl_reference_checkpoint is not None:
        reference_policy, reference_layout, reference_iteration = load(args.kl_reference_checkpoint)
        if reference_layout["columns"] != layout["columns"]:
            raise RuntimeError("KL reference and checkpoint select different observation columns")
        if reference_policy.state_dependent_std or policy.state_dependent_std:
            raise NotImplementedError("The post-hoc KL diagnostic currently requires state-independent Gaussian std")
        reference_policy = reference_policy.to(args.device).eval()
        reference_model = build(reference_policy, reference_layout).to(args.device).eval()
    normalizer_count_before = policy.actor_obs_normalizer.count.detach().cpu().clone()
    payload = torch.load(eval_set, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    total = len(samples["active"] if args.suite == "commands" else samples["shuttle_root"])
    planned_max_steps = (
        max(100, args.command_min_steps or 0) if args.suite == "commands" else env.unwrapped.cfg.max_rally_steps
    )
    fixed_action_noise = None
    action_noise_sha256 = None
    if args.action_mode == "sample":
        if policy.state_dependent_std:
            raise NotImplementedError("The indexed-noise diagnostic currently requires state-independent Gaussian std")
        # Isolate exploration noise from every simulator/reset RNG. The same
        # [sample, step, joint] epsilon is reused across noise scales even when
        # different counterfactuals end at different times.
        fixed_action_noise = generate_indexed_action_noise(total, planned_max_steps, 23, args.action_seed)
        action_noise_sha256 = hashlib.sha256(fixed_action_noise.numpy().tobytes()).hexdigest()
    all_episodes, all_contacts = [], []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, total, args.num_envs):
            count = min(args.num_envs, total - start)
            batch = select_samples(samples, torch.arange(start, start + count))
            env.unwrapped.set_eval_samples(batch)
            obs, _ = env.reset()
            if args.complete_task:
                # Keep commands and initial states while enforcing the explicit
                # 4 s legacy-complete or 6 s movement-task boundary.
                env.unwrapped.episode_end.fill_(args.command_min_steps)
                env.unwrapped.max_episode_length = args.command_min_steps
            elif args.command_min_steps is not None:
                env.unwrapped.episode_end.clamp_min_(args.command_min_steps)
                env.unwrapped.max_episode_length = max(env.unwrapped.max_episode_length, args.command_min_steps)
            episodes, contacts = {}, []
            steps = 0
            previous_action = torch.zeros(count, 23, device=args.device)
            finished = torch.zeros(count, dtype=torch.bool, device=args.device)
            diagnostic_steps = torch.zeros(count, device=args.device)
            action_cost_sum = torch.zeros(count, device=args.device)
            sample_deviation_sum = torch.zeros(count, device=args.device)
            reference_kl_sum = torch.zeros(count, device=args.device)
            max_sampling_mean_error = 0.0
            max_steps = planned_max_steps
            while len(episodes) < count and steps < max_steps:
                observations = obs["player_0"]
                mean_action = model(observations)
                if args.action_mode == "sample":
                    selected = observations.index_select(1, model.columns)
                    distribution_mean = policy.act_inference(TensorDict({"policy": selected}, batch_size=[count]))
                    max_sampling_mean_error = max(
                        max_sampling_mean_error, float((distribution_mean - mean_action).abs().max())
                    )
                    if policy.noise_std_type == "log":
                        action_std = policy.log_std.exp().expand_as(mean_action)
                    elif policy.noise_std_type == "scalar":
                        action_std = policy.std.expand_as(mean_action)
                    else:
                        raise RuntimeError(f"Unsupported action noise type: {policy.noise_std_type}")
                    epsilon = fixed_action_noise[start : start + count, steps].to(args.device)
                    action = mean_action + args.noise_scale * action_std * epsilon
                    sample_deviation = (action - mean_action).square().mean(dim=-1)
                else:
                    action = mean_action
                    sample_deviation = torch.zeros(count, device=args.device)
                if action.shape != (count, 23) or not bool(torch.isfinite(action).all()):
                    raise RuntimeError(
                        f"Invalid actor output {action.shape}, finite={bool(torch.isfinite(action).all())}"
                    )
                active_rows = ~finished
                active_float = active_rows.to(action.dtype)
                diagnostic_steps += active_float
                action_delta = (action - previous_action) / 0.50
                step_action_cost = (0.5 / 300.0) * action_delta.square().mean(dim=-1).clamp(max=1.0)
                action_cost_sum += step_action_cost * active_float
                sample_deviation_sum += sample_deviation * active_float
                if reference_model is not None:
                    reference_mean = reference_model(observations)
                    reference_std = reference_policy.log_std.exp().expand_as(reference_mean)
                    current_std = policy.log_std.exp().expand_as(mean_action)
                    step_kl = gaussian_kl_reference_to_current(reference_mean, reference_std, mean_action, current_std)
                    reference_kl_sum += step_kl * active_float
                previous_action = action.detach().clone()
                obs, _ = env.step(action)
                steps += 1
                previous_episode_ids = set(episodes)
                drain_records(env.unwrapped, episodes, contacts, start)
                for env_id in set(episodes) - previous_episode_ids:
                    item = episodes[env_id]
                    denominator = diagnostic_steps[env_id].clamp_min(1.0)
                    item["diagnostic_control_steps"] = int(diagnostic_steps[env_id].item())
                    item["diagnostic_r32_action_cost"] = float(action_cost_sum[env_id])
                    item["diagnostic_sample_mean_action_mse"] = float(sample_deviation_sum[env_id] / denominator)
                    if reference_model is not None:
                        item["diagnostic_reference_to_checkpoint_kl_total_nats"] = float(reference_kl_sum[env_id])
                        item["diagnostic_reference_to_checkpoint_kl_mean_per_step_nats"] = float(
                            reference_kl_sum[env_id] / denominator
                        )
                    finished[env_id] = True
            if len(episodes) != count:
                raise RuntimeError(f"Evaluation stalled: {len(episodes)}/{count} episodes after {steps} steps")
            if max_sampling_mean_error > 1e-5:
                raise RuntimeError(
                    f"Sampled distribution mean differs from exported actor mean: {max_sampling_mean_error}"
                )
            all_episodes.extend(episodes[index] for index in range(count))
            all_contacts.extend(contacts)
            print(f"[EVAL] {start + count}/{total}; batch_steps={steps}", flush=True)
    normalizer_count_after = policy.actor_obs_normalizer.count.detach().cpu().clone()
    if not torch.equal(normalizer_count_before, normalizer_count_after):
        raise RuntimeError("Actor normalizer count changed during frozen evaluation")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    output.mkdir(parents=True)
    write_csv(output / "episodes.csv", all_episodes, ["sample_index", "active", "cause"])
    write_csv(output / "contacts.csv", all_contacts, ["sample_index", "dv_relative_error", "contact_time_error_s"])
    summary = summarize(args.suite, args.stage, all_episodes, all_contacts)
    diagnostic_fields = [
        "diagnostic_control_steps",
        "diagnostic_r32_action_cost",
        "diagnostic_sample_mean_action_mse",
    ]
    if reference_model is not None:
        diagnostic_fields += [
            "diagnostic_reference_to_checkpoint_kl_total_nats",
            "diagnostic_reference_to_checkpoint_kl_mean_per_step_nats",
        ]
    summary["action_diagnostics"] = {
        name: quantiles([row.get(name) for row in all_episodes]) for name in diagnostic_fields
    }
    if movement_task:
        summary["action_diagnostics_by_direction"] = {
            name: {
                field: quantiles(
                    [row.get(field) for row in all_episodes if int(row["movement_direction"]) == direction_index]
                )
                for field in diagnostic_fields
            }
            for direction_index, name in enumerate(("forward", "backward", "left", "right"))
        }
    action_std = policy.log_std.detach().exp() if hasattr(policy, "log_std") else None
    summary.update(
        {
            "suite": args.suite,
            "stage": args.stage,
            "reward_design": args.reward_design,
            "a_move_fast_path": bool(args.a_move_fast_path),
            "eval_set_reward_design": payload.get("reward_design", "legacy"),
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_iteration": iteration,
            "eval_set": str(eval_set.resolve()),
            "eval_set_sha256": hashlib.sha256(eval_set.read_bytes()).hexdigest(),
            "action_mode": args.action_mode,
            "deterministic_actor_mean": args.action_mode == "mean",
            "formal_actor_mean_evaluation": args.action_mode == "mean",
            "action_sampling_seed": args.action_seed if args.action_mode == "sample" else None,
            "action_noise_scale_kappa": args.noise_scale if args.action_mode == "sample" else None,
            "action_noise_sha256": action_noise_sha256,
            "action_noise_shape": ([total, planned_max_steps, 23] if fixed_action_noise is not None else None),
            "action_sampling_method": (
                "counterfactual evaluation only: action=mean+kappa*std*epsilon; epsilon is precomputed once by an "
                "isolated CPU torch.Generator and indexed [sample,step,joint], independent of simulator/reset RNG"
                if args.action_mode == "sample"
                else "frozen exported actor mean"
            ),
            "action_std": (
                {
                    "min": float(action_std.min()),
                    "median": float(action_std.median()),
                    "max": float(action_std.max()),
                }
                if action_std is not None
                else None
            ),
            "diagnostic_action_cost_definition": (
                "sum over actual control steps of (0.5/300)*clip(mean_j[((a_j-a_previous_j)/0.50)^2],0,1); "
                "previous action starts at zero; diagnostic only, not added to legacy reward"
            ),
            "kl_reference_checkpoint": (
                str(args.kl_reference_checkpoint.expanduser().resolve())
                if args.kl_reference_checkpoint is not None
                else None
            ),
            "kl_reference_checkpoint_iteration": reference_iteration,
            "kl_definition": (
                "post-hoc KL(N_reference || N_checkpoint), summed over 23 independent action dimensions on the "
                "observations visited by this evaluation; each checkpoint uses its own frozen actor normalizer; "
                "this is not a logged per-PPO-update KL"
                if reference_model is not None
                else None
            ),
            "normalization_frozen": True,
            "actor_normalizer_count_before": normalizer_count_before.tolist(),
            "actor_normalizer_count_after": normalizer_count_after.tolist(),
            "command_min_steps": args.command_min_steps,
            "complete_task": args.complete_task,
            "hold_steps": 50 if args.complete_task else None,
            "original_plan_gate_evaluation": args.command_min_steps is None,
            "termination_semantics": (
                f"exactly {args.command_min_steps} control steps unless a severe fall ends the episode; "
                "final 50-step hold and full success"
                if args.complete_task
                else (
                    "natural termination delayed to at least command_min_steps; delayed falls affect joint and no_fall"
                    if args.command_min_steps is not None
                    else "original fixed episode end"
                )
            ),
            "wall_time_s": time.monotonic() - started,
            "created": datetime.now().isoformat(),
        }
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[SUMMARY] {json.dumps(summary)}", flush=True)
    print(f"[EVAL] saved {output}", flush=True)


def main():
    eval_set = args.eval_set.expanduser().resolve()
    if args.generate:
        if args.samples % args.num_envs:
            raise ValueError("Generation requires --samples divisible by --num_envs")
        env = make_env(args.suite, args.stage)
        try:
            if args.suite == "commands":
                generate_commands(env, eval_set)
            else:
                generate_real(env, eval_set)
        finally:
            env.close()
        return
    if not eval_set.is_file():
        raise FileNotFoundError(eval_set)
    payload = torch.load(eval_set, map_location="cpu", weights_only=False)
    if payload["suite"] != args.suite or (args.suite == "commands" and payload["stage"] != args.stage):
        raise RuntimeError(
            f"Evaluation set metadata does not match requested suite/stage: {payload['suite']}/{payload['stage']}"
        )
    total = len(payload["samples"]["active"] if args.suite == "commands" else payload["samples"]["shuttle_root"])
    if total % args.num_envs:
        raise ValueError(f"Fixed set has {total} samples, not divisible by --num_envs {args.num_envs}")
    if args.output.expanduser().resolve().exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {args.output}")
    env = make_env(args.suite, args.stage)
    try:
        evaluate(env, args.checkpoint.expanduser().resolve(), eval_set, args.output.expanduser().resolve())
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
    # Kit shutdown must not overwrite a nonzero exit status from a failed eval.
