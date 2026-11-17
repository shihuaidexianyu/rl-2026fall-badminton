"""Collect or compare fixed-action a_move fast-path traces (doc/36).

Collection starts Isaac and must wait until long500 has finished. Comparison is
CPU-only: run this file with --compare OFF.pt ON.pt --compare_output RESULT.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
DIRECTIONS = ("forward", "backward", "left", "right")


def compare_traces(off_path, on_path, output_path):
    off = torch.load(off_path, map_location="cpu", weights_only=False)
    on = torch.load(on_path, map_location="cpu", weights_only=False)
    assert off["metadata"]["a_move_fast_path"] is False
    assert on["metadata"]["a_move_fast_path"] is True
    for key in ("eval_set_sha256", "action_sha256", "steps", "num_envs", "seed"):
        assert off["metadata"][key] == on["metadata"][key], key
    assert off["metadata"]["action_sha256"] == hashlib.sha256(off["actions"].numpy().tobytes()).hexdigest()
    assert on["metadata"]["action_sha256"] == hashlib.sha256(on["actions"].numpy().tobytes()).hexdigest()
    assert torch.equal(off["actions"], on["actions"])
    assert off["trace"].keys() == on["trace"].keys()
    differences = {}
    for key in off["trace"]:
        left, right = off["trace"][key], on["trace"][key]
        assert left.shape == right.shape, key
        assert left.dtype == right.dtype, key
        if left.dtype == torch.bool:
            differences[key] = {
                "exact": bool(torch.equal(left, right)),
                "mismatch_Count": int((left != right).sum()),
                "max_abs_diff": None,
            }
        else:
            delta = (left.float() - right.float()).abs()
            finite = bool(torch.isfinite(left.float()).all() and torch.isfinite(right.float()).all())
            differences[key] = {
                "exact": bool(torch.equal(left, right)),
                "mismatch_Count": int((left != right).sum()),
                "max_abs_diff": float(delta.max()) if delta.numel() else 0.0,
                "finite": finite,
            }
    event_keys = ("end_mask", "end_natural", "end_fall", "end_hold", "rally_resolved")
    events_equal = all(differences[key]["exact"] for key in event_keys)
    reward_keys = ("reward_buf", "reward_terms", "end_episode_reward_terms")
    reward_max = max(differences[key]["max_abs_diff"] for key in reward_keys)
    state_max = max(
        item["max_abs_diff"]
        for key, item in differences.items()
        if key not in event_keys + reward_keys and item["max_abs_diff"] is not None
    )
    result = {
        "format": "a_move_fast_path_fixed_action_comparison_v1",
        "off": str(off_path.resolve()),
        "on": str(on_path.resolve()),
        "num_envs": off["metadata"]["num_envs"],
        "steps": off["metadata"]["steps"],
        "same_eval_set_and_precomputed_actions": True,
        "composer": {"off": off["metadata"]["composer"], "on": on["metadata"]["composer"]},
        "events_equal": events_equal,
        "reward_max_abs_diff": reward_max,
        "state_and_observation_max_abs_diff": state_max,
        "differences": differences,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "differences"}, indent=2))
    print("COMPARISON", output_path)
    assert on["metadata"]["composer"]["always_inactive"]
    assert on["metadata"]["composer"]["max_abs_force"] == 0.0
    assert on["metadata"]["composer"]["max_abs_torque"] == 0.0
    assert off["metadata"]["composer"]["max_abs_force"] == 0.0
    assert off["metadata"]["composer"]["max_abs_torque"] == 0.0
    assert events_equal
    assert reward_max <= 1e-6, reward_max
    assert state_max <= 1e-6, state_max


def collect(args):
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import badmintonlab_game.tasks  # noqa: F401
    import gymnasium as gym
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import CommandTrainEnvCfg

    eval_set = args.eval_set.resolve()
    payload = torch.load(eval_set, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    assert len(samples["active"]) == args.num_envs == 64
    cfg = CommandTrainEnvCfg()
    cfg.stage = "a_move"
    cfg.reward_design = "r34_discovery_stability_v1"
    cfg.a_move_fast_path = args.a_move_fast_path
    cfg.complete_task = True
    cfg.aux_episode_steps = (args.steps, args.steps)
    cfg.hold_steps = 3
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    env = gym.make("BadmintonLab-Game-Command-Train", cfg=cfg)
    generator = torch.Generator(device="cpu").manual_seed(args.action_seed)
    actions = (0.25 * torch.randn(args.steps, args.num_envs, 23, generator=generator)).clamp(-1.0, 1.0)
    action_sha256 = hashlib.sha256(actions.numpy().tobytes()).hexdigest()

    def snapshot(env, obs):
        base = env.unwrapped
        result = {
            "reward_buf": base.reward_buf,
            "reward_terms": base.reward_terms,
            "end_episode_reward_terms": base.end_episode_reward_terms,
            "end_mask": base.end_mask,
            "end_natural": base.end_natural,
            "end_fall": base.end_fall,
            "end_hold": base.end_hold,
            "rally_resolved": base.extras.get("rally_resolved", base.end_mask),
            "rally_steps": base.rally_steps,
            "player_0_obs": obs["player_0"],
            "player_1_obs": obs["player_1"],
            "shuttle_root_state_w": base._shuttle.data.root_state_w,
        }
        for side in (0, 1):
            data = base.scene[f"robot_{side}"].data
            result[f"robot_{side}_root_state_w"] = data.root_state_w
            result[f"robot_{side}_joint_pos"] = data.joint_pos
            result[f"robot_{side}_joint_vel"] = data.joint_vel
        return {key: value.detach().cpu().clone() for key, value in result.items()}

    trace = []
    composer_samples = []
    with torch.inference_mode():
        base = env.unwrapped
        base.set_eval_samples(samples)
        obs, _ = env.reset()
        base.episode_end.fill_(args.steps)
        base.max_episode_length = args.steps
        trace.append(snapshot(env, obs))
        for step in range(args.steps):
            obs, _ = env.step(actions[step].to(args.device))
            trace.append(snapshot(env, obs))
            composer = base._shuttle.permanent_wrench_composer
            force_max = float(composer.composed_force_as_torch.abs().max())
            torque_max = float(composer.composed_torque_as_torch.abs().max())
            assert math.isfinite(force_max) and math.isfinite(torque_max)
            composer_samples.append(
                {"step": step + 1, "active": bool(composer.active), "force_max": force_max, "torque_max": torque_max}
            )
            if args.a_move_fast_path:
                assert not composer.active
            assert force_max == 0.0 and torque_max == 0.0
    stacked = {key: torch.stack([item[key] for item in trace]) for key in trace[0]}
    metadata = {
        "format": "a_move_fast_path_fixed_action_trace_v1",
        "a_move_fast_path": bool(args.a_move_fast_path),
        "seed": args.seed,
        "action_seed": args.action_seed,
        "steps": args.steps,
        "num_envs": args.num_envs,
        "hold_steps_for_short_test_only": 3,
        "eval_set": str(eval_set),
        "eval_set_sha256": hashlib.sha256(eval_set.read_bytes()).hexdigest(),
        "action_sha256": action_sha256,
        "composer": {
            "per_step": composer_samples,
            "always_inactive": not any(item["active"] for item in composer_samples),
            "max_abs_force": max(item["force_max"] for item in composer_samples),
            "max_abs_torque": max(item["torque_max"] for item in composer_samples),
        },
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "actions": actions, "trace": stacked}, args.output)
    print("TRACE", args.output)
    print(json.dumps(metadata, indent=2))
    env.close()
    simulation_app.close()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--compare", type=Path, nargs=2, default=None, metavar=("OFF", "ON"))
parser.add_argument("--compare_output", type=Path, default=None)
parser.add_argument("--output", type=Path, default=None)
parser.add_argument("--eval_set", type=Path, default=Path("/personal_fast_storage/badminton/runs/r26/eval_sets/a_move_s1007_64.pt"))
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=12)
parser.add_argument("--seed", type=int, default=1007)
parser.add_argument("--action_seed", type=int, default=3617)
parser.add_argument("--a_move_fast_path", action=argparse.BooleanOptionalAction, default=False)
args, unknown = parser.parse_known_args()
if args.compare is not None:
    if args.compare_output is None:
        parser.error("--compare requires --compare_output")
    compare_traces(args.compare[0], args.compare[1], args.compare_output)
else:
    if args.output is None:
        parser.error("collection requires --output")
    if args.steps <= 0 or args.num_envs != 64:
        parser.error("collection requires --steps > 0 and exactly --num_envs 64")
    # collect() adds the AppLauncher options and reparses the original arguments.
    sys.argv = [sys.argv[0], *unknown, "--output", str(args.output), "--eval_set", str(args.eval_set),
                "--num_envs", str(args.num_envs), "--steps", str(args.steps), "--seed", str(args.seed),
                "--action_seed", str(args.action_seed), "--a_move_fast_path" if args.a_move_fast_path else "--no-a_move_fast_path"]
    collect(args)
