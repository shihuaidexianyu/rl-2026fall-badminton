"""Small real-PhysX smoke test for V3 failure rewind state restoration.

Runs an exact-action replay and a different action branch from one shared snapshot,
then restores the original terminal state. No trained checkpoint is required.
"""

from __future__ import annotations

import argparse
import json
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=8)
parser.add_argument("--tolerance", type=float, default=1e-4)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e_v3.failure_rewind import (  # noqa: E402
    capture_court_state,
    restore_court_state,
)
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _root_error(base, reference) -> float:
    error = torch.zeros((), device=base.device)
    for side, robot in enumerate(base._robots):
        error = torch.maximum(
            error, (robot.data.root_state_w - reference.tensors[f"robot_{side}.root_state_w"]).abs().amax()
        )
    error = torch.maximum(
        error, (base._shuttle.data.root_state_w - reference.tensors["shuttle.root_state_w"]).abs().amax()
    )
    return float(error.item())


def _assert_snapshot_equal(base, reference) -> None:
    current = capture_court_state(base)
    assert current.tensors.keys() == reference.tensors.keys()
    for key, expected in reference.tensors.items():
        if not torch.equal(current.tensors[key], expected):
            error = (current.tensors[key].float() - expected.float()).abs().max().item()
            raise AssertionError(f"Restored tensor {key} differs by {error:.3e}")
    assert current.delays.keys() == reference.delays.keys()
    for key, expected in reference.delays.items():
        actual = current.delays[key]
        assert torch.equal(actual.time_lags, expected.time_lags), key
        assert torch.equal(actual.num_pushes, expected.num_pushes), key
        if expected.buffer is None:
            assert actual.buffer is None, key
        else:
            assert torch.equal(actual.buffer, expected.buffer), key
        assert actual.pointer == expected.pointer, key
    assert current.counters == reference.counters


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = int(args_cli.num_envs)
    env_cfg.sim.device = args_cli.device
    # The production V2 self-play config reserves PhysX buffers for a 98 GB GPU.
    # Scale those reservations down for this one/two-court functional smoke test.
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**16
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    env_cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
    env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_collision_stack_size = 2**22
    env_cfg.sim.physx.gpu_heap_capacity = 2**22
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        raw_env.reset()
        base.scene.write_data_to_sim()
        base.sim.forward()
        dev = torch.device(base.device)
        n = int(base.num_envs)
        t = torch.arange(1, args_cli.steps + 1, device=dev, dtype=torch.float32)
        joints = torch.arange(1, 47, device=dev, dtype=torch.float32)
        actions = 0.02 * torch.sin(
            t[:, None, None] * joints[None, None, :] + torch.arange(n, device=dev)[None, :, None]
        )
        alternatives = actions + 0.04 * torch.cos(t[:, None, None] * joints[None, None, :])

        start = capture_court_state(base)
        original_roots = []
        with torch.no_grad():
            for action in actions:
                raw_env.step(action)
                original_roots.append(
                    tuple(robot.data.root_state_w.clone() for robot in (*base._robots, base._shuttle))
                )
            terminal = capture_court_state(base)

            restore_court_state(base, start, reset_sim=True)
            replay_errors = []
            for action, expected_roots in zip(actions, original_roots, strict=True):
                raw_env.step(action)
                actual_roots = tuple(robot.data.root_state_w for robot in (*base._robots, base._shuttle))
                replay_errors.append(
                    max(float((a - e).abs().amax().item()) for a, e in zip(actual_roots, expected_roots, strict=True))
                )

            restore_court_state(base, start, reset_sim=True)
            for action in alternatives:
                raw_env.step(action)
            alternative_error = _root_error(base, terminal)
            if alternative_error <= args_cli.tolerance:
                raise AssertionError("Alternative actions did not produce a distinct branch")

            restore_court_state(base, terminal, reset_sim=True)
            _assert_snapshot_equal(base, terminal)

        result = {
            "num_envs": n,
            "steps": int(args_cli.steps),
            "max_exact_replay_error": max(replay_errors, default=0.0),
            "alternative_branch_root_error": alternative_error,
            "terminal_state_restore": "exact",
            "tolerance": float(args_cli.tolerance),
        }
        print("FAILURE_REWIND_SMOKE " + json.dumps(result, sort_keys=True), flush=True)
        if max(replay_errors, default=0.0) > args_cli.tolerance:
            raise AssertionError(f"Exact replay exceeded tolerance: {result}")
    finally:
        raw_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
