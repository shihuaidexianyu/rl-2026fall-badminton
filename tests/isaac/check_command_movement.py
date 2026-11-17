"""Actual-physics semantics for doc/31 movement and movement-plus-swing tasks.

Zero actions are only an interface/reward probe, not a policy-quality result.
Severe-fall termination is disabled in the long probes so all 300 control steps
and post-swing observations can be checked; no physical capability is claimed.
"""

import os
import sys
import traceback

from isaaclab.app import AppLauncher

sys.argv = sys.argv[:1]
AppLauncher(headless=True)

import torch  # noqa: E402

failures = []
checks_run = 0


def check(name, ok, detail=""):
    global checks_run
    checks_run += 1
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def design(base, moving, active):
    count = len(moving)
    indices = torch.arange(count, device=base.device)
    moving = torch.tensor(moving, dtype=torch.bool, device=base.device)
    active = torch.tensor(active, dtype=torch.bool, device=base.device)
    return {
        "moving": moving,
        "active": active,
        "serve": torch.zeros(count, dtype=torch.bool, device=base.device),
        "direction": torch.where(moving, indices % 4, torch.full_like(indices, -1)),
        "distance": torch.where(moving, 0.4 + 0.1 * (indices % 5), torch.zeros_like(indices, dtype=torch.float)),
        "height_tier": torch.where(active, indices % 3, torch.full_like(indices, -1)),
    }


def close_safely(env):
    try:
        env.close()
    except BaseException:
        traceback.print_exc()
        failures.append("close exception")


def movement_probe():
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 8
    cfg.seed = 1007
    cfg.stage = "a_move"
    cfg.complete_task = True
    cfg.aux_episode_steps = (300, 300)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    base.command_design = design(base, [True] * 6 + [False] * 2, [False] * 8)
    env = LearnerVecEnvWrapper(base)
    try:
        obs, _ = env.reset()
        root = base.scene["robot_0"].data.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        expected = base.command.stand - root
        check("move-only target enters the existing stand columns", torch.allclose(obs["policy"][:, 92:94], expected, atol=1e-5))
        check(
            "move-only command has zero swing fields but nonzero visible displacement",
            bool((obs["policy"][:, 94:103] == 0).all())
            and bool((obs["policy"][:6, 92:94].norm(dim=-1) >= 0.4).all()),
        )
        check(
            "four directions and two stand-still controls are restored exactly",
            base.movement_direction.tolist() == [0, 1, 2, 3, 0, 1, -1, -1]
            and torch.allclose(base.movement_distance[:6], 0.4 + 0.1 * (torch.arange(6, device=base.device) % 5))
            and bool((base.movement_distance[6:] == 0).all()),
        )
        check(
            "target is the requested court-frame offset from the actual reset root",
            torch.allclose(
                base.episode_stand[:4],
                base.episode_start_xy[:4]
                + torch.tensor([[0.4, 0.0], [-0.5, 0.0], [0.0, 0.6], [0.0, -0.7]], device=base.device),
                atol=1e-5,
            ),
        )
        check("all movement episodes are fixed to 300 steps", bool((base.episode_end == 300).all()))
        base._severe_now = lambda: torch.zeros(8, dtype=torch.bool, device=base.device)
        zero = torch.zeros((8, 23), device=base.device)
        before = base.previous_stand_distance.clone()
        _, _, _, extras = env.step(zero)
        root = base.scene["robot_0"].data.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        after = (root - base.command.stand).norm(dim=-1)
        expected_progress = base.cfg.movement_progress_weight * (before - after)
        check(
            "signed progress exactly follows distance decrease including negative backward motion",
            torch.allclose(extras["log"]["Reward/signed_progress"], expected_progress, atol=1e-5),
        )
        check(
            "move-only episodes receive no racket position orientation velocity or completion reward",
            all(float(extras["log"][f"Reward/{name}"].abs().max()) == 0 for name in ("position", "orientation", "velocity", "completion")),
        )
        records = {}
        timeouts = 0
        early_ends = 0
        for step in range(1, 300):
            _, _, _, extras = env.step(zero)
            timeouts += int(extras["time_outs"].any())
            for record in base.pop_eval_episodes():
                for row, env_id in enumerate(record["env_ids"].tolist()):
                    records[env_id] = {key: value[row].cpu() for key, value in record.items()}
            early_ends += len(records) if step < 299 else 0
        check("movement task never ends before step 300", early_ends == 0 and len(records) == 8)
        check("movement natural termination is not a timeout", timeouts == 0)
        check(
            "terminal movement records preserve actual root and target-directed displacement",
            len(records) == 8
            and all(
                bool(torch.isfinite(row["root_displacement_m"]))
                and bool(torch.isfinite(row["signed_target_progress_m"]))
                and int(row["movement_direction"]) == (index % 4 if index < 6 else -1)
                and int(row["steps"]) == 300
                for index, row in records.items()
            ),
        )
        check(
            "arrival is a five-second position event and final hold remains separate",
            all(
                bool(row["arrival"]) == bool(torch.isfinite(row["arrival_time_s"]))
                and (not bool(row["arrival"]) or 0 < float(row["arrival_time_s"]) <= 5.0 + 1e-6)
                and (not bool(row["arrival"]) or float(row["min_stand_distance_m"]) <= 0.15)
                and bool(row["at_target"]) == (float(row["hold_final_position_error_m"]) <= 0.15)
                for index, row in records.items()
                if index < 6
            ),
        )
        check(
            "movement-only full success means final hold with no swing requirement",
            all(bool(row["full_success"]) == bool(row["hold"]) and int(row["completion_count"]) == 0 for row in records.values()),
        )
    finally:
        close_safely(env)


def swing_probe():
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 16
    cfg.seed = 1007
    cfg.stage = "a_move_swing"
    cfg.complete_task = True
    cfg.aux_episode_steps = (300, 300)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    base.command_design = design(base, [True] * 12 + [False] * 4, [True] * 12 + [False] * 4)
    env = LearnerVecEnvWrapper(base)
    try:
        obs, _ = env.reset()
        offset = torch.tensor(cfg.movement_racket_offset_xy, device=base.device)
        heights = torch.tensor(cfg.movement_height_tiers_m, device=base.device)
        check(
            "swing racket target translates with the destination stand and uses low medium high tiers",
            torch.allclose(base.episode_center[:12, :2], base.episode_stand[:12] + offset, atol=1e-5)
            and torch.allclose(base.episode_center[:12, 2], heights[base.swing_height_tier[:12]])
            and set(base.swing_height_tier[:12].tolist()) == {0, 1, 2},
        )
        check(
            "swing and wait states are unambiguous in the unchanged 103-D interface",
            bool((obs["policy"][:12, 102] == 1).all())
            and bool((obs["policy"][12:, 102] == 0).all())
            and bool((obs["policy"][:12, 97] >= 2.5).all())
            and bool((obs["policy"][:12, 97] <= 3.5).all()),
        )
        base._severe_now = lambda: torch.zeros(16, dtype=torch.bool, device=base.device)
        zero = torch.zeros((16, 23), device=base.device)
        for _ in range(210):
            obs, _, _, extras = env.step(zero)
        check("every active swing is settled once at its actual target crossing", bool((base.completion_count[:12] == 1).all()))
        check("wait controls never receive swing completion", bool((base.completion_count[12:] == 0).all()))
        check("all swing commands have closed by step 210", not bool(base.command.active.any()))
        check(
            "post-swing observation retains stand target but zeros racket target and hit flag",
            bool((obs["policy"][:12, 102] == 0).all())
            and bool((obs["policy"][:12, 94:102] == 0).all())
            and bool((obs["policy"][:12, 92:94].abs().sum(-1) > 0).all()),
        )
        check("braking and hold shaping remain finite after swing close", all(bool(torch.isfinite(extras["log"][f"Reward/{name}"]).all()) for name in ("braking", "arrival_hold", "root_velocity")))
    finally:
        close_safely(env)


try:
    import badmintonlab_game.tasks  # noqa: F401
    probe = os.environ.get("MOVEMENT_PROBE", "all")
    if probe not in ("all", "movement", "swing"):
        raise ValueError(f"Unknown MOVEMENT_PROBE={probe!r}")
    if probe in ("all", "movement"):
        movement_probe()
    if probe in ("all", "swing"):
        swing_probe()
except BaseException:
    traceback.print_exc()
    failures.append("exception")

ok = not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}", flush=True)
sys.exit(0 if ok else 1)
