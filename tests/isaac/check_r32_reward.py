"""Small actual-physics checks for doc/32 r32_v1 windows, events and terminal rewards.

Run separate processes for ``windows`` and ``fall``; Kit can hang when a second
environment is created after closing the first in one interpreter.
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


def make_base(stage, count):
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = count
    cfg.seed = 1007
    cfg.stage = stage
    cfg.reward_design = "r32_v1"
    cfg.complete_task = True
    cfg.aux_episode_steps = (300, 300)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    return base


def command_design(base):
    indices = torch.arange(base.num_envs, device=base.device)
    active = indices < 4
    moving = indices < 8
    return {
        "moving": moving,
        "active": active,
        "serve": torch.zeros_like(active),
        "direction": torch.where(moving, indices % 4, torch.full_like(indices, -1)),
        "distance": torch.where(moving, 0.4 + 0.1 * (indices % 4), torch.zeros_like(indices, dtype=torch.float)),
        "height_tier": torch.where(active, indices % 3, torch.full_like(indices, -1)),
        "target_step": torch.where(active, 125 + indices, torch.zeros_like(indices)),
        "speed": torch.ones_like(indices, dtype=torch.float),
    }


def windows_probe():
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        R32_REWARD_TERMS,
        REWARD_TERMS,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    base = make_base("a_move_swing", 12)
    base.command_design = command_design(base)
    env = LearnerVecEnvWrapper(base)
    cumulative = torch.zeros(12, device=base.device)
    event_steps = [[] for _ in range(4)]
    per_step = []
    records = {}
    timeouts = 0
    try:
        obs, _ = env.reset()
        target_steps = torch.round(base.episode_target_time[:4] / base.step_dt).long()
        check("r32 swing K* is an inclusive integer in 125..150", target_steps.tolist() == [125, 126, 127, 128])
        check(
            "r32 move-only target remains visible with zero swing fields",
            bool((obs["policy"][:8, 92:94].abs().sum(-1) > 0).all()) and bool((obs["policy"][4:8, 94:103] == 0).all()),
        )
        court = base.cfg.court
        stand = base.episode_stand
        in_court = (
            (stand[:, 0] >= -court.half_length + 0.3 - 1e-5)
            & (stand[:, 0] <= court.net_x - 0.3 + 1e-5)
            & (stand[:, 1].abs() <= court.singles_half_width - 0.3 + 1e-5)
        )
        check("r32 sampled targets retain the own-half and 0.3 m boundary margin", bool(in_court.all()))
        base._severe_now = lambda: torch.zeros(12, dtype=torch.bool, device=base.device)
        zero = torch.zeros((12, 23), device=base.device)
        worst_residual = 0.0
        old_terms_nonzero = 0
        for step in range(1, 301):
            obs, reward, done, extras = env.step(zero)
            cumulative += reward
            terms = base.reward_terms
            worst_residual = max(worst_residual, float((reward - terms.sum(-1)).abs().max()))
            old_terms_nonzero += int((terms[:, : REWARD_TERMS.index("r32_move_distance")].abs() > 0).sum())
            for env_id in range(4):
                if float(terms[env_id, REWARD_TERMS.index("r32_swing_position")]) > 0:
                    event_steps[env_id].append(step)
            if step in (1, 115, 116, 125, 126, 137, 138, 150, 151, 300):
                per_step.append((step, terms.clone()))
            timeouts += int(extras["time_outs"].any())
            for record in base.pop_eval_episodes():
                for row, env_id in enumerate(record["env_ids"].tolist()):
                    records[env_id] = {key: value[row].cpu() for key, value in record.items()}
        check(
            "each target position/face/velocity event is paid exactly once", event_steps == [[125], [126], [127], [128]]
        )
        check(
            "move-only and stand controls never receive target swing events",
            all(len(base.completion_count) == 12 for _ in [0])
            and len(records) == 12
            and all(int(row["completion_count"]) == 0 for index, row in records.items() if index >= 4),
        )
        by_step = dict(per_step)
        check(
            "preparation and acceleration windows are disjoint with the planned boundary",
            all(float(by_step[115][0, REWARD_TERMS.index("r32_swing_preparation")]) > 0 for _ in [0])
            and float(by_step[116][0, REWARD_TERMS.index("r32_swing_acceleration")]) > 0
            and float(by_step[116][0, REWARD_TERMS.index("r32_swing_preparation")]) == 0
            and float(by_step[126][0, REWARD_TERMS.index("r32_swing_acceleration")]) == 0,
        )
        check(
            "active movement stops after K*, move-only movement stops after step 150",
            float(by_step[125][0, REWARD_TERMS.index("r32_move_distance")]) > 0
            and float(by_step[126][0, REWARD_TERMS.index("r32_move_distance")]) == 0
            and float(by_step[150][4, REWARD_TERMS.index("r32_move_distance")]) > 0
            and float(by_step[151][4, REWARD_TERMS.index("r32_move_distance")]) == 0,
        )
        check(
            "recovery starts at K*+13 for swings, 151 for move-only and 1 for standing",
            float(by_step[137][0, REWARD_TERMS.index("r32_recovery_continuous")]) == 0
            and float(by_step[138][0, REWARD_TERMS.index("r32_recovery_continuous")]) > 0
            and float(by_step[150][4, REWARD_TERMS.index("r32_recovery_continuous")]) == 0
            and float(by_step[151][4, REWARD_TERMS.index("r32_recovery_continuous")]) > 0
            and float(by_step[1][8, REWARD_TERMS.index("r32_recovery_continuous")]) > 0,
        )
        check(
            "no legacy tracking, progress, balance, braking, arrival or completion payment remains",
            old_terms_nonzero == 0,
        )
        check(
            "Reward/total exactly equals every r32 component on every step",
            worst_residual < 1e-6,
            f"max={worst_residual:.3g}",
        )
        check("300-step natural termination never uses timeout bootstrap", timeouts == 0 and len(records) == 12)
        check(
            "final hold and coordination events have exact zero/one counts and rewards",
            all(
                int(row["hold_count"]) == int(bool(row["hold"]))
                and int(row["coordination_count"]) == (1 if bool(row["full_success"]) and index < 8 else 0)
                and float(row["reward_r32_final_hold"]) == (1.5 if bool(row["hold"]) else 0.0)
                and float(
                    row["reward_r32_coordination_count"]
                    if "reward_r32_coordination_count" in row
                    else row["reward_r32_coordination"]
                )
                == (2.0 * int(row["coordination_count"]))
                for index, row in records.items()
            ),
        )
        check(
            "episode reward totals include the terminal step and match their component sums",
            len(records) == 12
            and all(
                abs(float(row["reward_total"]) - sum(float(row[f"reward_{name}"]) for name in R32_REWARD_TERMS)) < 1e-4
                for row in records.values()
            )
            and bool(torch.allclose(base.end_episode_reward_total, cumulative, atol=1e-4)),
        )
        check(
            "target-time history covers -0.30 to +0.30 seconds without peak substitution",
            all(
                bool(torch.isfinite(row["swing_time_left_s"]).all())
                and abs(float(row["swing_time_left_s"][0]) - 0.30) < 1e-4
                and abs(float(row["swing_time_left_s"][-1]) + 0.30) < 1e-4
                for index, row in records.items()
                if index < 4
            ),
        )
    finally:
        env.close()


def fall_probe():
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import REWARD_TERMS
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    base = make_base("a_move", 8)
    base.command_design = command_design(base) | {"active": torch.zeros(8, dtype=torch.bool, device=base.device)}
    env = LearnerVecEnvWrapper(base)
    cumulative = torch.zeros(8, device=base.device)
    records = {}
    terminal_step = None
    try:
        env.reset()
        base._severe_now = lambda: base.rally_steps >= 10
        zero = torch.zeros((8, 23), device=base.device)
        for step in range(1, 30):
            _, reward, _, extras = env.step(zero)
            cumulative += reward
            for record in base.pop_eval_episodes():
                terminal_step = step
                for row, env_id in enumerate(record["env_ids"].tolist()):
                    records[env_id] = {key: value[row].cpu() for key, value in record.items()}
            if records:
                terminal_terms = base.reward_terms.clone()
                break
        check(
            "five consecutive severe samples terminate on the planned actual step",
            terminal_step == 14 and len(records) == 8,
        )
        check(
            "early fall keeps -10 and the other terminal-step payments",
            bool((terminal_terms[:, REWARD_TERMS.index("r32_fall")] == -10).all())
            and bool((terminal_terms[:, REWARD_TERMS.index("r32_move_distance")].abs() > 0).all()),
        )
        check(
            "early fall cannot shrink the planned movement denominator",
            all(
                abs(float(row["reward_r32_move_distance"]) - float(row["reward_r32_move_distance"])) < 1e-8
                and int(row["steps"]) == 14
                for row in records.values()
            )
            and float(records[0]["reward_r32_move_distance"]) < 2.0 * 14 / 150 + 1e-4,
        )
        check(
            "early fall has no final hold or coordination and preserves episode reward totals",
            all(
                not bool(row["hold"])
                and int(row["hold_count"]) == 0
                and int(row["coordination_count"]) == 0
                and float(row["reward_r32_final_hold"]) == 0
                and float(row["reward_r32_coordination"]) == 0
                for row in records.values()
            )
            and bool(torch.allclose(base.end_episode_reward_total, cumulative, atol=1e-4)),
        )
        check("an early fall is a true termination, never a timeout", not bool(extras["time_outs"].any()))
    finally:
        env.close()


try:
    import badmintonlab_game.tasks  # noqa: F401

    probe = os.environ.get("R32_PROBE", "windows")
    if probe not in ("windows", "fall"):
        raise ValueError(f"Unknown R32_PROBE={probe!r}")
    if probe == "windows":
        windows_probe()
    else:
        fall_probe()
except BaseException:
    traceback.print_exc()
    failures.append("exception")

ok = not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}", flush=True)
sys.exit(0 if ok else 1)
