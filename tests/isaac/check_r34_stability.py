"""Small actual-physics smoke for doc/34 r34 terminal, reset and bookkeeping semantics."""

import argparse
import sys
import traceback

from isaaclab.app import AppLauncher

argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("--a_move_fast_path", action=argparse.BooleanOptionalAction, default=False)
args, _ = argument_parser.parse_known_args()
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


try:
    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        R33_REWARD_TERMS,
        R34_REWARD_TERMS,
        REWARD_TERMS,
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 4
    cfg.seed = 1007
    cfg.stage = "a_move"
    cfg.reward_design = "r34_discovery_stability_v1"
    cfg.a_move_fast_path = args.a_move_fast_path
    cfg.complete_task = True
    cfg.aux_episode_steps = (300, 300)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    indices = torch.arange(base.num_envs, device=base.device)
    base.command_design = {
        "moving": torch.ones(base.num_envs, dtype=torch.bool, device=base.device),
        "active": torch.zeros(base.num_envs, dtype=torch.bool, device=base.device),
        "serve": torch.zeros(base.num_envs, dtype=torch.bool, device=base.device),
        "direction": indices,
        "distance": 0.4 + 0.1 * indices,
        "height_tier": torch.full_like(indices, -1),
        "target_step": torch.zeros_like(indices),
        "speed": torch.zeros_like(indices, dtype=torch.float),
    }
    env = LearnerVecEnvWrapper(base)
    try:
        obs, _ = env.reset()
        initial_log = base._command_log()
        event_groups = ("movement", "forward", "backward", "left", "right")
        event_names = ("ended", "natural", "fall", "final_hold_paid")
        check(
            "r34 exact episode event counters are present and initially zero",
            all(
                f"EpisodeCount/{group}_{event}" in initial_log
                and float(initial_log[f"EpisodeCount/{group}_{event}"][0]) == 0.0
                for group in event_groups
                for event in event_names
            ),
        )
        robot = base.scene["robot_0"].data
        root_xy = robot.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        feet = robot.body_pos_w[:, base.foot_body_ids] - base.scene.env_origins[:, None]
        check(
            "r34 retains r33 100% moving, visible targets and zero swing fields",
            bool(base.movement_distance.gt(0).all())
            and not bool(base.episode_active.any())
            and base.movement_direction.tolist() == indices.tolist()
            and bool(obs["policy"][:, 92:94].abs().sum(-1).gt(0).all())
            and bool(obs["policy"][:, 94:103].eq(0).all()),
        )
        check(
            "r34 reset caches root and both feet",
            bool(torch.allclose(base.episode_start_xy, root_xy, atol=1e-6))
            and bool(torch.allclose(base.episode_feet_start, feet, atol=1e-6)),
        )

        # Inject only the final-streak/termination boundary. The environment still
        # executes one real physics action and its ordinary terminal/reset path.
        original_update_hold = base._update_hold

        def controlled_final_streak():
            original_update_hold()
            base.hold_streak = torch.tensor([50, 50, 49, 50], dtype=torch.long, device=base.device)

        base._update_hold = controlled_final_streak
        base._severe_now = lambda: torch.tensor([False, True, False, False], device=base.device)
        base.rally_steps.fill_(299)
        base.fall_count[1] = base.cfg.fall_steps - 1
        base.hold_paid[3] = True
        base.hold_count[3] = 1
        zero = torch.zeros((base.num_envs, 23), device=base.device)
        _, reward, _, extras = env.step(zero)
        terminal_terms = base.reward_terms.clone()
        records = {}
        for record in base.pop_eval_episodes():
            for row, env_id in enumerate(record["env_ids"].tolist()):
                records[env_id] = {key: value[row].cpu() for key, value in record.items()}

        check("all four injected natural/fall boundaries resolve in one real step", len(records) == 4)
        check(
            "r34 final hold pays once only at natural step 300 with 50 valid steps",
            bool(terminal_terms[:, REWARD_TERMS.index("r34_final_hold")].eq(torch.tensor([1.0, 0.0, 0.0, 0.0], device=base.device)).all())
            and bool(records[0]["hold"])
            and not bool(records[1]["hold"])
            and not bool(records[2]["hold"])
            and bool(records[3]["hold"])
            and [int(records[index]["hold_count"]) for index in range(4)] == [1, 0, 0, 1],
        )
        check(
            "severe fall, 49-step streak and already-paid hold do not add a new payment",
            [float(terminal_terms[index, REWARD_TERMS.index("r34_final_hold")]) for index in (1, 2, 3)]
            == [0.0, 0.0, 0.0],
        )
        old_columns = list(range(REWARD_TERMS.index("r33_new_progress")))
        check(
            "r34 adds no legacy/r32 fall, action, tilt or duplicate hold payment",
            bool(terminal_terms[:, old_columns].eq(0).all()),
        )
        check(
            "PPO terminal reward exactly equals all r33 plus r34 components",
            float((reward - terminal_terms.sum(-1)).abs().max()) < 1e-6
            and all(
                abs(
                    float(row["reward_total"])
                    - sum(float(row[f"reward_{name}"]) for name in R33_REWARD_TERMS + R34_REWARD_TERMS)
                )
                < 1e-4
                for row in records.values()
            ),
        )
        check(
            "three r34 terms are separate per-step and per-episode logs",
            all(f"Reward/{name}" in extras["log"] for name in R34_REWARD_TERMS)
            and all(f"EpisodeReward/discovery/{name}" in extras["log"] for name in R34_REWARD_TERMS)
            and all(f"reward_{name}" in records[0] for name in R34_REWARD_TERMS),
        )
        expected_event_counts = {
            "movement": (4, 4, 1, 1),
            "forward": (1, 1, 0, 1),
            "backward": (1, 1, 1, 0),
            "left": (1, 1, 0, 0),
            "right": (1, 1, 0, 0),
        }
        check(
            "natural, fall, actual hold payment and directional event counts survive reset",
            all(
                float(extras["log"][f"EpisodeCount/{group}_{event}"][0]) == expected
                for group, expected_counts in expected_event_counts.items()
                for event, expected in zip(event_names, expected_counts)
            ),
        )
        continuous_indices = [
            REWARD_TERMS.index("r34_stable_move"),
            REWARD_TERMS.index("r34_stable_goal"),
        ]
        check(
            "continuous stability payments are nonnegative and bounded per step",
            bool(terminal_terms[:, continuous_indices].ge(0).all())
            and bool(terminal_terms[:, continuous_indices].le(0.50 / 300.0 + 1e-7).all()),
        )
        check(
            "terminal r34 trajectories retain body quality and both stability payments",
            all(
                row[f"discovery_{name}"].shape == (300,)
                and bool(torch.isfinite(row[f"discovery_{name}"][299]))
                for row in records.values()
                for name in ("body", "move_gate", "goal_gate", "stable_move_payment", "stable_goal_payment")
            ),
        )
        robot = base.scene["robot_0"].data
        feet = robot.body_pos_w[:, base.foot_body_ids] - base.scene.env_origins[:, None]
        check(
            "reset clears hold/payment/progress state and recaches feet",
            bool(base.rally_steps.eq(0).all())
            and bool(base.hold_streak.eq(0).all())
            and not bool(base.hold_paid.any())
            and bool(base.hold_count.eq(0).all())
            and bool(base.discovery_b_max.eq(0).all())
            and all(bool(value.eq(0).all()) for value in base.r34_metrics.values())
            and bool(torch.allclose(base.episode_feet_start, feet, atol=1e-6)),
        )
        check("natural and severe endings remain resets rather than time-outs", not bool(extras["time_outs"].any()))
    finally:
        env.close()
except BaseException:
    traceback.print_exc()
    failures.append("exception")

ok = not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}, a_move_fast_path={args.a_move_fast_path}", flush=True)
sys.exit(0 if ok else 1)
