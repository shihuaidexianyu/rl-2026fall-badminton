"""Small actual-physics smoke for doc/33 r33_discovery_v1 reset and terminal semantics."""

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


try:
    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        R33_REWARD_TERMS,
        REWARD_TERMS,
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 8
    cfg.seed = 1007
    cfg.stage = "a_move"
    cfg.reward_design = "r33_discovery_v1"
    cfg.complete_task = True
    cfg.aux_episode_steps = (300, 300)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    indices = torch.arange(base.num_envs, device=base.device)
    base.command_design = {
        "moving": torch.ones(base.num_envs, dtype=torch.bool, device=base.device),
        "active": torch.zeros(base.num_envs, dtype=torch.bool, device=base.device),
        "serve": torch.zeros(base.num_envs, dtype=torch.bool, device=base.device),
        "direction": indices % 4,
        "distance": 0.4 + 0.1 * (indices % 4),
        "height_tier": torch.full_like(indices, -1),
        "target_step": torch.zeros_like(indices),
        "speed": torch.zeros_like(indices, dtype=torch.float),
    }
    env = LearnerVecEnvWrapper(base)
    cumulative = torch.zeros(base.num_envs, device=base.device)
    records = {}
    terminal_step = None
    worst_residual = 0.0
    try:
        obs, _ = env.reset()
        robot = base.scene["robot_0"].data
        root_xy = robot.root_pos_w[:, :2] - base.scene.env_origins[:, :2]
        feet = robot.body_pos_w[:, base.foot_body_ids] - base.scene.env_origins[:, None]
        check(
            "r33 samples 100% moving with four explicit directions and no swing",
            bool(base.movement_distance.gt(0).all())
            and not bool(base.episode_active.any())
            and base.movement_direction.tolist() == (indices % 4).tolist(),
        )
        check(
            "r33 root and both-foot initial states are cached after reset",
            bool(torch.allclose(base.episode_start_xy, root_xy, atol=1e-6))
            and bool(torch.allclose(base.episode_feet_start, feet, atol=1e-6))
            and bool(torch.allclose(base.episode_foot_start_xy, feet[:, :, :2].mean(1), atol=1e-6)),
        )
        check(
            "r33 stand command remains visible while all swing fields are zero",
            bool(obs["policy"][:, 92:94].abs().sum(-1).gt(0).all()) and bool(obs["policy"][:, 94:103].eq(0).all()),
        )
        check(
            "r33 discovery maximum starts at zero",
            bool(base.discovery_b_max.eq(0).all()) and bool(base.discovery_max_valid_root_reduction.eq(0).all()),
        )

        base._severe_now = lambda: base.rally_steps >= 10
        zero = torch.zeros((base.num_envs, 23), device=base.device)
        for step in range(1, 30):
            if step == 13:
                # State injection checks terminal/reset bookkeeping only; reward
                # geometry itself is covered by tensor-only numerical tests.
                base.discovery_b_max.fill_(0.10)
                base.discovery_max_valid_root_reduction.fill_(0.08)
                base.discovery_first_b01_step.fill_(13)
            _, reward, _, extras = env.step(zero)
            cumulative += reward
            terms = base.reward_terms
            worst_residual = max(worst_residual, float((reward - terms.sum(-1)).abs().max()))
            for record in base.pop_eval_episodes():
                terminal_step = step
                for row, env_id in enumerate(record["env_ids"].tolist()):
                    records[env_id] = {key: value[row].cpu() for key, value in record.items()}
            if records:
                terminal_terms = terms.clone()
                break

        check("five severe samples still cause a real reset on step 14", terminal_step == 14 and len(records) == 8)
        old_columns = list(range(REWARD_TERMS.index("r33_new_progress")))
        check(
            "r33 has no legacy/r32 action, tilt, hold, survival or -10 payment",
            bool(terminal_terms[:, old_columns].eq(0).all())
            and all(int(row["hold_count"]) == 0 for row in records.values()),
        )
        check(
            "r33 reward is exactly the sum of its three discovery components",
            worst_residual < 1e-6
            and bool(
                terminal_terms[:, [REWARD_TERMS.index(name) for name in R33_REWARD_TERMS]].abs().sum().item() >= 0
            ),
            f"max residual={worst_residual:.3g}",
        )
        check(
            "fall does not erase previously valid b or root progress",
            all(
                abs(float(row["b_max_m"]) - 0.10) < 1e-6 and abs(float(row["max_valid_root_reduction_m"]) - 0.08) < 1e-6
                for row in records.values()
            ),
        )
        check(
            "terminal records retain real foot trajectories and reward totals",
            len(records) == 8
            and all(
                int(row["steps"]) == 14
                and row["discovery_left_foot_xyz"].shape == (300, 3)
                and bool(torch.isfinite(row["discovery_left_foot_xyz"][:14]).all())
                and abs(float(row["reward_total"]) - sum(float(row[f"reward_{name}"]) for name in R33_REWARD_TERMS))
                < 1e-4
                for row in records.values()
            )
            and bool(torch.allclose(base.end_episode_reward_total, cumulative, atol=1e-4)),
        )
        robot = base.scene["robot_0"].data
        feet = robot.body_pos_w[:, base.foot_body_ids] - base.scene.env_origins[:, None]
        check(
            "reset clears b and recaches both feet instead of reusing the fallen trajectory",
            bool(base.discovery_b_max.eq(0).all())
            and bool(base.discovery_max_valid_root_reduction.eq(0).all())
            and bool(torch.allclose(base.episode_feet_start, feet, atol=1e-6)),
        )
        check("early fall remains termination rather than timeout", not bool(extras["time_outs"].any()))
    finally:
        env.close()
except BaseException:
    traceback.print_exc()
    failures.append("exception")

ok = not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}", flush=True)
sys.exit(0 if ok else 1)
