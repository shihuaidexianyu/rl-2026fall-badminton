"""Actual-physics smoke checks for the 4 s complete command task.

Run after ``source /personal_fast_storage/badminton/activate.sh``:
``python tests/isaac/check_command_complete.py``. Zero/small actions are a
semantics probe, not a policy-quality evaluation.
"""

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


holder = []
try:
    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import (
        CommandTrainEnv,
        CommandTrainEnvCfg,
    )
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper

    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 8
    cfg.seed = 1007
    cfg.complete_task = True
    cfg.aux_episode_steps = (200, 200)
    cfg.aux_target_time_s = (0.60, 0.60)
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    base.command_design = {
        "active": torch.tensor([True] * 4 + [False] * 4, device=base.device),
        "serve": torch.zeros(8, dtype=torch.bool, device=base.device),
    }
    env = LearnerVecEnvWrapper(base)
    holder.append(env)
    env.reset()
    zero = torch.zeros((8, 23), device=base.device)
    probe = torch.linspace(-0.01, 0.01, 23, device=base.device).expand(8, -1)
    episodes = {}
    timeout_steps = 0
    residual = 0.0
    action_error = 0.0
    active_braking = 0.0
    premature_hold_reward = 0.0
    post_close_reward_finite = True
    late_command_violations = 0
    for step in range(200):
        action = probe if step == 100 else zero
        _, _, _, extras = env.step(action)
        if step == 100:
            expected = torch.cat((probe, torch.zeros_like(probe)), dim=-1)
            action_error = float((base.action_manager.action - expected).abs().max())
        timeout_steps += int(extras["time_outs"].any())
        residual = max(residual, float(extras["log"]["Reward/residual_abs"].max()))
        active_braking = max(
            active_braking,
            float(extras["log"]["Reward/braking"][base.command.active].abs().max())
            if bool(base.command.active.any())
            else 0.0,
        )
        if step < 199:
            premature_hold_reward = max(premature_hold_reward, float(extras["log"]["Reward/hold"].abs().max()))
        if step >= 100:
            post_close_reward_finite &= all(
                bool(torch.isfinite(extras["log"][f"Reward/{name}"]).all())
                for name in ("balance", "stability", "braking", "hold")
            )
        late = base.command.clock > base.episode_target_time + 0.06
        late_command_violations += int((late & base.command.active).sum())
        for record in base.pop_eval_episodes():
            for row, env_id in enumerate(record["env_ids"].tolist()):
                if env_id not in episodes:
                    episodes[env_id] = {key: value[row].cpu() for key, value in record.items()}

    active = [episodes[i] for i in range(4)]
    stand = [episodes[i] for i in range(4, 8)]
    check(
        "episodes end at 200 steps or on a severe fall, never at first hold",
        all(int(row["steps"]) == 200 or bool(row["severe_fall"]) for row in episodes.values()),
        str([(int(row["steps"]), bool(row["severe_fall"])) for row in episodes.values()]),
    )
    check("no complete episode was a safety timeout", timeout_steps == 0, f"timeout steps={timeout_steps}")
    check("no early reset at the first valid hold", len(episodes) == 8, f"Count={len(episodes)}")
    check("hit commands still close after about 50 ms", late_command_violations == 0)
    check("actions continue updating after command close", action_error < 1e-6, f"max error={action_error:.2e}")
    check("post-close balance/stability/braking/hold terms stay finite", post_close_reward_finite)
    check("reward components add up", residual < 1e-5, f"max residual={residual:.2e}")
    check("active strike windows pay no braking cost", active_braking == 0.0)
    check("hold reward is never paid per step before termination", premature_hold_reward == 0.0)
    check(
        "active swing completion is paid exactly once",
        all(int(row["completion_count"]) == 1 for row in active),
    )
    check(
        "pure standing never receives swing completion",
        all(int(row["completion_count"]) == 0 for row in stand),
    )
    check(
        "terminal hold reward is exactly once iff final hold succeeds",
        all(int(row["hold_count"]) == int(bool(row["hold"])) for row in episodes.values()),
    )
    check(
        "full success requires target swing, final hold and no severe fall",
        all(
            bool(row["full_success"])
            == (bool(row["target_swing"]) and bool(row["hold"]) and not bool(row["severe_fall"]))
            for row in active
        ),
    )
    check(
        "final hold requires 50 consecutive valid steps and no severe fall",
        all(
            bool(row["hold"]) == (int(row["hold_streak"]) >= 50 and not bool(row["severe_fall"]))
            for row in episodes.values()
        ),
    )
    check(
        "signed target speeds and 16-step swing histories are recorded",
        all(
            int(torch.isfinite(row["target_actual_normal_speed_mps"])) == 1
            and int(torch.isfinite(row["target_command_normal_speed_mps"])) == 1
            and tuple(row["swing_time_left_s"].shape) == (16,)
            and int(torch.isfinite(row["swing_actual_normal_speed_mps"]).sum()) >= 10
            for row in active
        ),
    )

    # The zero-action physical probe falls before any terminal hold bonus. Use
    # an explicitly synthetic final-state probe to exercise the positive +1
    # settlement without claiming that zero actions can stand for four seconds.
    env.reset()
    base.pop_eval_episodes()
    base.rally_steps.fill_(199)
    base.episode_end.fill_(200)
    base.fall_count.zero_()
    base.hold_paid.zero_()
    base.hold_count.zero_()
    base.hold_streak.zero_()
    base.raw_joint.copy_(base.episode_active)
    base.completion_paid.copy_(base.episode_active)
    base.completion_count.copy_(base.episode_active.long())
    base._update_hold = lambda: base.hold_streak.fill_(50)
    base._severe_now = lambda: torch.zeros(8, dtype=torch.bool, device=base.device)
    _, _, _, extras = env.step(zero)
    forced = {}
    for record in base.pop_eval_episodes():
        for row, env_id in enumerate(record["env_ids"].tolist()):
            forced[env_id] = {key: value[row].cpu() for key, value in record.items()}
    check(
        "synthetic terminal state pays one +1 hold reward to active and standing episodes",
        len(forced) == 8
        and all(bool(row["hold"]) and int(row["hold_count"]) == 1 for row in forced.values())
        and bool((extras["log"]["Reward/hold"] == 1).all()),
    )
    check(
        "synthetic full success is active-only while pure standing still receives hold",
        all(bool(forced[i]["full_success"]) for i in range(4))
        and all(not bool(forced[i]["full_success"]) and int(forced[i]["completion_count"]) == 0 for i in range(4, 8)),
    )
except BaseException:
    traceback.print_exc()
    failures.append("exception")
try:
    if holder:
        holder[0].close()
except BaseException:
    traceback.print_exc()
    failures.append("close exception")

ok = not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}", flush=True)
sys.exit(0 if ok else 1)
