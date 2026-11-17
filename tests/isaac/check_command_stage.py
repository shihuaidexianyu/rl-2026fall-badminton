"""Actual-physics checks for finite ball-free command episodes (P0).

Run: ``python tests/isaac/check_command_stage.py``. Exit 0 only if every check
passes. Zero actions are a semantics probe, not a learning evaluation.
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
    base = CommandTrainEnv(cfg)
    base.record_evaluation = True
    base.command_design = {
        "active": torch.tensor([True] * 4 + [False] * 4, device=base.device),
        "serve": torch.zeros(8, dtype=torch.bool, device=base.device),
    }
    env = LearnerVecEnvWrapper(base)
    holder.append(env)
    obs, _ = env.reset()
    check("actor batch is (8,103)", tuple(obs["policy"].shape) == (8, 103), str(tuple(obs["policy"].shape)))
    check("privileged batch is (8,6)", tuple(obs["privileged"].shape) == (8, 6))
    check("ball-free privileged values are exactly zero", bool((obs["privileged"] == 0).all()))
    episodes = {}
    close_violations = 0
    timeout_steps = 0
    residual = 0.0
    for _ in range(100):
        obs, reward, done, extras = env.step(torch.zeros((8, 23), device=base.device))
        timeout_steps += int(extras["time_outs"].any())
        residual = max(residual, float(extras["log"]["Reward/residual_abs"].max()))
        command = base.command
        late = command.clock > base.episode_target_time + 0.06
        close_violations += int((late & command.active).sum())
        for record in base.pop_eval_episodes():
            for row, env_id in enumerate(record["env_ids"].tolist()):
                if env_id not in episodes:
                    episodes[env_id] = {key: value[row].cpu() for key, value in record.items()}
        if len(episodes) == 8:
            break
    check("all eight finite episodes ended", len(episodes) == 8, f"Count={len(episodes)}")
    check("no auxiliary ending was a timeout", timeout_steps == 0, f"steps with timeout={timeout_steps}")
    check("hit command closes after about 50 ms", close_violations == 0, f"violations={close_violations}")
    check("reward components add up", residual < 1e-5, f"max residual={residual:.2e}")
    active = [episodes[i] for i in range(4) if i in episodes]
    stand = [episodes[i] for i in range(4, 8) if i in episodes]
    check(
        "each active episode pays completion exactly once",
        len(active) == 4 and all(int(row["completion_count"]) == 1 for row in active),
        str([int(row["completion_count"]) for row in active]),
    )
    check(
        "standing episodes never receive swing completion",
        len(stand) == 4 and all(int(row["completion_count"]) == 0 for row in stand),
    )
    check(
        "target-time errors are actual finite samples",
        len(active) == 4 and all(bool(torch.isfinite(row["normal_position_m"])) for row in active),
    )
    check(
        "all episodes end in the configured 1.2–1.5 s range without a severe fall",
        len(episodes) == 8
        and all(60 <= int(row["steps"]) <= 75 and not bool(row["severe_fall"]) for row in episodes.values()),
        str([(int(row["steps"]), bool(row["severe_fall"])) for row in episodes.values()]),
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
