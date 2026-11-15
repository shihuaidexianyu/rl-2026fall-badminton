"""Bounded, zero-action checks for goal delivery and new-data transition wiring."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", required=True)
parser.add_argument("--output", required=True, type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
env = None
try:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.gait_goal import GaitGoalCfg

    cfg = GaitGoalCfg()
    cfg.scene.num_envs = 16
    cfg.seed = 43
    cfg.log_dir = None
    cfg.reference_path = args.reference
    env = RslRlVecEnvWrapper(gym.make("BadmintonLab-GaitGoal-v0", cfg=cfg), clip_actions=100.)
    base = env.unwrapped
    obs = env.get_observations()
    assert obs["policy"].shape == (16, 206) and obs["critic"].shape == (16, 238)
    checks = 0
    max_clock = 0.
    episodes = []
    original = base._episode_log

    def record(ids, success, fell):
        result = original(ids, success, fell)
        for index in ids.tolist():
            episodes.append({"duration_s": float(base.clock[index]), "fell": bool(fell[index]),
                             "successful_commands": int(base.successful_commands[index]),
                             "initial_distance_m": float(base.initial_distance[index])})
        return result

    base._episode_log = record
    for step in range(340):
        with torch.inference_mode():
            obs, _, _, extras = env.step(torch.zeros(16, 23, device=base.device))
        assert extras["motion_prior_next"].shape == (16, 34)
        assert torch.isfinite(extras["motion_prior_next"]).all()
        assert ((extras["motion_prior_active"] >= 0) & (extras["motion_prior_active"] <= 1)).all()
        max_clock = max(max_clock, float(base.clock.max()))
        new = (base.issued_commands > 0) & ((base.clock-base.command_issue).abs() < 1e-4)
        if new.any():
            ids = new.nonzero().flatten()
            distance = (base.stand_target[ids]-base.robot.data.root_pos_w[ids, :2]
                        + base.scene.env_origins[ids, :2]).norm(dim=-1)
            assert (distance >= .4-1e-5).all() and (distance <= 1.+1e-5).all()
            torch.testing.assert_close(base.deadline[ids]-base.command_issue[ids], torch.full_like(distance, 5.))
            torch.testing.assert_close(obs["policy"][ids, 197], torch.full_like(distance, 1.25), atol=1e-5, rtol=0)
            torch.testing.assert_close(obs["policy"][ids, 192:194].norm(dim=-1), distance, atol=1e-5, rtol=0)
            assert not base.require_hit[ids].any()
            checks += len(ids)
        if step % 100 == 0:
            print(f"[目标检查] step={step}, command_checks={checks}, max_clock={max_clock:.2f}", flush=True)
    assert checks > 0
    result = {"passed": True, "command_delivery_checks": checks, "num_envs": 16, "steps": 340,
              "maximum_episode_clock_s": max_clock, "episodes": episodes,
              "teacher_is_none": base.teacher is None,
              "expert_transition_count": len(base.motion_prior_reference_features)-1,
              "note": "Checks target delivery and reset-before features. Zero-action falls are retained; no learned capability asserted."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print("[目标检查通过] "+json.dumps({k: v for k, v in result.items() if k != "episodes"}), flush=True)
except Exception:
    traceback.print_exc()
    app.app.post_quit(1)
    raise
finally:
    if env is not None:
        env.close()
    app.close()
