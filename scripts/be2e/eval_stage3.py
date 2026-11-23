"""Deterministic Stage 3 tactical evaluation (vs hardcoded styles + 50 Hz mirror self-play).

Checks the Stage 3 acceptance gates (plan_ac.md §6 & §8):
  1. vs Standard ``corners`` rule baseline (>= 65% win rate, balanced P0/P1 sides)
  2. Per-style win-rate breakdown across all 4 hardcoded rule styles
  3. 50 Hz mirror self-play (200+ rallies): opening serve legal rate >= 95%, mean rally hits >= 4.0

    python scripts/be2e/eval_stage3.py --headless \
      --low_level_checkpoint <s2_ckpt.pt> --high_level_checkpoint <s3_ckpt.pt>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--low_level_checkpoint", required=True)
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit low-level PD target overshoot override; otherwise read checkpoint metadata or its params/env.yaml.",
)
parser.add_argument("--high_level_checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rallies_per_suite", type=int, default=200)
parser.add_argument("--macro_steps", type=int, default=10, help="Decision cadence for baseline duels (10=5Hz, 1=50Hz).")
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import obs_layout as OL  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.pfsp_pool import PFSPOpponentPool  # noqa: E402
from badmintonlab_game.be2e.selfplay_env import SelfPlayHierarchicalVecEnv  # noqa: E402
from badmintonlab_game.be2e.stage3_eval import eval_matchup  # noqa: E402
from badmintonlab_game.be2e.tactical import load_frozen_actor_mlp  # noqa: E402
from badmintonlab_game.be2e.tactical_baseline import STYLE_NAMES  # noqa: E402
from badmintonlab_game.skill.contract import NUM_JOINTS  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.selfplay_cfg import T1Be2eSelfPlayEnvCfg  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    env_cfg = T1Be2eSelfPlayEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.selfplay.initial_phase = "warmup"
    env_cfg.selfplay.early_cross_bonus = 0.0
    env_cfg.selfplay.self_fall_penalty = 0.0
    env_cfg.selfplay.action_smooth_coef = 0.0
    env_cfg.selfplay.action_sat_coef = 0.0
    ll_contract = resolve_low_level_contract(
        args.low_level_checkpoint,
        target_overshoot_override=args.ll_overshoot_scale,
    )
    env_cfg.selfplay.ll_action_target_overshoot_scale = ll_contract["target_overshoot_scale"]
    print(
        f"[Stage3] Low-level contract: overshoot={ll_contract['target_overshoot_scale']:.3f} "
        f"source={ll_contract['contract_source']} overridden={ll_contract['overshoot_overridden']}",
        flush=True,
    )

    low_level = load_frozen_actor_mlp(
        args.low_level_checkpoint,
        device=env_cfg.sim.device,
        expected_in_dim=OL.ACTOR_DIM,
        expected_out_dim=NUM_JOINTS,
    )
    high_level = load_frozen_actor_mlp(
        args.high_level_checkpoint,
        device=env_cfg.sim.device,
        expected_in_dim=OL.HL_DIM,
        expected_out_dim=OL.HL_ACT_DIM,
    )

    raw_env = gym.make("T1-Be2e-SelfPlay-v0", cfg=env_cfg)
    pool = PFSPOpponentPool(args.num_envs, env_cfg.sim.device, initial_phase="warmup", actor_out_dim=OL.HL_ACT_DIM)
    vec_env = SelfPlayHierarchicalVecEnv(raw_env, low_level, selfplay_cfg=env_cfg.selfplay, pool=pool)

    styles_res: dict[str, dict[str, float]] = {}
    for sid, name in enumerate(STYLE_NAMES):
        res = eval_matchup(
            vec_env,
            high_level,
            mode="baseline",
            style_id=sid,
            macro_steps=args.macro_steps,
            target_rallies=args.rallies_per_suite,
        )
        styles_res[name] = res
        print(
            f"[Stage3] vs {name:19s} ({args.macro_steps*20}ms): "
            f"win={res['win_rate']:.2%} (n={res['rallies']}, decided={res['decided']}, "
            f"timeout={res['timeouts']}, unfinished={res['unfinished']}) hits={res['mean_rally_hits']:.2f} "
            f"srv_ok={res['serve_legal_rate']:.2%} (contact={res['serve_contact_rate']:.2%})",
            flush=True,
        )

    mirror_50hz = eval_matchup(
        vec_env,
        high_level,
        mode="mirror",
        style_id=0,
        macro_steps=1,
        target_rallies=args.rallies_per_suite,
        max_macro_steps=4000,
    )
    print(
        f"[Stage3] Mirror 50Hz (20ms): rallies={mirror_50hz['rallies']} "
        f"hits={mirror_50hz['mean_rally_hits']:.2f} srv_ok={mirror_50hz['serve_legal_rate']:.2%} "
        f"(contact={mirror_50hz['serve_contact_rate']:.2%}) "
        f"double_hit={mirror_50hz['double_hit_rate']:.2%}",
        flush=True,
    )

    gates = {
        "win_vs_corners_ge_65": styles_res["corners"]["win_rate"] >= 0.65,
        "mirror_50hz_serve_ge_95": mirror_50hz["serve_legal_rate"] >= 0.95,
        "mirror_50hz_hits_ge_4": mirror_50hz["mean_rally_hits"] >= 4.0,
    }
    gates["passed"] = all(gates.values())
    result = {
        "low_level_checkpoint": os.path.abspath(args.low_level_checkpoint),
        "high_level_checkpoint": os.path.abspath(args.high_level_checkpoint),
        "low_level_contract": ll_contract,
        "vs_baseline": styles_res,
        "mirror_50hz": mirror_50hz,
        "stage3_gate": gates,
    }
    out = args.output or os.path.join(os.path.dirname(os.path.abspath(args.high_level_checkpoint)), "stage3_eval.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[Stage3] Gate={'PASS' if gates['passed'] else 'FAIL'} | Saved -> {out}", flush=True)
    vec_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
    os._exit(0)
