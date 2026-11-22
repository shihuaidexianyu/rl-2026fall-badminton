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
from badmintonlab_game.be2e.pfsp_pool import MATCH_BASE, MATCH_SELF, PFSPOpponentPool  # noqa: E402
from badmintonlab_game.be2e.selfplay_env import SelfPlayHierarchicalVecEnv  # noqa: E402
from badmintonlab_game.be2e.tactical import load_frozen_actor_mlp  # noqa: E402
from badmintonlab_game.be2e.tactical_baseline import STYLE_NAMES  # noqa: E402
from badmintonlab_game.skill.contract import NUM_JOINTS  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.selfplay_cfg import T1Be2eSelfPlayEnvCfg  # noqa: E402


class _DeterministicPolicyShim:
    """Adapter exposing ``act(TensorDict)`` as deterministic inference for self-play evaluation."""

    def __init__(self, actor: torch.nn.Module):
        self.actor = actor

    @torch.no_grad()
    def act(self, obs_td) -> torch.Tensor:
        return self.actor(obs_td["policy"])


@torch.no_grad()
def _eval_matchup(
    vec_env: SelfPlayHierarchicalVecEnv,
    hl_actor: torch.nn.Module,
    *,
    mode: str,
    style_id: int,
    macro_steps: int,
    target_rallies: int,
    max_macro_steps: int = 800,
) -> dict[str, float]:
    n = vec_env.court_count
    base = vec_env.unwrapped
    balanced_side = torch.arange(n, device=vec_env.device) % 2
    vec_env.set_macro_steps_range(macro_steps, macro_steps)
    vec_env.pool.auto_promote = False
    vec_env.pool.in_selfplay = mode == "mirror"
    vec_env.set_live_policy(_DeterministicPolicyShim(hl_actor))

    # Unbiased full-cohort waves: wait for 100% of wave courts to finish 1 rally and index by env_id
    outcomes_win: list[bool] = []
    outcomes_finished: list[bool] = []
    outcomes_decided: list[bool] = []
    outcomes_timeout: list[bool] = []
    outcomes_hits: list[float] = []
    outcomes_srv_flt: list[bool] = []
    outcomes_srv_contact: list[bool] = []
    outcomes_srv_legal: list[bool] = []
    outcomes_server: list[int] = []
    outcomes_learner_side: list[int] = []
    outcomes_dbl: list[bool] = []
    outcomes_fall: list[bool] = []
    outcomes_learner_fall: list[bool] = []

    while len(outcomes_hits) < target_rallies:
        vec_env.reset()
        vec_env.pool.match_type.fill_(MATCH_SELF if mode == "mirror" else MATCH_BASE)
        vec_env.pool.baseline_style.fill_(style_id)
        vec_env.pool.learner_side.copy_(balanced_side)
        # reset() builds observations from the randomized assignment made by assign_on_reset().
        # The action loop below rebuilds them after these deterministic overrides, including after
        # every automatic mid-wave reset performed by step().
        wave_done = torch.zeros(n, dtype=torch.bool, device=vec_env.device)
        wave_win = [False] * n
        wave_dec = [False] * n
        wave_tout = [False] * n
        wave_hits = [0.0] * n
        wave_srv = [False] * n
        wave_srv_contact = [False] * n
        wave_srv_legal = [False] * n
        wave_server = base.initial_hitter.cpu().tolist()
        wave_learner = balanced_side.cpu().tolist()
        wave_dbl = [False] * n
        wave_fall = [False] * n
        wave_learner_fall = [False] * n

        for _ in range(max_macro_steps):
            vec_env.pool.match_type.fill_(MATCH_SELF if mode == "mirror" else MATCH_BASE)
            vec_env.pool.baseline_style.fill_(style_id)
            vec_env.pool.learner_side.copy_(balanced_side)
            # step() can reset finished courts and randomize their assignment before returning obs_td.
            # Recompute after restoring the deterministic assignment so observation extraction, action
            # routing, and outcome bookkeeping all refer to the same learner side on EVERY macro-step.
            obs_td = vec_env._refresh_hl_obs()
            action = hl_actor(obs_td["policy"])
            obs_td, _, done, extras = vec_env.step(action)
            newly = done.bool() & (~wave_done)
            if newly.any():
                ds = vec_env.last_done_stats
                ds_ids = ds["done_ids"].tolist() if ds else []
                id_to_pos = {cid: pos for pos, cid in enumerate(ds_ids)}
                ids = newly.nonzero(as_tuple=False).squeeze(-1).tolist()
                tout = extras["time_outs"].bool()
                for i in ids:
                    wave_done[i] = True
                    is_dec = not bool(tout[i].item())
                    wave_dec[i] = is_dec
                    wave_tout[i] = not is_dec
                    pos = id_to_pos.get(i, -1)
                    if pos < 0:
                        raise RuntimeError(f"Stage 3: done court {i} is missing from last_done_stats")
                    winner = int(ds["winner"][pos].item())
                    learner_side = int(ds["learner_side"][pos].item())
                    # Rewards also contain shaping and are not a source of match truth. Use the
                    # latched pre-reset winner and opening learner side; timeouts/invalid winners
                    # remain non-wins and are counted in the all-trial denominator below.
                    wave_win[i] = is_dec and winner in (0, 1) and winner == learner_side
                    wave_hits[i] = float(ds["hits"][pos].item())
                    wave_server[i] = int(ds["server"][pos].item())
                    wave_srv_contact[i] = bool(ds["serve_contact"][pos].item())
                    wave_srv_legal[i] = bool(ds["serve_legal"][pos].item())
                    wave_srv[i] = bool(ds["serve_fault"][pos].item())
                    wave_dbl[i] = bool(ds["double_hit"][pos].item())
                    wave_fall[i] = bool(ds["fall"][pos].item())
                    wave_learner_fall[i] = bool(ds["learner_fall"][pos].item())
            if wave_done.all():
                break

        # Courts still active at the budget boundary have not been reset, so their sticky opening-serve
        # and fall events (and current hit count) are exact first-episode facts. Preserve those facts
        # instead of treating every unfinished trial as if nothing had happened.
        for i in (~wave_done).nonzero(as_tuple=False).squeeze(-1).tolist():
            server = wave_server[i]
            learner = wave_learner[i]
            wave_hits[i] = float(base.hit_count[i].sum().item())
            wave_srv_contact[i] = bool(base.serve_contact[i, server].item())
            wave_srv_legal[i] = bool(base.serve_legal[i, server].item())
            wave_srv[i] = bool(base.serve_height_fault[i].item())
            wave_dbl[i] = bool(base.double_hit_fault[i].item())
            wave_fall[i] = bool(vec_env._fall_penalized[i].any().item())
            wave_learner_fall[i] = bool(vec_env._fall_penalized[i, learner].item())

        # Every scheduled first episode contributes exactly one trial, including courts that exhaust
        # max_macro_steps without finishing. Previously only done courts were appended, so an unfinished
        # or early-failed slot disappeared and a later wave could replace it in the acceptance sample.
        done_mask = wave_done.cpu().tolist()
        for i in range(n):
            outcomes_win.append(wave_win[i])
            outcomes_finished.append(done_mask[i])
            outcomes_decided.append(wave_dec[i])
            outcomes_timeout.append(wave_tout[i])
            outcomes_hits.append(wave_hits[i])
            outcomes_srv_flt.append(wave_srv[i])
            outcomes_srv_contact.append(wave_srv_contact[i])
            outcomes_srv_legal.append(wave_srv_legal[i])
            outcomes_server.append(wave_server[i])
            outcomes_learner_side.append(wave_learner[i])
            outcomes_dbl.append(wave_dbl[i])
            outcomes_fall.append(wave_fall[i])
            outcomes_learner_fall.append(wave_learner_fall[i])

    k = min(len(outcomes_hits), target_rallies)
    finished = sum(outcomes_finished[:k])
    decided = sum(outcomes_decided[:k])
    timeouts = sum(outcomes_timeout[:k])
    unfinished = k - finished
    wins = sum(outcomes_win[:k])
    denom = max(k, 1)
    legal_serves = sum(outcomes_srv_legal[:k])
    serve_contacts = sum(outcomes_srv_contact[:k])
    learner_serve_ids = [i for i in range(k) if outcomes_server[i] == outcomes_learner_side[i]]
    learner_serve_n = len(learner_serve_ids)
    learner_legal_serves = sum(outcomes_srv_legal[i] for i in learner_serve_ids)
    return {
        "rallies": k,
        "finished": finished,
        "decided": decided,
        "timeouts": timeouts,
        "unfinished": unfinished,
        "win_rate": wins / denom,
        "decided_win_rate": wins / max(decided, 1),
        "timeout_rate": timeouts / denom,
        "mean_rally_hits": sum(outcomes_hits[:k]) / denom,
        # Both players use the same policy in mirror mode, so the gated metric covers ALL opening
        # serve opportunities. The learner-side-only breakdown is reported separately for baseline
        # matchups, where the opponent is not the learned policy.
        "serve_opportunities": k,
        "serve_contacts": serve_contacts,
        "legal_serves": legal_serves,
        "serve_contact_rate": serve_contacts / denom,
        "serve_legal_rate": legal_serves / denom,
        "serve_high_fault_rate": sum(outcomes_srv_flt[:k]) / denom,
        "learner_serve_opportunities": learner_serve_n,
        "learner_serve_legal_rate": learner_legal_serves / max(learner_serve_n, 1),
        "double_hit_rate": sum(outcomes_dbl[:k]) / denom,
        "any_fall_rate": sum(outcomes_fall[:k]) / denom,
        "learner_fall_rate": sum(outcomes_learner_fall[:k]) / denom,
        "macro_steps": macro_steps,
    }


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
        res = _eval_matchup(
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

    mirror_50hz = _eval_matchup(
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
