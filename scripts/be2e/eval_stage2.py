"""Frozen deterministic Stage 2 acceptance gate evaluator (plan_ac.md §5.3).

Evaluates one explicitly selected 1 ms task across all three Stage 2 suites without re-instantiating USD:
  1. Official static-drop serve (1,024 trials, EventsCfg golden spawn + +-0.20 m / +-0.15 rad jitter)
  2. Full-court holdout receive (2,048 trials, 0-2.5 m move, paired shot_arc = -0.8 vs +0.8)
  3. 3-shot continuous rally (512 trials, consecutive 3-shot legal & no-fall rate)

    python scripts/be2e/eval_stage2.py --headless --task T1-Be2e-Hit2B-v0 \
      --checkpoint logs/rsl_rl/t1_be2e_hit/<run>/model_N.pt

The evaluator selects the 1 ms counterpart of compatible Stage 2 checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

STAGE2_TASKS = ("T1-Be2e-Hit2B-v0", "T1-Be2e-Hit2BPolish-v0", "T1-Be2e-Hit2C-v0")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True, choices=STAGE2_TASKS, help="1 ms task used for acceptance evaluation.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit low-level PD target overshoot override; otherwise read checkpoint metadata or its params/env.yaml.",
)
parser.add_argument("--output", default=None)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--serve_trials", type=int, default=1024)
parser.add_argument("--receive_trials", type=int, default=2048)
parser.add_argument("--rally_trials", type=int, default=512)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument(
    "--force_preview_refresh",
    action="store_true",
    help="A/B check: recompute every active ball preview each control step instead of using countdown caching.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.motion_metrics import summarize_shot_motion  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.skill_ladder import SkillLadderCfg  # noqa: E402
from badmintonlab_game.be2e.stage2_feed_plan import Stage2FeedPlan  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import (  # noqa: E402
    Be2eHit2CPPORunnerCfg,
    Be2eHitPolishPPORunnerCfg,
    Be2eHitPPORunnerCfg,
)
from badmintonlab_game.tasks.direct.t1_be2e.hit_cfg import (  # noqa: E402
    T1Be2eHit2BEnvCfg,
    T1Be2eHit2BPolishEnvCfg,
    T1Be2eHit2CEnvCfg,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()

TASK_ENV_CFGS = {
    "T1-Be2e-Hit2B-v0": T1Be2eHit2BEnvCfg,
    "T1-Be2e-Hit2BPolish-v0": T1Be2eHit2BPolishEnvCfg,
    "T1-Be2e-Hit2C-v0": T1Be2eHit2CEnvCfg,
}
TASK_AGENT_CFGS = {
    "T1-Be2e-Hit2B-v0": Be2eHitPPORunnerCfg,
    "T1-Be2e-Hit2BPolish-v0": Be2eHitPolishPPORunnerCfg,
    "T1-Be2e-Hit2C-v0": Be2eHit2CPPORunnerCfg,
}


def _run_suite(
    vec_env: Be2eVecEnv,
    actor,
    weights: tuple[float, float, float, float],
    target_trials: int,
    max_steps: int,
    *,
    suite_seed: int,
    receive_dist: float = 2.50,
    fixed_arc_pair: bool = False,
    rally_shots: int = 3,
    force_preview_refresh: bool = False,
) -> tuple[list[dict[str, float]], list[tuple[int, bool, bool, bool]], float]:
    """Return first-shot records, (legal, fell, finished, task_done) rally trials, and mean watts."""
    base = vec_env.unwrapped
    base.hit_task_weights = torch.tensor(weights, device=base.device, dtype=torch.float)
    base.cur_receive_dist = float(receive_dist)
    base.cfg.hit.rally_max_shots = (rally_shots, rally_shots)
    base.cfg.hit.moving_start_prob_2b = 0.0

    n = base.num_envs
    wave_size = n - n % 2 if fixed_arc_pair else n
    if wave_size == 0 or target_trials <= 0:
        raise ValueError("Evaluation requires positive trial counts and at least two courts for paired receive")
    num_waves = (target_trials + wave_size - 1) // wave_size
    shot_records_out: list[dict[str, float]] = []
    rally_outcomes: list[tuple[int, bool, bool, bool]] = []
    power_acc = 0.0
    power_steps = 0

    for wave_idx in range(num_waves):
        wave_m = min(wave_size, target_trials - wave_idx * wave_size)
        if fixed_arc_pair:
            # Preserve both arc denominators on a partial final wave instead of slicing only low-arc envs.
            half = n // 2
            n_lo = min(half, (wave_m + 1) // 2)
            n_hi = wave_m - n_lo
            selected_ids = torch.cat(
                (torch.arange(n_lo, device=base.device), torch.arange(half, half + n_hi, device=base.device))
            )
        else:
            selected_ids = torch.arange(wave_m, device=base.device)
        selected_mask = torch.zeros(n, dtype=torch.bool, device=base.device)
        selected_mask[selected_ids] = True

        base.record_shots = False
        base.eval_feed_plan = Stage2FeedPlan(n, base.device, suite_seed + wave_idx, fixed_arc_pair)
        obs, _ = vec_env.reset()
        base.shot_records.clear()
        base.record_shots = True
        # Wait for every selected env to finish its first episode. Unselected envs still simulate but are
        # marked done for cohort bookkeeping and never contribute records or acceptance denominators.
        wave_done = ~selected_mask
        wave_episode_ids = base.episode_id.clone()
        wave_shots: list[dict[str, float] | None] = [None] * n
        wave_episode_records: list[list[dict[str, float]]] = [[] for _ in range(n)]
        wave_rallies: list[tuple[int, bool, bool, bool] | None] = [None] * n
        rec_cursor = 0

        for _ in range(max_steps):
            if force_preview_refresh:
                base._prev_dirty.fill_(True)
            with torch.no_grad():
                action = actor.act_inference(obs)
                obs, _, dones, _ = vec_env.step(action)
                active_mask = ~wave_done
                if active_mask.any():
                    power_acc += float(base.last_mech_power_w[active_mask].mean().item())
                    power_steps += 1

            # Accept only records from the episode_id assigned at this wave's reset. A later episode on
            # the same env can never replace an early failure or fill a missing first-episode result.
            while rec_cursor < len(base.shot_records):
                rec = base.shot_records[rec_cursor]
                rec_cursor += 1
                eid = int(rec.get("env_id", -1))
                if 0 <= eid < n and int(rec.get("episode_id", -1)) == int(wave_episode_ids[eid].item()):
                    wave_episode_records[eid].append(rec)
                    if wave_shots[eid] is None:
                        wave_shots[eid] = rec

            new_done = dones.bool() & (~wave_done)
            done_ids = new_done.nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids) > 0:
                wave_done[done_ids] = True
            if wave_done.all():
                break

        # Emit explicit unfinished records at the evaluation budget boundary. These retain contact/arc
        # facts but finished=0, so they stay in every denominator. Only the three-shot rally gate reads
        # finished/task_done; the serve and receive gates count legal_in and fell on the record itself.
        unfinished_ids = (~wave_done).nonzero(as_tuple=False).squeeze(-1)
        base._record_completed_shots(unfinished_ids, finished=False)
        while rec_cursor < len(base.shot_records):
            rec = base.shot_records[rec_cursor]
            rec_cursor += 1
            eid = int(rec.get("env_id", -1))
            if 0 <= eid < n and int(rec.get("episode_id", -1)) == int(wave_episode_ids[eid].item()):
                wave_episode_records[eid].append(rec)
                if wave_shots[eid] is None:
                    wave_shots[eid] = rec

        for i in selected_ids.tolist():
            records = wave_episode_records[i]
            if not records or wave_shots[i] is None:
                raise RuntimeError(f"Stage 2: env {i} has no result for first episode {wave_episode_ids[i].item()}")
            if fixed_arc_pair:
                wave_shots[i]["arc_pair_id"] = wave_idx * (n // 2) + i % (n // 2)
            total_legal = sum(int(rec["legal_in"] > 0.5) for rec in records)
            fell = any(rec["fell"] > 0.5 for rec in records)
            finished = any(rec["finished"] > 0.5 for rec in records)
            task_done = any(rec.get("task_done", 0.0) > 0.5 for rec in records)
            if bool(wave_done[i].item()) != finished:
                raise RuntimeError(f"Stage 2: done/finished mismatch for env {i}, episode {wave_episode_ids[i].item()}")
            wave_rallies[i] = (total_legal, fell, finished, task_done)
            shot_records_out.append(wave_shots[i])
            rally_outcomes.append(wave_rallies[i])

    base.record_shots = False
    base.eval_feed_plan = None
    mean_power_w = power_acc / max(power_steps, 1)
    return shot_records_out[:target_trials], rally_outcomes[:target_trials], mean_power_w


def main():
    torch.manual_seed(args.seed)
    env_cfg = TASK_ENV_CFGS[args.task]()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.hit_curriculum.enabled = False
    env_cfg.hit_curriculum.use_skill_ladder = False
    env_cfg.hit.pool_fraction = 0.0
    env_cfg.hit.ball_obs_noise_m = 0.0
    env_cfg.hit.inflight_push_prob = 0.0
    env_cfg.episode_length_s = 16.0
    ll_contract = resolve_low_level_contract(
        args.checkpoint,
        target_overshoot_override=args.ll_overshoot_scale,
        stage2_eval_task=args.task,
    )
    env_cfg.action_target_overshoot_scale = ll_contract["target_overshoot_scale"]
    print(
        f"[Stage2] Low-level contract: overshoot={ll_contract['target_overshoot_scale']:.3f} "
        f"source={ll_contract['contract_source']} overridden={ll_contract['overshoot_overridden']}",
        flush=True,
    )

    agent_cfg = TASK_AGENT_CFGS[args.task]()
    agent_cfg.seed = args.seed

    vec_env = Be2eVecEnv(gym.make(args.task, cfg=env_cfg))
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=vec_env.device)
    init_s, min_s, max_s = per_joint_std_bounds(vec_env.unwrapped.joint_names)
    runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy.eval()

    # 1. Serve suite (1,024 trials)
    srv_rec, _, srv_w = _run_suite(
        vec_env,
        actor,
        (0.0, 1.0, 0.0, 0.0),
        args.serve_trials,
        max_steps=900,
        suite_seed=args.seed,
        force_preview_refresh=args.force_preview_refresh,
    )
    srv_n = max(len(srv_rec), 1)
    srv_legal = sum(r["legal_in"] for r in srv_rec) / srv_n
    srv_high = sum(r["high_serve_fault"] for r in srv_rec) / srv_n
    srv_fall = sum(r["fell"] for r in srv_rec) / srv_n

    # 2. Full-court holdout receive suite (2,048 trials, paired shot_arc = -0.8 vs +0.8)
    rec_rec, _, rec_w = _run_suite(
        vec_env,
        actor,
        (0.0, 0.0, 1.0, 0.0),
        args.receive_trials,
        max_steps=1500,
        suite_seed=args.seed + 1000003,
        receive_dist=2.50,
        fixed_arc_pair=True,
        force_preview_refresh=args.force_preview_refresh,
    )
    rec_n = max(len(rec_rec), 1)
    rec_contact = sum(r["contact"] for r in rec_rec) / rec_n
    rec_net = sum(r["net_cross"] for r in rec_rec) / rec_n
    rec_legal = sum(r["legal_in"] for r in rec_rec) / rec_n
    rec_fall = sum(r["fell"] for r in rec_rec) / rec_n
    rec_lo = [r["legal_in"] for r in rec_rec if r["shot_arc"] < 0.0]
    rec_hi = [r["legal_in"] for r in rec_rec if r["shot_arc"] > 0.0]
    rec_lo_legal = sum(rec_lo) / max(len(rec_lo), 1)
    rec_hi_legal = sum(rec_hi) / max(len(rec_hi), 1)
    errs = torch.tensor([r["land_err"] for r in rec_rec if r["legal_in"] > 0.5 and r["land_err"] == r["land_err"]])
    med_err = float(errs.median().item()) if errs.numel() > 0 else float("inf")
    legal_arc_heights = {"low": {}, "high": {}}
    for rec in rec_rec:
        if rec["legal_in"] > 0.5 and rec["actual_net_z"] == rec["actual_net_z"]:
            key = "low" if rec["shot_arc"] < 0.0 else "high"
            legal_arc_heights[key][rec["arc_pair_id"]] = rec["actual_net_z"]
    low, high = legal_arc_heights["low"], legal_arc_heights["high"]
    paired_heights = torch.tensor([high[i] - low[i] for i in sorted(low.keys() & high.keys())])
    arc_sep = float(paired_heights.median().item()) if paired_heights.numel() else 0.0
    motion_cfg = SkillLadderCfg()
    rec_motion = summarize_shot_motion(
        rec_rec,
        forehand_y=-motion_cfg.l0_min_side_y,
        backhand_y=motion_cfg.l0_bh_min_y,
        max_yaw_rad=motion_cfg.l0_max_yaw_rad,
        min_face_align=env_cfg.hit_rewards.face_min_align,
    )

    # 3. 3-shot continuous rally suite (512 trials)
    _, ral_out, ral_w = _run_suite(
        vec_env,
        actor,
        (0.0, 0.0, 0.0, 1.0),
        args.rally_trials,
        max_steps=1200,
        suite_seed=args.seed + 2000006,
        receive_dist=2.20,
        rally_shots=3,
        force_preview_refresh=args.force_preview_refresh,
    )
    ral_n = max(len(ral_out), 1)
    ral_3shot = sum(1 for (cnt, fell, _, task_done) in ral_out if task_done and cnt >= 3 and not fell) / ral_n

    gates = {
        "serve_legal_96": srv_legal >= 0.96,
        "serve_high_0p5": srv_high <= 0.005,
        "serve_fall_1p0": srv_fall <= 0.01,
        "receive_legal_80": rec_legal >= 0.80,
        "receive_err_085": med_err <= 0.85,
        "receive_arc_sep_090": arc_sep >= 0.90,
        "receive_fall_4p0": rec_fall <= 0.04,
        "rally_3shot_65": ral_3shot >= 0.65,
    }
    gates["passed"] = all(gates.values())
    result = {
        "task": args.task,
        "checkpoint": os.path.abspath(args.checkpoint),
        "low_level_contract": ll_contract,
        "preview_cache": {"forced_refresh_each_step": bool(args.force_preview_refresh)},
        "serve": {
            "trials": len(srv_rec),
            "legal_rate": srv_legal,
            "high_fault_rate": srv_high,
            "fall_rate": srv_fall,
            "mean_power_w": srv_w,
        },
        "receive": {
            "trials": len(rec_rec),
            "contact_rate": rec_contact,
            "net_cross_rate": rec_net,
            "legal_rate": rec_legal,
            "arc_low_trials": len(rec_lo),
            "arc_high_trials": len(rec_hi),
            "arc_pairs": min(len(rec_lo), len(rec_hi)),
            "arc_pairs_with_legal_heights": paired_heights.numel(),
            "arc_low_legal_rate": rec_lo_legal,
            "arc_high_legal_rate": rec_hi_legal,
            "median_land_err_m": med_err,
            "arc_net_z_sep_m": arc_sep,
            "fall_rate": rec_fall,
            "mean_power_w": rec_w,
            "motion_diagnostics": rec_motion,
        },
        "rally3": {"trials": len(ral_out), "three_shot_clean_rate": ral_3shot, "mean_power_w": ral_w},
        "stage2_gate": gates,
    }
    print(
        f"[Stage2] Serve(n={len(srv_rec)}): legal={srv_legal:.2%} high={srv_high:.2%} fall={srv_fall:.2%} ({srv_w:.0f}W) | "
        f"Receive(n={len(rec_rec)}): legal={rec_legal:.2%} [cnt={rec_contact:.1%} net={rec_net:.1%} lo={rec_lo_legal:.1%} hi={rec_hi_legal:.1%}] "
        f"med_err={med_err:.2f}m arc_sep={arc_sep:.2f}m fall={rec_fall:.2%} ({rec_w:.0f}W) | "
        f"Rally3(n={len(ral_out)}): clean3={ral_3shot:.2%} ({ral_w:.0f}W) -> Stage2={'PASS' if gates['passed'] else 'FAIL'}",
        flush=True,
    )
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"stage2_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[Stage2] report: {out}", flush=True)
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
