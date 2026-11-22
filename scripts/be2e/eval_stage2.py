"""Frozen deterministic Stage 2 acceptance gate evaluator (plan_ac.md §5.3).

Evaluates a single ``T1-Be2e-Hit2B-v0`` environment across all three Stage 2 suites
without re-instantiating USD stages:
  1. Official static-drop serve (1,024 trials, EventsCfg golden spawn + +-0.20 m / +-0.15 rad jitter)
  2. Full-court holdout receive (2,048 trials, 0-2.5 m move, paired shot_arc = -0.8 vs +0.8)
  3. 3-shot continuous rally (512 trials, consecutive 3-shot legal & no-fall rate)

    python scripts/be2e/eval_stage2.py --headless --checkpoint logs/rsl_rl/t1_be2e_hit/<run>/model_N.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default=None)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--serve_trials", type=int, default=1024)
parser.add_argument("--receive_trials", type=int, default=2048)
parser.add_argument("--rally_trials", type=int, default=512)
parser.add_argument("--seed", type=int, default=1234)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eHitPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eHit2BEnvCfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()


def _run_suite(
    vec_env: Be2eVecEnv,
    actor,
    weights: tuple[float, float, float, float],
    target_trials: int,
    max_steps: int,
    *,
    receive_dist: float = 2.50,
    fixed_arc_pair: bool = False,
    rally_shots: int = 3,
) -> tuple[list[dict[str, float]], list[tuple[int, bool, bool]], float]:
    """Run one frozen suite; return (first-shot records, (legal, fell, finished) trials, mean watts)."""
    base = vec_env.unwrapped
    base.hit_task_weights = torch.tensor(weights, device=base.device, dtype=torch.float)
    base.cur_receive_dist = float(receive_dist)
    base.cfg.hit.rally_max_shots = (rally_shots, rally_shots)
    base.cfg.hit.moving_start_prob_2b = 0.0

    n = base.num_envs
    num_waves = max(1, (target_trials + n - 1) // n)
    shot_records_out: list[dict[str, float]] = []
    rally_outcomes: list[tuple[int, bool]] = []
    power_acc = 0.0
    power_steps = 0

    for wave_idx in range(num_waves):
        wave_m = min(n, target_trials - wave_idx * n)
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
        obs, _ = vec_env.reset()
        base.shot_records.clear()
        base.record_shots = True
        if fixed_arc_pair:
            # Pair first half with shot_arc = -0.8 (flat/fast) and second half with +0.8 (high clear)
            half = n // 2
            base.shot_arc[:half] = -0.8
            base.shot_arc[half:] = 0.8

        # Wait for every selected env to finish its first episode. Unselected envs still simulate but are
        # marked done for cohort bookkeeping and never contribute records or acceptance denominators.
        wave_done = ~selected_mask
        wave_episode_ids = base.episode_id.clone()
        wave_shots: list[dict[str, float] | None] = [None] * n
        wave_rallies: list[tuple[int, bool, bool] | None] = [None] * n
        rec_cursor = 0

        for _ in range(max_steps):
            if fixed_arc_pair:
                half = n // 2
                base.shot_arc[:half] = -0.8
                base.shot_arc[half:] = 0.8
            with torch.no_grad():
                action = actor.act_inference(obs)
                pre_legal = base.rally_legal_shots.clone()
                pre_has_in = (base.has_landed_in | base.landed_in_final) & (~base.fault)
                obs, _, dones, _ = vec_env.step(action)
                # NOTE: base.fallen is read AFTER step(), not before. _reset_idx() (called inside step()
                # for envs whose rally just ended) does not clear self.fallen, so this still reflects the
                # physics state of the terminal step itself -- a fall that happens on the very step that
                # also triggers `dones` is correctly counted. Reading it before step() (the old code) missed
                # exactly that case, since self.fallen is recomputed fresh every physics step.
                post_fell = base.fallen.clone()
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
                if (
                    0 <= eid < n
                    and wave_shots[eid] is None
                    and int(rec.get("episode_id", -1)) == int(wave_episode_ids[eid].item())
                ):
                    wave_shots[eid] = rec

            new_done = dones.bool() & (~wave_done)
            done_ids = new_done.nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids) > 0:
                for i in done_ids.tolist():
                    total_legal = int(pre_legal[i].item()) + int(pre_has_in[i].item())
                    wave_rallies[i] = (total_legal, bool(post_fell[i].item()), True)
                wave_done[done_ids] = True
            if wave_done.all():
                break

        # Emit explicit unfinished records at the evaluation budget boundary. These retain contact/arc
        # facts but finished=0, so they remain in every denominator and cannot pass a completion gate.
        unfinished_ids = (~wave_done).nonzero(as_tuple=False).squeeze(-1)
        base._record_completed_shots(unfinished_ids, finished=False)
        while rec_cursor < len(base.shot_records):
            rec = base.shot_records[rec_cursor]
            rec_cursor += 1
            eid = int(rec.get("env_id", -1))
            if (
                0 <= eid < n
                and wave_shots[eid] is None
                and int(rec.get("episode_id", -1)) == int(wave_episode_ids[eid].item())
            ):
                wave_shots[eid] = rec
        for i in unfinished_ids.tolist():
            current_legal = int(base.rally_legal_shots[i].item()) + int(
                ((base.has_landed_in[i] | base.landed_in_final[i]) & (~base.fault[i])).item()
            )
            wave_rallies[i] = (current_legal, bool(base.fallen[i].item()), False)

        for i in selected_ids.tolist():
            if wave_shots[i] is None or wave_rallies[i] is None:
                raise RuntimeError(f"Stage 2: env {i} has no result for first episode {wave_episode_ids[i].item()}")
            shot_records_out.append(wave_shots[i])
            rally_outcomes.append(wave_rallies[i])

    base.record_shots = False
    mean_power_w = power_acc / max(power_steps, 1)
    return shot_records_out[:target_trials], rally_outcomes[:target_trials], mean_power_w


def main():
    torch.manual_seed(args.seed)
    env_cfg = T1Be2eHit2BEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.hit_curriculum.enabled = False
    env_cfg.hit.ball_obs_noise_m = 0.0
    env_cfg.hit.inflight_push_prob = 0.0
    env_cfg.episode_length_s = 16.0

    agent_cfg = Be2eHitPPORunnerCfg()
    agent_cfg.seed = args.seed

    vec_env = Be2eVecEnv(gym.make("T1-Be2e-Hit2B-v0", cfg=env_cfg))
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=vec_env.device)
    init_s, min_s, max_s = per_joint_std_bounds(vec_env.unwrapped.joint_names)
    runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy.eval()

    # 1. Serve suite (1,024 trials)
    srv_rec, _, srv_w = _run_suite(vec_env, actor, (0.0, 1.0, 0.0, 0.0), args.serve_trials, max_steps=900)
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
        receive_dist=2.50,
        fixed_arc_pair=True,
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
    z_low = torch.tensor(
        [
            r["pred_net_z"]
            for r in rec_rec
            if r["legal_in"] > 0.5 and r["shot_arc"] < 0.0 and r["pred_net_z"] == r["pred_net_z"]
        ]
    )
    z_hi = torch.tensor(
        [
            r["pred_net_z"]
            for r in rec_rec
            if r["legal_in"] > 0.5 and r["shot_arc"] > 0.0 and r["pred_net_z"] == r["pred_net_z"]
        ]
    )
    arc_sep = float((z_hi.median() - z_low.median()).item()) if (z_low.numel() > 0 and z_hi.numel() > 0) else 0.0

    # 3. 3-shot continuous rally suite (512 trials)
    _, ral_out, ral_w = _run_suite(
        vec_env, actor, (0.0, 0.0, 0.0, 1.0), args.rally_trials, max_steps=1200, receive_dist=2.20, rally_shots=3
    )
    ral_n = max(len(ral_out), 1)
    ral_3shot = sum(1 for (cnt, fell, finished) in ral_out if finished and cnt >= 3 and not fell) / ral_n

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
        "checkpoint": os.path.abspath(args.checkpoint),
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
            "arc_low_legal_rate": rec_lo_legal,
            "arc_high_legal_rate": rec_hi_legal,
            "median_land_err_m": med_err,
            "arc_net_z_sep_m": arc_sep,
            "fall_rate": rec_fall,
            "mean_power_w": rec_w,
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
