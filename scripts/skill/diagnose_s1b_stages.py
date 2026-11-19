"""Matched-command S1b dynamics diagnostic: approach, braking, deadline and recovery.

This is deliberately separate from the frozen acceptance evaluator.  Every checkpoint gets the same reset,
command targets, command budgets and actuator delays.  One command is issued immediately after reset; falls
and time-outs do not reset the diagnostic rollout, so a later checkpoint cannot change the command stream.
Raw falls are still measured with the original thresholds.  No acceptance gate is computed.

    # The first run creates the matched specification; later runs reuse and verify it.
    python scripts/skill/diagnose_s1b_stages.py --headless --checkpoint model_200.pt \
        --spec logs/diagnostics/s1b_rf_matched.pt
    python scripts/skill/diagnose_s1b_stages.py --headless --checkpoint model_400.pt \
        --spec logs/diagnostics/s1b_rf_matched.pt
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--spec", required=True, help="Shared matched-command .pt file; created if absent.")
parser.add_argument("--output", default=None)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--post_deadline_s", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import badmintonlab_game.tasks  # noqa: E402, F401
from badmintonlab_game.skill import s1b  # noqa: E402
from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes  # noqa: E402
from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1S1bEvalEnvCfg  # noqa: E402

install_ppo_classes()

METRICS = ("distance", "speed", "ang_xy", "ang", "tilt", "support", "stable", "stable_run", "raw_fall", "landings")
# ``s1b.stable_now`` is a conjunction of six independent checks.  Tracking each one separately turns
# "unstable" into an actionable answer: which clause failed, and by how much margin.
CONDITIONS = ("near", "slow", "still_yaw", "upright", "foot_support", "racket_clear")
TIMELINE_OFFSETS = (-1.5, -1.0, -0.6, -0.4, -0.2, 0.0, 0.2, 0.5, 1.0)


def stats(x: torch.Tensor) -> dict | None:
    x = x.float()
    if not x.numel():
        return None
    return {
        "mean": float(x.mean()),
        "median": float(x.median()),
        "p90": float(torch.quantile(x, 0.9)),
    }


def first_time(mask: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, time, torch.full_like(time, math.inf)).amin(dim=0)


def at_index(x: torch.Tensor, index: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
    return x[index, env_ids]


def group_rates(mask: torch.Tensor, deadline_stable: torch.Tensor, categories: dict[str, torch.Tensor]) -> dict | None:
    if not mask.any():
        return None
    return {
        "commands": int(mask.sum()),
        "deadline_stable": float(deadline_stable[mask].float().mean()),
        **{name: float(value[mask].float().mean()) for name, value in categories.items()},
    }


def main():
    cfg = T1S1bEvalEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = s1b.EVAL_SEED
    cfg.episode_length_s = 30.0
    original_termination = (
        cfg.termination.min_root_height,
        cfg.termination.max_tilt_rad,
        cfg.termination.contact_force,
    )
    # Diagnostic rollouts continue through falls; raw_fall below still uses the unchanged original thresholds.
    cfg.termination.min_root_height = -1000.0
    cfg.termination.max_tilt_rad = 4 * math.pi
    cfg.termination.contact_force = 1e12
    env = SkillVecEnv(gym.make("T1-Skill-S1b-v0", cfg=cfg))
    base = env.unwrapped
    n, dev = base.num_envs, base.device
    ids = torch.arange(n, device=dev)
    root = base._root_local()[:, :2]

    if os.path.exists(args.spec):
        spec = torch.load(args.spec, map_location="cpu", weights_only=True)
        if spec["seed"] != s1b.EVAL_SEED or spec["num_envs"] != n:
            raise ValueError("matched spec seed/env count does not match this diagnostic")
        target = spec["target"].to(dev)
        budget = spec["budget"].to(dev)
        base._issue_command(ids, target, qualify=0.0, slack=0.0)
        base.command_budget[ids] = budget
        base.deadline[ids] = base.command_issue[ids] + budget
    else:
        target, _ = s1b.targets(root, s1b.DISTANCE[1], lower=s1b.DISTANCE[0])
        base._issue_command(ids, target, qualify=0.0, slack=0.0)
        budget = base.command_budget[ids].clone()
        spec = None

    # Exactly one command, with no episode/command reset during the diagnostic horizon.
    base.planned_commands[ids] = 1
    base.next_command_time[ids] = math.inf
    base.window_end[ids] = math.inf
    base._obs_cache = None

    # ``_update_task`` closes the S1b episode window once the command is scored (deadline + 0.3 s), which
    # would reset mid-diagnostic.  Clearing the window after every task update keeps the rollout continuous;
    # the command state itself is not touched.
    original_update_task = base._update_task

    def update_task_without_window_end():
        original_update_task()
        base.window_end[:] = math.inf
        base.next_command_time[:] = math.inf
        base.task_done[:] = False

    base._update_task = update_task_without_window_end

    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    actor = runner.alg.policy
    actor.eval()
    obs = env.get_observations()

    initial = {
        "seed": s1b.EVAL_SEED,
        "num_envs": n,
        "target": target.cpu(),
        "budget": budget.cpu(),
        "root_pos": base.robot.data.root_pos_w.cpu(),
        "root_quat": base.robot.data.root_quat_w.cpu(),
        "joint_pos": base.robot.data.joint_pos.cpu(),
        "delay_steps": base.delay_steps.cpu(),
        "policy_obs": obs["policy"].cpu(),
    }
    if spec is None:
        os.makedirs(os.path.dirname(os.path.abspath(args.spec)), exist_ok=True)
        torch.save(initial, args.spec)
    else:
        for key in ("root_pos", "root_quat", "joint_pos", "delay_steps", "policy_obs"):
            if not torch.allclose(initial[key], spec[key], atol=1e-6, rtol=0):
                error = (initial[key] - spec[key]).abs().max()
                raise AssertionError(f"matched initial condition differs for {key}: max error {error}")

    # Bearing is fixed by the common initial state and command, not by a policy's later motion.
    forward = quat_apply(base.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3))[:, :2]
    relative = base.stand_target - root
    bearing = torch.rad2deg(
        torch.atan2(forward[:, 0] * relative[:, 1] - forward[:, 1] * relative[:, 0], (forward * relative).sum(-1)).abs()
    ).cpu()

    history = {name: [] for name in METRICS}
    condition_history = {name: [] for name in CONDITIONS}
    clocks = []
    previous_support = base._foot_support()
    steps = int(math.ceil((float(budget.max()) + args.post_deadline_s) / base.step_dt)) + 2
    for _ in range(steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(actor.act_inference(obs))
        if bool(base.reset_buf.any()):
            raise AssertionError("diagnostic rollout unexpectedly reset")
        root = base._root_local()
        distance = (root[:, :2] - base.stand_target).norm(dim=-1)
        speed = base.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
        angular = base.robot.data.root_ang_vel_w
        angular_xy = angular[:, :2].norm(dim=-1)
        angular_norm = angular.norm(dim=-1)
        gravity_z = base.robot.data.projected_gravity_b[:, 2]
        tilt = torch.acos((-gravity_z).clamp(-1, 1))
        support = base._foot_support()
        any_support = support.any(dim=-1)
        racket = base._racket_on_ground()
        stable = s1b.stable_now(distance, speed, angular_norm, gravity_z, any_support, racket)
        conditions = (
            distance <= s1b.STABLE_RADIUS,
            speed <= s1b.STABLE_SPEED,
            angular_norm <= s1b.STABLE_ANG_SPEED,
            gravity_z <= -math.cos(s1b.STABLE_TILT),
            any_support,
            ~racket,
        )
        previous_run = history["stable_run"][-1].to(dev) if history["stable_run"] else torch.zeros(n, device=dev)
        stable_run = torch.where(stable, previous_run + base.step_dt, torch.zeros_like(previous_run))
        fall_force = base.fall_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(1, 2, 3))
        raw_fall = (
            (root[:, 2] < original_termination[0])
            | (tilt > original_termination[1])
            | (fall_force > original_termination[2])
        )
        landings = (~previous_support & support).float().sum(dim=-1)
        previous_support = support
        values = (distance, speed, angular_xy, angular_norm, tilt, any_support, stable, stable_run, raw_fall, landings)
        for name, value in zip(METRICS, values, strict=True):
            history[name].append(value.detach().cpu())
        for name, value in zip(CONDITIONS, conditions, strict=True):
            condition_history[name].append(value.detach().cpu())
        clocks.append(base.clock.detach().cpu())

    time = torch.stack(clocks)
    h = {name: torch.stack(value) for name, value in history.items()}
    deadline = base.deadline.cpu()
    before = time <= deadline.unsqueeze(0) + 1e-6
    due = time >= deadline.unsqueeze(0) - 1e-6
    due_index = due.to(torch.int64).argmax(dim=0)
    cpu_ids = torch.arange(n)
    deadline_stable = at_index(h["stable_run"], due_index, cpu_ids) >= s1b.STABLE_HOLD - 1e-6
    near_before = ((h["distance"] <= s1b.STABLE_RADIUS + 1e-6) & before).any(dim=0)
    stable_before = ((h["stable_run"] >= s1b.STABLE_HOLD - 1e-6) & before).any(dim=0)
    # Priority cascade so the categories are exhaustive and mutually exclusive by construction.  The raw
    # flags are kept alongside; ``category_overlap`` counts rows where the naive mutually-exclusive reading
    # of the three failure masks would double-count (a row can, for example, be stable at the deadline
    # sample yet have no 0.3 s hold inside the strictly-before window).
    raw_never_near = ~near_before
    raw_near_no_stable = near_before & ~stable_before & ~deadline_stable
    raw_lost_stable = stable_before & ~deadline_stable
    never_near = raw_never_near & ~deadline_stable & ~raw_lost_stable & ~raw_near_no_stable
    near_no_stable = raw_near_no_stable & ~never_near & ~raw_lost_stable
    lost_stable = raw_lost_stable & ~never_near & ~near_no_stable
    categories = {
        "never_near_by_deadline": never_near,
        "near_but_never_held_0p3s": near_no_stable,
        "held_then_lost_by_deadline": lost_stable,
        "deadline_stable": deadline_stable,
    }
    category_sum = sum(value.int() for value in categories.values())
    overlap = int((category_sum != 1).sum())
    if overlap:
        raise AssertionError(f"stage categories are not mutually exclusive and exhaustive for {overlap} rows")

    post = (time > deadline.unsqueeze(0) + 1e-6) & (time <= deadline.unsqueeze(0) + args.post_deadline_s + 1e-6)
    post_stable = ((h["stable_run"] >= s1b.STABLE_HOLD - 1e-6) & post).any(dim=0)
    recovered = post_stable & ~deadline_stable
    first_near_all = first_time(h["distance"] <= s1b.STABLE_RADIUS + 1e-6, time)
    first_stable_all = first_time(h["stable_run"] >= s1b.STABLE_HOLD - 1e-6, time)

    phases = {}
    phase_masks = {
        "approach_before_last_0p6s": time < (deadline - 0.6).unsqueeze(0) - 1e-6,
        "braking_last_0p6s": (time >= (deadline - 0.6).unsqueeze(0) - 1e-6) & before,
        "recovery_1s_after_deadline": post,
    }
    for name, mask in phase_masks.items():
        phases[name] = {
            "samples": int(mask.sum()),
            "distance_m": stats(h["distance"][mask]),
            "speed_mps": stats(h["speed"][mask]),
            "ang_xy_radps": stats(h["ang_xy"][mask]),
            "tilt_rad": stats(h["tilt"][mask]),
            "stable_now_fraction": float(h["stable"][mask].float().mean()) if mask.any() else None,
            "foot_landings_per_command_mean": float((h["landings"] * mask.float()).sum(dim=0).mean()),
        }

    timeline = []
    for offset in TIMELINE_OFFSETS:
        wanted = deadline + offset
        index = (time - wanted.unsqueeze(0)).abs().argmin(dim=0)
        selected_time = at_index(time, index, cpu_ids)
        valid = ((selected_time - wanted).abs() <= base.step_dt * 0.51) & (wanted >= -1e-6)
        row = {"deadline_relative_s": offset, "commands": int(valid.sum())}
        for name in ("distance", "speed", "ang_xy", "tilt"):
            row[f"{name}_median"] = stats(at_index(h[name], index, cpu_ids)[valid])["median"] if valid.any() else None
        row["stable_now_rate"] = (
            float(at_index(h["stable"], index, cpu_ids)[valid].float().mean()) if valid.any() else None
        )
        row["held_0p3s_rate"] = (
            float((at_index(h["stable_run"], index, cpu_ids)[valid] >= s1b.STABLE_HOLD - 1e-6).float().mean())
            if valid.any()
            else None
        )
        timeline.append(row)

    deadline_rows = {
        name: stats(at_index(h[name], due_index, cpu_ids)) for name in ("distance", "speed", "ang_xy", "tilt")
    }

    # Which clause of ``stable_now`` actually fails at the deadline, and by what margin.  ``blockers`` counts
    # every command whose deadline sample violates that clause (a sample can violate several), while
    # ``sole_blocker`` counts the ones where exactly one clause fails -- that is the clause to fix first.
    condition_at_deadline = {
        name: at_index(torch.stack(condition_history[name]), due_index, cpu_ids) for name in CONDITIONS
    }
    violated = {name: ~value for name, value in condition_at_deadline.items()}
    violation_count = sum(value.int() for value in violated.values())
    deadline_blockers = {
        "commands": n,
        "all_six_hold": int((violation_count == 0).sum()),
        "violated_clause_counts": {name: int(value.sum()) for name, value in violated.items()},
        "sole_blocker_counts": {name: int((value & (violation_count == 1)).sum()) for name, value in violated.items()},
        "two_or_more_clauses": int((violation_count >= 2).sum()),
        "margins_at_deadline": {
            "distance_over_radius": stats(at_index(h["distance"], due_index, cpu_ids) - s1b.STABLE_RADIUS),
            "speed_over_limit": stats(at_index(h["speed"], due_index, cpu_ids) - s1b.STABLE_SPEED),
            "ang_speed_over_limit": stats(at_index(h["ang"], due_index, cpu_ids) - s1b.STABLE_ANG_SPEED),
            "tilt_over_limit": stats(at_index(h["tilt"], due_index, cpu_ids) - s1b.STABLE_TILT),
        },
    }

    # Feet still moving while the pose is otherwise held: count foot landings inside the 0.3 s hold window
    # and the fraction of samples inside that window with a foot in the air.
    hold_start = (deadline - s1b.STABLE_HOLD).unsqueeze(0)
    in_hold = (time > hold_start) & before
    hold_samples = in_hold.float().sum(dim=0).clamp_min(1.0)
    landings_in_hold = (h["landings"] * in_hold.float()).sum(dim=0)
    air_fraction_in_hold = ((~h["support"].bool()).float() * in_hold.float()).sum(dim=0) / hold_samples
    hold_behavior = {
        "foot_landings_in_hold_window": stats(landings_in_hold[deadline_stable]),
        "foot_landings_in_hold_window_failed": stats(landings_in_hold[~deadline_stable]),
        "foot_airborne_fraction_in_hold_window": stats(air_fraction_in_hold),
        "foot_airborne_fraction_in_hold_window_stable": stats(air_fraction_in_hold[deadline_stable]),
        "foot_airborne_fraction_in_hold_window_failed": stats(air_fraction_in_hold[~deadline_stable]),
        "tilt_rise_over_hold_window": stats(
            (
                at_index(h["tilt"], due_index, cpu_ids)
                - at_index(h["tilt"], (time - hold_start).abs().argmin(dim=0), cpu_ids)
            )
        ),
    }

    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "commands": n,
        "matched_spec": os.path.abspath(args.spec),
        "matched_initial_conditions_verified": True,
        "no_resets_during_diagnostic": True,
        "diagnostic_only_not_acceptance": True,
        "note": "One command issued at t=0; falls do not reset. Categories and raw falls are diagnostics, not S1b gate statistics.",
        "seed": s1b.EVAL_SEED,
        "physics_dt": base.physics_dt,
        "decimation": base.cfg.decimation,
        "steps": steps,
        "category_rates": {name: float(value.float().mean()) for name, value in categories.items()},
        "deadline_stable_rate": float(deadline_stable.float().mean()),
        "raw_fall_by_deadline_rate": float((h["raw_fall"] & before).any(dim=0).float().mean()),
        "raw_fall_full_horizon_rate": float(h["raw_fall"].any(dim=0).float().mean()),
        "post_deadline_recovery_rate_of_failed": float(recovered.sum() / (~deadline_stable).sum().clamp_min(1)),
        "first_near_s_all_horizon": stats(first_near_all[torch.isfinite(first_near_all)]),
        "first_stable_s_all_horizon": stats(first_stable_all[torch.isfinite(first_stable_all)]),
        "deadline_state": deadline_rows,
        "deadline_blockers": deadline_blockers,
        "hold_behavior": hold_behavior,
        "phases": phases,
        "timeline": timeline,
        "by_bearing": {
            name: group_rates((bearing >= lo) & (bearing < hi), deadline_stable, categories)
            for lo, hi, name in ((0, 45, "front"), (45, 135, "side"), (135, 181, "back"))
        },
        "by_distance": {
            f"{lo}-{hi}m": group_rates(
                (base.initial_distance.cpu() >= lo) & (base.initial_distance.cpu() < hi), deadline_stable, categories
            )
            for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 3.0))
        },
    }
    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)),
        f"s1b_stages_{os.path.splitext(os.path.basename(args.checkpoint))[0]}.json",
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"[S1b stages] n={n} stable={result['deadline_stable_rate']:.1%} "
        f"never_near={result['category_rates']['never_near_by_deadline']:.1%} "
        f"near_no_stable={result['category_rates']['near_but_never_held_0p3s']:.1%} "
        f"lost_stable={result['category_rates']['held_then_lost_by_deadline']:.1%} "
        f"post_recovery={result['post_deadline_recovery_rate_of_failed']:.1%} of failed"
    )
    print(f"[S1b stages] report: {out}", flush=True)
    env.close()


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
