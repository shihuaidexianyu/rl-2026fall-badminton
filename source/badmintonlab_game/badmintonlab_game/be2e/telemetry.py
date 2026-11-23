"""Live, decision-oriented telemetry collected once per PPO iteration (pure torch, no Isaac imports)."""

from __future__ import annotations

from typing import Any

import torch

from . import loco_curriculum
from .pfsp_pool import MATCH_BASE, MATCH_HIST
from .skill_ladder import (
    DEMOTE_FAIL_STREAK,
    DEMOTE_MAX_PASSES,
    LEVEL_DIST_HI,
    LEVEL_DIST_LO,
    LEVEL_ERR_CAP,
    LEVEL_MIN_SPEED,
    NUM_SKILL_LEVELS,
    PROMOTE_PASSES,
    WINDOW_SIZE,
)
from .tactical_baseline import STYLE_NAMES

_SUBTASK_NAMES = ("agile", "s1b", "stand")
_HIT_TASK_NAMES = ("loco", "serve", "receive", "rally")
_MATCH_NAMES = ("baseline", "historical", "latest_self")
_TACTICAL_NAMES = ("target_x", "target_y", "shot_arc", "home_x", "home_y", "intercept_logit")


def _sample_count_key(key: str) -> str | None:
    """Return the explicit denominator paired with a rate/mean, when one is logged."""
    if key.startswith(("Skill/", "LocoCurriculum/", "Hit2ABCurriculum/")):
        if key.endswith("_pass"):
            return key.removesuffix("_pass") + "_samples"
        if key == "Skill/L4_rally_legal_shots" or key.startswith("Skill/L4_rally_len_"):
            return "Skill/L4_rally_samples"
    if key == "SP/learner_serve_fault_rate":
        return "SP/learner_serve_attempts"
    if key.startswith("SP/") and (key.endswith("_rate") or key == "SP/mean_rally_hits"):
        return "SP/rally_samples"
    return None


def _weighted_rollout_mean(
    ep_infos: list[dict[str, Any]], key: str, sample_key: str, device: Any
) -> torch.Tensor | None:
    weighted_sum: torch.Tensor | None = None
    samples: torch.Tensor | None = None
    for info in ep_infos:
        if key not in info:
            continue
        if sample_key not in info:
            # Never silently discard an older/unpaired observation; retain the ordinary mean instead.
            return None
        value = torch.as_tensor(info[key], device=device).float()
        count = torch.as_tensor(info[sample_key], device=device).float()
        weighted_sum = (value * count).sum() if weighted_sum is None else weighted_sum + (value * count).sum()
        samples = count.sum() if samples is None else samples + count.sum()
    if weighted_sum is None or samples is None:
        return None
    return weighted_sum / samples.clamp_min(1e-12)


def aggregate_rollout_logs(ep_infos: list[dict[str, Any]], device: Any) -> dict[str, torch.Tensor]:
    """Reduce every observed key, using explicit sample counts for rates with unequal denominators."""
    groups: dict[str, list[torch.Tensor]] = {}
    for info in ep_infos:
        for key, value in info.items():
            tensor = torch.as_tensor(value, device=device).reshape(-1)
            if tensor.numel():
                groups.setdefault(key, []).append(tensor)
    metrics = {key: torch.cat(values).float().mean() for key, values in groups.items()}
    for key, values in groups.items():
        if (
            key.startswith(("Skill/", "LocoCurriculum/", "Hit2ABCurriculum/")) and key.endswith(("_samples", "_count"))
        ) or key in (
            "SP/rally_samples",
            "SP/learner_serve_attempts",
        ):
            metrics[key] = torch.cat(values).float().sum()
            continue
        sample_key = _sample_count_key(key)
        if sample_key is not None and sample_key in groups:
            weighted = _weighted_rollout_mean(ep_infos, key, sample_key, device)
            if weighted is not None:
                metrics[key] = weighted
    duration = metrics.get("Reward_Transition/duration_s")
    if duration is not None:
        metrics.update(
            {
                key.replace("Reward_Transition/", "Reward_Per_Second/"): value / duration
                for key, value in metrics.items()
                if key.startswith("Reward_Transition/") and key != "Reward_Transition/duration_s"
            }
        )
    return metrics


def _float(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _counts(metrics: dict[str, float], prefix: str, values: torch.Tensor, names: tuple[str, ...]) -> None:
    flat = values.detach().reshape(-1).long()
    counts = torch.bincount(flat, minlength=len(names))[: len(names)].detach().cpu().tolist()
    total = max(int(flat.numel()), 1)
    for index, name in enumerate(names):
        metrics[f"{prefix}_count/{name}"] = float(counts[index])
        metrics[f"{prefix}_fraction/{name}"] = float(counts[index] / total)


def _distribution(metrics: dict[str, float], prefix: str, values: torch.Tensor) -> None:
    flat = values.detach().reshape(-1).float()
    if flat.numel() == 0:
        return
    metrics[f"{prefix}_mean"] = _float(flat.mean())
    metrics[f"{prefix}_p90"] = _float(torch.quantile(flat, 0.90))
    metrics[f"{prefix}_max"] = _float(flat.max())


def loco_level_metrics(ladder: loco_curriculum.LocoCurriculum) -> dict[str, float]:
    names = tuple(f"L{i}" for i in range(ladder.max_level + 1))
    metrics: dict[str, float] = {}
    _counts(metrics, "LocoCurriculum/current_level", ladder.level, names)
    _counts(metrics, "LocoCurriculum/active_level", ladder.ep_level, names)
    return metrics


def hit_2ab_level_metrics(base: Any) -> dict[str, float]:
    ladder = base.hit_2ab_curriculum
    names = tuple(f"L{i}" for i in range(ladder.max_level + 1))
    metrics: dict[str, float] = {}
    _counts(metrics, "Hit2ABCurriculum/active_level", ladder.ep_level, names)
    _counts(metrics, "Hit2ABCurriculum/current_level", ladder.level, names)
    metrics["Hit2ABCurriculum/replay_fraction"] = _float(ladder.is_replay.float().mean())
    metrics["Hit2ABCurriculum/active_2b_fraction"] = _float((ladder.ep_level > 0).float().mean())
    metrics["Hit2ABCurriculum/bridge_scale"] = _float(ladder.ep_bridge.mean())
    return metrics


def _progress_metrics(env: Any, locs: dict[str, Any], total_time_s: float, total_samples: int) -> dict[str, float]:
    iteration = int(locs["it"])
    start = int(locs["start_iter"])
    target = int(locs["tot_iter"])
    completed = iteration + 1
    completed_this_process = iteration - start + 1
    remaining = max(0, target - completed)
    average_s = total_time_s / max(completed_this_process, 1)
    num_steps = locs.get("num_steps_per_env")
    if num_steps is None:
        num_steps = locs["self"].num_steps_per_env
    num_envs = int(env.num_envs)
    rollout_s = float(locs["collection_time"])
    update_s = float(locs["learn_time"])
    samples = int(num_steps) * num_envs * int(getattr(locs.get("self"), "gpu_world_size", 1))
    return {
        "Progress/iterations_completed": float(completed),
        "Progress/iterations_target": float(target),
        "Progress/iterations_remaining": float(remaining),
        "Progress/completion_fraction": float(completed / max(target, 1)),
        "Progress/iterations_this_process": float(completed_this_process),
        "Progress/total_time_s": float(total_time_s),
        "Progress/estimated_eta_s": float(remaining * average_s),
        "Progress/iteration_time_s": rollout_s + update_s,
        "Progress/rollout_time_s": rollout_s,
        "Progress/update_time_s": update_s,
        "Progress/samples_this_process": float(total_samples),
        "Progress/samples_per_iteration": float(num_steps * num_envs),
        "Progress/learner_envs": float(num_envs),
        "Throughput/learner_samples_per_s": samples / max(rollout_s + update_s, 1e-9),
        "Throughput/rollout_samples_per_s": samples / max(rollout_s, 1e-9),
    }


def _learning_metrics(env: Any, alg: Any) -> dict[str, float]:
    metrics = {f"LearningState/{key}": float(value) for key, value in getattr(alg, "last_update_metrics", {}).items()}
    if "LearningState/actor_frozen" in metrics:
        metrics["LearningState/actor_active"] = 1.0 - metrics["LearningState/actor_frozen"]
    if "LearningState/critic_frozen" in metrics:
        metrics["LearningState/critic_active"] = 1.0 - metrics["LearningState/critic_frozen"]
    metrics["Target/PPO/desired_kl"] = float(getattr(alg, "desired_kl", 0.0) or 0.0)
    metrics["Target/PPO/max_kl"] = float(getattr(alg, "max_kl", 0.0))
    metrics["Target/PPO/critic_unfreeze_ev"] = float(getattr(alg, "critic_unfreeze_ev", 0.0))
    metrics["Target/PPO/actor_warmup_iterations"] = float(getattr(alg, "actor_warmup_iterations", 0))
    metrics["Target/PPO/critic_warmup_max_iterations"] = float(getattr(alg, "critic_warmup_max_iterations", 0))

    policy = alg.policy
    raw_std = policy.action_std.detach()
    std = raw_std.reshape(-1, raw_std.shape[-1]).mean(dim=0) if raw_std.ndim > 1 else raw_std.reshape(-1)
    metrics["Policy/action_std_mean"] = _float(std.mean())
    metrics["Policy/action_std_min"] = _float(std.min())
    metrics["Policy/action_std_max"] = _float(std.max())
    metrics["Policy/action_std_p90"] = _float(torch.quantile(std, 0.90))
    base = getattr(env, "unwrapped", env)
    names = list(getattr(base, "joint_names", getattr(policy, "joint_names", [])))
    if len(names) != std.numel():
        names = _TACTICAL_NAMES if std.numel() == len(_TACTICAL_NAMES) else [f"dim_{i}" for i in range(std.numel())]
    for index, name in enumerate(names):
        metrics[f"Policy/std_per_joint/{name}"] = _float(std[index])
    if hasattr(policy, "min_log_std") and hasattr(policy, "max_log_std"):
        metrics["Policy/std_bound_lower_mean"] = _float(policy.min_log_std.exp().mean())
        metrics["Policy/std_bound_upper_mean"] = _float(policy.max_log_std.exp().mean())
        at_lower = std <= policy.min_log_std.exp().reshape(-1) + 1e-6
        at_upper = std >= policy.max_log_std.exp().reshape(-1) - 1e-6
        metrics["Policy/std_at_lower_bound_fraction"] = _float(at_lower.float().mean())
        metrics["Policy/std_at_upper_bound_fraction"] = _float(at_upper.float().mean())
    if hasattr(policy, "parameters"):
        parameters = list(policy.parameters())
        metrics["LearningState/policy_trainable_parameters"] = float(
            sum(p.numel() for p in parameters if p.requires_grad)
        )
        metrics["LearningState/policy_frozen_parameters"] = float(
            sum(p.numel() for p in parameters if not p.requires_grad)
        )
    low_level = getattr(env, "low_level_actor", None)
    if low_level is not None:
        parameters = list(low_level.parameters())
        metrics["LearningState/low_level_actor_frozen"] = float(not any(p.requires_grad for p in parameters))
        metrics["LearningState/low_level_actor_parameters"] = float(sum(p.numel() for p in parameters))
        metrics["LearningState/high_level_training_scope"] = 1.0
    return metrics


def _environment_metrics(env: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    base = getattr(env, "unwrapped", env)
    if hasattr(base, "num_envs"):
        metrics["EnvState/physical_envs"] = float(base.num_envs)
    step_dt = getattr(base, "step_dt", None)
    if step_dt is None:
        cfg = getattr(base, "cfg", None)
        sim = getattr(cfg, "sim", None)
        if sim is not None and hasattr(sim, "dt") and hasattr(cfg, "decimation"):
            step_dt = float(sim.dt) * int(cfg.decimation)
    if step_dt is not None and float(step_dt) > 0:
        metrics["EnvState/low_level_control_dt_s"] = float(step_dt)
        metrics["EnvState/low_level_control_hz"] = 1.0 / float(step_dt)
    if hasattr(base, "subtask"):
        _counts(metrics, "EnvState/subtask", base.subtask, _SUBTASK_NAMES)
    if hasattr(base, "hit_task"):
        _counts(metrics, "EnvState/hit_task", base.hit_task, _HIT_TASK_NAMES)
    for name in ("fallen", "fed", "has_contact", "missed", "is_serve_shot"):
        value = getattr(base, name, None)
        if torch.is_tensor(value) and value.numel() > 0:
            metrics[f"EnvState/current_{name}_fraction"] = _float(value.float().mean())
    if hasattr(base, "episode_length_buf"):
        _distribution(metrics, "EnvState/episode_length_steps", base.episode_length_buf)

    ladder = getattr(base, "skill_ladder", None)
    if ladder is not None:
        names = tuple(f"L{index}" for index in range(NUM_SKILL_LEVELS))
        active = torch.ones_like(ladder.is_replay)
        if ladder.windowed:
            active = (base.hit_task == 2) | (base.hit_task == 3)
            _counts(metrics, "EnvState/current_level", ladder.level, names)
            _counts(metrics, "EnvState/mastered_level", ladder.highest_passed + 1, ("none", *names))
            _distribution(metrics, "EnvState/frontier_window_size", ladder.window_size)
            metrics["Target/Skill/window_size"] = float(WINDOW_SIZE)
            metrics["Target/Skill/promote_passes"] = float(PROMOTE_PASSES)
            metrics["Target/Skill/fallback_max_passes"] = float(DEMOTE_MAX_PASSES)
            metrics["Target/Skill/fallback_fail_streak"] = float(DEMOTE_FAIL_STREAK)
        else:
            _counts(metrics, "EnvState/mastered_level", ladder.level, names)
        _counts(metrics, "EnvState/active_episode_level", ladder.ep_level[active], names)
        if active.any():
            metrics["EnvState/replay_fraction"] = _float(ladder.is_replay[active].float().mean())
            metrics["EnvState/frontier_fraction"] = 1.0 - metrics["EnvState/replay_fraction"]
        _distribution(metrics, "EnvState/frontier_fail_streak", ladder.fail_streak)
        metrics["EnvState/catastrophic_failures_total"] = _float(ladder.catastrophic_failures.sum())
        for index, name in enumerate(("right_forehand", "left_backhand")):
            metrics[f"EnvState/l0_side_passed/{name}"] = _float(ladder.l0_side_pass[:, index].float().mean())
        for index, name in enumerate(("low_arc", "high_arc")):
            metrics[f"EnvState/l1_arc_passed/{name}"] = _float(ladder.l1_arc_pass[:, index].float().mean())
        ladder_cfg = ladder.cfg
        metrics["Target/Skill/replay_probability"] = float(ladder_cfg.replay_prob)
        metrics["Target/Skill/L0/forehand_y_max_m"] = -float(ladder_cfg.l0_min_side_y)
        metrics["Target/Skill/L0/backhand_y_min_m"] = float(ladder_cfg.l0_bh_min_y)
        metrics["Target/Skill/L0/yaw_abs_max_rad"] = float(ladder_cfg.l0_max_yaw_rad)
        metrics["Target/Skill/face_alignment_min"] = float(ladder_cfg.min_face_align)
        metrics["Target/Skill/L1/net_height_error_max_m"] = float(ladder_cfg.l1_max_net_height_error)
        metrics["Target/Skill/L1/flight_time_error_max_s"] = float(ladder_cfg.l1_max_flight_time_error)
        metrics["Target/Skill/L1/arc_magnitude_min"] = float(ladder_cfg.l1_min_arc_magnitude)
        metrics["Target/Skill/chase_progress_fraction_min"] = float(ladder_cfg.min_chase_progress_fraction)
        for level in range(NUM_SKILL_LEVELS):
            metrics[f"Target/Skill/L{level}/distance_min_m"] = float(LEVEL_DIST_LO[level])
            metrics[f"Target/Skill/L{level}/distance_max_m"] = float(LEVEL_DIST_HI[level])
            metrics[f"Target/Skill/L{level}/land_err_cap_m"] = float(LEVEL_ERR_CAP[level])
            metrics[f"Target/Skill/L{level}/speed_min_mps"] = float(LEVEL_MIN_SPEED[level])
    elif getattr(base, "hit_2ab_curriculum", None) is None and hasattr(base, "env_dist_level"):
        table = getattr(base, "_dist_table", None)
        count = int(table.numel()) if torch.is_tensor(table) else 8
        _counts(metrics, "EnvState/receive_distance_level", base.env_dist_level, tuple(f"L{i}" for i in range(count)))

    curriculum = getattr(getattr(base, "cfg", None), "curriculum", None)
    if curriculum is not None and hasattr(curriculum, "enabled"):
        metrics["Curriculum/enabled"] = float(curriculum.enabled)
        metrics["Curriculum/max_level"] = float(curriculum.max_level)
        for name in ("ema_track", "ema_ready", "ema_fall"):
            if hasattr(base, name):
                metrics[f"Curriculum/{name}"] = float(getattr(base, name))
        loco = getattr(base, "loco_curriculum", None)
        if loco is None:
            metrics["Curriculum/global_level"] = float(getattr(base, "curriculum_level", 0))
            if hasattr(base, "level_episodes"):
                metrics["Curriculum/level_episodes"] = float(base.level_episodes)
        else:
            names = tuple(f"L{i}" for i in range(loco.max_level + 1))
            metrics.update(loco_level_metrics(loco))
            _counts(metrics, "LocoCurriculum/highest_passed", loco.highest_passed + 1, ("none", *names))
            _distribution(metrics, "LocoCurriculum/window_size", (loco.window >= 0).sum(dim=1))
            metrics["LocoCurriculum/replay_fraction"] = _float(loco.is_replay.float().mean())
            metrics["Target/LocoCurriculum/replay_probability"] = loco.replay_prob
            metrics["Target/LocoCurriculum/window_size"] = float(loco_curriculum.WINDOW_SIZE)
            metrics["Target/LocoCurriculum/promote_passes"] = float(loco_curriculum.PROMOTE_PASSES)
            metrics["Target/LocoCurriculum/fallback_max_passes"] = float(loco_curriculum.FALLBACK_PASSES)
            metrics["Target/LocoCurriculum/fallback_fail_streak"] = float(loco_curriculum.FALLBACK_STREAK)
            metrics["Target/LocoCurriculum/l0_track"] = float(curriculum.l0_promote_track)

    hit_curriculum = getattr(getattr(base, "cfg", None), "hit_curriculum", None)
    if getattr(base, "hit_2ab_curriculum", None) is not None:
        metrics.update(hit_2ab_level_metrics(base))
    elif hit_curriculum is not None and hasattr(hit_curriculum, "promote_2b_return"):
        metrics["HitCurriculum/enabled"] = float(hit_curriculum.enabled)
        metrics["HitCurriculum/use_skill_ladder"] = float(hit_curriculum.use_skill_ladder)
        metrics["HitCurriculum/per_env_distance"] = float(hit_curriculum.per_env_dist)
        for name in (
            "ema_return",
            "ema_serve",
            "ema_serve_high",
            "ema_hit_fall",
            "cur_stage_shots",
            "cur_expand_shots",
            "bridge_anneal_step",
            "cur_receive_dist",
            "bridge_scale",
        ):
            if hasattr(base, name):
                metrics[f"HitCurriculum/{name}"] = float(getattr(base, name))
        metrics["HitCurriculum/in_2b_plus"] = float(getattr(base, "in_2b_plus", False))
        metrics["Target/HitCurriculum/promote_return"] = float(hit_curriculum.promote_2b_return)
        metrics["Target/HitCurriculum/promote_serve"] = float(hit_curriculum.promote_2b_serve)
        metrics["Target/HitCurriculum/promote_high_fault_max"] = float(hit_curriculum.promote_2b_high_fault)
        metrics["Target/HitCurriculum/promote_fall_max"] = float(hit_curriculum.promote_2b_fall)
        metrics["Target/HitCurriculum/promote_min_shots"] = float(hit_curriculum.promote_2b_min_shots)
        metrics["Target/HitCurriculum/expand_return"] = float(hit_curriculum.expand_return)
        metrics["Target/HitCurriculum/expand_fall_max"] = float(hit_curriculum.expand_fall)
        metrics["Target/HitCurriculum/expand_min_shots"] = float(hit_curriculum.expand_min_shots)
        metrics["Target/HitCurriculum/bridge_anneal_steps"] = float(hit_curriculum.bridge_anneal_steps)
        promotion_checks = {
            "min_shots": float(getattr(base, "cur_stage_shots", 0)) >= hit_curriculum.promote_2b_min_shots,
            "return": float(getattr(base, "ema_return", 0.0)) >= hit_curriculum.promote_2b_return,
            "serve": float(getattr(base, "ema_serve", 0.0)) >= hit_curriculum.promote_2b_serve,
            "high_fault": float(getattr(base, "ema_serve_high", 1.0)) <= hit_curriculum.promote_2b_high_fault,
            "fall": float(getattr(base, "ema_hit_fall", 1.0)) <= hit_curriculum.promote_2b_fall,
        }
        for name, passed in promotion_checks.items():
            metrics[f"TrainingReadiness/HitCurriculum/promote_2b/{name}"] = float(passed)
        metrics["TrainingReadiness/HitCurriculum/promote_2b/all"] = float(all(promotion_checks.values()))
    return metrics


def _metric_component(value: Any) -> str:
    """Keep opponent identity stable without allowing arbitrary text to create nested metric groups."""
    cleaned = "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in str(value))
    return cleaned.strip("_.") or "untagged"


def _pfsp_metrics(env: Any) -> dict[str, float]:
    pool = getattr(env, "pool", None)
    if pool is None:
        return {}
    metrics: dict[str, float] = {
        "PFSP/phase_selfplay": float(pool.in_selfplay),
        "PFSP/warmup_rallies": float(pool.warmup_rallies),
        "PFSP/completed_rallies": float(pool.completed_rallies),
        "PFSP/win_vs_base": float(pool.ema_win_base),
        "PFSP/win_vs_historical": float(pool.ema_win_hist),
        "PFSP/win_vs_latest_self": float(pool.ema_win_self),
        "PFSP/serve_fault_rate": float(pool.ema_serve_fault),
        "PFSP/self_fall_rate": float(pool.ema_self_fall),
        "PFSP/rally_hits": float(pool.ema_rally_hits),
        "PFSP/timeout_rate": float(pool.ema_timeout),
        "PFSP/active_snapshots": float(pool.num_active_snapshots),
        "PFSP/last_archive_iteration": float(pool.last_archive_iter),
        "Target/PFSP/promote_win_rate": float(pool.promote_win_rate),
        "Target/PFSP/min_warmup_rallies": float(pool.min_warmup_rallies),
        "Target/PFSP/max_serve_fault": float(pool.promote_max_serve_fault),
        "Target/PFSP/max_fall_rate": float(pool.promote_max_fall_rate),
        "Target/PFSP/min_rally_hits": float(pool.promote_min_rally_hits),
        "Target/PFSP/max_snapshots": float(pool.max_snapshots),
        "Target/PFSP/court_fraction/baseline": float(getattr(pool, "frac_base", 0.0)),
        "Target/PFSP/court_fraction/historical": float(getattr(pool, "frac_hist", 0.0)),
        "Target/PFSP/court_fraction/latest_self": float(getattr(pool, "frac_self", 0.0)),
    }
    metrics["PFSP/warmup_rally_fraction"] = float(min(1.0, pool.warmup_rallies / max(pool.min_warmup_rallies, 1)))
    if hasattr(pool, "selfplay_ramp_progress"):
        metrics["PFSP/selfplay_ramp_progress"] = float(pool.selfplay_ramp_progress)
    has_evidence = pool.completed_rallies > 0
    metrics["PFSP/has_completed_rally_evidence"] = float(has_evidence)
    promotion_checks = {
        "min_rallies": pool.warmup_rallies >= pool.min_warmup_rallies,
        "win_rate": has_evidence and pool.ema_win_base >= pool.promote_win_rate,
        "serve_fault": has_evidence and pool.ema_serve_fault <= pool.promote_max_serve_fault,
        "fall_rate": has_evidence and pool.ema_self_fall <= pool.promote_max_fall_rate,
        "rally_hits": has_evidence and pool.ema_rally_hits >= pool.promote_min_rally_hits,
    }
    for name, passed in promotion_checks.items():
        metrics[f"TrainingReadiness/PFSP/promotion/{name}"] = float(passed)
    metrics["TrainingReadiness/PFSP/promotion/all"] = float(all(promotion_checks.values()))
    _counts(metrics, "PFSP/courts", pool.match_type, _MATCH_NAMES)
    _counts(metrics, "PFSP/learner_side", pool.learner_side, ("player0", "player1"))
    metrics["PFSP/archived_snapshots"] = float(len(pool.snapshots))
    metrics["PFSP/retired_snapshots"] = float(sum(snapshot.retired for snapshot in pool.snapshots))
    if hasattr(pool, "baseline_style"):
        baseline_courts = pool.match_type == MATCH_BASE
        metrics["PFSP/baseline_style_active_courts"] = _float(baseline_courts.sum())
        # Styles on historical/self-play courts are dormant random values, not the active opponent.
        _counts(metrics, "PFSP/baseline_style", pool.baseline_style[baseline_courts], STYLE_NAMES)
    historical_slots = getattr(pool, "hist_slot", None)
    for index, snapshot in enumerate(pool.snapshots):
        prefix = f"PFSP/snapshot/{_metric_component(snapshot.tag)}"
        metrics[f"{prefix}/win_rate"] = float(snapshot.ema_learner_win)
        metrics[f"{prefix}/games"] = float(snapshot.games)
        metrics[f"{prefix}/iteration"] = float(snapshot.iteration)
        metrics[f"{prefix}/retired"] = float(snapshot.retired)
        metrics[f"{prefix}/current_slot"] = float(index)
        if torch.is_tensor(historical_slots) and historical_slots.numel() > 0:
            assigned = (pool.match_type == MATCH_HIST) & (historical_slots == index)
            metrics[f"{prefix}/assigned_courts"] = _float(assigned.sum())
    return metrics


def _tactical_metrics(env: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if hasattr(env, "macro_steps"):
        last_macro = int(getattr(env, "_last_macro_steps", env.macro_steps))
        metrics["Tactical/current_iteration"] = float(getattr(env, "current_iteration", 0))
        metrics["Tactical/macro_steps_last"] = float(last_macro)
        metrics["Tactical/decision_hz_last"] = 50.0 / max(last_macro, 1)
        metrics["Tactical/macro_steps_min"] = float(env.macro_steps_min)
        metrics["Tactical/macro_steps_max"] = float(env.macro_steps_max)
        metrics["Tactical/court_count"] = float(getattr(env, "court_count", env.num_envs))
        metrics["Tactical/both_sides_selfplay"] = float(getattr(env, "both_sides_selfplay", False))
    actions = getattr(env, "_prev_u_hl", None)
    if not torch.is_tensor(actions) or actions.shape[-1] != len(_TACTICAL_NAMES) or actions.numel() == 0:
        return metrics
    flat = actions.detach().reshape(-1, actions.shape[-1]).float()
    saturation_margin = float(getattr(env, "action_sat_margin", 2.2))
    metrics["Tactical/action_saturation_margin"] = saturation_margin
    for index, name in enumerate(_TACTICAL_NAMES):
        values = flat[:, index]
        metrics[f"Tactical/action_mean/{name}"] = _float(values.mean())
        metrics[f"Tactical/action_std/{name}"] = _float(values.std(unbiased=False))
        metrics[f"Tactical/action_abs_p90/{name}"] = _float(torch.quantile(values.abs(), 0.90))
        metrics[f"Tactical/action_saturation/{name}"] = _float((values.abs() > saturation_margin).float().mean())
    return metrics


def collect_live_metrics(
    env: Any,
    alg: Any,
    locs: dict[str, Any],
    *,
    total_time_s: float,
    total_samples: int,
) -> dict[str, float]:
    """Collect a consistent snapshot after one complete PPO update."""
    metrics = _progress_metrics(env, locs, total_time_s, total_samples)
    metrics.update(_learning_metrics(env, alg))
    metrics.update(_environment_metrics(env))
    metrics.update(_pfsp_metrics(env))
    metrics.update(_tactical_metrics(env))
    return metrics
