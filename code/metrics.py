"""完整成功率、局部表现分数及 episode 指标聚合。"""

import torch

S1B_MIN_TRAVEL_SPEED = 0.55
S1B_MIN_ARRIVAL_RATE = 0.60
S1B_MIN_DEADLINE_STABLE_RATE = 0.60
S1B_MAX_FALL_RATE = 0.02


def s1b_acceptance(travel_speed, arrival_rate, deadline_stable_rate, fall_rate):
    """固定 S1b 的四项硬门槛；任何一项非有限或越界都不能通过。"""
    values = {
        "travel_speed": float(travel_speed),
        "arrival_rate": float(arrival_rate),
        "deadline_stable_rate": float(deadline_stable_rate),
        "fall_rate": float(fall_rate),
    }
    checks = {
        "travel_speed": values["travel_speed"] >= S1B_MIN_TRAVEL_SPEED,
        "arrival_rate": values["arrival_rate"] >= S1B_MIN_ARRIVAL_RATE,
        "deadline_stable_rate": values["deadline_stable_rate"] >= S1B_MIN_DEADLINE_STABLE_RATE,
        "fall_rate": values["fall_rate"] <= S1B_MAX_FALL_RATE,
    }
    return {name: bool(torch.isfinite(torch.tensor(value)) and checks[name]) for name, value in values.items()} | {
        "passed": all(checks.values()) and all(torch.isfinite(torch.tensor(value)) for value in values.values())
    }


def masked_mean_rate(numerator, denominator):
    """Average per-episode rates, excluding episodes with no matching attempts."""
    valid = denominator > 0
    rates = numerator.float() / denominator.clamp_min(1).float()
    return (rates * valid).sum() / valid.sum().clamp_min(1)


def movement_performance_score(distance, initial_distance, stability_quality):
    """Combine relative approach and the existing continuous arrival quality."""
    approach = ((initial_distance - distance) / initial_distance.clamp_min(0.2)).clamp(0, 1)
    return 0.5 * (approach + stability_quality.clamp(0, 1))


def contact_performance_score(
    valid_contact,
    time_error,
    position_error,
    angle_error,
    magnitude_error,
    legal_return,
    direction_required,
    magnitude_required,
    legal_required,
):
    """Give partial credit for actual contact and each requested shot property."""
    quality = 1 + torch.exp(-(time_error / 0.08).square()) + torch.exp(-(position_error / 0.15).square())
    quality += direction_required * torch.exp(-(angle_error / 10).square())
    quality += magnitude_required * torch.exp(-(magnitude_error / 0.2).square())
    quality += legal_required * legal_return.float()
    components = 3 + direction_required.float() + magnitude_required.float() + legal_required.float()
    return valid_contact.float() * quality / components


def command_performance_score(movement_quality, racket_quality, contact_quality, require_hit, successful):
    """Reserve half the score for completion, with bounded partial credit below it."""
    hit_quality = 0.5 * (racket_quality + contact_quality)
    partial_quality = torch.where(require_hit, 0.5 * (movement_quality + hit_quality), movement_quality)
    return torch.where(successful, torch.ones_like(partial_quality), 0.5 * partial_quality.clamp(0, 1))


def curriculum_performance_score(hold_quality, command_scores, eligible_commands, fell):
    command_quality = command_scores.float() / eligible_commands.clamp_min(1).float()
    score = torch.where(eligible_commands > 0, command_quality, hold_quality)
    return score.clamp(0, 1) * (~fell).float()


def strict_episode_success(hold_quality, successful_commands, planned_commands, recovery_commands, fell):
    valid_planned_commands = (planned_commands - recovery_commands).clamp_min(0)
    return (hold_quality >= 0.99) & (successful_commands == valid_planned_commands) & ~fell


def continuous_multi_hit_success(episode_success, successful_hit_commands):
    """连续多拍只承认完整 episode 中至少三次严格成功的击球命令。"""
    return episode_success & (successful_hit_commands >= 3)


def publish_episode_info(extras, episode_info):
    """Expose each reset batch once, preserving Isaac Lab's manager metrics."""
    manager_info = extras.pop("log", None)
    extras.pop("episode", None)
    if episode_info is not None:
        extras["episode"] = {**(manager_info or {}), **episode_info}


def aggregate_episode_info(infos):
    """Merge reset batches using raw counts for command and Goal diagnostics.

    Goal speeds and support fractions use movement/contact samples, while
    distances and movement duration use their matching episode counts.
    """
    keys = set().union(*(info.keys() for info in infos))
    combined = {}
    for key in sorted(keys):
        values = [info[key] for info in infos if key in info]
        values = torch.stack([torch.as_tensor(value).float().reshape(()) for value in values])
        if "/count/" in key:
            combined[key] = values.sum()
        elif key.startswith("Pipeline/"):
            weights = torch.stack([
                info["Pipeline/count/episodes"].float() for info in infos if key in info
            ])
            combined[key] = (values * weights).sum() / weights.sum().clamp_min(1)
        else:
            combined[key] = values.mean()
    rates = {
        "success": ("successful_episodes", "episodes"), "fall": ("falls", "episodes"),
        "active_episode_success": ("active_successes", "active_episodes"),
        "hold_only_success": ("hold_successes", "hold_episodes"),
        "command_success_rate": ("successful_commands", "commands"),
        "hit_command_success_rate": ("successful_hits", "hits"),
        "contact_rate": ("contacts", "hits"), "single_contact_rate": ("single_contacts", "hits"),
        "arrival_rate": ("ready_commands", "commands"),
        "hit_timing_rate": ("timely_hits", "hits"), "hit_position_rate": ("positioned_hits", "hits"),
        "hit_direction_rate": ("direction_hits", "direction_requests"),
        "hit_magnitude_rate": ("magnitude_hits", "magnitude_requests"),
        "legal_return_rate": ("legal_hits", "legal_requests"),
        "continuous_multi_hit_success": ("three_hit_successes", "three_hit_episodes"),
        "continuous_three_hit_success": ("three_hit_successes", "three_hit_episodes"),
        "recovery_command_rate": ("recovery_commands", "issued_commands"),
        "hit_failure/preparation": ("failed_preparation", "hits"),
        "hit_failure/support": ("failed_support", "hits"),
        "hit_failure/recovery": ("failed_recovery", "hits"),
        "hit_failure/fault": ("faults", "hits"),
    }
    for metric, (numerator, denominator) in rates.items():
        num = combined.get(f"Pipeline/count/{numerator}")
        den = combined.get(f"Pipeline/count/{denominator}")
        if num is not None and den is not None and f"Pipeline/{metric}" in combined:
            combined[f"Pipeline/{metric}"] = num / den.clamp_min(1)
    for key in list(combined):
        if key.startswith("Pipeline/lesson/") and key.endswith("/count/episodes"):
            prefix = key.removesuffix("/count/episodes")
            combined[f"{prefix}/success"] = combined[f"{prefix}/count/successes"] / combined[key].clamp_min(1)
            combined[f"{prefix}/command_success_rate"] = (
                combined[f"{prefix}/count/successful_commands"] / combined[f"{prefix}/count/commands"].clamp_min(1)
            )
        elif key.startswith("Pipeline/command/") and key.endswith("/count/episodes"):
            prefix = key.removesuffix("/count/episodes")
            combined[f"{prefix}/success_rate"] = (
                combined[f"{prefix}/count/successes"] / combined[f"{prefix}/count/commands"].clamp_min(1)
            )
            combined[f"{prefix}/hit_success_rate"] = (
                combined[f"{prefix}/count/successful_hits"] / combined[f"{prefix}/count/hits"].clamp_min(1)
            )
    goal_rates = {
        "initial_distance_m": ("initial_distance_sum", "issued_episodes"),
        "final_distance_m": ("final_distance_sum", "issued_episodes"),
        "arrived_before_deadline_rate": ("arrived_before_deadline", "issued_episodes"),
        "deadline_stable_rate": ("deadline_stable", "issued_episodes"),
        "grounded_foot_speed_m_s": ("grounded_speed_sum", "grounded_samples"),
        "moving_root_speed_m_s": ("root_speed_sum", "moving_steps"),
        "moving_grounded_foot_speed_m_s": ("moving_grounded_speed_sum", "moving_grounded_samples"),
        "moving_single_support_fraction": ("single_support_steps", "moving_steps"),
        "moving_double_support_fraction": ("double_support_steps", "moving_steps"),
        "moving_duration_s": ("moving_duration_sum", "moving_episodes"),
        "moving_steps": ("moving_steps", "moving_episodes"),
        "moving_grounded_contact_samples": ("moving_grounded_samples", "moving_episodes"),
    }
    for metric, (numerator, denominator) in goal_rates.items():
        num = combined.get(f"Goal/count/{numerator}")
        den = combined.get(f"Goal/count/{denominator}")
        if num is not None and den is not None:
            combined[f"Goal/{metric}"] = num / den.clamp_min(1)
    initial = combined.get("Goal/count/initial_distance_sum")
    final = combined.get("Goal/count/final_distance_sum")
    issued = combined.get("Goal/count/issued_episodes")
    if initial is not None and final is not None and issued is not None:
        combined["Goal/progress_m"] = (initial-final) / issued.clamp_min(1)
    return combined
