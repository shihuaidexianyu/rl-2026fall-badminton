"""完整成功率、局部表现分数及 episode 指标聚合。"""

import torch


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
