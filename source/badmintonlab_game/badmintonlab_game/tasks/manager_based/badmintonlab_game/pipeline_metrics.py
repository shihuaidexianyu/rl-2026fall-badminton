"""Small aggregation helpers for Pipeline v4 training diagnostics."""

import torch


def masked_mean_rate(numerator, denominator):
    """Average per-episode rates, excluding episodes with no matching attempts."""
    valid = denominator > 0
    rates = numerator.float() / denominator.clamp_min(1).float()
    return (rates * valid).sum() / valid.sum().clamp_min(1)


def curriculum_performance_score(hold_quality, successful_commands, eligible_commands, fell):
    command_quality = successful_commands.float() / eligible_commands.clamp_min(1).float()
    score = torch.where(eligible_commands > 0, command_quality, hold_quality)
    return score.clamp(0, 1) * (~fell).float()


def strict_episode_success(hold_quality, successful_commands, planned_commands, recovery_commands, fell):
    valid_planned_commands = (planned_commands - recovery_commands).clamp_min(0)
    return (
        (hold_quality >= 0.99)
        & (successful_commands == valid_planned_commands)
        & ~fell
    )


def publish_episode_info(extras, episode_info):
    """Expose each reset batch once to RSL-RL's episode-info collector."""
    extras.pop("episode", None)
    extras.pop("log", None)
    if episode_info:
        extras["episode"] = episode_info
