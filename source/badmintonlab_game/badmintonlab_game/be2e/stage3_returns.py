"""Physical-time return calculations for Stage 3 tactical actions."""

from __future__ import annotations

from collections.abc import Callable

import torch

REFERENCE_SECONDS = 0.20
RETURN_CLOCK_VERSION = 1


def tactical_reward_log(
    select_learner: Callable[[torch.Tensor], torch.Tensor],
    rewards: torch.Tensor,
    transition_steps: torch.Tensor,
    learner_steps: torch.Tensor,
    step_seconds: float,
    action_smooth: torch.Tensor,
    action_saturation: torch.Tensor,
    net_cross: torch.Tensor,
    self_fall: torch.Tensor,
    winner: torch.Tensor,
    win_reward: float,
) -> dict[str, torch.Tensor]:
    """Report undiscounted contributions per learner transition, prior to rally reset."""
    steps = transition_steps.unsqueeze(-1)
    won = winner.unsqueeze(-1) == torch.arange(2, device=winner.device)
    outcome = (won.float() - won.flip((-1,)).float()) * win_reward
    components = torch.stack((steps * action_smooth, steps * action_saturation, net_cross, self_fall, outcome), dim=-1)
    means = select_learner(components).mean(dim=0)
    names = ("action_smooth", "action_saturation", "net_cross", "self_fall", "rally_outcome")
    result = {f"Reward_Transition/{name}": value for name, value in zip(names, means, strict=True)}
    result["Reward_Transition/total"] = rewards.mean()
    result["Reward_Transition/duration_s"] = learner_steps.float().mean() * step_seconds
    return result


def discount_macro_rewards(
    substep_rewards: torch.Tensor, step_count: torch.Tensor, step_seconds: float, gamma: float, lam: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discount per-control-step rewards and return the discount/trace factors at the actual end time.

    An event on the first control step is r_0. The next value is at n * step_seconds. Rewards after
    the end of a court's transition are excluded, including when another court is still stepping.
    """
    steps = torch.arange(substep_rewards.shape[1], dtype=substep_rewards.dtype, device=substep_rewards.device)
    scale = step_seconds / REFERENCE_SECONDS
    active = steps.unsqueeze(0) < step_count.unsqueeze(-1)
    discounted = (torch.where(active, substep_rewards, 0.0) * gamma ** (steps * scale)).sum(dim=-1)
    periods = step_count.to(dtype=substep_rewards.dtype) * scale
    return discounted, gamma**periods, lam**periods


def variable_duration_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    discounts: torch.Tensor,
    traces: torch.Tensor,
) -> torch.Tensor:
    """Compute GAE with per-transition factors. Timeout bootstrap is already in rewards."""
    advantages = torch.empty_like(values)
    gae = torch.zeros_like(last_values)
    next_values = last_values
    for step in reversed(range(values.shape[0])):
        continuation = (~dones[step].bool()) * discounts[step]
        delta = rewards[step] + continuation * next_values - values[step]
        gae = delta + continuation * traces[step] * gae
        advantages[step] = gae
        next_values = values[step]
    return advantages + values
