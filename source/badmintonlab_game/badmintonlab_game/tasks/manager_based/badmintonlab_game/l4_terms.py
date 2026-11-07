"""L4 球拍预先到位的目标对齐奖励。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.managers import SceneEntityCfg


def alignment_potential(distance: torch.Tensor, sigma: float) -> torch.Tensor:
    """到预测击球点的势函数，按 L4 课程从 sigma=0.3 m 收紧到 0.1 m。"""
    return torch.exp(-distance / float(sigma))


def discounted_potential_delta(
    previous: torch.Tensor, current: torch.Tensor, gamma: float, dt: float
) -> torch.Tensor:
    """补偿 Isaac Lab 奖励管理器乘 dt 的势函数差。"""
    return (float(gamma) * current - previous) / float(dt)


def racket_alignment_reward(
    env,
    asset_cfg: SceneEntityCfg,
    window: float = 0.25,
    sigma_start: float = 0.3,
    sigma_end: float = 0.1,
    total_steps: int = 12_000,
    gamma: float = 0.995,
) -> torch.Tensor:
    """窗口内用势函数差引导甜区靠近预测击球点；T 时按 exp(-d/sigma) 结算一次。"""
    robot = env.scene[asset_cfg.name]
    origins = env.scene.env_origins
    sweet_spot = robot.data.body_pos_w[:, asset_cfg.body_ids[0]] - origins
    target = torch.cat(
        (
            env.hit_point,
            torch.full_like(env.hit_point[:, :1], float(env.cfg.hit_ref_height)),
        ),
        dim=-1,
    )
    distance = torch.linalg.vector_norm(sweet_spot - target, dim=-1)

    active = (env.ball_state == 1) & ((env.cross_time - env.ball_clock) <= float(window) + 1.0e-6)
    active &= env.ball_valid
    progress = min(max(float(env.common_step_counter) / max(int(total_steps), 1), 0.0), 1.0)
    sigma = float(sigma_start) + (float(sigma_end) - float(sigma_start)) * progress
    phi = alignment_potential(distance, sigma) * active.float()
    reward = discounted_potential_delta(env._l4_phi_prev, phi, gamma, env.step_dt)

    # arrive_event 在 reward_manager.compute 前置位，只在有效球到达 T 时为真。
    terminal = env.arrive_event.float() * alignment_potential(distance, sigma) / float(env.step_dt)
    env._l4_phi_prev.copy_(phi)
    return reward + terminal
