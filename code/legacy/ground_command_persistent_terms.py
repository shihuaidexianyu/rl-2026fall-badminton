"""持续保持v3：203维Actor显式模式位，保持不含窗口结束时间。"""

import torch

from . import ground_command_terms as legacy
from badmintonlab_game.commands import observation_affine

INTERFACE = "persistent_hold_203_v1"


def encode_actor(raw, holding):
    """保留本体/站位字段；S0/S1无球字段统一屏蔽，末位为保持模式。"""
    value = raw.clone()
    value[:, 5:11] = 0
    value[:, 181:183] = 0
    value[:, 194:197] = 0
    value[:, 197] = torch.where(holding, 0., value[:, 197])
    value[:, 198:202] = 0
    return torch.cat((value, holding[:, None].to(value.dtype)), -1)


def actor_observation(env, asset_cfg=None, side=0):
    provider = getattr(env, "persistent_ground_provider", None)
    if provider is not None:
        return provider.actor_observation(env, asset_cfg, side)
    if not getattr(env, "_ground_ready", False):
        return torch.zeros((env.num_envs, 203), device=env.device)
    raw = encode_actor(legacy.actor_raw(env, asset_cfg, side), env.holding)
    if not hasattr(env, "ground_observation_scale"):
        env.ground_observation_scale, env.ground_observation_bias = observation_affine(env.device)
    return torch.cat((raw[:, :202] * env.ground_observation_scale + env.ground_observation_bias, raw[:, 202:]), -1)


def critic_observation(env):
    actor = actor_observation(env)
    if not getattr(env, "_ground_ready", False):
        return torch.cat((actor, torch.zeros((env.num_envs, 35), device=env.device)), -1)
    # 35维特权量保留当前真实目标/支撑和统计；Actor没有未来调度信息。
    return torch.cat((actor, legacy.critic_observation(env)[:, 202:]), -1)


def sampling_timeout(env):
    return ((env.clock >= env.window_end - 1e-6)
            | (env.episode_length_buf >= env.max_episode_length))


def hold_rate(quality, stable, angular, racket):
    """固定每秒量，与随机保持窗口长度无关。"""
    return quality + stable.float() - .5 * (1 - torch.exp(-(angular / .5).square())) - .5 * racket.float()
