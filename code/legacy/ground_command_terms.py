"""地面课程共享观测、初始化和奖励管理器接口。"""

from __future__ import annotations

import torch

from badmintonlab_game.commands import observation_affine
from badmintonlab_game.observations import (
    actor_raw as actor_raw,
)
from badmintonlab_game.observations import (
    fallen as fallen,
)
from badmintonlab_game.observations import (
    reset_body,
)

reset_standing = reset_body


def actor_observation(env, asset_cfg=None, side=0):
    raw = actor_raw(env, asset_cfg, side)
    if not hasattr(env, "ground_observation_scale"):
        env.ground_observation_scale, env.ground_observation_bias = observation_affine(env.device)
    return raw * env.ground_observation_scale + env.ground_observation_bias


def critic_observation(env):
    actor = actor_observation(env)
    if not getattr(env, "_ground_ready", False):
        return torch.cat((actor, torch.zeros((env.num_envs, 35), device=env.device)), -1)
    root = env.robot.data.root_pos_w - env.scene.env_origins
    feet = env.scene.sensors["feet_contact"].data.net_forces_w.norm(dim=-1) > 3.0
    previous = torch.cat((feet.float(), root[:, 2:3], env.released[:, None].float(), env.hit_seen[:, None].float()), -1)
    true_target = torch.cat(
        (
            (env.stand_target - root[:, :2]) / 8.5,
            (env.strike_target - root) / torch.tensor((8.5, 8.5, 1.8), device=env.device),
            ((env.deadline - env.clock) / 15)[:, None],
            env.target_delta_v / 20,
        ),
        -1,
    )
    masks = torch.stack((env.require_hit, env.require_hit, env.task_kind == 3, env.task_kind == 3), -1).float()
    bad = env.hold_total_steps - env.hold_good_steps
    bad_fraction = bad / env.hold_total_steps.clamp_min(1)
    allowed = torch.floor(0.01 * torch.round(env.deadline / env.step_dt) + 1e-5)
    remaining = ((allowed - bad) / allowed.clamp_min(1)).clamp(-10, 1)
    state = torch.stack(
        (
            env.stable_time / 0.3,
            env.ready_seen.float(),
            env.contact_count.float(),
            torch.where(env.hit_seen, env.clock - env.hit_time, 0.0),
            bad_fraction,
        ),
        -1,
    )
    phases = torch.zeros((env.num_envs, 5), device=env.device)
    phase = torch.where(
        env.clock >= env.deadline, 4, torch.where((env.stand_target - root[:, :2]).norm(dim=-1) > 0.2, 1, 2)
    )
    phases.scatter_(1, phase[:, None], 1.0)
    schedule = torch.stack((env.initial_distance / 8.5, env.deadline / 15, remaining), -1)
    noise = torch.zeros((env.num_envs, 4), device=env.device)
    return torch.cat((actor, previous, true_target, masks, state, phases, schedule, noise), -1)


def task_reward(env):
    return env.task_reward_integral / env.step_dt


def completed(env):
    return env.task_done
