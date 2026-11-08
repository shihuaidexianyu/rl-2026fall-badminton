"""固定逐通道前端、B路线函数等价迁移，以及正确的末观测bootstrap。"""

from __future__ import annotations

import copy
import math

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
from torch import nn


class FixedChannelNormalization(nn.Module):
    """逐通道固定统计，A为恒等，B为显式迁移值；无全向量自动更新。"""

    def __init__(self, dimension):
        super().__init__()
        self.eps = .01
        self.until = 0
        self.register_buffer("_mean", torch.zeros(1, dimension))
        self.register_buffer("_std", torch.full((1, dimension), .99))
        self.register_buffer("_var", torch.full((1, dimension), .99**2))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, value):
        return (value - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, value):
        # 首轮选择固定尺度+固定统计；后续不能偷偷启用S0全通道统计。
        return


class GroundActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.actor_obs_normalizer = FixedChannelNormalization(202)
        self.critic_obs_normalizer = FixedChannelNormalization(237)


class PersistentGroundActorCritic(ActorCritic):
    """从零训练的新接口；显式拒绝把旧202维权重当作同语义模型。"""
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.actor_obs_normalizer = FixedChannelNormalization(203)
        self.critic_obs_normalizer = FixedChannelNormalization(238)


class PipelineActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.actor_obs_normalizer = FixedChannelNormalization(206)
        self.critic_obs_normalizer = FixedChannelNormalization(238)


class GroundPPO(PPO):
    def update(self):
        result = super().update()
        if not all(math.isfinite(float(value)) for value in result.values()):
            raise FloatingPointError("PPO损失含非有限数，终止本诊断")
        clamp_action_std(self.policy)
        return result

    @property
    def learning_rate(self):
        return self._ground_learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._ground_learning_rate = max(1e-5, min(1e-3, float(value)))

    def process_env_step(self, obs, rewards, dones, extras):
        # RSL3.1.2默认用动作前的V来补time_out，不能用于本方案的真正末观测。
        extras = dict(extras)
        timeouts = extras.pop("time_outs", None)
        if timeouts is not None:
            rewards = rewards.clone()
            ids = extras.get("ground_terminal_ids")
            if ids is None:
                raise RuntimeError("行政截断接口缺少末观测索引，拒绝用重置观测bootstrap")
            if len(ids):
                terminal = TensorDict({"critic": extras["ground_terminal_critic"]}, batch_size=[len(ids)])
                rewards[ids] += self.gamma * self.policy.evaluate(terminal).squeeze(-1)
        super().process_env_step(obs, rewards, dones, extras)


def clamp_action_std(policy):
    bounds = getattr(policy, "ground_std_bounds", None)
    if bounds is not None:
        with torch.no_grad():
            policy.log_std.clamp_(math.log(bounds[0]), math.log(bounds[1]))


def prepare_hold_revision(algorithm, cfg, source_version=None, migrate=False, reset_std=None):
    """旧237维Critic保留形状但显式迁移224/232列；Actor均值及输入完全不变。"""
    policy = algorithm.policy
    if not 0 < cfg.action_std_min <= cfg.action_std_max:
        raise ValueError("探索标准差上下界无效")
    if source_version not in (None, cfg.critic_interface_version) and not migrate:
        raise ValueError("旧Critic字段语义不兼容，须显式--ground_revise_hold并做价值预热")
    if migrate:
        if source_version == cfg.critic_interface_version:
            raise ValueError("当前Critic已经迁移，拒绝重复清零")
        with torch.no_grad():
            policy.critic[0].weight[:, [224, 232]] = 0
        for parameter in policy.critic.parameters():
            algorithm.optimizer.state.pop(parameter, None)
    before = policy.log_std.detach().exp().cpu().tolist()
    policy.ground_std_bounds = (cfg.action_std_min, cfg.action_std_max)
    if reset_std is not None:
        if not cfg.action_std_min <= reset_std <= cfg.action_std_max:
            raise ValueError("显式探索标准差不在配置上下界内")
        with torch.no_grad():
            policy.log_std.fill_(math.log(reset_std))
        algorithm.optimizer.state.pop(policy.log_std, None)
    clamp_action_std(policy)
    return {"critic_interface_version": cfg.critic_interface_version,
            "migrated_columns": [224, 232] if migrate else [],
            "critic_optimizer": "reset_on_semantic_change" if migrate else "preserved",
            "actor_mean": "unchanged", "std_before": before,
            "std_after": policy.log_std.detach().exp().cpu().tolist(),
            "std_bounds": list(policy.ground_std_bounds), "explicit_std_reset": reset_std}


def register_runner_classes():
    import rsl_rl.runners.on_policy_runner as module

    module.GroundActorCritic = GroundActorCritic
    module.PersistentGroundActorCritic = PersistentGroundActorCritic
    module.PipelineActorCritic = PipelineActorCritic
    module.GroundPPO = GroundPPO


def transfer_checkpoint(policy, checkpoint, scale, bias):
    """202/207→202/237；包含epsilon及恒等逻辑通道的首层重参数化。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = saved["model_state_dict"]
    if source["actor.0.weight"].shape[1] != 202 or source["critic.0.weight"].shape[1] != 207:
        raise ValueError("B路线要求已有202维Actor、207维Critic；不能使用189维存档")
    target = policy.state_dict()
    identity_indices = [0, 1, *range(17, 20), 181, 182, *range(189, 192), 201]
    for prefix, old_dim in (("actor", 202), ("critic", 207)):
        a, b = torch.ones(old_dim), torch.zeros(old_dim)
        a[:202], b[:202] = scale.cpu(), bias.cpu()
        old_mean = source[f"{prefix}_obs_normalizer._mean"][0]
        old_std = source[f"{prefix}_obs_normalizer._std"][0]
        new_mean, new_std = a * old_mean + b, a * old_std
        logical = identity_indices + ([202, 203, 205, 206] if prefix == "critic" else [])
        new_mean[logical], new_std[logical] = 0., .99
        alpha = (new_std.double() + .01) / (a.double() * (old_std.double() + .01))
        beta = (new_mean.double() - b.double() - a.double() * old_mean.double()) / (a.double() * (old_std.double() + .01))
        for name in target:
            if name.startswith(prefix + ".") and name not in (f"{prefix}.0.weight", f"{prefix}.0.bias"):
                target[name] = source[name].clone()
        weight = target[f"{prefix}.0.weight"]
        weight.zero_()
        weight[:, :old_dim] = (source[f"{prefix}.0.weight"].double() * alpha).to(weight)
        target[f"{prefix}.0.bias"] = (source[f"{prefix}.0.bias"].double() + source[f"{prefix}.0.weight"].double() @ beta).to(weight)
        target[f"{prefix}_obs_normalizer._mean"][:, :old_dim] = new_mean
        target[f"{prefix}_obs_normalizer._std"][:, :old_dim] = new_std
        target[f"{prefix}_obs_normalizer._var"][:, :old_dim] = new_std.square()
        target[f"{prefix}_obs_normalizer.count"] = source[f"{prefix}_obs_normalizer.count"].clone()
    target["log_std"] = source["log_std"].clone()
    policy.load_state_dict(target)
    # CPU独立数学核验，不依赖新环境表现；实际接口等价仍由真实仿真验证。
    old_actor = copy.deepcopy(policy.actor).cpu()
    old_actor.load_state_dict({k.removeprefix("actor."): v for k, v in source.items() if k.startswith("actor.")})
    actor_cpu = copy.deepcopy(policy.actor).cpu()
    normalizer_cpu = copy.deepcopy(policy.actor_obs_normalizer).cpu()
    generator = torch.Generator().manual_seed(88371)
    raw = torch.randn((512, 202), generator=generator)
    raw = raw * source["actor_obs_normalizer._std"] + source["actor_obs_normalizer._mean"]
    with torch.no_grad():
        old_output = old_actor((raw - source["actor_obs_normalizer._mean"]) / (source["actor_obs_normalizer._std"] + .01))
        new_output = actor_cpu(normalizer_cpu(raw * scale.cpu() + bias.cpu()))
    error = float((old_output - new_output).abs().max())
    if error > 1e-5:
        raise RuntimeError(f"Actor迁移不等价：{error}")
    return {"source": str(checkpoint), "actor_max_abs_error_cpu": error,
            "critic_new_columns": "zero", "optimizer": "explicitly_reinitialized_dimension_change",
            "source_iteration": saved.get("iter"), "normalization": "fixed_per_channel"}
